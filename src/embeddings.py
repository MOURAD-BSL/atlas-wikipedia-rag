"""Embedding models: a registry of free local models with their *required* query/passage prefixes.

Important model-specific rules (taken from the official model cards):

* ``intfloat/e5-small-v2``  needs "query: " before questions and "passage: " before documents.
* ``BAAI/bge-small-en-v1.5`` needs the instruction "Represent this sentence for searching relevant
  passages: " before *questions only* (documents get no prefix).
* MiniLM models need no prefix.

An index is only valid for the embedding model that built it. The index manifest stores the model
name and prefixes, and the retriever always loads the model recorded in the manifest.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@dataclass(frozen=True)
class EmbeddingSpec:
    key: str
    model_name: str
    query_prefix: str = ""
    passage_prefix: str = ""
    dim: int = 384
    max_seq_length: int = 256  # tokens; longer inputs are silently truncated by the model
    params_millions: float | None = None
    default_threshold: float = 0.25  # starting refusal threshold; calibrate per model!
    threshold_calibrated: bool = False
    note: str = ""


class EmbeddingProvider(Protocol):
    """Interface consumed by indexing and retrieval, independent of model vendor."""

    spec: EmbeddingSpec

    @property
    def dim(self) -> int: ...

    def load(self) -> "EmbeddingProvider": ...

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


SPECS: dict[str, EmbeddingSpec] = {
    "minilm": EmbeddingSpec(
        "minilm", "sentence-transformers/all-MiniLM-L6-v2", dim=384, max_seq_length=256,
        params_millions=22.7, default_threshold=0.25, threshold_calibrated=False,
        note="Current baseline. Calibrate the refusal threshold against this dataset before relying on the gate.",
    ),
    "multi-qa-minilm": EmbeddingSpec(
        "multi-qa-minilm", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", dim=384, max_seq_length=512,
        params_millions=22.7, default_threshold=0.25,
        note="Same size as the baseline but trained on 215M question-answer pairs: worth testing for Q&A.",
    ),
    "bge-small": EmbeddingSpec(
        "bge-small", "BAAI/bge-small-en-v1.5", query_prefix=BGE_QUERY_INSTRUCTION, dim=384,
        max_seq_length=512, params_millions=33.4, default_threshold=0.55,
        note="BGE similarity scores live in a higher range; run calibration before trusting the threshold.",
    ),
    "e5-small": EmbeddingSpec(
        "e5-small", "intfloat/e5-small-v2", query_prefix="query: ", passage_prefix="passage: ", dim=384,
        max_seq_length=512, params_millions=33.4, default_threshold=0.75,
        note="E5 scores are compressed into ~0.7-0.9; run calibration before trusting the threshold.",
    ),
    "hashing": EmbeddingSpec(
        "hashing", "offline/hashing-bow", dim=1024, max_seq_length=10_000, params_millions=0.0,
        default_threshold=0.10, threshold_calibrated=False,
        note="NOT a semantic model. Stateless hashed bag-of-words used for offline tests and as a lexical baseline.",
    ),
}


def resolve_spec(name: str) -> EmbeddingSpec:
    """Accept a registry key ('minilm') or a Hugging Face name ('BAAI/bge-small-en-v1.5')."""
    cleaned = name.strip()
    if cleaned in SPECS:
        return SPECS[cleaned]
    for spec in SPECS.values():
        if spec.model_name.casefold() == cleaned.casefold():
            return spec
    # Unknown model: no prefixes, conservative defaults.
    return EmbeddingSpec(cleaned.split("/")[-1], cleaned, dim=0, max_seq_length=256, note="Unregistered model (no prefixes).")


def rss_mb() -> float:
    """Resident memory of this process in MB (0.0 when psutil is unavailable)."""
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:  # pragma: no cover - psutil is optional
        return 0.0


class Embedder:
    """Loads a SentenceTransformer lazily and applies the right prefixes."""

    def __init__(self, spec: EmbeddingSpec, model: Any | None = None, device: str = "cpu") -> None:
        self.spec = spec
        self.device = device
        self._model = model  # injectable for tests
        self.load_seconds: float = 0.0
        self.load_rss_delta_mb: float = 0.0

    # -- loading ---------------------------------------------------------------------------
    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = self._load()
        return self._model

    def _load(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:  # pragma: no cover
            raise RuntimeError("sentence-transformers is not installed. Run `python -m pip install -r requirements.txt`.") from error
        before = rss_mb()
        start = time.perf_counter()
        try:
            model = SentenceTransformer(self.spec.model_name, device=self.device)
        except Exception as error:
            raise RuntimeError(
                f"Could not load embedding model '{self.spec.model_name}'. The first run needs internet access "
                f"to download it from Hugging Face (it is then cached). Original error: {error}"
            ) from error
        self.load_seconds = time.perf_counter() - start
        self.load_rss_delta_mb = rss_mb() - before
        return model

    def load(self) -> "Embedder":
        _ = self.model
        return self

    @property
    def dim(self) -> int:
        if self._model is not None:
            get_dimension = getattr(self._model, "get_embedding_dimension", None) or getattr(
                self._model, "get_sentence_embedding_dimension", None,
            )
            if get_dimension:
                return int(get_dimension())
        return self.spec.dim

    # -- encoding ---------------------------------------------------------------------------
    def _encode(self, texts: Sequence[str], batch_size: int) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), batch_size=batch_size, show_progress_bar=False,
            normalize_embeddings=True, convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self._encode([self.spec.passage_prefix + t for t in texts], batch_size)

    def encode_queries(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self._encode([self.spec.query_prefix + t for t in texts], batch_size)

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """Token counts with the model's own tokenizer (to see how many chunks get truncated)."""
        tokenizer = getattr(self.model, "tokenizer", None)
        if tokenizer is None:
            return [len(t.split()) for t in texts]
        encoded = tokenizer([self.spec.passage_prefix + t for t in texts], add_special_tokens=True, truncation=False)
        return [len(ids) for ids in encoded["input_ids"]]


class HashingModel:
    """Tiny stand-in for a SentenceTransformer: hashed unigram+bigram bag of words, L2-normalised."""

    def __init__(self, dim: int = 1024) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=dim, alternate_sign=False, norm="l2", ngram_range=(1, 2),
            stop_words="english", strip_accents="unicode", lowercase=True,
        )
        self._dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts: Sequence[str], **_: Any) -> np.ndarray:
        return self._vectorizer.transform(list(texts)).toarray().astype(np.float32)


def get_embedder(name: str, device: str = "cpu") -> Embedder:
    spec = resolve_spec(name)
    if spec.key == "hashing":
        return Embedder(spec, model=HashingModel(spec.dim))
    return Embedder(spec, device=device)
