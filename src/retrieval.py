"""Retrieval: dense search (ChromaDB) + BM25 + location linking, fused with Reciprocal Rank Fusion.

Modes (all benchmarked in `reports/retrieval_ablation.csv`):

* ``legacy``      - the original Atlas behaviour: dense top-K, then keep one chunk per document.
* ``dense``       - dense top-K with at most N chunks per document.
* ``bm25``        - keyword search only.
* ``hybrid``      - dense + BM25 fused with Reciprocal Rank Fusion (RRF).
* ``hybrid+loc``  - hybrid, plus extra ranked lists restricted to the countries named in the question
                    (found by matching the 239 known location names). For questions about populations/figures
                    each named country also contributes its population-table row. This guarantees that both
                    countries of a comparison question contribute evidence.
"""

from __future__ import annotations

import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

from .embeddings import EmbeddingProvider

RRF_K = 60
# Questions about figures should also see the table row of every country they name (see Retriever.search).
_TABLE_INTENT = re.compile(r"\b(popul\w*|people|inhabitants?|residents?|citizens|census|estimates?|figures?|how many)\b", re.I)
MODES = ("legacy", "dense", "bm25", "hybrid", "hybrid+loc")


class VectorCollection(Protocol):
    """Small Chroma-compatible boundary needed by the read-only retriever."""

    def get(
        self,
        *,
        ids: Sequence[str] | None = None,
        include: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def query(self, **kwargs: Any) -> dict[str, Any]: ...


# ------------------------------------------------------------------------------------ text helpers
def fold(text: str) -> str:
    """Lower-case and strip accents ('São Paulo' -> 'sao paulo')."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def tokenize(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return [t for t in re.findall(r"[a-z0-9]+", fold(text)) if t not in ENGLISH_STOP_WORDS]


# ------------------------------------------------------------------------------------ BM25
class BM25:
    """Okapi BM25 over a fixed corpus, stored as a sparse (documents x terms) weight matrix."""

    def __init__(self, corpus: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        from scipy import sparse

        tokenized = [tokenize(text) for text in corpus]
        self.vocab: dict[str, int] = {}
        rows, cols, values = [], [], []
        for doc_index, tokens in enumerate(tokenized):
            counts: dict[int, int] = {}
            for token in tokens:
                term = self.vocab.setdefault(token, len(self.vocab))
                counts[term] = counts.get(term, 0) + 1
            for term, count in counts.items():
                rows.append(doc_index)
                cols.append(term)
                values.append(count)
        n_docs = len(tokenized)
        lengths = np.array([len(t) for t in tokenized], dtype=np.float64)
        avg_len = lengths.mean() if n_docs else 1.0
        tf = sparse.csr_matrix((values, (rows, cols)), shape=(n_docs, len(self.vocab)), dtype=np.float64)
        doc_freq = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
        tf = tf.tocoo()
        denom = tf.data + k1 * (1 - b + b * lengths[tf.row] / avg_len)
        weights = self.idf[tf.col] * tf.data * (k1 + 1) / denom
        self.weights = sparse.csc_matrix((weights, (tf.row, tf.col)), shape=tf.shape)
        self.n_docs = n_docs

    def scores(self, query: str) -> np.ndarray:
        terms = sorted({self.vocab[t] for t in tokenize(query) if t in self.vocab})
        if not terms:
            return np.zeros(self.n_docs)
        return np.asarray(self.weights[:, terms].sum(axis=1)).ravel()


# ------------------------------------------------------------------------------------ location linking
_ALIASES = {"usa": "United States", "u s a": "United States", "u s": "United States", "uk": "United Kingdom",
            "uae": "United Arab Emirates", "drc": "Democratic Republic of the Congo",
            "czechia": "Czech Republic", "america": "United States"}


class LocationLinker:
    """Finds known country/territory names inside a question (longest names first)."""

    def __init__(self, locations: Iterable[str]) -> None:
        self.names: dict[str, str] = {}
        for location in set(locations):
            if not location:
                continue
            base = re.sub(r"\(.*?\)", " ", location)
            key = " ".join(re.findall(r"[a-z0-9]+", fold(base)))
            if key:
                self.names[key] = location
        present = set(self.names.values())
        for alias, target in _ALIASES.items():
            if target in present:
                self.names.setdefault(alias, target)
        self._ordered = sorted(self.names, key=lambda n: (-len(n), n))

    def find(self, text: str) -> list[str]:
        remaining = " " + " ".join(re.findall(r"[a-z0-9]+", fold(text))) + " "
        found: list[tuple[int, str]] = []
        for name in self._ordered:
            pattern = f" {name} "
            position = remaining.find(pattern)
            if position >= 0:
                found.append((position, self.names[name]))
                remaining = remaining.replace(pattern, " " + "_" * len(name) + " ")  # consume the match
        found.sort()
        unique: list[str] = []
        for _, location in found:
            if location not in unique:
                unique.append(location)
        return unique


_FOLLOW_UP_START = re.compile(r"^(and|also|what about|how about|why|its|their|it|that|this|those|these|they|compare)\b", re.I)


def resolve_followup(question: str, history: Sequence[dict[str, str]] | None, linker: LocationLinker) -> tuple[str, list[str]]:
    """Rewrite a follow-up question so retrieval knows which country it is about.

    Deterministic (no LLM call, so no extra latency): if the new question names no known location
    and looks like a follow-up, the locations of the previous turn are appended to the search query.
    """
    if linker.find(question) or not history:
        return question, []
    previous = history[-1]
    carried = linker.find(previous.get("question", "")) or linker.find(previous.get("answer", "")[:300])
    short = len(question.split()) <= 8
    if carried and (short or _FOLLOW_UP_START.match(question.strip())):
        return f"{question} ({', '.join(carried)})", carried
    return question, []


# ------------------------------------------------------------------------------------ retrieval
@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any]
    dense: float | None = None  # cosine similarity
    bm25: float | None = None
    score: float = 0.0  # fused score used for ranking
    rank: int = 0

    @property
    def similarity(self) -> float:
        return float(self.dense) if self.dense is not None else 0.0


@dataclass
class SearchResult:
    hits: list[Hit]
    locations: list[str]
    top_similarity: float
    timings: dict[str, float] = field(default_factory=dict)
    mode: str = "hybrid+loc"
    cached: bool = False
    search_query: str = ""


def doc_id_from_chunk_id(chunk_id: str) -> str:
    return chunk_id.rsplit("-chunk-", 1)[0]


class Retriever:
    """Reads a persisted Chroma collection (never writes to it)."""

    def __init__(
        self,
        collection: VectorCollection,
        embedder: EmbeddingProvider,
        cache_size: int = 32,
        where: dict[str, Any] | None = None,
    ) -> None:
        self.collection = collection
        self.embedder = embedder
        self.where = dict(where) if where else None
        get_options: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if self.where:
            get_options["where"] = self.where
        data = collection.get(**get_options)
        self.ids: list[str] = list(data["ids"])
        self.texts: list[str] = list(data["documents"])
        self.metas: list[dict[str, Any]] = [dict(m or {}) for m in data["metadatas"]]
        for chunk_id, meta in zip(self.ids, self.metas):
            meta.setdefault("doc_id", doc_id_from_chunk_id(chunk_id))
        self.index_of = {chunk_id: i for i, chunk_id in enumerate(self.ids)}
        self.count = len(self.ids)
        # BM25 sees the header (document title) too, matching what the dense model embedded.
        self.bm25 = BM25([f"{m.get('header', '')} {t}" for m, t in zip(self.metas, self.texts)])
        self.linker = LocationLinker(m.get("location", "") for m in self.metas)
        self._cache: OrderedDict[tuple, SearchResult] = OrderedDict()
        self._cache_size = cache_size

    # -- dense helpers --------------------------------------------------------------------------
    def _dense_query(self, vector: np.ndarray, n: int, where: dict | None = None) -> list[tuple[str, float]]:
        kwargs: dict[str, Any] = {"query_embeddings": [vector.tolist()], "n_results": max(1, min(n, self.count)), "include": ["distances"]}
        if self.where and where:
            kwargs["where"] = {"$and": [self.where, where]}
        elif self.where:
            kwargs["where"] = self.where
        elif where:
            kwargs["where"] = where
        result = self.collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        return [(i, 1.0 - float(d)) for i, d in zip(ids, distances)]  # cosine distance -> similarity

    def _similarity_of(self, ids: list[str], vector: np.ndarray) -> dict[str, float]:
        if not ids:
            return {}
        data = self.collection.get(ids=ids, include=["embeddings"])
        out = {}
        for chunk_id, emb in zip(data["ids"], data["embeddings"]):
            emb = np.asarray(emb, dtype=np.float32)
            out[chunk_id] = float(emb @ vector / (np.linalg.norm(emb) * np.linalg.norm(vector) + 1e-12))
        return out

    # -- main entry point -----------------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 6,
        mode: str = "hybrid+loc",
        per_doc: int = 2,
        candidates: int = 30,
        locations: Sequence[str] | None = None,
    ) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from {MODES}.")
        cache_key = (query.strip().casefold(), k, mode, per_doc, candidates, tuple(locations or ()))
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            hit = self._cache[cache_key]
            return SearchResult(hit.hits, hit.locations, hit.top_similarity, {"total_ms": 0.0}, hit.mode, True, hit.search_query)

        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        linked = list(locations) if locations else self.linker.find(query)

        dense_list: list[tuple[str, float]] = []
        vector: np.ndarray | None = None
        if mode != "bm25":
            t = time.perf_counter()
            vector = self.embedder.encode_queries([query])[0]
            timings["embed_query_ms"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            dense_list = self._dense_query(vector, candidates if mode != "legacy" else k)
            timings["dense_ms"] = (time.perf_counter() - t) * 1000

        bm25_scores: np.ndarray | None = None
        bm25_list: list[tuple[str, float]] = []
        if mode in {"bm25", "hybrid", "hybrid+loc"}:
            t = time.perf_counter()
            bm25_scores = self.bm25.scores(query)
            order = np.argsort(-bm25_scores)[:candidates]
            bm25_list = [(self.ids[i], float(bm25_scores[i])) for i in order if bm25_scores[i] > 0]
            timings["bm25_ms"] = (time.perf_counter() - t) * 1000

        loc_lists: list[list[tuple[str, float]]] = []
        if mode == "hybrid+loc" and linked and vector is not None:
            t = time.perf_counter()
            wants_table = bool(_TABLE_INTENT.search(query))
            for location in linked:
                loc_lists.append(self._dense_query(vector, 3, where={"location": location}))
                if wants_table:  # a population question: make sure this country's table row is a candidate
                    loc_lists.append(self._dense_query(vector, 1, where={"$and": [{"location": location}, {"document_type": "population_table"}]}))
            timings["location_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        dense_map = dict(dense_list)
        bm25_map = dict(bm25_list)
        if mode in {"legacy", "dense"}:
            ranking = [(cid, sim) for cid, sim in dense_list]
        elif mode == "bm25":
            ranking = bm25_list
        else:
            fused: dict[str, float] = {}
            for ranked in [dense_list, bm25_list, *loc_lists]:
                for rank, (cid, _) in enumerate(ranked, start=1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            ranking = sorted(fused.items(), key=lambda item: -item[1])
            for ranked in loc_lists:
                dense_map.update({cid: sim for cid, sim in ranked})

        # Limit repeated chunks from one document (legacy: exactly one, like the original code).
        limit = 1 if mode == "legacy" else per_doc
        chosen: list[tuple[str, float]] = []
        used: dict[str, int] = {}
        for cid, score in ranking:
            doc = self.metas[self.index_of[cid]].get("doc_id", doc_id_from_chunk_id(cid))
            if used.get(doc, 0) >= limit:
                continue
            used[doc] = used.get(doc, 0) + 1
            chosen.append((cid, score))
            if len(chosen) >= k:
                break
        timings["fuse_ms"] = (time.perf_counter() - t) * 1000

        if vector is not None:  # dense similarity for display / refusal gate, even for BM25-only hits
            missing = [cid for cid, _ in chosen if cid not in dense_map]
            dense_map.update(self._similarity_of(missing, vector))

        hits = []
        for rank, (cid, score) in enumerate(chosen, start=1):
            index = self.index_of[cid]
            hits.append(Hit(cid, self.metas[index]["doc_id"], self.texts[index], self.metas[index],
                            dense_map.get(cid), bm25_map.get(cid), float(score), rank))
        # Refusal gate input: best cosine similarity among everything the dense search returned.
        top_similarity = max([s for _, s in dense_list] + [h.similarity for h in hits] + [0.0]) if vector is not None else 0.0
        timings["total_ms"] = (time.perf_counter() - t_all) * 1000
        result = SearchResult(hits, linked, top_similarity, timings, mode, False, query)
        self._cache[cache_key] = result
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return result


def doc_ranking(hits: Sequence[Hit]) -> list[str]:
    """Collapse a chunk ranking into a document ranking (first occurrence wins)."""
    seen: list[str] = []
    for hit in hits:
        if hit.doc_id not in seen:
            seen.append(hit.doc_id)
    return seen
