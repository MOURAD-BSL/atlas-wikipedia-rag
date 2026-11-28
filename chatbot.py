"""Atlas RAG engine: retrieve evidence from ChromaDB, then let Gemini answer from it only.

Used by the Streamlit app (`app.py`) and the terminal chat (`python chatbot.py`).

Pipeline per question (each stage is timed and returned in `result["timings"]`):
  follow-up resolution -> embed question -> dense + BM25 + location search -> refusal gate
  -> prompt building -> Gemini -> citation checks
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

from src import config
from src.config import REFUSAL
from src.data import file_sha256
from src.embeddings import SPECS, EmbeddingProvider, get_embedder
from src.evaluation import verify_citations
from src.indexing import manifest_embedding_spec, open_collection, read_manifest
from src.llm import GeminiGenerator, LLMError, TextGenerationProvider, make_prompt
from src.retrieval import Retriever, VectorCollection, resolve_followup

__all__ = ["WikipediaRAGChatbot", "REFUSAL"]


class WikipediaRAGChatbot:
    """Loads the persistent index once and answers questions with citations."""

    def __init__(
        self,
        store_path: Path | None = None,
        generator: TextGenerationProvider | None = None,
        embedder: EmbeddingProvider | None = None,
        collection: VectorCollection | None = None,
    ) -> None:
        self.store_path = Path(store_path or config.VECTOR_STORE_PATH)
        self.manifest = read_manifest(self.store_path)
        if not self.store_path.exists() or not self.manifest:
            raise FileNotFoundError("The vector store is missing. Run `python build_index.py` first.")

        spec = manifest_embedding_spec(self.manifest)
        if embedder is None:
            self._configure_threads()
            embedder = get_embedder(spec.key if spec.key in SPECS else spec.model_name)
        self.embedder = embedder
        # The index and the query model MUST match: the retriever always uses the model from the manifest.
        t0 = time.perf_counter()
        self.embedder.load()
        self.model_load_seconds = time.perf_counter() - t0
        recorded_dim = int(self.manifest.get("embedding_dim") or 0)
        if recorded_dim and self.embedder.dim and recorded_dim != self.embedder.dim:
            raise RuntimeError(
                f"The index was built with {self.manifest.get('embedding_model')} ({recorded_dim} dimensions) but the loaded "
                f"model has {self.embedder.dim}. Run `python build_index.py --rebuild`."
            )

        t0 = time.perf_counter()
        try:
            collection = collection if collection is not None else open_collection(
                self.store_path, self.manifest.get("collection_name", config.COLLECTION_NAME),
            )
        except Exception as error:
            raise RuntimeError("The Chroma collection was not found. Run `python build_index.py --rebuild`.") from error
        self.retriever = Retriever(collection, self.embedder, cache_size=config.RETRIEVAL_CACHE_SIZE)
        self.index_open_seconds = time.perf_counter() - t0
        if self.retriever.count < 1:
            raise RuntimeError("The Chroma collection is empty. Run `python build_index.py --rebuild`.")

        self.threshold = (
            config.MIN_SIMILARITY_OVERRIDE if config.MIN_SIMILARITY_OVERRIDE is not None
            else float(self.manifest.get("similarity_threshold", spec.default_threshold))
        )
        self.warnings: list[str] = []
        try:
            if self.manifest.get("data_sha256") and self.manifest["data_sha256"] != file_sha256():
                self.warnings.append("The scraped data changed after this index was built. Run `python build_index.py --rebuild`.")
        except OSError:
            pass
        if not self.manifest.get("threshold_calibrated", True):
            self.warnings.append("The refusal threshold for this embedding model has not been calibrated (see README, 'Calibration').")

        self.generator = generator if generator is not None else self._make_generator()
        self.history: list[dict[str, str]] = []

    # ------------------------------------------------------------------ setup helpers
    @staticmethod
    def _configure_threads() -> None:
        try:
            import torch

            torch.set_num_threads(max(1, min(4, int(os.getenv("TORCH_NUM_THREADS", "4")))))
        except Exception:
            pass

    @staticmethod
    def _make_generator() -> TextGenerationProvider | None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key.casefold() in {"your_gemini_api_key_here", "your_api_key_here"}:
            return None
        try:
            return GeminiGenerator(api_key=api_key)
        except Exception:
            return None

    @property
    def llm_available(self) -> bool:
        return self.generator is not None

    @property
    def gemini_model(self) -> str:
        return getattr(self.generator, "_active_model", config.GEMINI_MODEL) if self.generator else config.GEMINI_MODEL

    def warmup(self) -> float:
        """Run one throw-away query so the first real question is not slower (returns milliseconds)."""
        start = time.perf_counter()
        self.retriever.search("warm-up query", k=1, mode="dense")
        return (time.perf_counter() - start) * 1000

    # ------------------------------------------------------------------ main API
    def ask_detailed(
        self, question: str, history: list[dict[str, str]] | None = None, *, top_k: int | None = None, mode: str | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Return answer, sources (with citation flags), refusal status, timings and warnings."""
        started = time.perf_counter()
        question = question.strip()
        if not question:
            return self._result("Please enter a question.", [], True, "empty", {}, [])
        history = history or []

        # 1) retrieve
        if on_stage:
            on_stage("retrieving")
        search_query, carried = resolve_followup(question, history, self.retriever.linker)
        search = self.retriever.search(
            search_query, k=top_k or config.TOP_K, mode=mode or config.RETRIEVAL_MODE,
            per_doc=config.MAX_CHUNKS_PER_DOC, locations=carried or None,
        )
        timings = dict(search.timings)
        timings["retrieval_ms"] = search.timings.get("total_ms", 0.0)  # local retrieval only (no LLM)
        info = {"search_query": search_query, "locations": search.locations, "top_similarity": round(search.top_similarity, 4),
                "threshold": self.threshold, "cached": search.cached}

        # 2) refusal gate: nothing similar enough in the knowledge base
        if not search.hits or search.top_similarity < self.threshold:
            timings["total_ms"] = (time.perf_counter() - started) * 1000
            return self._result(REFUSAL, search.hits, True, "refused_low_similarity", timings, [], info, answer_used=False)

        # 3) no LLM configured/reachable -> still useful: show the evidence
        if not self.llm_available:
            timings["total_ms"] = (time.perf_counter() - started) * 1000
            message = ("Gemini is not configured (GEMINI_API_KEY is missing), so no answer was generated. "
                       "These are the most relevant passages from the scraped data.")
            return self._result(message, search.hits, False, "retrieval_only", timings, [], info, answer_used=False)

        # 4) generate
        if on_stage:
            on_stage("generating")
        t = time.perf_counter()
        prompt = make_prompt(question, search.hits, history)
        timings["context_ms"] = (time.perf_counter() - t) * 1000
        try:
            generation = self.generator.generate(prompt)
        except LLMError as error:
            timings["total_ms"] = (time.perf_counter() - started) * 1000
            info["llm_error"] = str(error)
            message = f"{error}\n\nThe most relevant passages from the scraped data are shown below."
            return self._result(message, search.hits, False, "retrieval_only", timings, [], info, answer_used=False)
        timings["llm_ms"] = generation.latency_ms
        info.update({"model_used": generation.model_used, "llm_attempts": generation.attempts,
                     "fallback_model_used": generation.fallback_used, "truncated": generation.truncated})

        answer = generation.text or REFUSAL
        is_refusal = REFUSAL.casefold() in answer.casefold()
        warnings: list[str] = []
        if generation.truncated:
            warnings.append("The answer was cut off by the output-token limit.")
        timings["total_ms"] = (time.perf_counter() - started) * 1000
        return self._result(answer, search.hits, is_refusal, "refused_by_model" if is_refusal else "generated", timings, warnings, info)

    def _result(self, answer: str, hits: list, is_refusal: bool, status: str, timings: dict, warnings: list[str],
                info: dict | None = None, answer_used: bool = True) -> dict[str, Any]:
        sources = []
        for index, hit in enumerate(hits, start=1):
            meta = hit.metadata
            sources.append({
                "index": index, "doc_id": hit.doc_id, "chunk_id": hit.chunk_id,
                "title": meta.get("source_title", "Wikipedia"), "url": meta.get("source_url", ""),
                "document_title": meta.get("document_title", ""), "document_type": meta.get("document_type", "article"),
                "location": meta.get("location", ""), "similarity": float(hit.similarity), "bm25": hit.bm25,
                "preview": hit.text[:360], "text": hit.text, "cited": False,
            })
        checks = {"cited": [], "invalid_citations": [], "unsupported_numbers": []}
        if answer_used and not is_refusal and sources:
            checks = verify_citations(answer, sources)
            for source in sources:
                source["cited"] = source["index"] in checks["cited"]
            if checks["invalid_citations"]:
                warnings.append(f"The answer cites sources that do not exist: {checks['invalid_citations']}.")
            if not checks["cited"]:
                warnings.append("The answer contains no source citations.")
            if checks["unsupported_numbers"]:
                warnings.append("Numbers not found verbatim in the sources (may be computed): " + ", ".join(checks["unsupported_numbers"][:6]))
        return {
            "answer": answer, "sources": sources, "is_refusal": is_refusal, "status": status,
            "answer_used_sources": answer_used, "timings": {k: round(v, 2) for k, v in timings.items()},
            "warnings": warnings, "checks": checks, **(info or {}),
        }

    def ask(self, question: str) -> str:
        """Terminal interface retained for the assignment."""
        result = self.ask_detailed(question, self.history)
        answer = result["answer"]
        if result["sources"] and result["answer_used_sources"] and not result["is_refusal"]:
            lines = ["\n\nSources retrieved:"]
            for source in result["sources"]:
                mark = "*" if source["cited"] else " "
                lines.append(f"{mark}[{source['index']}] {source['title']} ({source['document_type']}) - {source['url']} "
                             f"(similarity: {source['similarity']:.3f})")
            answer += "\n" + "\n".join(lines) + "\n(* = cited in the answer)"
        self.history.append({"question": question.strip(), "answer": result["answer"]})
        print("\n" + answer + "\n")
        return answer


def main() -> None:
    try:
        chatbot = WikipediaRAGChatbot()
    except Exception as error:
        raise SystemExit(str(error)) from error
    print("ATLAS | Agentic, Multimodal Knowledge & Intelligence Platform")
    if not chatbot.llm_available:
        print("(GEMINI_API_KEY not set: showing retrieved passages only.)")
    print("Ask questions about the scraped Wikipedia data. Type 'exit' to stop.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.casefold() in {"exit", "quit"}:
            print("Goodbye.")
            break
        chatbot.ask(question)


if __name__ == "__main__":
    main()
