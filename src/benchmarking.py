"""Reproducible experiments: chunking, embedding models, retrieval ablation, pipeline latency.

Every function returns plain dictionaries that are saved as JSON in `reports/data/`; the dashboard and
the report read ONLY those files, so every number on screen comes from a real run.

Experiment indexes live in `experiments/indexes/` and never touch the production `vector_store/`.
"""

from __future__ import annotations

import gc
import json
import platform
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import config
from .chunking import Chunk, ChunkConfig, build_chunks, chunk_statistics
from .data import file_sha256, load_documents
from .embeddings import Embedder, get_embedder, rss_mb
from .evaluation import Case, evaluate_retrieval, gate_analysis, latency_stats, load_ground_truth, verify_ground_truth
from .indexing import create_index, open_collection
from .retrieval import Retriever, SearchResult

INDEX_ROOT = config.EXPERIMENTS_DIR / "indexes"

DEFAULT_CHUNK_CONFIGS = [
    ChunkConfig("fixed", 180, 35),  # BASELINE: what the original Atlas used
    ChunkConfig("fixed", 100, 20),
    ChunkConfig("fixed", 150, 30),
    ChunkConfig("fixed", 200, 40),
    ChunkConfig("sentence", 100, 20),
    ChunkConfig("sentence", 150, 30),
    ChunkConfig("recursive", 100, 20),
    ChunkConfig("recursive", 150, 30),
    ChunkConfig("fixed", 150, 30, True),
    ChunkConfig("sentence", 150, 30, True),
    ChunkConfig("recursive", 150, 30, True),
]
BASELINE_NAME = "fixed-180-35"
CHUNKING_MODES = ("dense", "bm25", "hybrid+loc")
ABLATION_MODES = ("legacy", "dense", "bm25", "hybrid", "hybrid+loc")


# --------------------------------------------------------------------------------------- utilities
def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor() or "n/a",
        "python": sys.version.split()[0], "cpu_count": None, "ram_gb": None,
    }
    try:
        import psutil

        info["cpu_count"] = psutil.cpu_count(logical=True)
        info["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        pass
    for package in ("torch", "sentence_transformers", "chromadb", "numpy", "scikit-learn", "streamlit"):
        try:
            from importlib.metadata import version

            info[package] = version(package.replace("_", "-"))
        except Exception:
            info[package] = "not installed"
    return info


def save_json(name: str, payload: dict[str, Any]) -> Path:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "environment": environment_info(), **payload}
    path = config.RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return path


def release_chroma() -> None:
    """Drop Chroma's cached clients so experiment folders can be deleted (matters on Windows)."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    gc.collect()


def _fresh_experiment_dir(name: str) -> Path:
    path = INDEX_ROOT / name
    resolved = path.resolve()
    if INDEX_ROOT.resolve() not in resolved.parents:  # safety: only ever delete inside experiments/indexes
        raise ValueError("Refusing to delete a folder outside experiments/indexes")
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _prepare_cases(documents: list[dict[str, Any]]) -> list[Case]:
    cases = load_ground_truth()
    problems = verify_ground_truth(cases, documents)
    if problems:
        raise RuntimeError("Ground truth does not match the data:\n" + "\n".join(problems))
    return cases


def _token_stats(embedder: Embedder, chunks: Sequence[Chunk]) -> dict[str, Any]:
    """How many chunks exceed the model's input limit (the model silently truncates them)."""
    if embedder.spec.key == "hashing":
        return {"available": False}
    try:
        counts = embedder.count_tokens([c.embed_text for c in chunks])
    except Exception:
        return {"available": False}
    limit = embedder.spec.max_seq_length
    return {
        "available": True, "max_seq_length": limit, "mean_tokens": round(float(np.mean(counts)), 1),
        "max_tokens": int(max(counts)), "chunks_truncated": int(sum(1 for c in counts if c > limit)),
        "pct_truncated": round(100 * sum(1 for c in counts if c > limit) / len(counts), 1),
    }


def build_experiment_index(chunks: list[Chunk], embedder: Embedder, chunk_config: ChunkConfig, documents: list[dict[str, Any]], tag: str) -> tuple[Path, dict[str, Any]]:
    path = _fresh_experiment_dir(f"{embedder.spec.key}__{tag}")
    manifest = create_index(chunks, embedder, path, chunk_config, documents_count=len(documents),
                            data_sha256=file_sha256(), log=lambda *_: None)
    return path, manifest


def open_retriever(path: Path, manifest: dict[str, Any], embedder: Embedder) -> Retriever:
    return Retriever(open_collection(path, manifest["collection_name"]), embedder, cache_size=0)


# --------------------------------------------------------------------------------------- experiments
def run_chunking(embedder_key: str = "hashing", configs: Sequence[ChunkConfig] | None = None, repeats: int = 3,
                 log: Callable[[str], None] = print) -> dict[str, Any]:
    """Compare chunking strategies with ONE embedding model and the SAME questions."""
    documents = load_documents()
    cases = _prepare_cases(documents)
    embedder = get_embedder(embedder_key)
    embedder.load()
    results = []
    for chunk_config in configs or DEFAULT_CHUNK_CONFIGS:
        log(f"[chunking] {chunk_config.name} ...")
        t = time.perf_counter()
        chunks = build_chunks(documents, chunk_config)
        chunk_seconds = time.perf_counter() - t
        stats = chunk_statistics(chunks, documents, chunk_config)
        path, manifest = build_experiment_index(chunks, embedder, chunk_config, documents, chunk_config.name)
        retriever = open_retriever(path, manifest, embedder)
        retrieval = {}
        gate = {}
        for mode in CHUNKING_MODES:
            evaluation = evaluate_retrieval(retriever, cases, mode=mode, repeats=repeats)
            retrieval[mode] = {k: evaluation[k] for k in ("summary", "by_category", "latency", "stage_median_ms", "per_question")}
            if mode == "dense":
                gate = gate_analysis(evaluation["rows"])
        results.append({
            "name": chunk_config.name, "config": chunk_config.to_dict(), "is_baseline": chunk_config.name == BASELINE_NAME,
            "stats": stats, "lengths": [c.word_count for c in chunks], "chunking_seconds": round(chunk_seconds, 4),
            "index_timings_seconds": manifest["timings_seconds"], "tokens": _token_stats(embedder, chunks),
            "retrieval": retrieval, "gate_dense": gate,
        })
        del retriever
        release_chroma()
    return {"embedder": embedder.spec.key, "embedding_model": embedder.spec.model_name, "model_load_seconds": round(embedder.load_seconds, 3),
            "n_questions": len(cases), "repeats": repeats, "configs": results}


def _model_size(embedder: Embedder) -> dict[str, Any]:
    try:
        params = sum(p.numel() for p in embedder.model.parameters())
        return {"parameters_millions": round(params / 1e6, 1), "fp32_mb": round(params * 4 / 1e6, 1)}
    except Exception:
        return {"parameters_millions": embedder.spec.params_millions, "fp32_mb": None}


def run_embeddings(model_keys: Sequence[str], chunk_config: ChunkConfig, repeats: int = 3, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Compare embedding models with ONE chunking configuration and the SAME questions."""
    documents = load_documents()
    cases = _prepare_cases(documents)
    chunks = build_chunks(documents, chunk_config)
    results = []
    for key in model_keys:
        log(f"[embeddings] {key} ...")
        entry: dict[str, Any] = {"key": key}
        try:
            before = rss_mb()
            embedder = get_embedder(key)
            embedder.load()  # cold: includes the download on the very first run, so compare *warm* load below
            entry["load_seconds_first"] = round(embedder.load_seconds, 3)
            entry["load_rss_delta_mb"] = round(embedder.load_rss_delta_mb or (rss_mb() - before), 1)
            second = get_embedder(key)
            second.load()  # warm: files already cached on disk
            entry["load_seconds_warm"] = round(second.load_seconds, 3)
            del second
            gc.collect()
        except RuntimeError as error:
            entry.update({"status": "unavailable", "error": str(error)[:400]})
            results.append(entry)
            log(f"    skipped: {str(error)[:120]}")
            continue
        spec = embedder.spec
        entry.update({"status": "ok", "model_name": spec.model_name, "dimensions": embedder.dim,
                      "max_seq_length": spec.max_seq_length, "query_prefix": spec.query_prefix, "passage_prefix": spec.passage_prefix,
                      **_model_size(embedder)})
        path, manifest = build_experiment_index(chunks, embedder, chunk_config, documents, chunk_config.name)
        timings = manifest["timings_seconds"]
        entry["index_timings_seconds"] = timings
        entry["embedding_throughput_chunks_per_s"] = round(len(chunks) / max(timings["embedding"], 1e-9), 1)
        entry["index_rss_delta_mb"] = manifest["rss_delta_mb"]
        entry["tokens"] = _token_stats(embedder, chunks)
        questions = [c.question for c in cases]
        embedder.encode_queries(questions[:2])  # warm-up
        per_query = []
        for _ in range(max(1, repeats)):
            for q in questions:
                t = time.perf_counter()
                embedder.encode_queries([q])
                per_query.append((time.perf_counter() - t) * 1000)
        entry["query_embedding_latency"] = latency_stats(per_query)
        retriever = open_retriever(path, manifest, embedder)
        entry["retrieval"] = {}
        for mode in ("dense", "hybrid+loc"):
            evaluation = evaluate_retrieval(retriever, cases, mode=mode, repeats=repeats)
            entry["retrieval"][mode] = {k: evaluation[k] for k in ("summary", "by_category", "latency", "stage_median_ms")}
            if mode == "dense":
                entry["gate_dense"] = gate_analysis(evaluation["rows"], spec.default_threshold)
                entry["rows_dense"] = evaluation["rows"]
        entry["rss_after_mb"] = round(rss_mb(), 1)
        results.append(entry)
        del retriever
        release_chroma()
    return {"chunk_config": chunk_config.to_dict(), "chunks": len(chunks), "n_questions": len(cases), "repeats": repeats, "models": results}


def make_reranked_searcher(retriever: Retriever, model: Any, candidates: int = 12, k: int = 6) -> Callable[[str, list[str]], SearchResult]:
    """Cross-encoder reranking: score (question, chunk) pairs of the top candidates and re-sort them."""
    def search(query: str, carried: list[str]) -> SearchResult:
        result = retriever.search(query, k=candidates, mode="hybrid+loc", per_doc=2, locations=carried or None)
        t = time.perf_counter()
        scores = model.predict([(query, h.text) for h in result.hits])
        order = np.argsort(-np.asarray(scores))[:k]
        hits = [result.hits[i] for i in order]
        for rank, hit in enumerate(hits, start=1):
            hit.rank = rank
        timings = dict(result.timings)
        timings["rerank_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] += timings["rerank_ms"]
        return SearchResult(hits, result.locations, result.top_similarity, timings, "hybrid+loc+rerank", False, query)
    return search


def run_retrieval_ablation(embedder_key: str, chunk_config: ChunkConfig, repeats: int = 3, rerank_model: str | None = None,
                           log: Callable[[str], None] = print) -> dict[str, Any]:
    """Does hybrid search / location linking / reranking really help? Measure it."""
    documents = load_documents()
    cases = _prepare_cases(documents)
    chunks = build_chunks(documents, chunk_config)
    embedder = get_embedder(embedder_key)
    embedder.load()
    path, manifest = build_experiment_index(chunks, embedder, chunk_config, documents, f"{chunk_config.name}__ablation")
    retriever = open_retriever(path, manifest, embedder)
    rows = []
    for mode in ABLATION_MODES:
        log(f"[retrieval] {mode} ...")
        evaluation = evaluate_retrieval(retriever, cases, mode=mode, repeats=repeats)
        rows.append({"variant": mode, **{k: evaluation[k] for k in ("summary", "by_category", "latency", "stage_median_ms", "per_question")}})
    rows.append({"variant": "hybrid+loc (1 chunk/doc)", **{k: v for k, v in evaluate_retrieval(retriever, cases, mode="hybrid+loc", per_doc=1, repeats=repeats).items() if k in ("summary", "by_category", "latency", "stage_median_ms", "per_question")}})
    rerank: dict[str, Any] = {"model": rerank_model, "status": "not_run"}
    if rerank_model:
        try:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(rerank_model)
            evaluation = evaluate_retrieval(retriever, cases, searcher=make_reranked_searcher(retriever, model), repeats=repeats)
            rows.append({"variant": "hybrid+loc+rerank", **{k: evaluation[k] for k in ("summary", "by_category", "latency", "stage_median_ms", "per_question")}})
            rerank["status"] = "ok"
        except Exception as error:
            rerank = {"model": rerank_model, "status": "unavailable", "error": str(error)[:300]}
    del retriever
    release_chroma()
    return {"embedder": embedder.spec.key, "chunk_config": chunk_config.to_dict(), "n_questions": len(cases), "repeats": repeats,
            "variants": rows, "rerank": rerank}


def run_calibration(embedder_key: str, chunk_config: ChunkConfig, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Find the similarity threshold that best separates answerable from unanswerable questions."""
    documents = load_documents()
    cases = _prepare_cases(documents)
    embedder = get_embedder(embedder_key)
    embedder.load()
    chunks = build_chunks(documents, chunk_config)
    path, manifest = build_experiment_index(chunks, embedder, chunk_config, documents, f"{chunk_config.name}__calibration")
    retriever = open_retriever(path, manifest, embedder)
    evaluation = evaluate_retrieval(retriever, cases, mode="dense")
    analysis = gate_analysis(evaluation["rows"], embedder.spec.default_threshold)
    del retriever
    release_chroma()
    return {"embedder": embedder.spec.key, "chunk": chunk_config.name, "data_sha256": file_sha256(),
            "gate": analysis, "rows": evaluation["rows"]}


def measure_streamlit_startup(app: str = "app.py", port: int = 8599, timeout: float = 90.0) -> dict[str, Any]:
    """Seconds from launching `streamlit run` until the server answers its health check (no model loaded yet)."""
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app, "--server.headless", "true", "--server.port", str(port),
         "--browser.gatherUsageStats", "false"], cwd=config.BASE_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < timeout:
            try:
                with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1) as response:
                    if response.status == 200:
                        return {"server_ready_seconds": round(time.perf_counter() - start, 2)}
            except Exception:
                time.sleep(0.2)
        return {"server_ready_seconds": None, "error": "timeout"}
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def run_pipeline(store_path: Path | None = None, repeats: int = 3, with_gemini: bool = True, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Time each stage of answering a question on the *production* index (read-only)."""
    out: dict[str, Any] = {"index": str(store_path or config.VECTOR_STORE_PATH)}
    t = time.perf_counter()
    import chromadb  # noqa: F401
    try:
        import torch  # noqa: F401
        import sentence_transformers  # noqa: F401
    except ImportError:
        pass
    out["library_import_seconds"] = round(time.perf_counter() - t, 3)

    from chatbot import WikipediaRAGChatbot
    from .llm import make_prompt

    t = time.perf_counter()
    bot = WikipediaRAGChatbot(store_path=store_path)
    out["chatbot_init_seconds"] = round(time.perf_counter() - t, 3)
    out["embedding_model_load_seconds"] = round(bot.model_load_seconds, 3)
    out["index_open_and_bm25_seconds"] = round(bot.index_open_seconds, 3)
    out["chunks"] = bot.retriever.count
    out["embedding_model"] = bot.manifest.get("embedding_model")
    out["chunking"] = f"{bot.manifest.get('chunk_method')}-{bot.manifest.get('chunk_size')}-{bot.manifest.get('chunk_overlap')}"
    cases = [c for c in load_ground_truth()]
    first = bot.retriever.search(cases[0].question, k=config.TOP_K, mode=config.RETRIEVAL_MODE)
    out["first_query_cold_ms"] = round(first.timings["total_ms"], 2)
    bot.retriever._cache.clear()
    bot.retriever._cache_size = 0
    stages: dict[str, list[float]] = {}
    totals: list[float] = []
    for _ in range(repeats):
        for case in cases:
            res = bot.retriever.search(case.question, k=config.TOP_K, mode=config.RETRIEVAL_MODE)
            totals.append(res.timings["total_ms"])
            for name, value in res.timings.items():
                stages.setdefault(name, []).append(value)
            t = time.perf_counter()
            make_prompt(case.question, res.hits)
            stages.setdefault("context_ms", []).append((time.perf_counter() - t) * 1000)
    out["retrieval_warm"] = latency_stats(totals)
    out["stage_median_ms"] = {k: round(float(np.median(v)), 3) for k, v in stages.items()}
    if with_gemini and bot.llm_available:
        sample = [c.question for c in cases if c.answerable][:3]
        latencies = []
        for question in sample:
            result = bot.ask_detailed(question)
            if "llm_ms" in result["timings"]:
                latencies.append(result["timings"]["llm_ms"])
        out["gemini"] = {"status": "ok", "model": bot.gemini_model, "latency": latency_stats(latencies)}
    else:
        out["gemini"] = {"status": "skipped", "reason": "GEMINI_API_KEY not set or network unavailable"}
    return out
