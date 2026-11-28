"""Reproducible document-ingestion and retrieval evaluation for labeled fixtures."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import config
from .embeddings import get_embedder
from .evaluation import latency_stats, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from .knowledge import KnowledgeService
from .storage import SQLiteMetadataStore

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")


class DocumentEvaluationError(ValueError):
    """A labeled document retrieval evaluation dataset is invalid."""


def _read_dataset(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        dataset = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DocumentEvaluationError(f"Could not read evaluation dataset: {path}") from error
    if not isinstance(dataset, dict):
        raise DocumentEvaluationError("The evaluation dataset must be a JSON object.")
    documents, queries = dataset.get("documents"), dataset.get("queries")
    if not isinstance(documents, list) or not documents or not isinstance(queries, list) or not queries:
        raise DocumentEvaluationError("The dataset needs non-empty documents and queries lists.")
    source_ids: set[str] = set()
    filenames: set[str] = set()
    for document in documents:
        if not isinstance(document, dict):
            raise DocumentEvaluationError("Each document entry must be an object.")
        source_id, filename, text = document.get("source_id"), document.get("filename"), document.get("text")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
            raise DocumentEvaluationError("Document source IDs must be unique non-empty strings.")
        if not isinstance(filename, str) or not filename.strip() or Path(filename).name != filename:
            raise DocumentEvaluationError("Document filenames must be plain filenames without directory paths.")
        if filename.casefold() in filenames or not isinstance(text, str) or not text.strip():
            raise DocumentEvaluationError("Filenames must be unique and document text cannot be empty.")
        source_ids.add(source_id)
        filenames.add(filename.casefold())
    query_ids: set[str] = set()
    for query in queries:
        if not isinstance(query, dict):
            raise DocumentEvaluationError("Each query entry must be an object.")
        query_id, question = query.get("query_id"), query.get("question")
        relevant = query.get("relevant_sources")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in query_ids:
            raise DocumentEvaluationError("Query IDs must be unique non-empty strings.")
        if not isinstance(question, str) or not question.strip():
            raise DocumentEvaluationError(f"Query '{query_id}' has no question.")
        if not isinstance(relevant, list) or not relevant or any(source not in source_ids for source in relevant):
            raise DocumentEvaluationError(f"Query '{query_id}' references an unknown or empty relevant source list.")
        query_ids.add(query_id)
    return dataset, raw


def run_document_retrieval_evaluation(
    dataset_path: str | Path = config.BASE_DIR / "eval" / "document_retrieval_ground_truth.json",
    *,
    embedding_model: str = "hashing",
    modes: Sequence[str] = RETRIEVAL_MODES,
    k: int = 3,
    repeats: int = 3,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure source ranking over an uploaded-document fixture and optionally save JSON results.

    The default hashing embedder is a deterministic offline lexical baseline. Use a registered
    semantic embedding model for a semantic-search experiment. Generation is intentionally absent:
    this benchmark measures extraction-to-retrieval, not answer quality or citation faithfulness.
    """
    dataset_file = Path(dataset_path).expanduser()
    dataset, raw_dataset = _read_dataset(dataset_file)
    selected_modes = tuple(dict.fromkeys(modes))
    if not selected_modes or any(mode not in RETRIEVAL_MODES for mode in selected_modes):
        raise ValueError(f"modes must be selected from {RETRIEVAL_MODES}.")
    if k < 1 or k > 20 or repeats < 1 or repeats > 20:
        raise ValueError("k and repeats must be between 1 and 20.")

    embedder = get_embedder(embedding_model)
    ingestion_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="atlas-document-eval-") as scratch:
        workdir = Path(scratch)
        import chromadb
        from chromadb.config import Settings

        service = KnowledgeService(
            metadata_store=SQLiteMetadataStore(workdir / "metadata.sqlite3"),
            embedder=embedder,
            vector_path=workdir / "vectors",
            document_path=workdir / "documents",
            retrieval_cache_size=0,
            vector_client=chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False)),
        )
        owner_id = "evaluation-fixture"
        collection = service.create_collection(owner_id, str(dataset.get("dataset_id", "Evaluation"))[:120])
        id_to_source: dict[str, str] = {}
        for source in dataset["documents"]:
            document = service.ingest(
                owner_id, collection.id, source["filename"], source["text"].encode("utf-8"),
            )
            if document.index_status != "indexed":
                raise RuntimeError(f"Evaluation fixture source '{source['source_id']}' was not indexed.")
            id_to_source[document.id] = source["source_id"]
        ingestion_seconds = time.perf_counter() - ingestion_started
        embedder.load()

        per_mode: dict[str, dict[str, Any]] = {}
        for mode in selected_modes:
            service.search(owner_id, collection.id, "evaluation warmup", top_k=k, mode=mode)
            rows: list[dict[str, Any]] = []
            latencies: list[float] = []
            for query in dataset["queries"]:
                last_result = None
                for _ in range(repeats):
                    last_result = service.search(
                        owner_id, collection.id, query["question"], top_k=k, mode=mode,
                    )
                    latencies.append(last_result.timings.get("total_ms", 0.0))
                assert last_result is not None
                ranked_ids: list[str] = []
                seen: set[str] = set()
                for hit in last_result.hits:
                    source_id = id_to_source.get(hit.doc_id)
                    if source_id and source_id not in seen:
                        ranked_ids.append(source_id)
                        seen.add(source_id)
                relevant = set(query["relevant_sources"])
                rows.append({
                    "query_id": query["query_id"],
                    "ranked_sources": ranked_ids,
                    "relevant_sources": sorted(relevant),
                    f"recall@{k}": recall_at_k(ranked_ids, relevant, k),
                    f"precision@{k}": precision_at_k(ranked_ids, relevant, k),
                    f"ndcg@{k}": ndcg_at_k(ranked_ids, relevant, k),
                    "mrr": reciprocal_rank(ranked_ids, relevant),
                })
            metric_names = [f"recall@{k}", f"precision@{k}", f"ndcg@{k}", "mrr"]
            per_mode[mode] = {
                "metrics": {
                    metric: round(statistics.fmean(row[metric] for row in rows), 4)
                    for metric in metric_names
                },
                "latency": latency_stats(latencies),
                "per_query": rows,
            }

        report = {
            "schema_version": 1,
            "dataset_id": str(dataset.get("dataset_id", dataset_file.stem)),
            "dataset_sha256": hashlib.sha256(raw_dataset).hexdigest(),
            "dataset_description": str(dataset.get("description", "")),
            "document_count": len(dataset["documents"]),
            "query_count": len(dataset["queries"]),
            "embedding_key": embedder.spec.key,
            "embedding_model": embedder.spec.model_name,
            "embedding_note": embedder.spec.note,
            "retrieval_k": k,
            "repeats_per_query": repeats,
            "retrieval_only": True,
            "ingestion_seconds": round(ingestion_seconds, 3),
            "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "results_by_mode": per_mode,
            "limitations": [
                "This synthetic smoke fixture validates the metric pipeline; it is not a representative corpus benchmark.",
                "The default hashing embedder is lexical and is not a semantic model.",
                "No generation, citation faithfulness, OCR quality, or extraction precision/recall is measured.",
            ],
        }

    if output_path is not None:
        destination = Path(output_path).expanduser()
    else:
        safe_model = embedder.spec.key.replace("/", "_")
        dataset_id = str(dataset.get("dataset_id", dataset_file.stem)).casefold()
        dataset_label = dataset_id.removeprefix("atlas-document-retrieval-").removesuffix("-v1")
        dataset_label = re.sub(r"[^a-z0-9]+", "_", dataset_label).strip("_") or dataset_file.stem
        destination = config.RESULTS_DIR / f"document_retrieval_{dataset_label}_{safe_model}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(destination)
    return report
