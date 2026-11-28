"""Offline evaluation for retrieval of question-relevant audio transcript passages."""

from __future__ import annotations

import hashlib
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .audio_retrieval import rank_text_passages
from .evaluation import latency_stats, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


class AudioEvaluationError(ValueError):
    """A labeled audio transcript retrieval fixture is invalid."""


def _load_fixture(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
        dataset = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AudioEvaluationError(f"Could not read audio evaluation fixture: {path}") from error
    queries = dataset.get("queries") if isinstance(dataset, dict) else None
    if not isinstance(queries, list) or not queries:
        raise AudioEvaluationError("The audio evaluation fixture needs a non-empty queries list.")
    seen_queries: set[str] = set()
    for query in queries:
        if not isinstance(query, dict):
            raise AudioEvaluationError("Each audio evaluation query must be an object.")
        query_id, question = query.get("query_id"), query.get("question")
        passages, relevant = query.get("passages"), query.get("relevant_passage_ids")
        if not isinstance(query_id, str) or not query_id.strip() or query_id in seen_queries:
            raise AudioEvaluationError("Audio query IDs must be unique non-empty strings.")
        seen_queries.add(query_id)
        if not isinstance(question, str) or not question.strip():
            raise AudioEvaluationError(f"Audio query '{query_id}' has no question.")
        if not isinstance(passages, list) or not passages:
            raise AudioEvaluationError(f"Audio query '{query_id}' needs transcript passages.")
        passage_ids: set[str] = set()
        for passage in passages:
            if not isinstance(passage, dict):
                raise AudioEvaluationError("Each transcript passage must be an object.")
            passage_id, text = passage.get("passage_id"), passage.get("text")
            if not isinstance(passage_id, str) or not passage_id.strip() or passage_id in passage_ids:
                raise AudioEvaluationError(f"Audio query '{query_id}' has duplicate or invalid passage IDs.")
            if not isinstance(text, str) or not text.strip():
                raise AudioEvaluationError(f"Audio query '{query_id}' contains an empty transcript passage.")
            passage_ids.add(passage_id)
        if (
            not isinstance(relevant, list)
            or not relevant
            or any(not isinstance(passage_id, str) or passage_id not in passage_ids for passage_id in relevant)
        ):
            raise AudioEvaluationError(f"Audio query '{query_id}' must label known relevant transcript passages.")
    return dataset, raw


def run_audio_retrieval_evaluation(
    dataset_path: str | Path = config.BASE_DIR / "eval" / "audio_transcript_retrieval_ground_truth.json",
    *,
    k: int = 3,
    repeats: int = 3,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure BM25 ranking of known transcript passages and optionally write a JSON report."""
    if type(k) is not int or not 1 <= k <= 20 or type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("k and repeats must be between 1 and 20.")
    dataset_file = Path(dataset_path).expanduser()
    dataset, raw_dataset = _load_fixture(dataset_file)
    per_query = []
    latencies: list[float] = []
    warmup_query = dataset["queries"][0]
    warmup_started = time.perf_counter()
    rank_text_passages(
        warmup_query["question"],
        [passage["text"] for passage in warmup_query["passages"]],
        top_k=min(k, len(warmup_query["passages"])),
    )
    warmup_ms = (time.perf_counter() - warmup_started) * 1000
    for query in dataset["queries"]:
        passages = query["passages"]
        ids = [passage["passage_id"] for passage in passages]
        texts = [passage["text"] for passage in passages]
        ranked_ids: list[str] = []
        for _ in range(repeats):
            started = time.perf_counter()
            ranked = rank_text_passages(query["question"], texts, top_k=min(k, len(texts)))
            latencies.append((time.perf_counter() - started) * 1000)
            ranked_ids = [ids[item.chunk_index] for item in ranked]
        relevant = set(query["relevant_passage_ids"])
        per_query.append({
            "query_id": query["query_id"],
            "ranked_passage_ids": ranked_ids,
            "relevant_passage_ids": sorted(relevant),
            f"recall@{k}": recall_at_k(ranked_ids, relevant, k),
            f"precision@{k}": precision_at_k(ranked_ids, relevant, k),
            f"ndcg@{k}": ndcg_at_k(ranked_ids, relevant, k),
            "mrr": reciprocal_rank(ranked_ids, relevant),
        })
    metric_names = [f"recall@{k}", f"precision@{k}", f"ndcg@{k}", "mrr"]
    report = {
        "schema_version": 1,
        "dataset_id": str(dataset.get("dataset_id", dataset_file.stem)),
        "dataset_sha256": hashlib.sha256(raw_dataset).hexdigest(),
        "dataset_description": str(dataset.get("description", "")),
        "retriever": "BM25",
        "query_count": len(per_query),
        "passage_count": sum(len(query["passages"]) for query in dataset["queries"]),
        "retrieval_k": k,
        "repeats_per_query": repeats,
        "metrics": {
            metric: round(statistics.fmean(row[metric] for row in per_query), 4)
            for metric in metric_names
        },
        "warmup_ms": round(warmup_ms, 3),
        "latency": latency_stats(latencies),
        "per_query": per_query,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limitations": [
            "This synthetic smoke fixture is not a representative audio corpus; it validates the metric pipeline only.",
            "This evaluates BM25 passage ranking, not speech recognition accuracy, answer correctness, or citation faithfulness.",
            "The evaluation passages are already segmented; production transcript chunking is exercised separately by the Audio Agent tests.",
        ],
    }
    destination = Path(output_path).expanduser() if output_path is not None else config.RESULTS_DIR / "audio_retrieval_smoke.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(destination)
    return report
