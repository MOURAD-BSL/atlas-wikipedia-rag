"""Smoke evaluation for content-based recommendations using explicit relevance labels."""

from __future__ import annotations

import hashlib
import json
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import config
from .embeddings import get_embedder
from .knowledge import KnowledgeService
from .recommendations import ContentBasedRecommender, evaluate_recommendations
from .storage import SQLiteMetadataStore

DEFAULT_DATASET = config.BASE_DIR / "eval" / "recommendation_ground_truth.json"
DEFAULT_OUTPUT = config.RESULTS_DIR / "recommendation_smoke_hashing.json"


class RecommendationEvaluationError(ValueError):
    """A recommendation fixture is malformed or cannot be evaluated."""


def _load_fixture(path: str | Path) -> tuple[dict[str, Any], bytes, dict[str, Any], bytes]:
    fixture_path = Path(path).expanduser().resolve()
    try:
        raw_fixture = fixture_path.read_bytes()
        fixture = json.loads(raw_fixture.decode("utf-8"))
        if not isinstance(fixture, dict):
            raise RecommendationEvaluationError("The recommendation fixture must be a JSON object.")
        source_name = fixture.get("source_dataset")
        if not isinstance(source_name, str) or not source_name.strip() or Path(source_name).name != source_name:
            raise RecommendationEvaluationError("source_dataset must be a filename beside the recommendation fixture.")
        source_path = fixture_path.parent / source_name
        raw_sources = source_path.read_bytes()
        sources = json.loads(raw_sources.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError) as error:
        raise RecommendationEvaluationError("Could not load the recommendation fixture or its source documents.") from error
    if not isinstance(fixture, dict) or not isinstance(sources, dict):
        raise RecommendationEvaluationError("The recommendation fixture and source dataset must be JSON objects.")
    documents, profiles = sources.get("documents"), fixture.get("profiles")
    if not isinstance(documents, list) or not documents or not isinstance(profiles, list) or not profiles:
        raise RecommendationEvaluationError("The fixture needs documents and recommendation profiles.")
    source_ids: set[str] = set()
    filenames: set[str] = set()
    for source in documents:
        if not isinstance(source, dict):
            raise RecommendationEvaluationError("Each source document must be an object.")
        source_id, filename, text = source.get("source_id"), source.get("filename"), source.get("text")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
            raise RecommendationEvaluationError("Source document IDs must be unique non-empty strings.")
        if not isinstance(filename, str) or not filename.strip() or Path(filename).name != filename:
            raise RecommendationEvaluationError("Source filenames must be plain names without directories.")
        if filename.casefold() in filenames or not isinstance(text, str) or not text.strip():
            raise RecommendationEvaluationError("Source filenames must be unique and document text must be non-empty.")
        source_ids.add(source_id)
        filenames.add(filename.casefold())
    profile_ids: set[str] = set()
    for profile in profiles:
        if not isinstance(profile, dict):
            raise RecommendationEvaluationError("Each recommendation profile must be an object.")
        profile_id = profile.get("profile_id")
        interests, relevant = profile.get("interests"), profile.get("relevant_items")
        if (
            not isinstance(profile_id, str) or not profile_id.strip() or profile_id in profile_ids
            or not isinstance(interests, list) or not interests
            or any(not isinstance(item, str) or not item.strip() for item in interests)
            or not isinstance(relevant, list) or not relevant
            or any(item not in source_ids for item in relevant)
        ):
            raise RecommendationEvaluationError("Each profile needs interests and known relevant item IDs.")
        profile_ids.add(profile_id)
    return fixture, raw_fixture, sources, raw_sources


def run_recommendation_evaluation(
    dataset_path: str | Path = DEFAULT_DATASET,
    *,
    embedding_model: str = "hashing",
    modes: Sequence[str] = ("dense", "bm25", "hybrid"),
    k: int = 3,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Compare dense, BM25, and hybrid content ranking on a transparent synthetic fixture."""
    if type(k) is not int or not 1 <= k <= 20:
        raise ValueError("k must be between 1 and 20.")
    fixture, raw_fixture, source_data, raw_sources = _load_fixture(dataset_path)
    selected_modes = tuple(dict.fromkeys(modes))
    allowed_modes = {"dense", "bm25", "hybrid"}
    if not selected_modes or any(mode not in allowed_modes for mode in selected_modes):
        raise ValueError(f"modes must be selected from {sorted(allowed_modes)}.")

    embedder = get_embedder(embedding_model)
    id_to_source: dict[str, str] = {}
    profile_results: dict[str, dict[str, Any]] = {}
    latencies: dict[str, list[float]] = {mode: [] for mode in selected_modes}

    with tempfile.TemporaryDirectory(prefix="atlas-recommendation-eval-") as scratch:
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
        owner_id = "recommendation-evaluation-fixture"
        collection = service.create_collection(owner_id, str(fixture.get("dataset_id", "Recommendation Fixture"))[:120])
        catalog_source_ids: set[str] = set()
        for source in source_data["documents"]:
            document = service.ingest(owner_id, collection.id, source["filename"], source["text"].encode("utf-8"))
            if document.index_status != "indexed":
                raise RuntimeError(f"Fixture document '{source['source_id']}' was not indexed.")
            id_to_source[document.id] = source["source_id"]
            catalog_source_ids.add(source["source_id"])
        recommender = ContentBasedRecommender(service)

        for mode in selected_modes:
            rows: list[dict[str, Any]] = []
            for profile in fixture["profiles"]:
                started = time.perf_counter()
                result = recommender.recommend(
                    owner_id,
                    [collection.id],
                    profile["interests"],
                    top_k=k,
                    mode=mode,
                )
                latencies[mode].append((time.perf_counter() - started) * 1000)
                ranked = [id_to_source[item.document_id] for item in result.recommendations]
                topic_map = {
                    id_to_source[item.document_id]: item.matched_interests
                    for item in result.recommendations
                }
                metrics = evaluate_recommendations(
                    ranked,
                    profile["relevant_items"],
                    sorted(catalog_source_ids),
                    k=k,
                    matched_topics=topic_map,
                )
                rows.append({
                    "profile_id": profile["profile_id"],
                    "ranked_items": ranked,
                    "relevant_items": sorted(profile["relevant_items"]),
                    "metrics": metrics,
                })
            metric_names = list(rows[0]["metrics"])
            profile_results[mode] = {
                "mean_metrics": {
                    name: round(statistics.fmean(row["metrics"][name] for row in rows), 4)
                    for name in metric_names
                },
                "per_profile": rows,
                "latency_ms": {
                    "mean": round(statistics.fmean(latencies[mode]), 2),
                    "median": round(statistics.median(latencies[mode]), 2),
                },
            }

    report = {
        "schema_version": 1,
        "dataset_id": str(fixture.get("dataset_id", "recommendation-fixture")),
        "dataset_sha256": hashlib.sha256(raw_fixture + raw_sources).hexdigest(),
        "dataset_description": str(fixture.get("description", "")),
        "document_count": len(source_data["documents"]),
        "profile_count": len(fixture["profiles"]),
        "embedding_key": embedder.spec.key,
        "embedding_model": embedder.spec.model_name,
        "embedding_note": embedder.spec.note,
        "retrieval_k": k,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results_by_mode": profile_results,
        "limitations": [
            "This synthetic smoke fixture validates ranking and metric code; it is not a representative quality benchmark.",
            "The profiles and relevance labels are hand-authored evaluation cases, not observed users or behavior.",
            "The default hashing embedder is lexical and is not a semantic embedding model.",
            "Collaborative filtering, user-to-user similarity, and online personalization are not evaluated.",
        ],
    }
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(destination)
    return report
