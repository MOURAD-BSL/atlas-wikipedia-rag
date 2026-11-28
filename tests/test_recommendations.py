import json

import pytest

from src.embeddings import get_embedder
from src.knowledge import KnowledgeService
from src.recommendation_evaluation import run_recommendation_evaluation
from src.recommendations import (
    ContentBasedRecommender,
    RecommendationInputError,
    evaluate_recommendations,
    parse_interests,
    topic_diversity,
)
from src.storage import SQLiteMetadataStore


def _service(tmp_path):
    service = KnowledgeService(
        metadata_store=SQLiteMetadataStore(tmp_path / "metadata.sqlite3"),
        embedder=get_embedder("hashing"),
        vector_path=tmp_path / "vectors",
        document_path=tmp_path / "documents",
    )
    collection = service.create_collection("alice", "Learning")
    neural = service.ingest(
        "alice", collection.id, "neural-networks.txt",
        b"A neural network contains connected layers. Backpropagation updates weights during training.",
    )
    service.ingest(
        "alice", collection.id, "retrieval.txt",
        b"Hybrid retrieval combines semantic vectors and BM25 keyword ranking.",
    )
    return service, collection, neural


def test_content_recommender_ranks_real_collection_documents_and_explains_match(tmp_path):
    service, collection, neural = _service(tmp_path)
    recommender = ContentBasedRecommender(service)

    result = recommender.recommend(
        "alice", [collection.id], ["neural network training", "backpropagation"], top_k=2,
    )

    assert result.recommendations
    assert result.recommendations[0].document_id == neural.id
    assert result.recommendations[0].matched_interests
    assert "semantic similarity" in result.recommendations[0].explanation
    assert result.recommendations[0].evidence_preview
    assert result.catalog_size == 2
    assert 0 <= result.recommendations[0].score <= 1


def test_recommendations_remain_owner_scoped_and_validate_profile_limits(tmp_path):
    service, collection, _ = _service(tmp_path)
    recommender = ContentBasedRecommender(service)

    with pytest.raises(LookupError, match="Collection not found"):
        recommender.recommend("bob", [collection.id], ["neural networks"])
    with pytest.raises(RecommendationInputError, match="at least one"):
        recommender.recommend("alice", [collection.id], [])
    with pytest.raises(RecommendationInputError, match="at most 3"):
        recommender.recommend("alice", [collection.id] * 4, ["neural networks"])
    with pytest.raises(RecommendationInputError, match="top_k"):
        recommender.recommend("alice", [collection.id], ["neural networks"], top_k=21)


def test_interest_parser_deduplicates_and_caps_topics():
    assert parse_interests("computer vision, Deep Learning\ncomputer vision") == ["computer vision", "Deep Learning"]
    with pytest.raises(RecommendationInputError, match="no more than 10"):
        parse_interests(", ".join(f"topic {index}" for index in range(11)))
    with pytest.raises(RecommendationInputError, match="100 characters or fewer"):
        parse_interests("x" * 101)


def test_recommendation_metrics_compute_precision_recall_ndcg_coverage_and_diversity():
    metrics = evaluate_recommendations(
        ["neural", "retrieval"],
        ["neural"],
        ["neural", "retrieval", "analytics"],
        k=2,
        matched_topics={"neural": ["deep learning"], "retrieval": ["semantic search"]},
    )

    assert metrics == {
        "precision_at_k": 0.5,
        "recall_at_k": 1.0,
        "ndcg_at_k": 1.0,
        "catalog_coverage": 0.6667,
        "topic_diversity": 1.0,
    }
    assert topic_diversity([["vision"], ["vision"]]) == 0.0


def test_recommendation_evaluation_runner_writes_transparent_smoke_report(tmp_path):
    output = tmp_path / "recommendation-smoke.json"

    report = run_recommendation_evaluation(output_path=output)

    saved = json.loads(output.read_text(encoding="utf-8"))
    assert report["profile_count"] == 4
    assert report["document_count"] == 4
    assert set(report["results_by_mode"]) == {"dense", "bm25", "hybrid"}
    assert "not a representative quality benchmark" in report["limitations"][0]
    assert saved["dataset_sha256"] == report["dataset_sha256"]
