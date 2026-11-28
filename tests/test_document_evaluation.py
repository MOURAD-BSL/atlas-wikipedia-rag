import json
from pathlib import Path

import pytest

from src.document_evaluation import DocumentEvaluationError, run_document_retrieval_evaluation


def test_document_retrieval_evaluation_compares_modes_and_writes_provenance(tmp_path):
    report_path = tmp_path / "document-evaluation.json"
    report = run_document_retrieval_evaluation(
        Path(__file__).parents[1] / "eval" / "document_retrieval_ground_truth.json",
        embedding_model="hashing",
        modes=("bm25", "hybrid"),
        k=3,
        repeats=1,
        output_path=report_path,
    )

    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["document_count"] == 4
    assert report["query_count"] == 4
    assert set(report["results_by_mode"]) == {"bm25", "hybrid"}
    assert report["dataset_sha256"] == saved["dataset_sha256"]
    assert report["retrieval_only"] is True
    assert report["results_by_mode"]["hybrid"]["latency"]["n"] == 4
    assert all("recall@3" in row for row in report["results_by_mode"]["hybrid"]["per_query"])


def test_document_retrieval_evaluation_rejects_unknown_modes(tmp_path):
    with pytest.raises(ValueError, match="modes must be selected"):
        run_document_retrieval_evaluation(
            Path(__file__).parents[1] / "eval" / "document_retrieval_ground_truth.json",
            modes=("unavailable",),
            output_path=tmp_path / "unused.json",
        )


def test_document_retrieval_evaluation_rejects_unknown_relevant_sources(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({
        "documents": [{"source_id": "doc", "filename": "doc.txt", "text": "example"}],
        "queries": [{"query_id": "q", "question": "example?", "relevant_sources": ["missing"]}],
    }), encoding="utf-8")
    with pytest.raises(DocumentEvaluationError, match="unknown or empty"):
        run_document_retrieval_evaluation(bad, output_path=tmp_path / "unused.json")
