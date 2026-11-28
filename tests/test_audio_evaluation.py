import json
from pathlib import Path

import pytest

from src.audio_evaluation import AudioEvaluationError, run_audio_retrieval_evaluation
from src.audio_retrieval import rank_text_passages


FIXTURE = Path(__file__).resolve().parent.parent / "eval" / "audio_transcript_retrieval_ground_truth.json"


def test_rank_text_passages_uses_bm25_order_and_validates_inputs():
    passages = [
        "Dense semantic search embeds text into vectors and ranks by vector similarity.",
        "BM25 keyword retrieval weights term frequency and inverse document frequency.",
        "Recursive chunking preserves paragraphs and repeats word overlap.",
    ]

    result = rank_text_passages("How does BM25 use inverse document frequency?", passages, top_k=2)

    assert result[0].chunk_index == 1
    assert "BM25 keyword retrieval" in result[0].text
    with pytest.raises(ValueError, match="question"):
        rank_text_passages(" ", passages)
    with pytest.raises(ValueError, match="top_k"):
        rank_text_passages("BM25", passages, top_k=0)


def test_audio_retrieval_evaluation_writes_transparent_smoke_metrics(tmp_path):
    output = tmp_path / "audio-report.json"

    report = run_audio_retrieval_evaluation(FIXTURE, output_path=output, repeats=1)

    assert report["dataset_id"] == "atlas-audio-transcript-retrieval-smoke-v1"
    assert report["retriever"] == "BM25"
    assert report["query_count"] == 4
    assert report["metrics"]["recall@3"] == 1.0
    assert report["metrics"]["mrr"] == 1.0
    assert "not a representative" in report["limitations"][0]
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["dataset_sha256"] == report["dataset_sha256"]
    assert saved["per_query"] == report["per_query"]


def test_audio_retrieval_evaluation_rejects_unknown_ground_truth_passages(tmp_path):
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps({
        "dataset_id": "bad",
        "queries": [{
            "query_id": "q1",
            "question": "Where is the relevant transcript?",
            "passages": [{"passage_id": "p1", "text": "A transcript excerpt."}],
            "relevant_passage_ids": ["missing"],
        }],
    }), encoding="utf-8")

    with pytest.raises(AudioEvaluationError, match="known relevant"):
        run_audio_retrieval_evaluation(invalid, output_path=tmp_path / "report.json")
