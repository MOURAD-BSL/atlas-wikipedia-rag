import math

import pytest

from src.evaluation import (Case, cited_indices, contains_fact, gate_analysis, load_ground_truth, ndcg_at_k, normalize, precision_at_k,
                            recall_at_k, reciprocal_rank, score_answer, summarize_answers, unsupported_numbers, verify_citations, verify_ground_truth)


def test_metrics_on_toy_ranking():
    ranked, relevant = ["a", "x", "b", "y"], {"a", "b"}
    assert recall_at_k(ranked, relevant, 1) == 0.5 and recall_at_k(ranked, relevant, 3) == 1.0
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert reciprocal_rank(["x", "b"], relevant) == 0.5 and reciprocal_rank(["x"], relevant) == 0.0
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b"], relevant, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a", "b"], relevant, 3) == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / ideal)


def test_normalize_numbers_and_accents():
    assert contains_fact("population 1,429,404,000 people", "1429404000")
    assert contains_fact("The capital is Reykjavík.", "reykjavik")
    assert normalize("A   B") == "a b"


def test_ground_truth_is_verified_against_the_real_data(documents):
    cases = load_ground_truth()
    assert len(cases) >= 20 and sum(not c.answerable for c in cases) >= 5
    assert verify_ground_truth(cases, documents) == []


def test_verification_detects_wrong_facts_and_answerable_out_of_scope(documents):
    bad = [Case("X1", "population", "q", True, ["population-india"], ["999,999"]),
           Case("X2", "out_of_scope", "q", False, absent_terms=["Algiers"], absent_scope=["article-algeria"])]
    problems = verify_ground_truth(bad, documents)
    assert len(problems) == 2


def test_citation_parsing_and_checks():
    assert cited_indices("A [1] and B [2, 3] and again [1].") == [1, 2, 3]
    sources = [{"text": "India has 1,429,404,000 people.", "doc_id": "population-india"}]
    checks = verify_citations("India has 1,429,404,000 people [1], more than 5,000,000,000 [2].", sources)
    assert checks["cited"] == [1] and checks["invalid_citations"] == [2]
    assert unsupported_numbers("It is 24,514,000 higher [1]", ["1,429,404,000 and 1,404,890,000"]) == ["24,514,000"]
    assert unsupported_numbers("There are 2 sources [1]", ["x"]) == []


def test_score_answer_for_correct_answer_and_correct_refusal():
    case = Case("Q1", "population", "q", True, ["population-india"], ["1,429,404,000", "1-Jul-26"])
    good = {"answer": "India: 1,429,404,000 on 1-Jul-26 [1].", "is_refusal": False,
            "sources": [{"index": 1, "doc_id": "population-india", "text": "1,429,404,000 1-Jul-26"}]}
    s = score_answer(case, good)
    assert s["all_facts_correct"] and s["cites_relevant_doc"] and s["refusal_correct"] and not s["unsupported_numbers"]
    bad = {"answer": "I cannot answer this from the scraped Wikipedia data.", "is_refusal": True, "sources": []}
    assert not score_answer(case, bad)["refusal_correct"]
    out = Case("Q2", "out_of_scope", "q", False)
    assert score_answer(out, bad)["refusal_correct"]
    invented = {"answer": "It is sunny [1].", "is_refusal": False, "sources": [{"index": 1, "doc_id": "x", "text": "y"}]}
    assert not score_answer(out, invented)["refusal_correct"]
    summary = summarize_answers([score_answer(case, good), score_answer(out, bad)])
    assert summary["fact_recall"] == 1.0 and summary["refusal_rate_on_unanswerable"] == 1.0


def test_gate_analysis_separates_scores():
    rows = [{"answerable": True, "top_similarity": s} for s in (0.6, 0.5, 0.7)] + [{"answerable": False, "top_similarity": s} for s in (0.1, 0.2)]
    g = gate_analysis(rows, threshold=0.3)
    assert g["auroc"] == 1.0 and g["best_balanced_accuracy"] == 1.0
    assert g["at_current_threshold"]["answerable_kept"] == 1.0 and g["at_current_threshold"]["unanswerable_refused"] == 1.0
