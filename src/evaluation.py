"""Evaluation: ground truth, retrieval metrics, refusal-gate analysis and answer checks.

Retrieval is evaluated *independently of Gemini*. A retrieved chunk is "relevant" when it belongs to
one of the documents listed in the ground truth (`relevant_docs`). Metrics are computed on the
document ranking (first occurrence of each document in the retrieved chunk list), because that is
what the user sees as sources.

Answer checks are rule-based (no LLM judge). A CSV is exported so a human can verify every answer.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import GROUND_TRUTH_PATH
from .retrieval import Retriever, doc_ranking, fold, resolve_followup

KS = (1, 3, 5)


# ------------------------------------------------------------------------------------ ground truth
@dataclass
class Case:
    id: str
    category: str
    question: str
    answerable: bool
    relevant_docs: list[str] = field(default_factory=list)
    answer_facts: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    absent_terms: list[str] = field(default_factory=list)
    absent_scope: list[str] = field(default_factory=list)
    notes: str = ""


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> list[Case]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Case(**c) for c in raw["cases"]]


def normalize(text: str) -> str:
    """Casefold, drop accents and thousands separators so '1,429,404,000' == '1429404000'."""
    text = fold(text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_fact(text: str, fact: str) -> bool:
    return normalize(fact) in normalize(text)


def verify_ground_truth(cases: Sequence[Case], documents: Sequence[dict[str, Any]]) -> list[str]:
    """Return a list of problems (empty list = every claim in the ground truth is supported)."""
    by_id = {d["id"]: str(d["text"]) for d in documents}
    problems: list[str] = []
    seen_ids: set[str] = set()
    for case in cases:
        if case.id in seen_ids:
            problems.append(f"{case.id}: duplicate id")
        seen_ids.add(case.id)
        if case.answerable:
            if not case.relevant_docs or not case.answer_facts:
                problems.append(f"{case.id}: answerable case needs relevant_docs and answer_facts")
            missing_docs = [d for d in case.relevant_docs if d not in by_id]
            if missing_docs:
                problems.append(f"{case.id}: unknown document ids {missing_docs}")
                continue
            evidence = " ".join(by_id[d] for d in case.relevant_docs)
            for fact in case.answer_facts:
                if not contains_fact(evidence, fact):
                    problems.append(f"{case.id}: fact '{fact}' not found in {case.relevant_docs}")
        else:
            scope = case.absent_scope or list(by_id)
            for doc_id in scope:
                if doc_id not in by_id:
                    problems.append(f"{case.id}: unknown scope document {doc_id}")
                    continue
                for term in case.absent_terms:
                    if contains_fact(by_id[doc_id], term):
                        problems.append(f"{case.id}: term '{term}' IS present in {doc_id}; question is answerable")
    return problems


# ------------------------------------------------------------------------------------ metrics
def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / k


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for position, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def latency_stats(values_ms: Sequence[float]) -> dict[str, float]:
    if not values_ms:
        return {"n": 0, "mean_ms": float("nan"), "median_ms": float("nan"), "p95_ms": float("nan")}
    arr = np.asarray(values_ms, dtype=float)
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        # p95 needs enough observations to mean something; the report states n next to it.
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


# ------------------------------------------------------------------------------------ retrieval eval
def evaluate_retrieval(
    retriever: Retriever,
    cases: Sequence[Case],
    *,
    mode: str = "hybrid+loc",
    k: int = 6,
    per_doc: int = 2,
    repeats: int = 1,
    searcher: Any | None = None,
) -> dict[str, Any]:
    """Run every question, score the ranking, and time each stage. Retriever cache must be disabled.

    `searcher(query, carried_locations) -> SearchResult` can replace the default search (used to test a reranker).
    """
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    stage_ms: dict[str, list[float]] = {}
    for case in cases:
        history = [{"question": q, "answer": ""} for q in case.history]
        query, carried = resolve_followup(case.question, history, retriever.linker)
        result = None
        for _ in range(max(1, repeats)):
            if searcher is not None:
                result = searcher(query, carried)
            else:
                result = retriever.search(query, k=k, mode=mode, per_doc=per_doc, locations=carried or None)
            latencies.append(result.timings["total_ms"])
            for name, value in result.timings.items():
                stage_ms.setdefault(name, []).append(value)
        assert result is not None
        ranked = doc_ranking(result.hits)
        row: dict[str, Any] = {
            "id": case.id, "category": case.category, "answerable": case.answerable,
            "top_similarity": round(result.top_similarity, 4), "retrieved_docs": ranked,
        }
        if case.answerable:
            relevant = set(case.relevant_docs)
            context = " ".join(h.text for h in result.hits)
            found = [contains_fact(context, f) for f in case.answer_facts]
            row.update({f"recall@{n}": recall_at_k(ranked, relevant, n) for n in KS})
            row.update({f"precision@{n}": precision_at_k(ranked, relevant, n) for n in KS})
            row.update({f"ndcg@{n}": ndcg_at_k(ranked, relevant, n) for n in KS})
            row["mrr"] = reciprocal_rank(ranked, relevant)
            row["fact_coverage"] = sum(found) / len(found)
            row["all_facts_in_context"] = float(all(found))
        rows.append(row)
    answerable = [r for r in rows if r["answerable"]]
    metric_names = [f"{m}@{n}" for m in ("recall", "precision", "ndcg") for n in KS] + ["mrr", "fact_coverage", "all_facts_in_context"]

    def mean(subset: list[dict], name: str) -> float:
        return round(float(np.mean([r[name] for r in subset])), 4) if subset else float("nan")

    summary = {name: mean(answerable, name) for name in metric_names}
    by_category = {}
    for category in sorted({r["category"] for r in answerable}):
        subset = [r for r in answerable if r["category"] == category]
        by_category[category] = {name: mean(subset, name) for name in ("recall@3", "mrr", "ndcg@5", "fact_coverage")} | {"n": len(subset)}
    return {
        "mode": mode, "k": k, "per_doc": per_doc, "n_answerable": len(answerable),
        "summary": summary, "by_category": by_category, "latency": latency_stats(latencies),
        "stage_median_ms": {name: round(float(np.median(v)), 2) for name, v in stage_ms.items()},
        "rows": rows,
        "per_question": {r["id"]: {m: round(r[m], 4) for m in ("recall@3", "mrr", "ndcg@5", "fact_coverage") if m in r} for r in answerable},
    }


def gate_analysis(rows: Sequence[dict[str, Any]], threshold: float | None = None) -> dict[str, Any]:
    """How well does the top-1 dense similarity separate answerable from unanswerable questions?

    This is only the *first* refusal layer. Gemini's instruction is the second one.
    """
    yes = np.array([r["top_similarity"] for r in rows if r["answerable"]])
    no = np.array([r["top_similarity"] for r in rows if not r["answerable"]])
    if yes.size == 0 or no.size == 0:
        return {}
    # AUROC: probability that a random answerable question scores above a random unanswerable one.
    auroc = float(np.mean([(a > b) + 0.5 * (a == b) for a in yes for b in no]))
    candidates = sorted(set(np.round(np.concatenate([yes, no]), 4)))
    best = {"balanced_accuracy": -1.0, "threshold": None}
    for t in candidates:
        bal = 0.5 * (np.mean(yes >= t) + np.mean(no < t))
        if bal > best["balanced_accuracy"] or (bal == best["balanced_accuracy"] and best["threshold"] is not None and t > best["threshold"]):
            best = {"balanced_accuracy": float(bal), "threshold": float(t)}
    out: dict[str, Any] = {
        "auroc": round(auroc, 4),
        "answerable_sim_min": round(float(yes.min()), 4), "answerable_sim_median": round(float(np.median(yes)), 4),
        "unanswerable_sim_median": round(float(np.median(no)), 4), "unanswerable_sim_max": round(float(no.max()), 4),
        "best_threshold": best["threshold"], "best_balanced_accuracy": round(best["balanced_accuracy"], 4),
        "n_answerable": int(yes.size), "n_unanswerable": int(no.size),
    }
    if threshold is not None:
        out["at_current_threshold"] = {
            "threshold": threshold,
            "answerable_kept": round(float(np.mean(yes >= threshold)), 4),
            "unanswerable_refused": round(float(np.mean(no < threshold)), 4),
        }
    return out


# ------------------------------------------------------------------------------------ answer checks
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def cited_indices(answer: str) -> list[int]:
    found: list[int] = []
    for match in _CITATION.finditer(answer):
        for part in match.group(1).split(","):
            number = int(part.strip())
            if number not in found:
                found.append(number)
    return found


def unsupported_numbers(answer: str, source_texts: Sequence[str]) -> list[str]:
    """Numbers in the answer that appear in none of the sources (could be computed or invented)."""
    stripped = _CITATION.sub(" ", answer)
    evidence = normalize(" ".join(source_texts))
    unsupported = []
    for token in _NUMBER.findall(stripped):
        digits = token.replace(",", "").rstrip(".")
        if len(digits.replace(".", "")) < 3 and "." not in digits:  # ignore small counts like "2"
            continue
        if digits not in evidence:
            unsupported.append(token)
    return unsupported


def verify_citations(answer: str, sources: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Runtime check used by the chatbot and by the evaluation: are [n] markers valid?"""
    cited = cited_indices(answer)
    valid = [n for n in cited if 1 <= n <= len(sources)]
    invalid = [n for n in cited if n not in valid]
    return {
        "cited": valid, "invalid_citations": invalid,
        "unsupported_numbers": unsupported_numbers(answer, [str(s.get("text", s.get("preview", ""))) for s in sources]),
    }


def score_answer(case: Case, result: dict[str, Any]) -> dict[str, Any]:
    """Rule-based scoring of one chatbot answer against the ground truth."""
    answer = str(result.get("answer", ""))
    sources = result.get("sources", []) or []
    is_refusal = bool(result.get("is_refusal", False))
    checks = verify_citations(answer, sources)
    out: dict[str, Any] = {
        "id": case.id, "category": case.category, "answerable": case.answerable,
        "refusal_correct": is_refusal != case.answerable,
        "is_refusal": is_refusal,
        "invalid_citations": checks["invalid_citations"],
        "unsupported_numbers": checks["unsupported_numbers"],
    }
    if case.answerable:
        present = [contains_fact(answer, f) for f in case.answer_facts]
        cited_docs = {sources[n - 1].get("doc_id") for n in checks["cited"]}
        out.update({
            "fact_recall": sum(present) / len(present),
            "all_facts_correct": all(present),
            "has_citation": bool(checks["cited"]),
            "cites_relevant_doc": bool(cited_docs & set(case.relevant_docs)),
            "cited_relevant_share": len(cited_docs & set(case.relevant_docs)) / len(case.relevant_docs),
        })
    else:
        # A correct refusal must not carry unsupported content.
        out["refusal_is_clean"] = is_refusal and not checks["cited"]
    return out


def summarize_answers(scores: Sequence[dict[str, Any]]) -> dict[str, float]:
    ans = [s for s in scores if s["answerable"]]
    non = [s for s in scores if not s["answerable"]]

    def m(rows: list[dict], key: str) -> float:
        return round(float(np.mean([float(r[key]) for r in rows])), 4) if rows else float("nan")

    return {
        "answerable_questions": len(ans), "unanswerable_questions": len(non),
        "fact_recall": m(ans, "fact_recall"), "all_facts_correct": m(ans, "all_facts_correct"),
        "answerable_not_refused": round(float(np.mean([not s["is_refusal"] for s in ans])), 4) if ans else float("nan"),
        "has_citation": m(ans, "has_citation"), "cites_relevant_doc": m(ans, "cites_relevant_doc"),
        "refusal_rate_on_unanswerable": m(non, "refusal_correct"),
        "invalid_citation_rate": round(float(np.mean([bool(s["invalid_citations"]) for s in scores])), 4) if scores else float("nan"),
        "answers_with_unsupported_numbers": round(float(np.mean([bool(s["unsupported_numbers"]) for s in ans])), 4) if ans else float("nan"),
    }


def export_manual_review(cases: Sequence[Case], results: dict[str, dict[str, Any]], scores: Sequence[dict[str, Any]], path: Path) -> None:
    """CSV for human verification: automatic flags + empty columns for your own judgement."""
    by_score = {s["id"]: s for s in scores}
    with Path(path).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "category", "question", "answer", "expected_facts", "cited_sources", "auto_all_facts_correct",
                         "auto_refusal_correct", "auto_unsupported_numbers", "MANUAL_factually_correct (y/n)",
                         "MANUAL_grounded_in_sources (y/n)", "MANUAL_citations_correct (y/n)", "MANUAL_notes"])
        for case in cases:
            res = results.get(case.id)
            if res is None:
                continue
            sc = by_score[case.id]
            cited = "; ".join(f"[{s['index']}] {s.get('title','')} ({s.get('doc_id','')})" for s in res.get("sources", []) if s["index"] in cited_indices(res["answer"]))
            writer.writerow([case.id, case.category, case.question, res["answer"], " | ".join(case.answer_facts), cited,
                             sc.get("all_facts_correct", ""), sc["refusal_correct"], " ".join(sc["unsupported_numbers"]), "", "", "", ""])


def main() -> None:  # python -m src.evaluation verify
    import sys

    from .data import load_documents

    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        cases = load_ground_truth()
        problems = verify_ground_truth(cases, load_documents())
        answerable = sum(c.answerable for c in cases)
        print(f"{len(cases)} cases ({answerable} answerable, {len(cases) - answerable} out-of-scope).")
        if problems:
            print("PROBLEMS:\n" + "\n".join(problems))
            raise SystemExit(1)
        print("Ground truth verified: every expected fact is present in its relevant documents, and every")
        print("out-of-scope term is absent from the data.")
    else:
        print("Usage: python -m src.evaluation verify")


if __name__ == "__main__":
    main()
