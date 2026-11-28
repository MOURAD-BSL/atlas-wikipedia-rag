"""Content-based recommendations over owner-scoped knowledge collections."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

from .evaluation import ndcg_at_k, precision_at_k, recall_at_k
from .knowledge import KnowledgeService

MAX_INTERESTS = 10
MAX_INTEREST_CHARACTERS = 100
MAX_RECOMMENDATION_COLLECTIONS = 3
MAX_RECOMMENDATION_K = 20
RECOMMENDATION_MODES = ("dense", "bm25", "hybrid")


class RecommendationInputError(ValueError):
    """A recommendation profile or request is invalid."""


def parse_interests(value: str) -> list[str]:
    """Parse a small, explicit topic profile without inferring behavior from user activity."""
    if not isinstance(value, str):
        raise RecommendationInputError("Enter interests as text separated by commas or new lines.")
    candidates = [re.sub(r"\s+", " ", item).strip() for item in re.split(r"[,;\n]+", value)]
    interests: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        if not item:
            continue
        if len(item) > MAX_INTEREST_CHARACTERS:
            raise RecommendationInputError(
                f"Each interest must be {MAX_INTEREST_CHARACTERS} characters or fewer."
            )
        normalized = item.casefold()
        if normalized not in seen:
            interests.append(item)
            seen.add(normalized)
    if not interests:
        raise RecommendationInputError("Enter at least one interest topic.")
    if len(interests) > MAX_INTERESTS:
        raise RecommendationInputError(f"Use no more than {MAX_INTERESTS} interest topics.")
    return interests


@dataclass(frozen=True)
class Recommendation:
    document_id: str
    collection_id: str
    collection_name: str
    title: str
    source_name: str
    source_type: str
    score: float
    semantic_similarity: float
    interest_coverage: float
    matched_interests: list[str]
    explanation: str
    evidence_preview: str


@dataclass(frozen=True)
class RecommendationResult:
    recommendations: list[Recommendation]
    interests: list[str]
    collection_ids: list[str]
    catalog_size: int
    mode: str
    latency_ms: float
    warnings: list[str]

    @property
    def catalog_coverage(self) -> float:
        return len(self.recommendations) / self.catalog_size if self.catalog_size else 0.0


class ContentBasedRecommender:
    """Rank source documents by existing hybrid evidence for explicit user interests."""

    def __init__(self, service: KnowledgeService) -> None:
        self.service = service

    def recommend(
        self,
        owner_id: str,
        collection_ids: Sequence[str],
        interests: Sequence[str],
        *,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> RecommendationResult:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise RecommendationInputError("An owner ID is required.")
        selected_collections = list(collection_ids)
        if not selected_collections:
            raise RecommendationInputError("Select at least one knowledge collection.")
        if len(selected_collections) > MAX_RECOMMENDATION_COLLECTIONS:
            raise RecommendationInputError(
                f"Recommendations can search at most {MAX_RECOMMENDATION_COLLECTIONS} collections at a time."
            )
        if len(set(selected_collections)) != len(selected_collections):
            raise RecommendationInputError("Select each collection only once.")
        clean_interests = self._validate_interests(interests)
        if type(top_k) is not int or not 1 <= top_k <= MAX_RECOMMENDATION_K:
            raise RecommendationInputError(f"top_k must be between 1 and {MAX_RECOMMENDATION_K}.")
        if mode not in RECOMMENDATION_MODES:
            raise RecommendationInputError(f"mode must be selected from {RECOMMENDATION_MODES}.")

        started = time.perf_counter()
        threshold, threshold_calibrated = self.service.retrieval_threshold()
        collection_names = {item.id: item.name for item in self.service.list_collections(owner_id)}
        if any(collection_id not in collection_names for collection_id in selected_collections):
            # Resolve unknown IDs through the owner-scoped store API so another user's IDs stay hidden.
            for collection_id in selected_collections:
                self.service.store.get_collection(owner_id, collection_id)
            raise RecommendationInputError("One or more selected collections are unavailable.")

        documents_by_id: dict[str, Any] = {}
        catalog_ids: set[str] = set()
        warnings: list[str] = []
        if not threshold_calibrated:
            warnings.append("The configured embedding similarity threshold has not been calibrated for these documents.")
        for collection_id in selected_collections:
            for document in self.service.list_documents(owner_id, collection_id):
                if document.index_status == "indexed":
                    documents_by_id[document.id] = document
                    catalog_ids.add(document.id)

        # Per item and topic, retain only the best local evidence/rank from shared retrieval.
        candidates: dict[str, dict[str, Any]] = {}
        search_k = min(MAX_RECOMMENDATION_K, max(8, top_k * 3))
        for collection_id in selected_collections:
            collection_name = collection_names[collection_id]
            for interest in clean_interests:
                try:
                    result = self.service.search(
                        owner_id,
                        collection_id,
                        interest,
                        top_k=search_k,
                        mode=mode,
                    )
                except Exception as error:
                    warning = f"Search failed for '{collection_name}' and one interest ({type(error).__name__})."
                    if warning not in warnings:
                        warnings.append(warning)
                    continue

                for rank, hit in enumerate(result.hits, start=1):
                    document = documents_by_id.get(hit.doc_id)
                    if document is None:
                        continue
                    lexical_match = hit.bm25 is not None and hit.bm25 > 0
                    if mode != "bm25" and hit.similarity < threshold and not lexical_match:
                        continue
                    entry = candidates.setdefault(hit.doc_id, {
                        "document": document,
                        "collection_name": collection_name,
                        "interests": {},
                        "evidence_preview": hit.text[:500],
                    })
                    previous = entry["interests"].get(interest)
                    signal = {
                        "similarity": max(0.0, min(1.0, float(hit.similarity))),
                        "reciprocal_rank": 1.0 / rank,
                    }
                    if previous is None or (signal["similarity"], signal["reciprocal_rank"]) > (
                        previous["similarity"], previous["reciprocal_rank"],
                    ):
                        entry["interests"][interest] = signal
                        entry["evidence_preview"] = hit.text[:500]

        recommendations: list[Recommendation] = []
        for document_id, candidate in candidates.items():
            matched = list(candidate["interests"])
            if not matched:
                continue
            signals = list(candidate["interests"].values())
            semantic = sum(signal["similarity"] for signal in signals) / len(signals)
            reciprocal_rank = sum(signal["reciprocal_rank"] for signal in signals) / len(signals)
            coverage = len(matched) / len(clean_interests)
            # Explicitly combine semantic match, profile coverage, and ranking strength.
            score = 0.55 * semantic + 0.30 * coverage + 0.15 * reciprocal_rank
            document = candidate["document"]
            matched_text = ", ".join(f"“{topic}”" for topic in matched)
            explanation = (
                f"Retrieved evidence matched {len(matched)} of {len(clean_interests)} interests: {matched_text}. "
                f"Rank score combines semantic similarity, interest coverage, and reciprocal rank."
            )
            recommendations.append(Recommendation(
                document_id=document_id,
                collection_id=document.collection_id,
                collection_name=candidate["collection_name"],
                title=document.title,
                source_name=document.source_name,
                source_type=document.source_type,
                score=round(score, 4),
                semantic_similarity=round(semantic, 4),
                interest_coverage=round(coverage, 4),
                matched_interests=matched,
                explanation=explanation,
                evidence_preview=candidate["evidence_preview"],
            ))

        recommendations.sort(key=lambda item: (-item.score, item.title.casefold(), item.document_id))
        return RecommendationResult(
            recommendations=recommendations[:top_k],
            interests=clean_interests,
            collection_ids=selected_collections,
            catalog_size=len(catalog_ids),
            mode=mode,
            latency_ms=(time.perf_counter() - started) * 1000,
            warnings=warnings,
        )

    @staticmethod
    def _validate_interests(interests: Sequence[str]) -> list[str]:
        if isinstance(interests, str):
            raise RecommendationInputError("Parse interest text with parse_interests before recommending.")
        normalized: list[str] = []
        seen: set[str] = set()
        for interest in interests:
            if not isinstance(interest, str) or not interest.strip():
                raise RecommendationInputError("Interest topics must be non-empty text.")
            clean = re.sub(r"\s+", " ", interest).strip()
            if len(clean) > MAX_INTEREST_CHARACTERS:
                raise RecommendationInputError(
                    f"Each interest must be {MAX_INTEREST_CHARACTERS} characters or fewer."
                )
            if clean.casefold() not in seen:
                normalized.append(clean)
                seen.add(clean.casefold())
        if not normalized:
            raise RecommendationInputError("Enter at least one interest topic.")
        if len(normalized) > MAX_INTERESTS:
            raise RecommendationInputError(f"Use no more than {MAX_INTERESTS} interest topics.")
        return normalized


def evaluate_recommendations(
    ranked_document_ids: Sequence[str],
    relevant_document_ids: Sequence[str],
    catalog_document_ids: Sequence[str],
    *,
    k: int = 5,
    matched_topics: dict[str, Sequence[str]] | None = None,
) -> dict[str, float]:
    """Calculate ranked relevance, item coverage, and topical diversity for one profile."""
    if type(k) is not int or not 1 <= k <= MAX_RECOMMENDATION_K:
        raise ValueError(f"k must be between 1 and {MAX_RECOMMENDATION_K}.")
    ranked = list(dict.fromkeys(ranked_document_ids))[:k]
    relevant = set(relevant_document_ids)
    catalog = set(catalog_document_ids)
    if not relevant:
        raise ValueError("At least one relevant document ID is required for evaluation.")
    precision = precision_at_k(ranked, relevant, k)
    recall = recall_at_k(ranked, relevant, k)
    ndcg = ndcg_at_k(ranked, relevant, k)
    coverage = len(set(ranked) & catalog) / len(catalog) if catalog else 0.0

    topics = matched_topics or {}
    diversity = topic_diversity([topics.get(document_id, ()) for document_id in ranked])
    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "ndcg_at_k": round(ndcg, 4),
        "catalog_coverage": round(coverage, 4),
        "topic_diversity": round(diversity, 4),
    }


def topic_diversity(topic_sets: Sequence[Sequence[str]]) -> float:
    """Mean pairwise Jaccard distance over the topics matched by recommended items."""
    pair_distances: list[float] = []
    for index, left_topics in enumerate(topic_sets):
        left = set(left_topics)
        for right_topics in topic_sets[index + 1 :]:
            right = set(right_topics)
            union = left | right
            pair_distances.append(1.0 - len(left & right) / len(union) if union else 0.0)
    return round(sum(pair_distances) / len(pair_distances), 4) if pair_distances else 0.0
