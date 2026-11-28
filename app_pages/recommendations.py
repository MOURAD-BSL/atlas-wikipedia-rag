"""Explicit-interest, content-based recommendations from shared knowledge collections."""

from __future__ import annotations

import streamlit as st

from atlas_ui import TYPE_LABELS, setup_page
from src import config
from src.knowledge import KnowledgeService
from src.recommendations import (
    MAX_RECOMMENDATION_COLLECTIONS,
    ContentBasedRecommender,
    RecommendationInputError,
    RecommendationResult,
    parse_interests,
    topic_diversity,
)
from src.storage import SQLiteMetadataStore

LOCAL_OWNER_ID = "local-user"


@st.cache_resource(show_spinner=False)
def load_knowledge_service(metadata_path: str, vector_path: str, document_path: str) -> KnowledgeService:
    return KnowledgeService(
        metadata_store=SQLiteMetadataStore(metadata_path),
        vector_path=vector_path,
        document_path=document_path,
    )


def _display_recommendations(result: RecommendationResult) -> None:
    first, second, third = st.columns(3)
    first.metric("Recommended documents", len(result.recommendations))
    second.metric("Selected catalog coverage", f"{result.catalog_coverage:.0%}")
    third.metric(
        "Topic diversity",
        f"{topic_diversity([item.matched_interests for item in result.recommendations]):.0%}",
    )
    st.caption(
        f"{len(result.interests)} explicit interest topics · {result.mode} retrieval · "
        f"{result.latency_ms:.0f} ms. Recommendations use indexed content and do not infer behavior."
    )
    for warning in result.warnings:
        st.warning(warning)
    if not result.recommendations:
        st.info("No indexed documents matched this interest profile in the selected collections.")
        return

    for recommendation in result.recommendations:
        with st.container(border=True):
            st.markdown(f"### {recommendation.title}")
            st.caption(
                f"{recommendation.collection_name} · {recommendation.source_name} · "
                f"{TYPE_LABELS.get(recommendation.source_type, recommendation.source_type)} · "
                f"content score {recommendation.score:.3f}"
            )
            st.write(recommendation.explanation)
            st.caption(
                f"Interest coverage: {recommendation.interest_coverage:.0%} · "
                f"semantic similarity: {recommendation.semantic_similarity:.3f}"
            )
            st.code(recommendation.evidence_preview, language=None)


setup_page(
    "AI Recommendations",
    "Discover indexed documents from topics you choose. Ranking is content-based and explainable.",
)
st.caption(
    "Atlas searches the selected collections using the existing hybrid retrieval service. "
    "This local feature does not send interests or documents to a model."
)

service = load_knowledge_service(
    str(config.METADATA_DB_PATH), str(config.KNOWLEDGE_VECTOR_STORE_PATH), str(config.DOCUMENT_STORAGE_PATH),
)
collections = service.list_collections(LOCAL_OWNER_ID)
saved_profiles = [
    event for event in service.store.list_interactions(LOCAL_OWNER_ID, limit=100)
    if event.event_type == "recommendation_profile"
]
saved_topics = saved_profiles[0].payload.get("topics", []) if saved_profiles else []
if not collections:
    st.info("Create a collection and index documents in Knowledge Library before requesting recommendations.")

with st.form("recommendation_profile_form"):
    interest_text = st.text_area(
        "Your interests (comma or new-line separated)",
        value=", ".join(saved_topics) if isinstance(saved_topics, list) else "",
        max_chars=1_000,
        height=100,
        placeholder="computer vision, deep learning, semantic search",
        help="Up to ten topics. Atlas uses only these topics and the selected indexed documents.",
    )
    selected_collections = st.multiselect(
        "Search collections",
        options=collections,
        format_func=lambda collection: collection.name,
        max_selections=MAX_RECOMMENDATION_COLLECTIONS,
    )
    top_k = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)
    recommend_submitted = st.form_submit_button("Find recommendations", type="primary")
    save_profile_submitted = st.form_submit_button("Save interest profile locally")

if save_profile_submitted:
    try:
        topics = parse_interests(interest_text)
        service.store.record_interaction(
            owner_id=LOCAL_OWNER_ID,
            event_type="recommendation_profile",
            target_id="active-profile",
            payload={"topics": topics},
        )
        st.success("Saved your explicit interest profile in the local metadata database.")
        st.rerun()
    except RecommendationInputError as error:
        st.error(str(error))

if recommend_submitted:
    st.session_state.pop("atlas_recommendations", None)
    try:
        topics = parse_interests(interest_text)
        recommender = ContentBasedRecommender(service)
        with st.spinner("Searching selected collections for related content…"):
            result = recommender.recommend(
                LOCAL_OWNER_ID,
                [collection.id for collection in selected_collections],
                topics,
                top_k=top_k,
            )
        st.session_state["atlas_recommendations"] = result
    except RecommendationInputError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Atlas could not build recommendations from these collections: {error}")

latest_result = st.session_state.get("atlas_recommendations")
if isinstance(latest_result, RecommendationResult):
    _display_recommendations(latest_result)

if saved_profiles:
    with st.expander("Interest profile privacy controls"):
        st.caption(f"Saved topics: {', '.join(saved_topics)}")
        st.caption("This profile is local, used only when the interest box is populated, and is not combined with other users.")
        if st.button("Forget saved interest profile", type="secondary"):
            removed = service.store.clear_interactions(LOCAL_OWNER_ID, event_type="recommendation_profile")
            st.success(f"Removed {removed} saved profile record(s).")
            st.rerun()

st.info(
    "Precision@K, Recall@K, NDCG@K, catalog coverage, and topical diversity need relevance labels for evaluation. "
    "Run `python run_recommendation_evaluation.py` for a transparent synthetic smoke fixture; its results are not a quality claim."
)
