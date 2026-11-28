"""Bounded multi-source research using ATLAS's shared retrieval services."""

from __future__ import annotations

import streamlit as st

from atlas_ui import safe_url, setup_page
from atlas_services import (
    LOCAL_OWNER_ID,
    build_retrieval_tools,
    gemini_api_key,
    load_knowledge_service,
    make_report_generator,
)
from src import config
from src.agents import (
    MAX_EVIDENCE_PASSAGES,
    MAX_RESEARCH_SOURCES,
    AtlasTaskSupervisor,
    AgentRun,
)
def _display_run(result: AgentRun) -> None:
    if result.status in {"generated", "refused_by_model"}:
        st.markdown(result.answer)
    elif result.status == "refused_no_evidence":
        st.info(result.answer)
    elif result.status == "failed":
        st.error(result.answer)
    else:
        st.info(result.answer)

    if result.model_used:
        st.caption(
            f"Route: {result.route.upper()} · {result.model_used} · "
            f"{result.model_calls} report call · {result.timings.get('total_ms', 0) / 1000:.2f} s"
        )
    elif result.model_calls:
        st.caption(
            f"Route: {result.route.upper()} · report generation did not complete · "
            f"{result.timings.get('total_ms', 0) / 1000:.2f} s"
        )
    else:
        st.caption(
            f"Route: {result.route.upper()} · retrieval only · "
            f"{result.timings.get('total_ms', 0) / 1000:.2f} s"
        )

    with st.expander("Agent execution trace", expanded=True):
        for step in result.steps:
            icon = {"completed": "✓", "retrying": "↻", "failed": "!", "no_relevant_evidence": "–"}.get(step.status, "·")
            label = f"{step.sequence}. {step.agent} · {step.action} · {step.status}"
            st.markdown(f"**{icon} {label}**")
            if step.source_name:
                st.caption(f"Source: {step.source_name} · attempt {step.attempt} · {step.duration_ms:.0f} ms")
            else:
                st.caption(step.detail)
            if step.source_name:
                st.caption(step.detail)

    for warning in result.warnings:
        st.warning(warning)

    if result.sources:
        st.markdown("#### Retrieved evidence")
        for source in result.sources:
            marker = f" · cited as [{source['index']}]" if source["cited"] else ""
            with st.expander(f"{source['title']} · {source['source_name']}{marker}"):
                st.caption(f"{source['document_type']} · {source['source_name']} · similarity {source['similarity']:.3f}")
                source_url = safe_url(source.get("url"))
                if source_url:
                    st.markdown(f"[Open source article]({source_url})")
                st.code(source["text"], language=None)


setup_page(
    "Research Workspace",
    "ATLAS routes a question to real retrieval tools, compares selected evidence, and produces one cited report.",
)
st.caption(
    "Each run searches at most four sources, uses at most ten recorded steps, retries a read-only retrieval once, "
    "and makes at most one report-generation call. Retrieved text is untrusted evidence, never an instruction."
)

service = load_knowledge_service(
    str(config.METADATA_DB_PATH), str(config.KNOWLEDGE_VECTOR_STORE_PATH), str(config.DOCUMENT_STORAGE_PATH),
)
collections = service.list_collections(LOCAL_OWNER_ID)
api_key = gemini_api_key()
api_key_configured = bool(api_key)
if api_key_configured:
    st.caption(
        f"When you submit, ATLAS sends retrieved excerpts (up to {MAX_EVIDENCE_PASSAGES} passages) to the configured "
        f"Gemini model `{config.GEMINI_MODEL}` for one grounded report. No model call occurs while you select sources."
    )
else:
    st.info("GEMINI_API_KEY is not configured. ATLAS can still search the selected sources and show evidence without generating a report.")

with st.form("research_workspace_form"):
    question = st.text_area("Research question", max_chars=2_000, height=110,
                            placeholder="Compare how these sources explain dense retrieval and lexical search.")
    use_wikipedia = st.checkbox("Include the Wikipedia knowledge index", value=True)
    selected_collections = st.multiselect(
        "Document collections",
        options=collections,
        format_func=lambda collection: collection.name,
        max_selections=3,
        help="Choose up to three collections. With Wikipedia, this gives a maximum of four real retrieval tools.",
    )
    top_k = st.slider("Evidence passages per source", min_value=1, max_value=6, value=4)
    submitted = st.form_submit_button("Plan and run research", type="primary")

persist_history = st.checkbox(
    "Save a brief execution trace in the local metadata database",
    value=False,
    help="Saves route, selected source IDs, step status, and timings. It does not save your question, answer, or source passages.",
)

if submitted:
    st.session_state.pop("atlas_latest_agent_run", None)
    selected_count = int(use_wikipedia) + len(selected_collections)
    if not question.strip():
        st.warning("Enter a research question first.")
    elif selected_count == 0:
        st.warning("Select Wikipedia or at least one document collection.")
    elif selected_count > MAX_RESEARCH_SOURCES:
        st.warning(f"A research run can use at most {MAX_RESEARCH_SOURCES} sources.")
    else:
        try:
            with st.spinner("Loading the selected read-only retrieval tools…"):
                tools, setup_warnings = build_retrieval_tools(
                    service, selected_collections, include_wikipedia=use_wikipedia,
                )
            for warning in setup_warnings:
                st.warning(warning)
            generator = make_report_generator(api_key) if api_key_configured else None

            supervisor = AtlasTaskSupervisor(tools, generator)
            with st.spinner("Supervisor is searching the selected sources and preparing a cited report…"):
                result = supervisor.run(
                    question,
                    source_ids=[tool.source_id for tool in tools],
                    top_k=top_k,
                )
            st.session_state["atlas_latest_agent_run"] = result

            if persist_history:
                history_collection_id = selected_collections[0].id if len(selected_collections) == 1 and not use_wikipedia else None
                service.store.record_interaction(
                    owner_id=LOCAL_OWNER_ID,
                    event_type="agent_execution",
                    target_id=result.run_id,
                    collection_id=history_collection_id,
                    payload=result.history_payload(),
                )
                st.success("Execution trace saved without the question, answer, or source text.")
        except Exception as error:
            st.error(f"ATLAS could not complete this research run: {error}")

latest_run = st.session_state.get("atlas_latest_agent_run")
if isinstance(latest_run, AgentRun):
    _display_run(latest_run)

saved_runs = [
    event for event in service.store.list_interactions(LOCAL_OWNER_ID, limit=100)
    if event.event_type == "agent_execution"
]
with st.expander(f"Saved execution history · {len(saved_runs)}", expanded=False):
    if not saved_runs:
        st.caption("No saved execution traces. Enable the opt-in above when you want to keep one.")
    else:
        for event in saved_runs[:20]:
            st.markdown(f"**{event.created_at} · {event.payload.get('route', 'unknown').upper()} · {event.payload.get('status', 'unknown')}**")
            st.caption(
                f"{len(event.payload.get('source_ids', []))} source(s) · "
                f"{len(event.payload.get('steps', []))} step(s) · {event.payload.get('total_ms', 0) / 1000:.2f} s · "
                f"ID {event.payload.get('run_id', event.target_id)}"
            )
    if saved_runs:
        with st.form("clear_agent_history_form"):
            confirm_clear = st.checkbox("I understand this clears all locally saved ATLAS interaction history.")
            clear_submitted = st.form_submit_button("Clear saved history")
        if clear_submitted:
            if not confirm_clear:
                st.warning("Confirm the checkbox before clearing saved interaction history.")
            else:
                removed = service.store.clear_interactions(LOCAL_OWNER_ID)
                st.success(f"Cleared {removed} saved interaction record(s).")
                st.rerun()
