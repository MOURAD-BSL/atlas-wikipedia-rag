"""Session-local CSV/XLSX profiling with bounded, fixed Pandas operations."""

from __future__ import annotations

import hashlib

import numpy as np
import plotly.express as px
import streamlit as st

from atlas_ui import CHART_COLORS, safe_url, setup_page
from atlas_services import (
    LOCAL_OWNER_ID,
    build_retrieval_tools,
    gemini_api_key,
    load_knowledge_service,
    make_report_generator,
)
from src import config
from src.data_analysis import (
    MAX_DATASET_COLUMNS,
    MAX_DATASET_CELLS,
    MAX_DATASET_ROWS,
    DataAnalysisError,
    DatasetProfile,
    load_dataset,
    profile_dataset,
)
from src.agents import AtlasTaskSupervisor, CombinedAnalysisRun, DataAnalysisRun

MAX_DATASET_MB = config.MAX_UPLOAD_BYTES // (1024 * 1024)
DATA_KEY = "atlas_data_analysis_frame"
PROFILE_KEY = "atlas_data_analysis_profile"
HASH_KEY = "atlas_data_analysis_sha256"
RUN_KEY = "atlas_data_analysis_run"


def _clear_session_dataset() -> None:
    for key in (DATA_KEY, PROFILE_KEY, HASH_KEY, RUN_KEY):
        st.session_state.pop(key, None)


setup_page(
    "Data Analysis Lab",
    "Explore a CSV or Excel dataset with bounded local Pandas operations and visible, reproducible summaries.",
)
st.caption(
    f"CSV or first-sheet XLSX · up to {MAX_DATASET_MB} MB, {MAX_DATASET_ROWS:,} rows, "
    f"{MAX_DATASET_COLUMNS} columns, and {MAX_DATASET_CELLS:,} cells."
)
st.info(
    "Profiling and fixed Pandas calculations run locally; Atlas never executes generated code. "
    "If you select knowledge sources and explicitly run a combined task, Atlas may send a bounded analysis summary "
    "and retrieved passages to your configured Gemini model for one cited report. The upload remains in this session "
    "and is cleared when you remove it or select Clear."
)

uploaded = st.file_uploader(
    "Choose a CSV or XLSX file",
    type=["csv", "xlsx"],
    max_upload_size=MAX_DATASET_MB,
    help="For Excel workbooks, Atlas reads only the first worksheet and cached cell values; formulas are not executed.",
)
if uploaded is None:
    _clear_session_dataset()
    st.info("Upload a dataset to see its profile and charts.")
    st.stop()

payload = uploaded.getvalue()
dataset_sha256 = hashlib.sha256(payload).hexdigest()
if st.session_state.get(HASH_KEY) != dataset_sha256:
    _clear_session_dataset()
    try:
        with st.spinner("Validating and profiling the dataset locally…"):
            frame = load_dataset(uploaded.name, payload)
            profile = profile_dataset(frame, uploaded.name)
        st.session_state[DATA_KEY] = frame
        st.session_state[PROFILE_KEY] = profile
        st.session_state[HASH_KEY] = dataset_sha256
    except DataAnalysisError as error:
        st.error(str(error))
        st.stop()

frame = st.session_state.get(DATA_KEY)
profile = st.session_state.get(PROFILE_KEY)
if frame is None or not isinstance(profile, DatasetProfile):
    st.error("Atlas could not keep this dataset in the current session. Remove and upload it again.")
    st.stop()

header_left, header_right = st.columns([4, 1])
header_left.caption(f"{uploaded.name} · {len(payload) / (1024 * 1024):.2f} MB · session only")
if header_right.button("Clear dataset", type="secondary"):
    _clear_session_dataset()
    st.rerun()

metric_columns = st.columns(4)
metric_columns[0].metric("Rows", f"{profile.row_count:,}")
metric_columns[1].metric("Columns", profile.column_count)
metric_columns[2].metric("Missing cells", f"{sum(column['missing_count'] for column in profile.columns):,}")
metric_columns[3].metric("Duplicate rows", f"{profile.duplicate_rows:,}")

profile_tab, chart_tab, question_tab = st.tabs(["Profile", "Visualize", "Ask the dataset"])
with profile_tab:
    st.markdown("#### Dataset preview")
    st.dataframe(frame.head(100), hide_index=True, width="stretch", height=340)
    st.markdown("#### Columns and missing values")
    st.dataframe(profile.columns, hide_index=True, width="stretch")
    if profile.numeric_summary:
        st.markdown("#### Numeric summaries")
        st.dataframe(profile.numeric_summary, hide_index=True, width="stretch")
    if profile.correlations:
        st.markdown("#### Strongest numeric correlations")
        st.dataframe(profile.correlations[:20], hide_index=True, width="stretch")
    if profile.outliers:
        st.markdown("#### Potential outliers (1.5 × IQR rule)")
        st.dataframe(profile.outliers, hide_index=True, width="stretch")
    st.markdown("#### Data-cleaning review")
    for suggestion in profile.cleaning_suggestions:
        st.write(f"• {suggestion}")

with chart_tab:
    numeric_columns = [str(column) for column in frame.select_dtypes(include=["number"]).columns]
    categorical_columns = [str(column) for column in frame.columns if str(column) not in numeric_columns]
    plot_frame = frame.copy()
    if numeric_columns:
        plot_frame[numeric_columns] = plot_frame[numeric_columns].replace([float("inf"), float("-inf")], np.nan)
    if numeric_columns:
        selected_numeric = st.selectbox("Numeric column", numeric_columns, key="data_lab_numeric")
        histogram = px.histogram(
            plot_frame,
            x=selected_numeric,
            nbins=30,
            title=f"Distribution of {selected_numeric}",
            color_discrete_sequence=[CHART_COLORS[0]],
        )
        histogram.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(histogram, width="stretch")
    else:
        st.info("No numeric columns are available for a distribution chart.")

    if len(numeric_columns) >= 2:
        correlation = plot_frame[numeric_columns].corr(method="pearson", min_periods=2)
        heatmap = px.imshow(
            correlation,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Numeric correlation matrix",
            aspect="auto",
        )
        heatmap.update_layout(template="plotly_white", height=460, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(heatmap, width="stretch")

    if categorical_columns:
        selected_category = st.selectbox("Categorical column", categorical_columns, key="data_lab_category")
        value_counts = frame[selected_category].fillna("(missing)").astype(str).value_counts().head(15).rename_axis(selected_category).reset_index(name="count")
        bars = px.bar(
            value_counts,
            x="count",
            y=selected_category,
            orientation="h",
            title=f"Most common values in {selected_category}",
            color_discrete_sequence=[CHART_COLORS[1]],
        )
        bars.update_layout(template="plotly_white", height=380, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(bars, width="stretch")

with question_tab:
    st.caption(
        "The Data Analysis Agent maps questions to allowlisted local Pandas tools for missing values, numeric "
        "summaries, correlations, outliers, cleaning checks, and common values for a named column. Optional selected "
        "knowledge collections can add hybrid retrieval and a single cited report."
    )
    knowledge_service = load_knowledge_service(
        str(config.METADATA_DB_PATH),
        str(config.KNOWLEDGE_VECTOR_STORE_PATH),
        str(config.DOCUMENT_STORAGE_PATH),
    )
    collections = knowledge_service.list_collections(LOCAL_OWNER_ID)
    use_wikipedia = st.checkbox(
        "Also search the Wikipedia knowledge index",
        value=False,
        key="data_analysis_include_wikipedia",
    )
    selected_collections = st.multiselect(
        "Add document collections",
        options=collections,
        format_func=lambda collection: collection.name,
        max_selections=max(0, AtlasTaskSupervisor.MAX_COMBINED_KNOWLEDGE_SOURCES - int(use_wikipedia)),
        key="data_analysis_collections",
        help="ATLAS uses the same owner-scoped hybrid retrieval tools as Research Workspace.",
    )
    selected_source_count = int(use_wikipedia) + len(selected_collections)
    if selected_source_count > AtlasTaskSupervisor.MAX_COMBINED_KNOWLEDGE_SOURCES:
        st.warning(
            "A combined dataset and knowledge task can search at most "
            f"{AtlasTaskSupervisor.MAX_COMBINED_KNOWLEDGE_SOURCES} knowledge sources."
        )
    elif selected_source_count and not gemini_api_key():
        st.info("Gemini is not configured. ATLAS will show local results and retrieved evidence separately, without a generated report.")
    elif selected_source_count:
        st.caption("On submit, ATLAS sends the bounded dataset result and selected retrieved passages to Gemini for one cited synthesis.")

    with st.form("data_analysis_question_form"):
        question = st.text_input("Question", max_chars=2_000, placeholder="Which columns have missing values?")
        top_k = st.slider("Evidence passages per selected source", min_value=1, max_value=6, value=4)
        analyze = st.form_submit_button(
            "Run Data Analysis Agent",
            type="primary",
            disabled=selected_source_count > AtlasTaskSupervisor.MAX_COMBINED_KNOWLEDGE_SOURCES,
        )
    if analyze:
        try:
            st.session_state.pop(RUN_KEY, None)
            tools, setup_warnings = build_retrieval_tools(
                knowledge_service,
                selected_collections,
                include_wikipedia=use_wikipedia,
            )
            for warning in setup_warnings:
                st.warning(warning)
            generator = make_report_generator() if tools else None
            supervisor = AtlasTaskSupervisor(tools=tools, generator=generator)
            with st.spinner("Analyzing the dataset and searching selected knowledge sources…"):
                run = supervisor.run(
                    question,
                    source_ids=[tool.source_id for tool in tools],
                    top_k=top_k,
                    dataset=frame,
                    dataset_profile=profile,
                )
            st.session_state[RUN_KEY] = run
        except (DataAnalysisError, ValueError) as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"ATLAS could not complete this analysis task ({type(error).__name__}).")
    run = st.session_state.get(RUN_KEY)
    if isinstance(run, DataAnalysisRun):
        st.markdown(f"**{run.answer}**")
        if isinstance(run.data, list) and run.data:
            st.dataframe(run.data, hide_index=True, width="stretch")
        with st.expander("Agent execution trace", expanded=False):
            st.caption(f"Run `{run.run_id[:12]}` · route `{run.route}` · status `{run.status}` · {run.timings['total_ms']:.2f} ms · 0 model calls")
            for step in run.steps:
                st.markdown(f"**{step.sequence}. {step.agent} · {step.action} · {step.status}**")
                st.caption(step.detail)
    elif isinstance(run, CombinedAnalysisRun):
        if run.model_used:
            st.markdown(run.answer)
            st.caption(
                f"Route: analysis + research · {run.model_used} · {run.model_calls} report call · "
                f"{run.timings.get('total_ms', 0) / 1000:.2f} s"
            )
        else:
            st.markdown("#### Deterministic dataset result")
            st.markdown(run.analysis.answer)
            st.caption("No generated synthesis was used. Retrieved excerpts are shown separately below.")
        with st.expander("Data Analysis Agent result", expanded=not bool(run.model_used)):
            st.json(run.analysis.data, expanded=False)
        if run.sources:
            st.markdown("#### Dataset and retrieved evidence")
            for source in run.sources:
                marker = f" · cited as [{source['index']}]" if source["cited"] else ""
                with st.expander(f"{source['title']} · {source['source_name']}{marker}"):
                    if source["document_type"] == "dataset_analysis":
                        st.caption("Local dataset evidence · generated by deterministic Pandas analysis")
                    else:
                        st.caption(
                            f"{source['document_type']} · {source['source_name']} · "
                            f"similarity {source['similarity']:.3f}"
                        )
                        source_url = safe_url(source.get("url"))
                        if source_url:
                            st.markdown(f"[Open source article]({source_url})")
                    st.code(source["text"], language=None)
        for warning in run.warnings:
            st.warning(warning)
        with st.expander("Combined agent execution trace", expanded=True):
            st.caption(
                f"Run `{run.run_id[:12]}` · route `{run.route}` · status `{run.status}` · "
                f"{run.timings['total_ms']:.2f} ms · {run.model_calls} model call(s)"
            )
            for step in run.steps:
                icon = {"completed": "✓", "retrying": "↻", "failed": "!", "no_relevant_evidence": "–", "skipped": "·"}.get(step.status, "·")
                st.markdown(f"**{icon} {step.sequence}. {step.agent} · {step.action} · {step.status}**")
                if step.source_name:
                    st.caption(f"Source: {step.source_name} · attempt {step.attempt} · {step.duration_ms:.0f} ms")
                st.caption(step.detail)

st.caption("No prediction, causal claim, or time-series forecast is produced in this initial Data Analysis Lab slice.")
