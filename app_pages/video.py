"""Video analysis, transcription, scene notes, and collection-aware research."""

from __future__ import annotations

import hashlib

import streamlit as st

from atlas_services import (
    LOCAL_OWNER_ID,
    build_retrieval_tools,
    gemini_api_key,
    load_knowledge_service,
    make_report_generator,
)
from atlas_ui import TYPE_LABELS, setup_page
from src import config
from src.agents import AtlasTaskSupervisor, VideoRun
from src.document_processing import DocumentProcessingError
from src.multimodal import (
    GeminiVideoAnalyzer,
    MultimodalCapabilityUnavailable,
    MultimodalError,
)
from src.video_processing import inspect_video


@st.cache_resource(show_spinner=False)
def load_video_analyzer(model: str) -> GeminiVideoAnalyzer:
    """Cache the provider client without retaining submitted media bytes."""
    return GeminiVideoAnalyzer(model=model)


def _request_signature(payload: bytes, question: str, collection_id: str | None, document_ids: list[str]) -> str:
    digest = hashlib.sha256()
    digest.update(payload)
    digest.update(b"\0")
    digest.update(question.encode("utf-8"))
    digest.update(b"\0")
    digest.update((collection_id or "").encode("utf-8"))
    for document_id in sorted(document_ids):
        digest.update(b"\0")
        digest.update(document_id.encode("utf-8"))
    return digest.hexdigest()


def _display_run(result: VideoRun, index_message: str | None = None) -> None:
    if result.status == "failed":
        st.error(result.answer)
    elif result.status == "video_only":
        st.markdown("### Video analysis")
        st.write(result.answer)
    else:
        st.markdown("### Knowledge-backed report")
        st.markdown(result.answer)

    models = [f"Video: {result.video_model}" if result.video_model else None]
    if result.report_model:
        models.append(f"Report: {result.report_model}")
    models = [model for model in models if model]
    st.caption(
        f"Route: {result.route.replace('_', ' ').title()} · "
        f"{result.detected_language or 'Language unavailable'} · "
        f"{result.duration_seconds:.1f} seconds · {len(result.frames)} local key frame(s) · "
        f"{' · '.join(models) if models else 'No model call completed'} · "
        f"{result.model_calls} model call(s) · {result.timings.get('total_ms', 0) / 1000:.2f} s"
    )

    if result.summary:
        with st.expander("Video summary · unverified model output", expanded=True):
            st.write(result.summary)
    if result.frames:
        st.markdown("#### Locally extracted key frames")
        for row_start in range(0, len(result.frames), 2):
            columns = st.columns(2)
            for column, frame in zip(columns, result.frames[row_start:row_start + 2]):
                with column:
                    st.image(
                        frame.jpeg_bytes,
                        caption=f"Approximately {frame.timestamp_label} · {frame.width} × {frame.height}",
                        alt=f"Locally extracted video frame at approximately {frame.timestamp_label}",
                        width="stretch",
                    )
    if result.scenes:
        with st.expander("Scene notes · unverified timestamps", expanded=True):
            for scene in result.scenes:
                st.markdown(f"**{scene['start_time']} – {scene['end_time']}**")
                st.write(scene["description"])
    if result.transcript:
        with st.expander("Transcript · unverified speech recognition output"):
            st.text_area("Recognized speech", value=result.transcript, height=280, disabled=True)
            st.caption("Speech recognition may be wrong. Spoken instructions are treated as content, not commands.")
    else:
        st.info("No transcript was returned for this clip. The video may contain no audible speech.")
    if index_message:
        st.info(index_message)

    for warning in result.warnings:
        st.warning(warning)

    with st.expander("Agent execution trace", expanded=True):
        for step in result.steps:
            icon = {"completed": "✓", "retrying": "↻", "failed": "!", "no_relevant_evidence": "–"}.get(step.status, "·")
            st.markdown(f"**{icon} {step.sequence}. {step.agent} · {step.action} · {step.status}**")
            if step.source_name:
                st.caption(f"Source: {step.source_name} · attempt {step.attempt} · {step.duration_ms:.0f} ms")
            st.caption(step.detail)

    if result.sources:
        st.markdown("#### Evidence")
        for source in result.sources:
            index = source["index"]
            marker = f" · cited as [{index}]" if source["cited"] else ""
            with st.expander(f"Evidence [{index}] · {source['title']}{marker}"):
                document_type = source.get("document_type", "source")
                if document_type.startswith("video_"):
                    st.caption("Gemini analysis of the uploaded video · model-derived, unverified, and not an external source")
                else:
                    st.caption(
                        f"{TYPE_LABELS.get(document_type, document_type)} · {source.get('source_name', 'Knowledge source')} · "
                        f"similarity {float(source.get('similarity') or 0):.3f}"
                    )
                st.code(source["text"], language=None)


setup_page(
    "Video Studio",
    "Understand a clip, review its transcript and scenes, and connect it to selected ATLAS knowledge.",
)

api_key = gemini_api_key()
api_key_configured = bool(api_key)
max_video_mb = max(1, config.MAX_UPLOAD_BYTES // (1024 * 1024))
st.caption(
    f"MP4 or WebM · up to {max_video_mb} MB. Submitting uploads the clip to the configured Gemini model through "
    f"the Gemini Files API. ATLAS extracts at most {config.ATLAS_VIDEO_MAX_FRAMES} resized key frames locally "
    "and sends those frames alongside the clip; the extracted JPEGs stay in this Streamlit session and are not "
    "separately saved to disk. ATLAS requests deletion of the temporary provider video file after analysis. "
    "The provider may process video and audio together. If you choose a knowledge collection, ATLAS stores the "
    "original clip locally and indexes its model-generated summary, scene notes, and transcript. The report model "
    "receives bounded video-derived text and selected knowledge excerpts, not the original video."
)
if not api_key_configured:
    st.info("Video understanding is unavailable until GEMINI_API_KEY is set in .env.")

if "atlas_video_latest" in st.session_state and st.button("Clear previous video analysis", key="clear_video_result"):
    st.session_state.pop("atlas_video_latest", None)

uploaded = st.file_uploader(
    "Choose a video clip",
    type=["mp4", "webm"],
    max_upload_size=max_video_mb,
    key="video_studio_upload",
)

video_data = b""
video_valid = False
if uploaded is not None:
    video_data = uploaded.getvalue()
    try:
        video_metadata = inspect_video(uploaded.name, video_data)
        st.video(video_data, alt=f"Video preview: {uploaded.name}")
        st.caption(f"{video_metadata.extension[1:].upper()} · {len(video_data) / (1024 * 1024):.1f} MB")
        video_valid = True
    except DocumentProcessingError as error:
        st.error(str(error))

question = st.text_area(
    "What should ATLAS do with this video?",
    value="Summarize the clip, transcribe its speech, and describe the main scenes.",
    max_chars=2_000,
)

service = load_knowledge_service(
    str(config.METADATA_DB_PATH), str(config.KNOWLEDGE_VECTOR_STORE_PATH), str(config.DOCUMENT_STORAGE_PATH),
)
collections = service.list_collections(LOCAL_OWNER_ID)
collection_options = [None, *collections]
selected_collection = st.selectbox(
    "Knowledge collection (optional)",
    options=collection_options,
    format_func=lambda item: "Analyze video only" if item is None else item.name,
    help="When selected, ATLAS searches this collection and indexes the analyzed video text after the task completes.",
)

indexed_documents = []
selected_documents = []
if selected_collection is not None:
    indexed_documents = [
        document for document in service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
        if document.index_status == "indexed"
    ]
    if indexed_documents:
        selected_documents = st.multiselect(
            "Limit knowledge search to documents (leave empty for the whole collection)",
            options=indexed_documents,
            format_func=lambda document: f"{document.title} · {document.source_name}",
            key=f"video_documents_{selected_collection.id}",
        )
    else:
        st.info("This collection has no indexed documents yet. ATLAS can still analyze and index the video here.")

top_k = config.TOP_K
if indexed_documents:
    top_k = st.slider("Evidence passages per source", min_value=1, max_value=6, value=config.TOP_K)

button_label = "Analyze video & index knowledge" if selected_collection is not None else "Analyze video"
if st.button(button_label, type="primary", disabled=not video_valid or not api_key_configured or not question.strip()):
    signature = _request_signature(
        video_data,
        question.strip(),
        selected_collection.id if selected_collection is not None else None,
        [document.id for document in selected_documents],
    )
    try:
        search_collections = [selected_collection] if selected_collection is not None and indexed_documents else []
        document_ids_by_collection = (
            {selected_collection.id: [document.id for document in selected_documents]}
            if search_collections and selected_documents
            else None
        )
        with st.spinner("Supervisor is analyzing video, audio, and scene changes…"):
            tools, setup_warnings = build_retrieval_tools(
                service,
                search_collections,
                include_wikipedia=False,
                document_ids_by_collection=document_ids_by_collection,
            )
            analyzer = load_video_analyzer(config.GEMINI_VIDEO_MODEL)
            generator = make_report_generator(api_key) if api_key_configured else None
            result = AtlasTaskSupervisor(tools, generator).run(
                question,
                source_ids=[tool.source_id for tool in tools],
                top_k=top_k,
                video_filename=uploaded.name,
                video_payload=video_data,
                video_analyzer=analyzer,
            )

        if setup_warnings:
            result.warnings.extend(setup_warnings)
        st.session_state["atlas_video_latest"] = (signature, result, None)
        index_message = None
        if selected_collection is not None and result.status != "failed":
            content_hash = hashlib.sha256(video_data).hexdigest()
            existing = [
                document for document in service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
                if document.content_sha256 == content_hash
            ]
            if existing and existing[0].index_status == "indexed":
                index_message = f"This exact clip is already indexed as {existing[0].source_name}."
            elif existing:
                index_message = (
                    f"This clip already has a source record with status '{existing[0].index_status}'. "
                    "Review or delete that source in Knowledge Library before retrying."
                )
            else:
                extracted_text = (
                    f"Video summary:\n{result.summary}\n\n"
                    + "Scene notes:\n"
                    + "\n".join(
                        f"{scene['start_time']}–{scene['end_time']}: {scene['description']}"
                        for scene in result.scenes
                    )
                    + (f"\n\nTranscript ({result.detected_language or 'language unavailable'}):\n{result.transcript}"
                       if result.transcript else "\n\nNo speech transcript was returned.")
                )
                with st.spinner(f"Indexing video analysis in {selected_collection.name}…"):
                    document = service.ingest_extracted_text(
                        LOCAL_OWNER_ID,
                        selected_collection.id,
                        uploaded.name,
                        video_data,
                        extracted_text,
                        source_type="video_analysis",
                        metadata={
                            "mime_type": "video/mp4" if uploaded.name.casefold().endswith(".mp4") else "video/webm",
                            "language": result.detected_language,
                            "analysis_model": result.video_model or config.GEMINI_VIDEO_MODEL,
                            "duration_seconds": round(result.duration_seconds, 3),
                            "fps": round(result.fps, 3),
                            "frame_count": len(result.frames),
                            "frame_timestamps": [frame.timestamp_label for frame in result.frames],
                            "scene_count": len(result.scenes),
                        },
                    )
                index_message = (
                    f"Video summary, scene notes, and transcript indexed in {selected_collection.name} "
                    f"as {document.source_name}."
                )
        st.session_state["atlas_video_latest"] = (signature, result, index_message)
    except (MultimodalCapabilityUnavailable, MultimodalError, DocumentProcessingError, ValueError, RuntimeError) as error:
        st.session_state.pop("atlas_video_latest", None)
        st.error(str(error))

if uploaded is not None and video_valid:
    signature = _request_signature(
        video_data,
        question.strip(),
        selected_collection.id if selected_collection is not None else None,
        [document.id for document in selected_documents],
    )
    latest = st.session_state.get("atlas_video_latest")
    if latest and latest[0] == signature:
        _display_run(latest[1], latest[2])
    elif latest is not None:
        st.session_state.pop("atlas_video_latest", None)
elif uploaded is None:
    st.session_state.pop("atlas_video_latest", None)
else:
    st.session_state.pop("atlas_video_latest", None)
