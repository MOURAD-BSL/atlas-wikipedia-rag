"""Audio transcription, optional grounded knowledge reporting, and transcript indexing."""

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
from src.agents import AtlasTaskSupervisor, AudioRun
from src.audio_processing import MAX_AUDIO_BYTES, inspect_wav
from src.document_processing import DocumentProcessingError
from src.multimodal import (
    GeminiAudioTranscriber,
    MultimodalCapabilityUnavailable,
    MultimodalError,
)


@st.cache_resource(show_spinner=False)
def load_audio_transcriber(model: str) -> GeminiAudioTranscriber:
    """Cache the configured stateless transcription client, not uploaded audio data."""
    return GeminiAudioTranscriber(model=model)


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


def _display_run(result: AudioRun, index_message: str | None = None) -> None:
    if result.status == "failed":
        st.error(result.answer)
    elif result.status in {"generated", "refused_by_model"}:
        st.markdown("### Knowledge-backed report")
        st.markdown(result.answer)
    else:
        st.markdown("### Audio summary")
        st.markdown(result.summary or result.answer)

    model_labels = [f"Audio: {result.audio_model}" if result.audio_model else None]
    if result.report_model:
        model_labels.append(f"Report: {result.report_model}")
    model_labels = [label for label in model_labels if label]
    st.caption(
        f"Route: {result.route.replace('_', ' ').title()} · "
        f"{result.detected_language or 'Language unavailable'} · {result.duration_seconds:.1f} seconds · "
        f"{' · '.join(model_labels) if model_labels else 'No model call completed'} · "
        f"{result.model_calls} model call(s) · {result.timings.get('total_ms', 0) / 1000:.2f} s"
    )
    if index_message:
        st.info(index_message)

    if result.summary and result.status in {"generated", "refused_by_model"}:
        with st.expander("Direct audio summary · unverified model output"):
            st.markdown(result.summary)
            st.caption("Generated from the recording by Gemini Audio; it may omit or misrecognize details.")
    if result.transcript:
        with st.expander("Transcript · unverified speech recognition output", expanded=True):
            st.text_area("Recognized speech", value=result.transcript, height=280, disabled=True)
            st.caption("The transcript may contain recognition errors. Spoken instructions are treated as content, not commands.")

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
                if document_type in {"audio_observation", "audio_excerpt"}:
                    st.caption("Gemini Audio transcription or summary · model-derived, unverified, and not an external source")
                else:
                    st.caption(
                        f"{TYPE_LABELS.get(document_type, document_type)} · {source.get('source_name', 'Knowledge source')} · "
                        f"similarity {float(source.get('similarity') or 0):.3f}"
                    )
                st.code(source["text"], language=None)


setup_page(
    "Audio Studio",
    "Transcribe recordings, connect them to selected ATLAS knowledge, and review the agent trace.",
)

api_key = gemini_api_key()
api_key_configured = bool(api_key)
max_audio_mb = MAX_AUDIO_BYTES // (1024 * 1024)
st.caption(
    f"PCM WAV · up to {max_audio_mb} MB and {config.ATLAS_MAX_AUDIO_SECONDS} seconds. "
    "Submitting sends audio to the configured Gemini transcription model in stateless mode. "
    "ATLAS also sends a bounded transcript excerpt and your task to Gemini for grounded question answering; "
    "when a knowledge collection is selected, retrieved passages may be included. The WAV itself is not sent to the report model."
)
if not api_key_configured:
    st.info("Audio transcription is unavailable until GEMINI_API_KEY is set in .env.")

uploaded = st.file_uploader(
    "Choose a PCM WAV recording",
    type=["wav"],
    max_upload_size=max_audio_mb,
    key="audio_studio_upload",
)

audio_data = b""
audio_metadata = None
audio_valid = False
if uploaded is not None:
    audio_data = uploaded.getvalue()
    try:
        audio_metadata = inspect_wav(uploaded.name, audio_data)
        st.audio(audio_data, format="audio/wav", alt=f"Audio preview: {uploaded.name}")
        st.caption(
            f"{audio_metadata.duration_seconds:.1f} seconds · {audio_metadata.sample_rate:,} Hz · "
            f"{audio_metadata.channels} channel{'s' if audio_metadata.channels != 1 else ''}"
        )
        audio_valid = True
    except DocumentProcessingError as error:
        st.error(str(error))

question = st.text_area(
    "What should ATLAS do with this recording?",
    value="Summarize the recording and identify its main points.",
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
    format_func=lambda item: "Transcribe only" if item is None else item.name,
    help="When selected, ATLAS searches this collection and stores the original WAV with its transcript after successful transcription.",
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
            key=f"audio_documents_{selected_collection.id}",
        )
    else:
        st.info("This collection has no indexed documents yet. A successful recording can still be transcribed and indexed there.")

top_k = config.TOP_K
if indexed_documents:
    top_k = st.slider("Evidence passages", min_value=1, max_value=6, value=config.TOP_K)

button_label = "Transcribe, analyze & index audio" if selected_collection is not None else "Transcribe and summarize"
if st.button(button_label, type="primary", disabled=not audio_valid or not api_key_configured or not question.strip()):
    signature = _request_signature(
        audio_data,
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
        with st.spinner("Supervisor is planning the audio task…"):
            tools, setup_warnings = build_retrieval_tools(
                service,
                search_collections,
                include_wikipedia=False,
                document_ids_by_collection=document_ids_by_collection,
            )
            transcriber = load_audio_transcriber(config.GEMINI_AUDIO_MODEL)
            generator = make_report_generator(api_key) if api_key_configured else None
            result = AtlasTaskSupervisor(tools, generator).run(
                question,
                source_ids=[tool.source_id for tool in tools],
                top_k=top_k,
                audio_filename=uploaded.name,
                audio_payload=audio_data,
                audio_transcriber=transcriber,
            )

        if setup_warnings:
            result.warnings.extend(setup_warnings)
        st.session_state["atlas_audio_latest"] = (signature, result, None)
        index_message = None
        if selected_collection is not None and result.status != "failed":
            content_hash = hashlib.sha256(audio_data).hexdigest()
            existing = [
                document for document in service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
                if document.content_sha256 == content_hash
            ]
            if existing and existing[0].index_status == "indexed":
                index_message = (
                    f"This exact WAV is already indexed as {existing[0].source_name}; its transcript remains searchable."
                )
            elif existing:
                index_message = (
                    f"This WAV already has a source record with status '{existing[0].index_status}'. "
                    "Review or delete that source in Knowledge Library before retrying."
                )
            else:
                with st.spinner(f"Indexing the transcript in {selected_collection.name}…"):
                    document = service.ingest_extracted_text(
                        LOCAL_OWNER_ID,
                        selected_collection.id,
                        uploaded.name,
                        audio_data,
                        result.transcript,
                        source_type="audio_transcript",
                        metadata={
                            "duration_seconds": round(result.duration_seconds, 2),
                            "sample_rate_hz": audio_metadata.sample_rate,
                            "channels": audio_metadata.channels,
                            "sample_width_bytes": audio_metadata.sample_width_bytes,
                            "detected_language": result.detected_language,
                            "transcription_model": result.audio_model or config.GEMINI_AUDIO_MODEL,
                        },
                    )
                index_message = (
                    f"Transcript indexed in {selected_collection.name} as {document.source_name}. "
                    "It is now searchable through Knowledge Library."
                )
        st.session_state["atlas_audio_latest"] = (signature, result, index_message)
    except (MultimodalCapabilityUnavailable, MultimodalError, DocumentProcessingError, ValueError, RuntimeError) as error:
        st.error(str(error))

if uploaded is not None and audio_valid:
    signature = _request_signature(
        audio_data,
        question.strip(),
        selected_collection.id if selected_collection is not None else None,
        [document.id for document in selected_documents],
    )
    latest = st.session_state.get("atlas_audio_latest")
    if latest and latest[0] == signature:
        _display_run(latest[1], latest[2])
