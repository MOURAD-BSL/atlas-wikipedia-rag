"""Gemini Vision image analysis coordinated with ATLAS retrieval agents."""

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
from src.agents import AtlasTaskSupervisor, MultimodalRun
from src.document_processing import DocumentProcessingError
from src.image_processing import decode_image
from src.multimodal import (
    GeminiVisionAnalyzer,
    MultimodalCapabilityUnavailable,
    MultimodalError,
)


@st.cache_resource(show_spinner=False)
def load_vision_analyzer(model: str) -> GeminiVisionAnalyzer:
    """Cache the configured provider client; image bytes are submitted only on demand."""
    return GeminiVisionAnalyzer(model=model)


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


def _display_run(result: MultimodalRun) -> None:
    if result.status == "failed":
        st.error(result.answer)
    elif result.status == "image_only":
        st.markdown("### Image analysis")
        st.markdown(result.answer)
    elif result.status == "refused_no_evidence":
        st.info(result.answer)
    else:
        st.markdown("### Knowledge-backed report")
        st.markdown(result.answer)

    models = [f"Vision: {result.vision_model}" if result.vision_model else None]
    if result.report_model:
        models.append(f"Report: {result.report_model}")
    models = [model for model in models if model]
    st.caption(
        f"Route: {result.route.replace('_', ' ').title()} · "
        f"{' · '.join(models) if models else 'No model call completed'} · "
        f"{result.model_calls} model call(s) · {result.timings.get('total_ms', 0) / 1000:.2f} s"
    )

    if result.observation and result.status != "failed":
        with st.expander("Direct visual observation · unverified model output"):
            st.markdown(result.observation)
            st.caption("Generated from the uploaded image by Gemini Vision; it is not an external source.")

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
            title = source["title"]
            with st.expander(f"Evidence [{index}] · {title}{marker}"):
                document_type = source.get("document_type", "source")
                if document_type == "image_observation":
                    st.caption("Gemini Vision observation · model-derived and unverified, not an external citation")
                else:
                    source_name = source.get("source_name", "Knowledge source")
                    st.caption(
                        f"{TYPE_LABELS.get(document_type, document_type)} · {source_name} · "
                        f"similarity {float(source.get('similarity') or 0):.3f}"
                    )
                st.code(source["text"], language=None)


setup_page(
    "Multimodal Studio",
    "Analyze an image, search selected ATLAS knowledge, and review how agents connect the evidence.",
)

api_key = gemini_api_key()
api_key_configured = bool(api_key)
max_upload_mb = config.MAX_UPLOAD_BYTES // (1024 * 1024)
st.caption(
    f"Supported images: PNG, JPEG, WEBP, BMP, and TIFF · up to {max_upload_mb} MB. "
    "Submitting sends the image to Gemini Vision. When a knowledge collection is selected, "
    "ATLAS may also send the bounded visual observation and retrieved excerpts to Gemini for one cited report."
)
if not api_key_configured:
    st.info("Image understanding is unavailable until GEMINI_API_KEY is set in .env. OCR indexing in the Knowledge Library is a separate local capability.")

uploaded = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
    max_upload_size=max_upload_mb,
    key="multimodal_image_upload",
)

image_data = b""
image_valid = False
if uploaded is not None:
    image_data = uploaded.getvalue()
    try:
        preview, _ = decode_image(image_data, uploaded.name)
        st.image(preview, caption=uploaded.name, alt=f"Preview of {uploaded.name}", width="stretch")
        image_valid = True
    except DocumentProcessingError as error:
        st.error(str(error))

question = st.text_area(
    "What should ATLAS inspect?",
    value="Describe the main visual elements and any relationships between them.",
    max_chars=2_000,
)

service = load_knowledge_service(
    str(config.METADATA_DB_PATH), str(config.KNOWLEDGE_VECTOR_STORE_PATH), str(config.DOCUMENT_STORAGE_PATH),
)
collections = service.list_collections(LOCAL_OWNER_ID)
collection_options = [None, *collections]
selected_collection = st.selectbox(
    "Related knowledge collection (optional)",
    options=collection_options,
    format_func=lambda item: "Skip knowledge search" if item is None else item.name,
    help="The shared supervisor can route a bounded search to this collection and combine retrieved passages with the image observation.",
)

selected_documents = []
if selected_collection is not None:
    documents = [
        document for document in service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
        if document.index_status == "indexed"
    ]
    if documents:
        selected_documents = st.multiselect(
            "Limit lookup to documents (leave empty for the whole collection)",
            options=documents,
            format_func=lambda document: f"{document.title} · {document.source_name}",
            key=f"multimodal_documents_{selected_collection.id}",
        )
    else:
        st.info("This collection has no indexed documents yet; image understanding can still run without knowledge retrieval.")

if st.button("Analyze image", type="primary", disabled=not image_valid or not question.strip()):
    try:
        selected_collections = [selected_collection] if selected_collection is not None and documents else []
        document_ids_by_collection = (
            {selected_collection.id: [document.id for document in selected_documents]}
            if selected_collections and selected_documents
            else None
        )
        with st.spinner("Supervisor is planning the image-analysis task…"):
            tools, setup_warnings = build_retrieval_tools(
                service,
                selected_collections,
                include_wikipedia=False,
                document_ids_by_collection=document_ids_by_collection,
            )
            analyzer = load_vision_analyzer(config.GEMINI_VISION_MODEL)
            generator = make_report_generator(api_key) if tools and api_key_configured else None
            result = AtlasTaskSupervisor(tools, generator).run(
                question,
                source_ids=[tool.source_id for tool in tools],
                top_k=config.TOP_K,
                image_filename=uploaded.name,
                image_payload=image_data,
                vision_analyzer=analyzer,
            )
        if setup_warnings:
            result.warnings.extend(setup_warnings)
        signature = _request_signature(
            image_data,
            question.strip(),
            selected_collection.id if selected_collection is not None else None,
            [document.id for document in selected_documents],
        )
        st.session_state["atlas_multimodal_latest"] = (signature, result)
    except (MultimodalCapabilityUnavailable, MultimodalError, DocumentProcessingError, ValueError, RuntimeError) as error:
        st.session_state.pop("atlas_multimodal_latest", None)
        st.error(str(error))

if uploaded is not None and image_valid:
    signature = _request_signature(
        image_data,
        question.strip(),
        selected_collection.id if selected_collection is not None else None,
        [document.id for document in selected_documents],
    )
    latest = st.session_state.get("atlas_multimodal_latest")
    if latest and latest[0] == signature:
        _display_run(latest[1])
