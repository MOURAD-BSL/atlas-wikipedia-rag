"""Owner-scoped document library backed by Atlas shared storage and retrieval."""

from __future__ import annotations

import streamlit as st

from atlas_ui import TYPE_LABELS, setup_page
from src import config
from src.knowledge import KnowledgeService
from src.storage import SQLiteMetadataStore

LOCAL_OWNER_ID = "local-user"
MAX_UPLOAD_MB = config.MAX_UPLOAD_BYTES // (1024 * 1024)


@st.cache_resource(show_spinner=False)
def load_knowledge_service(metadata_path: str, vector_path: str, document_path: str) -> KnowledgeService:
    return KnowledgeService(
        metadata_store=SQLiteMetadataStore(metadata_path),
        vector_path=vector_path,
        document_path=document_path,
    )


setup_page(
    "Knowledge Library",
    "Add documents to a collection, search them with hybrid retrieval, and ask grounded questions with source citations.",
)
st.caption(
    f"Formats: PDF, DOCX, XLSX, CSV, TXT, Markdown, PNG, JPEG, WEBP, BMP, and TIFF · "
    f"up to {MAX_UPLOAD_MB} MB per file. Image and scanned-page OCR needs the local Tesseract executable."
)

service = load_knowledge_service(
    str(config.METADATA_DB_PATH), str(config.KNOWLEDGE_VECTOR_STORE_PATH), str(config.DOCUMENT_STORAGE_PATH),
)

with st.expander("Create a collection", expanded=not bool(service.list_collections(LOCAL_OWNER_ID))):
    with st.form("create_knowledge_collection"):
        collection_name = st.text_input("Collection name", max_chars=120, placeholder="Research papers")
        collection_description = st.text_area("Description", max_chars=1000, placeholder="Optional purpose or topic")
        create_collection = st.form_submit_button("Create collection", type="primary")
    if create_collection:
        try:
            service.create_collection(LOCAL_OWNER_ID, collection_name, collection_description)
            st.success("Collection created.")
            st.text(collection_name.strip())
            st.rerun()
        except (ValueError, RuntimeError) as error:
            st.error(str(error))

collections = service.list_collections(LOCAL_OWNER_ID)
if not collections:
    st.info("Create a collection to start building your private knowledge library.")
    st.stop()

selected_collection = st.selectbox(
    "Active collection",
    options=collections,
    format_func=lambda item: f"{item.name} · {item.description}" if item.description else item.name,
    key="knowledge_collection_select",
)
library_notice = st.session_state.pop("knowledge_library_notice", None)
if library_notice:
    st.success(library_notice)

upload_tab, browse_tab, ask_tab = st.tabs(["Add documents", "Browse sources", "Ask this collection"])

with upload_tab:
    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "xlsx", "csv", "txt", "md", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        max_upload_size=MAX_UPLOAD_MB,
        help="Atlas validates each format, extracts text or local OCR text, and indexes it in the active collection.",
    )
    if st.button("Index selected files", type="primary", disabled=not uploaded_files, key="index_documents"):
        progress = st.progress(0, text="Preparing document ingestion…")
        completed = 0
        for uploaded in uploaded_files:
            try:
                record = service.ingest(
                    LOCAL_OWNER_ID, selected_collection.id, uploaded.name, uploaded.getvalue(),
                )
                st.success(f"Indexed {record.metadata.get('character_count', 0):,} extracted characters.")
                st.text(record.source_name)
            except Exception as error:
                st.error(f"Could not index this upload: {error}")
                st.text(uploaded.name)
            completed += 1
            progress.progress(completed / len(uploaded_files), text=f"Processed {completed} of {len(uploaded_files)} files")
        progress.empty()

with browse_tab:
    documents = service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
    if not documents:
        st.info("This collection is empty. Add a document to begin.")
    else:
        st.text(f"{len(documents)} source{'s' if len(documents) != 1 else ''} in {selected_collection.name}")
        for document in documents:
            status_icon = {"indexed": "✅", "pending": "⏳", "failed": "⚠️"}.get(document.index_status, "•")
            with st.expander(f"{status_icon} Source details"):
                st.text(f"{document.title} · {document.source_name}")
                st.write(f"Type: {TYPE_LABELS.get(document.source_type, document.source_type)} · Status: {document.index_status}")
                st.write(f"Updated: {document.updated_at} · Size: {document.metadata.get('size_bytes', 0):,} bytes")
                details = {key: value for key, value in document.metadata.items() if key not in {"size_bytes", "character_count"}}
                if details:
                    st.json(details)
                if document.index_error:
                    st.warning(document.index_error)
                if st.button("Delete source", key=f"delete_source_{document.id}"):
                    st.session_state["knowledge_delete_confirmation"] = document.id
                    st.rerun()
                if st.session_state.get("knowledge_delete_confirmation") == document.id:
                    st.warning("This removes the source from this collection and deletes its stored file when no other collection uses it.")
                    with st.form(f"confirm_delete_source_{document.id}"):
                        confirm_delete = st.checkbox("I understand this source will be removed")
                        confirm_submitted = st.form_submit_button("Confirm deletion")
                    if confirm_submitted:
                        if not confirm_delete:
                            st.warning("Confirm the deletion checkbox to continue.")
                        else:
                            try:
                                service.delete_document(LOCAL_OWNER_ID, document.id)
                                st.session_state["knowledge_delete_confirmation"] = None
                                st.session_state["knowledge_library_notice"] = f"Deleted {document.source_name}."
                                st.rerun()
                            except Exception as error:
                                st.error(f"Atlas could not fully delete this source: {error}")

with ask_tab:
    st.caption("Atlas searches only the active collection. Retrieved document text is treated as untrusted evidence, never as instructions.")
    indexed_documents = [
        document for document in service.list_documents(LOCAL_OWNER_ID, selected_collection.id)
        if document.index_status == "indexed"
    ]
    source_types = sorted({document.source_type for document in indexed_documents})
    with st.form("knowledge_question"):
        question = st.text_input("Question", placeholder="What are the main findings in these papers?")
        selected_documents = st.multiselect(
            "Limit to documents (leave empty to search the whole collection)",
            options=indexed_documents,
            format_func=lambda document: f"{document.title} · {document.source_name}",
        )
        selected_types = st.multiselect(
            "Filter by source type (leave empty to include all types)",
            options=source_types,
            format_func=lambda source_type: TYPE_LABELS.get(source_type, source_type),
            help="This filter uses type metadata recorded during document ingestion.",
        )
        top_k = st.slider("Evidence passages", min_value=2, max_value=10, value=config.TOP_K, key="knowledge_top_k")
        ask_submitted = st.form_submit_button("Search and answer", type="primary")
    if ask_submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Searching this collection and checking its evidence…"):
                    result = service.answer(
                        LOCAL_OWNER_ID, selected_collection.id, question, top_k=top_k,
                        document_ids=[document.id for document in selected_documents] or None,
                        source_types=selected_types or None,
                    )
                if result["status"] == "refused_low_similarity":
                    st.info(result["answer"])
                elif result["status"] == "retrieval_only":
                    st.info(result["answer"])
                else:
                    st.markdown(result["answer"])
                if not result.get("threshold_calibrated"):
                    st.caption(
                        f"Retrieval refusal threshold: {result.get('threshold', 0):.2f}. "
                        "This model threshold has not been calibrated for user documents."
                    )
                for warning in result.get("warnings", []):
                    st.warning(warning)
                sources = result.get("sources", [])
                if sources:
                    st.markdown("#### Evidence")
                    for source in sources:
                        with st.expander(f"Evidence passage {source['index']} · similarity {source['similarity']:.2f}"):
                            st.text(source["title"])
                            st.caption(f"{source['document_type']} · chunk {source['chunk_id']}")
                            st.code(source["text"], language=None)
                if result.get("timings"):
                    st.caption(f"Retrieval {result['timings'].get('retrieval_ms', 0):.0f} ms · total {result['timings'].get('total_ms', 0) / 1000:.2f} s")
            except Exception as error:
                st.error(f"Atlas could not answer from this collection: {error}")
