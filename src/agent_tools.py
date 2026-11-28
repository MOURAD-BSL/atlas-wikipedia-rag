"""Concrete read-only retrieval tools for ATLAS agents."""

from __future__ import annotations

from typing import Any, Sequence

from . import config
from .embeddings import resolve_spec
from .knowledge import KnowledgeService
from .retrieval import SearchResult
from .storage import KnowledgeCollection


class KnowledgeCollectionSearchTool:
    """Search one owner-scoped document collection with its existing hybrid retriever."""

    def __init__(
        self,
        service: KnowledgeService,
        owner_id: str,
        collection: KnowledgeCollection,
        *,
        document_ids: Sequence[str] | None = None,
    ) -> None:
        self.service = service
        self.owner_id = owner_id
        self.collection = collection
        selected_ids = list(document_ids or ())
        if any(not isinstance(document_id, str) or not document_id.strip() for document_id in selected_ids):
            raise ValueError("Selected document IDs must be non-empty text IDs.")
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError("Select each document only once.")
        if selected_ids:
            documents = service.list_documents(owner_id, collection.id)
            available = {document.id: document for document in documents}
            if any(document_id not in available for document_id in selected_ids):
                raise ValueError("One or more selected documents are unavailable in this collection.")
            if any(available[document_id].index_status != "indexed" for document_id in selected_ids):
                raise ValueError("One or more selected documents are not indexed yet.")
        self.document_ids = tuple(selected_ids) or None
        self.source_id = f"collection:{collection.id}"
        self.name = collection.name
        spec = resolve_spec(config.EMBEDDING_MODEL)
        self.threshold = float(spec.default_threshold)
        self.threshold_calibrated = bool(spec.threshold_calibrated)

    def search(self, query: str, *, top_k: int) -> SearchResult:
        return self.service.search(
            self.owner_id,
            self.collection.id,
            query,
            top_k=top_k,
            mode="hybrid",
            document_ids=self.document_ids,
        )


class WikipediaSearchTool:
    """Search the existing Wikipedia RAG index without invoking a second answer model."""

    source_id = "wikipedia"
    name = "Wikipedia"

    def __init__(self, chatbot: Any) -> None:
        self.chatbot = chatbot
        self.threshold = float(chatbot.threshold)
        self.threshold_calibrated = bool(chatbot.manifest.get("threshold_calibrated", True))

    def search(self, query: str, *, top_k: int) -> SearchResult:
        return self.chatbot.retriever.search(
            query,
            k=top_k,
            mode=config.RETRIEVAL_MODE,
            per_doc=config.MAX_CHUNKS_PER_DOC,
        )


class UnavailableSearchTool:
    """Represent a selected source that failed to initialize so the supervisor can trace it."""

    def __init__(self, source_id: str, name: str, failure_type: str) -> None:
        self.source_id = source_id
        self.name = name
        self.failure_type = failure_type
        self.threshold = 1.0
        self.threshold_calibrated = True

    def search(self, query: str, *, top_k: int) -> SearchResult:
        raise RuntimeError(f"{self.name} failed to initialize ({self.failure_type}).")
