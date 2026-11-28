"""Shared Streamlit-facing service, provider, and retrieval-tool construction."""

from __future__ import annotations

import os
from typing import Mapping, Sequence

import streamlit as st

from chatbot import WikipediaRAGChatbot
from src import config
from src.agent_tools import KnowledgeCollectionSearchTool, UnavailableSearchTool, WikipediaSearchTool
from src.agents import AGENT_SYSTEM_INSTRUCTION, RetrievalAgentTool
from src.knowledge import KnowledgeService
from src.llm import GeminiGenerator
from src.storage import KnowledgeCollection, SQLiteMetadataStore

LOCAL_OWNER_ID = "local-user"
INVALID_API_KEYS = {"your_gemini_api_key_here", "your_api_key_here"}


@st.cache_resource(show_spinner=False)
def load_knowledge_service(metadata_path: str, vector_path: str, document_path: str) -> KnowledgeService:
    """Return the shared collection service for the configured local data paths."""
    return KnowledgeService(
        metadata_store=SQLiteMetadataStore(metadata_path),
        vector_path=vector_path,
        document_path=document_path,
    )


@st.cache_resource(show_spinner=False)
def load_wikipedia_chatbot() -> WikipediaRAGChatbot:
    """Load the preserved Wikipedia RAG pipeline when a task selects it."""
    return WikipediaRAGChatbot()


def gemini_api_key() -> str:
    """Read the configured Gemini key without exposing it to page output or logs."""
    value = os.getenv("GEMINI_API_KEY", "").strip()
    return "" if value.casefold() in INVALID_API_KEYS else value


def make_report_generator(api_key: str | None = None) -> GeminiGenerator | None:
    """Construct the existing bounded Gemini report provider only when a key is configured."""
    key = gemini_api_key() if api_key is None else api_key.strip()
    if not key or key.casefold() in INVALID_API_KEYS:
        return None
    return GeminiGenerator(
        api_key=key,
        model=config.GEMINI_MODEL,
        fallback_model=config.GEMINI_FALLBACK_MODEL,
        timeout_seconds=min(config.GEMINI_TIMEOUT_SECONDS, 30.0),
        max_retries=1,
        system_instruction=AGENT_SYSTEM_INSTRUCTION,
    )


def build_retrieval_tools(
    service: KnowledgeService,
    collections: Sequence[KnowledgeCollection],
    *,
    include_wikipedia: bool,
    document_ids_by_collection: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[RetrievalAgentTool], list[str]]:
    """Build actual read-only search tools and safe setup warnings for selected sources."""
    tools: list[RetrievalAgentTool] = []
    warnings: list[str] = []
    if include_wikipedia:
        try:
            tools.append(WikipediaSearchTool(load_wikipedia_chatbot()))
        except Exception as error:
            warnings.append(
                "The Wikipedia retrieval index could not be initialized; its search will be recorded as unavailable."
            )
            tools.append(UnavailableSearchTool("wikipedia", "Wikipedia", type(error).__name__))
    for collection in collections:
        try:
            tools.append(KnowledgeCollectionSearchTool(
                service,
                LOCAL_OWNER_ID,
                collection,
                document_ids=(document_ids_by_collection or {}).get(collection.id),
            ))
        except Exception as error:
            warnings.append(
                f"The {collection.name} collection could not be initialized; its search will be recorded as unavailable."
            )
            tools.append(UnavailableSearchTool(
                f"collection:{collection.id}", collection.name, type(error).__name__,
            ))
    return tools, warnings
