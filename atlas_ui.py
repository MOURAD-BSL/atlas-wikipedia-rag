"""Shared Streamlit helpers for all Atlas pages: styling, cached loaders and source rendering."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from src import config
from src.indexing import MANIFEST_NAME, read_manifest

TYPE_LABELS = {
    "population_table": "Population table", "country_article": "Country article", "page_overview": "Page overview",
    "text": "Text file", "markdown": "Markdown", "csv": "CSV dataset", "pdf": "PDF",
    "docx": "Word document", "xlsx": "Excel workbook", "image_ocr": "Image OCR text",
    "audio_transcript": "Audio transcript",
    "audio_observation": "Audio transcription and summary",
    "audio_excerpt": "Audio transcript excerpt",
    "video_analysis": "Video analysis and transcript",
    "video_observation": "Video observation",
    "video_scene": "Video scene notes",
    "video_transcript_excerpt": "Video transcript excerpt",
}
TYPE_COLORS = {
    "population_table": "#2f6f9f", "country_article": "#1f8a5b", "page_overview": "#c9792a",
    "image_ocr": "#7356a8",
}
CHART_COLORS = ["#1f8a5b", "#2f6f9f", "#c9792a", "#7a5aa6", "#8a8f98"]

_CSS = """
<style>
.block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 5rem; }
h1 { font-size: 1.75rem !important; letter-spacing: -0.02em; margin-bottom: .15rem; }
h2, h3 { letter-spacing: -0.01em; }
[data-testid="stSidebar"] { border-right: 1px solid #dde6df; }
.atlas-sub { color: #4b5b52; font-size: .95rem; margin: 0 0 1rem; }
.atlas-chip { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 650;
              margin: 0 6px 6px 0; border: 1px solid; line-height: 1.5; }
.atlas-chip.cited { background:#e3f3ea; color:#0f5a3f; border-color:#b4d9c4; }
.atlas-chip.plain { background:#f1f3f2; color:#46544b; border-color:#d9dfdb; }
.atlas-meta { color:#4b5b52; font-size:.82rem; margin: 0 0 .4rem; }
.atlas-excerpt { border-left: 3px solid #9cc7ae; padding: .55rem .85rem; background:#f4f8f5; color:#1f2d25;
                 font-size:.9rem; line-height:1.6; overflow-wrap:anywhere; border-radius: 0 6px 6px 0; margin: .2rem 0 .6rem; }
.atlas-timing { color:#4b5b52; font-size:.78rem; margin-top:.35rem; }
.atlas-status { display:inline-block; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:650; }
.atlas-status.ok { background:#e3f3ea; color:#0f5a3f; } .atlas-status.warn { background:#fdf0dc; color:#7a4a05; }
.atlas-status.bad { background:#fbe4e1; color:#8a241a; }
[data-testid="stChatMessage"] { border: 1px solid #dde6df; border-radius: 12px; background: #ffffff; padding: .9rem 1.1rem; }
[data-testid="stChatMessageContent"] p { line-height: 1.7; }
[data-testid="stExpander"] { background: #ffffff; border-radius: 10px; }
</style>
"""


def setup_page(title: str, subtitle: str = "") -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="atlas-sub">{html.escape(subtitle)}</p>', unsafe_allow_html=True)


def safe_url(value: Any) -> str:
    url = str(value or "").strip()
    return url if urlparse(url).scheme in {"http", "https"} else ""


# ---------------------------------------------------------------------------------------- cached loaders
def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner=False)
def _table(mtime: float) -> pd.DataFrame:
    return pd.read_csv(config.CSV_PATH) if config.CSV_PATH.is_file() else pd.DataFrame()


def load_table() -> pd.DataFrame:
    return _table(_mtime(config.CSV_PATH))


@st.cache_data(show_spinner=False)
def _documents(mtime: float) -> pd.DataFrame:
    if not config.DOCUMENTS_PATH.is_file():
        return pd.DataFrame()
    rows = [json.loads(line) for line in config.DOCUMENTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    df["words"] = df["text"].str.split().str.len()
    return df


def load_documents_df() -> pd.DataFrame:
    return _documents(_mtime(config.DOCUMENTS_PATH))


@st.cache_data(show_spinner=False)
def _result(name: str, mtime: float) -> dict[str, Any] | None:
    path = config.RESULTS_DIR / f"{name}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_result(name: str) -> dict[str, Any] | None:
    return _result(name, _mtime(config.RESULTS_DIR / f"{name}.json"))


def result_names(prefix: str) -> list[str]:
    return sorted(p.stem for p in config.RESULTS_DIR.glob(f"{prefix}*.json")) if config.RESULTS_DIR.is_dir() else []


def index_manifest() -> dict[str, Any]:
    return read_manifest(config.VECTOR_STORE_PATH)


def index_signature() -> str:
    """Changes whenever the index is rebuilt, so the cached chatbot is reloaded (no stale index)."""
    path = config.VECTOR_STORE_PATH / MANIFEST_NAME
    return f"{path}:{_mtime(path)}"


@st.cache_resource(show_spinner=False)
def load_chatbot(signature: str):
    """Load the embedding model + Chroma index ONCE per Streamlit process (and again after a rebuild)."""
    from chatbot import WikipediaRAGChatbot

    bot = WikipediaRAGChatbot()
    bot.warmup()
    return bot


# ---------------------------------------------------------------------------------------- sidebar
def sidebar_status() -> None:
    manifest = index_manifest()
    with st.sidebar:
        if manifest:
            st.markdown('<span class="atlas-status ok">Index ready</span>', unsafe_allow_html=True)
            st.caption(
                f"{manifest.get('chunk_count', '?')} chunks · {str(manifest.get('embedding_model', '')).split('/')[-1]}\n\n"
                f"Chunking: {manifest.get('chunk_method', 'fixed')} {manifest.get('chunk_size', manifest.get('chunk_words', ''))}/"
                f"{manifest.get('chunk_overlap', manifest.get('overlap_words', ''))}"
                f"{' + title header' if manifest.get('chunk_header') else ''}"
            )
        else:
            st.markdown('<span class="atlas-status bad">No index</span>', unsafe_allow_html=True)
            st.caption("Run `python build_index.py` once.")
        import os

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if api_key and api_key.casefold() not in {"your_gemini_api_key_here", "your_api_key_here"}:
            st.caption(f"Gemini: {config.GEMINI_MODEL}")
        else:
            st.caption("Gemini: not configured (retrieval-only mode)")


# ---------------------------------------------------------------------------------------- sources
def type_chip(doc_type: str, text: str | None = None) -> str:
    color = TYPE_COLORS.get(doc_type, "#555")
    label = html.escape(text or TYPE_LABELS.get(doc_type, doc_type))
    return f'<span class="atlas-chip" style="color:{color};border-color:{color}55;background:{color}12">{label}</span>'


def _source_block(source: dict[str, Any], preview_only: bool = False) -> None:
    doc_type = source.get("document_type", "article")
    chips = type_chip(doc_type)
    if source.get("location"):
        chips += f'<span class="atlas-chip plain">{html.escape(str(source["location"]))}</span>'
    st.markdown(chips, unsafe_allow_html=True)
    meta = f"Similarity {source['similarity']:.3f} · chunk {source.get('chunk_id', '')}"
    st.markdown(f'<div class="atlas-meta">{html.escape(meta)}</div>', unsafe_allow_html=True)
    text = source.get("preview") if preview_only else source.get("text", source.get("preview", ""))
    st.markdown(f'<div class="atlas-excerpt">{html.escape(str(text))}</div>', unsafe_allow_html=True)
    url = safe_url(source.get("url"))
    if url:
        st.markdown(f"[Open Wikipedia source ↗]({url})")


def render_sources(result: dict[str, Any], key: str) -> None:
    """Sources as a flat list of single-level expanders (never nested, never overlapping)."""
    sources = result.get("sources", [])
    if not sources:
        return
    status = result.get("status")
    used = result.get("answer_used_sources", True)
    cited = [s for s in sources if s.get("cited")]
    if status == "refused_low_similarity":
        with st.expander(f"Closest passages found ({len(sources)}) - none was similar enough to answer"):
            for s in sources:
                st.markdown(f"**{html.escape(s['title'])}** · {TYPE_LABELS.get(s['document_type'], s['document_type'])}")
                _source_block(s, preview_only=True)
        return
    if used and cited:
        chips = "".join(f'<span class="atlas-chip cited">[{s["index"]}] {html.escape(s["title"])}</span>' for s in cited)
        st.markdown(f'<div class="atlas-meta"><b>Cited sources</b></div>{chips}', unsafe_allow_html=True)
        for s in cited:
            label = f"[{s['index']}] {s['title']} · {TYPE_LABELS.get(s['document_type'], s['document_type'])} · similarity {s['similarity']:.2f}"
            with st.expander(label):
                _source_block(s)
    others = [s for s in sources if not (used and s.get("cited"))]
    if others:
        heading = "Retrieved passages (not cited)" if used and cited else "Retrieved passages"
        with st.expander(f"{heading} ({len(others)})"):
            for position, s in enumerate(others):
                if position:
                    st.divider()
                st.markdown(f"**[{s['index']}] {html.escape(s['title'])}**")
                _source_block(s, preview_only=True)


def format_timings(timings: dict[str, float], result: dict[str, Any]) -> str:
    parts = []
    if "embed_query_ms" in timings:
        parts.append(f"embed {timings['embed_query_ms']:.0f} ms")
    parts.append(f"retrieval {timings.get('retrieval_ms', 0):.0f} ms")
    if "llm_ms" in timings:
        parts.append(f"Gemini {timings['llm_ms'] / 1000:.1f} s")
    parts.append(f"total {timings.get('total_ms', 0) / 1000:.2f} s")
    if result.get("model_used"):
        parts.append(result["model_used"] + (" (fallback)" if result.get("fallback_model_used") else ""))
    if result.get("cached"):
        parts.append("cached retrieval")
    return " · ".join(parts)
