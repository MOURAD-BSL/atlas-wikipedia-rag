"""About / Architecture: how Atlas turns Wikipedia pages into cited answers."""

from __future__ import annotations

import streamlit as st

from atlas_ui import index_manifest, setup_page
from src import config

setup_page("About / Architecture", "How the scraper, the vector index, Gemini and the citation checks fit together.")

BUILD_DIAGRAM = """
digraph build {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#9cc7ae", fillcolor="#f4f8f5", margin="0.15,0.08"];
  edge [color="#55645b"];
  wiki [label="Wikipedia\\n(table + article intros)"]; scraper [label="scraper.py"];
  jsonl [label="data/*.jsonl\\n454 documents", fillcolor="#e6eef5", color="#9db9d2"];
  chunk [label="Chunking"]; embed [label="Embedding model\\n(local, free)"];
  chroma [label="ChromaDB\\nvector_store/", fillcolor="#e6eef5", color="#9db9d2"];
  wiki -> scraper -> jsonl -> chunk -> embed -> chroma;
}
"""

QUERY_DIAGRAM = """
digraph query {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.4;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#9cc7ae", fillcolor="#f4f8f5", margin="0.15,0.08"];
  edge [color="#55645b"];
  q [label="Question\\n+ history"]; resolve [label="Follow-up +\\ncountry linking"];
  search [label="Dense (Chroma) + BM25\\n+ country list, fused (RRF)"]; gate [label="Similarity gate"];
  llm [label="Gemini\\n(sources only)"]; check [label="Citation\\nchecks"];
  ans [label="Answer + cited sources\\n+ similarity scores", fillcolor="#e3f3ea"];
  q -> resolve -> search -> gate -> llm -> check -> ans;
}
"""

manifest = index_manifest()

tab_overview, tab_methods, tab_config = st.tabs(["Architecture", "Design decisions", "Current index"])

with tab_overview:
    st.caption("Run once, offline (python scraper.py, then python build_index.py)")
    st.graphviz_chart(BUILD_DIAGRAM, width="stretch")
    st.caption("Every question (the website only reads the index)")
    st.graphviz_chart(QUERY_DIAGRAM, width="stretch")
    st.markdown(
        """
**1. Scraper** (`scraper.py`) downloads Wikipedia's *List of countries and dependencies by population* and, through the MediaWiki API,
the introduction of each country's article. It writes `data/wikipedia_data.csv` and one JSON document per source to `data/wikipedia_documents.jsonl`
(239 population-table documents, 214 article introductions, 1 page overview).

**2. Chunking** (`src/chunking.py`) splits each document into overlapping pieces. Population-table documents are ~40 words and stay whole; article
introductions are split. The compared strategies (fixed words, sentence-aware, paragraph-aware/recursive, with or without a title header) are
benchmarked on the *RAG Performance* page.

**3. Embeddings** (`src/embeddings.py`) turn each chunk into a vector with a free local Sentence-Transformers model. Some models need prefixes
(`query:` / `passage:` for E5, an instruction for BGE queries); these are applied automatically and stored with the index.

**4. ChromaDB** stores vectors, chunk text and metadata (title, URL, country, document type, chunk id) on disk. It is built once
(`python build_index.py`); the website only loads it.

**5. Retrieval** (`src/retrieval.py`) embeds the question, searches Chroma by meaning, searches the same chunks by keywords (BM25), and also
looks inside the countries named in the question. The three rankings are merged with Reciprocal Rank Fusion. At most two chunks per document are kept.

**6. Refusal.** If even the best passage is below the similarity threshold stored with the index, Atlas refuses without calling Gemini.
Otherwise Gemini receives only the retrieved passages and is instructed to say *"I cannot answer this from the scraped Wikipedia data."* when they do not contain the answer.

**7. Citations.** Each passage is numbered `[1]`, `[2]`… in the prompt. Gemini cites those numbers; Atlas parses them, flags numbers that do not exist,
marks which sources were cited, and lists numbers in the answer that are not found verbatim in the sources.
Every source shows its title, URL, type (population table vs country article) and similarity score.
"""
    )

with tab_methods:
    st.markdown(
        """
| Decision | Why |
|---|---|
| Index built once, loaded by the app | Re-embedding 1,000+ chunks on every start would add many seconds; the app stays responsive. |
| Separate index per embedding model | Vectors from different models are not comparable. The manifest records the model and prefixes; the app always loads that model. |
| Hybrid (dense + BM25) retrieval | Dense models are weak at exact names and numbers; BM25 is weak at paraphrases. Measured on the *RAG Performance* page. |
| Country linking | Questions like *"Compare India and China"* need both countries' evidence in the context. |
| Title header on chunks | Middle chunks of an article rarely mention the country name; the header lets them match questions about that country. |
| Per-model refusal threshold | Similarity scores of different models live on different scales (E5 ≈ 0.7-0.9, MiniLM ≈ 0.0-0.6). |
| Retries + fallback model | Free-tier Gemini returns 429/503 sometimes; failures degrade to showing the retrieved passages. |
| Retrieval-only mode | Without a Gemini key the app still searches, shows evidence and the data pages work. |
"""
    )
    st.caption(f"Gemini model: `{config.GEMINI_MODEL}` (assignment model). Fallback if the project cannot access it: `{config.GEMINI_FALLBACK_MODEL}` (configurable in `.env`).")

with tab_config:
    if manifest:
        shown = {k: manifest.get(k) for k in ("embedding_model", "embedding_dim", "query_prefix", "passage_prefix", "chunk_method", "chunk_size", "chunk_overlap",
                                              "chunk_header", "document_count", "chunk_count", "similarity_threshold", "threshold_calibrated", "built_at")}
        st.table({"setting": list(shown.keys()), "value": [str(v) for v in shown.values()]})
        st.caption("Build timings: " + ", ".join(f"{k} {v}s" for k, v in manifest.get("timings_seconds", {}).items()))
    else:
        st.warning("No index found. Run `python build_index.py`.")
