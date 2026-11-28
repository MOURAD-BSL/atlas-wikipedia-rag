"""Chat page: ask questions, see cited answers and the evidence behind them."""

from __future__ import annotations

import streamlit as st

from atlas_ui import format_timings, index_manifest, index_signature, load_chatbot, render_sources, setup_page
from src import config

setup_page("Chat", "Ask about countries and population figures. Answers come only from the scraped Wikipedia data and cite their sources.")

SUGGESTIONS = [
    ("Population of India (date and source)", "What is the population of India, and what date and source type are shown?"),
    ("Compare India and China", "Compare the populations of India and China using the figures in the dataset."),
    ("Capital of Algeria", "What is the capital of Algeria?"),
    ("Countries bordering Switzerland", "Which countries border Switzerland?"),
    ("Out-of-scope test: Tokyo weather", "What is the weather forecast for Tokyo tomorrow?"),
]
REFUSAL_SUGGESTIONS = [
    ("Compare India and China", "Compare the populations of India and China using the figures in the dataset."),
    ("Capital of Algeria", "What is the capital of Algeria?"),
    ("Countries bordering Switzerland", "Which countries border Switzerland?"),
    ("Population of Japan", "What is the population of Japan, and what date and source type are shown?"),
]

for key, default in (("messages", []), ("rag_history", []), ("pending_question", "")):
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.subheader("Chat settings")
    mode = st.selectbox("Retrieval mode", ["hybrid+loc", "hybrid", "dense", "bm25", "legacy"], index=0,
                        help="hybrid+loc = dense + BM25 + country linking (recommended). legacy = the original dense-only behaviour.")
    top_k = st.slider("Passages sent to Gemini", 2, 10, config.TOP_K)
    if st.button("＋ New conversation", width="stretch"):
        st.session_state.messages, st.session_state.rag_history, st.session_state.pending_question = [], [], ""
        st.rerun()

manifest = index_manifest()
if not manifest:
    st.error("The knowledge base has not been indexed yet. Run `python build_index.py` once in the project folder, then reload this page.")
    st.stop()

# Load the embedding model + index once per process. Other pages never wait for this.
if "engine_ready" not in st.session_state:
    with st.spinner("Loading the embedding model and index (first time only)…"):
        try:
            load_chatbot(index_signature())
            st.session_state.engine_ready = True
        except Exception as error:  # show a clear message instead of a traceback
            st.error(str(error))
            st.stop()
bot = load_chatbot(index_signature())

for warning in bot.warnings:
    st.warning(warning)
if not bot.llm_available:
    st.info("Gemini is not configured (`GEMINI_API_KEY` missing in `.env`). Atlas works in **retrieval-only mode**: it shows the most relevant passages but cannot write an answer.")


def render_message(message: dict, index: int) -> None:
    with st.chat_message(message["role"], avatar="👤" if message["role"] == "user" else "🌍"):
        if message["role"] == "user":
            st.markdown(message["content"])
            return
        result = message["result"]
        if result["status"] in ("refused_low_similarity", "refused_by_model"):
            st.info(
                "I couldn’t find enough evidence about that in my current Wikipedia knowledge base, "
                "so I don’t want to guess. I can help with country facts such as capitals, borders, "
                "and population figures. Try one of these:"
            )
            columns = st.columns(2)
            for position, (label, suggestion) in enumerate(REFUSAL_SUGGESTIONS):
                if columns[position % 2].button(
                    label,
                    key=f"refusal_suggestion_{index}_{position}",
                    width="stretch",
                    help=suggestion,
                ):
                    st.session_state.pending_question = suggestion
                    st.rerun()
        else:
            st.markdown(message["content"])
        for warning in result.get("warnings", []):
            st.caption(f"⚠️ {warning}")
        render_sources(result, key=f"src{index}")
        st.markdown(f'<div class="atlas-timing">{format_timings(result["timings"], result)}</div>', unsafe_allow_html=True)


if not st.session_state.messages:
    st.markdown("**Try a question**")
    columns = st.columns(2)
    for position, (label, text) in enumerate(SUGGESTIONS):
        if columns[position % 2].button(label, key=f"suggestion_{position}", width="stretch", help=text):
            st.session_state.pending_question = text
            st.rerun()
else:
    for position, saved in enumerate(st.session_state.messages):
        render_message(saved, position)

prompt = st.chat_input("Ask about a country, a population figure or a source…")
question = st.session_state.pending_question or prompt
st.session_state.pending_question = ""

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="👤"):
        st.markdown(question)
    with st.status("Retrieving information from the knowledge base…", expanded=False) as progress:
        def update_progress(stage: str) -> None:
            if stage == "generating":
                progress.update(label="Generating an answer from the retrieved sources…")

        try:
            result = bot.ask_detailed(
                question, st.session_state.rag_history, top_k=top_k, mode=mode, on_stage=update_progress,
            )
            if result["is_refusal"]:
                progress.update(label="The retrieved evidence is not sufficient to answer.", state="complete")
            elif result["status"] == "retrieval_only":
                progress.update(label="Retrieval complete. Showing the source passages.", state="complete")
            else:
                progress.update(label="Answer ready.", state="complete")
        except Exception as error:
            progress.update(label="Atlas could not complete this question.", state="error")
            st.error(f"Atlas could not complete this question: {error}")
            st.stop()
    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
    st.session_state.rag_history.append({"question": question, "answer": result["answer"]})
    st.rerun()
