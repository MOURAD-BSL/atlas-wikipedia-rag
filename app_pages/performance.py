"""RAG Performance: charts drawn ONLY from experiment results saved in reports/data/*.json."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from atlas_ui import CHART_COLORS, load_result, result_names, setup_page
from src import config

setup_page("RAG Performance", "Benchmark results measured by run_benchmarks.py. Nothing on this page is hard-coded.")


def style(fig, height=360):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10), font=dict(size=13), legend_title_text="")
    return fig


def pending(command: str, what: str) -> None:
    st.warning(f"**Pending** - no {what} results found. Run `{command}` in the project folder, then reload this page.")


def environment(data: dict) -> None:
    env = data.get("environment", {})
    if env:
        st.caption(f"Measured {data.get('generated_at', '')} on {env.get('platform', '?')} · {env.get('cpu_count', '?')} CPUs · "
                   f"{env.get('ram_gb', '?')} GB RAM · Python {env.get('python', '?')} · torch {env.get('torch', '?')} · chromadb {env.get('chromadb', '?')}")


tab_chunk, tab_embed, tab_ret, tab_latency, tab_answers = st.tabs(["Chunking", "Embedding models", "Retrieval methods", "Latency", "Answers (Gemini)"])

# ------------------------------------------------------------------ chunking
with tab_chunk:
    names = result_names("chunking_")
    if not names:
        pending("python run_benchmarks.py chunking --embedder minilm", "chunking")
    else:
        preferred = f"chunking_{config.EMBEDDING_MODEL}"
        if preferred not in names:
            preferred = "chunking_minilm" if "chunking_minilm" in names else names[0]
        pick = st.selectbox(
            "Embedding model used for this experiment",
            names,
            index=names.index(preferred),
            format_func=lambda n: n.replace("chunking_", ""),
        )
        data = load_result(pick)
        if data["embedder"] == "hashing":
            st.info("These results use the **offline hashed bag-of-words stand-in**, not a semantic model. Select MiniLM for the measured semantic-search results.")
        environment(data)
        rows = []
        for c in data["configs"]:
            row = {"config": c["name"] + (" (baseline)" if c["is_baseline"] else ""), "method": c["config"]["method"] + (" + header" if c["config"]["header"] else ""),
                   "chunks": c["stats"]["chunks"], "mean words": c["stats"]["mean_words"], "min words": c["stats"]["min_words"], "max words": c["stats"]["max_words"],
                   "% start mid-sentence": c["stats"]["mid_sentence_start_pct"], "word coverage": c["stats"]["word_coverage"],
                   "index time s": c["index_timings_seconds"]["total"], "embed time s": c["index_timings_seconds"]["embedding"]}
            for mode in ("dense", "bm25", "hybrid+loc"):
                s = c["retrieval"][mode]["summary"]
                row.update({f"{mode} R@3": s["recall@3"], f"{mode} MRR": s["mrr"], f"{mode} fact cov.": s["fact_coverage"]})
            lat = c["retrieval"]["hybrid+loc"]["latency"]
            row.update({"median ms": lat["median_ms"], "p95 ms": lat["p95_ms"], "n timings": lat["n"]})
            rows.append(row)
        df = pd.DataFrame(rows)
        left, right = st.columns(2)
        fig = px.bar(df, x="config", y="chunks", color="method", title="Number of chunks", color_discrete_sequence=CHART_COLORS)
        left.plotly_chart(style(fig), width="stretch")
        lengths = pd.DataFrame([{"config": c["name"], "words": w} for c in data["configs"] for w in c["lengths"]])
        fig = px.box(lengths, x="config", y="words", title="Chunk length distribution (words)", color_discrete_sequence=[CHART_COLORS[1]])
        right.plotly_chart(style(fig), width="stretch")
        long = df.melt(id_vars=["config"], value_vars=["dense R@3", "bm25 R@3", "hybrid+loc R@3"], var_name="retrieval", value_name="Recall@3")
        fig = px.bar(long, x="config", y="Recall@3", color="retrieval", barmode="group", title="Recall@3 by chunking method and retrieval type", color_discrete_sequence=CHART_COLORS)
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style(fig, 400), width="stretch")
        left, right = st.columns(2)
        fig = go.Figure([go.Bar(x=df["config"], y=df["median ms"], name="median"), go.Bar(x=df["config"], y=df["p95 ms"], name="p95")])
        fig.update_layout(barmode="group", title="Retrieval latency, hybrid+loc (ms)", colorway=CHART_COLORS)
        left.plotly_chart(style(fig), width="stretch")
        fig = px.bar(df, x="config", y="index time s", title="Indexing time (embedding + Chroma insert, s)", color_discrete_sequence=[CHART_COLORS[2]])
        right.plotly_chart(style(fig), width="stretch")
        st.caption(f"{data['n_questions']} questions × {data['repeats']} repeats. One question changes a Recall value by 0.025, so differences below ~0.05 are not significant.")
        st.dataframe(df, hide_index=True, width="stretch")

# ------------------------------------------------------------------ embeddings
with tab_embed:
    data = load_result("embeddings")
    if not data:
        pending("python run_benchmarks.py embeddings", "embedding-model")
    else:
        environment(data)
        st.caption(f"Chunking used for every model: `{data['chunk_config']}` · {data['chunks']} chunks · {data['n_questions']} questions")
        ok = [m for m in data["models"] if m.get("status") == "ok" and m["key"] != "hashing"]
        not_run = [m["key"] for m in data["models"] if m.get("status") != "ok"]
        if not_run:
            st.warning("**Not run (model could not be downloaded where the benchmark ran):** " + ", ".join(f"`{k}`" for k in not_run) +
                       ". Run `python run_benchmarks.py embeddings` on your computer (internet needed once) to fill this page.")
        shown = [m for m in data["models"] if m.get("status") == "ok"]
        if shown:
            df = pd.DataFrame([{
                "model": m["key"], "dims": m["dimensions"], "params (M)": m.get("parameters_millions"), "first load s": m["load_seconds_first"],
                "warm load s": m["load_seconds_warm"], "chunks/s": m["embedding_throughput_chunks_per_s"], "index embed s": m["index_timings_seconds"]["embedding"],
                "query embed median ms": m["query_embedding_latency"]["median_ms"], "query embed p95 ms": m["query_embedding_latency"]["p95_ms"],
                "dense R@3": m["retrieval"]["dense"]["summary"]["recall@3"], "dense MRR": m["retrieval"]["dense"]["summary"]["mrr"],
                "dense nDCG@5": m["retrieval"]["dense"]["summary"]["ndcg@5"], "hybrid+loc R@3": m["retrieval"]["hybrid+loc"]["summary"]["recall@3"],
                "refusal AUROC": m["gate_dense"].get("auroc"), "best threshold": m["gate_dense"].get("best_threshold"),
                "RSS after (MB)": m.get("rss_after_mb"),
            } for m in shown])
            if len(shown) > 1:
                left, right = st.columns(2)
                fig = px.bar(df.melt(id_vars="model", value_vars=["dense R@3", "dense MRR", "dense nDCG@5"]), x="model", y="value", color="variable", barmode="group",
                             title="Dense retrieval quality", color_discrete_sequence=CHART_COLORS)
                left.plotly_chart(style(fig), width="stretch")
                fig = px.bar(df, x="model", y="query embed median ms", title="Query embedding latency (median ms)", color_discrete_sequence=[CHART_COLORS[1]])
                right.plotly_chart(style(fig), width="stretch")
            st.dataframe(df, hide_index=True, width="stretch")
            if any(m["key"] == "hashing" for m in shown):
                st.caption("`hashing` is the offline stand-in (not semantic): it is a lexical reference line, not a candidate model.")
        with st.expander("Model details and errors"):
            st.json({m["key"]: {k: v for k, v in m.items() if k in ("status", "model_name", "query_prefix", "passage_prefix", "max_seq_length", "tokens", "error")} for m in data["models"]})

# ------------------------------------------------------------------ retrieval ablation
with tab_ret:
    names = result_names("retrieval_")
    if not names:
        pending("python run_benchmarks.py retrieval --embedder minilm", "retrieval-method")
    else:
        pick = st.selectbox("Experiment", names, format_func=lambda n: n.replace("retrieval_", ""))
        data = load_result(pick)
        environment(data)
        df = pd.DataFrame([{
            "variant": v["variant"], "R@1": v["summary"]["recall@1"], "R@3": v["summary"]["recall@3"], "R@5": v["summary"]["recall@5"], "P@3": v["summary"]["precision@3"],
            "MRR": v["summary"]["mrr"], "nDCG@5": v["summary"]["ndcg@5"], "fact coverage": v["summary"]["fact_coverage"],
            "median ms": v["latency"]["median_ms"], "p95 ms": v["latency"]["p95_ms"], "n timings": v["latency"]["n"],
        } for v in data["variants"]])
        left, right = st.columns([3, 2])
        fig = px.bar(df.melt(id_vars="variant", value_vars=["R@3", "MRR", "nDCG@5", "fact coverage"]), x="variant", y="value", color="variable", barmode="group",
                     title=f"Retrieval variants (chunking {data['chunk_config']['method']}-{data['chunk_config']['size']}-{data['chunk_config']['overlap']})",
                     color_discrete_sequence=CHART_COLORS)
        fig.update_yaxes(range=[0, 1])
        left.plotly_chart(style(fig, 400), width="stretch")
        fig = px.bar(df, x="variant", y="median ms", title="Median retrieval latency (ms)", color_discrete_sequence=[CHART_COLORS[1]])
        right.plotly_chart(style(fig, 400), width="stretch")
        categories = sorted({c for v in data["variants"] for c in v["by_category"]})
        cat_df = pd.DataFrame([{"variant": v["variant"], "category": c, "Recall@3": v["by_category"][c]["recall@3"]} for v in data["variants"] for c in categories])
        fig = px.bar(cat_df, x="category", y="Recall@3", color="variant", barmode="group", title="Recall@3 by question category", color_discrete_sequence=CHART_COLORS + ["#444"])
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(style(fig, 400), width="stretch")
        st.dataframe(df, hide_index=True, width="stretch")
        if data.get("rerank", {}).get("status") != "ok":
            st.info("Cross-encoder reranking was **not run** here. Use `python run_benchmarks.py retrieval --rerank` to test it.")

# ------------------------------------------------------------------ latency
with tab_latency:
    data = load_result("pipeline")
    startup = load_result("startup")
    if not data:
        pending("python run_benchmarks.py pipeline", "pipeline-latency")
    else:
        environment(data)
        if "hashing" in str(data.get("index", "")) or data.get("embedding_model", "").startswith("offline"):
            st.warning("Measured with the offline stand-in embedder: embedding-model load and query-embedding times are NOT representative of MiniLM/BGE/E5.")
        stages = data["stage_median_ms"]
        order = [("embed_query_ms", "Question embedding"), ("dense_ms", "Chroma dense search"), ("bm25_ms", "BM25"), ("location_ms", "Location-restricted search"),
                 ("fuse_ms", "Fusion + de-duplication"), ("context_ms", "Prompt preparation")]
        df = pd.DataFrame([{"stage": label, "median ms": stages[key]} for key, label in order if key in stages])
        left, right = st.columns(2)
        fig = px.bar(df, x="median ms", y="stage", orientation="h", title="Per-query stages (warm, median)", color_discrete_sequence=[CHART_COLORS[0]])
        left.plotly_chart(style(fig), width="stretch")
        cold = pd.DataFrame([
            {"step": "Library import", "seconds": data["library_import_seconds"]},
            {"step": "Embedding model load", "seconds": data["embedding_model_load_seconds"]},
            {"step": "Open index + BM25", "seconds": data["index_open_and_bm25_seconds"]},
            {"step": "First query", "seconds": data["first_query_cold_ms"] / 1000},
        ])
        if startup and startup.get("server_ready_seconds") is not None:
            cold.loc[len(cold)] = {"step": "Streamlit server ready", "seconds": startup["server_ready_seconds"]}
        fig = px.bar(cold, x="seconds", y="step", orientation="h", title="Cold start, one-time (s)", color_discrete_sequence=[CHART_COLORS[2]])
        right.plotly_chart(style(fig), width="stretch")
        rl = data["retrieval_warm"]
        st.markdown(f"**Warm retrieval** (n={rl['n']}): mean {rl['mean_ms']} ms · median {rl['median_ms']} ms · p95 {rl['p95_ms']} ms")
        g = data["gemini"]
        if g["status"] == "ok":
            st.markdown(f"**Gemini** ({g['model']}): median {g['latency']['median_ms']:.0f} ms over n={g['latency']['n']} calls")
        else:
            st.info(f"Gemini latency not measured: {g.get('reason', '')}. It is reported separately from local retrieval so delays are attributed correctly.")

# ------------------------------------------------------------------ answers
with tab_answers:
    data = load_result("answer_evaluation")
    if not data:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        key_is_configured = bool(api_key) and api_key.casefold() not in {"your_gemini_api_key_here", "your_api_key_here"}
        if key_is_configured:
            st.info(
                "Gemini API key found in `.env`; no Gemini answer-evaluation report has been created yet. "
                "To run it, use `.venv\\Scripts\\python.exe run_benchmarks.py answers` in the project folder, "
                "then reload this page. This sends the evaluation questions to Gemini and uses your API quota."
            )
        else:
            st.info(
                "No Gemini answer-evaluation report has been created yet. Add `GEMINI_API_KEY` to `.env`, "
                "then run `.venv\\Scripts\\python.exe run_benchmarks.py answers` in the project folder."
            )
        st.caption("The command writes `reports/answer_review.csv` so you can review the generated answers.")
    else:
        environment(data)
        st.markdown(f"Model: `{data.get('model')}`")
        st.dataframe(pd.DataFrame([data["summary"]]).T.rename(columns={0: "value"}), width="stretch")
        st.dataframe(pd.DataFrame(data["scores"]), hide_index=True, width="stretch")
