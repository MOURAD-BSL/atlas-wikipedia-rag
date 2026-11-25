"""Turn saved experiment results (reports/data/*.json) into figures and a Markdown summary.

Nothing here invents numbers: if a result file is missing, the section says "pending".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import config

PALETTE = {"baseline": "#8a8f98", "fixed": "#2f6f9f", "sentence": "#c9792a", "recursive": "#1f8a5b"}
RESULTS = config.RESULTS_DIR


def load(name: str) -> dict[str, Any] | None:
    path = RESULTS / f"{name}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def bootstrap_ci(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval of the mean (question-level resampling)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n, arr.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def cfg_name(config_dict: dict[str, Any]) -> str:
    return f"{config_dict['method']}-{config_dict['size']}-{config_dict['overlap']}" + ("-hdr" if config_dict.get("header") else "")


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "n/a" if np.isnan(value) else f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 100 else f"{value:.1f}"
        return str(value)

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _color(entry: dict[str, Any]) -> str:
    return PALETTE["baseline"] if entry.get("is_baseline") else PALETTE.get(entry["config"]["method"], "#444")


# --------------------------------------------------------------------------------------- figures
def figures_chunking(data: dict[str, Any], tag: str) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = data["configs"]
    names = [c["name"] for c in configs]
    colors = [_color(c) for c in configs]
    out: list[Path] = []
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(names, [c["stats"]["chunks"] for c in configs], color=colors)
    ax.set_ylabel("Number of chunks")
    ax.set_title(f"Chunks generated per method ({tag}) - grey = original baseline")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    path = config.FIGURES_DIR / f"chunking_chunk_counts_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    out.append(path)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    parts = ax.boxplot([c["lengths"] for c in configs], tick_labels=names, patch_artist=True, showfliers=False)
    for patch, color in zip(parts["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("Words per chunk")
    ax.set_title("Chunk length distribution (box = middle 50%, whiskers = range without outliers)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    path = config.FIGURES_DIR / f"chunking_length_distribution_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    out.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, mode in zip(axes, ("dense", "bm25", "hybrid+loc")):
        recall = [c["retrieval"][mode]["summary"]["recall@3"] for c in configs]
        mrr = [c["retrieval"][mode]["summary"]["mrr"] for c in configs]
        y = np.arange(len(names))
        ax.barh(y - 0.2, recall, height=0.38, color=colors, alpha=0.95, label="Recall@3")
        ax.barh(y + 0.2, mrr, height=0.38, color=colors, alpha=0.45, label="MRR")
        ax.set_yticks(y, names)
        ax.set_xlim(0, 1)
        ax.set_title(mode)
        ax.invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Retrieval quality by chunking method ({tag}; dark = Recall@3, light = MRR; {data['n_questions']} questions)")
    fig.tight_layout()
    path = config.FIGURES_DIR / f"chunking_retrieval_quality_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    out.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    med = [c["retrieval"]["hybrid+loc"]["latency"]["median_ms"] for c in configs]
    p95 = [c["retrieval"]["hybrid+loc"]["latency"]["p95_ms"] for c in configs]
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, med, 0.4, color=colors, label="median")
    axes[0].bar(x + 0.2, p95, 0.4, color=colors, alpha=0.45, label="p95")
    axes[0].set_xticks(x, names, rotation=35, ha="right")
    axes[0].set_ylabel("ms per query (hybrid+loc, whole retrieval)")
    axes[0].legend(fontsize=8)
    axes[1].bar(names, [c["index_timings_seconds"]["total"] for c in configs], color=colors)
    axes[1].set_ylabel("Indexing time (s): embedding + Chroma insert")
    plt.setp(axes[1].get_xticklabels(), rotation=35, ha="right")
    fig.suptitle(f"Speed by chunking method ({tag})")
    fig.tight_layout()
    path = config.FIGURES_DIR / f"chunking_latency_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    out.append(path)
    return out


def figure_ablation(data: dict[str, Any], tag: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variants = data["variants"]
    names = [v["variant"] for v in variants]
    metrics = [("recall@3", "Recall@3"), ("mrr", "MRR"), ("ndcg@5", "nDCG@5"), ("fact_coverage", "Fact coverage")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
    width = 0.2
    x = np.arange(len(names))
    for i, (key, label) in enumerate(metrics):
        axes[0].bar(x + (i - 1.5) * width, [v["summary"][key] for v in variants], width, label=label)
    axes[0].set_xticks(x, names, rotation=25, ha="right")
    axes[0].set_ylim(0, 1)
    axes[0].legend(fontsize=8, ncol=4, loc="lower right")
    axes[0].set_title(f"Retrieval variants ({tag})")
    axes[1].bar(names, [v["latency"]["median_ms"] for v in variants], color="#2f6f9f")
    axes[1].set_title("Median retrieval latency (ms)")
    plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = config.FIGURES_DIR / f"retrieval_ablation_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figure_gate(calibration: dict[str, Any], tag: str) -> Path | None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = calibration.get("rows") or []
    yes = [r["top_similarity"] for r in rows if r["answerable"]]
    no = [r["top_similarity"] for r in rows if not r["answerable"]]
    if not yes or not no:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, max(yes + no) * 1.05, 25)
    ax.hist(yes, bins=bins, alpha=0.7, color="#1f8a5b", label=f"answerable (n={len(yes)})")
    ax.hist(no, bins=bins, alpha=0.7, color="#c0392b", label=f"out-of-scope (n={len(no)})")
    threshold = calibration.get("gate", {}).get("best_threshold")
    if threshold is not None:
        ax.axvline(threshold, color="black", linestyle="--", label=f"best threshold {threshold:.2f}")
    ax.set_xlabel("Top-1 dense cosine similarity")
    ax.set_ylabel("Questions")
    ax.set_title(f"Refusal gate: how well does similarity separate the questions? ({tag})")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = config.FIGURES_DIR / f"refusal_gate_{tag}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def figures_embeddings(data: dict[str, Any]) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [m for m in data["models"] if m.get("status") == "ok"]
    if len(ok) < 2:
        return []
    names = [m["key"] for m in ok]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    panels = [
        ("Recall@3 (dense)", [m["retrieval"]["dense"]["summary"]["recall@3"] for m in ok]),
        ("MRR (dense)", [m["retrieval"]["dense"]["summary"]["mrr"] for m in ok]),
        ("nDCG@5 (dense)", [m["retrieval"]["dense"]["summary"]["ndcg@5"] for m in ok]),
        ("Query embedding latency, median ms", [m["query_embedding_latency"]["median_ms"] for m in ok]),
        ("Embedding throughput, chunks/s", [m["embedding_throughput_chunks_per_s"] for m in ok]),
        ("Warm model load, s", [m["load_seconds_warm"] for m in ok]),
    ]
    for ax, (title, values) in zip(axes.ravel(), panels):
        ax.bar(names, values, color="#2f6f9f")
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle(f"Embedding models (chunking {cfg_name(data['chunk_config'])})")
    fig.tight_layout()
    path = config.FIGURES_DIR / "embeddings_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


# --------------------------------------------------------------------------------------- summary text
def summary_chunking(data: dict[str, Any], tag: str) -> str:
    rows = []
    for c in data["configs"]:
        s, hy, de, bm = c["stats"], c["retrieval"]["hybrid+loc"], c["retrieval"]["dense"], c["retrieval"]["bm25"]
        per_q = [v.get("mrr", 0.0) for v in hy.get("per_question", {}).values()]
        lo, hi = bootstrap_ci(per_q)
        rows.append([c["name"] + (" (baseline)" if c["is_baseline"] else ""), s["chunks"], s["mean_words"], f"{s['min_words']}-{s['max_words']}",
                     s["mid_sentence_start_pct"], f"{s['word_coverage']:.0%}", c["index_timings_seconds"]["embedding"],
                     de["summary"]["recall@3"], bm["summary"]["recall@3"], hy["summary"]["recall@3"],
                     f"{hy['summary']['mrr']:.3f} [{lo:.2f}-{hi:.2f}]", hy["summary"]["fact_coverage"], hy["summary"]["all_facts_in_context"],
                     hy["latency"]["median_ms"], hy["latency"]["p95_ms"]])
    headers = ["config", "chunks", "mean words", "min-max", "% start mid-sentence", "word coverage", "embed s", "dense R@3", "BM25 R@3",
               "hybrid+loc R@3", "hybrid+loc MRR [95% CI]", "fact coverage", "all facts in context", "median ms", "p95 ms"]
    return (f"### Chunking comparison - embedder `{data['embedder']}` ({data['embedding_model']}), {data['n_questions']} questions x {data['repeats']} repeats\n\n"
            + md_table(headers, rows))


def summary_embeddings(data: dict[str, Any] | None) -> str:
    if not data:
        return "### Embedding models\n\n**Pending** - run `python run_benchmarks.py embeddings`."
    rows = []
    for m in data["models"]:
        if m.get("status") != "ok":
            rows.append([m["key"], "NOT RUN (model could not be loaded here)"] + [""] * 9)
            continue
        d = m["retrieval"]["dense"]
        rows.append([m["key"], "ok", m["dimensions"], m.get("parameters_millions"), m["load_seconds_first"], m["load_seconds_warm"],
                     m["embedding_throughput_chunks_per_s"], m["query_embedding_latency"]["median_ms"],
                     d["summary"]["recall@3"], d["summary"]["mrr"], m["gate_dense"].get("auroc")])
    headers = ["model", "status", "dims", "params (M)", "first load s", "warm load s", "chunks/s", "query embed median ms", "dense R@3", "dense MRR", "refusal AUROC"]
    return f"### Embedding models - chunking `{cfg_name(data['chunk_config'])}`\n\n" + md_table(headers, rows)


def summary_ablation(data: dict[str, Any] | None) -> str:
    if not data:
        return "### Retrieval variants\n\n**Pending** - run `python run_benchmarks.py retrieval`."
    rows = []
    for v in data["variants"]:
        s = v["summary"]
        rows.append([v["variant"], s["recall@1"], s["recall@3"], s["recall@5"], s["precision@3"], s["mrr"], s["ndcg@5"], s["fact_coverage"],
                     s["all_facts_in_context"], v["latency"]["median_ms"], v["latency"]["p95_ms"], v["latency"]["n"]])
    headers = ["variant", "R@1", "R@3", "R@5", "P@3", "MRR", "nDCG@5", "fact coverage", "all facts in context", "median ms", "p95 ms", "n timings"]
    note = ""
    if data.get("rerank", {}).get("status") != "ok":
        note = f"\n\nCross-encoder reranking: **not run** (`{data['rerank'].get('model')}` status: {data['rerank'].get('status')}). Run `python run_benchmarks.py retrieval --rerank`."
    return f"### Retrieval variants - embedder `{data['embedder']}`, chunking `{cfg_name(data['chunk_config'])}`\n\n" + md_table(headers, rows) + note


def summary_pipeline(data: dict[str, Any] | None, startup: dict[str, Any] | None) -> str:
    if not data:
        return "### Pipeline latency\n\n**Pending** - run `python run_benchmarks.py pipeline`."
    stages = data["stage_median_ms"]
    rows = [["library import (chromadb, torch, sentence-transformers)", data["library_import_seconds"], "s", "cold"],
            ["embedding model load", data["embedding_model_load_seconds"], "s", "cold"],
            ["open Chroma + build BM25 + location linker", data["index_open_and_bm25_seconds"], "s", "cold"],
            ["first query", data["first_query_cold_ms"], "ms", "cold"]]
    names = {"embed_query_ms": "question embedding", "dense_ms": "Chroma dense search", "bm25_ms": "BM25 search", "location_ms": "location-restricted search",
             "fuse_ms": "fusion + de-duplication", "context_ms": "prompt/context preparation", "total_ms": "TOTAL local retrieval"}
    for key, label in names.items():
        if key in stages:
            rows.append([label, stages[key], "ms", "warm median"])
    rl = data["retrieval_warm"]
    rows.append([f"retrieval total (n={rl['n']}) mean / median / p95", f"{rl['mean_ms']} / {rl['median_ms']} / {rl['p95_ms']}", "ms", "warm"])
    g = data["gemini"]
    rows.append(["Gemini generation", "not measured (" + g.get("reason", "") + ")" if g["status"] != "ok" else f"{g['latency']['median_ms']} (n={g['latency']['n']})", "ms" if g["status"] == "ok" else "", g.get("model", "")])
    if startup and startup.get("server_ready_seconds") is not None:
        rows.append(["Streamlit server ready (no model loaded)", startup["server_ready_seconds"], "s", "cold"])
    return "### Pipeline latency by stage\n\n" + md_table(["stage", "value", "unit", "kind"], rows)


def build_report_assets() -> list[str]:
    """Generate every figure and reports/results_summary.md from the saved JSON files."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    produced: list[str] = []
    sections: list[str] = []
    env = None
    for file in sorted(RESULTS.glob("chunking_*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        tag = file.stem.replace("chunking_", "")
        produced += [str(p.name) for p in figures_chunking(data, tag)]
        sections.append(summary_chunking(data, tag))
        # Prefer later model runs (the lexical hashing baseline may come from a different machine).
        env = data.get("environment") or env
    sections.append(summary_embeddings(load("embeddings")))
    emb = load("embeddings")
    if emb:
        produced += [str(p.name) for p in figures_embeddings(emb)]
    for file in sorted(RESULTS.glob("retrieval_*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        tag = file.stem.replace("retrieval_", "")
        produced.append(figure_ablation(data, tag).name)
        sections.append(summary_ablation(data))
    for file in sorted(RESULTS.glob("calibration_*.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        path = figure_gate(data, file.stem.replace("calibration_", ""))
        if path:
            produced.append(path.name)
        g = data.get("gate", {})
        sections.append(f"### Refusal gate - `{data['embedder']}` / `{data['chunk']}`\n\n" + md_table(
            ["AUROC", "best threshold", "balanced accuracy", "answerable sim. (min / median)", "out-of-scope sim. (median / max)"],
            [[g.get("auroc"), g.get("best_threshold"), g.get("best_balanced_accuracy"),
              f"{g.get('answerable_sim_min')} / {g.get('answerable_sim_median')}", f"{g.get('unanswerable_sim_median')} / {g.get('unanswerable_sim_max')}"]]))
    sections.append(summary_pipeline(load("pipeline"), load("startup")))
    answers = load("answer_evaluation")
    sections.append("### Answer generation (Gemini)\n\n" + (md_table(list(answers["summary"].keys()), [list(answers["summary"].values())]) if answers else
                    "**Pending** - needs a Gemini API key. Run `python run_benchmarks.py answers`, then verify `reports/answer_review.csv` by hand."))
    if env:
        sections.append("### Environment of these runs\n\n" + md_table(["item", "value"], [[k, v] for k, v in env.items()]))
    text = ("# Results summary (auto-generated by `python run_benchmarks.py report`)\n\n"
            "All numbers below come from `reports/data/*.json`. Latency values are measured on the machine listed at the end.\n\n" + "\n\n".join(sections) + "\n")
    (config.REPORTS_DIR / "results_summary.md").write_text(text, encoding="utf-8")
    produced.append("results_summary.md")
    return produced
