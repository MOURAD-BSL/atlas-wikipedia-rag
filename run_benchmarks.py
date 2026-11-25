"""Run the Atlas experiments. Results are written to reports/data/*.json (read by the dashboard).

    python run_benchmarks.py chunking   --embedder minilm      # compare chunking strategies (one embedding model)
    python run_benchmarks.py embeddings --chunking recursive-150-30-hdr   # compare embedding models (one chunking)
    python run_benchmarks.py retrieval  --embedder minilm      # dense vs BM25 vs hybrid vs location linking (+ --rerank)
    python run_benchmarks.py calibrate  --embedder minilm      # refusal threshold from the ground-truth questions
    python run_benchmarks.py pipeline                          # per-stage latency on the production index
    python run_benchmarks.py startup                           # Streamlit server start-up time
    python run_benchmarks.py answers                           # Gemini answer evaluation (needs GEMINI_API_KEY)
    python run_benchmarks.py report                            # figures + reports/results_summary.md from saved results
    python run_benchmarks.py all --embedder minilm             # everything that does not need Gemini

The first run of a model downloads it from Hugging Face (internet needed). Models that cannot be loaded are
recorded as "unavailable" instead of failing the whole run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

from src import config
from src.benchmarking import (
    DEFAULT_CHUNK_CONFIGS, measure_streamlit_startup, run_calibration, run_chunking, run_embeddings,
    run_pipeline, run_retrieval_ablation, save_json,
)
from src.chunking import ChunkConfig


def parse_chunk_name(name: str) -> ChunkConfig:
    """'recursive-150-30-hdr' -> ChunkConfig(recursive, 150, 30, header=True)"""
    match = re.fullmatch(r"(fixed|sentence|recursive)-(\d+)-(\d+)(-hdr)?", name)
    if not match:
        raise argparse.ArgumentTypeError("Use e.g. recursive-150-30 or recursive-150-30-hdr")
    return ChunkConfig(match.group(1), int(match.group(2)), int(match.group(3)), bool(match.group(4)))


def cmd_answers(args: argparse.Namespace) -> None:
    from chatbot import WikipediaRAGChatbot
    from src.evaluation import export_manual_review, load_ground_truth, score_answer, summarize_answers

    bot = WikipediaRAGChatbot()
    if not bot.llm_available:
        raise SystemExit("GEMINI_API_KEY is not set: the answer evaluation needs Gemini. Retrieval benchmarks do not.")
    cases = load_ground_truth()
    results, scores = {}, []
    for case in cases:
        history = []
        for previous in case.history:  # replay earlier turns so follow-up questions have context
            history.append({"question": previous, "answer": bot.ask_detailed(previous, history)["answer"]})
            time.sleep(args.pause)
        result = bot.ask_detailed(case.question, history)
        results[case.id] = result
        scores.append(score_answer(case, result))
        print(f"{case.id} {'ok ' if scores[-1]['refusal_correct'] else 'BAD'} {case.question[:60]}")
        time.sleep(args.pause)  # free-tier rate limit
    export_manual_review(cases, results, scores, config.REPORTS_DIR / "answer_review.csv")
    save_json("answer_evaluation", {"model": bot.gemini_model, "summary": summarize_answers(scores), "scores": scores,
                                     "answers": {k: {"answer": v["answer"], "status": v["status"], "timings": v["timings"]} for k, v in results.items()}})
    print(json.dumps(summarize_answers(scores), indent=1))
    print("Now open reports/answer_review.csv and fill in the MANUAL_ columns to verify the answers yourself.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["chunking", "embeddings", "retrieval", "calibrate", "pipeline", "startup", "answers", "report", "all"])
    parser.add_argument("--embedder", default="minilm", help="embedding model for chunking/retrieval/calibration experiments")
    parser.add_argument("--models", nargs="+", default=["minilm", "multi-qa-minilm", "bge-small", "e5-small"], help="models for the embeddings experiment")
    parser.add_argument("--chunking", type=parse_chunk_name, default=ChunkConfig(config.CHUNK_METHOD, config.CHUNK_SIZE, config.CHUNK_OVERLAP, config.CHUNK_HEADER))
    parser.add_argument("--repeats", type=int, default=3, help="repeat every question N times for latency statistics")
    parser.add_argument("--rerank", nargs="?", const="cross-encoder/ms-marco-MiniLM-L-6-v2", default=None, help="also test a cross-encoder reranker")
    parser.add_argument("--pause", type=float, default=5.0, help="seconds between Gemini calls (free-tier limits)")
    args = parser.parse_args()
    tag = args.embedder

    if args.command in ("chunking", "all"):
        path = save_json(f"chunking_{tag}", run_chunking(args.embedder, DEFAULT_CHUNK_CONFIGS, args.repeats))
        print("saved", path)
    if args.command in ("embeddings", "all"):
        path = save_json("embeddings", run_embeddings(args.models, args.chunking, args.repeats))
        print("saved", path)
    if args.command in ("retrieval", "all"):
        path = save_json(f"retrieval_{tag}", run_retrieval_ablation(args.embedder, args.chunking, args.repeats, args.rerank))
        print("saved", path)
    if args.command in ("calibrate", "all"):
        result = run_calibration(args.embedder, args.chunking)
        path = save_json(f"calibration_{tag}", result)
        calibration_file = config.RESULTS_DIR / "calibration.json"
        existing = json.loads(calibration_file.read_text()) if calibration_file.exists() else {}
        existing[f"{result['embedder']}|{result['chunk']}"] = {
            "threshold": result["gate"].get("best_threshold"), "auroc": result["gate"].get("auroc"),
            "data_sha256": result["data_sha256"],
        }
        calibration_file.write_text(json.dumps(existing, indent=1))
        print("saved", path, "-> best threshold", result["gate"].get("best_threshold"))
        print("Rebuild the index (python build_index.py --rebuild) so the manifest picks up the calibrated threshold.")
    if args.command in ("pipeline", "all"):
        path = save_json("pipeline", run_pipeline(repeats=args.repeats))
        print("saved", path)
    if args.command in ("startup", "all"):
        path = save_json("startup", measure_streamlit_startup())
        print("saved", path)
    if args.command == "answers":
        cmd_answers(args)
    if args.command in ("report", "all"):
        from src.reporting import build_report_assets

        print("report assets:", build_report_assets())


if __name__ == "__main__":
    sys.exit(main())
