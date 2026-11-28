"""Evaluate BM25 retrieval over the checked-in synthetic transcript passages."""

from __future__ import annotations

import argparse
import json

from src.audio_evaluation import run_audio_retrieval_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        default="eval/audio_transcript_retrieval_ground_truth.json",
        help="Labeled JSON fixture with questions, transcript passages, and relevant passage IDs.",
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", help="Optional JSON report path; defaults to reports/data/.")
    args = parser.parse_args()
    report = run_audio_retrieval_evaluation(
        args.dataset,
        k=args.k,
        repeats=args.repeats,
        output_path=args.output,
    )
    print(json.dumps({
        "dataset_id": report["dataset_id"],
        "dataset_sha256": report["dataset_sha256"],
        "retriever": report["retriever"],
        "metrics": report["metrics"],
        "warmup_ms": report["warmup_ms"],
        "latency": report["latency"],
        "output_path": report["output_path"],
        "limitations": report["limitations"],
    }, indent=2))


if __name__ == "__main__":
    main()
