"""Compare dense, BM25, and hybrid retrieval on the labeled document fixture."""

from __future__ import annotations

import argparse
import json

from src.document_evaluation import RETRIEVAL_MODES, run_document_retrieval_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", default="eval/document_retrieval_ground_truth.json",
        help="Labeled JSON fixture containing source text and relevant source IDs.",
    )
    parser.add_argument("--embedding-model", default="hashing", help="Registered embedding key; hashing runs offline.")
    parser.add_argument("--mode", choices=[*RETRIEVAL_MODES, "all"], default="all")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", help="Optional JSON report path; defaults to reports/data/.")
    args = parser.parse_args()
    modes = RETRIEVAL_MODES if args.mode == "all" else (args.mode,)
    report = run_document_retrieval_evaluation(
        args.dataset,
        embedding_model=args.embedding_model,
        modes=modes,
        k=args.k,
        repeats=args.repeats,
        output_path=args.output,
    )
    print(json.dumps({
        "dataset_id": report["dataset_id"],
        "embedding_key": report["embedding_key"],
        "results_by_mode": {
            mode: {"metrics": result["metrics"], "latency": result["latency"]}
            for mode, result in report["results_by_mode"].items()
        },
        "output_path": report["output_path"],
        "limitations": report["limitations"],
    }, indent=2))


if __name__ == "__main__":
    main()
