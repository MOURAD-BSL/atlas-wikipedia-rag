"""Run the synthetic content-recommendation smoke evaluation."""

from __future__ import annotations

import argparse

from src.recommendation_evaluation import DEFAULT_DATASET, DEFAULT_OUTPUT, run_recommendation_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--embedding-model", default="hashing")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    report = run_recommendation_evaluation(
        args.dataset,
        embedding_model=args.embedding_model,
        output_path=args.output,
        k=args.k,
    )
    print(f"Recommendation smoke evaluation: {report['dataset_id']}")
    print(f"Fixture: {report['document_count']} documents, {report['profile_count']} profiles.")
    for mode, result in report["results_by_mode"].items():
        print(f"{mode}: {result['mean_metrics']}")
    print(f"Saved: {report['output_path']}")
    print("These synthetic results validate the metric pipeline and are not a recommendation quality claim.")


if __name__ == "__main__":
    main()
