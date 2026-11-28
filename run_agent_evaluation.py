"""Run the synthetic Data Analysis Agent routing and execution smoke suite."""

from __future__ import annotations

import argparse

from src.agent_evaluation import DEFAULT_DATASET, DEFAULT_OUTPUT, run_agent_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    report = run_agent_evaluation(args.dataset, output_path=args.output)
    print(f"Agent smoke evaluation: {report['dataset_id']} ({report['case_count']} cases)")
    print(f"Metrics: {report['metrics']}")
    print(f"Saved: {report['output_path']}")
    print("Synthetic fixture results verify execution and metrics only; they are not broad agent quality claims.")


if __name__ == "__main__":
    main()
