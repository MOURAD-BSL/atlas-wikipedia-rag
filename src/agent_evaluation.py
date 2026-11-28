"""Synthetic, labeled evaluation for the bounded local Data Analysis Agent."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .agents import AtlasTaskSupervisor, DataAnalysisAgent, DataAnalysisRun
from .data_analysis import DatasetProfile, profile_dataset

DEFAULT_DATASET = config.BASE_DIR / "eval" / "agent_task_ground_truth.json"
DEFAULT_OUTPUT = config.RESULTS_DIR / "agent_smoke.json"
MAX_FIXTURE_BYTES = 1_000_000
MAX_CASES = 100


class AgentEvaluationError(ValueError):
    """The agent evaluation fixture is invalid or exceeds its limits."""


def _load_fixture(path: str | Path) -> tuple[dict[str, Any], bytes]:
    fixture_path = Path(path).expanduser().resolve()
    try:
        raw = fixture_path.read_bytes()
        if len(raw) > MAX_FIXTURE_BYTES:
            raise AgentEvaluationError("The agent fixture exceeds its 1 MB limit.")
        fixture = json.loads(raw.decode("utf-8"))
    except AgentEvaluationError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AgentEvaluationError("Could not read the UTF-8 JSON agent fixture.") from error
    if not isinstance(fixture, dict) or not isinstance(fixture.get("cases"), list):
        raise AgentEvaluationError("The agent fixture must contain a cases list.")
    cases = fixture["cases"]
    if not cases or len(cases) > MAX_CASES:
        raise AgentEvaluationError(f"The fixture must contain 1 to {MAX_CASES} cases.")
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise AgentEvaluationError("Each agent fixture case must be an object.")
        case_id, question, rows = case.get("case_id"), case.get("question"), case.get("rows")
        expected = case.get("expected")
        if (
            not isinstance(case_id, str) or not case_id.strip() or case_id in seen
            or not isinstance(question, str) or not question.strip() or len(question) > 2_000
            or not isinstance(rows, list) or not rows or not isinstance(expected, dict)
        ):
            raise AgentEvaluationError("Each case needs a unique ID, bounded question, rows, and expected result.")
        if any(not isinstance(row, dict) for row in rows):
            raise AgentEvaluationError("Dataset rows in the agent fixture must be JSON objects.")
        intent, action, status = expected.get("intent"), expected.get("action"), expected.get("status")
        if not isinstance(intent, str) or intent not in DataAnalysisAgent._TOOLS_BY_INTENT:
            raise AgentEvaluationError("Each expected intent must name a supported Data Analysis Agent tool.")
        if not isinstance(status, str) or status not in {"completed", "unsupported"}:
            raise AgentEvaluationError("Expected status must be completed or unsupported.")
        if not isinstance(action, str) or action != DataAnalysisAgent._TOOLS_BY_INTENT[intent]:
            raise AgentEvaluationError("Expected action does not match the allowlisted operation for its intent.")
        seen.add(case_id)
    return fixture, raw


def _percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 2)


def run_agent_evaluation(
    dataset_path: str | Path = DEFAULT_DATASET,
    *,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Measure route/tool correctness, bounded execution, steps, and local latency."""
    fixture, raw = _load_fixture(dataset_path)
    supervisor = AtlasTaskSupervisor(tools=[], generator=None)
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for case in fixture["cases"]:
        frame = pd.DataFrame(case["rows"])
        profile: DatasetProfile = profile_dataset(frame, filename=f"{case['case_id']}.csv")
        started = time.perf_counter()
        run = supervisor.run(case["question"], dataset=frame, dataset_profile=profile)
        latency_ms = (time.perf_counter() - started) * 1000
        if not isinstance(run, DataAnalysisRun):
            raise RuntimeError("The task supervisor did not route the fixture dataset to Data Analysis Agent.")
        actual_action = run.steps[-1].action if run.steps else ""
        expected = case["expected"]
        task_completed = run.intent == expected["intent"] and run.status == expected["status"]
        tool_selected = actual_action == expected["action"]
        expected_step_status = "skipped" if expected["status"] == "unsupported" else "completed"
        execution_success = task_completed and tool_selected and run.steps[-1].status == expected_step_status
        latencies.append(latency_ms)
        rows.append({
            "case_id": case["case_id"],
            "expected_intent": expected["intent"],
            "actual_intent": run.intent,
            "expected_action": expected["action"],
            "actual_action": actual_action,
            "status": run.status,
            "task_completed": task_completed,
            "tool_selected": tool_selected,
            "execution_success": execution_success,
            "step_count": len(run.steps),
            "model_calls": 0,
            "latency_ms": round(latency_ms, 2),
        })

    count = len(rows)
    report = {
        "schema_version": 1,
        "dataset_id": str(fixture.get("dataset_id", "agent-fixture")),
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_description": str(fixture.get("description", "")),
        "case_count": count,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {
            "task_completion_rate": round(sum(row["task_completed"] for row in rows) / count, 4),
            "tool_selection_accuracy": round(sum(row["tool_selected"] for row in rows) / count, 4),
            "execution_success_rate": round(sum(row["execution_success"] for row in rows) / count, 4),
            "mean_step_count": round(statistics.fmean(row["step_count"] for row in rows), 2),
            "model_call_count": sum(row["model_calls"] for row in rows),
            "latency_ms": {
                "mean": round(statistics.fmean(latencies), 2),
                "median": round(statistics.median(latencies), 2),
                "p95": _percentile_95(latencies),
            },
        },
        "per_case": rows,
        "limitations": [
            "This hand-authored synthetic suite validates deterministic routing and trace metrics only; it is not a broad agent quality benchmark.",
            "The Data Analysis Agent uses local Pandas operations and makes zero model calls; external API cost is therefore zero for this suite, while local compute cost is not estimated.",
            "The suite does not evaluate research synthesis, multimodal tasks, user data, predictive models, or human-rated analytical correctness.",
        ],
    }
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["output_path"] = str(destination)
    return report
