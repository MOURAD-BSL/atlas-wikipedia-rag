import json

import pytest

from src.agent_evaluation import AgentEvaluationError, run_agent_evaluation


def test_agent_evaluation_measures_routing_execution_steps_and_model_calls(tmp_path):
    fixture = {
        "dataset_id": "test-agent-fixture",
        "description": "Synthetic test data.",
        "cases": [
            {
                "case_id": "missing",
                "question": "Which columns have missing values?",
                "rows": [{"x": 1}, {"x": None}],
                "expected": {"intent": "missing_values", "action": "missing_value_summary", "status": "completed"},
            },
            {
                "case_id": "unsupported",
                "question": "Predict x tomorrow",
                "rows": [{"x": 1}, {"x": 2}],
                "expected": {"intent": "unsupported", "action": "unsupported_request", "status": "unsupported"},
            },
        ],
    }
    fixture_path = tmp_path / "agent.json"
    output_path = tmp_path / "report.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    report = run_agent_evaluation(fixture_path, output_path=output_path)

    assert report["metrics"]["task_completion_rate"] == 1.0
    assert report["metrics"]["tool_selection_accuracy"] == 1.0
    assert report["metrics"]["execution_success_rate"] == 1.0
    assert report["metrics"]["mean_step_count"] == 2.0
    assert report["metrics"]["model_call_count"] == 0
    assert output_path.is_file()
    stored = json.loads(output_path.read_text(encoding="utf-8"))
    assert "question" not in stored["per_case"][0]
    assert "rows" not in stored["per_case"][0]


def test_agent_evaluation_rejects_untrusted_expected_tool(tmp_path):
    fixture = {
        "cases": [{
            "case_id": "bad",
            "question": "Summarize x",
            "rows": [{"x": 1}],
            "expected": {"intent": "numeric_summary", "action": "run_python", "status": "completed"},
        }],
    }
    fixture_path = tmp_path / "agent.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(AgentEvaluationError, match="allowlisted operation"):
        run_agent_evaluation(fixture_path, output_path=tmp_path / "out.json")


def test_agent_evaluation_rejects_malformed_unhashable_intent(tmp_path):
    fixture = {
        "cases": [{
            "case_id": "bad",
            "question": "Summarize x",
            "rows": [{"x": 1}],
            "expected": {"intent": [], "action": "", "status": "completed"},
        }],
    }
    fixture_path = tmp_path / "agent.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(AgentEvaluationError, match="supported Data Analysis Agent tool"):
        run_agent_evaluation(fixture_path, output_path=tmp_path / "out.json")
