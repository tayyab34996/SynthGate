from __future__ import annotations

import json
from pathlib import Path

from flows.pipeline import compare_models_task, run_release_stage


def test_compare_models_task_reads_reports(tmp_path: Path) -> None:
    approved = tmp_path / "approved.json"
    candidate = tmp_path / "candidate.json"
    approved.write_text(
        json.dumps(
            {
                "stability": {"stability_score": 0.70},
                "scenario_target_error": 0.01,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            {
                "stability": {"stability_score": 0.69},
                "scenario_target_error": 0.01,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )

    result = compare_models_task.fn(candidate, approved)

    assert result["passed"] is True


def test_run_release_stage_delegates_to_release_helper(monkeypatch) -> None:
    expected = {"release_id": "test-release", "decision": "APPROVED"}
    monkeypatch.setattr(
        "flows.pipeline.run_release_for_pair",
        lambda model_type, contract_name: expected,
    )

    result = run_release_stage.fn("ctgan", "normal_operations")

    assert result == expected
