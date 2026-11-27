from __future__ import annotations

import json
from pathlib import Path

from api.app import app
from fastapi.testclient import TestClient


def test_health_endpoint() -> None:
    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_contract_endpoint_lists_both_scenarios() -> None:
    response = TestClient(app).get("/contracts")

    assert response.status_code == 200
    assert set(response.json()["contracts"]) == {
        "delivery_disruption",
        "normal_operations",
    }


def test_evaluation_and_compare_endpoints(tmp_path: Path, monkeypatch) -> None:
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    (eval_dir / "gaussian_copula_normal_operations.json").write_text(
        json.dumps(
            {
                "model_type": "gaussian_copula",
                "contract": "normal_operations",
                "stability": {"stability_score": 0.67},
                "scenario_target_error": 0.0,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )
    (eval_dir / "ctgan_normal_operations.json").write_text(
        json.dumps(
            {
                "model_type": "ctgan",
                "contract": "normal_operations",
                "stability": {"stability_score": 0.60},
                "scenario_target_error": 0.0,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("api.app.EVALUATION_DIRECTORY", eval_dir)

    client = TestClient(app)
    eval_response = client.get("/evaluation")
    assert eval_response.status_code == 200
    assert len(eval_response.json()["reports"]) == 2

    compare_response = client.post(
        "/models/compare",
        json={
            "candidate_model": "ctgan",
            "approved_model": "gaussian_copula",
            "contract": "normal_operations",
        },
    )
    assert compare_response.status_code == 200
    assert compare_response.json()["passed"] is False


def test_promote_blocks_regression_and_rollback_succeeds(tmp_path: Path, monkeypatch) -> None:
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    (eval_dir / "gaussian_copula_normal_operations.json").write_text(
        json.dumps(
            {
                "stability": {"stability_score": 0.67},
                "scenario_target_error": 0.0,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )
    (eval_dir / "ctgan_normal_operations.json").write_text(
        json.dumps(
            {
                "stability": {"stability_score": 0.60},
                "scenario_target_error": 0.0,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
            }
        ),
        encoding="utf-8",
    )

    class FakeClient:
        def __init__(self) -> None:
            self.aliases: dict[str, str] = {}

        def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
            self.aliases[f"{name}:{alias}"] = version

    fake_client = FakeClient()
    monkeypatch.setattr("api.app.EVALUATION_DIRECTORY", eval_dir)
    monkeypatch.setattr("api.app._registry_client", lambda: fake_client)

    client = TestClient(app)
    promote_response = client.post(
        "/models/promote",
        json={
            "model_name": "SynthGate-CTGAN",
            "candidate_version": "2",
            "candidate_model": "ctgan",
            "approved_model": "gaussian_copula",
            "contract": "normal_operations",
        },
    )
    assert promote_response.status_code == 409

    rollback_response = client.post(
        "/models/rollback",
        json={"model_name": "SynthGate-CTGAN", "previous_version": "1"},
    )
    assert rollback_response.status_code == 200
    assert rollback_response.json()["decision"] == "ROLLED_BACK"
    assert fake_client.aliases["SynthGate-CTGAN:approved"] == "1"
