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


def test_predict_metrics_drift_and_retrain_endpoints(tmp_path: Path, monkeypatch) -> None:
    gen_dir = tmp_path / "generated" / "gaussian_copula"
    gen_dir.mkdir(parents=True)
    (gen_dir / "normal_operations.csv").write_text(
        "late_delivery_risk,delivery_status,sales\n"
        "1,Late delivery,100.0\n"
        "0,Shipping on time,50.0\n",
        encoding="utf-8",
    )
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    (eval_dir / "gaussian_copula_normal_operations.json").write_text(
        json.dumps(
            {
                "model_type": "gaussian_copula",
                "contract": "normal_operations",
                "stability": {"stability_score": 0.4},
                "scenario_target_error": 0.08,
                "similarity_risk_indicators": {"training_exact_copy_rate": 0.01},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("api.app.GENERATED_DIRECTORY", tmp_path / "generated")
    monkeypatch.setattr("api.app.EVALUATION_DIRECTORY", eval_dir)
    monkeypatch.setattr("synthgate.monitoring.RETRAIN_LOG_PATH", tmp_path / "retrain.jsonl")

    client = TestClient(app)

    predict_res = client.post(
        "/predict",
        json={"model_type": "gaussian_copula", "contract": "normal_operations", "num_rows": 2},
    )
    assert predict_res.status_code == 200
    assert predict_res.json()["rows"] == 2
    assert len(predict_res.json()["samples"]) == 2

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert metrics_res.json()["total_requests"] >= 1
    assert "avg_latency_ms" in metrics_res.json()

    prom_res = client.get("/metrics/prometheus")
    assert prom_res.status_code == 200
    assert "synthgate_requests_total" in prom_res.text

    drift_res = client.post(
        "/monitoring/drift",
        json={"model_type": "gaussian_copula", "contract": "normal_operations"},
    )
    assert drift_res.status_code == 200
    assert drift_res.json()["drift_detected"] is True
    assert drift_res.json()["retraining_recommended"] is True

    retrain_res = client.post(
        "/retrain",
        json={"model_type": "gaussian_copula", "dry_run": True},
    )
    assert retrain_res.status_code == 200
    assert retrain_res.json()["status"] == "scheduled"

    csv_bytes = b"ingredient,grams,cost\nflour,500,2.5\nsugar,250,1.8\nsalt,10,0.2\n"
    gen_res = client.post(
        "/generate?num_rows=10&seed=42&save_version=false",
        files={"file": ("ingredients.csv", csv_bytes, "text/csv")},
    )
    assert gen_res.status_code == 200
    assert gen_res.json()["report"]["generated_rows"] == 10
    assert len(gen_res.json()["samples"]) == 10

    ver_res = client.get("/versions")
    assert ver_res.status_code == 200
    assert "versions" in ver_res.json()
