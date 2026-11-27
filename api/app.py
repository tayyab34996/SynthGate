"""Expose a FastAPI interface for contracts, evaluation, releases, and registry."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from synthgate.data import deidentify_source, validate_shipments
from synthgate.registry import compare_candidate, promote_candidate, rollback_model
from synthgate.release import EVALUATION_DIRECTORY, list_releases, run_release_for_pair

app = FastAPI(title="SynthGate", version="0.1.0")


class ReleaseRequest(BaseModel):
    model_type: str
    contract: str
    mlflow_run_id: str = "local"


class CompareRequest(BaseModel):
    candidate_model: str
    approved_model: str
    contract: str


class PromoteRequest(BaseModel):
    model_name: str
    candidate_version: str
    candidate_model: str
    approved_model: str
    contract: str


class RollbackRequest(BaseModel):
    model_name: str
    previous_version: str


def _registry_client() -> object:
    """This helper builds an authenticated remote MLflow registry client."""
    from mlflow.tracking import MlflowClient

    from synthgate.tracking import configure_tracking

    configure_tracking()
    return MlflowClient()


def _load_evaluation_report(model_type: str, contract: str) -> dict[str, object]:
    """This helper loads an evaluation report or raises HTTP 404 when missing."""
    path = EVALUATION_DIRECTORY / f"{model_type}_{contract}.json"
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Evaluation report not found for {model_type}/{contract}.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """This endpoint reports whether the API is running."""
    return {"status": "ok"}


@app.get("/contracts")
def list_contracts() -> dict[str, list[str]]:
    """This endpoint lists available scenario contract names."""
    names = sorted(path.stem for path in Path("configs/contracts").glob("*.yaml"))
    return {"contracts": names}


@app.get("/status")
def pipeline_status() -> dict[str, bool]:
    """This endpoint reports whether the core pipeline artifacts exist."""
    return {
        "processed_data": Path("data/processed/train.csv").is_file(),
        "gaussian_copula": Path("models/gaussian_copula.pkl").is_file(),
        "ctgan": Path("models/ctgan.pkl").is_file(),
        "evaluation": Path("artifacts/evaluation/summary.txt").is_file(),
    }


@app.post("/validate")
async def validate_upload(file: UploadFile) -> dict[str, object]:
    """This endpoint validates an uploaded shipment CSV."""
    content = await file.read()
    temporary = Path("artifacts") / "uploaded_dataset.csv"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes(content)
    try:
        frame = pd.read_csv(temporary, encoding="latin1")
        clean = validate_shipments(deidentify_source(frame))
        return {"decision": "VALID", "rows": len(clean), "reason": None}
    except (ValueError, pd.errors.ParserError) as error:
        return {"decision": "INVALID", "rows": 0, "reason": str(error)}


@app.get("/evaluation")
def list_evaluations() -> dict[str, list[dict[str, object]]]:
    """This endpoint returns all generated evaluation reports."""
    if not EVALUATION_DIRECTORY.is_dir():
        return {"reports": []}
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(EVALUATION_DIRECTORY.glob("*_*.json"))
    ]
    return {"reports": reports}


@app.get("/releases")
def get_releases() -> dict[str, list[dict[str, object]]]:
    """This endpoint lists recorded release manifests newest first."""
    return {"releases": list_releases()}


@app.post("/release")
def trigger_release(request: ReleaseRequest) -> dict[str, object]:
    """This endpoint evaluates release gates and writes a release manifest."""
    try:
        return run_release_for_pair(
            model_type=request.model_type,
            contract_name=request.contract,
            mlflow_run_id=request.mlflow_run_id,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.post("/models/compare")
def compare_models(request: CompareRequest) -> dict[str, object]:
    """This endpoint compares a candidate model against an approved model."""
    candidate_eval = _load_evaluation_report(request.candidate_model, request.contract)
    approved_eval = _load_evaluation_report(request.approved_model, request.contract)
    result = compare_candidate(candidate_eval, approved_eval)
    return {
        "passed": result.passed,
        "reason": result.reason,
        "candidate_metric": result.candidate_metric,
        "approved_metric": result.approved_metric,
    }


@app.post("/models/promote")
def promote_model(request: PromoteRequest) -> dict[str, object]:
    """This endpoint promotes a candidate version only when comparison passes."""
    candidate_eval = _load_evaluation_report(request.candidate_model, request.contract)
    approved_eval = _load_evaluation_report(request.approved_model, request.contract)
    comparison = compare_candidate(candidate_eval, approved_eval)
    try:
        return promote_candidate(
            _registry_client(),
            request.model_name,
            request.candidate_version,
            comparison,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@app.post("/models/rollback")
def rollback_registered_model(request: RollbackRequest) -> dict[str, object]:
    """This endpoint rolls back the approved model alias to a previous version."""
    return rollback_model(_registry_client(), request.model_name, request.previous_version)
