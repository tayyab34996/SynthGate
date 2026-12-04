"""FastAPI interface for synthetic data generation, evaluation, and registry."""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from synthgate.data import deidentify_source, validate_shipments
from synthgate.generic_synth import (
    generate_from_dataframe,
    list_dataset_versions,
    save_dataset_version,
)
from synthgate.monitoring import ServiceMetrics, evaluate_drift, trigger_retraining
from synthgate.registry import compare_candidate, promote_candidate, rollback_model
from synthgate.release import EVALUATION_DIRECTORY, list_releases, run_release_for_pair

app = FastAPI(title="SynthGate", version="0.1.0")
logger = logging.getLogger("synthgate.api")
metrics = ServiceMetrics()
GENERATED_DIRECTORY = Path("data/generated")
CONTRACT_DIRECTORY = Path("configs/contracts")


class PredictRequest(BaseModel):
    model_type: str = "gaussian_copula"
    contract: str = "normal_operations"
    num_rows: int = Field(default=5, ge=1, le=100)


class DriftRequest(BaseModel):
    model_type: str = "gaussian_copula"
    contract: str = "normal_operations"


class RetrainRequest(BaseModel):
    model_type: str | None = None
    dry_run: bool = False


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


@app.middleware("http")
async def track_request_metrics(request: Request, call_next: object) -> object:
    """Measure request latency, count errors, and emit structured request logs."""
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics.record(latency_ms=latency_ms, status_code=response.status_code)
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": round(latency_ms, 2),
            }
        )
    )
    return response


@app.get("/health")
def health() -> dict[str, str]:
    """This endpoint reports whether the API is running."""
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics() -> dict[str, object]:
    """Return service latency, error-rate, and prediction counters."""
    return metrics.snapshot()


@app.get("/metrics/prometheus", response_class=PlainTextResponse)
def get_prometheus_metrics() -> str:
    """Expose service health metrics in Prometheus text format."""
    return metrics.to_prometheus()


@app.post("/predict")
def predict(request: PredictRequest) -> dict[str, object]:
    """Serve synthetic samples for a model and scenario contract."""
    candidate_path = GENERATED_DIRECTORY / request.model_type / f"{request.contract}.csv"
    if not candidate_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Generated dataset not found for {request.model_type}/{request.contract}.",
        )
    frame = pd.read_csv(candidate_path)
    sample_count = min(request.num_rows, len(frame))
    sampled = frame.sample(n=sample_count, random_state=42) if sample_count else frame
    metrics.predictions_served += sample_count
    return {
        "model_type": request.model_type,
        "contract": request.contract,
        "rows": sample_count,
        "samples": sampled.to_dict(orient="records"),
    }


@app.post("/generate")
async def generate_from_csv(
    file: UploadFile,
    num_rows: int = Query(default=100, ge=1, le=5000),
    seed: int = Query(default=42),
    save_version: bool = Query(default=True),
) -> dict[str, object]:
    """Generate synthetic tabular rows from any uploaded CSV dataset."""
    content = await file.read()
    try:
        try:
            source = pd.read_csv(io.BytesIO(content), encoding="utf-8")
        except UnicodeDecodeError:
            source = pd.read_csv(io.BytesIO(content), encoding="latin1")
        result = generate_from_dataframe(source, num_rows=num_rows, seed=seed)
    except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    metrics.predictions_served += len(result.synthetic)
    version_entry = None
    if save_version:
        version_entry = save_dataset_version(
            source,
            result.synthetic,
            dataset_name=file.filename or "uploaded.csv",
            report=result.report,
        )
    clean_samples = result.synthetic.where(pd.notna(result.synthetic), None).to_dict(
        orient="records"
    )
    return {
        "report": result.report,
        "version": version_entry,
        "samples": clean_samples,
    }


@app.get("/versions")
def get_versions() -> dict[str, list[dict[str, object]]]:
    """List saved synthetic dataset versions newest first."""
    return {"versions": list_dataset_versions()}


@app.post("/monitoring/drift")
def check_drift(request: DriftRequest) -> dict[str, object]:
    """Evaluate drift and quality thresholds for a model/contract pair."""
    report = _load_evaluation_report(request.model_type, request.contract)
    contract_path = CONTRACT_DIRECTORY / f"{request.contract}.yaml"
    if not contract_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Contract not found: {request.contract}.",
        )
    return evaluate_drift(report, contract_path)


@app.post("/retrain")
def retrain(request: RetrainRequest) -> dict[str, object]:
    """Trigger the DVC retraining pipeline stage (or dry-run hook)."""
    if request.model_type not in (None, "gaussian_copula", "ctgan"):
        raise HTTPException(
            status_code=400,
            detail="model_type must be 'gaussian_copula', 'ctgan', or null.",
        )
    return trigger_retraining(model_type=request.model_type, dry_run=request.dry_run)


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
    """This endpoint validates an uploaded CSV against the benchmark contract schema."""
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
