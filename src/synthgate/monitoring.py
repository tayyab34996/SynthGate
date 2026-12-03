"""Service metrics, drift detection, and retraining hook helpers for SynthGate."""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from synthgate.contracts import load_contract

logger = logging.getLogger("synthgate.api")

RETRAIN_LOG_PATH = Path("artifacts/monitoring/retrain_triggers.jsonl")


@dataclass
class ServiceMetrics:
    """In-memory request latency and error-rate tracker."""

    started_at: float = field(default_factory=time.time)
    total_requests: int = 0
    total_errors: int = 0
    total_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    predictions_served: int = 0

    def record(self, latency_ms: float, status_code: int) -> None:
        """Record one completed HTTP request."""
        self.total_requests += 1
        self.total_latency_ms += latency_ms
        self.max_latency_ms = max(self.max_latency_ms, latency_ms)
        if status_code >= 400:
            self.total_errors += 1

    def snapshot(self) -> dict[str, object]:
        """Return a JSON-serializable snapshot of service health metrics."""
        avg_latency = self.total_latency_ms / self.total_requests if self.total_requests else 0.0
        error_rate = self.total_errors / self.total_requests if self.total_requests else 0.0
        return {
            "uptime_seconds": round(time.time() - self.started_at, 2),
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "error_rate": round(error_rate, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "max_latency_ms": round(self.max_latency_ms, 2),
            "predictions_served": self.predictions_served,
        }

    def to_prometheus(self) -> str:
        """Format service metrics in Prometheus text exposition format."""
        snap = self.snapshot()
        lines = [
            "# HELP synthgate_requests_total Total HTTP requests served.",
            "# TYPE synthgate_requests_total counter",
            f"synthgate_requests_total {snap['total_requests']}",
            "# HELP synthgate_errors_total Total HTTP error responses (status >= 400).",
            "# TYPE synthgate_errors_total counter",
            f"synthgate_errors_total {snap['total_errors']}",
            "# HELP synthgate_request_latency_avg_ms Average request latency in ms.",
            "# TYPE synthgate_request_latency_avg_ms gauge",
            f"synthgate_request_latency_avg_ms {snap['avg_latency_ms']}",
            "# HELP synthgate_predictions_served_total Total synthetic rows served.",
            "# TYPE synthgate_predictions_served_total counter",
            f"synthgate_predictions_served_total {snap['predictions_served']}",
        ]
        return "\n".join(lines) + "\n"


def evaluate_drift(
    report: dict[str, object],
    contract_path: Path,
) -> dict[str, object]:
    """Check an evaluation report against contract thresholds for drift."""
    contract = load_contract(contract_path)
    target_error = float(report.get("scenario_target_error", 0.0))
    stability_score = float(dict(report.get("stability", {})).get("stability_score", 0.0))
    copy_rate = float(
        dict(report.get("similarity_risk_indicators", {})).get("training_exact_copy_rate", 0.0)
    )

    reasons: list[str] = []
    if target_error > contract.max_scenario_error:
        reasons.append(
            f"scenario_target_error {target_error:.4f} exceeds {contract.max_scenario_error:.4f}"
        )
    if stability_score < contract.minimum_stability_score:
        reasons.append(
            f"stability_score {stability_score:.4f} below {contract.minimum_stability_score:.4f}"
        )
    if copy_rate > contract.maximum_exact_copy_rate:
        reasons.append(
            f"training_exact_copy_rate {copy_rate:.4f} exceeds "
            f"{contract.maximum_exact_copy_rate:.4f}"
        )

    drift_detected = len(reasons) > 0
    return {
        "model_type": report.get("model_type"),
        "contract": contract.name,
        "drift_detected": drift_detected,
        "retraining_recommended": drift_detected,
        "scenario_target_error": target_error,
        "stability_score": stability_score,
        "training_exact_copy_rate": copy_rate,
        "reasons": reasons,
    }


def trigger_retraining(
    model_type: str | None = None,
    dry_run: bool = False,
    log_path: Path = RETRAIN_LOG_PATH,
) -> dict[str, object]:
    """Trigger a DVC retraining pipeline stage (or record a dry-run hook)."""
    stage = f"train_{model_type}" if model_type else ""
    command = ["uv", "run", "dvc", "repro", *([stage] if stage else [])]
    event: dict[str, object] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model_type": model_type or "all",
        "command": " ".join(command),
        "dry_run": dry_run,
        "status": "scheduled" if dry_run else "triggered",
    }

    if not dry_run:
        process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        event["pid"] = process.pid

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")

    logger.info("retrain_trigger %s", json.dumps(event))
    return event
