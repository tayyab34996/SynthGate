"""Compare, promote, and roll back registered generator models."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ComparisonResult:
    passed: bool
    reason: str
    candidate_metric: float
    approved_metric: float


def compare_candidate(
    candidate_evaluation: dict[str, object],
    approved_evaluation: dict[str, object],
    stability_margin: float = 0.02,
    scenario_margin: float = 0.01,
    copy_rate_margin: float = 0.01,
) -> ComparisonResult:
    """This function blocks a candidate that regresses on key evaluation metrics."""
    candidate_stability = float(candidate_evaluation["stability"]["stability_score"])
    approved_stability = float(approved_evaluation["stability"]["stability_score"])
    candidate_error = float(candidate_evaluation["scenario_target_error"])
    approved_error = float(approved_evaluation["scenario_target_error"])
    candidate_copy = float(
        candidate_evaluation["similarity_risk_indicators"]["training_exact_copy_rate"]
    )
    approved_copy = float(
        approved_evaluation["similarity_risk_indicators"]["training_exact_copy_rate"]
    )

    if candidate_stability < approved_stability - stability_margin:
        return ComparisonResult(
            False,
            "Candidate stability regressed beyond the allowed margin.",
            candidate_stability,
            approved_stability,
        )
    if candidate_error > approved_error + scenario_margin:
        return ComparisonResult(
            False,
            "Candidate scenario target error increased beyond the allowed margin.",
            candidate_error,
            approved_error,
        )
    if candidate_copy > approved_copy + copy_rate_margin:
        return ComparisonResult(
            False,
            "Candidate exact-copy risk increased beyond the allowed margin.",
            candidate_copy,
            approved_copy,
        )
    return ComparisonResult(
        True,
        "Candidate meets the comparison thresholds.",
        candidate_stability,
        approved_stability,
    )


def promote_candidate(
    client: object,
    model_name: str,
    candidate_version: str,
    comparison: ComparisonResult,
) -> dict[str, object]:
    """This function promotes only candidates that pass release comparison."""
    if not comparison.passed:
        raise RuntimeError(comparison.reason)
    client.set_registered_model_alias(model_name, "approved", str(candidate_version))
    return {
        "model_name": model_name,
        "approved_version": str(candidate_version),
        "alias": "approved",
        "decision": "PROMOTED",
        "reason": comparison.reason,
    }


def rollback_model(
    client: object,
    model_name: str,
    previous_version: str,
) -> dict[str, object]:
    """This function repoints the approved alias to a previous version."""
    client.set_registered_model_alias(model_name, "approved", str(previous_version))
    return {
        "model_name": model_name,
        "approved_version": str(previous_version),
        "alias": "approved",
        "decision": "ROLLED_BACK",
        "reason": "Approved alias restored to the previous model version.",
    }


class _LocalRegistryClient:
    """In-memory MLflow alias client for local promotion and rollback demos."""

    def __init__(self) -> None:
        self.aliases: dict[tuple[str, str], str] = {}

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[(name, alias)] = version


def run_promotion_demo(
    client: object | None = None,
    model_name: str = "SynthGate-CTGAN",
) -> dict[str, object]:
    """This function demonstrates blocked promotion, valid promotion, and rollback."""
    registry_client = client or _LocalRegistryClient()
    approved_eval = {
        "stability": {"stability_score": 0.67},
        "scenario_target_error": 0.0,
        "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
    }
    degraded_eval = {
        "stability": {"stability_score": 0.55},
        "scenario_target_error": 0.0,
        "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
    }
    passing_eval = {
        "stability": {"stability_score": 0.68},
        "scenario_target_error": 0.0,
        "similarity_risk_indicators": {"training_exact_copy_rate": 0.0},
    }

    blocked_comparison = compare_candidate(degraded_eval, approved_eval)
    try:
        promote_candidate(registry_client, model_name, "2", blocked_comparison)
        blocked_result: dict[str, object] = {"decision": "UNEXPECTED_PROMOTION"}
    except RuntimeError as error:
        blocked_result = {"decision": "BLOCKED", "reason": str(error)}

    passing_comparison = compare_candidate(passing_eval, approved_eval)
    promoted = promote_candidate(registry_client, model_name, "2", passing_comparison)
    rolled_back = rollback_model(registry_client, model_name, "1")
    return {
        "blocked_degraded_candidate": blocked_result,
        "promoted_candidate": promoted,
        "rollback": rolled_back,
    }


def main() -> None:
    """This CLI runs model comparison, promotion, rollback, or the Phase 7 demo."""
    parser = argparse.ArgumentParser(description="Manage SynthGate model registry aliases.")
    parser.add_argument(
        "--action",
        choices=["demo", "compare", "promote", "rollback"],
        default="demo",
        help="Registry action to run.",
    )
    parser.add_argument("--model-name", default="SynthGate-CTGAN")
    parser.add_argument("--candidate-version", default="2")
    parser.add_argument("--previous-version", default="1")
    parser.add_argument("--candidate-eval", type=Path, default=None)
    parser.add_argument("--approved-eval", type=Path, default=None)
    parser.add_argument("--remote", action="store_true", help="Use remote MLflowClient.")
    args = parser.parse_args()

    client: object | None = None
    if args.remote:
        from mlflow.tracking import MlflowClient

        from synthgate.tracking import configure_tracking

        configure_tracking()
        client = MlflowClient()

    if args.action == "demo":
        print(json.dumps(run_promotion_demo(client=client, model_name=args.model_name), indent=2))
        return

    if args.action == "rollback":
        active_client = client or _LocalRegistryClient()
        print(
            json.dumps(
                rollback_model(active_client, args.model_name, args.previous_version),
                indent=2,
            )
        )
        return

    if not args.candidate_eval or not args.approved_eval:
        raise SystemExit("--candidate-eval and --approved-eval are required for compare/promote.")
    candidate_data = json.loads(args.candidate_eval.read_text(encoding="utf-8"))
    approved_data = json.loads(args.approved_eval.read_text(encoding="utf-8"))
    comparison = compare_candidate(candidate_data, approved_data)

    if args.action == "compare":
        print(json.dumps(comparison.__dict__, indent=2))
        return

    active_client = client or _LocalRegistryClient()
    print(
        json.dumps(
            promote_candidate(active_client, args.model_name, args.candidate_version, comparison),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
