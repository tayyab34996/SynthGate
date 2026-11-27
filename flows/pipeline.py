"""Prefect tasks for the SynthGate local pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from prefect import flow, task

from synthgate.registry import compare_candidate
from synthgate.release import run_release_for_pair


@task(retries=1)
def run_pipeline_stage(stage: str) -> str:
    """This task runs one DVC stage and returns its combined output."""
    result = subprocess.run(
        ["uv", "run", "dvc", "repro", stage],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout or "Stage completed"


@task
def run_release_stage(model_type: str, contract_name: str) -> dict[str, object]:
    """This task evaluates release gates and writes a manifest for one pair."""
    return run_release_for_pair(model_type=model_type, contract_name=contract_name)


@task
def compare_models_task(
    candidate_eval_path: Path,
    approved_eval_path: Path,
) -> dict[str, object]:
    """This task compares a candidate evaluation report against the approved baseline."""
    candidate_eval = json.loads(candidate_eval_path.read_text(encoding="utf-8"))
    approved_eval = json.loads(approved_eval_path.read_text(encoding="utf-8"))
    result = compare_candidate(candidate_eval, approved_eval)
    return {
        "passed": result.passed,
        "reason": result.reason,
        "candidate_metric": result.candidate_metric,
        "approved_metric": result.approved_metric,
    }


@flow(name="synthgate-pipeline")
def synthgate_pipeline() -> dict[str, object]:
    """This flow runs validation, generation, evaluation, and release gates."""
    prepare = run_pipeline_stage.submit("prepare_data")
    gaussian = run_pipeline_stage.submit("train_gaussian_copula", wait_for=[prepare])
    ctgan = run_pipeline_stage.submit("train_ctgan", wait_for=[prepare])
    evaluate = run_pipeline_stage.submit("evaluate", wait_for=[gaussian, ctgan])

    releases = {}
    for model_type in ("gaussian_copula", "ctgan"):
        for contract_name in ("normal_operations", "delivery_disruption"):
            key = f"{model_type}_{contract_name}"
            releases[key] = run_release_stage.submit(
                model_type,
                contract_name,
                wait_for=[evaluate],
            )

    return {
        "prepare_data": prepare.result(),
        "train_gaussian_copula": gaussian.result(),
        "train_ctgan": ctgan.result(),
        "evaluate": evaluate.result(),
        "releases": {key: future.result() for key, future in releases.items()},
    }
