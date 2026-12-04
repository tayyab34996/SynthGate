"""Streamlit dashboard for SynthGate validation, evaluation, gates, and releases."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from synthgate.data import deidentify_source, validate_shipments
from synthgate.generic_synth import generate_from_dataframe
from synthgate.monitoring import evaluate_drift, trigger_retraining
from synthgate.registry import compare_candidate, promote_candidate, rollback_model
from synthgate.release import EVALUATION_DIRECTORY, list_releases, run_release_for_pair

st.set_page_config(page_title="SynthGate", layout="wide")
st.title("SynthGate")

any_csv_tab, status_tab, evaluation_tab, registry_tab, history_tab, monitoring_tab = st.tabs(
    [
        "Generate From Any CSV",
        "Status & Upload",
        "Evaluation & Gates",
        "Comparison & Promotion",
        "Release History",
        "Monitoring & Drift",
    ]
)

with any_csv_tab:
    st.subheader("General-Purpose Synthetic Data Generator (Any CSV)")
    st.write(
        "Upload any tabular CSV dataset. SynthGate auto-detects numeric and categorical "
        "columns, preserves value ranges, integer types, correlations, and missing-value rates."
    )
    generic_file = st.file_uploader(
        "Upload any CSV dataset", type=["csv"], key="generic_csv_uploader"
    )
    col_rows, col_seed = st.columns(2)
    gen_rows = col_rows.number_input(
        "Synthetic rows to generate", min_value=1, max_value=10000, value=100, step=10
    )
    gen_seed = col_seed.number_input("Random seed", min_value=0, max_value=99999, value=42)

    if generic_file is not None and st.button("Generate Synthetic Data"):
        try:
            raw_bytes = generic_file.getvalue()
            try:
                src_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), encoding="utf-8")
            except UnicodeDecodeError:
                src_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), encoding="latin1")
            result = generate_from_dataframe(src_df, num_rows=int(gen_rows), seed=int(gen_seed))
            st.success(
                f"Generated {len(result.synthetic)} synthetic rows across "
                f"{result.report['columns']} columns."
            )
            st.json(result.report)
            st.dataframe(result.synthetic.head(50), use_container_width=True)
            st.download_button(
                label="Download Generated CSV",
                data=result.synthetic.to_csv(index=False).encode("utf-8"),
                file_name=f"synthetic_{generic_file.name}",
                mime="text/csv",
            )
        except Exception as error:
            st.error(f"Could not generate synthetic data: {error}")

with status_tab:
    st.subheader("Pipeline status")
    for label, path in (
        ("Prepared data", "data/processed/train.csv"),
        ("Gaussian Copula", "models/gaussian_copula.pkl"),
        ("CTGAN", "models/ctgan.pkl"),
        ("Evaluation", "artifacts/evaluation/summary.txt"),
    ):
        st.write(f"{'Ready' if Path(path).is_file() else 'Missing'}: {label}")

    st.subheader("Upload and validate dataset")
    uploaded = st.file_uploader("Upload shipment CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw_frame = pd.read_csv(uploaded, encoding="latin1")
            clean_frame = validate_shipments(deidentify_source(raw_frame))
            st.success(f"VALID: {len(clean_frame)} rows passed schema validation.")
        except (ValueError, pd.errors.ParserError) as error:
            st.error(f"INVALID: {error}")

with evaluation_tab:
    st.subheader("Evaluation reports")
    reports = sorted(EVALUATION_DIRECTORY.glob("*_*.json"))
    if not reports:
        st.info("Run the evaluation stage first.")
    else:
        rows = []
        for report_path in reports:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "model": report["model_type"],
                    "contract": report["contract"],
                    "target_error": report["scenario_target_error"],
                    "stability": report["stability"]["stability_score"],
                    "rule_violations": sum(
                        int(value["violations"]) for value in report["rule_results"].values()
                    ),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.subheader("Run release gates")
        selected_model = st.selectbox("Model", ["gaussian_copula", "ctgan"])
        selected_contract = st.selectbox("Contract", ["normal_operations", "delivery_disruption"])
        if st.button("Evaluate release gates"):
            try:
                manifest = run_release_for_pair(selected_model, selected_contract)
                st.write(f"Decision: **{manifest['decision']}** (`{manifest['release_id']}`)")
                st.dataframe(pd.DataFrame(manifest["gate_results"]), use_container_width=True)
                if manifest["failure_reasons"]:
                    st.error("; ".join(manifest["failure_reasons"]))
            except FileNotFoundError as error:
                st.error(str(error))

with registry_tab:
    st.subheader("Compare candidate against approved model")
    candidate_model = st.selectbox("Candidate model", ["ctgan", "gaussian_copula"])
    approved_model = st.selectbox("Approved model", ["gaussian_copula", "ctgan"])
    compare_contract = st.selectbox(
        "Comparison contract", ["normal_operations", "delivery_disruption"]
    )
    cand_path = EVALUATION_DIRECTORY / f"{candidate_model}_{compare_contract}.json"
    app_path = EVALUATION_DIRECTORY / f"{approved_model}_{compare_contract}.json"

    if cand_path.is_file() and app_path.is_file():
        candidate_eval = json.loads(cand_path.read_text(encoding="utf-8"))
        approved_eval = json.loads(app_path.read_text(encoding="utf-8"))
        comparison = compare_candidate(candidate_eval, approved_eval)
        st.write(f"Comparison passed: **{comparison.passed}** — {comparison.reason}")

        model_name = st.text_input("Registered model name", value="SynthGate-GaussianCopula")
        candidate_version = st.text_input("Candidate version", value="2")
        previous_version = st.text_input("Previous approved version", value="1")

        col_promote, col_rollback = st.columns(2)
        with col_promote:
            if st.button("Promote candidate"):
                try:
                    from mlflow.tracking import MlflowClient

                    from synthgate.tracking import configure_tracking

                    configure_tracking()
                    result = promote_candidate(
                        MlflowClient(), model_name, candidate_version, comparison
                    )
                    st.success(f"{result['decision']}: version {result['approved_version']}")
                except Exception as error:
                    st.error(str(error))
        with col_rollback:
            if st.button("Rollback approved alias"):
                try:
                    from mlflow.tracking import MlflowClient

                    from synthgate.tracking import configure_tracking

                    configure_tracking()
                    result = rollback_model(MlflowClient(), model_name, previous_version)
                    st.warning(f"{result['decision']}: version {result['approved_version']}")
                except Exception as error:
                    st.error(str(error))
    else:
        st.info("Generate evaluation reports for both models to compare them.")

with history_tab:
    st.subheader("Release history")
    releases = list_releases()
    if not releases:
        st.info("No release manifests recorded yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "release_id": item["release_id"],
                        "model": item["model_type"],
                        "contract": item["contract"],
                        "decision": item["decision"],
                        "timestamp": item["timestamp"],
                    }
                    for item in releases
                ]
            ),
            use_container_width=True,
        )

with monitoring_tab:
    st.subheader("Model drift & retraining hook")
    drift_reports = sorted(EVALUATION_DIRECTORY.glob("*_*.json"))
    if not drift_reports:
        st.info("Run evaluation first to inspect drift.")
    else:
        drift_rows = []
        for report_path in drift_reports:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            contract_path = Path("configs/contracts") / f"{report['contract']}.yaml"
            if contract_path.is_file():
                drift_rows.append(evaluate_drift(report, contract_path))
        if drift_rows:
            st.dataframe(pd.DataFrame(drift_rows), use_container_width=True)

    retrain_model = st.selectbox("Retraining scope", ["all", "gaussian_copula", "ctgan"])
    if st.button("Trigger retraining pipeline"):
        target = None if retrain_model == "all" else retrain_model
        event = trigger_retraining(model_type=target, dry_run=True)
        st.success(f"Retraining hook recorded: {event['command']}")
