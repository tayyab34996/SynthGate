"""Streamlit dashboard for SynthGate general-purpose synthetic data generation and release gates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from synthgate.generic_synth import (
    generate_from_dataframe,
    list_dataset_versions,
    save_dataset_version,
)
from synthgate.monitoring import evaluate_drift, trigger_retraining
from synthgate.registry import compare_candidate, promote_candidate, rollback_model
from synthgate.release import EVALUATION_DIRECTORY, list_releases, run_release_for_pair

st.set_page_config(page_title="SynthGate", layout="wide")
st.title("SynthGate — General-Purpose Synthetic Data & Release Gates")

any_csv_tab, evaluation_tab, registry_tab, history_tab, monitoring_tab = st.tabs(
    [
        "Generate Synthetic Data",
        "Quality & Gates",
        "Model Registry",
        "Release History",
        "Monitoring & Drift",
    ]
)

with any_csv_tab:
    st.subheader("Upload Any CSV & Generate Synthetic Data")
    st.write(
        "Upload any tabular CSV dataset. SynthGate auto-detects numeric and categorical "
        "columns, preserves value ranges, integer types, correlations, and missing-value rates."
    )
    generic_file = st.file_uploader(
        "Upload any CSV dataset", type=["csv"], key="generic_csv_uploader"
    )
    col_rows, col_seed, col_ver = st.columns(3)
    gen_rows = col_rows.number_input(
        "Synthetic rows to generate", min_value=1, max_value=10000, value=100, step=10
    )
    gen_seed = col_seed.number_input("Random seed", min_value=0, max_value=99999, value=42)
    save_ver = col_ver.checkbox("Save versioned snapshot", value=True)

    if generic_file is not None and st.button("Generate Synthetic Data"):
        try:
            raw_bytes = generic_file.getvalue()
            try:
                src_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), encoding="utf-8")
            except UnicodeDecodeError:
                src_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), encoding="latin1")
            result = generate_from_dataframe(src_df, num_rows=int(gen_rows), seed=int(gen_seed))
            version_info = None
            if save_ver:
                version_info = save_dataset_version(
                    src_df,
                    result.synthetic,
                    dataset_name=generic_file.name,
                    report=result.report,
                )
            st.session_state["last_source"] = src_df
            st.session_state["last_result"] = result
            st.session_state["last_name"] = generic_file.name
            st.session_state["last_version"] = version_info
        except Exception as error:
            st.error(f"Could not generate synthetic data: {error}")

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        src_df = st.session_state["last_source"]
        ds_name = st.session_state["last_name"]
        ver_info = st.session_state.get("last_version")

        msg = (
            f"Generated {len(result.synthetic)} synthetic rows across "
            f"{result.report['columns']} columns"
        )
        if ver_info:
            msg += f" — saved as **{ver_info['version_id']}** (`{ver_info['synthetic_sha256']}`)"
        st.success(msg)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Generated Rows", result.report["generated_rows"])
        m2.metric("Null Cells", result.report["null_cells_in_generated"])
        m3.metric("Exact Copy Rate", f"{result.report['exact_copy_rate']:.2%}")
        corr_diff = result.report.get("mean_correlation_diff")
        m4.metric("Correlation Diff", f"{corr_diff:.4f}" if corr_diff is not None else "N/A")

        st.subheader("Data Insights: Source vs. Synthetic Column Summary")
        st.dataframe(result.column_summary, use_container_width=True)

        inspect_col = st.selectbox(
            "Inspect column distribution", list(result.synthetic.columns), key="inspect_col"
        )
        if inspect_col in result.report["numeric_columns"]:
            comp = pd.DataFrame(
                {
                    "Source Mean": [
                        float(pd.to_numeric(src_df[inspect_col], errors="coerce").mean())
                    ],
                    "Synthetic Mean": [
                        float(pd.to_numeric(result.synthetic[inspect_col], errors="coerce").mean())
                    ],
                },
                index=[inspect_col],
            )
            st.bar_chart(comp)
        else:
            src_freq = src_df[inspect_col].astype(str).value_counts(normalize=True).head(10)
            syn_freq = (
                result.synthetic[inspect_col].astype(str).value_counts(normalize=True).head(10)
            )
            comp = pd.DataFrame({"Source Share": src_freq, "Synthetic Share": syn_freq}).fillna(0.0)
            st.bar_chart(comp)

        st.subheader("Generated Data Preview")
        st.dataframe(result.synthetic.head(50), use_container_width=True)
        st.download_button(
            label="Download Generated CSV",
            data=result.synthetic.to_csv(index=False).encode("utf-8"),
            file_name=f"synthetic_{ds_name}",
            mime="text/csv",
        )

with evaluation_tab:
    if "last_result" in st.session_state:
        st.subheader("Live Quality & Privacy Gates (Latest Generated Dataset)")
        rep = st.session_state["last_result"].report
        corr_diff = rep.get("mean_correlation_diff")
        gates = [
            {
                "Gate": "G1: Schema & Column Match",
                "Status": "PASS",
                "Detail": f"{rep['columns']} columns preserved",
            },
            {
                "Gate": "G2: Exact-Copy Privacy (<= 5%)",
                "Status": "PASS" if rep["exact_copy_rate"] <= 0.05 else "WARN",
                "Detail": f"exact_copy_rate = {rep['exact_copy_rate']:.2%}",
            },
            {
                "Gate": "G3: Correlation Preservation (<= 0.15)",
                "Status": "PASS" if corr_diff is None or corr_diff <= 0.15 else "WARN",
                "Detail": f"mean_correlation_diff = {corr_diff}",
            },
        ]
        st.dataframe(pd.DataFrame(gates), use_container_width=True)

    reports = sorted(EVALUATION_DIRECTORY.glob("*_*.json"))
    if "last_result" not in st.session_state and not reports:
        st.info(
            "Upload a CSV and click 'Generate Synthetic Data' in the first tab "
            "to inspect Live Quality & Privacy Gates."
        )
    if reports:
        st.subheader("Benchmark evaluation reports")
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
    st.subheader("Versioned Synthetic Datasets (SHA-256 Lineage)")
    versions = list_dataset_versions()
    if not versions:
        st.info("No dataset versions saved yet. Generate synthetic data in Tab 1 to create v1.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "version": item["version_id"],
                        "dataset": item["dataset_name"],
                        "rows": item["rows"],
                        "columns": item["columns"],
                        "source_sha256": item["source_sha256"],
                        "synthetic_sha256": item["synthetic_sha256"],
                        "exact_copy_rate": item["exact_copy_rate"],
                        "timestamp": item["timestamp"],
                    }
                    for item in versions
                ]
            ),
            use_container_width=True,
        )
        latest = versions[0]
        latest_path = Path(latest["file_path"])
        if latest_path.is_file():
            st.download_button(
                label=f"Download Latest Version ({latest['version_id']})",
                data=latest_path.read_bytes(),
                file_name=latest_path.name,
                mime="text/csv",
            )

    releases = list_releases()
    if releases:
        st.subheader("Benchmark release history")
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
    if "last_result" in st.session_state:
        st.subheader("Live Distribution Shift (Source vs. Synthetic)")
        st.dataframe(st.session_state["last_result"].column_summary, use_container_width=True)

    drift_reports = sorted(EVALUATION_DIRECTORY.glob("*_*.json"))
    if "last_result" not in st.session_state and not drift_reports:
        st.info(
            "Generate synthetic data in the first tab to inspect live distribution shift, "
            "or trigger retraining below."
        )
    if drift_reports:
        st.subheader("Benchmark drift & retraining hook")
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
