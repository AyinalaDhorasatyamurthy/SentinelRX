"""SentinelRX Streamlit + Plotly Research Dashboard (Preclinical Cell-Line Scope)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sentinelrx.passport.builder import PassportEngine
from sentinelrx.passport.schema import render_passport_markdown
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import IntegrityVerificationError, verify_manifest

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="SentinelRX — Preclinical Drug-Response Research",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl=60)
def _load_comparison_data() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    p4 = _load_json(ROOT / "artifacts" / "phase4_comparators" / "all_models_comparison.json")
    p5 = _load_json(ROOT / "artifacts" / "phase5_reliability" / "reliability_report.json")
    p6 = _load_json(ROOT / "artifacts" / "phase6_explainability" / "explainability_report.json")

    rows = []
    for r in p4["results"] + [
        {
            "model": p5["model"],
            "input_contract": "RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512)",
            "cv_global_oof": p5["cv_global_oof"],
            "cv_per_drug_summary": p5["cv_per_drug_summary"],
            "external_ctrpv2": p5["external_ctrpv2_accuracy"],
            "compute": p5["compute"],
        }
    ]:
        g = r["cv_global_oof"]
        pds = r["cv_per_drug_summary"]
        ext_s = r["external_ctrpv2"]["shared_drugs_unseen_cells"]
        ext_a = r["external_ctrpv2"]["all_ctrpv2"]
        rows.append(
            {
                "Model": r["model"],
                "CV_OOF_RMSE": g["rmse"],
                "CV_OOF_R2": g["r2"],
                "CV_OOF_Pearson": g["pearson"],
                "PerDrug_Median_Pearson": pds.get("pearson", {}).get("median"),
                "Drugs_Beating_DrugMean": pds.get("drugs_beating_per_drug_mean_rmse", 0),
                "Ext_Shared_Unseen_RMSE": ext_s["rmse"],
                "Ext_Shared_Unseen_R2": ext_s["r2"],
                "Ext_All_CTRPv2_R2": ext_a["r2"],
                "Fit_Time_Sec": r["compute"]["cv_total_fit_sec"],
            }
        )

    frames = []
    for rel, m_override in [
        ("artifacts/phase2_baselines/per_drug_metrics.csv", None),
        ("artifacts/phase4_comparators/phase4_per_drug_metrics.csv", None),
        ("artifacts/phase5_reliability/gaussnn_per_drug_metrics.csv", "M4_GaussNNEns"),
    ]:
        p = ROOT / rel
        if p.exists():
            d = pd.read_csv(p)
            if m_override:
                d["model"] = m_override
            frames.append(d)
    per_drug_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return pd.DataFrame(rows), per_drug_df, p5, p6


@st.cache_data(ttl=60)
def _load_catalog() -> tuple[list[str], pd.DataFrame]:
    dev_df = pd.read_parquet(ROOT / "data" / "processed" / "gdsc2_lung_responses.parquet")
    reg_df = pd.read_parquet(ROOT / "data" / "processed" / "compound_registry.parquet")
    verified = reg_df[reg_df["registry_verified"].astype(bool)].sort_values("drug_name")
    return sorted(dev_df["cell_line_id"].astype(str).unique().tolist()), verified


def main() -> None:
    st.title("SentinelRX — Preclinical Drug-Response Workbench")
    st.warning(
        "PRECLINICAL RESEARCH SCOPE ONLY: Estimates continuous in-vitro cancer cell-line AUC [0, 1] "
        "(lower = higher sensitivity). Not a clinical decision-support system; must not be used for "
        "patient treatment recommendations, diagnosis, or causal biological claims."
    )

    comp_df, per_drug_df, p5, p6 = _load_comparison_data()
    cell_lines, verified_drugs = _load_catalog()

    with st.sidebar:
        st.header("Cohort & Security Status")
        st.write("**Pilot cohort:** Lung (`GDSC2 rel 8.4` + `DepMap 26Q3`)")
        st.write("**External validation:** `CTRPv2` (untouched)")
        chain_ok, chain_msg = AuditTrail(ROOT / "artifacts" / "audit" / "audit_log.jsonl").verify_chain()
        st.write(f"**Audit chain:** `{'VERIFIED' if chain_ok else 'FAILED'}`")
        for label, d_rel, m_rel in [
            ("Raw data", "data/raw", "data/manifests/raw_manifest.json"),
            ("Processed data", "data/processed", "data/manifests/processed_manifest.json"),
            ("Phase 5 model", "artifacts/phase5_reliability/models", "artifacts/phase5_reliability/models_manifest.json"),
        ]:
            try:
                files = verify_manifest(ROOT / d_rel, ROOT / m_rel)
                st.write(f"- {label}: `{len(files)} files OK`")
            except IntegrityVerificationError as exc:
                st.error(f"- {label}: FAILED ({exc})")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Model Comparison",
            "Uncertainty & OOD",
            "Explainability (Non-Causal)",
            "Prediction Evidence Passport",
        ]
    )

    with tab1:
        st.subheader("Portfolio Comparison (5-Fold Leave-Cell-Line-Out CV & Untouched CTRPv2)")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_rmse = px.bar(
                comp_df,
                x="Model",
                y="CV_OOF_RMSE",
                title="Internal CV Out-of-Fold RMSE (Lower is Better)",
                color_discrete_sequence=["#1f4e78"],
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
        with c2:
            fig_pd = px.bar(
                comp_df,
                x="Model",
                y="PerDrug_Median_Pearson",
                title="Per-Drug Median Pearson Correlation Across Cell Lines",
                color_discrete_sequence=["#2e7d6b"],
            )
            st.plotly_chart(fig_pd, use_container_width=True)

        st.subheader("Per-Drug Breakdown & Export")
        if not per_drug_df.empty:
            selected_model = st.selectbox(
                "Filter model", sorted(per_drug_df["model"].unique().tolist()), index=0
            )
            sub_pd = per_drug_df[per_drug_df["model"] == selected_model].sort_values(
                "pearson", ascending=False
            )
            st.dataframe(sub_pd.head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Export Filtered Per-Drug Metrics (CSV)",
                data=sub_pd.to_csv(index=False).encode("utf-8"),
                file_name=f"sentinelrx_per_drug_{selected_model}_preclinical.csv",
                mime="text/csv",
            )

    with tab2:
        st.subheader("GaussNNEns Uncertainty Calibration & Selective Risk")
        cal_raw = pd.DataFrame(p5["cv_uncertainty_quality"]["raw_calibration"]["curve"])
        cal_adj = pd.DataFrame(p5["cv_uncertainty_quality"]["calibrated_calibration"]["curve"])
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(x=[0.5, 0.95], y=[0.5, 0.95], mode="lines", name="Ideal", line=dict(dash="dash", color="#666"))
        )
        fig_cal.add_trace(
            go.Scatter(x=cal_raw["nominal"], y=cal_raw["observed"], mode="lines+markers", name="Raw Uncalibrated")
        )
        fig_cal.add_trace(
            go.Scatter(x=cal_adj["nominal"], y=cal_adj["observed"], mode="lines+markers", name="Calibrated (Inner Val)")
        )
        fig_cal.update_layout(
            title="90% & Multi-Level Interval Calibration (In-Domain OOF)",
            xaxis_title="Nominal Coverage",
            yaxis_title="Observed Coverage",
        )
        st.plotly_chart(fig_cal, use_container_width=True)

        sr = p5["cv_uncertainty_quality"]["selective_risk"]
        ood = p5["ood_shift_evaluation_fold0"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated 90% Coverage", f"{p5['cv_uncertainty_quality']['calibrated_calibration']['coverage_90']:.1%}")
        m2.metric("Uncertainty-Error Spearman", f"{p5['cv_uncertainty_quality']['uncertainty_error_spearman']:.3f}")
        m3.metric("Top-10% Selective MSE Drop", f"{sr['relative_mse_reduction_top10pct']:.1%}")
        m4.metric("CTRPv2 Unseen-Drug OOD Flagged", f"{ood['ctrpv2_unseen_drugs_ood_rate']:.1%}")

    with tab3:
        st.subheader("Model-Associated Features, Reactome Pathways & Stability")
        st.info(p6["caveat"])
        stab_rows = [
            {"Scope": k, **v} for k, v in p6["stability"].items()
        ]
        st.dataframe(pd.DataFrame(stab_rows), use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            lgb_pw = pd.DataFrame(p6["top_summaries"]["lightgbm_top_5_pathways"])
            if not lgb_pw.empty:
                st.plotly_chart(
                    px.bar(lgb_pw, x="mean_gene_abs_attr", y="pathway_name", orientation="h", title="LightGBM TreeSHAP Top Reactome Pathways"),
                    use_container_width=True,
                )
        with c2:
            dc_pw = pd.DataFrame(p6["top_summaries"]["drugcell_top_5_native_pathways"])
            if not dc_pw.empty:
                st.plotly_chart(
                    px.bar(dc_pw, x="mean_abs_attribution", y="pathway_name", orientation="h", title="DrugCell VNN Top Native Reactome Pathways"),
                    use_container_width=True,
                )

    with tab4:
        st.subheader("Interactive Prediction Evidence Passport (PEP) & Security Shield")
        col_a, col_b = st.columns(2)
        with col_a:
            chosen_cell = st.selectbox("Cell Line (`ACH-XXXXXX`)", cell_lines, index=cell_lines.index("ACH-000853") if "ACH-000853" in cell_lines else 0)
            drug_options = [f"{r['drug_id']} | {r['drug_name']}" for _, r in verified_drugs.iterrows()]
            chosen_drug_label = st.selectbox("Compound", drug_options, index=0)
            chosen_drug_id, chosen_drug_name = [x.strip() for x in chosen_drug_label.split("|", 1)]
            default_smiles = str(verified_drugs.loc[verified_drugs["drug_id"] == chosen_drug_id, "canonical_smiles"].iloc[0])
        with col_b:
            submitted_smiles = st.text_input(
                "Submitted SMILES (edit to test Security Shield compound-swap or OOD rejection)",
                value=default_smiles,
            )
            allow_novel = st.checkbox("Allow unregistered novel compound IDs (subject to OOD gate)", value=True)

        if st.button("Generate Prediction Evidence Passport", type="primary"):
            engine = PassportEngine(ROOT)
            pep = engine.generate_passport(
                cell_line_id=chosen_cell,
                drug_id=chosen_drug_id,
                drug_name=chosen_drug_name,
                smiles=submitted_smiles,
                actor="streamlit_researcher",
                role="researcher",
                allow_unregistered_novel_smiles=allow_novel,
            )
            pep_dict = pep.to_dict()
            action = pep_dict["limitations_and_action"]["action"]
            if pep.abstained:
                st.error(f"ABSTAINED (`{action}`): {'; '.join(pep.abstention_reasons)}")
            elif action == "use_caution":
                st.warning(f"USE CAUTION — Predicted AUC: `{pep.prediction['predicted_value']}`")
            else:
                st.success(f"SUPPORTED IN DOMAIN — Predicted AUC: `{pep.prediction['predicted_value']}`")

            st.markdown(render_passport_markdown(pep))

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Export Passport (JSON)",
                    data=pep.to_json().encode("utf-8"),
                    file_name=f"{pep.passport_id}.json",
                    mime="application/json",
                )
            with d2:
                st.download_button(
                    "Export Passport (Markdown)",
                    data=render_passport_markdown(pep).encode("utf-8"),
                    file_name=f"{pep.passport_id}.md",
                    mime="text/markdown",
                )


if __name__ == "__main__":
    main()
