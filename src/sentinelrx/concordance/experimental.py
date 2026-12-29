"""Stage 4 Module D: SentinelRX Experimental Evidence Integration.

Connects read-only to trained M4_GaussNNEns models (via PassportEngine), GDSC2 development
records, untouched CTRPv2 external validation records, and per-drug CV metrics without
modifying model weights, preprocessing, or datasets.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelrx.concordance.schemas import (
    DrugMechanismEvidence,
    ExperimentalDatasetSummary,
    ExperimentalEvidenceResult,
    FeatureCompatibilityReport,
    MeasurementStatus,
    RepresentativeCellPrediction,
    ValidatedMolecularProfile,
)
from sentinelrx.passport.builder import PassportEngine

AUC_EXPLANATION = (
    "In-vitro Area Under the dose-response Curve (AUC) ranges from 0.0 to 1.0: "
    "lower AUC (closer to 0.0) reflects stronger growth inhibition / higher preclinical sensitivity, "
    "whereas higher AUC (closer to 1.0) reflects weaker growth inhibition / preclinical resistance."
)

CRITICAL_PATIENT_BOUNDARY = (
    "CRITICAL: Cell-line viability AUC is a preclinical in-vitro assay metric in immortalized cancer cell lines, "
    "NOT a patient-specific clinical response prediction. Never apply a cell-line AUC prediction directly to "
    "claim how an individual patient will respond to treatment."
)


class ExperimentalEvidenceIntegrator:
    """Retrieves SentinelRX experimental datasets, CV metrics, and live read-only M4 predictions."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or Path(__file__).resolve().parents[3]

    def integrate(
        self,
        *,
        drug_evidence: DrugMechanismEvidence,
        profile: ValidatedMolecularProfile | None = None,
        representative_cell_line_id: str | None = None,
        actor: str = "concordance_module_d",
        role: str = "researcher",
        run_live_prediction: bool = True,
    ) -> ExperimentalEvidenceResult:
        """Assemble GDSC2, separate CTRPv2 external validation, M4 prediction, and feature-fit checks."""
        proc = self.root / "data" / "processed"
        warnings: list[str] = []

        matched_gdsc_id = drug_evidence.standardized_identifiers.get("gdsc_drug_id")
        target_ik = drug_evidence.inchikey
        dname_low = drug_evidence.drug_name.strip().lower()

        # Optional Model.csv name map for human-readable cell-line display
        cell_names = self._load_cell_names()

        # 1. GDSC2 experimental cohort evidence
        gdsc_summary = ExperimentalDatasetSummary(dataset_name="GDSC2_Lung", found=False)
        gdsc_path = proc / "gdsc2_lung_responses.parquet"
        gdsc_sub = pd.DataFrame()
        if gdsc_path.exists():
            gdf = pd.read_parquet(gdsc_path)
            if matched_gdsc_id:
                gdsc_sub = gdf[gdf["drug_id"].astype(str) == matched_gdsc_id]
            if gdsc_sub.empty and target_ik:
                gdsc_sub = gdf[gdf["inchikey"].astype(str) == target_ik]
            if gdsc_sub.empty:
                gdsc_sub = gdf[gdf["drug_name"].astype(str).str.lower() == dname_low]
            if not gdsc_sub.empty and not matched_gdsc_id:
                matched_gdsc_id = str(gdsc_sub["drug_id"].iloc[0])

        # Load per-drug M4_GaussNNEns CV reliability if present
        m4_metrics: dict[str, Any] = {}
        m4_path = self.root / "artifacts" / "phase5_reliability" / "gaussnn_per_drug_metrics.csv"
        if m4_path.exists() and matched_gdsc_id:
            m4_df = pd.read_csv(m4_path)
            hit = m4_df[m4_df["drug_id"].astype(str) == matched_gdsc_id]
            if not hit.empty:
                r = hit.iloc[0]
                m4_metrics = {
                    "model": "M4_GaussNNEns",
                    "n_samples": int(r["n_samples"]),
                    "cv_rmse": round(float(r["rmse"]), 5),
                    "baseline_drug_mean_rmse": round(float(r["baseline_rmse"]), 5) if pd.notna(r["baseline_rmse"]) else None,
                    "cv_r2": round(float(r["r2"]), 4) if pd.notna(r["r2"]) else None,
                    "cv_pearson": round(float(r["pearson"]), 4) if pd.notna(r["pearson"]) else None,
                    "cv_spearman": round(float(r["spearman"]), 4) if pd.notna(r["spearman"]) else None,
                    "beats_baseline_rmse": bool(r["beats_baseline_rmse"]),
                }

        if not gdsc_sub.empty:
            sorted_df = gdsc_sub.sort_values("auc", ascending=True)
            sens_rows = [
                {
                    "cell_line_id": str(r["cell_line_id"]),
                    "cell_line_name": cell_names.get(str(r["cell_line_id"]), str(r.get("cell_line_name") or r["cell_line_id"])),
                    "observed_auc": round(float(r["auc"]), 4),
                }
                for _, r in sorted_df.head(3).iterrows()
            ]
            res_rows = [
                {
                    "cell_line_id": str(r["cell_line_id"]),
                    "cell_line_name": cell_names.get(str(r["cell_line_id"]), str(r.get("cell_line_name") or r["cell_line_id"])),
                    "observed_auc": round(float(r["auc"]), 4),
                }
                for _, r in sorted_df.tail(3).iloc[::-1].iterrows()
            ]
            gdsc_summary = ExperimentalDatasetSummary(
                dataset_name="GDSC2_Lung",
                found=True,
                n_cell_line_pairs=int(len(gdsc_sub)),
                n_unique_cell_lines=int(gdsc_sub["cell_line_id"].nunique()),
                auc_mean=round(float(gdsc_sub["auc"].mean()), 4),
                auc_median=round(float(gdsc_sub["auc"].median()), 4),
                auc_min=round(float(gdsc_sub["auc"].min()), 4),
                auc_max=round(float(gdsc_sub["auc"].max()), 4),
                top_sensitive_cell_lines=sens_rows,
                top_resistant_cell_lines=res_rows,
                model_cv_metrics=m4_metrics,
            )

        # 2. Independent external CTRPv2 validation evidence (kept strictly separate!)
        ctrp_summary = ExperimentalDatasetSummary(dataset_name="CTRPv2_Lung_External", found=False)
        ctrp_path = proc / "ctrpv2_lung_external.parquet"
        if ctrp_path.exists():
            cdf = pd.read_parquet(ctrp_path)
            ctrp_sub = pd.DataFrame()
            if target_ik:
                ctrp_sub = cdf[cdf["inchikey"].astype(str) == target_ik]
            if ctrp_sub.empty and matched_gdsc_id:
                # Try drug_id match if shared registry
                ctrp_sub = cdf[cdf["drug_id"].astype(str) == matched_gdsc_id]
            if not ctrp_sub.empty:
                sorted_c = ctrp_sub.sort_values("auc", ascending=True)
                unseen_n = int(ctrp_sub[ctrp_sub["is_unseen_cell_line"].astype(bool)]["cell_line_id"].nunique()) if "is_unseen_cell_line" in ctrp_sub.columns else None
                ctrp_summary = ExperimentalDatasetSummary(
                    dataset_name="CTRPv2_Lung_External",
                    found=True,
                    n_cell_line_pairs=int(len(ctrp_sub)),
                    n_unique_cell_lines=int(ctrp_sub["cell_line_id"].nunique()),
                    n_unseen_cell_lines=unseen_n,
                    auc_mean=round(float(ctrp_sub["auc"].mean()), 4),
                    auc_median=round(float(ctrp_sub["auc"].median()), 4),
                    auc_min=round(float(ctrp_sub["auc"].min()), 4),
                    auc_max=round(float(ctrp_sub["auc"].max()), 4),
                    top_sensitive_cell_lines=[
                        {
                            "cell_line_id": str(r["cell_line_id"]),
                            "cell_line_name": cell_names.get(str(r["cell_line_id"]), str(r["cell_line_id"])),
                            "observed_auc": round(float(r["auc"]), 4),
                        }
                        for _, r in sorted_c.head(3).iterrows()
                    ],
                    top_resistant_cell_lines=[
                        {
                            "cell_line_id": str(r["cell_line_id"]),
                            "cell_line_name": cell_names.get(str(r["cell_line_id"]), str(r["cell_line_id"])),
                            "observed_auc": round(float(r["auc"]), 4),
                        }
                        for _, r in sorted_c.tail(3).iloc[::-1].iterrows()
                    ],
                )

        # 3. Feature compatibility & OOD check against trained M4_GaussNNEns bundle
        compat = self._check_feature_compatibility(profile=profile, drug_evidence=drug_evidence)

        # 4. Read-only trained M4_GaussNNEns prediction via PassportEngine
        rep_pred: RepresentativeCellPrediction | None = None
        if run_live_prediction and drug_evidence.canonical_smiles and drug_evidence.chemical_identity_status not in {"unsupported_drug", "smiles_mismatch"}:
            rep_pred, pred_warns = self._run_readonly_passport(
                drug_evidence=drug_evidence,
                matched_gdsc_id=matched_gdsc_id,
                gdsc_sub=gdsc_sub,
                cell_line_id=representative_cell_line_id,
                cell_names=cell_names,
                actor=actor,
                role=role,
            )
            warnings.extend(pred_warns)
        elif drug_evidence.chemical_identity_status in {"unsupported_drug", "smiles_mismatch"}:
            warnings.append(
                f"Skipped experimental model prediction because drug chemical identity status is '{drug_evidence.chemical_identity_status}'."
            )
        elif not drug_evidence.canonical_smiles:
            warnings.append("No verified canonical SMILES available for this drug; experimental model prediction could not be executed.")

        return ExperimentalEvidenceResult(
            drug_name=drug_evidence.drug_name,
            matched_gdsc_drug_id=matched_gdsc_id,
            gdsc2_evidence=gdsc_summary,
            ctrpv2_independent_validation=ctrp_summary,
            representative_prediction=rep_pred,
            feature_compatibility=compat,
            auc_interpretation=AUC_EXPLANATION,
            translational_boundary_statement=CRITICAL_PATIENT_BOUNDARY,
            warnings=warnings,
        )

    def _load_cell_names(self) -> dict[str, str]:
        out: dict[str, str] = {}
        model_csv = self.root / "data" / "raw" / "depmap" / "Model.csv"
        if model_csv.exists():
            mdf = pd.read_csv(model_csv, usecols=["ModelID", "CellLineName"], low_memory=False)
            for _, r in mdf.dropna(subset=["ModelID"]).iterrows():
                mid = str(r["ModelID"]).strip()
                cname = str(r["CellLineName"]).strip() if pd.notna(r["CellLineName"]) else mid
                out[mid] = cname or mid
        return out

    def _check_feature_compatibility(
        self,
        *,
        profile: ValidatedMolecularProfile | None,
        drug_evidence: DrugMechanismEvidence,
    ) -> FeatureCompatibilityReport:
        flags: list[str] = [
            "Patient NGS/clinical reports cannot be scored directly as DepMap cell lines without harmonized whole-transcriptome RNA-seq and complete mutation profiles."
        ]
        if drug_evidence.chemical_identity_status != "verified_in_registry":
            flags.append(f"Drug status '{drug_evidence.chemical_identity_status}' indicates chemical OOD / outside GDSC2 training cohort.")

        if profile is None:
            return FeatureCompatibilityReport(
                direct_patient_scoring_compatible=False,
                ood_and_compatibility_flags=flags,
            )

        expr_genes = {
            e.gene_symbol
            for e in profile.expression
            if e.gene_symbol and e.measurement_status == MeasurementStatus.DETECTED
        }
        mut_genes = {
            m.gene_symbol
            for m in profile.mutations
            if m.gene_symbol and m.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE}
        }

        rna_req = 512
        mut_req = 128
        rna_overlap = 0
        mut_overlap = 0
        model_pkl = self.root / "artifacts" / "phase5_reliability" / "models" / "M4_GaussNNEns.pkl"
        if model_pkl.exists():
            with model_pkl.open("rb") as f:
                bundle = pickle.load(f)
            ct = getattr(bundle["model"], "cell_transform_", None)
            if ct is not None:
                rna_cols = getattr(ct, "rna_cols_", [])
                mut_cols = getattr(ct, "mut_cols_", [])
                rna_req = len(rna_cols) or 512
                mut_req = len(mut_cols) or 128
                rna_names = {str(c).split(" (", 1)[0].strip().upper() for c in rna_cols}
                mut_names = {str(c).split(" (", 1)[0].strip().upper() for c in mut_cols}
                rna_overlap = len({g.upper() for g in expr_genes} & rna_names)
                mut_overlap = len({g.upper() for g in mut_genes} & mut_names)

        if rna_overlap < rna_req:
            flags.append(
                f"RNA feature gap: submitted {len(expr_genes)} genes (overlap {rna_overlap}/{rna_req} model RNA features)."
            )
        if mut_overlap < mut_req:
            flags.append(
                f"Mutation panel gap: submitted {len(mut_genes)} genes (overlap {mut_overlap}/{mut_req} model mutation features)."
            )

        return FeatureCompatibilityReport(
            direct_patient_scoring_compatible=False,
            submitted_expression_genes=len(expr_genes),
            submitted_mutation_genes=len(mut_genes),
            sentinelrx_required_rna_genes=rna_req,
            sentinelrx_required_mut_genes=mut_req,
            overlap_with_model_rna_features=rna_overlap,
            overlap_with_model_mut_features=mut_overlap,
            ood_and_compatibility_flags=flags,
        )

    def _run_readonly_passport(
        self,
        *,
        drug_evidence: DrugMechanismEvidence,
        matched_gdsc_id: str | None,
        gdsc_sub: pd.DataFrame,
        cell_line_id: str | None,
        cell_names: dict[str, str],
        actor: str,
        role: str,
    ) -> tuple[RepresentativeCellPrediction | None, list[str]]:
        warns: list[str] = []
        rna_path = self.root / "data" / "processed" / "lung_rna_expression.parquet"
        model_pkl = self.root / "artifacts" / "phase5_reliability" / "models" / "M4_GaussNNEns.pkl"
        if not rna_path.exists() or not model_pkl.exists():
            warns.append("Processed omics or M4_GaussNNEns artifact missing; live representative prediction unavailable.")
            return None, warns

        # Pick explicit cell line or median-AUC cell line from GDSC2 subset, else first cell in RNA matrix
        chosen_cid = cell_line_id
        if not chosen_cid and not gdsc_sub.empty:
            med_idx = (gdsc_sub["auc"] - gdsc_sub["auc"].median()).abs().idxmin()
            chosen_cid = str(gdsc_sub.loc[med_idx, "cell_line_id"])
        if not chosen_cid:
            rna_idx = pd.read_parquet(rna_path).index.astype(str).tolist()
            chosen_cid = "ACH-000012" if "ACH-000012" in rna_idx else rna_idx[0]

        did = matched_gdsc_id or f"EXT:{drug_evidence.drug_name.upper().replace(' ', '_')[:32]}"
        engine = PassportEngine(self.root)
        pep = engine.generate_passport(
            cell_line_id=chosen_cid,
            drug_id=did,
            smiles=str(drug_evidence.canonical_smiles),
            drug_name=drug_evidence.drug_name,
            actor=actor,
            role=role,
            allow_unregistered_novel_smiles=True,
        )
        d = pep.to_dict()
        pi = d.get("prediction_interval") or {}
        dom = d["domain_fit"]
        return (
            RepresentativeCellPrediction(
                cell_line_id=chosen_cid,
                cell_line_name=cell_names.get(chosen_cid, chosen_cid),
                drug_id=did,
                passport_id=d["passport_id"],
                abstained=bool(d["abstained"]),
                action=str(d["limitations_and_action"]["action"]),
                predicted_auc=d["prediction"]["predicted_value"],
                aleatoric_std=d["aleatoric_uncertainty"]["std"],
                epistemic_std=d["epistemic_uncertainty"]["std"],
                interval_90_low=pi.get("low"),
                interval_90_high=pi.get("high"),
                is_ood=bool(dom["is_ood"]),
                cell_ood_distance=dom["cell_ood_distance"],
                drug_max_tanimoto=dom["drug_max_tanimoto"],
                abstention_reasons=list(d["abstention_reasons"]),
            ),
            warns,
        )
