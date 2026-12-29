"""Prediction Evidence Passport (PEP) builder with fail-closed security and OOD abstention."""

from __future__ import annotations

import json
import pickle
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from sentinelrx.data.schema import DEPMAP_MODEL_RE
from sentinelrx.explainability.attributions import (
    explain_gaussnn_integrated_gradients,
)
from sentinelrx.explainability.pathways import aggregate_attributions_to_reactome
from sentinelrx.passport.schema import PredictionEvidencePassport
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.compound import canonicalize_smiles, verify_compound_identity
from sentinelrx.security.manifest import (
    IntegrityVerificationError,
    sha256_file,
    verify_manifest,
)
from sentinelrx.security.rbac import require_permission


def _get_git_commit(root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "unknown"


class PassportEngine:
    """Assembles inspectable Prediction Evidence Passports with mandatory abstention gates."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.cfg = yaml.safe_load(
            (root / "configs" / "phase7_pep.yaml").read_text(encoding="utf-8")
        )
        self.audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")

    def _load_trusted_registry(self) -> tuple[dict[str, tuple[str, str]], dict[str, set[str]], dict[str, str]]:
        reg = pd.read_parquet(self.root / "data" / "processed" / "compound_registry.parquet")
        by_id: dict[str, tuple[str, str]] = {}
        by_ik: dict[str, set[str]] = {}
        names: dict[str, str] = {}
        for _, row in reg.iterrows():
            did = str(row["drug_id"])
            names[did] = str(row["drug_name"])
            if bool(row["registry_verified"]) and pd.notna(row["canonical_smiles"]) and pd.notna(row["inchikey"]):
                canon = str(row["canonical_smiles"])
                ik = str(row["inchikey"])
                by_id[did] = (canon, ik)
                by_ik.setdefault(ik, set()).add(did)
        return by_id, by_ik, names

    def _load_stability_summary(self) -> dict[str, Any]:
        rep_path = self.root / "artifacts" / "phase6_explainability" / "explainability_report.json"
        if not rep_path.exists():
            return {"status": "not_computed"}
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        st = rep.get("stability", {})
        resp = st.get("gaussnn_5member_response_omics", {})
        unc = st.get("gaussnn_5member_uncertainty_omics", {})
        return {
            "method": "5-member GaussNNEns IntegratedGradients pairwise consistency",
            "response_spearman_mean": resp.get("spearman_mean"),
            "response_top_k_jaccard_mean": resp.get("top_k_jaccard_mean"),
            "response_stability_tier": resp.get("stability_tier"),
            "uncertainty_spearman_mean": unc.get("spearman_mean"),
            "uncertainty_top_k_jaccard_mean": unc.get("top_k_jaccard_mean"),
            "uncertainty_stability_tier": unc.get("stability_tier"),
        }

    def _build_abstained_passport(
        self,
        *,
        passport_id: str,
        timestamp_utc: str,
        cell_line_id: str,
        drug_id: str,
        drug_name: str,
        reasons: list[str],
        dataset_integrity_ok: bool,
        model_integrity_ok: bool,
        compound_status: str,
        compound_verified: bool,
        domain_fit: dict[str, Any],
        aleatoric: dict[str, Any],
        epistemic: dict[str, Any],
        artifact_sha256: str,
        code_commit: str,
        warnings: list[str],
    ) -> PredictionEvidencePassport:
        disc = self.cfg["disclaimers"]
        return PredictionEvidencePassport(
            schema_version=str(self.cfg["schema_version"]),
            passport_id=passport_id,
            timestamp_utc=timestamp_utc,
            abstained=True,
            abstention_reasons=reasons,
            prediction={
                "cell_line_id": cell_line_id,
                "compound_id": drug_id,
                "drug_name": drug_name,
                "endpoint": str(self.cfg["endpoint"]),
                "scale": str(self.cfg["scale"]),
                "direction": str(self.cfg["direction"]),
                "predicted_value": None,
                "timestamp_utc": timestamp_utc,
            },
            aleatoric_uncertainty=aleatoric,
            epistemic_uncertainty=epistemic,
            prediction_interval=None,
            domain_fit=domain_fit,
            explanation={
                "non_causal": True,
                "caveat": str(disc["non_causal"]),
                "response_method": "IntegratedGradients (withheld on abstention)",
                "response_top_features": [],
                "response_top_pathways": [],
                "uncertainty_method": "IntegratedGradients (withheld on abstention)",
                "uncertainty_top_features": [],
            },
            explanation_stability=self._load_stability_summary(),
            data_provenance={
                "dataset_release": "GDSC2 rel 8.4 + DepMap Public 26Q3 + Reactome current (2026-12-10)",
                "pilot_cohort": "lung",
                "sample_ids": {"cell_line_id": cell_line_id, "compound_id": drug_id},
                "feature_sources": ["RNA log2(TPM+1) top-512", "Damaging mutations top-128+burden", "Morgan FP 512"],
                "preprocessing_version": "phase1_lung_pilot_v1",
            },
            model_provenance={
                "model_name": "M4_GaussNNEns",
                "version": "5-member_ensemble_v1",
                "code_commit": code_commit,
                "artifact_sha256": artifact_sha256,
            },
            security_state={
                "compound_identity_status": compound_status,
                "compound_verified": compound_verified,
                "dataset_integrity_ok": dataset_integrity_ok,
                "model_integrity_ok": model_integrity_ok,
                "quarantine_status": "blocked" if not compound_verified or not dataset_integrity_ok else "clear",
                "warnings": warnings,
            },
            limitations_and_action={
                "action": "outside_validated_domain_abstain",
                "preclinical_disclaimer": str(disc["preclinical"]),
                "prior_art_note": str(disc["prior_art"]),
            },
        )

    def generate_passport(
        self,
        *,
        cell_line_id: str,
        drug_id: str,
        smiles: str | None,
        drug_name: str | None = None,
        actor: str = "sentinelrx_user",
        role: str = "researcher",
        allow_unregistered_novel_smiles: bool = True,
    ) -> PredictionEvidencePassport:
        """Verify security/integrity/domain fit and emit a complete PEP or explicit abstention."""
        require_permission(
            actor=actor,
            role=role,
            permission="predict:read",
            object_id=f"{cell_line_id}::{drug_id}",
            reason="Generate Prediction Evidence Passport",
            audit=self.audit,
        )

        passport_id = f"PEP-{uuid.uuid4().hex[:12].upper()}"
        ts = datetime.now(timezone.utc).isoformat()
        code_commit = _get_git_commit(self.root)
        disc = self.cfg["disclaimers"]

        processed_dir = self.root / "data" / "processed"
        p5_models_dir = self.root / "artifacts" / "phase5_reliability" / "models"
        model_pkl = p5_models_dir / "M4_GaussNNEns.pkl"
        artifact_sha = sha256_file(model_pkl) if model_pkl.exists() else "missing"

        # 1. Fail-closed data & model integrity checks
        dataset_ok = True
        model_ok = True
        reasons: list[str] = []
        warnings: list[str] = []

        try:
            verify_manifest(processed_dir, self.root / "data" / "manifests" / "processed_manifest.json")
        except IntegrityVerificationError as exc:
            dataset_ok = False
            reasons.append(f"DATASET_INTEGRITY_FAILED: {exc}")

        try:
            verify_manifest(
                p5_models_dir,
                self.root / "artifacts" / "phase5_reliability" / "models_manifest.json",
            )
        except IntegrityVerificationError as exc:
            model_ok = False
            reasons.append(f"MODEL_INTEGRITY_FAILED: {exc}")

        audit_ok, audit_msg = self.audit.verify_chain()
        if not audit_ok:
            dataset_ok = False
            reasons.append(f"AUDIT_CHAIN_FAILED: {audit_msg}")

        default_dom = {
            "cell_ood_distance": None,
            "cell_ood_threshold": None,
            "cell_ood": None,
            "drug_max_tanimoto": None,
            "drug_max_tanimoto_min": None,
            "drug_ood": None,
            "is_ood": True,
        }
        default_al = {"std": None, "method": "GaussNNEns Gaussian NLL", "calibration_status": "abstained"}
        default_ep = {"std": None, "method": "5-member ensemble variance", "caveats": "Withheld on abstention"}

        if not dataset_ok or not model_ok:
            self.audit.record(
                actor=actor,
                role=role,
                action="passport:abstain",
                object_id=passport_id,
                object_version="1.0",
                reason="; ".join(reasons),
                outcome="BLOCKED",
            )
            return self._build_abstained_passport(
                passport_id=passport_id,
                timestamp_utc=ts,
                cell_line_id=cell_line_id,
                drug_id=drug_id,
                drug_name=drug_name or drug_id,
                reasons=reasons,
                dataset_integrity_ok=dataset_ok,
                model_integrity_ok=model_ok,
                compound_status="NOT_EVALUATED_INTEGRITY_FAILURE",
                compound_verified=False,
                domain_fit=default_dom,
                aleatoric=default_al,
                epistemic=default_ep,
                artifact_sha256=artifact_sha,
                code_commit=code_commit,
                warnings=reasons,
            )

        # 2. Compound identity verification
        by_id, by_ik, reg_names = self._load_trusted_registry()
        resolved_name = drug_name or reg_names.get(drug_id, drug_id)
        comp_res = verify_compound_identity(
            drug_id=drug_id,
            submitted_smiles=smiles,
            trusted_by_id=by_id,
            trusted_by_inchikey=by_ik,
        )

        canon_smiles = comp_res.canonical_smiles
        comp_status = comp_res.status
        comp_verified = comp_res.passed

        if not comp_verified:
            # Allow novel external compounds ONLY if ID is genuinely unregistered (never a GDSC2 spoof or InChIKey collision)
            if (
                allow_unregistered_novel_smiles
                and comp_status == "UNKNOWN_DRUG_ID"
                and not drug_id.startswith("GDSC2:")
            ):
                c_smi, c_ik, c_err = canonicalize_smiles(smiles)
                if c_err is None and c_smi is not None:
                    canon_smiles = c_smi
                    comp_status = "UNREGISTERED_NOVEL_COMPOUND"
                    comp_verified = True
                    warnings.append("Compound not in GDSC2 training registry; subject to strict OOD check.")
                else:
                    reasons.append(f"COMPOUND_VALIDATION_FAILED: {c_err}")
            else:
                reasons.append(f"COMPOUND_IDENTITY_FAILED ({comp_status}): {comp_res.reason}")

        # 3. Schema & Cell-line omics completeness check
        rna_df = pd.read_parquet(processed_dir / "lung_rna_expression.parquet")
        mut_df = pd.read_parquet(processed_dir / "lung_mut_damaging.parquet")
        reactome_df = pd.read_parquet(processed_dir / "reactome_human_pathways.parquet")

        norm_cid = str(cell_line_id).strip()
        if not DEPMAP_MODEL_RE.match(norm_cid):
            reasons.append(f"INVALID_CELL_LINE_ID: '{norm_cid}' does not match DepMap ACH-XXXXXX.")
        elif norm_cid not in rna_df.index or norm_cid not in mut_df.index:
            reasons.append(f"MISSING_OMICS_MODALITY: Cell line '{norm_cid}' lacks complete Lung RNA/Mutation profile.")

        if reasons or canon_smiles is None:
            self.audit.record(
                actor=actor,
                role=role,
                action="passport:abstain",
                object_id=passport_id,
                object_version="1.0",
                reason="; ".join(reasons),
                outcome="BLOCKED",
            )
            return self._build_abstained_passport(
                passport_id=passport_id,
                timestamp_utc=ts,
                cell_line_id=norm_cid,
                drug_id=drug_id,
                drug_name=resolved_name,
                reasons=reasons,
                dataset_integrity_ok=dataset_ok,
                model_integrity_ok=model_ok,
                compound_status=comp_status,
                compound_verified=comp_verified,
                domain_fit=default_dom,
                aleatoric=default_al,
                epistemic=default_ep,
                artifact_sha256=artifact_sha,
                code_commit=code_commit,
                warnings=reasons + warnings,
            )

        # 4. Load verified model + OOD detector
        with model_pkl.open("rb") as handle:
            bundle = pickle.load(handle)
        gauss_model = bundle["model"]
        detector = bundle["ood_detector"]

        query_df = pd.DataFrame(
            [
                {
                    "cell_line_id": norm_cid,
                    "drug_id": drug_id,
                    "drug_name": resolved_name,
                    "canonical_smiles": canon_smiles,
                }
            ]
        )

        ood_df = detector.score_pairs(query_df, gauss_model.cell_transform_, rna_df, mut_df)
        ood_row = ood_df.iloc[0]
        is_ood = bool(ood_row["is_ood"])
        domain_fit = {
            "cell_ood_distance": round(float(ood_row["cell_ood_distance"]), 4),
            "cell_ood_threshold": round(float(ood_row["cell_ood_threshold"]), 4),
            "cell_ood": bool(ood_row["cell_ood"]),
            "drug_max_tanimoto": round(float(ood_row["drug_max_tanimoto"]), 4),
            "drug_max_tanimoto_min": float(detector.drug_max_tanimoto_min),
            "drug_ood": bool(ood_row["drug_ood"]),
            "is_ood": is_ood,
        }

        u_out = gauss_model.predict_with_uncertainty(query_df, rna_df, mut_df)
        pred_val = float(u_out.mean[0])
        al_std = float(u_out.aleatoric_std[0])
        ep_std = float(u_out.epistemic_std[0])
        cal_std = float(u_out.calibrated_std[0])

        if is_ood:
            ood_reasons = []
            if domain_fit["cell_ood"]:
                ood_reasons.append(
                    f"OUTSIDE_VALIDATED_CELL_DOMAIN (distance={domain_fit['cell_ood_distance']} > {domain_fit['cell_ood_threshold']})"
                )
            if domain_fit["drug_ood"]:
                ood_reasons.append(
                    f"OUTSIDE_VALIDATED_DRUG_DOMAIN (max_tanimoto={domain_fit['drug_max_tanimoto']} < {domain_fit['drug_max_tanimoto_min']})"
                )
            self.audit.record(
                actor=actor,
                role=role,
                action="passport:abstain",
                object_id=passport_id,
                object_version="1.0",
                reason="; ".join(ood_reasons),
                outcome="ABSTAINED",
            )
            return self._build_abstained_passport(
                passport_id=passport_id,
                timestamp_utc=ts,
                cell_line_id=norm_cid,
                drug_id=drug_id,
                drug_name=resolved_name,
                reasons=ood_reasons,
                dataset_integrity_ok=dataset_ok,
                model_integrity_ok=model_ok,
                compound_status=comp_status,
                compound_verified=comp_verified,
                domain_fit=domain_fit,
                aleatoric={
                    "std": round(al_std, 5),
                    "method": "GaussNNEns Gaussian NLL",
                    "calibration_status": "uncalibrated_outside_domain",
                },
                epistemic={
                    "std": round(ep_std, 5),
                    "method": "5-member ensemble variance",
                    "caveats": "Ensemble spread alone does not reliably detect OOD scaffolds; abstaining per DomainFitDetector.",
                },
                artifact_sha256=artifact_sha,
                code_commit=code_commit,
                warnings=ood_reasons + warnings,
            )

        # 5. In-domain: compute separate response vs uncertainty IG + Reactome pathways
        ig_steps = int(self.cfg["ig_steps"])
        top_k_f = int(self.cfg["top_k_features"])
        top_k_p = int(self.cfg["top_k_pathways"])

        ig_resp = explain_gaussnn_integrated_gradients(
            gauss_model, query_df, rna_df, mut_df, target="response", n_steps=ig_steps
        )
        ig_unc = explain_gaussnn_integrated_gradients(
            gauss_model, query_df, rna_df, mut_df, target="uncertainty", n_steps=ig_steps
        )

        def _top_bio(attr_res: Any) -> list[dict[str, Any]]:
            vec = attr_res.attributions[0]
            idxs = [i for i, n in enumerate(attr_res.feature_names) if n.startswith(("RNA::", "MUT::"))]
            idxs.sort(key=lambda i: abs(float(vec[i])), reverse=True)
            return [
                {"feature": attr_res.feature_names[i], "attribution": round(float(vec[i]), 6)}
                for i in idxs[:top_k_f]
            ]

        resp_pw_df = aggregate_attributions_to_reactome(
            ig_resp, reactome_df, top_k=top_k_p
        )
        resp_pw = (
            resp_pw_df[["pathway_id", "pathway_name", "n_mapped_genes", "mean_gene_abs_attr", "top_associated_genes"]]
            .to_dict("records")
            if not resp_pw_df.empty
            else []
        )

        high_unc_thresh = float(self.cfg["high_uncertainty_calibrated_std_threshold"])
        if cal_std > high_unc_thresh:
            action = "use_caution"
            warnings.append(
                f"High predictive uncertainty (calibrated_std={cal_std:.4f} > {high_unc_thresh}); interpret interval cautiously."
            )
        else:
            action = "supported_within_tested_domain"

        self.audit.record(
            actor=actor,
            role=role,
            action="passport:issue",
            object_id=passport_id,
            object_version="1.0",
            reason=f"Issued PEP with action={action}",
            outcome="ALLOWED",
            details={"cell_line_id": norm_cid, "drug_id": drug_id, "predicted_auc": round(pred_val, 5)},
        )

        return PredictionEvidencePassport(
            schema_version=str(self.cfg["schema_version"]),
            passport_id=passport_id,
            timestamp_utc=ts,
            abstained=False,
            abstention_reasons=[],
            prediction={
                "cell_line_id": norm_cid,
                "compound_id": drug_id,
                "drug_name": resolved_name,
                "canonical_smiles": canon_smiles,
                "endpoint": str(self.cfg["endpoint"]),
                "scale": str(self.cfg["scale"]),
                "direction": str(self.cfg["direction"]),
                "predicted_value": round(pred_val, 5),
                "timestamp_utc": ts,
            },
            aleatoric_uncertainty={
                "std": round(al_std, 5),
                "method": "GaussNNEns Gaussian NLL",
                "calibration_status": "calibrated_in_domain",
            },
            epistemic_uncertainty={
                "std": round(ep_std, 5),
                "method": "5-member ensemble variance",
                "caveats": "Ensemble spread paired with separate DomainFitDetector OOD checks.",
            },
            prediction_interval={
                "nominal_coverage": float(self.cfg["nominal_coverage"]),
                "calibrated_std": round(cal_std, 5),
                "low": round(float(u_out.interval_low_90[0]), 5),
                "high": round(float(u_out.interval_high_90[0]), 5),
                "calibration_source": "Inner-validation residual q90 scaling",
            },
            domain_fit=domain_fit,
            explanation={
                "non_causal": True,
                "caveat": str(disc["non_causal"]),
                "response_method": ig_resp.method,
                "response_top_features": _top_bio(ig_resp),
                "response_top_pathways": resp_pw,
                "uncertainty_method": ig_unc.method,
                "uncertainty_top_features": _top_bio(ig_unc),
            },
            explanation_stability=self._load_stability_summary(),
            data_provenance={
                "dataset_release": "GDSC2 rel 8.4 + DepMap Public 26Q3 + Reactome current (2026-12-10)",
                "pilot_cohort": "lung",
                "sample_ids": {"cell_line_id": norm_cid, "compound_id": drug_id},
                "feature_sources": ["RNA log2(TPM+1) top-512", "Damaging mutations top-128+burden", "Morgan FP 512"],
                "preprocessing_version": "phase1_lung_pilot_v1",
            },
            model_provenance={
                "model_name": "M4_GaussNNEns",
                "version": "5-member_ensemble_v1",
                "calibration_scale": round(float(gauss_model.calibration_scale_), 4),
                "code_commit": code_commit,
                "artifact_sha256": artifact_sha,
            },
            security_state={
                "compound_identity_status": comp_status,
                "compound_verified": comp_verified,
                "dataset_integrity_ok": dataset_ok,
                "model_integrity_ok": model_ok,
                "quarantine_status": "clear",
                "warnings": warnings,
            },
            limitations_and_action={
                "action": action,
                "preclinical_disclaimer": str(disc["preclinical"]),
                "prior_art_note": str(disc["prior_art"]),
            },
        )
