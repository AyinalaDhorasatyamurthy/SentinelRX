"""Stage 4 Module E: Multi-Source Evidence Concordance & Translational Gap Analyzer.

Compares Module A (molecular profile), Module B (drug mechanism & biomarkers),
Module C (Reactome pathways), and Module D (GDSC2 experimental & CTRPv2 external validation)
without inventing arbitrary numerical clinical confidence scores.
"""

from __future__ import annotations

from sentinelrx.concordance.schemas import (
    ConcordanceAnalysisResult,
    ConcordanceItem,
    DrugMechanismEvidence,
    ExperimentalEvidenceResult,
    MeasurementStatus,
    PathwayMechanismAnalysis,
    ValidatedMolecularProfile,
)


class EvidenceConcordanceAnalyzer:
    """Identifies supporting, conflicting, missing, and translational-gap evidence cleanly."""

    def analyze(
        self,
        *,
        profile: ValidatedMolecularProfile,
        drug_evidence: DrugMechanismEvidence,
        pathway_analysis: PathwayMechanismAnalysis,
        experimental: ExperimentalEvidenceResult,
    ) -> ConcordanceAnalysisResult:
        """Synthesize structured cross-module concordance without arbitrary confidence scores."""
        supporting: list[ConcordanceItem] = []
        conflicting: list[ConcordanceItem] = []
        missing: list[ConcordanceItem] = []
        gaps: list[ConcordanceItem] = []
        quality: list[ConcordanceItem] = []
        uncertainty: list[ConcordanceItem] = []

        # 1. Inspect Module A data quality & missing domains
        for miss in profile.missing_measurements:
            missing.append(
                ConcordanceItem(
                    category="missing",
                    source_module="Module A",
                    title=f"Missing measurement: {miss}",
                    detail="Reported as absent/untested; never imputed or treated as negative.",
                )
            )

        for iss in profile.unsupported_or_ambiguous_inputs:
            target_bucket = conflicting if iss.code == "CONFLICTING_DUPLICATE_MEASUREMENT" else quality
            target_bucket.append(
                ConcordanceItem(
                    category="conflicting" if target_bucket is conflicting else "data_quality",
                    source_module="Module A",
                    title=f"{iss.code} ({iss.field_path})",
                    detail=iss.message,
                )
            )

        # 2. Compare Module B clinical/preclinical biomarker matches
        if drug_evidence.chemical_identity_status in {"unsupported_drug", "smiles_mismatch", "ambiguous_identity"}:
            target_list = conflicting if drug_evidence.chemical_identity_status == "smiles_mismatch" else missing
            target_list.append(
                ConcordanceItem(
                    category="conflicting" if target_list is conflicting else "missing",
                    source_module="Module B",
                    title=f"Drug identity status: {drug_evidence.chemical_identity_status}",
                    detail="; ".join(drug_evidence.warnings) or f"Could not verify reliable evidence for '{drug_evidence.drug_name}'.",
                )
            )

        if drug_evidence.evidence_availability == "no_curated_biomarker_evidence":
            missing.append(
                ConcordanceItem(
                    category="missing",
                    source_module="Module B",
                    title=f"No curated biomarker sensitivity/resistance rules for {drug_evidence.drug_name}",
                    detail="Targets/mechanism retrieved from catalog without clinical biomarker pairings; do not extrapolate mechanism to response.",
                )
            )

        for m in drug_evidence.matched_patient_alterations:
            assoc = m["association"]
            tier = m["evidence_tier"]
            if assoc == "sensitivity_associated":
                supporting.append(
                    ConcordanceItem(
                        category="supporting",
                        source_module="Module B",
                        title=f"Sensitivity biomarker match: {m['gene_symbol']} ({m['patient_finding']})",
                        detail=f"Matches curated {tier.replace('_', ' ')} association '{m['matched_curated_alteration']}' for {drug_evidence.drug_name}.",
                        evidence_tier=tier,
                    )
                )
            elif assoc == "resistance_associated":
                conflicting.append(
                    ConcordanceItem(
                        category="conflicting",
                        source_module="Module B",
                        title=f"Resistance biomarker match: {m['gene_symbol']} ({m['patient_finding']})",
                        detail=f"Matches curated {tier.replace('_', ' ')} resistance association '{m['matched_curated_alteration']}' for {drug_evidence.drug_name}.",
                        evidence_tier=tier,
                    )
                )

        # Explicitly note confirmed negative test results against expected drug sensitivity targets
        sens_target_genes = {b.gene_symbol for b in drug_evidence.sensitivity_biomarkers}
        for cn in profile.confirmed_negatives:
            if cn.get("gene") in sens_target_genes:
                conflicting.append(
                    ConcordanceItem(
                        category="conflicting",
                        source_module="Cross-Module",
                        title=f"Confirmed negative for target biomarker {cn['gene']}",
                        detail=f"{cn['gene']} tested '{cn['finding']}' in sample, whereas {drug_evidence.drug_name} sensitivity evidence relies on alterations in {cn['gene']}.",
                        evidence_tier="established_clinical_evidence",
                    )
                )

        # 3. Module C Reactome pathway overlap vs bypass resistance
        if pathway_analysis.mechanism_associated_pathways:
            top_m = pathway_analysis.mechanism_associated_pathways[0]
            if top_m.patient_genes and top_m.drug_target_genes:
                supporting.append(
                    ConcordanceItem(
                        category="supporting",
                        source_module="Module C",
                        title=f"Reactome target-patient co-membership: {top_m.pathway_name} ({top_m.pathway_id})",
                        detail=f"Patient gene(s) {top_m.patient_genes} and target(s) {top_m.drug_target_genes} share Reactome pathway membership (associative only, non-causal).",
                    )
                )
        for rp in pathway_analysis.potential_resistance_pathways[:2]:
            if any(g not in (rp.drug_target_genes or []) for g in rp.patient_genes):
                conflicting.append(
                    ConcordanceItem(
                        category="conflicting",
                        source_module="Module C",
                        title=f"Potential resistance bypass pathway context: {rp.pathway_name} ({rp.pathway_id})",
                        detail=rp.biological_relationship + " " + rp.caveat,
                    )
                )

        # 4. Module D GDSC2 + separate CTRPv2 experimental evidence & uncertainty
        gdsc = experimental.gdsc2_evidence
        ctrp = experimental.ctrpv2_independent_validation
        if gdsc.found:
            cv_m = gdsc.model_cv_metrics
            if cv_m and cv_m.get("beats_baseline_rmse") is True and (cv_m.get("cv_pearson") or 0) > 0:
                supporting.append(
                    ConcordanceItem(
                        category="supporting",
                        source_module="Module D",
                        title=f"GDSC2 experimental signal verified ({gdsc.n_unique_cell_lines} lung lines, median AUC {gdsc.auc_median})",
                        detail=(
                            f"M4_GaussNNEns CV Pearson={cv_m.get('cv_pearson')}, RMSE={cv_m.get('cv_rmse')} "
                            f"(beats drug-mean baseline {cv_m.get('baseline_drug_mean_rmse')}). "
                            "Preclinical cell-line finding only."
                        ),
                        evidence_tier="preclinical_research_finding",
                    )
                )
            elif cv_m and cv_m.get("beats_baseline_rmse") is False:
                conflicting.append(
                    ConcordanceItem(
                        category="conflicting",
                        source_module="Module D",
                        title="SentinelRX model did not beat drug-mean RMSE on this compound",
                        detail=(
                            f"M4_GaussNNEns CV RMSE={cv_m.get('cv_rmse')} vs drug-mean {cv_m.get('baseline_drug_mean_rmse')} "
                            f"(Pearson={cv_m.get('cv_pearson')}); cell-line genomic signal for this compound is weak."
                        ),
                        evidence_tier="preclinical_research_finding",
                    )
                )
            else:
                supporting.append(
                    ConcordanceItem(
                        category="supporting",
                        source_module="Module D",
                        title=f"GDSC2 experimental lung screen data available ({gdsc.n_unique_cell_lines} lines)",
                        detail=f"Observed GDSC2 AUC range [{gdsc.auc_min}, {gdsc.auc_max}], median {gdsc.auc_median} (preclinical).",
                        evidence_tier="preclinical_research_finding",
                    )
                )
        else:
            missing.append(
                ConcordanceItem(
                    category="missing",
                    source_module="Module D",
                    title="No GDSC2 lung screening observations for this drug",
                    detail="Drug was absent from the verified GDSC2 lung cohort.",
                )
            )

        if ctrp.found:
            supporting.append(
                ConcordanceItem(
                    category="supporting",
                    source_module="Module D",
                    title=f"Independent CTRPv2 external cohort available ({ctrp.n_unique_cell_lines} lines; {ctrp.n_unseen_cell_lines} unseen)",
                    detail=f"Separate external CTRPv2 observed AUC median={ctrp.auc_median} (range [{ctrp.auc_min}, {ctrp.auc_max}]).",
                    evidence_tier="preclinical_research_finding",
                )
            )
        else:
            missing.append(
                ConcordanceItem(
                    category="missing",
                    source_module="Module D",
                    title="No independent CTRPv2 overlap found",
                    detail="External cross-dataset cell-line reproducibility could not be checked for this drug.",
                )
            )

        if experimental.representative_prediction is not None:
            rp = experimental.representative_prediction
            uncertainty.append(
                ConcordanceItem(
                    category="uncertainty",
                    source_module="Module D",
                    title=f"Representative cell-line PEP ({rp.passport_id} on {rp.cell_line_name})",
                    detail=(
                        f"Action={rp.action}, abstained={rp.abstained}, predicted_auc={rp.predicted_auc}, "
                        f"aleatoric_std={rp.aleatoric_std}, epistemic_std={rp.epistemic_std}, is_ood={rp.is_ood}."
                    ),
                )
            )
            if rp.is_ood or rp.abstained:
                uncertainty.append(
                    ConcordanceItem(
                        category="uncertainty",
                        source_module="Module D",
                        title="Out-of-distribution / abstained experimental prediction",
                        detail="; ".join(rp.abstention_reasons) or "Representative query fell outside validated PCA/Tanimoto domain.",
                    )
                )

        # 5. Mandatory Preclinical-to-Patient Translational Gaps
        gaps.append(
            ConcordanceItem(
                category="translational_gap",
                source_module="Cross-Module",
                title="In-vitro cancer cell line vs. individual patient tumor gap",
                detail=(
                    "GDSC2, CTRPv2, and DepMap measure short-term 2D viability AUC in immortalized cell lines, omitting "
                    "tumor microenvironment, immune response, pharmacokinetics, organ toxicity, and prior therapy history."
                ),
            )
        )
        for compat_flag in experimental.feature_compatibility.ood_and_compatibility_flags:
            gaps.append(
                ConcordanceItem(
                    category="translational_gap",
                    source_module="Module D",
                    title="Molecular feature space compatibility gap",
                    detail=compat_flag,
                )
            )

        # 6. Determine explicit categorical sufficiency status (NEVER arbitrary clinical scores!)
        n_detected = sum(
            1
            for rec in [*profile.mutations, *profile.expression, *profile.copy_number]
            if rec.measurement_status == MeasurementStatus.DETECTED
        )
        has_usable_bio = n_detected > 0 or bool(profile.confirmed_negatives)
        drug_broken = drug_evidence.chemical_identity_status in {"unsupported_drug", "smiles_mismatch"}

        if drug_broken or not has_usable_bio or (not supporting and not conflicting):
            status_val = "insufficient_for_concordance"
            expl = (
                "Available evidence cannot support a meaningful concordance comparison: "
                "either the prescribed drug is unsupported/unverified, or no usable validated molecular measurements were present."
            )
        elif conflicting:
            status_val = "conflicting_evidence_identified"
            expl = (
                f"Identified {len(conflicting)} conflicting/resistance signal(s) alongside {len(supporting)} supporting signal(s) "
                "and explicit preclinical-to-patient translational gaps."
            )
        elif missing or any("preclinical" in (s.evidence_tier or "") for s in supporting):
            status_val = "partial_support_with_gaps"
            expl = (
                f"Identified {len(supporting)} supporting signal(s) with no clinical resistance flags detected, "
                f"tempered by {len(missing)} missing evidence item(s) and translational limitations."
            )
        else:
            status_val = "mechanistic_and_experimental_concordance"
            expl = (
                "Molecular target biomarkers, Reactome context, and experimental SentinelRX findings align consistently; "
                "still constrained to preclinical-to-patient interpretation limits."
            )

        return ConcordanceAnalysisResult(
            evidence_sufficiency_status=status_val,
            sufficiency_explanation=expl,
            supporting_evidence=supporting,
            conflicting_evidence=conflicting,
            missing_evidence=missing,
            translational_gaps=gaps,
            data_quality_limitations=quality,
            uncertainty_assessment=uncertainty,
        )
