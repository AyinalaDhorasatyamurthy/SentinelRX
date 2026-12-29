"""Stage 5 Module F: Structured Research Report Generation (JSON & Markdown)."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

from sentinelrx.concordance.schemas import (
    ConcordanceAnalysisResult,
    ConcordanceResearchReport,
    DrugMechanismEvidence,
    ExperimentalEvidenceResult,
    PathwayMechanismAnalysis,
    ValidatedMolecularProfile,
)

PROMINENT_NON_CLINICAL_STATEMENT = (
    "This report is intended for research and informational purposes. It does not establish "
    "individual patient drug efficacy, replace clinical interpretation, or provide treatment "
    "recommendations. Treatment decisions remain with the treating oncology team."
)


class ConcordanceReportBuilder:
    """Assembles the 11-section Drug Evidence Concordance & Translational Gap Report."""

    def build(
        self,
        *,
        profile: ValidatedMolecularProfile,
        drug_evidence: DrugMechanismEvidence,
        pathway_analysis: PathwayMechanismAnalysis,
        experimental: ExperimentalEvidenceResult,
        concordance: ConcordanceAnalysisResult,
    ) -> ConcordanceResearchReport:
        """Compile all Module A-E outputs into an inspectable 11-section research report."""
        now_iso = datetime.now(timezone.utc).isoformat()
        digest = (
            hashlib.sha256(f"{profile.profile_id}:{drug_evidence.drug_name}:{now_iso}".encode("utf-8"))
            .hexdigest()[:12]
            .upper()
        )
        run_id = f"CONC-{digest}"

        available_molecular = {
            "sample_id": profile.sample_id,
            "mutations": [m.model_dump(mode="json") for m in profile.mutations],
            "expression": [e.model_dump(mode="json") for e in profile.expression],
            "copy_number": [c.model_dump(mode="json") for c in profile.copy_number],
            "biomarkers": [b.model_dump(mode="json") for b in profile.biomarkers],
            "confirmed_negatives": profile.confirmed_negatives,
            "completeness_summary": profile.completeness_summary,
        }

        specified_drug = {
            "prescribed_drug_name": drug_evidence.drug_name,
            "submitted_identifier": profile.prescribed_drug.drug_identifier,
            "standardized_identifiers": drug_evidence.standardized_identifiers,
            "chemical_identity_status": drug_evidence.chemical_identity_status,
            "canonical_smiles": drug_evidence.canonical_smiles,
            "inchikey": drug_evidence.inchikey,
            "target_or_mechanism": drug_evidence.target_or_mechanism,
        }

        limitations = [
            *concordance.translational_gaps,
            *concordance.data_quality_limitations,
            *concordance.uncertainty_assessment,
        ]

        return ConcordanceResearchReport(
            run_id=run_id,
            generated_at_utc=now_iso,
            prominent_notice=PROMINENT_NON_CLINICAL_STATEMENT,
            prediction_scope_label="Experimental / Preclinical Cell-Line Research Only (Not Individual Patient Efficacy)",
            submitted_cancer_information=profile.cancer,
            specified_prescribed_drug=specified_drug,
            available_molecular_findings=available_molecular,
            drug_target_evidence=drug_evidence,
            relevant_biological_pathways=pathway_analysis,
            experimental_sentinelrx_findings=experimental,
            concordance_summary=concordance,
            supporting_evidence=concordance.supporting_evidence,
            conflicting_evidence=concordance.conflicting_evidence,
            missing_information=concordance.missing_evidence,
            translational_limitations=limitations,
            evidence_sources_and_references=drug_evidence.citations,
        )


def render_concordance_markdown(report: ConcordanceResearchReport | dict[str, Any]) -> str:
    """Render a Module F report into a clean human-readable 11-section Markdown document."""
    d = report.model_dump(mode="json") if isinstance(report, ConcordanceResearchReport) else report
    cancer = d["submitted_cancer_information"]
    drug = d["specified_prescribed_drug"]
    mol = d["available_molecular_findings"]
    de = d["drug_target_evidence"]
    pw = d["relevant_biological_pathways"]
    exp = d["experimental_sentinelrx_findings"]
    conc = d["concordance_summary"]

    lines = [
        f"# SentinelRX Drug Evidence Concordance & Translational Gap Report (`{d['run_id']}`)",
        "",
        f"> **NOTICE:** {d['prominent_notice']}",
        "",
        f"- **Generated (UTC):** `{d['generated_at_utc']}` | **Scope:** `{d['prediction_scope_label']}`",
        f"- **Concordance Status:** `{conc['evidence_sufficiency_status']}` — {conc['sufficiency_explanation']}",
        "",
        "## 1. Submitted Cancer Information",
        f"- **Sample ID:** `{mol['sample_id']}`",
        f"- **Cancer Type:** `{cancer.get('cancer_type') or 'Not provided'}`",
        f"- **Cancer Subtype:** `{cancer.get('cancer_subtype') or 'Not provided'}`",
        f"- **Cancer Stage:** `{cancer.get('cancer_stage') or 'Not provided'}`",
        "",
        "## 2. Specified Prescribed Drug",
        f"- **Drug Name:** `{drug['prescribed_drug_name']}`",
        f"- **Chemical Identity Status:** `{drug['chemical_identity_status']}` | **InChIKey:** `{drug.get('inchikey') or 'Not resolved'}`",
        f"- **Mechanism:** {drug.get('target_or_mechanism') or 'Not annotated'}",
        "",
        "## 3. Available Molecular Findings",
        f"- **Mutations ({len(mol['mutations'])}):** "
        + (
            "; ".join(
                f"{m.get('gene_symbol') or m.get('raw_gene_symbol')} {m.get('protein_change') or m.get('raw_variant') or ''} [{m['measurement_status']}]"
                for m in mol["mutations"]
            )
            or "None submitted"
        ),
        f"- **Expression ({len(mol['expression'])}):** "
        + (
            "; ".join(
                f"{e.get('gene_symbol') or e.get('raw_gene_symbol')}={e.get('value')} ({e['measurement_status']})"
                for e in mol["expression"]
            )
            or "None submitted"
        ),
        f"- **Copy Number ({len(mol['copy_number'])}):** "
        + (
            "; ".join(
                f"{c.get('gene_symbol') or c.get('raw_gene_symbol')}={c.get('alteration')} ({c['measurement_status']})"
                for c in mol["copy_number"]
            )
            or "None submitted"
        ),
        f"- **Confirmed Negatives:** `{len(mol['confirmed_negatives'])}` item(s)",
        "",
        "## 4. Drug-Target Evidence",
        f"- **Targets:** {', '.join(t['gene_symbol'] for t in de.get('targets', [])) or 'None resolved'}",
        f"- **Evidence Availability:** `{de['evidence_availability']}`",
        "",
        "## 5. Relevant Biological Pathways (Reactome — Associative Only)",
        f"- **Caveat:** {pw['causation_and_activation_caveat']}",
        f"- **Mechanism-Associated Pathways ({len(pw.get('mechanism_associated_pathways', []))}):** "
        + (", ".join(f"{p['pathway_id']} {p['pathway_name']}" for p in pw.get("mechanism_associated_pathways", [])[:5]) or "None"),
        f"- **Potential Resistance Bypass Pathways ({len(pw.get('potential_resistance_pathways', []))}):** "
        + (", ".join(f"{p['pathway_id']} {p['pathway_name']}" for p in pw.get("potential_resistance_pathways", [])[:5]) or "None"),
        "",
        "## 6. Experimental / Preclinical SentinelRX Findings",
        f"- **AUC Explanation:** {exp['auc_interpretation']}",
        f"- **GDSC2 Experimental Cohort:** `found={exp['gdsc2_evidence']['found']}`, `n_lines={exp['gdsc2_evidence']['n_unique_cell_lines']}`, `median_auc={exp['gdsc2_evidence'].get('auc_median')}`",
        f"- **Independent CTRPv2 Validation:** `found={exp['ctrpv2_independent_validation']['found']}`, `n_lines={exp['ctrpv2_independent_validation']['n_unique_cell_lines']}`, `median_auc={exp['ctrpv2_independent_validation'].get('auc_median')}`",
        f"- **Translational Boundary:** {exp['translational_boundary_statement']}",
    ]

    rep_pred = exp.get("representative_prediction")
    if rep_pred:
        lines.append(
            f"- **Experimental / Preclinical Cell-Line Prediction (`M4_GaussNNEns`):** Cell `{rep_pred['cell_line_name']} ({rep_pred['cell_line_id']})` → `AUC={rep_pred['predicted_auc']}`, `abstained={rep_pred['abstained']}`, `is_ood={rep_pred['is_ood']}` (preclinical cell-line model only)"
        )

    for sec_num, title, key in (
        (7, "Supporting Evidence", "supporting_evidence"),
        (8, "Conflicting Evidence", "conflicting_evidence"),
        (9, "Missing Information", "missing_information"),
        (10, "Translational Limitations", "translational_limitations"),
    ):
        lines.extend(["", f"## {sec_num}. {title}"])
        items = d.get(key, [])
        if not items:
            lines.append("- None recorded")
        else:
            for item in items:
                lines.append(f"- **[{item['source_module']}] {item['title']}:** {item['detail']}")

    lines.extend(["", "## 11. Evidence Sources and References"])
    refs = d.get("evidence_sources_and_references", [])
    if not refs:
        lines.append("- No external or curated references matched locally.")
    else:
        for r in refs:
            lines.append(
                f"- **{r['source']}** (`{r.get('source_id') or 'n/a'}`, `{r['evidence_tier']}`, updated `{r['publication_or_update_date']}`): {r['summary']}"
            )

    return "\n".join(lines)
