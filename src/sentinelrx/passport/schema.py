"""Prediction Evidence Passport (PEP) schema and human-readable Markdown renderer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PredictionEvidencePassport:
    """Complete inspectable evidence record for one cell-line x compound query."""

    schema_version: str
    passport_id: str
    timestamp_utc: str
    abstained: bool
    abstention_reasons: list[str]
    prediction: dict[str, Any]
    aleatoric_uncertainty: dict[str, Any]
    epistemic_uncertainty: dict[str, Any]
    prediction_interval: dict[str, Any] | None
    domain_fit: dict[str, Any]
    explanation: dict[str, Any]
    explanation_stability: dict[str, Any]
    data_provenance: dict[str, Any]
    model_provenance: dict[str, Any]
    security_state: dict[str, Any]
    limitations_and_action: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def render_passport_markdown(pep: PredictionEvidencePassport | dict[str, Any]) -> str:
    """Render a Prediction Evidence Passport into a human-readable Markdown card."""
    d = pep.to_dict() if isinstance(pep, PredictionEvidencePassport) else pep
    pred = d["prediction"]
    al = d["aleatoric_uncertainty"]
    ep = d["epistemic_uncertainty"]
    pi = d["prediction_interval"]
    dom = d["domain_fit"]
    exp = d["explanation"]
    stab = d["explanation_stability"]
    dp = d["data_provenance"]
    mp = d["model_provenance"]
    sec = d["security_state"]
    lim = d["limitations_and_action"]

    val_str = f"`{pred['predicted_value']:.4f}`" if pred["predicted_value"] is not None else "`ABSTAINED (null)`"
    pi_str = (
        f"`[{pi['low']:.4f}, {pi['high']:.4f}]` (nominal `{pi['nominal_coverage']:.0%}`, calibrated std `{pi['calibrated_std']:.4f}`)"
        if pi is not None
        else "`Withheld (outside calibrated/validated domain or abstained)`"
    )

    lines = [
        f"# SentinelRX Prediction Evidence Passport (`{d['passport_id']}`)",
        "",
        f"- **Timestamp (UTC):** `{d['timestamp_utc']}` | **Schema:** `{d['schema_version']}`",
        f"- **Action:** **`{lim['action']}`** | **Abstained:** `{d['abstained']}`",
    ]
    if d["abstention_reasons"]:
        lines.append(f"- **Abstention Reasons:** `{'; '.join(d['abstention_reasons'])}`")

    lines.extend(
        [
            "",
            "## 1. Prediction & Uncertainty",
            f"- **Query:** Cell Line `{pred['cell_line_id']}` × Compound `{pred['compound_id']}` ({pred.get('drug_name', 'unknown')})",
            f"- **Endpoint:** `{pred['endpoint']}` ({pred['scale']}, `{pred['direction']}`) → **Predicted Value:** {val_str}",
            f"- **Aleatoric Uncertainty:** `std = {al['std']}` (`{al['method']}`, status: `{al['calibration_status']}`)",
            f"- **Epistemic Uncertainty:** `std = {ep['std']}` (`{ep['method']}`)",
            f"- **Prediction Interval:** {pi_str}",
            "",
            "## 2. Domain Fit / OOD Assessment",
            f"- **Cell OOD:** `{dom['cell_ood']}` (PCA distance `{dom['cell_ood_distance']}` vs threshold `{dom['cell_ood_threshold']}`)",
            f"- **Drug OOD:** `{dom['drug_ood']}` (Max Tanimoto to training `{dom['drug_max_tanimoto']}` vs min `{dom['drug_max_tanimoto_min']}`)",
            f"- **Overall OOD Flag:** `{dom['is_ood']}`",
            "",
            "## 3. Explanations & Stability (Explicitly Non-Causal)",
            f"- **Caveat:** {exp['caveat']}",
            f"- **Response Explanation ({exp['response_method']}):** "
            + (
                ", ".join(f"{x['feature']} ({x['attribution']:+.4f})" for x in exp["response_top_features"])
                if exp["response_top_features"]
                else "Withheld (abstained)"
            ),
            f"- **Uncertainty Explanation ({exp['uncertainty_method']}):** "
            + (
                ", ".join(f"{x['feature']} ({x['attribution']:+.4f})" for x in exp["uncertainty_top_features"])
                if exp["uncertainty_top_features"]
                else "Withheld (abstained)"
            ),
            f"- **Top Model-Associated Reactome Pathways (Response):** "
            + (
                ", ".join(f"{x['pathway_id']} {x['pathway_name']}" for x in exp["response_top_pathways"])
                if exp["response_top_pathways"]
                else "Withheld / none mapped"
            ),
            f"- **Stability:** Response IG `{stab.get('response_stability_tier')}` (Spearman `{stab.get('response_spearman_mean')}`, Top-25 Jaccard `{stab.get('response_top_k_jaccard_mean')}`); Uncertainty IG `{stab.get('uncertainty_stability_tier')}` (Spearman `{stab.get('uncertainty_spearman_mean')}`)",
            "",
            "## 4. Provenance & Security State",
            f"- **Data Provenance:** `{dp['dataset_release']}` | `processed_manifest` verified: `{sec['dataset_integrity_ok']}`",
            f"- **Model Provenance:** `{mp['model_name']}` (`{mp['version']}`, commit `{mp['code_commit']}`, SHA-256 `{mp['artifact_sha256'][:16]}...`) | verified: `{sec['model_integrity_ok']}`",
            f"- **Compound Identity:** `{sec['compound_identity_status']}` (verified: `{sec['compound_verified']}`)",
            f"- **Quarantine / Warnings:** `{sec['quarantine_status']}` | warnings: `{sec['warnings']}`",
            "",
            "## 5. Limitations & Preclinical Boundary",
            f"- **Preclinical Notice:** {lim['preclinical_disclaimer']}",
            f"- **Prior-Art Note:** {lim['prior_art_note']}",
        ]
    )
    return "\n".join(lines) + "\n"
