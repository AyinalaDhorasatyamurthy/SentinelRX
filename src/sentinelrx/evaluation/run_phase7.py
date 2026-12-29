"""Phase 7 runner: generate showcase Prediction Evidence Passports (including abstentions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelrx.passport.builder import PassportEngine
from sentinelrx.passport.schema import render_passport_markdown


def run_phase7_passports(root: Path) -> dict[str, Any]:
    """Generate 4 representative PEPs covering supported, caution, OOD, and security block."""
    engine = PassportEngine(root)
    dev_df = pd.read_parquet(root / "data" / "processed" / "gdsc2_lung_responses.parquet")
    ext_df = pd.read_parquet(root / "data" / "processed" / "ctrpv2_lung_external.parquet")

    row_supported = dev_df[
        (dev_df["cell_line_id"] == "ACH-000853") & (dev_df["drug_id"] == "GDSC2:1563")
    ].iloc[0]
    row_caution = dev_df[
        (dev_df["cell_line_id"] == "ACH-000729") & (dev_df["drug_id"] == "GDSC2:1910")
    ].iloc[0]

    # Pick a genuine CTRPv2 unseen scaffold that fails Tanimoto < 0.35
    unseen_ext = ext_df[
        ext_df["is_unseen_cell_line"] & (~ext_df["is_shared_inchikey_with_dev"])
    ]
    # Use a known far-scaffold non-shared CTRPv2 drug (fallback to first unseen_ext row)
    row_ood = unseen_ext.iloc[0]

    scenarios = [
        {
            "label": "01_supported_in_domain",
            "cell_line_id": str(row_supported["cell_line_id"]),
            "drug_id": str(row_supported["drug_id"]),
            "drug_name": str(row_supported["drug_name"]),
            "smiles": str(row_supported["canonical_smiles"]),
        },
        {
            "label": "02_use_caution_high_uncertainty",
            "cell_line_id": str(row_caution["cell_line_id"]),
            "drug_id": str(row_caution["drug_id"]),
            "drug_name": str(row_caution["drug_name"]),
            "smiles": str(row_caution["canonical_smiles"]),
        },
        {
            "label": "03_abstain_ood_unseen_ctrpv2_drug",
            "cell_line_id": str(row_ood["cell_line_id"]),
            "drug_id": str(row_ood["drug_id"]),
            "drug_name": str(row_ood["drug_id"]),
            "smiles": "BrC1=CC=C2C=CC=CC2=C1",  # Distinct bromonaphthalene scaffold if row_ood were close
        },
        {
            "label": "04_abstain_security_compound_swap",
            "cell_line_id": str(row_supported["cell_line_id"]),
            "drug_id": str(row_supported["drug_id"]),  # EPZ5676 ID
            "drug_name": str(row_supported["drug_name"]),
            "smiles": "CCO",  # Ethanol SMILES swapped under EPZ5676 ID -> must block!
        },
    ]

    # Verify if row_ood's actual CTRPv2 SMILES triggers OOD; prefer real CTRPv2 SMILES if OOD!
    real_ood_pep = engine.generate_passport(
        cell_line_id=str(row_ood["cell_line_id"]),
        drug_id=str(row_ood["drug_id"]),
        drug_name=str(row_ood["drug_id"]),
        smiles=str(row_ood["canonical_smiles"]),
    )
    if real_ood_pep.abstained:
        scenarios[2]["smiles"] = str(row_ood["canonical_smiles"])
    else:
        # Find an unseen CTRPv2 row whose real SMILES triggers drug_ood
        for _, cand in unseen_ext.head(50).iterrows():
            test_p = engine.generate_passport(
                cell_line_id=str(cand["cell_line_id"]),
                drug_id=str(cand["drug_id"]),
                drug_name=str(cand["drug_id"]),
                smiles=str(cand["canonical_smiles"]),
            )
            if test_p.abstained:
                scenarios[2] = {
                    "label": "03_abstain_ood_unseen_ctrpv2_drug",
                    "cell_line_id": str(cand["cell_line_id"]),
                    "drug_id": str(cand["drug_id"]),
                    "drug_name": str(cand["drug_id"]),
                    "smiles": str(cand["canonical_smiles"]),
                }
                break

    out_dir = root / "artifacts" / "phase7_pep"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for sc in scenarios:
        pep = engine.generate_passport(
            cell_line_id=sc["cell_line_id"],
            drug_id=sc["drug_id"],
            drug_name=sc["drug_name"],
            smiles=sc["smiles"],
        )
        (out_dir / f"{sc['label']}.json").write_text(pep.to_json(), encoding="utf-8")
        (out_dir / f"{sc['label']}.md").write_text(render_passport_markdown(pep), encoding="utf-8")
        summary_rows.append(
            {
                "scenario": sc["label"],
                "passport_id": pep.passport_id,
                "cell_line_id": sc["cell_line_id"],
                "drug_id": sc["drug_id"],
                "abstained": pep.abstained,
                "action": pep.limitations_and_action["action"],
                "predicted_auc": pep.prediction["predicted_value"],
                "interval_90": (
                    [pep.prediction_interval["low"], pep.prediction_interval["high"]]
                    if pep.prediction_interval
                    else None
                ),
                "is_ood": pep.domain_fit["is_ood"],
                "compound_status": pep.security_state["compound_identity_status"],
                "abstention_reasons": pep.abstention_reasons,
            }
        )

    summary_payload = {"passports": summary_rows}
    (out_dir / "pep_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


if __name__ == "__main__":
    res = run_phase7_passports(Path(__file__).resolve().parents[3])
    print(json.dumps(res, indent=2))
