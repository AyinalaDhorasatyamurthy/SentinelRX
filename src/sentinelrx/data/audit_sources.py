"""Phase 0 real-dataset feasibility audit across GDSC2, DepMap 26Q3, CSA/CTRPv2, and Reactome."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, RDLogger

from sentinelrx.data.audit import (
    CancerFeasibilitySummary,
    audit_cancer_feasibility,
    inspect_environment,
    scan_raw_directory,
    select_pilot_cancer_type,
    write_phase0_report,
)

RDLogger.DisableLog("rdApp.*")

LINEAGE_TO_CANCER = {
    "Breast": "breast",
    "Lung": "lung",
    "Bowel": "colorectal",
}


def _canonical_smiles(smiles: Any) -> str | None:
    """Return RDKit canonical SMILES or None if invalid/missing."""
    if pd.isna(smiles):
        return None
    text = str(smiles).strip()
    if not text or text.lower() == "nan":
        return None
    mol = Chem.MolFromSmiles(text)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def _load_default_model_ids(csv_path: Path) -> set[str]:
    """Read ModelID and IsDefaultEntryForModel columns without loading full matrices."""
    df = pd.read_csv(csv_path, usecols=["ModelID", "IsDefaultEntryForModel"], low_memory=False)
    is_default = df["IsDefaultEntryForModel"].astype(str).str.strip().str.lower().isin({"true", "yes", "1"})
    return set(df.loc[is_default, "ModelID"].dropna().astype(str).str.strip())


def _map_gdsc_to_depmap(gdsc: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    """Map GDSC2 cell lines to DepMap ModelID and OncotreeLineage."""
    sanger_to_model = (
        model.dropna(subset=["SangerModelID"])
        .drop_duplicates("SangerModelID")
        .set_index("SangerModelID")["ModelID"]
        .to_dict()
    )
    cosmic_to_model = (
        model.dropna(subset=["COSMICID"])
        .drop_duplicates("COSMICID")
        .set_index("COSMICID")["ModelID"]
        .to_dict()
    )
    name_to_model = (
        model.dropna(subset=["StrippedCellLineName"])
        .drop_duplicates("StrippedCellLineName")
        .set_index("StrippedCellLineName")["ModelID"]
        .to_dict()
    )

    cells = gdsc[["SANGER_MODEL_ID", "COSMIC_ID", "CELL_LINE_NAME"]].drop_duplicates().copy()

    def _resolve(row: pd.Series) -> str | None:
        sm = row["SANGER_MODEL_ID"]
        if pd.notna(sm) and sm in sanger_to_model:
            return str(sanger_to_model[sm])
        cid = row["COSMIC_ID"]
        if pd.notna(cid) and cid in cosmic_to_model:
            return str(cosmic_to_model[cid])
        stripped = (
            str(row["CELL_LINE_NAME"])
            .replace("-", "")
            .replace("_", "")
            .replace(" ", "")
            .upper()
        )
        return name_to_model.get(stripped)

    cells["ModelID"] = cells.apply(_resolve, axis=1)
    lineage_map = model.set_index("ModelID")["OncotreeLineage"].to_dict()
    cells["OncotreeLineage"] = cells["ModelID"].map(lineage_map)
    cells["cancer_type"] = cells["OncotreeLineage"].map(LINEAGE_TO_CANCER)
    return cells


def _build_drug_smiles_lookup(
    gdsc: pd.DataFrame,
    pcomp: pd.DataFrame,
    csa_dinfo: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve GDSC2 DRUG_ID / DRUG_NAME to canonical SMILES via PortalCompounds & CSA."""
    csa_dinfo = csa_dinfo.copy()
    csa_dinfo["name_norm"] = csa_dinfo["NAME"].astype(str).str.strip().str.lower()
    csa_dinfo["canon_smiles"] = csa_dinfo["canSMILES"].map(_canonical_smiles)
    csa_by_name = (
        csa_dinfo.dropna(subset=["canon_smiles"])
        .drop_duplicates("name_norm")
        .set_index("name_norm")["canon_smiles"]
        .to_dict()
    )

    pcomp = pcomp.copy()
    pcomp["name_norm"] = pcomp["CompoundName"].astype(str).str.strip().str.lower()
    pcomp["canon_smiles"] = pcomp["SMILES"].map(_canonical_smiles)
    pc_by_name = (
        pcomp.dropna(subset=["canon_smiles"])
        .drop_duplicates("name_norm")
        .set_index("name_norm")["canon_smiles"]
        .to_dict()
    )

    gdsc_id_to_smiles: dict[int, str] = {}
    for _, row in pcomp.dropna(subset=["SampleIDs", "canon_smiles"]).iterrows():
        for token in str(row["SampleIDs"]).split(";"):
            tok = token.strip()
            if tok.upper().startswith("GDSC"):
                parts = tok.split(":")
                if len(parts) >= 2 and parts[-1].isdigit():
                    gdsc_id_to_smiles[int(parts[-1])] = str(row["canon_smiles"])

    drugs = gdsc[["DRUG_ID", "DRUG_NAME"]].drop_duplicates().copy()
    drugs["name_norm"] = drugs["DRUG_NAME"].astype(str).str.strip().str.lower()
    drugs["canon_smiles"] = drugs["DRUG_ID"].map(gdsc_id_to_smiles)
    drugs["canon_smiles"] = drugs["canon_smiles"].fillna(drugs["name_norm"].map(pc_by_name))
    drugs["canon_smiles"] = drugs["canon_smiles"].fillna(drugs["name_norm"].map(csa_by_name))
    return drugs


def run_real_audit(root: Path) -> dict[str, Any]:
    """Run full Phase 0 feasibility audit against raw files under data/raw."""
    raw = root / "data" / "raw"
    gdsc = pd.read_csv(raw / "gdsc" / "GDSC2_fitted_dose_response_24Jul22.csv", low_memory=False)
    model = pd.read_csv(raw / "depmap" / "Model.csv", low_memory=False)
    pcomp = pd.read_csv(raw / "depmap" / "PortalCompounds.csv", low_memory=False)

    rna_models = _load_default_model_ids(
        raw / "depmap" / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv"
    )
    mut_dmg_models = _load_default_model_ids(
        raw / "depmap" / "OmicsSomaticMutationsMatrixDamaging.csv"
    )
    mut_hot_models = _load_default_model_ids(
        raw / "depmap" / "OmicsSomaticMutationsMatrixHotspot.csv"
    )

    cell_map = _map_gdsc_to_depmap(gdsc, model)
    gdsc_mapped = gdsc.merge(
        cell_map[["SANGER_MODEL_ID", "ModelID", "OncotreeLineage", "cancer_type"]],
        on="SANGER_MODEL_ID",
        how="left",
    )

    with zipfile.ZipFile(raw / "external" / "csa_data.zip") as zf:
        with zf.open("csa_data/raw_data/y_data/response.tsv") as f:
            csa_resp = pd.read_csv(f, sep="\t", low_memory=False)
        with zf.open("csa_data/raw_data/x_data/drug_info.tsv") as f:
            csa_dinfo = pd.read_csv(f, sep="\t", low_memory=False)

    drug_lookup = _build_drug_smiles_lookup(gdsc, pcomp, csa_dinfo)
    gdsc_mapped = gdsc_mapped.merge(
        drug_lookup[["DRUG_ID", "canon_smiles", "name_norm"]],
        on="DRUG_ID",
        how="left",
    )

    csa_dinfo["canon_smiles"] = csa_dinfo["canSMILES"].map(_canonical_smiles)
    chem_to_smiles = (
        csa_dinfo.dropna(subset=["canon_smiles"])
        .drop_duplicates("improve_chem_id")
        .set_index("improve_chem_id")["canon_smiles"]
        .to_dict()
    )

    lineage_map = model.set_index("ModelID")["OncotreeLineage"].to_dict()
    ctrp = csa_resp[csa_resp["source"] == "CTRPv2"].copy()
    ctrp["cell_line_id"] = ctrp["improve_sample_id"].astype(str).str.strip()
    ctrp["drug_id"] = ctrp["improve_chem_id"].map(chem_to_smiles)
    ctrp["cancer_type"] = ctrp["cell_line_id"].map(lineage_map).map(LINEAGE_TO_CANCER)

    # Check AUC scale alignment between Sanger GDSC2 and CSA GDSCv2
    csa_gdsc2 = csa_resp[csa_resp["source"] == "GDSCv2"].copy()
    csa_gdsc2["canon_smiles"] = csa_gdsc2["improve_chem_id"].map(chem_to_smiles)
    gdsc_pair_auc = (
        gdsc_mapped.dropna(subset=["ModelID", "canon_smiles", "AUC"])
        .groupby(["ModelID", "canon_smiles"], as_index=False)["AUC"]
        .mean()
    )
    csa_pair_auc = (
        csa_gdsc2.dropna(subset=["improve_sample_id", "canon_smiles", "auc"])
        .groupby(["improve_sample_id", "canon_smiles"], as_index=False)["auc"]
        .mean()
        .rename(columns={"improve_sample_id": "ModelID", "auc": "csa_auc"})
    )
    auc_overlap = gdsc_pair_auc.merge(csa_pair_auc, on=["ModelID", "canon_smiles"])
    auc_corr = float(auc_overlap["AUC"].corr(auc_overlap["csa_auc"])) if len(auc_overlap) > 10 else None
    auc_mae = float((auc_overlap["AUC"] - auc_overlap["csa_auc"]).abs().mean()) if len(auc_overlap) > 0 else None

    # Use canonical SMILES as drug_id when available for exact chemical overlap
    dev_for_audit = gdsc_mapped.dropna(subset=["ModelID", "cancer_type"]).copy()
    dev_for_audit["cell_line_id"] = dev_for_audit["ModelID"]
    dev_for_audit["drug_id"] = dev_for_audit["canon_smiles"].fillna(dev_for_audit["name_norm"])
    dev_for_audit["auc"] = dev_for_audit["AUC"]
    dev_for_audit["log_ic50"] = dev_for_audit["LN_IC50"]

    summaries = audit_cancer_feasibility(
        dev_for_audit,
        rna_cell_line_ids=rna_models,
        mutation_cell_line_ids=mut_dmg_models,
        ext_responses=ctrp.dropna(subset=["drug_id"]),
    )

    # Detailed per-cancer breakdown including unseen external cell lines and drug SMILES coverage
    detailed: dict[str, Any] = {}
    for s in summaries:
        c = s.cancer_type
        dev_sub = dev_for_audit[dev_for_audit["cancer_type"] == c]
        ext_sub = ctrp[ctrp["cancer_type"] == c]
        dev_cells = set(dev_sub["cell_line_id"].dropna())
        ext_cells = set(ext_sub["cell_line_id"].dropna())
        dev_sm = set(dev_sub["canon_smiles"].dropna())
        ext_sm = set(ext_sub["drug_id"].dropna())
        ext_sub_has_rna = len(ext_cells & rna_models)
        ext_sub_has_mut = len(ext_cells & mut_dmg_models)
        detailed[c] = {
            "gdsc2_pairs": len(dev_sub),
            "gdsc2_cells": len(dev_cells),
            "gdsc2_drugs_total": int(gdsc_mapped.loc[gdsc_mapped["cancer_type"] == c, "DRUG_ID"].nunique()),
            "gdsc2_drugs_with_smiles": len(dev_sm),
            "ctrpv2_pairs": len(ext_sub),
            "ctrpv2_cells": len(ext_cells),
            "ctrpv2_cells_with_depmap_rna": ext_sub_has_rna,
            "ctrpv2_cells_with_depmap_mut": ext_sub_has_mut,
            "ctrpv2_unseen_cells": len(ext_cells - dev_cells),
            "ctrpv2_drugs_with_smiles": len(ext_sm),
            "shared_cells": len(dev_cells & ext_cells),
            "shared_drugs_canonical_smiles": len(dev_sm & ext_sm),
            "ctrpv2_auc_non_null_rate": round(float(ext_sub["auc"].notna().mean()), 4) if len(ext_sub) else 0.0,
        }

    # Reactome human gene coverage check
    reactome = pd.read_csv(
        raw / "reactome" / "NCBI2Reactome_All_Levels.txt",
        sep="\t",
        header=None,
        names=["ncbi_gene_id", "pathway_id", "url", "pathway_name", "evidence_code", "species"],
        low_memory=False,
    )
    reactome_hs = reactome[reactome["species"] == "Homo sapiens"]

    env_info = inspect_environment(root)
    inventory = scan_raw_directory(raw)
    out_dir = root / "artifacts" / "phase0_audit"
    json_path, md_path = write_phase0_report(out_dir, env_info, summaries, inventory)

    extra = {
        "gdsc2_total_rows": int(len(gdsc)),
        "gdsc2_unique_sanger_models": int(gdsc["SANGER_MODEL_ID"].nunique()),
        "gdsc2_mapped_to_depmap_model": int(cell_map["ModelID"].notna().sum()),
        "gdsc2_unique_drugs": int(gdsc["DRUG_ID"].nunique()),
        "gdsc2_drugs_with_canonical_smiles": int(drug_lookup["canon_smiles"].notna().sum()),
        "depmap_rna_default_models": len(rna_models),
        "depmap_mut_damaging_default_models": len(mut_dmg_models),
        "depmap_mut_hotspot_default_models": len(mut_hot_models),
        "auc_alignment_gdsc2_vs_csa_gdscv2": {
            "overlapping_pairs": int(len(auc_overlap)),
            "pearson_corr": round(auc_corr, 4) if auc_corr is not None else None,
            "mean_abs_diff": round(auc_mae, 4) if auc_mae is not None else None,
        },
        "reactome_homo_sapiens": {
            "annotations": int(len(reactome_hs)),
            "unique_ncbi_genes": int(reactome_hs["ncbi_gene_id"].nunique()),
            "unique_pathways": int(reactome_hs["pathway_id"].nunique()),
        },
        "per_cancer_details": detailed,
        "recommended_pilot_cancer": select_pilot_cancer_type(summaries),
    }

    full_json = out_dir / "phase0_detailed_audit.json"
    full_json.write_text(json.dumps(extra, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}, {md_path}, and {full_json}")
    print(json.dumps(extra, indent=2))
    return extra


if __name__ == "__main__":
    run_real_audit(Path(__file__).resolve().parents[3])
