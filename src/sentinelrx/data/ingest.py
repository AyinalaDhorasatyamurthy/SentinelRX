"""Phase 1 secure ingestion pipeline for SentinelRX (Lung pilot + CTRPv2 external)."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sentinelrx.data.audit_sources import _build_drug_smiles_lookup, _map_gdsc_to_depmap
from sentinelrx.data.schema import validate_omics_matrix, validate_response_table
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.compound import verify_compound_identity
from sentinelrx.security.manifest import build_manifest, verify_manifest
from sentinelrx.security.quarantine import save_quarantine, screen_response_records
from sentinelrx.security.rbac import require_permission


def _load_config(config_path: Path) -> dict[str, Any]:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def _build_trusted_registry(
    pcomp: pd.DataFrame,
    csa_dinfo: pd.DataFrame,
    gdsc: pd.DataFrame,
) -> tuple[dict[str, tuple[str, str]], dict[str, set[str]], pd.DataFrame]:
    """Construct trusted (drug_id -> (canon_smiles, inchikey)) registry from DepMap + CSA."""
    lookup = _build_drug_smiles_lookup(gdsc, pcomp, csa_dinfo)
    from sentinelrx.security.compound import canonicalize_smiles

    rows = []
    trusted_by_id: dict[str, tuple[str, str]] = {}
    trusted_by_inchikey: dict[str, set[str]] = {}

    for _, row in lookup.iterrows():
        did = f"GDSC2:{int(row['DRUG_ID'])}"
        dname = str(row["DRUG_NAME"]).strip()
        canon, ikey, err = canonicalize_smiles(row["canon_smiles"])
        verified = err is None and canon is not None and ikey is not None
        if verified and canon is not None and ikey is not None:
            trusted_by_id[did] = (canon, ikey)
            trusted_by_inchikey.setdefault(ikey, set()).add(did)
        rows.append(
            {
                "drug_id": did,
                "gdsc_drug_id": int(row["DRUG_ID"]),
                "drug_name": dname,
                "canonical_smiles": canon,
                "inchikey": ikey,
                "registry_verified": verified,
                "registry_error": err or "",
            }
        )
    return trusted_by_id, trusted_by_inchikey, pd.DataFrame(rows)


def _filter_depmap_matrix(csv_path: Path, target_models: set[str], dtype: str) -> pd.DataFrame:
    """Load only default entries for target_models from a wide DepMap CSV matrix."""
    chunks = []
    for chunk in pd.read_csv(csv_path, chunksize=250, low_memory=False):
        is_def = (
            chunk["IsDefaultEntryForModel"]
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"true", "yes", "1"})
        )
        sub = chunk[is_def & chunk["ModelID"].isin(target_models)].copy()
        if not sub.empty:
            chunks.append(sub)

    if not chunks:
        return pd.DataFrame()
    combined = pd.concat(chunks, ignore_index=True).drop_duplicates(subset=["ModelID"])
    combined = combined.set_index("ModelID")
    drop_cols = [
        c
        for c in ("Unnamed: 0", "SequencingID", "ModelConditionID", "IsDefaultEntryForMC", "IsDefaultEntryForModel")
        if c in combined.columns
    ]
    # Also drop empty leading column name if present
    drop_cols.extend([c for c in combined.columns if str(c).strip() == ""])
    combined = combined.drop(columns=list(dict.fromkeys(drop_cols)), errors="ignore")
    return combined.astype(dtype)


def run_secure_ingestion(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
    initialize_raw_manifest: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 1 Security Shield ingestion pipeline for the Lung pilot."""
    cfg = _load_config(root / "configs" / "phase1_ingest.yaml")
    raw_dir = root / "data" / "raw"
    manifests_dir = root / "data" / "manifests"
    quarantine_dir = root / "data" / "quarantine"
    processed_dir = root / "data" / "processed"
    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")

    require_permission(
        actor=actor,
        role=role,
        permission="data:ingest",
        object_id="lung_pilot_ingestion",
        object_version="v1",
        reason="Phase 1 secure ingestion run",
        audit=audit,
    )

    raw_manifest_path = manifests_dir / "raw_manifest.json"
    meta_map = {
        item["path"]: {
            "source": item["source"],
            "release": str(item["release"]),
            "licence": item["licence"],
        }
        for item in cfg["raw_sources"]
    }
    if not raw_manifest_path.exists():
        if not initialize_raw_manifest:
            raise FileNotFoundError(f"Raw manifest missing: {raw_manifest_path}")
        build_manifest(raw_dir, raw_manifest_path, metadata_by_relpath=meta_map)
        audit.record(
            actor=actor,
            role=role,
            action="manifest:create",
            object_id="raw_manifest.json",
            object_version="1.0",
            reason="Initial SHA-256 manifest of immutable raw sources",
            outcome="ALLOWED",
        )

    verified_files = verify_manifest(raw_dir, raw_manifest_path)
    audit.record(
        actor=actor,
        role=role,
        action="manifest:verify",
        object_id="raw_manifest.json",
        object_version="1.0",
        reason=f"Verified {len(verified_files)} raw source files before processing",
        outcome="ALLOWED",
    )

    # Load primary development & reference tables
    gdsc = pd.read_csv(raw_dir / "gdsc" / "GDSC2_fitted_dose_response_24Jul22.csv", low_memory=False)
    model = pd.read_csv(raw_dir / "depmap" / "Model.csv", low_memory=False)
    pcomp = pd.read_csv(raw_dir / "depmap" / "PortalCompounds.csv", low_memory=False)

    with zipfile.ZipFile(raw_dir / "external" / "csa_data.zip") as zf:
        with zf.open("csa_data/raw_data/y_data/response.tsv") as f:
            csa_resp = pd.read_csv(f, sep="\t", low_memory=False)
        with zf.open("csa_data/raw_data/x_data/drug_info.tsv") as f:
            csa_dinfo = pd.read_csv(f, sep="\t", low_memory=False)

    cell_map = _map_gdsc_to_depmap(gdsc, model)
    gdsc_mapped = gdsc.merge(
        cell_map[["SANGER_MODEL_ID", "ModelID", "OncotreeLineage", "cancer_type"]],
        on="SANGER_MODEL_ID",
        how="left",
    )
    target_lineage = cfg["pilot"]["oncotree_lineage"]
    gdsc_lung = gdsc_mapped[
        (gdsc_mapped["OncotreeLineage"] == target_lineage) & gdsc_mapped["ModelID"].notna()
    ].copy()

    # Build trusted compound registry & verify every GDSC2 Lung compound
    trusted_by_id, trusted_by_inchikey, registry_df = _build_trusted_registry(pcomp, csa_dinfo, gdsc)
    reg_lookup = registry_df.set_index("gdsc_drug_id").to_dict("index")

    verified_flags: list[bool] = []
    canon_smiles_list: list[str | None] = []
    inchikey_list: list[str | None] = []
    comp_status_list: list[str] = []

    for gdsc_did in gdsc_lung["DRUG_ID"]:
        info = reg_lookup.get(int(gdsc_did), {})
        did = f"GDSC2:{int(gdsc_did)}"
        res = verify_compound_identity(
            drug_id=did,
            submitted_smiles=info.get("canonical_smiles"),
            trusted_by_id=trusted_by_id,
            trusted_by_inchikey=trusted_by_inchikey,
        )
        verified_flags.append(res.passed)
        canon_smiles_list.append(res.canonical_smiles)
        inchikey_list.append(res.inchikey)
        comp_status_list.append(res.status)

    dev_df = pd.DataFrame(
        {
            "cell_line_id": gdsc_lung["ModelID"].astype(str).str.strip().values,
            "sanger_model_id": gdsc_lung["SANGER_MODEL_ID"].astype(str).values,
            "cell_line_name": gdsc_lung["CELL_LINE_NAME"].astype(str).values,
            "drug_id": [f"GDSC2:{int(d)}" for d in gdsc_lung["DRUG_ID"]],
            "drug_name": gdsc_lung["DRUG_NAME"].astype(str).str.strip().values,
            "canonical_smiles": canon_smiles_list,
            "inchikey": inchikey_list,
            "compound_status": comp_status_list,
            "compound_verified": verified_flags,
            "auc": gdsc_lung["AUC"].values,
            "ln_ic50": gdsc_lung["LN_IC50"].values,
            "rmse": gdsc_lung["RMSE"].values,
            "z_score": gdsc_lung["Z_SCORE"].values,
            "cancer_type": "lung",
            "source": "GDSC2_rel8.4",
        }
    )
    validate_response_table(dev_df)

    # Filter DepMap RNA & mutation matrices for all Lung models (dev + external CTRPv2)
    lung_models_all = set(
        model.loc[model["OncotreeLineage"] == target_lineage, "ModelID"].dropna().astype(str).str.strip()
    )
    rna_df = _filter_depmap_matrix(
        raw_dir / "depmap" / "OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv",
        lung_models_all,
        dtype="float32",
    )
    mut_dmg_df = _filter_depmap_matrix(
        raw_dir / "depmap" / "OmicsSomaticMutationsMatrixDamaging.csv",
        lung_models_all,
        dtype="int8",
    )
    mut_hot_df = _filter_depmap_matrix(
        raw_dir / "depmap" / "OmicsSomaticMutationsMatrixHotspot.csv",
        lung_models_all,
        dtype="int8",
    )

    validate_omics_matrix(rna_df, matrix_name="lung_rna_expression")
    validate_omics_matrix(mut_dmg_df, matrix_name="lung_mut_damaging")
    validate_omics_matrix(mut_hot_df, matrix_name="lung_mut_hotspot")

    complete_omics_models = set(rna_df.index) & set(mut_dmg_df.index)
    dev_df["has_rna"] = dev_df["cell_line_id"].isin(rna_df.index)
    dev_df["has_mut"] = dev_df["cell_line_id"].isin(mut_dmg_df.index)

    # Anomaly / poisoning screening + quarantine
    q_cfg = cfg["quarantine"]
    screened = screen_response_records(
        dev_df,
        auc_min=float(cfg["pilot"]["auc_min"]),
        auc_max=float(cfg["pilot"]["auc_max"]),
        replicate_spread_max=float(q_cfg["replicate_auc_spread_max"]),
        zscore_abs_max=float(q_cfg["zscore_outlier_abs_max"]),
    )

    # Also enforce complete multimodal coverage explicitly (no silent zero-fill)
    clean_dev = screened.clean_df
    missing_omics_mask = ~(clean_dev["has_rna"] & clean_dev["has_mut"])
    missing_omics_df = clean_dev[missing_omics_mask].copy()
    missing_omics_df["quarantine_reason"] = "MISSING_RNA_OR_MUTATION_MODALITY"
    all_quarantined = pd.concat([screened.quarantined_df, missing_omics_df], ignore_index=True)
    reason_counts = dict(screened.reason_counts)
    if len(missing_omics_df) > 0:
        reason_counts["MISSING_RNA_OR_MUTATION_MODALITY"] = int(len(missing_omics_df))

    clean_dev = clean_dev[~missing_omics_mask].copy()
    # Collapse any remaining consistent replicate curves by mean AUC (same cell_line_id, drug_id)
    clean_dev = (
        clean_dev.sort_values(["cell_line_id", "drug_id"])
        .groupby(["cell_line_id", "drug_id"], as_index=False)
        .agg(
            {
                "sanger_model_id": "first",
                "cell_line_name": "first",
                "drug_name": "first",
                "canonical_smiles": "first",
                "inchikey": "first",
                "auc": "mean",
                "ln_ic50": "mean",
                "rmse": "mean",
                "z_score": "mean",
                "cancer_type": "first",
                "source": "first",
            }
        )
    )

    save_quarantine(all_quarantined, quarantine_dir, "gdsc2_lung", reason_counts)
    audit.record(
        actor=actor,
        role=role,
        action="quarantine:screen",
        object_id="gdsc2_lung",
        object_version="1.0",
        reason="Screened compound identity, AUC bounds, replicate conflicts, and missing omics",
        outcome="ALLOWED",
        details={"quarantined_rows": int(len(all_quarantined)), "reasons": reason_counts},
    )

    # Prepare untouched external CTRPv2 Lung dataset separately (never mixed into GDSC2)
    from sentinelrx.security.compound import canonicalize_smiles

    csa_dinfo = csa_dinfo.copy()
    csa_dinfo["canon_tuple"] = csa_dinfo["canSMILES"].map(canonicalize_smiles)
    chem_to_canon = {
        str(row["improve_chem_id"]): row["canon_tuple"]
        for _, row in csa_dinfo.iterrows()
        if row["canon_tuple"][0] is not None
    }
    ctrp = csa_resp[csa_resp["source"] == "CTRPv2"].copy()
    ctrp["cell_line_id"] = ctrp["improve_sample_id"].astype(str).str.strip()
    ctrp = ctrp[ctrp["cell_line_id"].isin(lung_models_all)].copy()
    ctrp["canonical_smiles"] = ctrp["improve_chem_id"].map(lambda x: chem_to_canon.get(str(x), (None, None, None))[0])
    ctrp["inchikey"] = ctrp["improve_chem_id"].map(lambda x: chem_to_canon.get(str(x), (None, None, None))[1])
    ctrp["compound_verified"] = ctrp["canonical_smiles"].notna()
    ctrp["drug_id"] = "CTRPv2:" + ctrp["improve_chem_id"].astype(str)
    ctrp["z_score"] = np.nan
    ctrp["has_rna"] = ctrp["cell_line_id"].isin(rna_df.index)
    ctrp["has_mut"] = ctrp["cell_line_id"].isin(mut_dmg_df.index)

    validate_response_table(ctrp)
    ext_screened = screen_response_records(ctrp, zscore_col=None)
    ext_clean = ext_screened.clean_df
    ext_missing_omics = ~(ext_clean["has_rna"] & ext_clean["has_mut"])
    ext_clean = ext_clean[~ext_missing_omics].copy()
    ext_clean = ext_clean.assign(
        cancer_type="lung",
        source="CTRPv2_CSA",
        is_unseen_cell_line=~ext_clean["cell_line_id"].isin(set(clean_dev["cell_line_id"])),
        is_shared_inchikey_with_dev=ext_clean["inchikey"].isin(set(clean_dev["inchikey"].dropna())),
    )

    # Save Reactome Homo sapiens pathway table for Phase 6 / M5
    reactome = pd.read_csv(
        raw_dir / "reactome" / "NCBI2Reactome_All_Levels.txt",
        sep="\t",
        header=None,
        names=["ncbi_gene_id", "pathway_id", "url", "pathway_name", "evidence_code", "species"],
        low_memory=False,
    )
    reactome_hs = reactome[reactome["species"] == "Homo sapiens"][
        ["ncbi_gene_id", "pathway_id", "pathway_name", "evidence_code"]
    ].drop_duplicates()

    # Persist processed harmonized tables
    processed_dir.mkdir(parents=True, exist_ok=True)
    clean_dev.to_parquet(processed_dir / "gdsc2_lung_responses.parquet", index=False)
    ext_clean.to_parquet(processed_dir / "ctrpv2_lung_external.parquet", index=False)
    registry_df.to_parquet(processed_dir / "compound_registry.parquet", index=False)
    rna_df.to_parquet(processed_dir / "lung_rna_expression.parquet")
    mut_dmg_df.to_parquet(processed_dir / "lung_mut_damaging.parquet")
    mut_hot_df.to_parquet(processed_dir / "lung_mut_hotspot.parquet")
    reactome_hs.to_parquet(processed_dir / "reactome_human_pathways.parquet", index=False)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pilot_cancer": "lung",
        "dev_clean_pairs": int(len(clean_dev)),
        "dev_unique_cell_lines": int(clean_dev["cell_line_id"].nunique()),
        "dev_unique_drugs": int(clean_dev["drug_id"].nunique()),
        "quarantined_rows": int(len(all_quarantined)),
        "quarantine_reasons": reason_counts,
        "ext_clean_pairs": int(len(ext_clean)),
        "ext_unique_cell_lines": int(ext_clean["cell_line_id"].nunique()),
        "ext_unseen_cell_lines": int(ext_clean.loc[ext_clean["is_unseen_cell_line"], "cell_line_id"].nunique()),
        "ext_shared_inchikey_drugs": int(
            ext_clean.loc[ext_clean["is_shared_inchikey_with_dev"], "inchikey"].nunique()
        ),
        "rna_shape": list(rna_df.shape),
        "mut_damaging_shape": list(mut_dmg_df.shape),
        "mut_hotspot_shape": list(mut_hot_df.shape),
        "complete_omics_lung_models": len(complete_omics_models),
        "reactome_hs_rows": int(len(reactome_hs)),
    }
    (processed_dir / "ingest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    build_manifest(
        processed_dir,
        manifests_dir / "processed_manifest.json",
        metadata_by_relpath={
            fname: {
                "source": "SentinelRX Phase 1 Harmonized Output",
                "release": "lung_pilot_v1",
                "licence": "Derived from GDSC2/DepMap26Q3/CSA/Reactome",
            }
            for fname in [
                "gdsc2_lung_responses.parquet",
                "ctrpv2_lung_external.parquet",
                "compound_registry.parquet",
                "lung_rna_expression.parquet",
                "lung_mut_damaging.parquet",
                "lung_mut_hotspot.parquet",
                "reactome_human_pathways.parquet",
                "ingest_summary.json",
            ]
        },
    )
    audit.record(
        actor=actor,
        role=role,
        action="ingest:complete",
        object_id="lung_pilot_v1",
        object_version="1.0",
        reason="Completed Phase 1 secure ingestion and processed manifest",
        outcome="ALLOWED",
        details=summary,
    )
    return summary


if __name__ == "__main__":
    result = run_secure_ingestion(Path(__file__).resolve().parents[3])
    print(json.dumps(result, indent=2))
