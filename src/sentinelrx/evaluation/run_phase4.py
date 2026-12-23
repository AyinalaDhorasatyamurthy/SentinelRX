"""Phase 4 runner: benchmark M3_UNO, M3_GraphDRP, and M5_DrugCell under identical splits."""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

from sentinelrx.evaluation.metrics import compute_per_drug_metrics, compute_regression_metrics
from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.features.graphs import build_drug_graph_cache
from sentinelrx.models.comparators import GraphDRPComparator, UNOComparator
from sentinelrx.models.drugcell import DrugCellComparator
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import build_manifest, verify_manifest
from sentinelrx.security.rbac import require_permission


def _eval_external_custom(predict_fn: Callable[[pd.DataFrame], np.ndarray], ext_df: pd.DataFrame) -> dict[str, Any]:
    preds_all = predict_fn(ext_df)
    shared_mask = ext_df["is_shared_inchikey_with_dev"].astype(bool).to_numpy()
    unseen_cell_mask = ext_df["is_unseen_cell_line"].astype(bool).to_numpy()
    return {
        "all_ctrpv2": compute_regression_metrics(ext_df["auc"].to_numpy(), preds_all),
        "shared_drugs_all_cells": compute_regression_metrics(
            ext_df.loc[shared_mask, "auc"].to_numpy(), preds_all[shared_mask]
        ),
        "shared_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[shared_mask & unseen_cell_mask, "auc"].to_numpy(),
            preds_all[shared_mask & unseen_cell_mask],
        ),
        "all_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[unseen_cell_mask, "auc"].to_numpy(), preds_all[unseen_cell_mask]
        ),
    }


def run_phase4_comparators(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
) -> dict[str, Any]:
    """Run UNO, GraphDRP, and DrugCell under identical Phase 2/3 splits and CTRPv2 benchmark."""
    cfg = yaml.safe_load((root / "configs" / "phase4_comparators.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_folds = int(cfg["n_folds"])

    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")
    require_permission(
        actor=actor,
        role=role,
        permission="model:train",
        object_id="phase4_comparators_v1",
        reason="Train and evaluate M3_UNO, M3_GraphDRP, and M5_DrugCell on Lung pilot data",
        audit=audit,
    )

    processed_dir = root / "data" / "processed"
    verify_manifest(processed_dir, root / "data" / "manifests" / "processed_manifest.json")

    dev_df = pd.read_parquet(processed_dir / "gdsc2_lung_responses.parquet").reset_index(drop=True)
    ext_df = pd.read_parquet(processed_dir / "ctrpv2_lung_external.parquet").reset_index(drop=True)
    rna_df = pd.read_parquet(processed_dir / "lung_rna_expression.parquet")
    mut_dmg_df = pd.read_parquet(processed_dir / "lung_mut_damaging.parquet")
    mut_hot_df = pd.read_parquet(processed_dir / "lung_mut_hotspot.parquet")
    reactome_df = pd.read_parquet(processed_dir / "reactome_human_pathways.parquet")

    all_smiles = pd.concat([dev_df["canonical_smiles"], ext_df["canonical_smiles"]], ignore_index=True)
    graph_cache = build_drug_graph_cache(all_smiles)

    folds = make_leave_cell_line_out_folds(
        dev_df, cell_col="cell_line_id", n_splits=n_folds, shuffle_groups_seed=seed
    )
    p2_oof = pd.read_parquet(root / "artifacts" / "phase2_baselines" / "oof_predictions.parquet")
    baseline_pred = p2_oof["pred_M0_PerDrugMean"].to_numpy(dtype=np.float32)

    f_cfg = cfg["features"]
    u_cfg = cfg["uno"]
    g_cfg = cfg["graphdrp"]
    d_cfg = cfg["drugcell"]

    specs: list[dict[str, Any]] = [
        {
            "name": "M3_UNO",
            "input_contract": "RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512)",
            "builder": lambda s: UNOComparator(
                rna_top_k=int(f_cfg["rna_top_k"]),
                mut_top_k=int(f_cfg["mut_top_k"]),
                morgan_radius=int(f_cfg["morgan_radius"]),
                morgan_bits=int(f_cfg["morgan_bits"]),
                hidden_dim=int(u_cfg["hidden_dim"]),
                dropout=float(u_cfg["dropout"]),
                batch_size=int(u_cfg["batch_size"]),
                max_epochs=int(u_cfg["max_epochs"]),
                patience=int(u_cfg["patience"]),
                inner_val_fraction=float(u_cfg["inner_val_fraction"]),
                lr=float(u_cfg["lr"]),
                weight_decay=float(u_cfg["weight_decay"]),
                use_amp=bool(u_cfg["use_amp"]),
                seed=s,
            ),
            "fit_fn": lambda m, tr: m.fit(tr, rna_df, mut_dmg_df, target_col="auc"),
            "pred_fn": lambda m, df_: m.predict(df_, rna_df, mut_dmg_df),
        },
        {
            "name": "M3_GraphDRP",
            "input_contract": "RNA (top-512) + DamagingMut (top-128+burden) + MolecularGraph (31-dim atoms)",
            "builder": lambda s: GraphDRPComparator(
                rna_top_k=int(f_cfg["rna_top_k"]),
                mut_top_k=int(f_cfg["mut_top_k"]),
                hidden_dim=int(g_cfg["hidden_dim"]),
                drug_gnn_layers=int(g_cfg["drug_gnn_layers"]),
                dropout=float(g_cfg["dropout"]),
                batch_size=int(g_cfg["batch_size"]),
                max_epochs=int(g_cfg["max_epochs"]),
                patience=int(g_cfg["patience"]),
                inner_val_fraction=float(g_cfg["inner_val_fraction"]),
                lr=float(g_cfg["lr"]),
                weight_decay=float(g_cfg["weight_decay"]),
                use_amp=bool(g_cfg["use_amp"]),
                seed=s,
            ),
            "fit_fn": lambda m, tr: m.fit(
                tr, rna_df, mut_dmg_df, target_col="auc", drug_graph_cache=graph_cache
            ),
            "pred_fn": lambda m, df_: m.predict(
                df_, rna_df, mut_dmg_df, drug_graph_cache=graph_cache
            ),
        },
        {
            "name": "M5_DrugCell",
            "input_contract": "Binary Somatic Mutation ONLY (Damaging+Hotspot, NO RNA) + MorganFP (512) + Reactome VNN",
            "builder": lambda s: DrugCellComparator(
                max_genes=int(d_cfg["max_genes"]),
                max_pathways=int(d_cfg["max_pathways"]),
                min_genes_per_pathway=int(d_cfg["min_genes_per_pathway"]),
                subsystem_dim=int(d_cfg["subsystem_dim"]),
                morgan_radius=int(d_cfg["morgan_radius"]),
                morgan_bits=int(d_cfg["morgan_bits"]),
                dropout=float(d_cfg["dropout"]),
                batch_size=int(d_cfg["batch_size"]),
                max_epochs=int(d_cfg["max_epochs"]),
                patience=int(d_cfg["patience"]),
                inner_val_fraction=float(d_cfg["inner_val_fraction"]),
                lr=float(d_cfg["lr"]),
                weight_decay=float(d_cfg["weight_decay"]),
                use_amp=bool(d_cfg["use_amp"]),
                seed=s,
            ),
            "fit_fn": lambda m, tr: m.fit(
                tr, mut_dmg_df, reactome_df, mut_hot_df=mut_hot_df, target_col="auc"
            ),
            "pred_fn": lambda m, df_: m.predict(df_, mut_dmg_df, mut_hot_df=mut_hot_df),
        },
    ]

    out_dir = root / "artifacts" / "phase4_comparators"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    oof_out = p2_oof[["cell_line_id", "drug_id", "drug_name", "inchikey", "auc"]].copy()
    per_drug_frames: list[pd.DataFrame] = []
    phase4_results: list[dict[str, Any]] = []

    for spec in specs:
        mname = spec["name"]
        oof = np.empty(len(dev_df), dtype=np.float32)
        fold_metrics: list[dict[str, Any]] = []
        fit_secs = 0.0
        pred_secs = 0.0
        best_epochs: list[int] = []
        device_used = "cpu"

        for gf in folds:
            tr_df = dev_df.iloc[gf.train_idx].reset_index(drop=True)
            va_df = dev_df.iloc[gf.val_idx].reset_index(drop=True)
            est = spec["builder"](seed + gf.fold)

            t0 = time.perf_counter()
            spec["fit_fn"](est, tr_df)
            fit_secs += time.perf_counter() - t0
            device_used = est.device_used_
            best_epochs.append(est.best_epoch_)

            t1 = time.perf_counter()
            preds = spec["pred_fn"](est, va_df)
            pred_secs += time.perf_counter() - t1

            oof[gf.val_idx] = preds
            fm = compute_regression_metrics(va_df["auc"].to_numpy(), preds)
            fm["fold"] = gf.fold
            fm["best_epoch"] = est.best_epoch_
            fold_metrics.append(fm)
            print(
                f"[{mname}] Fold {gf.fold + 1}/{n_folds} | device={device_used} | "
                f"best_epoch={est.best_epoch_} | val_rmse={fm['rmse']} | val_r2={fm['r2']}",
                flush=True,
            )

        oof_out[f"pred_{mname}"] = oof
        global_oof = compute_regression_metrics(dev_df["auc"].to_numpy(), oof)
        pd_df, pd_summary = compute_per_drug_metrics(dev_df, oof, baseline_pred=baseline_pred)
        pd_df["model"] = mname
        per_drug_frames.append(pd_df)

        full_model = spec["builder"](seed)
        t_full0 = time.perf_counter()
        spec["fit_fn"](full_model, dev_df)
        full_fit_sec = time.perf_counter() - t_full0

        ext_slices = _eval_external_custom(lambda d: spec["pred_fn"](full_model, d), ext_df)

        model_pkl = models_dir / f"{mname}.pkl"
        with model_pkl.open("wb") as handle:
            pickle.dump(full_model, handle)

        fold_rmses = [m["rmse"] for m in fold_metrics]
        fold_r2s = [m["r2"] for m in fold_metrics if m["r2"] is not None]
        extra_contract: dict[str, Any] = {"input_contract": spec["input_contract"]}
        if mname == "M5_DrugCell":
            extra_contract["vnn_mapped_genes"] = len(full_model.selected_genes_)
            extra_contract["vnn_reactome_pathways"] = len(full_model.pathways_)

        phase4_results.append(
            {
                "model": mname,
                "device": device_used,
                "best_epochs_per_fold": best_epochs,
                **extra_contract,
                "cv_global_oof": global_oof,
                "cv_fold_rmse_mean": round(float(np.mean(fold_rmses)), 5),
                "cv_fold_rmse_std": round(float(np.std(fold_rmses)), 5),
                "cv_fold_r2_mean": round(float(np.mean(fold_r2s)), 5) if fold_r2s else None,
                "cv_fold_r2_std": round(float(np.std(fold_r2s)), 5) if fold_r2s else None,
                "cv_per_drug_summary": pd_summary,
                "external_ctrpv2": ext_slices,
                "compute": {
                    "cv_total_fit_sec": round(fit_secs, 3),
                    "cv_total_predict_sec": round(pred_secs, 3),
                    "full_fit_sec": round(full_fit_sec, 3),
                    "artifact_size_kb": round(model_pkl.stat().st_size / 1024.0, 2),
                },
            }
        )

    oof_out.to_parquet(out_dir / "oof_predictions_phase4.parquet", index=False)
    pd.concat(per_drug_frames, ignore_index=True).to_csv(
        out_dir / "phase4_per_drug_metrics.csv", index=False
    )

    p3_json = json.loads(
        (root / "artifacts" / "phase3_tgsa" / "tgsa_comparison.json").read_text(encoding="utf-8")
    )
    all_results = p3_json["results"] + phase4_results
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "n_folds": n_folds,
        "results": all_results,
    }
    (out_dir / "all_models_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# SentinelRX Model Portfolio Comparison (Phases 2–4: M0, M1, M2_TGSA, M3_UNO, M3_GraphDRP, M5_DrugCell)",
        "",
        "| Model | Input Contract | CV OOF RMSE | CV OOF R² | CV OOF Pearson | CV Per-Drug Median Pearson | Drugs Beating M0_PerDrugMean | Ext Shared-Drug Unseen-Cell RMSE (R² / Pearson) | Ext All-CTRPv2 RMSE (R²) | Fit Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    default_contracts = {
        "M0_GlobalMean": "Target mean only",
        "M0_PerDrugMean": "Drug InChIKey mean only",
        "M1_PerDrugElasticNet": "RNA (top-256) + DamagingMut (top-64+burden)",
        "M1_LightGBM": "RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512)",
        "M2_TGSA": "Reactome Gene Graph (top-256 RNA+Mut) + MolGraph + SA Bank",
    }
    for r in all_results:
        g = r["cv_global_oof"]
        pds = r["cv_per_drug_summary"]
        ext_s = r["external_ctrpv2"]["shared_drugs_unseen_cells"]
        ext_all = r["external_ctrpv2"]["all_ctrpv2"]
        contract = r.get("input_contract", default_contracts.get(r["model"], "Standard"))
        beat_str = (
            f"{pds.get('drugs_beating_per_drug_mean_rmse', '-')}/{pds.get('n_drugs_evaluated', '-')}"
            if "drugs_beating_per_drug_mean_rmse" in pds
            else "baseline"
        )
        lines.append(
            f"| {r['model']} | {contract} | {g['rmse']} | {g['r2']} | {g['pearson']} | "
            f"{pds.get('pearson', {}).get('median')} | {beat_str} | "
            f"{ext_s['rmse']} ({ext_s['r2']} / {ext_s['pearson']}) | "
            f"{ext_all['rmse']} ({ext_all['r2']}) | {r['compute']['cv_total_fit_sec']} |"
        )
    (out_dir / "all_models_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    build_manifest(
        models_dir,
        out_dir / "models_manifest.json",
        metadata_by_relpath={
            f"{r['model']}.pkl": {
                "source": "SentinelRX Phase 4 Training",
                "release": "lung_pilot_v1",
                "licence": "Internal Research Artifact",
            }
            for r in phase4_results
        },
    )
    audit.record(
        actor=actor,
        role=role,
        action="phase4:complete",
        object_id="phase4_comparators_v1",
        object_version="1.0",
        reason="Completed M3_UNO, M3_GraphDRP, and M5_DrugCell under identical CV and external CTRPv2",
        outcome="ALLOWED",
    )
    return payload


if __name__ == "__main__":
    run_phase4_comparators(Path(__file__).resolve().parents[3])
    md = Path(__file__).resolve().parents[3] / "artifacts" / "phase4_comparators" / "all_models_comparison.md"
    print(md.read_text(encoding="utf-8"))
