"""Phase 3 runner: evaluate M2_TGSA under identical Phase 2 splits and CTRPv2 benchmark."""

from __future__ import annotations

import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sentinelrx.evaluation.metrics import compute_per_drug_metrics, compute_regression_metrics
from sentinelrx.evaluation.run_phase2 import _eval_external_slices
from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.features.graphs import build_drug_graph_cache
from sentinelrx.models.tgsa import TGSAComparator
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import build_manifest, verify_manifest
from sentinelrx.security.rbac import require_permission


def run_phase3_tgsa(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
) -> dict[str, Any]:
    """Train and evaluate M2_TGSA under the exact Phase 2 protocol."""
    cfg = yaml.safe_load((root / "configs" / "phase3_tgsa.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_folds = int(cfg["n_folds"])

    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")
    require_permission(
        actor=actor,
        role=role,
        permission="model:train",
        object_id="phase3_tgsa_v1",
        reason="Train and evaluate M2_TGSA under identical Phase 2 splits",
        audit=audit,
    )

    processed_dir = root / "data" / "processed"
    verify_manifest(processed_dir, root / "data" / "manifests" / "processed_manifest.json")

    dev_df = pd.read_parquet(processed_dir / "gdsc2_lung_responses.parquet").reset_index(drop=True)
    ext_df = pd.read_parquet(processed_dir / "ctrpv2_lung_external.parquet").reset_index(drop=True)
    rna_df = pd.read_parquet(processed_dir / "lung_rna_expression.parquet")
    mut_df = pd.read_parquet(processed_dir / "lung_mut_damaging.parquet")
    reactome_df = pd.read_parquet(processed_dir / "reactome_human_pathways.parquet")

    # Pre-cache RDKit molecular graphs for deterministic speed (pure chemical structure)
    all_smiles = pd.concat([dev_df["canonical_smiles"], ext_df["canonical_smiles"]], ignore_index=True)
    graph_cache = build_drug_graph_cache(all_smiles)

    folds = make_leave_cell_line_out_folds(
        dev_df, cell_col="cell_line_id", n_splits=n_folds, shuffle_groups_seed=seed
    )

    f_cfg = cfg["features"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    def _build_tgsa(fold_seed: int) -> TGSAComparator:
        return TGSAComparator(
            gene_graph_top_k=int(f_cfg["gene_graph_top_k"]),
            reactome_max_pathway_size=int(f_cfg["reactome_max_pathway_size"]),
            reactome_min_shared_pathways=int(f_cfg["reactome_min_shared_pathways"]),
            hidden_dim=int(m_cfg["hidden_dim"]),
            drug_gnn_layers=int(m_cfg["drug_gnn_layers"]),
            cell_gnn_layers=int(m_cfg["cell_gnn_layers"]),
            sa_top_k=int(m_cfg["sa_top_k"]),
            dropout=float(m_cfg["dropout"]),
            batch_size=int(t_cfg["batch_size"]),
            max_epochs=int(t_cfg["max_epochs"]),
            patience=int(t_cfg["patience"]),
            inner_val_fraction=float(t_cfg["inner_val_fraction"]),
            lr=float(t_cfg["lr"]),
            weight_decay=float(t_cfg["weight_decay"]),
            grad_clip_norm=float(t_cfg["grad_clip_norm"]),
            use_amp=bool(t_cfg["use_amp"]),
            seed=fold_seed,
        )

    oof = np.empty(len(dev_df), dtype=np.float32)
    fold_metrics: list[dict[str, Any]] = []
    fit_secs = 0.0
    pred_secs = 0.0
    best_epochs: list[int] = []
    device_used = "cpu"

    for gf in folds:
        tr_df = dev_df.iloc[gf.train_idx].reset_index(drop=True)
        va_df = dev_df.iloc[gf.val_idx].reset_index(drop=True)
        est = _build_tgsa(seed + gf.fold)

        t0 = time.perf_counter()
        est.fit(tr_df, rna_df, mut_df, reactome_df, target_col="auc", drug_graph_cache=graph_cache)
        fit_secs += time.perf_counter() - t0
        device_used = est.device_used_
        best_epochs.append(est.best_epoch_)

        t1 = time.perf_counter()
        preds = est.predict(va_df, rna_df, mut_df, drug_graph_cache=graph_cache)
        pred_secs += time.perf_counter() - t1

        oof[gf.val_idx] = preds
        fm = compute_regression_metrics(va_df["auc"].to_numpy(), preds)
        fm["fold"] = gf.fold
        fm["best_epoch"] = est.best_epoch_
        fm["inner_val_rmse"] = est.best_inner_val_rmse_
        fold_metrics.append(fm)
        print(
            f"[TGSA] Fold {gf.fold + 1}/{n_folds} done | device={device_used} | "
            f"best_epoch={est.best_epoch_} | val_rmse={fm['rmse']} | val_r2={fm['r2']}",
            flush=True,
        )

    global_oof = compute_regression_metrics(dev_df["auc"].to_numpy(), oof)

    # Compare against Phase 2 M0_PerDrugMean baseline
    p2_oof = pd.read_parquet(root / "artifacts" / "phase2_baselines" / "oof_predictions.parquet")
    baseline_pred = p2_oof["pred_M0_PerDrugMean"].to_numpy(dtype=np.float32)
    pd_df, pd_summary = compute_per_drug_metrics(dev_df, oof, baseline_pred=baseline_pred)

    # Full dev fit for untouched CTRPv2 external validation
    full_model = _build_tgsa(seed)
    t_full0 = time.perf_counter()
    full_model.fit(dev_df, rna_df, mut_df, reactome_df, target_col="auc", drug_graph_cache=graph_cache)
    full_fit_sec = time.perf_counter() - t_full0

    # Evaluate on CTRPv2 without tuning on external data
    ext_preds = full_model.predict(ext_df, rna_df, mut_df, drug_graph_cache=graph_cache)
    shared_mask = ext_df["is_shared_inchikey_with_dev"].astype(bool).to_numpy()
    unseen_cell_mask = ext_df["is_unseen_cell_line"].astype(bool).to_numpy()
    ext_slices = {
        "all_ctrpv2": compute_regression_metrics(ext_df["auc"].to_numpy(), ext_preds),
        "shared_drugs_all_cells": compute_regression_metrics(
            ext_df.loc[shared_mask, "auc"].to_numpy(), ext_preds[shared_mask]
        ),
        "shared_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[shared_mask & unseen_cell_mask, "auc"].to_numpy(),
            ext_preds[shared_mask & unseen_cell_mask],
        ),
        "all_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[unseen_cell_mask, "auc"].to_numpy(), ext_preds[unseen_cell_mask]
        ),
    }

    out_dir = root / "artifacts" / "phase3_tgsa"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_pkl = models_dir / "M2_TGSA.pkl"
    with model_pkl.open("wb") as handle:
        pickle.dump(full_model, handle)

    oof_out = p2_oof[["cell_line_id", "drug_id", "drug_name", "inchikey", "auc"]].copy()
    oof_out["pred_M2_TGSA"] = oof
    oof_out.to_parquet(out_dir / "oof_predictions_tgsa.parquet", index=False)
    pd_df.to_csv(out_dir / "tgsa_per_drug_metrics.csv", index=False)

    fold_rmses = [m["rmse"] for m in fold_metrics]
    fold_r2s = [m["r2"] for m in fold_metrics if m["r2"] is not None]
    tgsa_result = {
        "model": "M2_TGSA",
        "device": device_used,
        "best_epochs_per_fold": best_epochs,
        "fold_metrics": fold_metrics,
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

    # Combine with Phase 2 baseline results for direct side-by-side comparison
    p2_json = json.loads(
        (root / "artifacts" / "phase2_baselines" / "baseline_comparison.json").read_text(encoding="utf-8")
    )
    combined = p2_json["results"] + [tgsa_result]
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "n_folds": n_folds,
        "results": combined,
    }
    (out_dir / "tgsa_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# SentinelRX Phase 3 Comparison: M0/M1 Baselines vs. M2_TGSA (Lung Pilot)",
        "",
        f"- **Device:** `{device_used}` | **Best epochs per fold:** {best_epochs}",
        "",
        "| Model | CV OOF RMSE | CV OOF R² | CV OOF Pearson | CV Per-Drug Median Pearson | Drugs Beating M0_PerDrugMean | Ext Shared-Drug Unseen-Cell RMSE (R² / Pearson) | Ext All-CTRPv2 RMSE (R²) | Fit Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in combined:
        g = r["cv_global_oof"]
        pds = r["cv_per_drug_summary"]
        ext_s = r["external_ctrpv2"]["shared_drugs_unseen_cells"]
        ext_all = r["external_ctrpv2"]["all_ctrpv2"]
        beat_str = (
            f"{pds.get('drugs_beating_per_drug_mean_rmse', '-')}/{pds.get('n_drugs_evaluated', '-')}"
            if "drugs_beating_per_drug_mean_rmse" in pds
            else "baseline"
        )
        lines.append(
            f"| {r['model']} | {g['rmse']} | {g['r2']} | {g['pearson']} | "
            f"{pds.get('pearson', {}).get('median')} | {beat_str} | "
            f"{ext_s['rmse']} ({ext_s['r2']} / {ext_s['pearson']}) | "
            f"{ext_all['rmse']} ({ext_all['r2']}) | {r['compute']['cv_total_fit_sec']} |"
        )
    (out_dir / "tgsa_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    build_manifest(
        models_dir,
        out_dir / "models_manifest.json",
        metadata_by_relpath={
            "M2_TGSA.pkl": {
                "source": "SentinelRX Phase 3 Training",
                "release": "lung_pilot_v1",
                "licence": "Internal Research Artifact",
            }
        },
    )
    audit.record(
        actor=actor,
        role=role,
        action="phase3:complete",
        object_id="phase3_tgsa_v1",
        object_version="1.0",
        reason="Completed Phase 3 M2_TGSA grouped CV and untouched external CTRPv2 evaluation",
        outcome="ALLOWED",
        details={"device": device_used, "cv_oof": global_oof},
    )
    return tgsa_result


if __name__ == "__main__":
    run_phase3_tgsa(Path(__file__).resolve().parents[3])
    md = Path(__file__).resolve().parents[3] / "artifacts" / "phase3_tgsa" / "tgsa_comparison.md"
    print(md.read_text(encoding="utf-8"))
