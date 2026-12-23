"""Phase 2 baseline runner: leakage-safe 5-fold grouped CV + untouched CTRPv2 check."""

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
from sentinelrx.models.baselines import (
    GlobalMeanBaseline,
    LightGBMComparator,
    PerDrugElasticNetModel,
    PerDrugMeanBaseline,
)
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import build_manifest, verify_manifest
from sentinelrx.security.rbac import require_permission


def _eval_external_slices(
    model: Any,
    ext_df: pd.DataFrame,
    rna_df: pd.DataFrame,
    mut_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate a full-dev-fitted model on CTRPv2 without any tuning on external data."""
    preds_all = model.predict(ext_df, rna_df=rna_df, mut_dmg_df=mut_df)
    shared_mask = ext_df["is_shared_inchikey_with_dev"].astype(bool).to_numpy()
    unseen_cell_mask = ext_df["is_unseen_cell_line"].astype(bool).to_numpy()

    slices: dict[str, Any] = {
        "all_ctrpv2": compute_regression_metrics(ext_df["auc"].to_numpy(), preds_all),
        "shared_drugs_all_cells": compute_regression_metrics(
            ext_df.loc[shared_mask, "auc"].to_numpy(), preds_all[shared_mask]
        ),
        "shared_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[shared_mask & unseen_cell_mask, "auc"].to_numpy(),
            preds_all[shared_mask & unseen_cell_mask],
        ),
        "all_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[unseen_cell_mask, "auc"].to_numpy(),
            preds_all[unseen_cell_mask],
        ),
    }
    return slices


def run_phase2_baselines(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
) -> dict[str, Any]:
    """Run M0 and M1 baselines under identical 5-fold leave-cell-line-out CV."""
    cfg = yaml.safe_load((root / "configs" / "phase2_baselines.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_folds = int(cfg["n_folds"])

    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")
    require_permission(
        actor=actor,
        role=role,
        permission="model:train",
        object_id="phase2_baselines_v1",
        reason="Train and evaluate M0/M1 baselines on verified Lung pilot data",
        audit=audit,
    )

    processed_dir = root / "data" / "processed"
    verify_manifest(processed_dir, root / "data" / "manifests" / "processed_manifest.json")

    dev_df = pd.read_parquet(processed_dir / "gdsc2_lung_responses.parquet").reset_index(drop=True)
    ext_df = pd.read_parquet(processed_dir / "ctrpv2_lung_external.parquet").reset_index(drop=True)
    rna_df = pd.read_parquet(processed_dir / "lung_rna_expression.parquet")
    mut_df = pd.read_parquet(processed_dir / "lung_mut_damaging.parquet")

    folds = make_leave_cell_line_out_folds(
        dev_df, cell_col="cell_line_id", n_splits=n_folds, shuffle_groups_seed=seed
    )

    feat_cfg = cfg["features"]
    enet_cfg = cfg["models"]["elastic_net"]
    lgb_cfg = cfg["models"]["lightgbm"]

    builders: list[tuple[str, Callable[[], Any]]] = [
        ("M0_GlobalMean", lambda: GlobalMeanBaseline()),
        ("M0_PerDrugMean", lambda: PerDrugMeanBaseline()),
        (
            "M1_PerDrugElasticNet",
            lambda: PerDrugElasticNetModel(
                alpha=float(enet_cfg["alpha"]),
                l1_ratio=float(enet_cfg["l1_ratio"]),
                max_iter=int(enet_cfg["max_iter"]),
                min_train_samples=int(enet_cfg["min_train_samples"]),
                rna_top_k=int(enet_cfg["rna_top_k"]),
                mut_top_k=int(enet_cfg["mut_top_k"]),
                seed=seed,
            ),
        ),
        (
            "M1_LightGBM",
            lambda: LightGBMComparator(
                rna_top_k=int(feat_cfg["rna_top_k"]),
                mut_top_k=int(feat_cfg["mut_top_k"]),
                morgan_radius=int(feat_cfg["morgan_radius"]),
                morgan_bits=int(feat_cfg["morgan_bits"]),
                lgb_params=dict(lgb_cfg),
                seed=seed,
            ),
        ),
    ]

    out_dir = root / "artifacts" / "phase2_baselines"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    oof_predictions: dict[str, np.ndarray] = {}
    per_drug_frames: list[pd.DataFrame] = []
    results: list[dict[str, Any]] = []

    for model_name, build_fn in builders:
        oof = np.empty(len(dev_df), dtype=np.float32)
        fold_metrics: list[dict[str, Any]] = []
        fit_secs = 0.0
        pred_secs = 0.0

        for gf in folds:
            tr_df = dev_df.iloc[gf.train_idx].reset_index(drop=True)
            va_df = dev_df.iloc[gf.val_idx].reset_index(drop=True)
            est = build_fn()

            t0 = time.perf_counter()
            est.fit(tr_df, rna_df=rna_df, mut_dmg_df=mut_df, target_col="auc")
            fit_secs += time.perf_counter() - t0

            t1 = time.perf_counter()
            preds = est.predict(va_df, rna_df=rna_df, mut_dmg_df=mut_df)
            pred_secs += time.perf_counter() - t1

            oof[gf.val_idx] = preds
            fm = compute_regression_metrics(va_df["auc"].to_numpy(), preds)
            fm["fold"] = gf.fold
            fold_metrics.append(fm)

        oof_predictions[model_name] = oof
        global_oof = compute_regression_metrics(dev_df["auc"].to_numpy(), oof)

        baseline_oof = oof_predictions.get("M0_PerDrugMean")
        pd_df, pd_summary = compute_per_drug_metrics(
            dev_df,
            oof,
            baseline_pred=None if model_name == "M0_PerDrugMean" else baseline_oof,
        )
        if not pd_df.empty:
            pd_df["model"] = model_name
            per_drug_frames.append(pd_df)

        # Fit once on full dev dataset for untouched external evaluation & artifact storage
        full_model = build_fn()
        t_full0 = time.perf_counter()
        full_model.fit(dev_df, rna_df=rna_df, mut_dmg_df=mut_df, target_col="auc")
        full_fit_sec = time.perf_counter() - t_full0

        ext_slices = _eval_external_slices(full_model, ext_df, rna_df, mut_df)

        model_pkl = models_dir / f"{model_name}.pkl"
        with model_pkl.open("wb") as handle:
            pickle.dump(full_model, handle)

        fold_rmses = [m["rmse"] for m in fold_metrics]
        fold_r2s = [m["r2"] for m in fold_metrics if m["r2"] is not None]
        results.append(
            {
                "model": model_name,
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

    # Save OOF predictions for reproducibility & downstream comparison
    oof_df = dev_df[["cell_line_id", "drug_id", "drug_name", "inchikey", "auc"]].copy()
    for mname, arr in oof_predictions.items():
        oof_df[f"pred_{mname}"] = arr
    oof_df.to_parquet(out_dir / "oof_predictions.parquet", index=False)

    if per_drug_frames:
        pd.concat(per_drug_frames, ignore_index=True).to_csv(
            out_dir / "per_drug_metrics.csv", index=False
        )

    report_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "n_folds": n_folds,
        "split_strategy": "leave_cell_line_out (GroupKFold)",
        "dev_pairs": int(len(dev_df)),
        "dev_cell_lines": int(dev_df["cell_line_id"].nunique()),
        "dev_drugs": int(dev_df["drug_id"].nunique()),
        "results": results,
    }
    (out_dir / "baseline_comparison.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    lines = [
        "# SentinelRX Phase 2 Baseline Comparison (Lung Pilot — Leave-Cell-Line-Out 5-Fold CV)",
        "",
        f"- **Dev Cohort:** {len(dev_df)} pairs | {dev_df['cell_line_id'].nunique()} cell lines | {dev_df['drug_id'].nunique()} drugs",
        f"- **External CTRPv2 Cohort (Untouched):** {len(ext_df)} pairs | {ext_df['cell_line_id'].nunique()} cell lines ({ext_df.loc[ext_df['is_unseen_cell_line'], 'cell_line_id'].nunique()} unseen)",
        "",
        "## Internal 5-Fold Grouped CV & External CTRPv2 Results",
        "| Model | CV OOF RMSE | CV OOF R² | CV OOF Pearson | CV Per-Drug Median R² | CV Per-Drug Median Pearson | Drugs Beating M0_PerDrugMean | Ext Shared-Drug Unseen-Cell RMSE (R² / Pearson) | Fit Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        g = r["cv_global_oof"]
        pds = r["cv_per_drug_summary"]
        ext = r["external_ctrpv2"]["shared_drugs_unseen_cells"]
        beat_str = (
            f"{pds.get('drugs_beating_per_drug_mean_rmse', '-')}/{pds.get('n_drugs_evaluated', '-')}"
            if "drugs_beating_per_drug_mean_rmse" in pds
            else "baseline"
        )
        pd_r2 = pds.get("r2", {}).get("median")
        pd_pr = pds.get("pearson", {}).get("median")
        lines.append(
            f"| {r['model']} | {g['rmse']} | {g['r2']} | {g['pearson']} | "
            f"{pd_r2} | {pd_pr} | {beat_str} | "
            f"{ext['rmse']} ({ext['r2']} / {ext['pearson']}) | {r['compute']['cv_total_fit_sec']} |"
        )
    (out_dir / "baseline_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    build_manifest(
        models_dir,
        out_dir / "models_manifest.json",
        metadata_by_relpath={
            f"{r['model']}.pkl": {
                "source": "SentinelRX Phase 2 Training",
                "release": "lung_pilot_v1",
                "licence": "Internal Research Artifact",
            }
            for r in results
        },
    )

    audit.record(
        actor=actor,
        role=role,
        action="phase2:complete",
        object_id="phase2_baselines_v1",
        object_version="1.0",
        reason="Completed Phase 2 M0/M1 grouped CV and untouched external CTRPv2 evaluation",
        outcome="ALLOWED",
    )
    return report_payload


if __name__ == "__main__":
    payload = run_phase2_baselines(Path(__file__).resolve().parents[3])
    print(Path(__file__).resolve().parents[3] / "artifacts" / "phase2_baselines" / "baseline_comparison.md")
    print((Path(__file__).resolve().parents[3] / "artifacts" / "phase2_baselines" / "baseline_comparison.md").read_text(encoding="utf-8"))
