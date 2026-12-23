"""Phase 5 runner: M4_GaussNNEns (5 members), calibration, AUURC/MSE@k, and OOD checks."""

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
from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.evaluation.uncertainty import (
    DomainFitDetector,
    evaluate_controlled_ood_shifts,
    evaluate_uncertainty_quality,
)
from sentinelrx.models.gauss_nn_ens import GaussNNEnsModel
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import build_manifest, verify_manifest
from sentinelrx.security.rbac import require_permission


def run_phase5_reliability(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
) -> dict[str, Any]:
    """Train M4_GaussNNEns (5 members), calibrate uncertainty, and benchmark OOD detection."""
    cfg = yaml.safe_load((root / "configs" / "phase5_reliability.yaml").read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    n_folds = int(cfg["n_folds"])

    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")
    require_permission(
        actor=actor,
        role=role,
        permission="model:train",
        object_id="phase5_reliability_v1",
        reason="Train M4_GaussNNEns ensemble, calibration, and OOD domain-fit detector",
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
    p2_oof = pd.read_parquet(root / "artifacts" / "phase2_baselines" / "oof_predictions.parquet")
    baseline_pred = p2_oof["pred_M0_PerDrugMean"].to_numpy(dtype=np.float32)

    f_cfg = cfg["features"]
    g_cfg = cfg["gauss_nn_ens"]
    o_cfg = cfg["ood"]

    def _build_ens(fold_seed: int) -> GaussNNEnsModel:
        return GaussNNEnsModel(
            n_members=int(g_cfg["n_members"]),
            rna_top_k=int(f_cfg["rna_top_k"]),
            mut_top_k=int(f_cfg["mut_top_k"]),
            morgan_radius=int(f_cfg["morgan_radius"]),
            morgan_bits=int(f_cfg["morgan_bits"]),
            hidden_dim=int(g_cfg["hidden_dim"]),
            dropout=float(g_cfg["dropout"]),
            batch_size=int(g_cfg["batch_size"]),
            max_epochs=int(g_cfg["max_epochs"]),
            patience=int(g_cfg["patience"]),
            inner_val_fraction=float(g_cfg["inner_val_fraction"]),
            lr=float(g_cfg["lr"]),
            weight_decay=float(g_cfg["weight_decay"]),
            use_amp=bool(g_cfg["use_amp"]),
            seed=fold_seed,
        )

    n = len(dev_df)
    oof_mean = np.empty(n, dtype=np.float32)
    oof_aleatoric = np.empty(n, dtype=np.float32)
    oof_epistemic = np.empty(n, dtype=np.float32)
    oof_raw_std = np.empty(n, dtype=np.float32)
    oof_cal_std = np.empty(n, dtype=np.float32)
    oof_low90 = np.empty(n, dtype=np.float32)
    oof_high90 = np.empty(n, dtype=np.float32)
    oof_cell_ood = np.empty(n, dtype=bool)
    oof_drug_ood = np.empty(n, dtype=bool)
    oof_is_ood = np.empty(n, dtype=bool)

    fold_metrics: list[dict[str, Any]] = []
    fit_secs = 0.0
    pred_secs = 0.0
    device_used = "cpu"
    fold0_ood_eval: dict[str, Any] = {}

    for gf in folds:
        tr_df = dev_df.iloc[gf.train_idx].reset_index(drop=True)
        va_df = dev_df.iloc[gf.val_idx].reset_index(drop=True)
        est = _build_ens(seed + gf.fold)

        t0 = time.perf_counter()
        est.fit(tr_df, rna_df, mut_df, target_col="auc")
        fit_secs += time.perf_counter() - t0
        device_used = est.device_used_

        assert est.cell_transform_ is not None
        detector = DomainFitDetector(
            pca_components=int(o_cfg["pca_components"]),
            cell_quantile=float(o_cfg["cell_quantile"]),
            drug_max_tanimoto_min=float(o_cfg["drug_max_tanimoto_min"]),
            morgan_radius=int(f_cfg["morgan_radius"]),
            morgan_bits=int(f_cfg["morgan_bits"]),
        ).fit(tr_df, est.cell_transform_, rna_df, mut_df)

        t1 = time.perf_counter()
        u_out = est.predict_with_uncertainty(va_df, rna_df, mut_df)
        ood_df = detector.score_pairs(va_df, est.cell_transform_, rna_df, mut_df)
        pred_secs += time.perf_counter() - t1

        oof_mean[gf.val_idx] = u_out.mean
        oof_aleatoric[gf.val_idx] = u_out.aleatoric_std
        oof_epistemic[gf.val_idx] = u_out.epistemic_std
        oof_raw_std[gf.val_idx] = u_out.total_std
        oof_cal_std[gf.val_idx] = u_out.calibrated_std
        oof_low90[gf.val_idx] = u_out.interval_low_90
        oof_high90[gf.val_idx] = u_out.interval_high_90
        oof_cell_ood[gf.val_idx] = ood_df["cell_ood"].to_numpy()
        oof_drug_ood[gf.val_idx] = ood_df["drug_ood"].to_numpy()
        oof_is_ood[gf.val_idx] = ood_df["is_ood"].to_numpy()

        fm = compute_regression_metrics(va_df["auc"].to_numpy(), u_out.mean)
        fm["fold"] = gf.fold
        fm["calibration_scale"] = round(est.calibration_scale_, 4)
        fold_metrics.append(fm)

        if gf.fold == 0:
            fold0_ood_eval = evaluate_controlled_ood_shifts(
                detector=detector,
                model=est,
                in_dist_df=va_df,
                ext_df=ext_df,
                rna_df=rna_df,
                mut_dmg_df=mut_df,
                seed=seed,
            )

        print(
            f"[M4_GaussNNEns] Fold {gf.fold + 1}/{n_folds} | device={device_used} | "
            f"val_rmse={fm['rmse']} | val_r2={fm['r2']} | cal_scale={fm['calibration_scale']}",
            flush=True,
        )

    y_true_all = dev_df["auc"].to_numpy()
    global_oof = compute_regression_metrics(y_true_all, oof_mean)
    pd_df, pd_summary = compute_per_drug_metrics(dev_df, oof_mean, baseline_pred=baseline_pred)
    unc_oof = evaluate_uncertainty_quality(
        y_true_all,
        oof_mean,
        oof_raw_std,
        oof_cal_std,
        aleatoric_std=oof_aleatoric,
        epistemic_std=oof_epistemic,
    )

    # Full dev fit + DomainFitDetector for external CTRPv2 and artifact serialization
    full_model = _build_ens(seed)
    t_full0 = time.perf_counter()
    full_model.fit(dev_df, rna_df, mut_df, target_col="auc")
    full_fit_sec = time.perf_counter() - t_full0
    assert full_model.cell_transform_ is not None

    full_detector = DomainFitDetector(
        pca_components=int(o_cfg["pca_components"]),
        cell_quantile=float(o_cfg["cell_quantile"]),
        drug_max_tanimoto_min=float(o_cfg["drug_max_tanimoto_min"]),
        morgan_radius=int(f_cfg["morgan_radius"]),
        morgan_bits=int(f_cfg["morgan_bits"]),
    ).fit(dev_df, full_model.cell_transform_, rna_df, mut_df)

    ext_unc = full_model.predict_with_uncertainty(ext_df, rna_df, mut_df)
    ext_ood = full_detector.score_pairs(ext_df, full_model.cell_transform_, rna_df, mut_df)
    shared_mask = ext_df["is_shared_inchikey_with_dev"].astype(bool).to_numpy()
    unseen_cell_mask = ext_df["is_unseen_cell_line"].astype(bool).to_numpy()

    ext_slices = {
        "all_ctrpv2": compute_regression_metrics(ext_df["auc"].to_numpy(), ext_unc.mean),
        "shared_drugs_all_cells": compute_regression_metrics(
            ext_df.loc[shared_mask, "auc"].to_numpy(), ext_unc.mean[shared_mask]
        ),
        "shared_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[shared_mask & unseen_cell_mask, "auc"].to_numpy(),
            ext_unc.mean[shared_mask & unseen_cell_mask],
        ),
        "all_drugs_unseen_cells": compute_regression_metrics(
            ext_df.loc[unseen_cell_mask, "auc"].to_numpy(), ext_unc.mean[unseen_cell_mask]
        ),
    }
    ext_unc_shared = evaluate_uncertainty_quality(
        ext_df.loc[shared_mask, "auc"].to_numpy(),
        ext_unc.mean[shared_mask],
        ext_unc.total_std[shared_mask],
        ext_unc.calibrated_std[shared_mask],
        aleatoric_std=ext_unc.aleatoric_std[shared_mask],
        epistemic_std=ext_unc.epistemic_std[shared_mask],
    )
    ext_unc_all = evaluate_uncertainty_quality(
        ext_df["auc"].to_numpy(),
        ext_unc.mean,
        ext_unc.total_std,
        ext_unc.calibrated_std,
        aleatoric_std=ext_unc.aleatoric_std,
        epistemic_std=ext_unc.epistemic_std,
    )

    out_dir = root / "artifacts" / "phase5_reliability"
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_pkl = models_dir / "M4_GaussNNEns.pkl"
    with model_pkl.open("wb") as handle:
        pickle.dump({"model": full_model, "ood_detector": full_detector}, handle)

    oof_out = p2_oof[["cell_line_id", "drug_id", "drug_name", "inchikey", "auc"]].copy()
    oof_out["pred_M4_GaussNNEns"] = oof_mean
    oof_out["aleatoric_std"] = oof_aleatoric
    oof_out["epistemic_std"] = oof_epistemic
    oof_out["raw_total_std"] = oof_raw_std
    oof_out["calibrated_std"] = oof_cal_std
    oof_out["interval_low_90"] = oof_low90
    oof_out["interval_high_90"] = oof_high90
    oof_out["cell_ood"] = oof_cell_ood
    oof_out["drug_ood"] = oof_drug_ood
    oof_out["is_ood"] = oof_is_ood
    oof_out.to_parquet(out_dir / "oof_uncertainty.parquet", index=False)
    pd_df.to_csv(out_dir / "gaussnn_per_drug_metrics.csv", index=False)

    fold_rmses = [m["rmse"] for m in fold_metrics]
    fold_r2s = [m["r2"] for m in fold_metrics if m["r2"] is not None]
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "M4_GaussNNEns",
        "n_members": int(g_cfg["n_members"]),
        "device": device_used,
        "cv_global_oof": global_oof,
        "cv_fold_rmse_mean": round(float(np.mean(fold_rmses)), 5),
        "cv_fold_rmse_std": round(float(np.std(fold_rmses)), 5),
        "cv_fold_r2_mean": round(float(np.mean(fold_r2s)), 5) if fold_r2s else None,
        "cv_fold_r2_std": round(float(np.std(fold_r2s)), 5) if fold_r2s else None,
        "cv_per_drug_summary": pd_summary,
        "cv_uncertainty_quality": unc_oof,
        "external_ctrpv2_accuracy": ext_slices,
        "external_ctrpv2_uncertainty_shared": ext_unc_shared,
        "external_ctrpv2_uncertainty_all": ext_unc_all,
        "ood_shift_evaluation_fold0": fold0_ood_eval,
        "external_full_ood_summary": {
            "ctrpv2_ood_rate": round(float(ext_ood["is_ood"].mean()), 4),
            "ctrpv2_cell_ood_rate": round(float(ext_ood["cell_ood"].mean()), 4),
            "ctrpv2_drug_ood_rate": round(float(ext_ood["drug_ood"].mean()), 4),
        },
        "compute": {
            "cv_total_fit_sec": round(fit_secs, 3),
            "cv_total_predict_sec": round(pred_secs, 3),
            "full_fit_sec": round(full_fit_sec, 3),
            "artifact_size_kb": round(model_pkl.stat().st_size / 1024.0, 2),
        },
    }
    (out_dir / "reliability_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    cal = unc_oof["calibrated_calibration"]
    raw_c = unc_oof["raw_calibration"]
    sr = unc_oof["selective_risk"]
    md_lines = [
        "# SentinelRX Phase 5 Reliability Report (`M4_GaussNNEns` — 5 Members)",
        "",
        f"- **Device:** `{device_used}` | **CV OOF RMSE:** `{global_oof['rmse']}` | **CV OOF R²:** `{global_oof['r2']}` | **Per-Drug Median Pearson:** `{pd_summary['pearson']['median']}` | **Drugs Beating M0_PerDrugMean:** `{pd_summary['drugs_beating_per_drug_mean_rmse']}/{pd_summary['n_drugs_evaluated']}`",
        f"- **External CTRPv2 Shared-Drug Unseen-Cell:** `RMSE={ext_slices['shared_drugs_unseen_cells']['rmse']}`, `R²={ext_slices['shared_drugs_unseen_cells']['r2']}`, `Pearson={ext_slices['shared_drugs_unseen_cells']['pearson']}` | **All CTRPv2:** `RMSE={ext_slices['all_ctrpv2']['rmse']}`, `R²={ext_slices['all_ctrpv2']['r2']}`",
        f"- **Fit Time (5-fold CV):** `{round(fit_secs, 2)}s`",
        "",
        "## Uncertainty Quality (Assessed Independently of Point Accuracy)",
        f"- **Raw 90% Interval Coverage / Width:** `{raw_c['coverage_90']:.1%}` / `{raw_c['mean_width_90']}` (RMSCE: `{raw_c['rms_calibration_error']}`)",
        f"- **Calibrated 90% Interval Coverage / Width:** `{cal['coverage_90']:.1%}` / `{cal['mean_width_90']}` (RMSCE: `{cal['rms_calibration_error']}`)",
        f"- **Uncertainty–Error Spearman (Total / Aleatoric / Epistemic):** `{unc_oof['uncertainty_error_spearman']}` / `{unc_oof['aleatoric_error_spearman']}` / `{unc_oof['epistemic_error_spearman']}`",
        f"- **Selective Risk (`MSE@10%` → `MSE@100%`):** `{sr['mse_at_10pct']}` → `{sr['mse_at_100pct']}` (Top-10% MSE reduction: `{sr['relative_mse_reduction_top10pct']:.1%}`, `AUURC={sr['auurc']}`)",
        "",
        "## Controlled OOD / Domain-Shift Detection (Fold 0 Training-Only Detector)",
        f"- **In-Distribution Holdout False-Alarm Rate (Combined / Cell-only):** `{fold0_ood_eval['in_dist_false_alarm_rate']:.1%}` / `{fold0_ood_eval['in_dist_cell_false_alarm_rate']:.1%}`",
        f"- **Controlled +3 SD RNA Shift Detection Rate / AUROC:** `{fold0_ood_eval['omics_shift_detection_rate']:.1%}` / `{fold0_ood_eval['omics_shift_auroc']}`",
        f"- **Epistemic Std Shift (In-Dist → +3 SD RNA Shift):** `{fold0_ood_eval['in_dist_mean_epistemic_std']}` → `{fold0_ood_eval['omics_shift_mean_epistemic_std']}`",
        f"- **CTRPv2 Epistemic Std (Shared Drugs → Unseen Drugs):** `{fold0_ood_eval['ctrpv2_shared_mean_epistemic_std']}` → `{fold0_ood_eval['ctrpv2_unseen_mean_epistemic_std']}`",
    ]
    (out_dir / "reliability_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    build_manifest(
        models_dir,
        out_dir / "models_manifest.json",
        metadata_by_relpath={
            "M4_GaussNNEns.pkl": {
                "source": "SentinelRX Phase 5 Training",
                "release": "lung_pilot_v1",
                "licence": "Internal Research Artifact",
            }
        },
    )
    audit.record(
        actor=actor,
        role=role,
        action="phase5:complete",
        object_id="phase5_reliability_v1",
        object_version="1.0",
        reason="Completed Phase 5 M4_GaussNNEns ensemble, calibration, and OOD evaluation",
        outcome="ALLOWED",
    )
    return report


if __name__ == "__main__":
    run_phase5_reliability(Path(__file__).resolve().parents[3])
    md = Path(__file__).resolve().parents[3] / "artifacts" / "phase5_reliability" / "reliability_report.md"
    print(md.read_text(encoding="utf-8"))
