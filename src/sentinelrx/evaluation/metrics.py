"""Global, per-drug, and baseline-comparison evaluation metrics for SentinelRX."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R^2, Pearson r, and Spearman rho safely."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 1e-12 else float("nan")

    if len(yt) >= 3 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pearson = float(pearsonr(yt, yp).statistic)
        spearman = float(spearmanr(yt, yp).statistic)
    else:
        pearson = float("nan")
        spearman = float("nan")

    return {
        "n_samples": int(len(yt)),
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 5) if np.isfinite(r2) else None,
        "pearson": round(pearson, 5) if np.isfinite(pearson) else None,
        "spearman": round(spearman, 5) if np.isfinite(spearman) else None,
    }


def compute_per_drug_metrics(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    *,
    drug_col: str = "drug_id",
    drug_name_col: str | None = "drug_name",
    target_col: str = "auc",
    baseline_pred: np.ndarray | None = None,
    min_samples: int = 5,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute per-drug metrics and summarize median/IQR across drugs (Section 5.2)."""
    work = df[[drug_col, target_col]].copy()
    if drug_name_col and drug_name_col in df.columns:
        work["drug_name"] = df[drug_name_col].values
    work["y_pred"] = y_pred
    if baseline_pred is not None:
        work["baseline_pred"] = baseline_pred

    rows: list[dict[str, Any]] = []
    for drug_id, grp in work.groupby(drug_col):
        if len(grp) < min_samples:
            continue
        m = compute_regression_metrics(grp[target_col].to_numpy(), grp["y_pred"].to_numpy())
        row: dict[str, Any] = {
            "drug_id": drug_id,
            "drug_name": grp["drug_name"].iloc[0] if "drug_name" in grp.columns else drug_id,
            **m,
        }
        if baseline_pred is not None:
            bm = compute_regression_metrics(
                grp[target_col].to_numpy(), grp["baseline_pred"].to_numpy()
            )
            row["baseline_rmse"] = bm["rmse"]
            row["beats_baseline_rmse"] = bool(m["rmse"] < bm["rmse"])
        rows.append(row)

    per_drug_df = pd.DataFrame(rows)
    if per_drug_df.empty:
        return per_drug_df, {"n_drugs_evaluated": 0}

    def _stats(col: str) -> dict[str, float | None]:
        vals = pd.to_numeric(per_drug_df[col], errors="coerce").dropna()
        if vals.empty:
            return {"median": None, "q25": None, "q75": None, "mean": None}
        return {
            "median": round(float(vals.median()), 5),
            "q25": round(float(vals.quantile(0.25)), 5),
            "q75": round(float(vals.quantile(0.75)), 5),
            "mean": round(float(vals.mean()), 5),
        }

    summary: dict[str, Any] = {
        "n_drugs_evaluated": int(len(per_drug_df)),
        "rmse": _stats("rmse"),
        "mae": _stats("mae"),
        "r2": _stats("r2"),
        "pearson": _stats("pearson"),
        "spearman": _stats("spearman"),
    }
    if "beats_baseline_rmse" in per_drug_df.columns:
        beats = int(per_drug_df["beats_baseline_rmse"].sum())
        summary["drugs_beating_per_drug_mean_rmse"] = beats
        summary["pct_drugs_beating_per_drug_mean_rmse"] = round(beats / len(per_drug_df), 4)

    return per_drug_df, summary
