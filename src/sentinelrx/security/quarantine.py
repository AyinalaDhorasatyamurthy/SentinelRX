"""Anomaly screening and quarantine isolation for drug-response records."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.rbac import require_permission


@dataclass(frozen=True)
class ScreeningResult:
    """Partition of clean approved records vs. quarantined suspicious records."""

    clean_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    reason_counts: dict[str, int]


def screen_response_records(
    df: pd.DataFrame,
    *,
    cell_col: str = "cell_line_id",
    drug_col: str = "drug_id",
    auc_col: str = "auc",
    zscore_col: str | None = "z_score",
    smiles_verified_col: str | None = "compound_verified",
    auc_min: float = 0.0,
    auc_max: float = 1.0,
    replicate_spread_max: float = 0.35,
    zscore_abs_max: float = 6.0,
) -> ScreeningResult:
    """Screen response records for poisoning, range violations, and label conflicts.

    Any flagged record is isolated into quarantined_df with explicit quarantine_reason.
    """
    work = df.copy()
    reasons: list[list[str]] = [[] for _ in range(len(work))]

    auc_vals = pd.to_numeric(work[auc_col], errors="coerce")
    bad_finite = ~np.isfinite(auc_vals)
    out_of_bounds = (~bad_finite) & ((auc_vals < auc_min) | (auc_vals > auc_max))

    for idx in np.where(bad_finite)[0]:
        reasons[idx].append("INVALID_OR_NONFINITE_AUC")
    for idx in np.where(out_of_bounds)[0]:
        reasons[idx].append("OUT_OF_RANGE_AUC")

    if zscore_col and zscore_col in work.columns:
        z_vals = pd.to_numeric(work[zscore_col], errors="coerce")
        z_outliers = z_vals.notna() & (z_vals.abs() > zscore_abs_max)
        for idx in np.where(z_outliers)[0]:
            reasons[idx].append("EXTREME_ZSCORE_OUTLIER")

    if smiles_verified_col and smiles_verified_col in work.columns:
        unverified = ~work[smiles_verified_col].fillna(False).astype(bool)
        for idx in np.where(unverified)[0]:
            reasons[idx].append("UNVERIFIED_COMPOUND_IDENTITY")

    # Exact duplicate rows or conflicting replicate labels for (cell_line_id, drug_id)
    work["_auc_dedup"] = auc_vals.round(6)
    dup_mask = work.duplicated(subset=[cell_col, drug_col, "_auc_dedup"], keep="first")
    work.drop(columns=["_auc_dedup"], inplace=True)
    for idx in np.where(dup_mask)[0]:
        reasons[idx].append("EXACT_DUPLICATE_RECORD")

    # Conflicting replicate spread across non-quarantined-range rows
    pair_stats = (
        work.assign(_auc_num=auc_vals)
        .groupby([cell_col, drug_col], dropna=False)["_auc_num"]
        .agg(["min", "max", "count"])
    )
    pair_stats["spread"] = pair_stats["max"] - pair_stats["min"]
    conflicting_pairs = set(
        pair_stats.index[(pair_stats["count"] > 1) & (pair_stats["spread"] > replicate_spread_max)]
    )
    if conflicting_pairs:
        keys = list(zip(work[cell_col], work[drug_col]))
        for idx, key in enumerate(keys):
            if key in conflicting_pairs:
                reasons[idx].append("CONFLICTING_REPLICATE_LABEL")

    work["quarantine_reason"] = [";".join(r) if r else "" for r in reasons]
    is_quarantined = work["quarantine_reason"] != ""

    quarantined_df = work[is_quarantined].copy()
    clean_df = work[~is_quarantined].drop(columns=["quarantine_reason"]).copy()

    counts: dict[str, int] = {}
    for reason_str in quarantined_df["quarantine_reason"]:
        for token in reason_str.split(";"):
            counts[token] = counts.get(token, 0) + 1

    return ScreeningResult(
        clean_df=clean_df,
        quarantined_df=quarantined_df,
        reason_counts=counts,
    )


def save_quarantine(
    quarantined_df: pd.DataFrame,
    quarantine_dir: Path,
    dataset_name: str,
    reason_counts: dict[str, int],
) -> Path:
    """Persist quarantined rows and summary metadata under data/quarantine/."""
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = quarantine_dir / f"{dataset_name}_quarantined.parquet"
    quarantined_df.to_parquet(out_parquet, index=False)

    meta = {
        "dataset": dataset_name,
        "quarantined_at_utc": datetime.now(timezone.utc).isoformat(),
        "record_count": int(len(quarantined_df)),
        "reason_counts": reason_counts,
        "status": "ISOLATED_PENDING_REVIEW",
    }
    meta_path = quarantine_dir / f"{dataset_name}_quarantine_summary.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_parquet


def approve_quarantined_records(
    *,
    quarantine_parquet: Path,
    record_indices: list[int],
    actor: str,
    role: str,
    reason: str,
    audit: AuditTrail,
) -> pd.DataFrame:
    """Release explicitly reviewed records only when actor holds quarantine:approve."""
    require_permission(
        actor=actor,
        role=role,
        permission="quarantine:approve",
        object_id=quarantine_parquet.name,
        reason=reason,
        audit=audit,
    )
    qdf = pd.read_parquet(quarantine_parquet)
    approved = qdf.iloc[record_indices].copy()
    remaining = qdf.drop(qdf.index[record_indices]).copy()
    remaining.to_parquet(quarantine_parquet, index=False)
    return approved
