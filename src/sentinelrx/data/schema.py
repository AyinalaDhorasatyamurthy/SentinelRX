"""Strict schema validation for SentinelRX ingestion and inference payloads."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DEPMAP_MODEL_RE = re.compile(r"^ACH-\d{6}$")


class SchemaValidationError(ValueError):
    """Raised when an input table or payload fails required schema checks."""


def validate_response_table(
    df: pd.DataFrame,
    *,
    required_cols: tuple[str, ...] = ("cell_line_id", "drug_id", "auc"),
    require_depmap_id_format: bool = True,
) -> None:
    """Validate response dataframe columns, non-emptiness, ID format, and numeric AUC."""
    if df.empty:
        raise SchemaValidationError("Response table is empty.")

    missing = set(required_cols) - set(df.columns)
    if missing:
        raise SchemaValidationError(f"Missing required columns: {sorted(missing)}")

    for col in ("cell_line_id", "drug_id"):
        if col in df.columns and df[col].isna().any():
            raise SchemaValidationError(f"Column '{col}' contains null values.")

    if require_depmap_id_format and "cell_line_id" in df.columns:
        bad_ids = [
            cid
            for cid in df["cell_line_id"].astype(str).str.strip().unique()
            if not DEPMAP_MODEL_RE.match(cid)
        ]
        if bad_ids:
            raise SchemaValidationError(
                f"Invalid DepMap ModelID format (expected ACH-XXXXXX): {bad_ids[:5]}"
            )

    if "auc" in df.columns:
        coerced = pd.to_numeric(df["auc"], errors="coerce")
        # Allow NaN/Out-of-range to reach quarantine only if explicitly numeric-coercible?
        # Non-numeric strings (e.g., injected text payloads) must fail schema validation immediately.
        raw_non_null = df["auc"].notna()
        non_numeric = raw_non_null & coerced.isna()
        if non_numeric.any():
            raise SchemaValidationError(
                f"Column 'auc' contains {int(non_numeric.sum())} non-numeric values."
            )


def validate_omics_matrix(df: pd.DataFrame, *, matrix_name: str, allow_nan: bool = False) -> None:
    """Validate cell-line-indexed numeric omics matrix without silent zero-filling."""
    if df.empty:
        raise SchemaValidationError(f"Omics matrix '{matrix_name}' is empty.")
    if df.index.has_duplicates:
        raise SchemaValidationError(f"Omics matrix '{matrix_name}' has duplicate ModelID rows.")
    bad_ids = [idx for idx in df.index.astype(str) if not DEPMAP_MODEL_RE.match(idx)]
    if bad_ids:
        raise SchemaValidationError(
            f"Omics matrix '{matrix_name}' has invalid ModelID index entries: {bad_ids[:5]}"
        )
    vals = df.to_numpy(dtype=np.float32, copy=False)
    if not allow_nan and not np.isfinite(vals).all():
        raise SchemaValidationError(
            f"Omics matrix '{matrix_name}' contains NaN or Inf values (silent zero-fill forbidden)."
        )
