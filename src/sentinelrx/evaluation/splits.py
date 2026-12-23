"""Leakage-safe grouped (leave-cell-line-out) splits for SentinelRX."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


@dataclass(frozen=True)
class GroupedFold:
    """Single leave-cell-line-out cross-validation fold."""

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_cells: frozenset[str]
    val_cells: frozenset[str]


def make_leave_cell_line_out_folds(
    df: pd.DataFrame,
    *,
    cell_col: str = "cell_line_id",
    n_splits: int = 5,
    shuffle_groups_seed: int | None = 42,
) -> list[GroupedFold]:
    """Generate deterministic leave-cell-line-out CV folds with strict zero overlap.

    Note: GroupKFold assigns each group cleanly to one test fold; optional
    seeded group shuffling randomizes fold assignment while remaining deterministic.
    """
    if cell_col not in df.columns:
        raise ValueError(f"Missing cell column '{cell_col}'.")

    groups = df[cell_col].astype(str).to_numpy()
    unique_groups = sorted(set(groups))
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} grouped folds from {len(unique_groups)} unique cell lines."
        )

    if shuffle_groups_seed is not None:
        rng = np.random.default_rng(shuffle_groups_seed)
        permuted = list(unique_groups)
        rng.shuffle(permuted)
        remap = {g: f"G{idx:05d}" for idx, g in enumerate(permuted)}
        splitter_groups = np.array([remap[g] for g in groups])
    else:
        splitter_groups = groups

    gkf = GroupKFold(n_splits=n_splits)
    folds: list[GroupedFold] = []
    for fold_idx, (tr, va) in enumerate(gkf.split(df, groups=splitter_groups)):
        tr_cells = frozenset(groups[tr])
        va_cells = frozenset(groups[va])
        overlap = tr_cells & va_cells
        if overlap:
            raise AssertionError(f"Cell-line leakage detected in fold {fold_idx}: {len(overlap)} shared.")
        folds.append(
            GroupedFold(
                fold=fold_idx,
                train_idx=tr,
                val_idx=va,
                train_cells=tr_cells,
                val_cells=va_cells,
            )
        )
    return folds
