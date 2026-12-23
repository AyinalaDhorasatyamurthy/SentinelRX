"""Explanation stability checks across CV folds and ensemble members."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def compute_pairwise_stability(
    importance_maps: list[dict[str, float]],
    *,
    top_k: int = 25,
) -> dict[str, Any]:
    """Compute pairwise Spearman rank correlation and top-k Jaccard across runs/folds."""
    if len(importance_maps) < 2:
        return {
            "n_runs": len(importance_maps),
            "spearman_mean": None,
            "spearman_min": None,
            "top_k_jaccard_mean": None,
            "top_k_jaccard_min": None,
            "stability_tier": "insufficient_runs",
        }

    # Align on union of features (missing features in a fold get 0.0 importance)
    all_keys = sorted({k for mp in importance_maps for k in mp})
    vectors = [np.array([mp.get(k, 0.0) for k in all_keys], dtype=np.float64) for mp in importance_maps]
    top_sets = [
        {k for k, _ in sorted(mp.items(), key=lambda item: item[1], reverse=True)[:top_k]}
        for mp in importance_maps
    ]

    spearmans: list[float] = []
    jaccards: list[float] = []
    for i, j in combinations(range(len(importance_maps)), 2):
        rho = float(spearmanr(vectors[i], vectors[j]).statistic)
        if np.isfinite(rho):
            spearmans.append(rho)
        jaccards.append(_jaccard(top_sets[i], top_sets[j]))

    sp_mean = float(np.mean(spearmans)) if spearmans else 0.0
    sp_min = float(np.min(spearmans)) if spearmans else 0.0
    jac_mean = float(np.mean(jaccards)) if jaccards else 0.0
    jac_min = float(np.min(jaccards)) if jaccards else 0.0

    if sp_mean >= 0.70 and jac_mean >= 0.50:
        tier = "high"
    elif sp_mean >= 0.45 and jac_mean >= 0.30:
        tier = "moderate"
    else:
        tier = "low"

    return {
        "n_runs": len(importance_maps),
        "n_features_compared": len(all_keys),
        "top_k": top_k,
        "spearman_mean": round(sp_mean, 4),
        "spearman_min": round(sp_min, 4),
        "top_k_jaccard_mean": round(jac_mean, 4),
        "top_k_jaccard_min": round(jac_min, 4),
        "stability_tier": tier,
    }


def importance_dict_from_attribution(
    feature_names: list[str],
    attributions: np.ndarray,
    *,
    prefix_filter: tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Convert [N_samples, N_features] attribution matrix into global mean |attr| map."""
    mean_abs = np.abs(attributions).mean(axis=0)
    out: dict[str, float] = {}
    for idx, fname in enumerate(feature_names):
        if prefix_filter is None or fname.startswith(prefix_filter):
            out[fname] = float(mean_abs[idx])
    return out
