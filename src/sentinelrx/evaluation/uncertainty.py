"""Uncertainty calibration, selective-risk (AUURC/MSE@k), and OOD domain-fit evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from sentinelrx.features.pipeline import CellFeatureTransform, compute_morgan_fingerprints

CALIBRATION_LEVELS = (0.50, 0.80, 0.90, 0.95)


def evaluate_uncertainty_quality(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    raw_std: np.ndarray,
    calibrated_std: np.ndarray,
    *,
    aleatoric_std: np.ndarray | None = None,
    epistemic_std: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assess uncertainty calibration, ranking, MSE@k, and AUURC independently of accuracy."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(yt - yp)
    sq_err = (yt - yp) ** 2

    def _calib_stats(std_arr: np.ndarray) -> dict[str, Any]:
        std = np.maximum(np.asarray(std_arr, dtype=np.float64), 1e-6)
        curve = []
        sq_diffs = []
        for level in CALIBRATION_LEVELS:
            z = float(norm.ppf(0.5 + level / 2.0))
            half_w = z * std
            covered = float(np.mean(abs_err <= half_w))
            width = float(np.mean(2.0 * half_w))
            curve.append(
                {
                    "nominal": level,
                    "observed": round(covered, 4),
                    "mean_width": round(width, 5),
                }
            )
            sq_diffs.append((covered - level) ** 2)
        return {
            "curve": curve,
            "rms_calibration_error": round(float(np.sqrt(np.mean(sq_diffs))), 5),
            "coverage_90": curve[2]["observed"],
            "mean_width_90": curve[2]["mean_width"],
        }

    cal_std = np.maximum(np.asarray(calibrated_std, dtype=np.float64), 1e-6)
    rank_corr = float(spearmanr(cal_std, abs_err).statistic) if len(yt) >= 3 else float("nan")

    out: dict[str, Any] = {
        "raw_calibration": _calib_stats(raw_std),
        "calibrated_calibration": _calib_stats(cal_std),
        "uncertainty_error_spearman": round(rank_corr, 5) if np.isfinite(rank_corr) else None,
    }
    if aleatoric_std is not None and epistemic_std is not None and len(yt) >= 3:
        al_corr = float(spearmanr(aleatoric_std, abs_err).statistic)
        ep_corr = float(spearmanr(epistemic_std, abs_err).statistic)
        out["aleatoric_error_spearman"] = round(al_corr, 5) if np.isfinite(al_corr) else None
        out["epistemic_error_spearman"] = round(ep_corr, 5) if np.isfinite(ep_corr) else None

    # Selective prediction: sort ascending by uncertainty (most confident first)
    order = np.argsort(cal_std, kind="mergesort")
    sorted_sq = sq_err[order]
    n = len(sorted_sq)

    fractions = np.linspace(0.05, 1.0, 20)
    rc_mse = [float(np.mean(sorted_sq[: max(1, int(round(f * n)))])) for f in fractions]
    auurc = float(np.trapezoid(rc_mse, fractions))

    def _mse_at(frac: float) -> float:
        k = max(1, int(round(frac * n)))
        return float(np.mean(sorted_sq[:k]))

    mse_10 = _mse_at(0.10)
    mse_25 = _mse_at(0.25)
    mse_50 = _mse_at(0.50)
    mse_100 = float(np.mean(sorted_sq))
    rel_drop_10 = (mse_100 - mse_10) / max(mse_100, 1e-12)

    out["selective_risk"] = {
        "mse_at_10pct": round(mse_10, 6),
        "mse_at_25pct": round(mse_25, 6),
        "mse_at_50pct": round(mse_50, 6),
        "mse_at_100pct": round(mse_100, 6),
        "relative_mse_reduction_top10pct": round(float(rel_drop_10), 4),
        "auurc": round(auurc, 6),
    }
    return out


@dataclass
class DomainFitDetector:
    """Training-only OOD detector combining PCA cell distance and Morgan Tanimoto distance."""

    pca_components: int = 32
    cell_quantile: float = 0.95
    drug_max_tanimoto_min: float = 0.35
    morgan_radius: int = 2
    morgan_bits: int = 512

    pca_: PCA | None = None
    z_mean_: np.ndarray | None = None
    z_std_: np.ndarray | None = None
    cell_threshold_: float = 0.0
    train_fps_: np.ndarray | None = None
    train_fp_sums_: np.ndarray | None = None
    train_smiles_: set[str] | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        cell_transform: CellFeatureTransform,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> "DomainFitDetector":
        train_cells = sorted(train_df["cell_line_id"].astype(str).unique())
        cell_map = cell_transform.transform_cells(train_cells, rna_df, mut_dmg_df)
        x_cell = np.vstack([cell_map[c] for c in train_cells]).astype(np.float32)

        n_comp = max(1, min(self.pca_components, x_cell.shape[0] - 1, x_cell.shape[1]))
        self.pca_ = PCA(n_components=n_comp, random_state=42)
        z = self.pca_.fit_transform(x_cell)
        self.z_mean_ = z.mean(axis=0)
        self.z_std_ = np.maximum(z.std(axis=0), 1e-4)

        dists = self._cell_distance_from_latents(z)
        self.cell_threshold_ = float(np.quantile(dists, self.cell_quantile))

        uniq_smiles = sorted(train_df["canonical_smiles"].astype(str).unique())
        self.train_smiles_ = set(uniq_smiles)
        self.train_fps_ = compute_morgan_fingerprints(
            uniq_smiles, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        self.train_fp_sums_ = self.train_fps_.sum(axis=1)
        return self

    def _cell_distance_from_latents(self, z: np.ndarray) -> np.ndarray:
        assert self.z_mean_ is not None and self.z_std_ is not None
        standardized = (z - self.z_mean_) / self.z_std_
        return np.sqrt(np.mean(standardized**2, axis=1)).astype(np.float32)

    def score_cells(
        self,
        cell_ids: list[str],
        cell_transform: CellFeatureTransform,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> dict[str, float]:
        if self.pca_ is None:
            raise RuntimeError("DomainFitDetector must be fitted before score_cells().")
        uniq = sorted(set(cell_ids))
        cell_map = cell_transform.transform_cells(uniq, rna_df, mut_dmg_df)
        x = np.vstack([cell_map[c] for c in uniq]).astype(np.float32)
        dists = self._cell_distance_from_latents(self.pca_.transform(x))
        return {cid: float(d) for cid, d in zip(uniq, dists)}

    def score_drugs_max_tanimoto(self, smiles_list: list[str]) -> dict[str, float]:
        if self.train_fps_ is None or self.train_fp_sums_ is None:
            raise RuntimeError("DomainFitDetector must be fitted before score_drugs_max_tanimoto().")
        uniq = sorted(set(smiles_list))
        q_fps = compute_morgan_fingerprints(
            uniq, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        inter = np.matmul(q_fps, self.train_fps_.T)
        q_sums = q_fps.sum(axis=1, keepdims=True)
        union = np.maximum(q_sums + self.train_fp_sums_[None, :] - inter, 1e-6)
        tanimoto = inter / union
        max_sim = tanimoto.max(axis=1)
        return {smi: float(sim) for smi, sim in zip(uniq, max_sim)}

    def score_pairs(
        self,
        df: pd.DataFrame,
        cell_transform: CellFeatureTransform,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> pd.DataFrame:
        cell_scores = self.score_cells(
            df["cell_line_id"].astype(str).tolist(), cell_transform, rna_df, mut_dmg_df
        )
        drug_scores = self.score_drugs_max_tanimoto(df["canonical_smiles"].astype(str).tolist())

        c_dist = np.array([cell_scores[str(c)] for c in df["cell_line_id"]], dtype=np.float32)
        d_sim = np.array([drug_scores[str(s)] for s in df["canonical_smiles"]], dtype=np.float32)
        cell_ood = c_dist > self.cell_threshold_
        drug_ood = d_sim < self.drug_max_tanimoto_min
        return pd.DataFrame(
            {
                "cell_ood_distance": c_dist,
                "cell_ood_threshold": self.cell_threshold_,
                "cell_ood": cell_ood,
                "drug_max_tanimoto": d_sim,
                "drug_ood": drug_ood,
                "is_ood": cell_ood | drug_ood,
            }
        )


def evaluate_controlled_ood_shifts(
    *,
    detector: DomainFitDetector,
    model: Any,
    in_dist_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    rna_df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure OOD false-alarm rate and controlled shift detection (Section 5.2)."""
    assert model.cell_transform_ is not None
    # 1. In-distribution holdout (leave-cell-line-out validation fold)
    id_ood = detector.score_pairs(in_dist_df, model.cell_transform_, rna_df, mut_dmg_df)
    id_unc = model.predict_with_uncertainty(in_dist_df, rna_df, mut_dmg_df)

    # 2. Controlled omics shift (+3.0 SD perturbation on 25% of RNA columns)
    rng = np.random.default_rng(seed)
    shifted_rna = rna_df.copy()
    sel_cols = list(model.cell_transform_.selected_rna_cols or [])
    n_shift = max(1, len(sel_cols) // 4)
    shift_cols = rng.choice(sel_cols, size=n_shift, replace=False)
    col_stds = shifted_rna[shift_cols].std(axis=0).to_numpy(dtype=np.float32)
    shifted_rna.loc[:, shift_cols] = shifted_rna[shift_cols].to_numpy(dtype=np.float32) + (
        3.0 * col_stds[None, :]
    )

    shift_ood = detector.score_pairs(in_dist_df, model.cell_transform_, shifted_rna, mut_dmg_df)
    shift_unc = model.predict_with_uncertainty(in_dist_df, shifted_rna, mut_dmg_df)

    # Cell OOD AUROC (in-dist vs shifted)
    y_cell = np.concatenate([np.zeros(len(id_ood)), np.ones(len(shift_ood))])
    s_cell = np.concatenate(
        [id_ood["cell_ood_distance"].to_numpy(), shift_ood["cell_ood_distance"].to_numpy()]
    )
    cell_shift_auroc = float(roc_auc_score(y_cell, s_cell))

    # 3. External CTRPv2 shared drugs vs. novel unseen scaffolds
    ext_ood = detector.score_pairs(ext_df, model.cell_transform_, rna_df, mut_dmg_df)
    ext_unc = model.predict_with_uncertainty(ext_df, rna_df, mut_dmg_df)
    novel_mask = (ext_ood["drug_max_tanimoto"] < 0.99).to_numpy()
    far_novel_mask = ext_ood["drug_ood"].to_numpy()

    return {
        "in_dist_false_alarm_rate": round(float(id_ood["is_ood"].mean()), 4),
        "in_dist_cell_false_alarm_rate": round(float(id_ood["cell_ood"].mean()), 4),
        "in_dist_mean_epistemic_std": round(float(id_unc.epistemic_std.mean()), 5),
        "in_dist_mean_total_std": round(float(id_unc.calibrated_std.mean()), 5),
        "omics_shift_detection_rate": round(float(shift_ood["cell_ood"].mean()), 4),
        "omics_shift_auroc": round(cell_shift_auroc, 4),
        "omics_shift_mean_epistemic_std": round(float(shift_unc.epistemic_std.mean()), 5),
        "ctrpv2_shared_drugs_ood_rate": round(
            float(ext_ood.loc[~novel_mask, "is_ood"].mean()) if (~novel_mask).any() else 0.0, 4
        ),
        "ctrpv2_unseen_drugs_ood_rate": round(
            float(ext_ood.loc[novel_mask, "is_ood"].mean()) if novel_mask.any() else 0.0, 4
        ),
        "ctrpv2_far_novel_drug_fraction": round(float(far_novel_mask.mean()), 4),
        "ctrpv2_shared_mean_epistemic_std": round(
            float(ext_unc.epistemic_std[~novel_mask].mean()) if (~novel_mask).any() else 0.0, 5
        ),
        "ctrpv2_unseen_mean_epistemic_std": round(
            float(ext_unc.epistemic_std[novel_mask].mean()) if novel_mask.any() else 0.0, 5
        ),
    }
