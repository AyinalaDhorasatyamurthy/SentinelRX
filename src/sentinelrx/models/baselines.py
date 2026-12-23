"""Phase 2 baseline models (M0 sanity baselines and M1 classical comparators)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import ElasticNet

from sentinelrx.features.pipeline import CellFeatureTransform


@dataclass
class GlobalMeanBaseline:
    """M0 sanity baseline predicting the training global mean AUC."""

    name: str = "M0_GlobalMean"
    global_mean_: float = 0.5

    def fit(self, train_df: pd.DataFrame, target_col: str = "auc", **_: Any) -> "GlobalMeanBaseline":
        self.global_mean_ = float(train_df[target_col].mean())
        return self

    def predict(self, df: pd.DataFrame, **_: Any) -> np.ndarray:
        return np.full(len(df), self.global_mean_, dtype=np.float32)


@dataclass
class PerDrugMeanBaseline:
    """M0 mandatory baseline predicting training mean AUC per compound InChIKey."""

    name: str = "M0_PerDrugMean"
    drug_key_col: str = "inchikey"
    global_mean_: float = 0.5
    drug_means_: dict[str, float] = field(default_factory=dict)

    def fit(self, train_df: pd.DataFrame, target_col: str = "auc", **_: Any) -> "PerDrugMeanBaseline":
        self.global_mean_ = float(train_df[target_col].mean())
        key_col = self.drug_key_col if self.drug_key_col in train_df.columns else "drug_id"
        grouped = train_df.groupby(key_col)[target_col].mean()
        self.drug_means_ = {str(k): float(v) for k, v in grouped.items()}
        return self

    def predict(self, df: pd.DataFrame, **_: Any) -> np.ndarray:
        key_col = self.drug_key_col if self.drug_key_col in df.columns else "drug_id"
        preds = [self.drug_means_.get(str(k), self.global_mean_) for k in df[key_col]]
        return np.asarray(preds, dtype=np.float32)


@dataclass
class PerDrugElasticNetModel:
    """M1 classical per-drug ElasticNet fitted on training-only cell omics features."""

    name: str = "M1_PerDrugElasticNet"
    drug_key_col: str = "inchikey"
    alpha: float = 0.05
    l1_ratio: float = 0.5
    max_iter: int = 2000
    min_train_samples: int = 15
    rna_top_k: int = 256
    mut_top_k: int = 64
    seed: int = 42
    global_mean_: float = 0.5
    drug_means_: dict[str, float] = field(default_factory=dict)
    drug_models_: dict[str, ElasticNet] = field(default_factory=dict)
    cell_transform_: CellFeatureTransform | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        target_col: str = "auc",
        **_: Any,
    ) -> "PerDrugElasticNetModel":
        self.global_mean_ = float(train_df[target_col].mean())
        key_col = self.drug_key_col if self.drug_key_col in train_df.columns else "drug_id"

        self.cell_transform_ = CellFeatureTransform(
            rna_top_k=self.rna_top_k, mut_top_k=self.mut_top_k
        ).fit(train_df["cell_line_id"].tolist(), rna_df, mut_dmg_df)
        cell_vecs = self.cell_transform_.transform_cells(
            train_df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )

        self.drug_means_ = {}
        self.drug_models_ = {}
        for key, grp in train_df.groupby(key_col):
            k_str = str(key)
            y = grp[target_col].to_numpy(dtype=np.float32)
            self.drug_means_[k_str] = float(np.mean(y))
            if len(grp) < self.min_train_samples or float(np.std(y)) < 1e-6:
                continue
            x = np.vstack([cell_vecs[cid] for cid in grp["cell_line_id"]]).astype(np.float32)
            est = ElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                max_iter=self.max_iter,
                random_state=self.seed,
            )
            est.fit(x, y)
            self.drug_models_[k_str] = est
        return self

    def predict(
        self,
        df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        **_: Any,
    ) -> np.ndarray:
        if self.cell_transform_ is None:
            raise RuntimeError("PerDrugElasticNetModel must be fitted before predict().")

        key_col = self.drug_key_col if self.drug_key_col in df.columns else "drug_id"
        cell_vecs = self.cell_transform_.transform_cells(
            df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )
        preds = np.empty(len(df), dtype=np.float32)

        # Group indices by drug key so each ElasticNet runs vectorized per drug
        for key, idxs in df.groupby(key_col, sort=False).groups.items():
            pos = df.index.get_indexer(idxs)
            k_str = str(key)
            model = self.drug_models_.get(k_str)
            if model is None:
                fallback = self.drug_means_.get(k_str, self.global_mean_)
                preds[pos] = fallback
            else:
                x = np.vstack([cell_vecs[cid] for cid in df.iloc[pos]["cell_line_id"]]).astype(
                    np.float32
                )
                preds[pos] = model.predict(x).astype(np.float32)
        return preds


@dataclass
class LightGBMComparator:
    """M1 multi-drug LightGBM comparator using cell omics + Morgan drug fingerprints."""

    name: str = "M1_LightGBM"
    rna_top_k: int = 512
    mut_top_k: int = 128
    morgan_radius: int = 2
    morgan_bits: int = 512
    lgb_params: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    cell_transform_: CellFeatureTransform | None = None
    model_: LGBMRegressor | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        target_col: str = "auc",
        **_: Any,
    ) -> "LightGBMComparator":
        self.cell_transform_ = CellFeatureTransform(
            rna_top_k=self.rna_top_k, mut_top_k=self.mut_top_k
        ).fit(train_df["cell_line_id"].tolist(), rna_df, mut_dmg_df)

        x_train = self.cell_transform_.build_pair_matrix(
            train_df,
            rna_df,
            mut_dmg_df,
            morgan_radius=self.morgan_radius,
            morgan_bits=self.morgan_bits,
            include_drug_fp=True,
        )
        y_train = train_df[target_col].to_numpy(dtype=np.float32)

        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "min_child_samples": 20,
            "n_jobs": 4,
            "verbose": -1,
            **self.lgb_params,
            "random_state": self.seed,
        }
        self.model_ = LGBMRegressor(**params)
        self.model_.fit(x_train, y_train)
        return self

    def predict(
        self,
        df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        **_: Any,
    ) -> np.ndarray:
        if self.cell_transform_ is None or self.model_ is None:
            raise RuntimeError("LightGBMComparator must be fitted before predict().")

        x = self.cell_transform_.build_pair_matrix(
            df,
            rna_df,
            mut_dmg_df,
            morgan_radius=self.morgan_radius,
            morgan_bits=self.morgan_bits,
            include_drug_fp=True,
        )
        return self.model_.predict(x).astype(np.float32)
