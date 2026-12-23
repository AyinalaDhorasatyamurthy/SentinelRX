"""Phase 2 leakage-prevention, grouped-split, and baseline-model tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelrx.evaluation.metrics import compute_per_drug_metrics
from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.features.pipeline import CellFeatureTransform
from sentinelrx.models.baselines import (
    GlobalMeanBaseline,
    LightGBMComparator,
    PerDrugElasticNetModel,
    PerDrugMeanBaseline,
)


def _synthetic_lung_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    cells = [f"ACH-{i:06d}" for i in range(1, 21)]
    drugs = [
        ("GDSC2:1", "IK_ASP", "CC(=O)OC1=CC=CC=C1C(=O)O", 0.35),
        ("GDSC2:2", "IK_CAF", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 0.80),
        ("GDSC2:3", "IK_ETH", "CCO", 0.55),
    ]
    genes = [f"G{i}" for i in range(12)]
    rna = pd.DataFrame(rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes)
    mut = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.8).astype(np.int8),
        index=cells,
        columns=genes,
    )

    rows = []
    for cid in cells:
        signal = float(rna.loc[cid, "G0"]) * 0.08 - float(mut.loc[cid, "G1"]) * 0.05
        for did, ik, smi, base in drugs:
            auc = float(np.clip(base + signal + rng.normal(scale=0.02), 0.01, 0.99))
            rows.append(
                {
                    "cell_line_id": cid,
                    "drug_id": did,
                    "drug_name": did,
                    "inchikey": ik,
                    "canonical_smiles": smi,
                    "auc": auc,
                }
            )
    return pd.DataFrame(rows), rna, mut


def test_leave_cell_line_out_has_zero_overlap_and_is_deterministic() -> None:
    df, _, _ = _synthetic_lung_fixture()
    folds_a = make_leave_cell_line_out_folds(df, n_splits=5, shuffle_groups_seed=42)
    folds_b = make_leave_cell_line_out_folds(df, n_splits=5, shuffle_groups_seed=42)
    assert len(folds_a) == 5

    covered = set()
    for fa, fb in zip(folds_a, folds_b):
        assert np.array_equal(fa.train_idx, fb.train_idx)
        assert np.array_equal(fa.val_idx, fb.val_idx)
        assert len(fa.train_cells & fa.val_cells) == 0
        covered.update(fa.val_idx.tolist())
    assert len(covered) == len(df)


def test_feature_transform_fits_strictly_on_training_cells() -> None:
    _, rna, mut = _synthetic_lung_fixture()
    train_cells = list(rna.index[:12])
    test_cells = list(rna.index[12:])

    tf1 = CellFeatureTransform(rna_top_k=5, mut_top_k=4).fit(train_cells, rna, mut)

    # Perturb test cell lines wildly -> training feature selection and scaler must stay identical
    rna_perturbed = rna.copy()
    rna_perturbed.loc[test_cells, "G11"] = 1e4
    tf2 = CellFeatureTransform(rna_top_k=5, mut_top_k=4).fit(train_cells, rna_perturbed, mut)

    assert tf1.selected_rna_cols == tf2.selected_rna_cols
    assert tf1.selected_mut_cols == tf2.selected_mut_cols
    assert np.allclose(tf1.rna_scaler.mean_, tf2.rna_scaler.mean_)  # type: ignore[union-attr]


def test_m0_and_m1_baselines_fit_predict_and_per_drug_metrics() -> None:
    df, rna, mut = _synthetic_lung_fixture()
    folds = make_leave_cell_line_out_folds(df, n_splits=5, shuffle_groups_seed=42)
    tr_df = df.iloc[folds[0].train_idx].reset_index(drop=True)
    va_df = df.iloc[folds[0].val_idx].reset_index(drop=True)

    m_global = GlobalMeanBaseline().fit(tr_df)
    p_global = m_global.predict(va_df)
    assert p_global.shape == (len(va_df),)

    m_drug = PerDrugMeanBaseline().fit(tr_df)
    p_drug = m_drug.predict(va_df)
    assert p_drug.shape == (len(va_df),)

    m_enet = PerDrugElasticNetModel(rna_top_k=6, mut_top_k=4, min_train_samples=5).fit(
        tr_df, rna, mut
    )
    p_enet = m_enet.predict(va_df, rna, mut)
    assert np.isfinite(p_enet).all()

    m_lgb = LightGBMComparator(
        rna_top_k=6,
        mut_top_k=4,
        morgan_bits=64,
        lgb_params={"n_estimators": 20, "min_child_samples": 5},
    ).fit(tr_df, rna, mut)
    p_lgb = m_lgb.predict(va_df, rna, mut)
    assert np.isfinite(p_lgb).all()

    pd_df, summary = compute_per_drug_metrics(va_df, p_enet, baseline_pred=p_drug, min_samples=3)
    assert summary["n_drugs_evaluated"] == 3
    assert len(pd_df) == 3
