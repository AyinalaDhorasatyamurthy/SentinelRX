"""Phase 5 unit tests for GaussNNEns uncertainty decomposition, calibration, AUURC, and OOD."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelrx.evaluation.uncertainty import (
    DomainFitDetector,
    evaluate_uncertainty_quality,
)
from sentinelrx.models.gauss_nn_ens import GaussNNEnsModel


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(29)
    cells = [f"ACH-{i:06d}" for i in range(1, 16)]
    drugs = [
        ("GDSC2:1", "IK1", "CC(=O)OC1=CC=CC=C1C(=O)O", 0.35),
        ("GDSC2:2", "IK2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 0.80),
        ("GDSC2:3", "IK3", "CCO", 0.55),
    ]
    genes = [f"GENE{i} ({100 + i})" for i in range(10)]
    rna = pd.DataFrame(
        rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes
    )
    mut = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.7).astype(np.int8), index=cells, columns=genes
    )
    rows = []
    for cid in cells:
        for did, ik, smi, base in drugs:
            rows.append(
                {
                    "cell_line_id": cid,
                    "drug_id": did,
                    "drug_name": did,
                    "inchikey": ik,
                    "canonical_smiles": smi,
                    "auc": float(np.clip(base + 0.05 * rna.loc[cid, genes[0]], 0.05, 0.95)),
                }
            )
    return pd.DataFrame(rows), rna, mut


def test_gauss_nn_ens_decomposes_uncertainty_and_detects_ood() -> None:
    df, rna, mut = _fixture()
    tr = df[df["cell_line_id"].isin(list(rna.index[:11]))].reset_index(drop=True)
    va = df[df["cell_line_id"].isin(list(rna.index[11:]))].reset_index(drop=True)

    ens = GaussNNEnsModel(
        n_members=2,
        rna_top_k=6,
        mut_top_k=4,
        morgan_bits=512,
        hidden_dim=16,
        max_epochs=4,
        batch_size=8,
        use_amp=False,
    ).fit(tr, rna, mut)

    u_out = ens.predict_with_uncertainty(va, rna, mut)
    assert u_out.mean.shape == (len(va),)
    assert (u_out.aleatoric_std > 0).all()
    assert (u_out.epistemic_std >= 0).all()
    assert np.allclose(
        u_out.total_std**2, u_out.aleatoric_std**2 + u_out.epistemic_std**2, atol=1e-5
    )

    uq = evaluate_uncertainty_quality(
        va["auc"].to_numpy(),
        u_out.mean,
        u_out.total_std,
        u_out.calibrated_std,
        aleatoric_std=u_out.aleatoric_std,
        epistemic_std=u_out.epistemic_std,
    )
    assert 0.0 <= uq["calibrated_calibration"]["coverage_90"] <= 1.0
    assert uq["selective_risk"]["auurc"] >= 0.0

    # Fit training-only OOD detector and test novel drug + perturbed omics detection
    assert ens.cell_transform_ is not None
    det = DomainFitDetector(
        pca_components=4, cell_quantile=0.95, drug_max_tanimoto_min=0.35, morgan_bits=512
    ).fit(tr, ens.cell_transform_, rna, mut)

    novel_df = va.iloc[:2].copy()
    novel_df["canonical_smiles"] = "c1ccc2c(c1)ccc1ccccc12"  # Anthracene (unseen scaffold)
    ood_novel = det.score_pairs(novel_df, ens.cell_transform_, rna, mut)
    assert ood_novel["drug_ood"].all()

    shifted_rna = rna.copy()
    shifted_rna.loc[va["cell_line_id"].unique(), :] += 6.0
    ood_shifted = det.score_pairs(va, ens.cell_transform_, shifted_rna, mut)
    assert ood_shifted["cell_ood"].all()
