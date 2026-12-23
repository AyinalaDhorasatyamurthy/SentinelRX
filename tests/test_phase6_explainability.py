"""Phase 6 unit tests for attributions, Reactome aggregation, and stability checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelrx.explainability.attributions import (
    NON_CAUSAL_NOTE,
    explain_drugcell_subsystems,
    explain_gaussnn_integrated_gradients,
    explain_lightgbm_treeshap,
)
from sentinelrx.explainability.pathways import aggregate_attributions_to_reactome
from sentinelrx.explainability.stability import compute_pairwise_stability
from sentinelrx.models.baselines import LightGBMComparator
from sentinelrx.models.drugcell import DrugCellComparator
from sentinelrx.models.gauss_nn_ens import GaussNNEnsModel


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(31)
    cells = [f"ACH-{i:06d}" for i in range(1, 15)]
    drugs = [
        ("GDSC2:1", "IK1", "CC(=O)OC1=CC=CC=C1C(=O)O", 0.35),
        ("GDSC2:2", "IK2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 0.80),
        ("GDSC2:3", "IK3", "CCO", 0.55),
    ]
    genes = [f"GENE{i} ({100 + i})" for i in range(8)]
    rna = pd.DataFrame(rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes)
    mut = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.6).astype(np.int8), index=cells, columns=genes
    )
    reactome = pd.DataFrame(
        [
            {"ncbi_gene_id": str(100 + i), "pathway_id": f"R-HSA-{i // 4}", "pathway_name": f"Pathway {i // 4}", "evidence_code": "TAS"}
            for i in range(8)
        ]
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
    return pd.DataFrame(rows), rna, mut, reactome


def test_treeshap_ig_drugcell_pathways_and_stability() -> None:
    df, rna, mut, reactome = _fixture()
    tr = df[df["cell_line_id"].isin(list(rna.index[:10]))].reset_index(drop=True)
    va = df[df["cell_line_id"].isin(list(rna.index[10:]))].reset_index(drop=True)

    lgb = LightGBMComparator(
        rna_top_k=6,
        mut_top_k=4,
        morgan_bits=64,
        lgb_params={"n_estimators": 15, "min_child_samples": 4},
    ).fit(tr, rna, mut)
    shap_res = explain_lightgbm_treeshap(lgb, va, rna, mut)
    assert shap_res.attributions.shape == (len(va), len(shap_res.feature_names))
    assert shap_res.caveat == NON_CAUSAL_NOTE

    pw = aggregate_attributions_to_reactome(shap_res, reactome, min_mapped_genes=2)
    assert not pw.empty
    assert "pathway_id" in pw.columns

    ens = GaussNNEnsModel(
        n_members=2, rna_top_k=6, mut_top_k=4, morgan_bits=64, hidden_dim=16, max_epochs=3, batch_size=8, use_amp=False
    ).fit(tr, rna, mut)
    ig_resp = explain_gaussnn_integrated_gradients(ens, va, rna, mut, target="response", n_steps=6)
    ig_unc = explain_gaussnn_integrated_gradients(ens, va, rna, mut, target="uncertainty", n_steps=6)
    assert ig_resp.explained_target == "predicted_response"
    assert ig_unc.explained_target == "predicted_uncertainty"
    assert not np.allclose(ig_resp.attributions, ig_unc.attributions)

    dc = DrugCellComparator(
        max_genes=8, max_pathways=4, min_genes_per_pathway=2, subsystem_dim=3, morgan_bits=64, hidden_dim=16, max_epochs=3, batch_size=8, use_amp=False
    ).fit(tr, mut, reactome)
    dc_pw = explain_drugcell_subsystems(dc, va, mut, n_steps=6)
    assert not dc_pw.empty

    stab = compute_pairwise_stability(
        [
            {"A": 0.9, "B": 0.5, "C": 0.2, "D": 0.1},
            {"A": 0.85, "B": 0.45, "C": 0.25, "D": 0.05},
        ],
        top_k=2,
    )
    assert stab["spearman_mean"] == 1.0
    assert stab["top_k_jaccard_mean"] == 1.0
    assert stab["stability_tier"] == "high"
