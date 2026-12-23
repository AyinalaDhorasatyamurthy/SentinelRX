"""Phase 3 tests for molecular/Reactome graphs and leakage-safe TGSA training."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelrx.features.graphs import (
    ATOM_FEAT_DIM,
    build_reactome_gene_adjacency,
    smiles_to_graph,
)
from sentinelrx.models.tgsa import TGSAComparator


def test_smiles_to_graph_and_reactome_adjacency() -> None:
    g = smiles_to_graph("CC(=O)OC1=CC=CC=C1C(=O)O")
    assert g.node_features.shape == (13, ATOM_FEAT_DIM)
    assert g.adj_norm.shape == (13, 13)
    assert np.allclose(g.adj_norm, g.adj_norm.T)

    reactome = pd.DataFrame(
        [
            {"ncbi_gene_id": 100, "pathway_id": "R-HSA-1", "pathway_name": "P1", "evidence_code": "TAS"},
            {"ncbi_gene_id": 200, "pathway_id": "R-HSA-1", "pathway_name": "P1", "evidence_code": "TAS"},
            {"ncbi_gene_id": 300, "pathway_id": "R-HSA-2", "pathway_name": "P2", "evidence_code": "TAS"},
        ]
    )
    adj = build_reactome_gene_adjacency(["G1 (100)", "G2 (200)", "G3 (300)"], reactome)
    assert adj.shape == (3, 3)
    assert adj[0, 1] > 0.0
    assert adj[0, 2] == 0.0


def test_tgsa_fit_predict_smoke_no_leakage() -> None:
    rng = np.random.default_rng(11)
    cells = [f"ACH-{i:06d}" for i in range(1, 13)]
    drugs = [
        ("GDSC2:1", "IK1", "CC(=O)OC1=CC=CC=C1C(=O)O", 0.3),
        ("GDSC2:2", "IK2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 0.8),
        ("GDSC2:3", "IK3", "CCO", 0.55),
    ]
    genes = [f"GENE{i} ({100 + i})" for i in range(8)]
    rna = pd.DataFrame(rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes)
    mut = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.7).astype(np.int8), index=cells, columns=genes
    )
    reactome = pd.DataFrame(
        [
            {"ncbi_gene_id": 100, "pathway_id": "R-HSA-1", "pathway_name": "P1", "evidence_code": "TAS"},
            {"ncbi_gene_id": 101, "pathway_id": "R-HSA-1", "pathway_name": "P1", "evidence_code": "TAS"},
            {"ncbi_gene_id": 102, "pathway_id": "R-HSA-2", "pathway_name": "P2", "evidence_code": "TAS"},
            {"ncbi_gene_id": 103, "pathway_id": "R-HSA-2", "pathway_name": "P2", "evidence_code": "TAS"},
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
    df = pd.DataFrame(rows)
    tr_df = df[df["cell_line_id"].isin(cells[:9])].reset_index(drop=True)
    va_df = df[df["cell_line_id"].isin(cells[9:])].reset_index(drop=True)

    model = TGSAComparator(
        gene_graph_top_k=6,
        hidden_dim=16,
        drug_gnn_layers=2,
        cell_gnn_layers=1,
        sa_top_k=3,
        max_epochs=3,
        patience=2,
        batch_size=8,
        use_amp=False,
    ).fit(tr_df, rna, mut, reactome)

    preds = model.predict(va_df, rna, mut)
    assert preds.shape == (len(va_df),)
    assert np.isfinite(preds).all()
    assert (preds >= 0.0).all() and (preds <= 1.0).all()
