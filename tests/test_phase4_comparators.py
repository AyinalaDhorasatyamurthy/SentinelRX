"""Phase 4 unit tests for UNO, GraphDRP, and DrugCell Reactome VNN comparators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sentinelrx.models.comparators import GraphDRPComparator, UNOComparator
from sentinelrx.models.drugcell import DrugCellComparator, build_reactome_vnn_hierarchy


def _fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(19)
    cells = [f"ACH-{i:06d}" for i in range(1, 13)]
    drugs = [
        ("GDSC2:1", "IK1", "CC(=O)OC1=CC=CC=C1C(=O)O", 0.35),
        ("GDSC2:2", "IK2", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", 0.80),
        ("GDSC2:3", "IK3", "CCO", 0.55),
    ]
    genes = [f"GENE{i} ({100 + i})" for i in range(10)]
    rna = pd.DataFrame(rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes)
    mut_dmg = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.6).astype(np.int8), index=cells, columns=genes
    )
    mut_hot = pd.DataFrame(
        (rng.random((len(cells), len(genes))) > 0.85).astype(np.int8), index=cells, columns=genes
    )
    reactome = pd.DataFrame(
        [
            {"ncbi_gene_id": str(100 + i), "pathway_id": f"R-HSA-{i // 3}", "pathway_name": f"Pathway {i // 3}", "evidence_code": "TAS"}
            for i in range(9)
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
                    "auc": float(np.clip(base + 0.04 * rna.loc[cid, genes[0]], 0.05, 0.95)),
                }
            )
    return pd.DataFrame(rows), rna, mut_dmg, mut_hot, reactome


def test_uno_and_graphdrp_fit_predict() -> None:
    df, rna, mut_dmg, _, _ = _fixture()
    tr = df[df["cell_line_id"].str.endswith(("01", "02", "03", "04", "05", "06", "07", "08", "09"))].reset_index(drop=True)
    va = df[~df["cell_line_id"].isin(tr["cell_line_id"])].reset_index(drop=True)

    uno = UNOComparator(
        rna_top_k=6, mut_top_k=4, morgan_bits=64, hidden_dim=16, max_epochs=3, batch_size=8, use_amp=False
    ).fit(tr, rna, mut_dmg)
    p_uno = uno.predict(va, rna, mut_dmg)
    assert p_uno.shape == (len(va),)
    assert np.isfinite(p_uno).all()

    gdrp = GraphDRPComparator(
        rna_top_k=6, mut_top_k=4, hidden_dim=16, drug_gnn_layers=2, max_epochs=3, batch_size=8, use_amp=False
    ).fit(tr, rna, mut_dmg)
    p_gdrp = gdrp.predict(va, rna, mut_dmg)
    assert p_gdrp.shape == (len(va),)
    assert np.isfinite(p_gdrp).all()


def test_drugcell_reactome_vnn_contract_and_predict() -> None:
    df, _, mut_dmg, mut_hot, reactome = _fixture()
    genes, pathways, mask = build_reactome_vnn_hierarchy(
        mut_dmg, reactome, max_genes=8, max_pathways=4, min_genes_per_pathway=2
    )
    assert len(genes) > 0
    assert len(pathways) == mask.shape[0]
    assert (mask.sum(axis=1) > 0).all()

    tr = df[df["cell_line_id"].str.endswith(("01", "02", "03", "04", "05", "06", "07", "08", "09"))].reset_index(drop=True)
    va = df[~df["cell_line_id"].isin(tr["cell_line_id"])].reset_index(drop=True)

    dc = DrugCellComparator(
        max_genes=8,
        max_pathways=4,
        min_genes_per_pathway=2,
        subsystem_dim=3,
        morgan_bits=64,
        hidden_dim=16,
        max_epochs=3,
        batch_size=8,
        use_amp=False,
    ).fit(tr, mut_dmg, reactome, mut_hot_df=mut_hot)
    preds = dc.predict(va, mut_dmg, mut_hot_df=mut_hot)
    assert preds.shape == (len(va),)
    assert np.isfinite(preds).all()
    assert len(dc.pathways_) > 0
