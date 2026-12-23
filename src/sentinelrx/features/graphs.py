"""Molecular graph and Reactome gene-network builders for TGSA / GraphDRP."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Other"]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
ENTREZ_RE = re.compile(r"\((\d+)\)\s*$")
ATOM_FEAT_DIM = len(ATOM_SYMBOLS) + 6 + len(HYBRIDIZATIONS) + 5 + 4  # 31 dims


def _atom_features(atom: Chem.Atom) -> list[float]:
    sym = atom.GetSymbol()
    sym_vec = [1.0 if sym == s else 0.0 for s in ATOM_SYMBOLS[:-1]]
    sym_vec.append(1.0 if sym not in ATOM_SYMBOLS[:-1] else 0.0)

    deg = min(atom.GetTotalDegree(), 5)
    deg_vec = [1.0 if deg == i else 0.0 for i in range(6)]

    hyb = atom.GetHybridization()
    hyb_vec = [1.0 if hyb == h else 0.0 for h in HYBRIDIZATIONS]

    hs = min(atom.GetTotalNumHs(), 4)
    hs_vec = [1.0 if hs == i else 0.0 for i in range(5)]

    return (
        sym_vec
        + deg_vec
        + hyb_vec
        + hs_vec
        + [
            float(atom.GetFormalCharge()),
            1.0 if atom.GetIsAromatic() else 0.0,
            1.0 if atom.IsInRing() else 0.0,
            float(atom.GetAtomicNum()) / 100.0,
        ]
    )


@dataclass(frozen=True)
class MolecularGraph:
    """Single RDKit molecular graph with normalized adjacency."""

    node_features: np.ndarray  # [N, F] float32
    adj_norm: np.ndarray  # [N, N] float32


def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    """Return symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} as float32."""
    n = adj.shape[0]
    a_tilde = adj.astype(np.float32, copy=True)
    np.fill_diagonal(a_tilde, 1.0)
    deg = a_tilde.sum(axis=1)
    inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
    return (inv_sqrt[:, None] * a_tilde) * inv_sqrt[None, :]


def smiles_to_graph(smiles: str) -> MolecularGraph:
    """Convert canonical SMILES into an atom-feature graph and normalized adjacency."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Cannot convert invalid/empty SMILES to graph: '{smiles}'")

    feats = np.asarray([_atom_features(atom) for atom in mol.GetAtoms()], dtype=np.float32)
    n = feats.shape[0]
    adj = np.zeros((n, n), dtype=np.float32)
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        w = 1.0
        adj[u, v] = w
        adj[v, u] = w
    return MolecularGraph(node_features=feats, adj_norm=normalize_adjacency(adj))


def build_drug_graph_cache(smiles_series: pd.Series) -> dict[str, MolecularGraph]:
    """Pre-compute unique MolecularGraph objects keyed by canonical SMILES."""
    cache: dict[str, MolecularGraph] = {}
    for smi in smiles_series.dropna().astype(str).unique():
        s = smi.strip()
        if s not in cache:
            cache[s] = smiles_to_graph(s)
    return cache


def parse_entrez_id(col_name: str) -> int | None:
    """Extract integer NCBI Entrez ID from DepMap column names like 'TSPAN6 (7105)'."""
    match = ENTREZ_RE.search(str(col_name))
    return int(match.group(1)) if match else None


def build_reactome_gene_adjacency(
    selected_gene_cols: list[str],
    reactome_df: pd.DataFrame,
    *,
    max_pathway_size: int = 250,
    min_shared_pathways: int = 1,
) -> np.ndarray:
    """Build normalized [K, K] gene co-pathway adjacency for selected genes using Reactome."""
    k = len(selected_gene_cols)
    entrez_to_indices: dict[int, list[int]] = {}
    for idx, col in enumerate(selected_gene_cols):
        eid = parse_entrez_id(col)
        if eid is not None:
            entrez_to_indices.setdefault(eid, []).append(idx)

    adj = np.zeros((k, k), dtype=np.float32)
    if not entrez_to_indices or reactome_df.empty:
        return normalize_adjacency(adj)

    # Filter to informative human pathways (exclude overly broad root pathways)
    r_work = reactome_df.copy()
    r_work["_eid"] = pd.to_numeric(r_work["ncbi_gene_id"], errors="coerce")
    r_work = r_work.dropna(subset=["_eid"])
    r_work["_eid"] = r_work["_eid"].astype(int)

    pathway_sizes = r_work.groupby("pathway_id")["_eid"].nunique()
    valid_pathways = set(pathway_sizes[pathway_sizes <= max_pathway_size].index)

    sub = r_work[
        r_work["pathway_id"].isin(valid_pathways)
        & r_work["_eid"].isin(entrez_to_indices)
    ][["_eid", "pathway_id"]].drop_duplicates()

    if sub.empty:
        return normalize_adjacency(adj)

    counts = np.zeros((k, k), dtype=np.int32)
    for _, grp in sub.groupby("pathway_id"):
        idxs = []
        for eid in grp["_eid"]:
            idxs.extend(entrez_to_indices.get(int(eid), []))
        if len(idxs) >= 2:
            idx_arr = np.asarray(sorted(set(idxs)), dtype=np.int64)
            counts[np.ix_(idx_arr, idx_arr)] += 1

    np.fill_diagonal(counts, 0)
    adj = (counts >= min_shared_pathways).astype(np.float32)
    return normalize_adjacency(adj)


def build_cell_gene_node_tensor(
    cell_ids: list[str],
    selected_rna_cols: list[str],
    rna_df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
    rna_mean: np.ndarray,
    rna_std: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble [K_genes, 2] (standardized RNA + matching damaging mutation) per cell line."""
    unique_cells = sorted(set(cell_ids))
    rna_vals = rna_df.loc[unique_cells, selected_rna_cols].to_numpy(dtype=np.float32)
    rna_z = ((rna_vals - rna_mean) / rna_std).astype(np.float32, copy=False)

    # Align damaging mutations for the same gene columns when available
    mut_aligned = np.zeros_like(rna_z, dtype=np.float32)
    mut_col_set = set(mut_dmg_df.columns)
    present_positions = [i for i, c in enumerate(selected_rna_cols) if c in mut_col_set]
    if present_positions:
        present_cols = [selected_rna_cols[i] for i in present_positions]
        mut_sub = (mut_dmg_df.loc[unique_cells, present_cols].to_numpy(dtype=np.float32) > 0).astype(
            np.float32
        )
        mut_aligned[:, present_positions] = mut_sub

    stacked = np.stack([rna_z, mut_aligned], axis=-1).astype(np.float32, copy=False)
    return {cid: stacked[idx] for idx, cid in enumerate(unique_cells)}
