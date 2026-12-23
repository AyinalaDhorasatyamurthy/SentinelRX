"""Training-only omics feature selection and RDKit Morgan drug fingerprints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")


def compute_morgan_fingerprints(
    smiles_list: list[str] | pd.Series,
    *,
    radius: int = 2,
    n_bits: int = 512,
) -> np.ndarray:
    """Compute float32 Morgan fingerprints deterministically from canonical SMILES."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    cache: dict[str, np.ndarray] = {}
    rows: list[np.ndarray] = []

    for raw in smiles_list:
        smi = str(raw).strip()
        if smi not in cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise ValueError(f"Invalid canonical SMILES encountered in features: '{smi}'")
            fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32, copy=False)
            cache[smi] = fp
        rows.append(cache[smi])

    return np.vstack(rows).astype(np.float32, copy=False)


@dataclass
class CellFeatureTransform:
    """Leakage-safe cell-line omics transformer fitted strictly on training cell lines."""

    rna_top_k: int = 512
    mut_top_k: int = 128
    selected_rna_cols: list[str] | None = None
    selected_mut_cols: list[str] | None = None
    rna_scaler: StandardScaler | None = None

    def fit(
        self,
        train_cell_ids: list[str] | set[str],
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> "CellFeatureTransform":
        """Select top-variance RNA genes & top-frequency mutations on training cell lines only."""
        unique_train = sorted(set(train_cell_ids))
        rna_sub = rna_df.loc[unique_train]
        mut_sub = mut_dmg_df.loc[unique_train]

        # Top-K variable RNA genes in training cell lines
        rna_vars = rna_sub.var(axis=0, ddof=0)
        k_rna = min(self.rna_top_k, len(rna_vars))
        self.selected_rna_cols = list(rna_vars.nlargest(k_rna).index)

        self.rna_scaler = StandardScaler()
        self.rna_scaler.fit(rna_sub[self.selected_rna_cols].to_numpy(dtype=np.float32))

        # Top-M mutated damaging genes in training cell lines (binary presence > 0)
        mut_freq = (mut_sub > 0).mean(axis=0)
        k_mut = min(self.mut_top_k, len(mut_freq))
        self.selected_mut_cols = list(mut_freq.nlargest(k_mut).index)
        return self

    def transform_cells(
        self,
        cell_ids: list[str] | set[str],
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        """Transform requested cell lines into standardized float32 feature vectors."""
        if self.selected_rna_cols is None or self.selected_mut_cols is None or self.rna_scaler is None:
            raise RuntimeError("CellFeatureTransform must be fitted before transform_cells().")

        unique_cells = sorted(set(cell_ids))
        rna_arr = self.rna_scaler.transform(
            rna_df.loc[unique_cells, self.selected_rna_cols].to_numpy(dtype=np.float32)
        ).astype(np.float32, copy=False)

        mut_sub = mut_dmg_df.loc[unique_cells]
        mut_selected = (mut_sub[self.selected_mut_cols].to_numpy(dtype=np.float32) > 0).astype(
            np.float32, copy=False
        )
        # Add log1p total damaging mutation burden as 1 summary scalar
        mut_burden = np.log1p((mut_sub.to_numpy(dtype=np.float32) > 0).sum(axis=1, keepdims=True)).astype(
            np.float32, copy=False
        )

        combined = np.hstack([rna_arr, mut_selected, mut_burden]).astype(np.float32, copy=False)
        return {cid: combined[idx] for idx, cid in enumerate(unique_cells)}

    def build_pair_matrix(
        self,
        df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        *,
        morgan_radius: int = 2,
        morgan_bits: int = 512,
        include_drug_fp: bool = True,
    ) -> np.ndarray:
        """Assemble float32 pair feature matrix for (cell_line_id, canonical_smiles)."""
        cell_map = self.transform_cells(df["cell_line_id"].tolist(), rna_df, mut_dmg_df)
        x_cell = np.vstack([cell_map[cid] for cid in df["cell_line_id"]]).astype(np.float32, copy=False)
        if not include_drug_fp:
            return x_cell
        x_drug = compute_morgan_fingerprints(
            df["canonical_smiles"], radius=morgan_radius, n_bits=morgan_bits
        )
        return np.hstack([x_cell, x_drug]).astype(np.float32, copy=False)
