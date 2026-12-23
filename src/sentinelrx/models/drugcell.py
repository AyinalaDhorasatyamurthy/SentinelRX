"""Phase 4 M5 DrugCell-style Visible Neural Network (VNN) comparator.

Input contract (Section 3.4 & 3.6): binary somatic mutation status (NO RNA expression)
organized around a Reactome biological-pathway hierarchy + Morgan drug fingerprints.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.features.graphs import parse_entrez_id
from sentinelrx.features.pipeline import compute_morgan_fingerprints


def build_reactome_vnn_hierarchy(
    train_mut_df: pd.DataFrame,
    reactome_df: pd.DataFrame,
    *,
    max_genes: int = 512,
    max_pathways: int = 64,
    min_genes_per_pathway: int = 4,
    max_pathway_size: int = 300,
) -> tuple[list[str], list[tuple[str, str]], np.ndarray]:
    """Select mutated genes on training cells and map them to Reactome subsystem masks.

    Returns:
        selected_gene_cols: list of gene column names
        pathways: list of (pathway_id, pathway_name)
        gene_to_pathway_mask: float32 binary matrix [n_pathways, n_genes]
    """
    mut_freq = (train_mut_df > 0).mean(axis=0)
    mutated_cols = [c for c in mut_freq[mut_freq > 0].sort_values(ascending=False).index]

    col_to_entrez: dict[str, int] = {}
    for col in mutated_cols:
        eid = parse_entrez_id(col)
        if eid is not None:
            col_to_entrez[col] = eid

    mapped_cols = [c for c in mutated_cols if c in col_to_entrez]
    if not mapped_cols:
        raise ValueError("DrugCell input contract check failed: no mutated genes map to NCBI Entrez IDs.")

    r_work = reactome_df.copy()
    r_work["_eid"] = pd.to_numeric(r_work["ncbi_gene_id"], errors="coerce")
    r_work = r_work.dropna(subset=["_eid"])
    r_work["_eid"] = r_work["_eid"].astype(int)

    pathway_sizes = r_work.groupby("pathway_id")["_eid"].nunique()
    valid_pid = set(pathway_sizes[pathway_sizes <= max_pathway_size].index)
    r_sub = r_work[
        r_work["pathway_id"].isin(valid_pid)
        & r_work["_eid"].isin(set(col_to_entrez.values()))
    ][["_eid", "pathway_id", "pathway_name"]].drop_duplicates()

    entrez_to_cols: dict[int, list[str]] = {}
    for col, eid in col_to_entrez.items():
        entrez_to_cols.setdefault(eid, []).append(col)

    # Rank pathways by coverage of top-mutated genes
    top_pool = set(mapped_cols[: max_genes * 2])
    pathway_gene_map: dict[tuple[str, str], set[str]] = {}
    for _, row in r_sub.iterrows():
        cols = [c for c in entrez_to_cols.get(int(row["_eid"]), []) if c in top_pool]
        if cols:
            key = (str(row["pathway_id"]), str(row["pathway_name"]))
            pathway_gene_map.setdefault(key, set()).update(cols)

    eligible = [
        (k, genes)
        for k, genes in pathway_gene_map.items()
        if len(genes) >= min_genes_per_pathway
    ]
    if not eligible:
        # Fallback to slightly looser threshold on small synthetic fixtures
        eligible = [(k, genes) for k, genes in pathway_gene_map.items() if len(genes) >= 1]
    if not eligible:
        raise ValueError("DrugCell input contract check failed: no Reactome pathways matched mutated genes.")

    eligible.sort(key=lambda item: len(item[1]), reverse=True)
    chosen = eligible[:max_pathways]
    pathways = [k for k, _ in chosen]

    selected_set: set[str] = set()
    for _, genes in chosen:
        selected_set.update(genes)
    # Order selected genes by training mutation frequency, capped at max_genes
    selected_genes = [c for c in mapped_cols if c in selected_set][:max_genes]
    gene_idx = {g: i for i, g in enumerate(selected_genes)}

    mask = np.zeros((len(pathways), len(selected_genes)), dtype=np.float32)
    for p_idx, (_, genes) in enumerate(chosen):
        for g in genes:
            if g in gene_idx:
                mask[p_idx, gene_idx[g]] = 1.0

    # Keep only pathways that retained >= 1 gene after max_genes truncation
    non_empty = mask.sum(axis=1) > 0
    mask = mask[non_empty]
    pathways = [p for p, keep in zip(pathways, non_empty) if keep]
    return selected_genes, pathways, mask


class MaskedSubsystemLayer(nn.Module):
    """Visible Neural Network layer connecting each gene only to its annotated pathways."""

    def __init__(self, gene_to_pathway_mask: torch.Tensor, subsystem_dim: int = 6) -> None:
        super().__init__()
        n_pathways, n_genes = gene_to_pathway_mask.shape
        self.n_pathways = n_pathways
        self.subsystem_dim = subsystem_dim
        # Expand mask [P, G] -> [P * D, G]
        expanded = gene_to_pathway_mask.repeat_interleave(subsystem_dim, dim=0)
        self.register_buffer("mask", expanded)
        self.weight = nn.Parameter(torch.empty(n_pathways * subsystem_dim, n_genes))
        self.bias = nn.Parameter(torch.zeros(n_pathways * subsystem_dim))
        nn.init.kaiming_uniform_(self.weight, a=0.2)
        self.norm = nn.LayerNorm(n_pathways * subsystem_dim)

    def forward(self, mut_vec: torch.Tensor) -> torch.Tensor:
        masked_w = self.weight * self.mask
        out = F.linear(mut_vec, masked_w, self.bias)
        return torch.tanh(self.norm(out))


class DrugCellNet(nn.Module):
    """DrugCell-style VNN: Reactome mutation subsystems + Morgan drug fingerprint MLP."""

    def __init__(
        self,
        *,
        gene_to_pathway_mask: torch.Tensor,
        subsystem_dim: int = 6,
        drug_dim: int = 512,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        n_pathways = gene_to_pathway_mask.shape[0]
        self.vnn_subsystems = MaskedSubsystemLayer(gene_to_pathway_mask, subsystem_dim=subsystem_dim)
        self.vnn_root = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(n_pathways * subsystem_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.drug_branch = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, mut_vec: torch.Tensor, drug_fp: torch.Tensor) -> torch.Tensor:
        sub_act = self.vnn_subsystems(mut_vec)
        z_cell = self.vnn_root(sub_act)
        z_drug = self.drug_branch(drug_fp)
        return torch.sigmoid(self.head(torch.cat([z_cell, z_drug], dim=-1))).squeeze(-1)


@dataclass
class DrugCellComparator:
    """M5 DrugCell comparator evaluated under its mutation-only + Morgan FP input contract."""

    name: str = "M5_DrugCell"
    input_contract: str = "binary_somatic_mutation_only + morgan_fp_512 + reactome_vnn"
    max_genes: int = 512
    max_pathways: int = 64
    min_genes_per_pathway: int = 4
    subsystem_dim: int = 6
    morgan_radius: int = 2
    morgan_bits: int = 512
    hidden_dim: int = 128
    dropout: float = 0.2
    batch_size: int = 256
    max_epochs: int = 35
    patience: int = 6
    inner_val_fraction: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    use_amp: bool = True
    seed: int = 42

    selected_genes_: list[str] = field(default_factory=list)
    pathways_: list[tuple[str, str]] = field(default_factory=list)
    mask_: np.ndarray | None = None
    model_state_: dict[str, Any] | None = None
    best_epoch_: int = 0
    best_inner_val_rmse_: float = float("nan")
    device_used_: str = "cpu"

    @staticmethod
    def _combine_binary_mutations(
        cell_ids: list[str],
        selected_genes: list[str],
        mut_dmg_df: pd.DataFrame,
        mut_hot_df: pd.DataFrame | None = None,
    ) -> dict[str, np.ndarray]:
        uniq = sorted(set(cell_ids))
        dmg_cols = set(mut_dmg_df.columns)
        arr = np.zeros((len(uniq), len(selected_genes)), dtype=np.float32)
        present_dmg = [(i, g) for i, g in enumerate(selected_genes) if g in dmg_cols]
        if present_dmg:
            idxs, cols = zip(*present_dmg)
            arr[:, list(idxs)] = (
                mut_dmg_df.loc[uniq, list(cols)].to_numpy(dtype=np.float32) > 0
            ).astype(np.float32)
        if mut_hot_df is not None:
            hot_cols = set(mut_hot_df.columns)
            present_hot = [(i, g) for i, g in enumerate(selected_genes) if g in hot_cols]
            if present_hot:
                idxs, cols = zip(*present_hot)
                hot_bin = (
                    mut_hot_df.loc[uniq, list(cols)].to_numpy(dtype=np.float32) > 0
                ).astype(np.float32)
                arr[:, list(idxs)] = np.maximum(arr[:, list(idxs)], hot_bin)
        return {cid: arr[i] for i, cid in enumerate(uniq)}

    def fit(
        self,
        train_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        reactome_df: pd.DataFrame,
        mut_hot_df: pd.DataFrame | None = None,
        target_col: str = "auc",
        **_: Any,
    ) -> "DrugCellComparator":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_used_ = str(device)

        n_inner = max(2, int(round(1.0 / max(self.inner_val_fraction, 0.1))))
        inner_folds = make_leave_cell_line_out_folds(
            train_df, cell_col="cell_line_id", n_splits=n_inner, shuffle_groups_seed=self.seed
        )
        tr_df = train_df.iloc[inner_folds[0].train_idx].reset_index(drop=True)
        va_df = train_df.iloc[inner_folds[0].val_idx].reset_index(drop=True)

        tr_cells = sorted(tr_df["cell_line_id"].astype(str).unique())
        # Combine damaging + hotspot mutation status on training cells to select Reactome hierarchy
        tr_mut = (mut_dmg_df.loc[tr_cells] > 0).astype(np.int8)
        if mut_hot_df is not None:
            shared_hot = [c for c in mut_hot_df.columns if c in tr_mut.columns]
            if shared_hot:
                tr_mut[shared_hot] = np.maximum(
                    tr_mut[shared_hot].to_numpy(),
                    (mut_hot_df.loc[tr_cells, shared_hot] > 0).to_numpy(dtype=np.int8),
                )

        self.selected_genes_, self.pathways_, self.mask_ = build_reactome_vnn_hierarchy(
            tr_mut,
            reactome_df,
            max_genes=self.max_genes,
            max_pathways=self.max_pathways,
            min_genes_per_pathway=self.min_genes_per_pathway,
        )

        mut_map = self._combine_binary_mutations(
            train_df["cell_line_id"].tolist(), self.selected_genes_, mut_dmg_df, mut_hot_df
        )
        uniq_drugs = sorted(train_df["canonical_smiles"].astype(str).unique())
        fp_arr = compute_morgan_fingerprints(
            uniq_drugs, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

        x_tr_mut = np.vstack([mut_map[c] for c in tr_df["cell_line_id"]]).astype(np.float32)
        x_tr_drug = np.vstack([fp_map[s] for s in tr_df["canonical_smiles"]]).astype(np.float32)
        y_tr = tr_df[target_col].to_numpy(dtype=np.float32)

        x_va_mut = np.vstack([mut_map[c] for c in va_df["cell_line_id"]]).astype(np.float32)
        x_va_drug = np.vstack([fp_map[s] for s in va_df["canonical_smiles"]]).astype(np.float32)
        y_va = va_df[target_col].to_numpy(dtype=np.float32)

        net = DrugCellNet(
            gene_to_pathway_mask=torch.from_numpy(self.mask_),
            subsystem_dim=self.subsystem_dim,
            drug_dim=self.morgan_bits,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        amp_on = self.use_amp and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

        va_m_t = torch.from_numpy(x_va_mut).to(device)
        va_d_t = torch.from_numpy(x_va_drug).to(device)

        rng = np.random.default_rng(self.seed)
        best_rmse = float("inf")
        best_state: dict[str, Any] = copy.deepcopy(net.state_dict())
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            perm = rng.permutation(len(tr_df))
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start : start + self.batch_size]
                mb = torch.from_numpy(x_tr_mut[idx]).to(device)
                db = torch.from_numpy(x_tr_drug[idx]).to(device)
                yb = torch.from_numpy(y_tr[idx]).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    pred = net(mb, db)
                    loss = F.mse_loss(pred, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                vp = net(va_m_t, va_d_t).cpu().numpy()
                val_rmse = float(np.sqrt(np.mean((vp - y_va) ** 2)))

            if val_rmse < best_rmse - 1e-4:
                best_rmse = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        self.model_state_ = best_state
        self.best_epoch_ = best_epoch
        self.best_inner_val_rmse_ = round(best_rmse, 5)
        return self

    def predict(
        self,
        df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        mut_hot_df: pd.DataFrame | None = None,
        **_: Any,
    ) -> np.ndarray:
        if self.model_state_ is None or self.mask_ is None:
            raise RuntimeError("DrugCellComparator must be fitted before predict().")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = DrugCellNet(
            gene_to_pathway_mask=torch.from_numpy(self.mask_),
            subsystem_dim=self.subsystem_dim,
            drug_dim=self.morgan_bits,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(device)
        net.load_state_dict(self.model_state_)
        net.eval()

        mut_map = self._combine_binary_mutations(
            df["cell_line_id"].tolist(), self.selected_genes_, mut_dmg_df, mut_hot_df
        )
        uniq_drugs = sorted(df["canonical_smiles"].astype(str).unique())
        fp_arr = compute_morgan_fingerprints(
            uniq_drugs, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

        x_mut = np.vstack([mut_map[c] for c in df["cell_line_id"]]).astype(np.float32)
        x_drug = np.vstack([fp_map[s] for s in df["canonical_smiles"]]).astype(np.float32)

        amp_on = self.use_amp and device.type == "cuda"
        out = np.empty(len(df), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
            for start in range(0, len(df), 2048):
                end = min(start + 2048, len(df))
                mb = torch.from_numpy(x_mut[start:end]).to(device)
                db = torch.from_numpy(x_drug[start:end]).to(device)
                out[start:end] = net(mb, db).cpu().numpy()
        return out
