"""TGSA (Twin Graph Neural Networks with Similarity Augmentation) for SentinelRX."""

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
from sentinelrx.features.graphs import (
    ATOM_FEAT_DIM,
    MolecularGraph,
    build_cell_gene_node_tensor,
    build_drug_graph_cache,
    build_reactome_gene_adjacency,
)
from sentinelrx.features.pipeline import CellFeatureTransform, compute_morgan_fingerprints


class ResidualGCNLayer(nn.Module):
    """Symmetric normalized graph convolution block with residual projection."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.res = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # adj can be [K, K] (shared gene graph) or [B, N, N] (batched drug graphs)
        h = self.lin(x)
        h = torch.matmul(adj, h)
        out = self.norm(F.gelu(h) + self.res(x))
        return self.drop(out)


class DrugGraphEncoder(nn.Module):
    """GNN encoder over RDKit molecular graphs with masked mean+max pooling."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            [ResidualGCNLayer(dims[i], dims[i + 1], dropout=dropout) for i in range(num_layers)]
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x
        m_exp = mask.unsqueeze(-1)
        for layer in self.layers:
            h = layer(h, adj) * m_exp
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_pool = h.sum(dim=1) / denom
        h_masked = h.masked_fill(~mask.bool().unsqueeze(-1), -1e4)
        max_pool = h_masked.max(dim=1).values
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))


class CellGeneGraphEncoder(nn.Module):
    """GNN encoder over Reactome gene co-pathway graph for cell-line omics."""

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        dims = [in_dim] + [hidden_dim] * num_layers
        self.layers = nn.ModuleList(
            [ResidualGCNLayer(dims[i], dims[i + 1], dropout=dropout) for i in range(num_layers)]
        )
        self.attn = nn.Linear(hidden_dim, 1)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, gene_adj: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h, gene_adj)
        attn_w = torch.softmax(self.attn(h), dim=1)
        attn_pool = (h * attn_w).sum(dim=1)
        mean_pool = h.mean(dim=1)
        return self.proj(torch.cat([attn_pool, mean_pool], dim=-1))


class TGSANet(nn.Module):
    """Twin GNN + inductive Similarity Augmentation (SA) network for AUC prediction."""

    def __init__(
        self,
        *,
        atom_dim: int = ATOM_FEAT_DIM,
        cell_node_dim: int = 2,
        hidden_dim: int = 128,
        drug_layers: int = 3,
        cell_layers: int = 2,
        sa_top_k: int = 8,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.sa_top_k = sa_top_k
        self.drug_encoder = DrugGraphEncoder(atom_dim, hidden_dim, num_layers=drug_layers, dropout=dropout)
        self.cell_encoder = CellGeneGraphEncoder(cell_node_dim, hidden_dim, num_layers=cell_layers, dropout=dropout)
        self.sa_cell_proj = nn.Linear(hidden_dim, hidden_dim)
        self.sa_drug_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _similarity_aggregate(
        self,
        query_sim_vec: torch.Tensor,
        bank_sim_vec: torch.Tensor,
        bank_embeds: torch.Tensor,
        self_bank_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qn = F.normalize(query_sim_vec, p=2, dim=-1)
        bn = F.normalize(bank_sim_vec, p=2, dim=-1)
        sim = torch.matmul(qn, bn.T)  # [Q, B]
        if self_bank_idx is not None:
            valid = self_bank_idx >= 0
            if valid.any():
                rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                cols = self_bank_idx[valid]
                sim[rows, cols] = -1e4
        k = min(self.sa_top_k, sim.shape[1])
        top_vals, top_idx = torch.topk(sim, k=k, dim=-1)
        weights = torch.softmax(top_vals * 5.0, dim=-1).unsqueeze(-1)  # [Q, k, 1]
        gathered = bank_embeds[top_idx]  # [Q, k, H]
        return (weights * gathered).sum(dim=1)

    def forward(
        self,
        *,
        bank_cell_x: torch.Tensor,
        gene_adj: torch.Tensor,
        bank_cell_sim: torch.Tensor,
        bank_drug_x: torch.Tensor,
        bank_drug_adj: torch.Tensor,
        bank_drug_mask: torch.Tensor,
        bank_drug_sim: torch.Tensor,
        query_cell_x: torch.Tensor,
        query_cell_sim: torch.Tensor,
        query_drug_x: torch.Tensor,
        query_drug_adj: torch.Tensor,
        query_drug_mask: torch.Tensor,
        query_drug_sim: torch.Tensor,
        pair_cell_idx: torch.Tensor,
        pair_drug_idx: torch.Tensor,
        query_cell_bank_idx: torch.Tensor | None = None,
        query_drug_bank_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bank_cell_z = self.cell_encoder(bank_cell_x, gene_adj)
        bank_drug_z = self.drug_encoder(bank_drug_x, bank_drug_adj, bank_drug_mask)

        # Reuse bank embeddings during training when queries come directly from the training bank
        q_cell_z = (
            bank_cell_z[query_cell_bank_idx]
            if query_cell_bank_idx is not None
            else self.cell_encoder(query_cell_x, gene_adj)
        )
        q_drug_z = (
            bank_drug_z[query_drug_bank_idx]
            if query_drug_bank_idx is not None
            else self.drug_encoder(query_drug_x, query_drug_adj, query_drug_mask)
        )

        q_cell_sa = F.gelu(
            self.sa_cell_proj(
                self._similarity_aggregate(query_cell_sim, bank_cell_sim, bank_cell_z, query_cell_bank_idx)
            )
        )
        q_drug_sa = F.gelu(
            self.sa_drug_proj(
                self._similarity_aggregate(query_drug_sim, bank_drug_sim, bank_drug_z, query_drug_bank_idx)
            )
        )

        c_twin = q_cell_z[pair_cell_idx]
        c_sa = q_cell_sa[pair_cell_idx]
        d_twin = q_drug_z[pair_drug_idx]
        d_sa = q_drug_sa[pair_drug_idx]

        fused = torch.cat([c_twin, d_twin, c_sa, d_sa], dim=-1)
        return torch.sigmoid(self.head(fused)).squeeze(-1)


def _collate_drug_graphs(graphs: list[MolecularGraph]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_n = max(g.node_features.shape[0] for g in graphs)
    f_dim = graphs[0].node_features.shape[1]
    bsz = len(graphs)
    x = torch.zeros((bsz, max_n, f_dim), dtype=torch.float32)
    adj = torch.zeros((bsz, max_n, max_n), dtype=torch.float32)
    mask = torch.zeros((bsz, max_n), dtype=torch.float32)
    for i, g in enumerate(graphs):
        n = g.node_features.shape[0]
        x[i, :n, :] = torch.from_numpy(g.node_features)
        adj[i, :n, :n] = torch.from_numpy(g.adj_norm)
        mask[i, :n] = 1.0
    return x, adj, mask


@dataclass
class TGSAComparator:
    """Phase 3 M2 TGSA wrapper conforming to SentinelRX's leakage-safe fit/predict API."""

    name: str = "M2_TGSA"
    gene_graph_top_k: int = 256
    reactome_max_pathway_size: int = 250
    reactome_min_shared_pathways: int = 1
    hidden_dim: int = 128
    drug_gnn_layers: int = 3
    cell_gnn_layers: int = 2
    sa_top_k: int = 8
    dropout: float = 0.2
    batch_size: int = 128
    max_epochs: int = 35
    patience: int = 6
    inner_val_fraction: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 2.0
    use_amp: bool = True
    seed: int = 42

    selected_rna_cols_: list[str] | None = None
    rna_mean_: np.ndarray | None = None
    rna_std_: np.ndarray | None = None
    gene_adj_: np.ndarray | None = None
    bank_cells_: list[str] = field(default_factory=list)
    bank_cell_x_: np.ndarray | None = None
    bank_cell_sim_: np.ndarray | None = None
    bank_drugs_: list[str] = field(default_factory=list)
    bank_drug_graphs_: list[MolecularGraph] = field(default_factory=list)
    bank_drug_sim_: np.ndarray | None = None
    model_state_: dict[str, Any] | None = None
    best_epoch_: int = 0
    best_inner_val_rmse_: float = float("nan")
    device_used_: str = "cpu"

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        reactome_df: pd.DataFrame,
        target_col: str = "auc",
        drug_graph_cache: dict[str, MolecularGraph] | None = None,
    ) -> "TGSAComparator":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_used_ = str(device)

        # Nested group split inside training fold ONLY for early stopping (zero test leakage!)
        n_inner_splits = max(2, int(round(1.0 / max(self.inner_val_fraction, 0.1))))
        inner_folds = make_leave_cell_line_out_folds(
            train_df, cell_col="cell_line_id", n_splits=n_inner_splits, shuffle_groups_seed=self.seed
        )
        inner_tr_df = train_df.iloc[inner_folds[0].train_idx].reset_index(drop=True)
        inner_va_df = train_df.iloc[inner_folds[0].val_idx].reset_index(drop=True)

        # Fit omics selection & scaling STRICTLY on inner_tr_df cell lines
        tf = CellFeatureTransform(rna_top_k=self.gene_graph_top_k, mut_top_k=0).fit(
            inner_tr_df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )
        assert tf.selected_rna_cols is not None and tf.rna_scaler is not None
        self.selected_rna_cols_ = tf.selected_rna_cols
        self.rna_mean_ = tf.rna_scaler.mean_.astype(np.float32)
        self.rna_std_ = np.where(tf.rna_scaler.scale_ > 1e-6, tf.rna_scaler.scale_, 1.0).astype(
            np.float32
        )

        self.gene_adj_ = build_reactome_gene_adjacency(
            self.selected_rna_cols_,
            reactome_df,
            max_pathway_size=self.reactome_max_pathway_size,
            min_shared_pathways=self.reactome_min_shared_pathways,
        )

        graph_cache = drug_graph_cache or build_drug_graph_cache(train_df["canonical_smiles"])

        # Training memory bank comes strictly from inner_tr_df
        self.bank_cells_ = sorted(inner_tr_df["cell_line_id"].astype(str).unique())
        cell_node_map = build_cell_gene_node_tensor(
            sorted(train_df["cell_line_id"].astype(str).unique()),
            self.selected_rna_cols_,
            rna_df,
            mut_dmg_df,
            self.rna_mean_,
            self.rna_std_,
        )
        self.bank_cell_x_ = np.stack([cell_node_map[c] for c in self.bank_cells_], axis=0)
        self.bank_cell_sim_ = self.bank_cell_x_.reshape(len(self.bank_cells_), -1)

        self.bank_drugs_ = sorted(inner_tr_df["canonical_smiles"].astype(str).unique())
        self.bank_drug_graphs_ = [graph_cache[s] for s in self.bank_drugs_]
        self.bank_drug_sim_ = compute_morgan_fingerprints(self.bank_drugs_, radius=2, n_bits=512)

        cell_to_bank_idx = {c: i for i, c in enumerate(self.bank_cells_)}
        drug_to_bank_idx = {d: i for i, d in enumerate(self.bank_drugs_)}

        net = TGSANet(
            atom_dim=ATOM_FEAT_DIM,
            cell_node_dim=2,
            hidden_dim=self.hidden_dim,
            drug_layers=self.drug_gnn_layers,
            cell_layers=self.cell_gnn_layers,
            sa_top_k=self.sa_top_k,
            dropout=self.dropout,
        ).to(device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.max_epochs)
        amp_enabled = self.use_amp and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        gene_adj_t = torch.from_numpy(self.gene_adj_).to(device)
        bank_cell_x_t = torch.from_numpy(self.bank_cell_x_).to(device)
        bank_cell_sim_t = torch.from_numpy(self.bank_cell_sim_).to(device)
        bd_x, bd_adj, bd_mask = _collate_drug_graphs(self.bank_drug_graphs_)
        bd_x, bd_adj, bd_mask = bd_x.to(device), bd_adj.to(device), bd_mask.to(device)
        bank_drug_sim_t = torch.from_numpy(self.bank_drug_sim_).to(device)

        # Precompute inner validation tensors
        va_cells = sorted(inner_va_df["cell_line_id"].astype(str).unique())
        va_cell_map = {c: i for i, c in enumerate(va_cells)}
        va_cell_x = np.stack([cell_node_map[c] for c in va_cells], axis=0)
        va_cell_sim = va_cell_x.reshape(len(va_cells), -1)

        va_drugs = sorted(inner_va_df["canonical_smiles"].astype(str).unique())
        va_drug_map = {d: i for i, d in enumerate(va_drugs)}
        vd_x, vd_adj, vd_mask = _collate_drug_graphs([graph_cache[s] for s in va_drugs])
        va_drug_sim = compute_morgan_fingerprints(va_drugs, radius=2, n_bits=512)

        va_c_idx = torch.tensor(
            [va_cell_map[c] for c in inner_va_df["cell_line_id"].astype(str)], dtype=torch.long, device=device
        )
        va_d_idx = torch.tensor(
            [va_drug_map[d] for d in inner_va_df["canonical_smiles"].astype(str)], dtype=torch.long, device=device
        )
        va_y = inner_va_df[target_col].to_numpy(dtype=np.float32)

        # Training pair indices into the training bank (fast!)
        tr_c_bank_idx = np.array([cell_to_bank_idx[c] for c in inner_tr_df["cell_line_id"].astype(str)], dtype=np.int64)
        tr_d_bank_idx = np.array([drug_to_bank_idx[d] for d in inner_tr_df["canonical_smiles"].astype(str)], dtype=np.int64)
        tr_y = inner_tr_df[target_col].to_numpy(dtype=np.float32)

        rng = np.random.default_rng(self.seed)
        best_rmse = float("inf")
        best_state: dict[str, Any] = copy.deepcopy(net.state_dict())
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            perm = rng.permutation(len(inner_tr_df))
            for start in range(0, len(perm), self.batch_size):
                b_idx = perm[start : start + self.batch_size]
                uniq_c, inv_c = np.unique(tr_c_bank_idx[b_idx], return_inverse=True)
                uniq_d, inv_d = np.unique(tr_d_bank_idx[b_idx], return_inverse=True)

                qc_t = torch.from_numpy(uniq_c).to(device)
                qd_t = torch.from_numpy(uniq_d).to(device)
                pc_t = torch.from_numpy(inv_c).to(device)
                pd_t = torch.from_numpy(inv_d).to(device)
                yb_t = torch.from_numpy(tr_y[b_idx]).to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    preds = net(
                        bank_cell_x=bank_cell_x_t,
                        gene_adj=gene_adj_t,
                        bank_cell_sim=bank_cell_sim_t,
                        bank_drug_x=bd_x,
                        bank_drug_adj=bd_adj,
                        bank_drug_mask=bd_mask,
                        bank_drug_sim=bank_drug_sim_t,
                        query_cell_x=bank_cell_x_t[qc_t],
                        query_cell_sim=bank_cell_sim_t[qc_t],
                        query_drug_x=bd_x[qd_t],
                        query_drug_adj=bd_adj[qd_t],
                        query_drug_mask=bd_mask[qd_t],
                        query_drug_sim=bank_drug_sim_t[qd_t],
                        pair_cell_idx=pc_t,
                        pair_drug_idx=pd_t,
                        query_cell_bank_idx=qc_t,
                        query_drug_bank_idx=qd_t,
                    )
                    loss = F.mse_loss(preds, yb_t)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

            # Inner early-stopping evaluation (never touches outer fold val_df!)
            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
                val_preds = net(
                    bank_cell_x=bank_cell_x_t,
                    gene_adj=gene_adj_t,
                    bank_cell_sim=bank_cell_sim_t,
                    bank_drug_x=bd_x,
                    bank_drug_adj=bd_adj,
                    bank_drug_mask=bd_mask,
                    bank_drug_sim=bank_drug_sim_t,
                    query_cell_x=torch.from_numpy(va_cell_x).to(device),
                    query_cell_sim=torch.from_numpy(va_cell_sim).to(device),
                    query_drug_x=vd_x.to(device),
                    query_drug_adj=vd_adj.to(device),
                    query_drug_mask=vd_mask.to(device),
                    query_drug_sim=torch.from_numpy(va_drug_sim).to(device),
                    pair_cell_idx=va_c_idx,
                    pair_drug_idx=va_d_idx,
                    query_cell_bank_idx=None,
                    query_drug_bank_idx=None,
                )
                val_rmse = float(np.sqrt(np.mean((val_preds.cpu().numpy() - va_y) ** 2)))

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
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        drug_graph_cache: dict[str, MolecularGraph] | None = None,
    ) -> np.ndarray:
        if (
            self.model_state_ is None
            or self.selected_rna_cols_ is None
            or self.rna_mean_ is None
            or self.rna_std_ is None
            or self.gene_adj_ is None
            or self.bank_cell_x_ is None
            or self.bank_cell_sim_ is None
            or self.bank_drug_sim_ is None
        ):
            raise RuntimeError("TGSAComparator must be fitted before predict().")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = TGSANet(
            atom_dim=ATOM_FEAT_DIM,
            cell_node_dim=2,
            hidden_dim=self.hidden_dim,
            drug_layers=self.drug_gnn_layers,
            cell_layers=self.cell_gnn_layers,
            sa_top_k=self.sa_top_k,
            dropout=self.dropout,
        ).to(device)
        net.load_state_dict(self.model_state_)
        net.eval()

        graph_cache = drug_graph_cache or build_drug_graph_cache(df["canonical_smiles"])
        q_cells = sorted(df["cell_line_id"].astype(str).unique())
        q_cell_map = {c: i for i, c in enumerate(q_cells)}
        q_node_map = build_cell_gene_node_tensor(
            q_cells, self.selected_rna_cols_, rna_df, mut_dmg_df, self.rna_mean_, self.rna_std_
        )
        qc_x = np.stack([q_node_map[c] for c in q_cells], axis=0)
        qc_sim = qc_x.reshape(len(q_cells), -1)

        q_drugs = sorted(df["canonical_smiles"].astype(str).unique())
        q_drug_map = {d: i for i, d in enumerate(q_drugs)}
        qd_x, qd_adj, qd_mask = _collate_drug_graphs([graph_cache[s] for s in q_drugs])
        qd_sim = compute_morgan_fingerprints(q_drugs, radius=2, n_bits=512)

        gene_adj_t = torch.from_numpy(self.gene_adj_).to(device)
        bank_cell_x_t = torch.from_numpy(self.bank_cell_x_).to(device)
        bank_cell_sim_t = torch.from_numpy(self.bank_cell_sim_).to(device)
        bd_x, bd_adj, bd_mask = _collate_drug_graphs(self.bank_drug_graphs_)
        bd_x, bd_adj, bd_mask = bd_x.to(device), bd_adj.to(device), bd_mask.to(device)
        bank_drug_sim_t = torch.from_numpy(self.bank_drug_sim_).to(device)

        qc_x_t = torch.from_numpy(qc_x).to(device)
        qc_sim_t = torch.from_numpy(qc_sim).to(device)
        qd_x_t, qd_adj_t, qd_mask_t = qd_x.to(device), qd_adj.to(device), qd_mask.to(device)
        qd_sim_t = torch.from_numpy(qd_sim).to(device)

        pc_all = np.array([q_cell_map[c] for c in df["cell_line_id"].astype(str)], dtype=np.int64)
        pd_all = np.array([q_drug_map[d] for d in df["canonical_smiles"].astype(str)], dtype=np.int64)

        amp_enabled = self.use_amp and device.type == "cuda"
        out = np.empty(len(df), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_enabled):
            for start in range(0, len(df), 2048):
                end = min(start + 2048, len(df))
                preds = net(
                    bank_cell_x=bank_cell_x_t,
                    gene_adj=gene_adj_t,
                    bank_cell_sim=bank_cell_sim_t,
                    bank_drug_x=bd_x,
                    bank_drug_adj=bd_adj,
                    bank_drug_mask=bd_mask,
                    bank_drug_sim=bank_drug_sim_t,
                    query_cell_x=qc_x_t,
                    query_cell_sim=qc_sim_t,
                    query_drug_x=qd_x_t,
                    query_drug_adj=qd_adj_t,
                    query_drug_mask=qd_mask_t,
                    query_drug_sim=qd_sim_t,
                    pair_cell_idx=torch.from_numpy(pc_all[start:end]).to(device),
                    pair_drug_idx=torch.from_numpy(pd_all[start:end]).to(device),
                )
                out[start:end] = preds.cpu().numpy().astype(np.float32)
        return out
