"""Phase 4 M3 benchmark comparators: UNO (multi-modal MLP) and GraphDRP (GNN + 1D-CNN)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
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
    build_drug_graph_cache,
)
from sentinelrx.features.pipeline import CellFeatureTransform, compute_morgan_fingerprints
from sentinelrx.models.tgsa import DrugGraphEncoder, _collate_drug_graphs


class UNONet(nn.Module):
    """Multi-modal residual MLP comparator (RNA + Mutation + Morgan FP)."""

    def __init__(
        self,
        *,
        rna_dim: int,
        mut_dim: int,
        drug_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.rna_enc = nn.Sequential(
            nn.Linear(rna_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.mut_enc = nn.Sequential(
            nn.Linear(mut_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
        )
        self.drug_enc = nn.Sequential(
            nn.Linear(drug_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        fused_dim = hidden_dim + (hidden_dim // 2) + hidden_dim
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, x_rna: torch.Tensor, x_mut: torch.Tensor, x_drug: torch.Tensor
    ) -> torch.Tensor:
        zr = self.rna_enc(x_rna)
        zm = self.mut_enc(x_mut)
        zd = self.drug_enc(x_drug)
        return torch.sigmoid(self.head(torch.cat([zr, zm, zd], dim=-1))).squeeze(-1)


class GraphDRPNet(nn.Module):
    """GraphDRP comparator: Molecular drug GNN + 1D-CNN omics encoder."""

    def __init__(
        self,
        *,
        atom_dim: int = ATOM_FEAT_DIM,
        cell_dim: int,
        hidden_dim: int = 128,
        drug_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.drug_gnn = DrugGraphEncoder(
            atom_dim, hidden_dim, num_layers=drug_layers, dropout=dropout
        )
        self.cell_cnn = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(64 * 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        cell_vec: torch.Tensor,
        drug_x: torch.Tensor,
        drug_adj: torch.Tensor,
        drug_mask: torch.Tensor,
        pair_cell_idx: torch.Tensor,
        pair_drug_idx: torch.Tensor,
    ) -> torch.Tensor:
        z_cells = self.cell_cnn(cell_vec.unsqueeze(1))
        z_drugs = self.drug_gnn(drug_x, drug_adj, drug_mask)
        fused = torch.cat([z_cells[pair_cell_idx], z_drugs[pair_drug_idx]], dim=-1)
        return torch.sigmoid(self.head(fused)).squeeze(-1)


@dataclass
class UNOComparator:
    """M3 UNO multi-modal neural comparator under SentinelRX's training-only protocol."""

    name: str = "M3_UNO"
    rna_top_k: int = 512
    mut_top_k: int = 128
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

    cell_transform_: CellFeatureTransform | None = None
    rna_dim_: int = 0
    mut_dim_: int = 0
    model_state_: dict[str, Any] | None = None
    best_epoch_: int = 0
    best_inner_val_rmse_: float = float("nan")
    device_used_: str = "cpu"

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        target_col: str = "auc",
        **_: Any,
    ) -> "UNOComparator":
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

        self.cell_transform_ = CellFeatureTransform(
            rna_top_k=self.rna_top_k, mut_top_k=self.mut_top_k
        ).fit(tr_df["cell_line_id"].tolist(), rna_df, mut_dmg_df)
        assert self.cell_transform_.selected_rna_cols is not None
        assert self.cell_transform_.selected_mut_cols is not None
        self.rna_dim_ = len(self.cell_transform_.selected_rna_cols)
        self.mut_dim_ = len(self.cell_transform_.selected_mut_cols) + 1

        cell_map = self.cell_transform_.transform_cells(
            train_df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )
        uniq_drugs = sorted(train_df["canonical_smiles"].astype(str).unique())
        fp_arr = compute_morgan_fingerprints(
            uniq_drugs, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

        x_tr_cell = np.vstack([cell_map[c] for c in tr_df["cell_line_id"]]).astype(np.float32)
        x_tr_drug = np.vstack([fp_map[s] for s in tr_df["canonical_smiles"]]).astype(np.float32)
        y_tr = tr_df[target_col].to_numpy(dtype=np.float32)

        x_va_cell = np.vstack([cell_map[c] for c in va_df["cell_line_id"]]).astype(np.float32)
        x_va_drug = np.vstack([fp_map[s] for s in va_df["canonical_smiles"]]).astype(np.float32)
        y_va = va_df[target_col].to_numpy(dtype=np.float32)

        net = UNONet(
            rna_dim=self.rna_dim_,
            mut_dim=self.mut_dim_,
            drug_dim=self.morgan_bits,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        amp_on = self.use_amp and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

        va_r_t = torch.from_numpy(x_va_cell[:, : self.rna_dim_]).to(device)
        va_m_t = torch.from_numpy(x_va_cell[:, self.rna_dim_ :]).to(device)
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
                cb = torch.from_numpy(x_tr_cell[idx]).to(device)
                db = torch.from_numpy(x_tr_drug[idx]).to(device)
                yb = torch.from_numpy(y_tr[idx]).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    pred = net(cb[:, : self.rna_dim_], cb[:, self.rna_dim_ :], db)
                    loss = F.mse_loss(pred, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                vp = net(va_r_t, va_m_t, va_d_t).cpu().numpy()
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
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        **_: Any,
    ) -> np.ndarray:
        if self.model_state_ is None or self.cell_transform_ is None:
            raise RuntimeError("UNOComparator must be fitted before predict().")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = UNONet(
            rna_dim=self.rna_dim_,
            mut_dim=self.mut_dim_,
            drug_dim=self.morgan_bits,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(device)
        net.load_state_dict(self.model_state_)
        net.eval()

        cell_map = self.cell_transform_.transform_cells(
            df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )
        uniq_drugs = sorted(df["canonical_smiles"].astype(str).unique())
        fp_arr = compute_morgan_fingerprints(
            uniq_drugs, radius=self.morgan_radius, n_bits=self.morgan_bits
        )
        fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

        x_cell = np.vstack([cell_map[c] for c in df["cell_line_id"]]).astype(np.float32)
        x_drug = np.vstack([fp_map[s] for s in df["canonical_smiles"]]).astype(np.float32)

        amp_on = self.use_amp and device.type == "cuda"
        out = np.empty(len(df), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
            for start in range(0, len(df), 2048):
                end = min(start + 2048, len(df))
                cb = torch.from_numpy(x_cell[start:end]).to(device)
                db = torch.from_numpy(x_drug[start:end]).to(device)
                out[start:end] = net(cb[:, : self.rna_dim_], cb[:, self.rna_dim_ :], db).cpu().numpy()
        return out


@dataclass
class GraphDRPComparator:
    """M3 GraphDRP comparator: Molecular graph GNN + 1D-CNN cell-line omics encoder."""

    name: str = "M3_GraphDRP"
    rna_top_k: int = 512
    mut_top_k: int = 128
    hidden_dim: int = 128
    drug_gnn_layers: int = 3
    dropout: float = 0.2
    batch_size: int = 256
    max_epochs: int = 35
    patience: int = 6
    inner_val_fraction: float = 0.15
    lr: float = 1e-3
    weight_decay: float = 1e-4
    use_amp: bool = True
    seed: int = 42

    cell_transform_: CellFeatureTransform | None = None
    cell_dim_: int = 0
    model_state_: dict[str, Any] | None = None
    best_epoch_: int = 0
    best_inner_val_rmse_: float = float("nan")
    device_used_: str = "cpu"

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        target_col: str = "auc",
        drug_graph_cache: dict[str, MolecularGraph] | None = None,
        **_: Any,
    ) -> "GraphDRPComparator":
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

        self.cell_transform_ = CellFeatureTransform(
            rna_top_k=self.rna_top_k, mut_top_k=self.mut_top_k
        ).fit(tr_df["cell_line_id"].tolist(), rna_df, mut_dmg_df)
        assert self.cell_transform_.selected_rna_cols is not None
        assert self.cell_transform_.selected_mut_cols is not None
        self.cell_dim_ = (
            len(self.cell_transform_.selected_rna_cols)
            + len(self.cell_transform_.selected_mut_cols)
            + 1
        )

        graph_cache = drug_graph_cache or build_drug_graph_cache(train_df["canonical_smiles"])
        cell_map = self.cell_transform_.transform_cells(
            train_df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )

        tr_cells = sorted(tr_df["cell_line_id"].astype(str).unique())
        tr_c_map = {c: i for i, c in enumerate(tr_cells)}
        tr_c_t = torch.from_numpy(np.vstack([cell_map[c] for c in tr_cells])).to(device)

        tr_drugs = sorted(tr_df["canonical_smiles"].astype(str).unique())
        tr_d_map = {d: i for i, d in enumerate(tr_drugs)}
        tr_dx, tr_dadj, tr_dmask = _collate_drug_graphs([graph_cache[s] for s in tr_drugs])
        tr_dx, tr_dadj, tr_dmask = tr_dx.to(device), tr_dadj.to(device), tr_dmask.to(device)

        tr_pc = np.array([tr_c_map[c] for c in tr_df["cell_line_id"].astype(str)], dtype=np.int64)
        tr_pd = np.array([tr_d_map[s] for s in tr_df["canonical_smiles"].astype(str)], dtype=np.int64)
        y_tr = tr_df[target_col].to_numpy(dtype=np.float32)

        va_cells = sorted(va_df["cell_line_id"].astype(str).unique())
        va_c_map = {c: i for i, c in enumerate(va_cells)}
        va_c_t = torch.from_numpy(np.vstack([cell_map[c] for c in va_cells])).to(device)

        va_drugs = sorted(va_df["canonical_smiles"].astype(str).unique())
        va_d_map = {d: i for i, d in enumerate(va_drugs)}
        va_dx, va_dadj, va_dmask = _collate_drug_graphs([graph_cache[s] for s in va_drugs])
        va_dx, va_dadj, va_dmask = va_dx.to(device), va_dadj.to(device), va_dmask.to(device)

        va_pc = torch.tensor([va_c_map[c] for c in va_df["cell_line_id"].astype(str)], dtype=torch.long, device=device)
        va_pd = torch.tensor([va_d_map[s] for s in va_df["canonical_smiles"].astype(str)], dtype=torch.long, device=device)
        y_va = va_df[target_col].to_numpy(dtype=np.float32)

        net = GraphDRPNet(
            atom_dim=ATOM_FEAT_DIM,
            cell_dim=self.cell_dim_,
            hidden_dim=self.hidden_dim,
            drug_layers=self.drug_gnn_layers,
            dropout=self.dropout,
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        amp_on = self.use_amp and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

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
                uniq_c, inv_c = np.unique(tr_pc[idx], return_inverse=True)
                uniq_d, inv_d = np.unique(tr_pd[idx], return_inverse=True)

                uc_t = torch.from_numpy(uniq_c).to(device)
                ud_t = torch.from_numpy(uniq_d).to(device)
                pc_t = torch.from_numpy(inv_c).to(device)
                pd_t = torch.from_numpy(inv_d).to(device)
                yb = torch.from_numpy(y_tr[idx]).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    pred = net(tr_c_t[uc_t], tr_dx[ud_t], tr_dadj[ud_t], tr_dmask[ud_t], pc_t, pd_t)
                    loss = F.mse_loss(pred, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                vp = net(va_c_t, va_dx, va_dadj, va_dmask, va_pc, va_pd).cpu().numpy()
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
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        drug_graph_cache: dict[str, MolecularGraph] | None = None,
        **_: Any,
    ) -> np.ndarray:
        if self.model_state_ is None or self.cell_transform_ is None:
            raise RuntimeError("GraphDRPComparator must be fitted before predict().")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = GraphDRPNet(
            atom_dim=ATOM_FEAT_DIM,
            cell_dim=self.cell_dim_,
            hidden_dim=self.hidden_dim,
            drug_layers=self.drug_gnn_layers,
            dropout=self.dropout,
        ).to(device)
        net.load_state_dict(self.model_state_)
        net.eval()

        graph_cache = drug_graph_cache or build_drug_graph_cache(df["canonical_smiles"])
        cell_map = self.cell_transform_.transform_cells(
            df["cell_line_id"].tolist(), rna_df, mut_dmg_df
        )
        q_cells = sorted(df["cell_line_id"].astype(str).unique())
        q_c_map = {c: i for i, c in enumerate(q_cells)}
        qc_t = torch.from_numpy(np.vstack([cell_map[c] for c in q_cells])).to(device)

        q_drugs = sorted(df["canonical_smiles"].astype(str).unique())
        q_d_map = {d: i for i, d in enumerate(q_drugs)}
        qd_x, qd_adj, qd_mask = _collate_drug_graphs([graph_cache[s] for s in q_drugs])
        qd_x, qd_adj, qd_mask = qd_x.to(device), qd_adj.to(device), qd_mask.to(device)

        pc_all = np.array([q_c_map[c] for c in df["cell_line_id"].astype(str)], dtype=np.int64)
        pd_all = np.array([q_d_map[s] for s in df["canonical_smiles"].astype(str)], dtype=np.int64)

        amp_on = self.use_amp and device.type == "cuda"
        out = np.empty(len(df), dtype=np.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
            for start in range(0, len(df), 2048):
                end = min(start + 2048, len(df))
                preds = net(
                    qc_t,
                    qd_x,
                    qd_adj,
                    qd_mask,
                    torch.from_numpy(pc_all[start:end]).to(device),
                    torch.from_numpy(pd_all[start:end]).to(device),
                )
                out[start:end] = preds.cpu().numpy().astype(np.float32)
        return out
