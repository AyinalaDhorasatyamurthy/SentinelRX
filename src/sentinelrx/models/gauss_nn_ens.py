"""Phase 5 M4 GaussNNEns-style uncertainty ensemble (aleatoric + epistemic)."""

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
from sentinelrx.features.pipeline import CellFeatureTransform, compute_morgan_fingerprints


class GaussUNONet(nn.Module):
    """Multi-modal residual network outputting predictive mean and aleatoric variance."""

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
        self.trunk = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.raw_var_head = nn.Linear(hidden_dim, 1)

    def forward(
        self, x_rna: torch.Tensor, x_mut: torch.Tensor, x_drug: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zr = self.rna_enc(x_rna)
        zm = self.mut_enc(x_mut)
        zd = self.drug_enc(x_drug)
        h = self.trunk(torch.cat([zr, zm, zd], dim=-1))
        mu = torch.sigmoid(self.mean_head(h)).squeeze(-1)
        var = F.softplus(self.raw_var_head(h)).squeeze(-1).clamp(min=1e-5, max=1.0)
        return mu, var


@dataclass(frozen=True)
class UncertaintyOutput:
    """Decomposed predictive distribution from GaussNNEns."""

    mean: np.ndarray
    aleatoric_std: np.ndarray
    epistemic_std: np.ndarray
    total_std: np.ndarray
    calibrated_std: np.ndarray
    interval_low_90: np.ndarray
    interval_high_90: np.ndarray


@dataclass
class GaussNNEnsModel:
    """Sequential M-member Gaussian ensemble with training-only variance calibration."""

    name: str = "M4_GaussNNEns"
    n_members: int = 5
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
    member_states_: list[dict[str, Any]] = field(default_factory=list)
    member_best_epochs_: list[int] = field(default_factory=list)
    calibration_scale_: float = 1.0
    device_used_: str = "cpu"

    def _fit_single_member(
        self,
        *,
        member_seed: int,
        x_tr_cell: np.ndarray,
        x_tr_drug: np.ndarray,
        y_tr: np.ndarray,
        x_va_cell: np.ndarray,
        x_va_drug: np.ndarray,
        y_va: np.ndarray,
        device: torch.device,
    ) -> tuple[dict[str, Any], int]:
        torch.manual_seed(member_seed)
        rng = np.random.default_rng(member_seed)

        net = GaussUNONet(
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
        va_y_t = torch.from_numpy(y_va).to(device)

        best_nll = float("inf")
        best_state: dict[str, Any] = copy.deepcopy(net.state_dict())
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            net.train()
            perm = rng.permutation(len(y_tr))
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start : start + self.batch_size]
                cb = torch.from_numpy(x_tr_cell[idx]).to(device)
                db = torch.from_numpy(x_tr_drug[idx]).to(device)
                yb = torch.from_numpy(y_tr[idx]).to(device)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    mu, var = net(cb[:, : self.rna_dim_], cb[:, self.rna_dim_ :], db)
                    loss = F.gaussian_nll_loss(mu, yb, var, eps=1e-5)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            sched.step()

            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                v_mu, v_var = net(va_r_t, va_m_t, va_d_t)
                val_nll = float(F.gaussian_nll_loss(v_mu, va_y_t, v_var, eps=1e-5).item())

            if val_nll < best_nll - 1e-4:
                best_nll = val_nll
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break

        return best_state, best_epoch

    def fit(
        self,
        train_df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        target_col: str = "auc",
        **_: Any,
    ) -> "GaussNNEnsModel":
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

        self.member_states_ = []
        self.member_best_epochs_ = []
        for m in range(self.n_members):
            state, best_ep = self._fit_single_member(
                member_seed=self.seed + (m * 101),
                x_tr_cell=x_tr_cell,
                x_tr_drug=x_tr_drug,
                y_tr=y_tr,
                x_va_cell=x_va_cell,
                x_va_drug=x_va_drug,
                y_va=y_va,
                device=device,
            )
            self.member_states_.append(state)
            self.member_best_epochs_.append(best_ep)

        # Fit 90% interval scale factor strictly on inner validation residuals (zero test leakage)
        self.calibration_scale_ = 1.0
        va_out = self._predict_from_arrays(x_va_cell, x_va_drug)
        z_ratios = np.abs(y_va - va_out.mean) / np.maximum(va_out.total_std, 1e-5)
        q90 = float(np.quantile(z_ratios, 0.90))
        self.calibration_scale_ = float(np.clip(q90 / 1.64485, 0.5, 5.0))
        return self

    def _predict_from_arrays(self, x_cell: np.ndarray, x_drug: np.ndarray) -> UncertaintyOutput:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_on = self.use_amp and device.type == "cuda"
        n = len(x_cell)
        m_count = len(self.member_states_)
        mus = np.empty((m_count, n), dtype=np.float32)
        vars_ = np.empty((m_count, n), dtype=np.float32)

        net = GaussUNONet(
            rna_dim=self.rna_dim_,
            mut_dim=self.mut_dim_,
            drug_dim=self.morgan_bits,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(device)

        for m_idx, state in enumerate(self.member_states_):
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_on):
                for start in range(0, n, 2048):
                    end = min(start + 2048, n)
                    cb = torch.from_numpy(x_cell[start:end]).to(device)
                    db = torch.from_numpy(x_drug[start:end]).to(device)
                    mu, var = net(cb[:, : self.rna_dim_], cb[:, self.rna_dim_ :], db)
                    mus[m_idx, start:end] = mu.cpu().numpy()
                    vars_[m_idx, start:end] = var.cpu().numpy()

        ens_mean = mus.mean(axis=0).astype(np.float32)
        aleatoric_var = vars_.mean(axis=0).astype(np.float32)
        epistemic_var = mus.var(axis=0).astype(np.float32)
        total_var = aleatoric_var + epistemic_var

        aleatoric_std = np.sqrt(aleatoric_var).astype(np.float32)
        epistemic_std = np.sqrt(epistemic_var).astype(np.float32)
        total_std = np.sqrt(total_var).astype(np.float32)
        calibrated_std = (total_std * self.calibration_scale_).astype(np.float32)
        half_width = 1.64485 * calibrated_std

        return UncertaintyOutput(
            mean=ens_mean,
            aleatoric_std=aleatoric_std,
            epistemic_std=epistemic_std,
            total_std=total_std,
            calibrated_std=calibrated_std,
            interval_low_90=(ens_mean - half_width).astype(np.float32),
            interval_high_90=(ens_mean + half_width).astype(np.float32),
        )

    def predict_with_uncertainty(
        self,
        df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
    ) -> UncertaintyOutput:
        if not self.member_states_ or self.cell_transform_ is None:
            raise RuntimeError("GaussNNEnsModel must be fitted before predict_with_uncertainty().")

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
        return self._predict_from_arrays(x_cell, x_drug)

    def predict(
        self,
        df: pd.DataFrame,
        rna_df: pd.DataFrame,
        mut_dmg_df: pd.DataFrame,
        **_: Any,
    ) -> np.ndarray:
        return self.predict_with_uncertainty(df, rna_df, mut_dmg_df).mean
