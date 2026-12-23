"""Model-appropriate feature attribution methods (TreeSHAP, Integrated Gradients, DrugCell VNN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sentinelrx.features.pipeline import compute_morgan_fingerprints
from sentinelrx.models.baselines import LightGBMComparator
from sentinelrx.models.drugcell import DrugCellComparator, DrugCellNet
from sentinelrx.models.gauss_nn_ens import GaussNNEnsModel, GaussUNONet

NON_CAUSAL_NOTE = (
    "Model-associated feature/pathway attribution only; attribution alone is not causal evidence."
)


@dataclass(frozen=True)
class AttributionResult:
    """Structured attribution output for one model and target quantity."""

    model_name: str
    method: str
    explained_target: str  # "predicted_response" or "predicted_uncertainty"
    feature_names: list[str]
    attributions: np.ndarray  # [N_samples, N_features]
    caveat: str = NON_CAUSAL_NOTE


def get_cell_drug_feature_names(
    selected_rna_cols: list[str],
    selected_mut_cols: list[str],
    morgan_bits: int = 512,
    *,
    include_drug_fp: bool = True,
) -> list[str]:
    """Return ordered feature names matching CellFeatureTransform.build_pair_matrix."""
    names = [f"RNA::{c}" for c in selected_rna_cols]
    names.extend(f"MUT::{c}" for c in selected_mut_cols)
    names.append("MUT_BURDEN::log1p_total_damaging")
    if include_drug_fp:
        names.extend(f"DRUG_FP::bit_{i}" for i in range(morgan_bits))
    return names


def explain_lightgbm_treeshap(
    model: LightGBMComparator,
    df: pd.DataFrame,
    rna_df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
) -> AttributionResult:
    """Compute exact TreeSHAP contributions via LightGBM pred_contrib=True."""
    if model.cell_transform_ is None or model.model_ is None:
        raise RuntimeError("LightGBMComparator must be fitted before explanation.")
    assert model.cell_transform_.selected_rna_cols is not None
    assert model.cell_transform_.selected_mut_cols is not None

    x = model.cell_transform_.build_pair_matrix(
        df,
        rna_df,
        mut_dmg_df,
        morgan_radius=model.morgan_radius,
        morgan_bits=model.morgan_bits,
        include_drug_fp=True,
    )
    contribs = model.model_.predict(x, pred_contrib=True)
    # Last column is expected base value; drop it for per-feature attributions
    shap_vals = np.asarray(contribs[:, :-1], dtype=np.float32)
    names = get_cell_drug_feature_names(
        model.cell_transform_.selected_rna_cols,
        model.cell_transform_.selected_mut_cols,
        morgan_bits=model.morgan_bits,
        include_drug_fp=True,
    )
    return AttributionResult(
        model_name=model.name,
        method="TreeSHAP (LightGBM pred_contrib)",
        explained_target="predicted_response",
        feature_names=names,
        attributions=shap_vals,
    )


def _prepare_gaussnn_inputs(
    model: GaussNNEnsModel,
    df: pd.DataFrame,
    rna_df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if model.cell_transform_ is None or not model.member_states_:
        raise RuntimeError("GaussNNEnsModel must be fitted before explanation.")
    assert model.cell_transform_.selected_rna_cols is not None
    assert model.cell_transform_.selected_mut_cols is not None

    cell_map = model.cell_transform_.transform_cells(
        df["cell_line_id"].tolist(), rna_df, mut_dmg_df
    )
    uniq_drugs = sorted(df["canonical_smiles"].astype(str).unique())
    fp_arr = compute_morgan_fingerprints(
        uniq_drugs, radius=model.morgan_radius, n_bits=model.morgan_bits
    )
    fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

    x_cell = np.vstack([cell_map[c] for c in df["cell_line_id"]]).astype(np.float32)
    x_drug = np.vstack([fp_map[s] for s in df["canonical_smiles"]]).astype(np.float32)
    x_rna = x_cell[:, : model.rna_dim_]
    x_mut = x_cell[:, model.rna_dim_ :]
    names = get_cell_drug_feature_names(
        model.cell_transform_.selected_rna_cols,
        model.cell_transform_.selected_mut_cols,
        morgan_bits=model.morgan_bits,
        include_drug_fp=True,
    )
    return x_rna, x_mut, x_drug, names


def explain_gaussnn_integrated_gradients(
    model: GaussNNEnsModel,
    df: pd.DataFrame,
    rna_df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
    *,
    target: str = "response",
    n_steps: int = 24,
    member_indices: list[int] | None = None,
) -> AttributionResult:
    """Compute Integrated Gradients separately for predicted response vs. uncertainty.

    target="response" explains ensemble mean AUC.
    target="uncertainty" explains ensemble calibrated total predictive std.
    """
    if target not in {"response", "uncertainty"}:
        raise ValueError("target must be 'response' or 'uncertainty'.")

    x_rna, x_mut, x_drug, names = _prepare_gaussnn_inputs(model, df, rna_df, mut_dmg_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    chosen = member_indices if member_indices is not None else list(range(len(model.member_states_)))
    nets: list[GaussUNONet] = []
    for idx in chosen:
        net = GaussUNONet(
            rna_dim=model.rna_dim_,
            mut_dim=model.mut_dim_,
            drug_dim=model.morgan_bits,
            hidden_dim=model.hidden_dim,
            dropout=model.dropout,
        ).to(device)
        net.load_state_dict(model.member_states_[idx])
        net.eval()
        nets.append(net)

    xr_t = torch.from_numpy(x_rna).to(device)
    xm_t = torch.from_numpy(x_mut).to(device)
    xd_t = torch.from_numpy(x_drug).to(device)

    alphas = torch.linspace(0.0, 1.0, steps=n_steps, device=device)
    grad_sum_r = torch.zeros_like(xr_t)
    grad_sum_m = torch.zeros_like(xm_t)
    grad_sum_d = torch.zeros_like(xd_t)

    for alpha in alphas:
        ar = (alpha * xr_t).detach().requires_grad_(True)
        am = (alpha * xm_t).detach().requires_grad_(True)
        ad = (alpha * xd_t).detach().requires_grad_(True)

        mus = []
        vars_ = []
        for net in nets:
            mu, var = net(ar, am, ad)
            mus.append(mu)
            vars_.append(var)

        mu_stack = torch.stack(mus, dim=0)
        var_stack = torch.stack(vars_, dim=0)
        ens_mean = mu_stack.mean(dim=0)

        if target == "response":
            scalar_out = ens_mean.sum()
        else:
            aleatoric_var = var_stack.mean(dim=0)
            epistemic_var = mu_stack.var(dim=0, unbiased=False)
            total_std = torch.sqrt(aleatoric_var + epistemic_var + 1e-8) * model.calibration_scale_
            scalar_out = total_std.sum()

        gr, gm, gd = torch.autograd.grad(scalar_out, [ar, am, ad])
        grad_sum_r += gr.detach()
        grad_sum_m += gm.detach()
        grad_sum_d += gd.detach()

    ig_r = (xr_t * (grad_sum_r / n_steps)).cpu().numpy()
    ig_m = (xm_t * (grad_sum_m / n_steps)).cpu().numpy()
    ig_d = (xd_t * (grad_sum_d / n_steps)).cpu().numpy()
    combined = np.hstack([ig_r, ig_m, ig_d]).astype(np.float32)

    explained_label = "predicted_response" if target == "response" else "predicted_uncertainty"
    return AttributionResult(
        model_name=model.name,
        method=f"IntegratedGradients (steps={n_steps}, members={len(chosen)})",
        explained_target=explained_label,
        feature_names=names,
        attributions=combined,
    )


def explain_drugcell_subsystems(
    model: DrugCellComparator,
    df: pd.DataFrame,
    mut_dmg_df: pd.DataFrame,
    mut_hot_df: pd.DataFrame | None = None,
    *,
    n_steps: int = 24,
) -> pd.DataFrame:
    """Compute model-native Reactome VNN subsystem attributions for DrugCell."""
    if model.model_state_ is None or model.mask_ is None:
        raise RuntimeError("DrugCellComparator must be fitted before explanation.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DrugCellNet(
        gene_to_pathway_mask=torch.from_numpy(model.mask_),
        subsystem_dim=model.subsystem_dim,
        drug_dim=model.morgan_bits,
        hidden_dim=model.hidden_dim,
        dropout=model.dropout,
    ).to(device)
    net.load_state_dict(model.model_state_)
    net.eval()

    mut_map = model._combine_binary_mutations(
        df["cell_line_id"].tolist(), model.selected_genes_, mut_dmg_df, mut_hot_df
    )
    uniq_drugs = sorted(df["canonical_smiles"].astype(str).unique())
    fp_arr = compute_morgan_fingerprints(
        uniq_drugs, radius=model.morgan_radius, n_bits=model.morgan_bits
    )
    fp_map = {smi: fp_arr[i] for i, smi in enumerate(uniq_drugs)}

    xm_t = torch.from_numpy(np.vstack([mut_map[c] for c in df["cell_line_id"]])).to(device)
    xd_t = torch.from_numpy(np.vstack([fp_map[s] for s in df["canonical_smiles"]])).to(device)

    with torch.no_grad():
        sub_full = net.vnn_subsystems(xm_t)
        sub_zero = net.vnn_subsystems(torch.zeros_like(xm_t))
        zd_fixed = net.drug_branch(xd_t)

    # Integrated gradients directly w.r.t. Reactome VNN subsystem layer activations
    alphas = torch.linspace(0.0, 1.0, steps=n_steps, device=device)
    grad_sum = torch.zeros_like(sub_full)
    for alpha in alphas:
        sub_interp = (sub_zero + alpha * (sub_full - sub_zero)).detach().requires_grad_(True)
        z_cell = net.vnn_root(sub_interp)
        pred = torch.sigmoid(net.head(torch.cat([z_cell, zd_fixed], dim=-1))).squeeze(-1)
        (g,) = torch.autograd.grad(pred.sum(), sub_interp)
        grad_sum += g.detach()

    ig_sub = ((sub_full - sub_zero) * (grad_sum / n_steps)).cpu().numpy()
    # Reshape [N_samples, n_pathways, subsystem_dim] -> sum across subsystem neurons
    n_p = len(model.pathways_)
    ig_per_pathway = ig_sub.reshape(len(df), n_p, model.subsystem_dim).sum(axis=-1)
    mean_abs = np.abs(ig_per_pathway).mean(axis=0)
    mean_signed = ig_per_pathway.mean(axis=0)

    rows: list[dict[str, Any]] = []
    for p_idx, (pid, pname) in enumerate(model.pathways_):
        n_genes = int(model.mask_[p_idx].sum())
        rows.append(
            {
                "pathway_id": pid,
                "pathway_name": pname,
                "n_mapped_genes": n_genes,
                "mean_abs_attribution": round(float(mean_abs[p_idx]), 6),
                "mean_signed_attribution": round(float(mean_signed[p_idx]), 6),
                "method": "DrugCell VNN subsystem IG",
                "caveat": NON_CAUSAL_NOTE,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_abs_attribution", ascending=False).reset_index(drop=True)


def summarize_top_features(result: AttributionResult, top_k: int = 15) -> pd.DataFrame:
    """Summarize top model-associated features globally across evaluated pairs."""
    mean_abs = np.abs(result.attributions).mean(axis=0)
    mean_signed = result.attributions.mean(axis=0)
    order = np.argsort(-mean_abs)[:top_k]

    rows = []
    for rank, idx in enumerate(order, start=1):
        fname = result.feature_names[idx]
        modality = fname.split("::", 1)[0]
        rows.append(
            {
                "rank": rank,
                "feature": fname,
                "modality": modality,
                "mean_abs_attr": round(float(mean_abs[idx]), 6),
                "mean_signed_attr": round(float(mean_signed[idx]), 6),
                "explained_target": result.explained_target,
                "caveat": result.caveat,
            }
        )
    return pd.DataFrame(rows)
