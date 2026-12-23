"""Phase 6 runner: model-appropriate attributions, Reactome pathways, and stability checks."""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from sentinelrx.evaluation.splits import make_leave_cell_line_out_folds
from sentinelrx.explainability.attributions import (
    NON_CAUSAL_NOTE,
    explain_drugcell_subsystems,
    explain_gaussnn_integrated_gradients,
    explain_lightgbm_treeshap,
    summarize_top_features,
)
from sentinelrx.explainability.pathways import aggregate_attributions_to_reactome
from sentinelrx.explainability.stability import (
    compute_pairwise_stability,
    importance_dict_from_attribution,
)
from sentinelrx.models.baselines import LightGBMComparator
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import verify_manifest
from sentinelrx.security.rbac import require_permission


def run_phase6_explainability(
    root: Path,
    *,
    actor: str = "sentinelrx_pipeline",
    role: str = "admin",
) -> dict[str, Any]:
    """Generate model-appropriate explanations, pathway aggregations, and stability metrics."""
    cfg = yaml.safe_load((root / "configs" / "phase6_explainability.yaml").read_text(encoding="utf-8"))
    exp_cfg = cfg["explainability"]
    seed = int(cfg["seed"])
    n_folds = int(cfg["n_folds"])

    audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")
    require_permission(
        actor=actor,
        role=role,
        permission="metrics:read",
        object_id="phase6_explainability_v1",
        reason="Compute Phase 6 attributions, pathway summaries, and stability checks",
        audit=audit,
    )

    processed_dir = root / "data" / "processed"
    verify_manifest(processed_dir, root / "data" / "manifests" / "processed_manifest.json")
    verify_manifest(
        root / "artifacts" / "phase2_baselines" / "models",
        root / "artifacts" / "phase2_baselines" / "models_manifest.json",
    )
    verify_manifest(
        root / "artifacts" / "phase4_comparators" / "models",
        root / "artifacts" / "phase4_comparators" / "models_manifest.json",
    )
    verify_manifest(
        root / "artifacts" / "phase5_reliability" / "models",
        root / "artifacts" / "phase5_reliability" / "models_manifest.json",
    )

    dev_df = pd.read_parquet(processed_dir / "gdsc2_lung_responses.parquet").reset_index(drop=True)
    rna_df = pd.read_parquet(processed_dir / "lung_rna_expression.parquet")
    mut_dmg_df = pd.read_parquet(processed_dir / "lung_mut_damaging.parquet")
    mut_hot_df = pd.read_parquet(processed_dir / "lung_mut_hotspot.parquet")
    reactome_df = pd.read_parquet(processed_dir / "reactome_human_pathways.parquet")

    with (root / "artifacts" / "phase2_baselines" / "models" / "M1_LightGBM.pkl").open("rb") as f:
        lgb_model = pickle.load(f)
    with (root / "artifacts" / "phase4_comparators" / "models" / "M5_DrugCell.pkl").open("rb") as f:
        dc_model = pickle.load(f)
    with (root / "artifacts" / "phase5_reliability" / "models" / "M4_GaussNNEns.pkl").open("rb") as f:
        gauss_bundle = pickle.load(f)
        gauss_model = gauss_bundle["model"]

    # Build deterministic probe set including showcase pairs
    probe_n = min(int(exp_cfg["probe_sample_size"]), len(dev_df))
    showcase_keys = {
        ("ACH-000853", "GDSC2:1563"),
        ("ACH-000729", "GDSC2:1910"),
        ("ACH-000343", "GDSC2:1910"),
    }
    is_showcase = [
        (c, d) in showcase_keys for c, d in zip(dev_df["cell_line_id"], dev_df["drug_id"])
    ]
    showcase_df = dev_df[is_showcase]
    rest_df = dev_df[~pd.Series(is_showcase)].sample(
        n=max(0, probe_n - len(showcase_df)), random_state=seed
    )
    probe_df = pd.concat([showcase_df, rest_df], ignore_index=True)

    top_k_feat = int(exp_cfg["top_k_features"])
    top_k_pw = int(exp_cfg["top_k_pathways"])
    max_pw_size = int(exp_cfg["reactome_max_pathway_size"])
    res_ver = str(exp_cfg["reactome_resource_version"])
    ig_steps = int(exp_cfg["ig_steps"])
    stab_k = int(exp_cfg["stability_top_k"])

    # 1. LightGBM TreeSHAP (predicted response)
    lgb_attr = explain_lightgbm_treeshap(lgb_model, probe_df, rna_df, mut_dmg_df)
    lgb_top_feat = summarize_top_features(lgb_attr, top_k=top_k_feat)
    lgb_pathways = aggregate_attributions_to_reactome(
        lgb_attr,
        reactome_df,
        max_pathway_size=max_pw_size,
        resource_version=res_ver,
        top_k=top_k_pw,
    )

    # 2. GaussNNEns Integrated Gradients — SEPARATE Response vs. Uncertainty explanations
    gnn_resp_attr = explain_gaussnn_integrated_gradients(
        gauss_model, probe_df, rna_df, mut_dmg_df, target="response", n_steps=ig_steps
    )
    gnn_unc_attr = explain_gaussnn_integrated_gradients(
        gauss_model, probe_df, rna_df, mut_dmg_df, target="uncertainty", n_steps=ig_steps
    )
    gnn_resp_top = summarize_top_features(gnn_resp_attr, top_k=top_k_feat)
    gnn_unc_top = summarize_top_features(gnn_unc_attr, top_k=top_k_feat)
    gnn_resp_pw = aggregate_attributions_to_reactome(
        gnn_resp_attr, reactome_df, max_pathway_size=max_pw_size, resource_version=res_ver, top_k=top_k_pw
    )
    gnn_unc_pw = aggregate_attributions_to_reactome(
        gnn_unc_attr, reactome_df, max_pathway_size=max_pw_size, resource_version=res_ver, top_k=top_k_pw
    )

    # 3. DrugCell model-native Reactome VNN subsystem attributions
    dc_pathways = explain_drugcell_subsystems(
        dc_model, probe_df, mut_dmg_df, mut_hot_df=mut_hot_df, n_steps=ig_steps
    )

    # 4. Stability across 5 leave-cell-line-out folds for LightGBM TreeSHAP
    p2_cfg = yaml.safe_load((root / "configs" / "phase2_baselines.yaml").read_text(encoding="utf-8"))
    folds = make_leave_cell_line_out_folds(
        dev_df, cell_col="cell_line_id", n_splits=n_folds, shuffle_groups_seed=seed
    )
    fold_all_maps: list[dict[str, float]] = []
    fold_bio_maps: list[dict[str, float]] = []
    fold_pw_maps: list[dict[str, float]] = []

    for gf in folds:
        tr_df = dev_df.iloc[gf.train_idx].reset_index(drop=True)
        fold_lgb = LightGBMComparator(
            rna_top_k=int(p2_cfg["features"]["rna_top_k"]),
            mut_top_k=int(p2_cfg["features"]["mut_top_k"]),
            morgan_radius=int(p2_cfg["features"]["morgan_radius"]),
            morgan_bits=int(p2_cfg["features"]["morgan_bits"]),
            lgb_params=dict(p2_cfg["models"]["lightgbm"]),
            seed=seed,
        ).fit(tr_df, rna_df, mut_dmg_df)
        f_attr = explain_lightgbm_treeshap(fold_lgb, probe_df, rna_df, mut_dmg_df)
        fold_all_maps.append(importance_dict_from_attribution(f_attr.feature_names, f_attr.attributions))
        fold_bio_maps.append(
            importance_dict_from_attribution(
                f_attr.feature_names, f_attr.attributions, prefix_filter=("RNA::", "MUT::")
            )
        )
        f_pw = aggregate_attributions_to_reactome(
            f_attr, reactome_df, max_pathway_size=max_pw_size, resource_version=res_ver, top_k=0
        )
        fold_pw_maps.append(
            {str(r["pathway_id"]): float(r["mean_gene_abs_attr"]) for _, r in f_pw.iterrows()}
        )

    lgb_all_stab = compute_pairwise_stability(fold_all_maps, top_k=stab_k)
    lgb_bio_stab = compute_pairwise_stability(fold_bio_maps, top_k=stab_k)
    lgb_pw_stab = compute_pairwise_stability(fold_pw_maps, top_k=stab_k)

    # 5. Stability across the 5 independently seeded GaussNNEns members (response vs uncertainty)
    member_resp_maps: list[dict[str, float]] = []
    member_unc_maps: list[dict[str, float]] = []
    for m_idx in range(len(gauss_model.member_states_)):
        mr = explain_gaussnn_integrated_gradients(
            gauss_model,
            probe_df,
            rna_df,
            mut_dmg_df,
            target="response",
            n_steps=ig_steps,
            member_indices=[m_idx],
        )
        mu = explain_gaussnn_integrated_gradients(
            gauss_model,
            probe_df,
            rna_df,
            mut_dmg_df,
            target="uncertainty",
            n_steps=ig_steps,
            member_indices=[m_idx],
        )
        member_resp_maps.append(
            importance_dict_from_attribution(mr.feature_names, mr.attributions, prefix_filter=("RNA::", "MUT::"))
        )
        member_unc_maps.append(
            importance_dict_from_attribution(mu.feature_names, mu.attributions, prefix_filter=("RNA::", "MUT::"))
        )

    gnn_resp_stab = compute_pairwise_stability(member_resp_maps, top_k=stab_k)
    gnn_unc_stab = compute_pairwise_stability(member_unc_maps, top_k=stab_k)

    # Case-study comparison (response vs uncertainty top RNA/Mut features for ACH-000729 + ABT737)
    case_idx = 0
    for idx, row in probe_df.iterrows():
        if row["cell_line_id"] == "ACH-000729" and row["drug_id"] == "GDSC2:1910":
            case_idx = int(idx)
            break
    case_row = probe_df.iloc[case_idx]

    def _top_case_bio(attr_res: Any, row_i: int, k: int = 5) -> list[dict[str, Any]]:
        vec = attr_res.attributions[row_i]
        bio_idxs = [
            i for i, n in enumerate(attr_res.feature_names) if n.startswith(("RNA::", "MUT::"))
        ]
        bio_idxs.sort(key=lambda i: abs(float(vec[i])), reverse=True)
        return [
            {"feature": attr_res.feature_names[i], "attribution": round(float(vec[i]), 6)}
            for i in bio_idxs[:k]
        ]

    case_study = {
        "cell_line_id": str(case_row["cell_line_id"]),
        "drug_id": str(case_row["drug_id"]),
        "drug_name": str(case_row["drug_name"]),
        "true_auc": round(float(case_row["auc"]), 5),
        "response_top_model_associated_genes": _top_case_bio(gnn_resp_attr, case_idx, k=5),
        "uncertainty_top_model_associated_genes": _top_case_bio(gnn_unc_attr, case_idx, k=5),
        "caveat": NON_CAUSAL_NOTE,
    }

    out_dir = root / "artifacts" / "phase6_explainability"
    out_dir.mkdir(parents=True, exist_ok=True)
    lgb_top_feat.to_csv(out_dir / "lightgbm_top_features.csv", index=False)
    lgb_pathways.to_csv(out_dir / "lightgbm_top_pathways.csv", index=False)
    gnn_resp_top.to_csv(out_dir / "gaussnn_response_top_features.csv", index=False)
    gnn_unc_top.to_csv(out_dir / "gaussnn_uncertainty_top_features.csv", index=False)
    gnn_resp_pw.to_csv(out_dir / "gaussnn_response_pathways.csv", index=False)
    gnn_unc_pw.to_csv(out_dir / "gaussnn_uncertainty_pathways.csv", index=False)
    dc_pathways.head(top_k_pw).to_csv(out_dir / "drugcell_native_pathways.csv", index=False)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "probe_sample_count": int(len(probe_df)),
        "reactome_resource_version": res_ver,
        "caveat": NON_CAUSAL_NOTE,
        "stability": {
            "lightgbm_5fold_all_features": lgb_all_stab,
            "lightgbm_5fold_omics_genes": lgb_bio_stab,
            "lightgbm_5fold_reactome_pathways": lgb_pw_stab,
            "gaussnn_5member_response_omics": gnn_resp_stab,
            "gaussnn_5member_uncertainty_omics": gnn_unc_stab,
        },
        "case_study_separate_response_vs_uncertainty": case_study,
        "top_summaries": {
            "lightgbm_top_5_features": lgb_top_feat.head(5).to_dict("records"),
            "lightgbm_top_5_pathways": lgb_pathways.head(5).to_dict("records"),
            "gaussnn_response_top_5_pathways": gnn_resp_pw.head(5).to_dict("records"),
            "gaussnn_uncertainty_top_5_pathways": gnn_unc_pw.head(5).to_dict("records"),
            "drugcell_top_5_native_pathways": dc_pathways.head(5).to_dict("records"),
        },
    }
    (out_dir / "explainability_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    lines = [
        "# SentinelRX Phase 6 Explainability Report",
        "",
        f"> **Non-Causal Caveat:** {NON_CAUSAL_NOTE}",
        "",
        f"- **Probe Pairs Evaluated:** `{len(probe_df)}` | **Pathway Resource:** `{res_ver}`",
        "",
        "## 1. Explanation Stability Across Folds / Ensemble Members",
        "| Model & Scope | Runs | Top-K | Spearman Mean (Min) | Top-K Jaccard Mean (Min) | Tier |",
        "|---|---:|---:|---:|---:|---|",
        f"| `M1_LightGBM` TreeSHAP (All features, 5-fold) | {lgb_all_stab['n_runs']} | {stab_k} | {lgb_all_stab['spearman_mean']} ({lgb_all_stab['spearman_min']}) | {lgb_all_stab['top_k_jaccard_mean']} ({lgb_all_stab['top_k_jaccard_min']}) | {lgb_all_stab['stability_tier']} |",
        f"| `M1_LightGBM` TreeSHAP (RNA+Mut genes, 5-fold) | {lgb_bio_stab['n_runs']} | {stab_k} | {lgb_bio_stab['spearman_mean']} ({lgb_bio_stab['spearman_min']}) | {lgb_bio_stab['top_k_jaccard_mean']} ({lgb_bio_stab['top_k_jaccard_min']}) | {lgb_bio_stab['stability_tier']} |",
        f"| `M1_LightGBM` Reactome Pathways (5-fold) | {lgb_pw_stab['n_runs']} | {stab_k} | {lgb_pw_stab['spearman_mean']} ({lgb_pw_stab['spearman_min']}) | {lgb_pw_stab['top_k_jaccard_mean']} ({lgb_pw_stab['top_k_jaccard_min']}) | {lgb_pw_stab['stability_tier']} |",
        f"| `M4_GaussNNEns` Response IG (RNA+Mut, 5 members) | {gnn_resp_stab['n_runs']} | {stab_k} | {gnn_resp_stab['spearman_mean']} ({gnn_resp_stab['spearman_min']}) | {gnn_resp_stab['top_k_jaccard_mean']} ({gnn_resp_stab['top_k_jaccard_min']}) | {gnn_resp_stab['stability_tier']} |",
        f"| `M4_GaussNNEns` Uncertainty IG (RNA+Mut, 5 members) | {gnn_unc_stab['n_runs']} | {stab_k} | {gnn_unc_stab['spearman_mean']} ({gnn_unc_stab['spearman_min']}) | {gnn_unc_stab['top_k_jaccard_mean']} ({gnn_unc_stab['top_k_jaccard_min']}) | {gnn_unc_stab['stability_tier']} |",
        "",
        "## 2. Top Model-Associated Reactome Pathways (`M1_LightGBM` TreeSHAP)",
        "| Pathway ID | Pathway Name | Mapped Genes | Mean |Attr| | Top Model-Associated Genes |",
        "|---|---|---:|---:|---|",
    ]
    for _, r in lgb_pathways.head(5).iterrows():
        lines.append(
            f"| {r['pathway_id']} | {r['pathway_name']} | {r['n_mapped_genes']} | {r['mean_gene_abs_attr']} | {r['top_associated_genes']} |"
        )
    lines.extend(
        [
            "",
            "## 3. Top Native Reactome Pathways (`M5_DrugCell` VNN)",
            "| Pathway ID | Pathway Name | Mapped Genes | Mean |Attr| |",
            "|---|---|---:|---:|",
        ]
    )
    for _, r in dc_pathways.head(5).iterrows():
        lines.append(
            f"| {r['pathway_id']} | {r['pathway_name']} | {r['n_mapped_genes']} | {r['mean_abs_attribution']} |"
        )
    lines.extend(
        [
            "",
            f"## 4. Separate Response vs. Uncertainty Explanation (`{case_study['cell_line_id']}` + `{case_study['drug_name']}`, true AUC={case_study['true_auc']})",
            "- **Predicted Response IG top model-associated genes:** "
            + ", ".join(f"{x['feature']} ({x['attribution']:+.4f})" for x in case_study["response_top_model_associated_genes"]),
            "- **Predicted Uncertainty IG top model-associated genes:** "
            + ", ".join(f"{x['feature']} ({x['attribution']:+.4f})" for x in case_study["uncertainty_top_model_associated_genes"]),
        ]
    )
    (out_dir / "explainability_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    audit.record(
        actor=actor,
        role=role,
        action="phase6:complete",
        object_id="phase6_explainability_v1",
        object_version="1.0",
        reason="Completed Phase 6 model-appropriate attributions, Reactome aggregation, and stability checks",
        outcome="ALLOWED",
    )
    return report


if __name__ == "__main__":
    run_phase6_explainability(Path(__file__).resolve().parents[3])
    md = Path(__file__).resolve().parents[3] / "artifacts" / "phase6_explainability" / "explainability_report.md"
    print(md.read_text(encoding="utf-8"))
