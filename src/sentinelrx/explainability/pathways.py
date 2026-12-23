"""Aggregate gene-level model attributions to curated Reactome pathways."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sentinelrx.explainability.attributions import NON_CAUSAL_NOTE, AttributionResult
from sentinelrx.features.graphs import parse_entrez_id


def aggregate_attributions_to_reactome(
    result: AttributionResult,
    reactome_df: pd.DataFrame,
    *,
    max_pathway_size: int = 250,
    min_mapped_genes: int = 2,
    resource_version: str = "Reactome_current_2026-12-10",
    top_k: int = 15,
) -> pd.DataFrame:
    """Aggregate gene-level RNA/mutation attributions to Reactome pathways.

    Uses documented NCBI Entrez Gene IDs and pathway IDs; results indicate
    statistical model association only, never causal biological mechanism.
    """
    mean_abs = np.abs(result.attributions).mean(axis=0)
    mean_signed = result.attributions.mean(axis=0)

    # Collapse RNA:: and MUT:: entries for the same Entrez gene by summing |attr|
    gene_abs: dict[int, float] = {}
    gene_signed: dict[int, float] = {}
    gene_label: dict[int, str] = {}
    for idx, fname in enumerate(result.feature_names):
        if not (fname.startswith("RNA::") or fname.startswith("MUT::")):
            continue
        raw_gene = fname.split("::", 1)[1]
        eid = parse_entrez_id(raw_gene)
        if eid is None:
            continue
        gene_abs[eid] = gene_abs.get(eid, 0.0) + float(mean_abs[idx])
        gene_signed[eid] = gene_signed.get(eid, 0.0) + float(mean_signed[idx])
        gene_label.setdefault(eid, raw_gene.split(" (", 1)[0])

    if not gene_abs or reactome_df.empty:
        return pd.DataFrame()

    r_work = reactome_df.copy()
    r_work["_eid"] = pd.to_numeric(r_work["ncbi_gene_id"], errors="coerce")
    r_work = r_work.dropna(subset=["_eid"])
    r_work["_eid"] = r_work["_eid"].astype(int)

    pathway_sizes = r_work.groupby("pathway_id")["_eid"].nunique()
    valid_pids = set(pathway_sizes[pathway_sizes <= max_pathway_size].index)
    sub = r_work[
        r_work["pathway_id"].isin(valid_pids) & r_work["_eid"].isin(set(gene_abs))
    ][["_eid", "pathway_id", "pathway_name"]].drop_duplicates()

    if sub.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (pid, pname), grp in sub.groupby(["pathway_id", "pathway_name"]):
        eids = sorted({int(e) for e in grp["_eid"]})
        if len(eids) < min_mapped_genes:
            continue
        abs_scores = [gene_abs[e] for e in eids]
        sig_scores = [gene_signed[e] for e in eids]
        top_eids = sorted(eids, key=lambda e: gene_abs[e], reverse=True)[:5]
        top_genes = ", ".join(gene_label[e] for e in top_eids)

        rows.append(
            {
                "pathway_id": str(pid),
                "pathway_name": str(pname),
                "n_mapped_genes": len(eids),
                "mean_gene_abs_attr": round(float(np.mean(abs_scores)), 6),
                "sum_gene_abs_attr": round(float(np.sum(abs_scores)), 6),
                "mean_gene_signed_attr": round(float(np.mean(sig_scores)), 6),
                "top_associated_genes": top_genes,
                "explained_target": result.explained_target,
                "resource_version": resource_version,
                "caveat": NON_CAUSAL_NOTE,
            }
        )

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("mean_gene_abs_attr", ascending=False).reset_index(drop=True)
    return out.head(top_k) if top_k > 0 else out
