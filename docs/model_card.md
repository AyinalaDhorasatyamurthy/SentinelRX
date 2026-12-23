# SentinelRX Model Card (Observed Results — Updated 2026-12-18)

> All reported metrics are observed directly on SentinelRX's Lung pilot cohort (`26,211` GDSC2 pairs, `138` cell lines, `216` drugs) and untouched external CTRPv2 Lung cohort (`46,089` pairs, `118` cell lines, `24` unseen cell lines). Never copy published paper metrics as SentinelRX results.

## Intended Use & Limitations
- **Intended use:** Preclinical research on *in-vitro* cancer cell-line drug response (`AUC` viability `[0, 1]`).
- **Out of scope:** Patient treatment recommendations, clinical diagnosis, causal biological claims, or uncalibrated clinical decisions.

## Staged Portfolio Status (Phases 2–4)
| Stage | Model | Input Contract | Status | CV OOF RMSE (R² / Pearson) | CV Per-Drug Median Pearson (Beating M0_PerDrugMean) | Ext CTRPv2 Shared-Drug Unseen-Cell RMSE (R²) | Ext All-CTRPv2 RMSE (R²) | Fit Time (s) |
|---|---|---|---|---|---|---|---|---|
| M0 | `GlobalMeanBaseline` | Target mean only | **Completed** | `0.13798` (`-0.0011` / `-0.0435`) | `-0.0610` (baseline) | `0.13013` (`-0.0887`) | `0.13615` (`-0.0243`) | `0.002` |
| M0 | `PerDrugMeanBaseline` | Drug InChIKey mean only | **Completed** | `0.09287` (`0.5465` / `0.7393`) | `-0.1646` (baseline) | `0.11250` (`0.1863`) | `0.13363` (`0.0132`) | `0.019` |
| M1 | `PerDrugElasticNetModel` | RNA (top-256) + DamagingMut (top-64+burden) | **Completed** | `0.08921` (`0.5815` / `0.7626`) | `-0.1096` (`88/216` drugs) | `0.10900` (`0.2362`) | `0.13337` (`0.0170`) | `3.587` |
| M1 | `LightGBMComparator` | RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512) | **Completed (Current Leader)** | **`0.08873`** (**`0.5860`** / **`0.7656`**) | **`+0.1404`** (**`112/216`** drugs) | **`0.10781`** (**`0.2527`**) | `0.14104` (**`-0.0993`**) | `65.965` |
| M2 | `TGSAComparator` (CUDA) | Reactome Gene Graph (top-256 RNA+Mut) + MolGraph + SA Bank | **Completed** | `0.10297` (`0.4424` / `0.6833`) | `+0.0678` (`22/216` drugs) | `0.12491` (`-0.0031`) | `0.15323` (`-0.2975`) | `369.559` |
| M3 | `UNOComparator` (CUDA) | RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512) | **Completed (Top Neural)** | `0.09078` (`0.5667` / `0.7539`) | `+0.1382` (`86/216` drugs) | `0.10952` (`0.2289`) | `0.14224` (`-0.1182`) | `121.523` |
| M3 | `GraphDRPComparator` (CUDA) | RNA (top-512) + DamagingMut (top-128+burden) + MolGraph (31-dim) | **Completed** | `0.09876` (`0.4871` / `0.7050`) | `+0.0982` (`39/216` drugs) | `0.11986` (`0.0763`) | `0.15240` (`-0.2836`) | `251.430` |
| M5 | `DrugCellComparator` (CUDA) | **Binary Somatic Mutation ONLY** (Damaging+Hotspot, **NO RNA**) + MorganFP (512) + Reactome VNN | **Completed** | `0.09710` (`0.5042` / `0.7114`) | `+0.0260` (`23/216` drugs) | `0.11554` (`0.1418`) | `0.14531` (`-0.1669`) | `86.426` |
| M4 | `GaussNNEnsModel` (5 members, CUDA) | RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512) | **Completed (Top Per-Drug & Uncertainty)** | `0.09018` (`0.5724` / `0.7571`) | **`+0.1841`** (**`130/216`** drugs) | `0.10968` (`0.2266`) | `0.14068` (`-0.0937`) | `640.706` |

## Key Phase 4–5 Findings & Documented Input Differences
1. **Model selection update (Section 5.3):** **`M1_LightGBM`** holds the lowest global OOF RMSE (`0.08873`, `R² = 0.58601`) and best external CTRPv2 shared-drug unseen-cell RMSE (`0.10781`, `R² = 0.25270`), while **`M4_GaussNNEns` (5 members)** achieves the highest per-drug median Pearson (`+0.18407`), most drugs beating `M0_PerDrugMean` (`130/216`), and calibrated aleatoric + epistemic uncertainty.
2. **Strongest single neural comparator:** **`M3_UNO`** closely trails `LightGBM` (`OOF RMSE = 0.09078`, `per-drug Pearson = +0.13815`, `Ext shared-drug unseen-cell R² = 0.22885`) and decisively outperforms graph-based `GraphDRP` (`0.09876`) and `TGSA` (`0.10297`) on this single-lineage `138`-cell-line cohort.
3. **DrugCell input-contract finding (Section 3.4 & 3.6):** Evaluated strictly under its mutation-only + Morgan fingerprint + Reactome Visible Neural Network contract (no RNA expression), `M5_DrugCell` reaches `OOF RMSE = 0.09710` (`per-drug Pearson = +0.02600`), confirming that dropping RNA expression weakens single-lineage biological discrimination relative to RNA-enabled `LightGBM` (`+0.14044`), `UNO` (`+0.13815`), and `GaussNNEns` (`+0.18407`), while preserving pathway-level Reactome subsystem structure.
4. **Uncertainty & OOD separation (Phase 5):**
   - In-distribution calibrated 90% interval coverage is **`89.6%`** (`width = 0.19697`, `RMSCE = 0.02665`), uncertainty–error Spearman is **`0.6870`**, and `MSE@10%` drops `97.9%` (`0.000174` vs `0.008132`, `AUURC = 0.001903`).
   - On external CTRPv2, calibrated coverage drops to `63.3%` (shared drugs) and `58.8%` (all CTRPv2), and **ensemble epistemic std alone does not flag unseen scaffolds** (`0.0169` vs `0.0167`). Pairing with `DomainFitDetector` flags **`78.4%`** of CTRPv2 unseen-drug pairs (vs. `2.7%` on shared drugs) and achieves **`0.9973` AUROC** on controlled `+3 SD` RNA expression shifts (with `0.0%` in-distribution false-alarm rate).
5. **Honest cross-dataset limitation:** All multi-drug models yield negative `R²` (`-0.094` to `-0.298`) across `all_ctrpv2` (`46,089` pairs including unseen drug scaffolds), confirming why OOD-gated abstention (Phase 7 PEP) is mandatory.
