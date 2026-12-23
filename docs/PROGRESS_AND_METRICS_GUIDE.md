# SentinelRX: Complete Progress, Data/Parameter Decisions, Real-Time Scenarios & Roadmap Guide

> **Scope Notice:** SentinelRX is a **preclinical cancer cell-line research framework** (`AUC` viability `[0, 1]`). Every number, file, and scenario below is observed directly from SentinelRX runs on the **Lung pilot cohort** (`2026-12-20`). It is not a clinical decision-support tool.

---

## 1. Completion Percentage & Remaining Roadmap

Out of the **11 roadmap phases (Phases 0–10)** in the SentinelRX specification:
- **Completed:** **6 / 11 phases (`~55%` by phase count)** — **Phases 0, 1, 2, 3, 4, and 5**.
- **Model Training Milestone:** **100% of all 9 planned models (`M0`–`M5`) are already built, trained, and benchmarked** under identical leave-cell-line-out splits and untouched external CTRPv2 validation (`17 / 17` `pytest` tests passing).
- **Remaining:** **5 / 11 phases (`~45%` by phase count)** — Phases 6–10 require **no heavy GPU retraining** (only inference, explainability, passport packaging, API/UI, security acceptance tests, and release verification):

| Phase | Status | What It Covers | Remaining Effort Estimate |
|---|---|---|---|
| **0. Protocol / Feasibility** | **Done** | Audited GDSC2, DepMap 26Q3, CTRPv2, Reactome; locked Lung pilot & `AUC` endpoint | — |
| **1. Secure Ingestion** | **Done** | SHA-256 manifests, schema checks, RDKit SMILES/InChIKey checks, `14,693`-row quarantine, RBAC, hash-chained audit log | — |
| **2. Baselines (`M0` & `M1`)** | **Done** | 5-fold `GroupKFold` CV, `GlobalMean`, `PerDrugMean`, `PerDrugElasticNet`, `LightGBM` | — |
| **3. Primary Deep Model (`M2`)** | **Done** | PyTorch CUDA (`RTX 3050`), molecular + Reactome gene graphs, `TGSA` | — |
| **4. Comparators (`M3` & `M5`)** | **Done** | `UNO`, `GraphDRP`, `DrugCell` (mutation-only Reactome VNN) | — |
| **5. Reliability (`M4`)** | **Done** | 5-member `GaussNNEns`, aleatoric/epistemic decomposition, calibration, AUURC/`MSE@k`, PCA+Tanimoto OOD checks | — |
| **6. Explainability** | **Next** | `SHAP` (`LightGBM`), `Integrated Gradients` (`UNO`/`GaussNNEns`), `DrugCell` pathway activations, Reactome aggregation & seed/fold stability | Lightweight (uses saved models) |
| **7. Prediction Evidence Passport (PEP)** | Pending | Structured JSON + human-readable passport + OOD/security abstention gate | Lightweight |
| **8. Application** | Pending | `FastAPI` service + `Streamlit` research dashboard + export + API/UI tests | Moderate (software/UI) |
| **9. Security Hardening** | Pending | Full live attack-defense tests (tampering, RBAC, rollback) + residual risk report | Lightweight |
| **10. Research Release** | Pending | Reproducibility verification, final docs/cards, Definition-of-Done check | Lightweight |

*Estimated remaining time:* Typically **2–4 focused sessions** (or ~2–4 hours of engineering + fast verification runs), since the slow GPU model-training phases are already finished.

---

## 2. What We Have Done Until Now (Phases 0 → 5)

1. **Phase 0 (Protocol & Feasibility):** Audited `GDSC2` (`rel 8.4`), `DepMap Public 26Q3`, `CTRPv2` (`csa_data.zip`), and `Reactome` across Breast, Lung, and Colorectal. Picked **Lung** because it gives **168 GDSC2 cell lines** and **24–27 unseen CTRPv2 cell lines** (vs. only 4 unseen in Breast). Locked **AUC** as the sole target (`r = 0.8789` alignment with CSA `GDSCv2`) and kept `LN_IC50` separate.
2. **Phase 1 (Security Shield & Harmonization):** Hashed all `16` raw files (`raw_manifest.json`), enforced RDKit SMILES/InChIKey verification, isolated **`14,693`** bad/incomplete/unverified rows into `data/quarantine/`, and produced **`26,211`** clean GDSC2 Lung pairs (`138` cells, `216` drugs) + **`46,089`** clean external CTRPv2 Lung pairs (`118` cells, `24` unseen, `53` shared drugs) with RBAC and a hash-chained `audit_log.jsonl`.
3. **Phase 2 (Baselines `M0` & `M1`):** Built 5-fold **leave-cell-line-out (`GroupKFold`)** splits and training-only omics feature selection. Showed `M0_PerDrugMean` already achieves `R² = 0.5465` solely from drug averages (`per-drug Pearson = -0.1646`), while **`M1_LightGBM`** reaches `OOF RMSE = 0.08873` (`R² = 0.58601`, `per-drug Pearson = +0.14044`, `112/216` beating baseline).
4. **Phase 3 (`M2_TGSA`):** Installed PyTorch `2.6.0+cu124` for your RTX 3050, built molecular & Reactome gene co-pathway graphs, and ran `TGSA` with inductive training-bank similarity augmentation (`OOF RMSE = 0.10297`, `per-drug Pearson = +0.06776`, `369.6s`). Proved honestly that `TGSA` loses to `LightGBM` on this `138`-cell single-lineage cohort.
5. **Phase 4 (`M3_UNO`, `M3_GraphDRP`, `M5_DrugCell`):** Benchmarked neural comparators under identical splits. **`M3_UNO`** (`OOF RMSE = 0.09078`, `per-drug Pearson = +0.13815`) was the strongest single neural model; **`M5_DrugCell`** (`370` mutated genes mapped across `64` Reactome pathways, **no RNA**) scored `0.09710` (`per-drug Pearson = +0.02600`), proving mutation-only inputs lose biological sensitivity compared to RNA+mutation models.
6. **Phase 5 (`M4_GaussNNEns`, Calibration & OOD):** Trained a 5-member Gaussian ensemble sequentially on CUDA (`OOF RMSE = 0.09018`, **best per-drug median Pearson `+0.18407`** and **`130/216` drugs beating `M0_PerDrugMean`**), calibrated `90%` prediction intervals (`89.6%` observed in-domain coverage), achieved `0.687` uncertainty–error Spearman, and built a training-only PCA+Tanimoto OOD detector (`0.9973` AUROC on `+3 SD` RNA shifts; flagged `78.4%` of unseen CTRPv2 drug pairs).

---

## 3. Which Data & Parameters Were Taken Into Consideration — And Why

| Component | Source & Exact Data Taken | Key Parameters & Why Chosen |
|---|---|---|
| **Target Response (`AUC`)** | `GDSC2_fitted_dose_response_24Jul22.csv` (`AUC`) & `CTRPv2` (`auc`) | `AUC` in `[0, 1]` (lower = sensitive). `100%` non-null and scale-compatible across GDSC2 and CTRPv2. `LN_IC50` excluded from target mixing. |
| **RNA Expression** | `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` (`IsDefaultEntryForModel == True`, `float32`) | Top `512` highest-variance protein-coding genes fitted **only on training cell lines** per fold + `StandardScaler`. Prevents test leakage and fits `15.4 GB` RAM cleanly. |
| **DNA Mutations** | `OmicsSomaticMutationsMatrixDamaging.csv` (`> 0` binarized) + `Hotspot` (for `DrugCell`) | Top `128` most frequently mutated damaging genes in training + `log1p` mutation burden (`129` features). Captures genetic loss-of-function while avoiding `19,732`-column overfitting. |
| **Drug Chemistry** | Verified `canonical_smiles` & `InChIKey` from `PortalCompounds.csv` + `CSA drug_info.tsv` | **Morgan FP (`radius=2`, `512` bits)** for `LightGBM`, `UNO`, `DrugCell`, `GaussNNEns`, and OOD Tanimoto; **31-dim atom graphs** for `TGSA` & `GraphDRP`. Unverified SMILES (`9,146` rows) quarantined. |
| **Pathways** | `NCBI2Reactome_All_Levels.txt` (`Homo sapiens`, `<= 250–300` genes/pathway) | Gene co-pathway graph for `TGSA` (`256` genes) and `64`-pathway sparse VNN mask (`370` genes, `1,163` edges) for `DrugCell`. Broad root pathways excluded so edges stay biologically specific. |
| **Splits & Early Stopping** | `GroupKFold(n_splits=5, seed=42)` on `cell_line_id` + `15%` inner group split | Guarantees unseen cell lines in validation AND prevents early stopping from peeking at outer validation folds. |
| **Uncertainty & OOD** | `GaussNNEns` (`5` members, `GNLL` loss, `inner_val` `q90` scale) + `PCA(32)` & `Tanimoto >= 0.35` | `5` members fit sequentially in `< 600 MB` VRAM on `RTX 3050`. Inner-val scaling calibrates intervals; separate PCA + Tanimoto OOD detector catches novel scaffolds (`78.4%` in CTRPv2) that ensemble variance alone missed. |

---

## 4. Complete Observed Results (All 9 Models, Phases 2–5)

| Model | CV OOF RMSE | CV OOF R² | CV Per-Drug Median Pearson | Drugs Beating `M0_PerDrugMean` | Ext Shared-Drug Unseen-Cell RMSE (R² / Pearson) | Ext All-CTRPv2 RMSE (R²) | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_GlobalMean` | `0.13798` | `-0.0011` | `-0.0610` | baseline | `0.13013` (`-0.0887` / `None`) | `0.13615` (`-0.0243`) | `0.002` |
| `M0_PerDrugMean` | `0.09287` | `0.5465` | `-0.1646` | baseline | `0.11250` (`0.1863` / `0.6132`) | `0.13363` (`0.0132`) | `0.019` |
| `M1_PerDrugElasticNet` | `0.08921` | `0.5815` | `-0.1096` | `88 / 216` | `0.10900` (`0.2362` / `0.6337`) | `0.13337` (`0.0170`) | `3.587` |
| **`M1_LightGBM`** | **`0.08873`** | **`0.5860`** | `+0.1404` | `112 / 216` | **`0.10781`** (`0.2527` / `0.6339`) | `0.14104` (`-0.0993`) | `65.965` |
| `M2_TGSA` | `0.10297` | `0.4424` | `+0.0678` | `22 / 216` | `0.12491` (`-0.0031` / `0.5314`) | `0.15323` (`-0.2975`) | `369.559` |
| `M3_UNO` | `0.09078` | `0.5667` | `+0.1382` | `86 / 216` | `0.10952` (`0.2289` / `0.6263`) | `0.14224` (`-0.1182`) | `121.523` |
| `M3_GraphDRP` | `0.09876` | `0.4871` | `+0.0982` | `39 / 216` | `0.11986` (`0.0763` / `0.5942`) | `0.15240` (`-0.2836`) | `251.430` |
| `M5_DrugCell` *(Mut only)* | `0.09710` | `0.5042` | `+0.0260` | `23 / 216` | `0.11554` (`0.1418` / `0.5933`) | `0.14531` (`-0.1669`) | `86.426` |
| **`M4_GaussNNEns` (5x)** | `0.09018` | `0.5724` | **`+0.1841`** | **`130 / 216`** | `0.10968` (`0.2266` / **`0.6401`**) | **`0.14068`** (`-0.0937`) | `640.706` |

---

## 5. Real-Time Scenario Walkthrough (Observed Phase 2–5 Predictions)

Imagine a researcher queries SentinelRX on unseen Lung cell lines with **validated** compounds vs. an **unseen** compound:

### Case A — High-Confidence In-Domain Prediction (`ACH-000853` + `EPZ5676`)
- **Ground truth in GDSC2 (`GDSC2:1563`):** `AUC = 0.98761` (strongly resistant).
- **`M4_GaussNNEns` prediction:** **`0.98408`** (error = `0.0035`!).
- **Uncertainty & Domain Fit:** `aleatoric_std = 0.00871`, `epistemic_std = 0.00091`, `calibrated_std = 0.00758` → **90% Prediction Interval = `[0.9716, 0.9965]`**; `is_ood = False`.
- **Takeaway:** Both the cell line and drug are well-supported in-domain, all 5 ensemble members agree (`epistemic_std < 0.001`), and the true value lands squarely inside a tight `±0.012` interval.

### Case B — High-Uncertainty Sensitive Outlier (`ACH-000729` + `ABT737`)
- **Ground truth in GDSC2 (`GDSC2:1910`):** `AUC = 0.21036` (very sensitive!).
- **Model predictions:**
  - `M0_PerDrugMean` = `0.78868` *(completely misses sensitivity)*
  - `M5_DrugCell` *(mutation-only)* = `0.83106` *(misses it without RNA)*
  - `M3_UNO` = `0.55811`, `M1_LightGBM` = `0.62707`, `M4_GaussNNEns` = `0.74727`
- **Why Phase 5 Uncertainty Saves You:** On this hard case, `M4_GaussNNEns` outputs **`aleatoric_std = 0.21667`**, **`epistemic_std = 0.03446`** (~38× higher epistemic disagreement than Case A!), and a **90% interval `[0.4515, 1.0430]`** (`±0.296` half-width). Even before knowing the lab result, SentinelRX warns the user that this prediction carries high uncertainty (`calibrated_std = 0.1798`).
  - Across all `26,211` pairs, keeping the most confident `10%` by uncertainty (`MSE@10% = 0.000174` vs `MSE@100% = 0.008132`) drops MSE by **`97.9%`** (`uncertainty–error Spearman = 0.687`).

### Case C — External Cross-Platform Transfer & OOD Detection (`CTRPv2`)
- **Shared drug on unseen cell line (`ACH-000695` + `Cediranib`, `AUC = 0.7286`):** `M1_LightGBM` (`RMSE = 0.10781`, `R² = 0.2527`) and `M4_GaussNNEns` (`RMSE = 0.10968`, `Pearson = 0.6401`) beat `M0_PerDrugMean` (`0.11250`), and `DomainFitDetector` flags only `2.7%` of shared drugs as OOD.
- **Unseen chemical scaffold in CTRPv2 (`All CTRPv2`):** All models get negative `R²` (`-0.094` to `-0.298`) and `90%` coverage drops from `89.6%` → `58.8%`. Crucially, `M4_GaussNNEns` epistemic std alone barely changed (`0.0169` → `0.0167`), **but `DomainFitDetector` flagged `78.4%` of unseen CTRPv2 drug pairs via Tanimoto similarity `< 0.35`**—which will directly trigger **abstention** in Phase 7's Prediction Evidence Passport (PEP)!
