# SentinelRX Research Protocol (Locked Phase 0 Decisions — 2026-12-13)

> **Boundary:** Preclinical cancer cell-line research only. Not a clinical decision-support system.

## 1. Locked Phase 0 Decisions (Section 14)
1. **Primary Endpoint & Release:**
   - **Source:** GDSC2 Release 8.4 (`GDSC2_fitted_dose_response_24Jul22.csv`).
   - **Endpoint:** Dose-response **AUC** (viability scale `[0, 1]`, lower = higher sensitivity, 100% non-null).
   - **Separation Rule:** `LN_IC50` is stored strictly separately and never mixed with `AUC` in one target column or pooled metric.
2. **Pilot Cancer Type:**
   - **Selected:** **Lung** (`OncotreeLineage == "Lung"`).
   - **Justification (feasibility-driven, not biological ranking):** 168 GDSC2 cell lines (40,904 pairs), 82.7% RNA coverage, 97.6% damaging-mutation coverage, and **27 unseen** external CTRPv2 cell lines (vs. 4 in Breast and 8 in Colorectal). Breast and Colorectal remain queued for post-pilot expansion.
3. **External Validation Dataset:**
   - **Selected:** **CTRPv2** from Partin et al. (2026) Cross-Study Benchmark (`csa_data.zip` → `y_data/response.tsv`).
   - **Overlap & Stricter Evaluation:** 121 Lung cell lines (94 shared with GDSC2, **27 unseen**), 69 shared compounds by canonical SMILES. External reporting must break out **unseen-cell-line** performance separately from overlapping cell lines. Untouched during tuning/calibration/model selection.
4. **Omics Releases, ID Mapping & Missingness Policy:**
   - **RNA Expression:** DepMap Public 26Q3 `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` (`log2(TPM + 1)`, Salmon v1.10.0 / Gencode v38), filtered to `IsDefaultEntryForModel == True`.
   - **DNA Mutations:** DepMap Public 26Q3 `OmicsSomaticMutationsMatrixDamaging.csv` and `OmicsSomaticMutationsMatrixHotspot.csv` (Mutect2 / hg38), filtered to `IsDefaultEntryForModel == True`.
   - **ID Bridge:** `Model.csv` (`SangerModelID` → `COSMICID` → `StrippedCellLineName` fallback) mapped to `ModelID` (`ACH-...`).
   - **Missingness Policy:** Require complete RNA and mutation profiles for multi-modal modeling (`intersect` cohort) and explicitly track excluded cell lines; never silently replace missing RNA/mutation vectors with zeros.
   - **Compound Identity Policy:** Canonicalize SMILES with RDKit (strip/flag invalid SMILES; retain canonical parent/salt policy explicitly documented per dataset); compounds without verified canonical SMILES are quarantined/excluded from chemical-structure models.
5. **Hardware & Reproducibility Budget:**
   - **Hardware:** AMD Ryzen 7 4800H, 15.42 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM).
   - **Budget:** `float32` tensors, batch sizes 32–128, sequential training for ensembles.
6. **Uncertainty Ensemble Budget:**
   - **Initial `GaussNNEns` size:** 5 ensemble members trained sequentially (scale only if compute and calibration justify).

## 2. Splits & Leakage Prevention
- **Primary internal split:** Grouped / leave-cell-line-out (`GroupKFold` / grouped holdout on `cell_line_id`).
- **Random pair split:** Secondary only and explicitly labelled.
- **Training-only transforms:** Fit imputation, scaling, feature selection, and uncertainty calibration strictly on training folds.

## 3. Evaluation & Final Selection Rules
- Metrics: RMSE, MAE, R², Pearson, Spearman (global + **per-drug** median/IQR/distribution), improvement over per-drug mean baseline, uncertainty calibration/coverage/AUURC, OOD false-alarm/detection rates, seed/fold stability, compute cost.
- Selected model must beat the per-drug mean baseline, behave acceptably per drug, reproduce across runs, and be evaluated honestly on the untouched external CTRPv2 set.
