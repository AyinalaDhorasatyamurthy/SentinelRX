# SentinelRX Data Card (Phase 0 Audit — Verified 2026-12-10)

> Generated from observed raw files in `data/raw/` without altering raw source files.

## Verified Sources
| Source | Role | File(s) | Release / Version | Key Observed Counts |
|---|---|---|---|---|
| GDSC2 (`ftp.sanger.ac.uk`) | Primary development drug response | `gdsc/GDSC2_fitted_dose_response_24Jul22.csv`, `Cell_Lines_Details.xlsx`, `screened_compounds_rel_8.4.csv` | Release 8.4 (24 Jul 2022) | 242,036 pairs; 969 Sanger models (968 mapped to DepMap `ModelID`); 295 `DRUG_ID`s (286 names); 100% AUC & `LN_IC50` non-null |
| DepMap / CCLE (`depmap.org`) | Cell-line metadata, RNA expression, somatic mutations, compound SMILES | `depmap/Model.csv`, `OmicsProfiles.csv`, `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, `OmicsSomaticMutationsMatrixDamaging.csv`, `OmicsSomaticMutationsMatrixHotspot.csv`, `OmicsSomaticMutations.csv`, `PortalCompounds.csv`, `Gene.csv` | DepMap Public 26Q3 (09/26) | 2,130 default RNA models (19,224 cols); 2,395 default damaging/hotspot mutation models |
| Cross-Study Benchmark (`zenodo.org/records/15258883`) | Independent external validation (`CTRPv2`) & drug SMILES lookup | `external/csa_data.zip` (`y_data/response.tsv`, `x_data/drug_info.tsv`, `x_data/drug_SMILES.tsv`) | Partin et al. (2026) CSA Benchmark | 587,709 total rows (`CTRPv2`: 286,665; `GDSCv1`: 171,940; `GDSCv2`: 114,644; `CCLE`: 9,519; `gCSI`: 4,941) |
| Reactome (`reactome.org`) | Gene-to-pathway interpretation context | `reactome/NCBI2Reactome_All_Levels.txt`, `ReactomePathways.txt` | Current release (downloaded 2026-12-10) | 157,638 *Homo sapiens* annotations; 11,492 unique NCBI genes; 2,863 pathways |

## Endpoint Alignment Check (Sanger GDSC2 vs. CSA GDSCv2)
- Overlapping `(ModelID, canonical_SMILES)` pairs: **51,859**
- Pearson correlation (`AUC` vs. `csa_auc`): **0.8789**
- Mean absolute difference: **0.0548**
- **Decision:** Primary endpoint is **dose-response AUC** (lower = higher sensitivity, bounded `[0, 1]`). `LN_IC50` is kept strictly separate.

## Pilot Cancer-Type Audit (GDSC2 + DepMap 26Q3 vs. CTRPv2)
| Cancer (`OncotreeLineage`) | GDSC2 Cell Lines | GDSC2 Pairs | GDSC2 Drugs (with SMILES) | AUC / IC50 % | RNA % | Mut % | CTRPv2 Cell Lines (Unseen) | CTRPv2 Pairs | Shared Drugs (Canonical SMILES) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Breast** (`Breast`) | 52 | 13,388 | 286 (207) | 100% / 100% | 90.4% | 100.0% | 37 (4 unseen) | 14,315 | 69 |
| **Lung** (`Lung`) | 168 | 40,904 | 286 (207) | 100% / 100% | 82.7% | 97.6% | 121 (27 unseen) | 47,357 | 69 |
| **Colorectal** (`Bowel`) | 49 | 13,252 | 286 (207) | 100% / 100% | 87.8% | 98.0% | 42 (8 unseen) | 15,750 | 69 |

## Notes for Phase 1
- 216 / 295 GDSC2 `DRUG_ID`s matched canonical SMILES directly via `PortalCompounds.csv` + `CSA drug_info.tsv`; the remaining 79 compounds require PubChem cross-check / synonym mapping or explicit quarantine/exclusion during Phase 1.
- Because CTRPv2 shares many cell lines with GDSC2 across all 3 lineages (33/37 in Breast, 94/121 in Lung, 34/42 in Colorectal), external validation must separately report **unseen-cell-line** vs. **overlapping-cell-line** performance (Section 5.1).
