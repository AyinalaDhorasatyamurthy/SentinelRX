# SentinelRX

A reproducible, multi-modal preclinical oncology drug-response and evidence concordance workbench with **fail-closed data/model security**, **calibrated uncertainty**, **non-causal Reactome explainability**, **interactive RDKit 3D chemistry**, and **TCGA/GDC patient molecular profile validation**.

> **Scope & Non-Clinical Notice**
> SentinelRX is a **preclinical cell-line and translational-gap research prototype**. It does **not** establish individual patient drug efficacy, diagnose disease, recommend treatment, or replace clinical interpretation by a treating oncology team.

---

## Live 57s Workbench Walkthrough (1080p HD)

[![Watch SentinelRX 57s Workbench Demo](docs/assets/sentinelrx_demo_preview.gif)](docs/assets/SentinelRX_Workbench_Showcase_57s.mp4)

- **Watch Full 1080p MP4 (57s):** [docs/assets/SentinelRX_Workbench_Showcase_57s.mp4](docs/assets/SentinelRX_Workbench_Showcase_57s.mp4) (`1920×1080`, 30 fps)
- Covers the redesigned editorial workbench at an unhurried pace: Bespoke **DNA Double-Helix Logo** & full-bleed Hero Shrink-Expand Portal → 3D Chemistry Motion Reel & Interactive **Benchmark Bar Hover Tooltips** → Clickable **Rotatable 3D Drug Compound Popups** (`Tozasertib` conformer drag) → **Crosshair Calibration Hover (`89.6% @ 90%`) & Reactome XAI** → **Patient Profile (Module A)** with styled file dropzones (`HER2 → ERBB2`, tri-state `0.0` vs. `not_measured`) → Slide-Over Drawer & **Drug Concordance on Real TCGA/GDC `.maf`** (`Osimertinib` + bypasses) → **Compound-Swap Blocking & Monumental Footer**.

---

## Core Architecture & Verified Highlights

### 1. Preclinical Research Core (Phases 0–9)
- **Datasets & Quarantine:** Built across **GDSC2** (`26,211` clean pairs · `138` lung cell lines · `216` drugs), **DepMap 26Q3** (`19,218` RNA expression genes · `19,732` damaging mutations), **Reactome** (`157,638` gene–pathway links), and **CTRPv2 External** (`46,089` pairs · `24` unseen external lung cell lines), with `14,693` poisoned/ambiguous rows isolated before splitting.
- **9-Model Leave-Cell-Line-Out Benchmark:** Evaluates `M0_GlobalMean`, `M0_PerDrugMean`, `M1_PerDrugElasticNet`, `M1_LightGBM`, `M2_TGSA`, `M3_GraphDRP`, `M3_UNO`, `M4_GaussNNEns`, and `M5_DrugCell` under strict grouped 5-fold splits:
  - Exposes constant drug-mean memorization (`M0_PerDrugMean` achieves `0.5465` global R² despite `-0.1646` per-drug Pearson).
  - **`M4_GaussNNEns`** achieves `+0.1841` median per-drug Pearson (`130/216` compounds beating baseline), `89.6%` calibrated 90%-interval coverage, and `97.9%` top-10% selective MSE reduction.
  - **`M1_LightGBM`** achieves `0.08873` CV OOF RMSE (`0.10785` on CTRPv2 shared drugs / unseen cells).
  - Dual PCA + Tanimoto OOD gates flag `78.4%` of unseen CTRPv2 drug scaffolds and trigger abstention outside the validated domain.
- **Separated XAI:** Computes **TreeSHAP**, **DrugCell** (`64` Reactome hierarchical subsystems), and **Integrated Gradients** separating **predicted response drivers** from **predictive uncertainty drivers**.

### 2. Prescribed-Drug Evidence Concordance Extension (Modules A–F)
- **Module A (`Patient profile · Module A`):** Local HGNC symbol resolution (`ERBB1 → EGFR`, `HER2 → ERBB2`), verbatim HGVS variant preservation, tri-state distinction (`detected` including numeric `0.0` vs. `confirmed_negative` vs. `not_measured`), and local `.maf`, `.vcf`, `.csv`/`.tsv`, `.txt`, and `.pdf` parsing (verified on real TCGA/GDC WXS `.maf` files).
- **Modules B–F (`Drug concordance`):** Connects offline clinical vs. preclinical biomarker evidence, associative Reactome target and bypass pathways, read-only experimental GDSC2/CTRPv2 + `M4_GaussNNEns` context, supporting vs. conflicting vs. missing evidence analysis, and persisted 11-section JSON/Markdown reports.

### 3. Security Shield & Relational Governance
- **Cryptographic Integrity & InChIKey Locks:** Verifies SHA-256 dataset/model manifests (`16` raw + `8` processed files), canonicalizes SMILES with **RDKit** (plus interactive `ETKDGv3` 3D conformers), rejects structure spoofing (`MISMATCH_STRUCTURE`), and logs every event to a tamper-evident hash-chained audit trail (`artifacts/audit/audit_log.jsonl`).
- **Storage:** Thread-safe SQLAlchemy repository (`cell_line_catalog`, `compound_catalog`, `passport_records`, `concordance_runs`) supporting **SQLite** (default: `data/app_db/sentinelrx.db`) and **PostgreSQL 18** (`SENTINELRX_DATABASE_URL`).

---

## Quick Start

```powershell
Set-Location "D:\sentinelrx"

# Run the full automated verification suite (44 tests)
.\.venv\Scripts\python.exe -m pytest -v

# Launch the web workbench (SQLite default)
$env:SENTINELRX_LOCAL_DEV = "1"
.\.venv\Scripts\uvicorn.exe sentinelrx.api.app:app --host 127.0.0.1 --port 8000
```

To bind **PostgreSQL** instead of SQLite, set `$env:SENTINELRX_DATABASE_URL = "postgresql+psycopg://postgres:<encoded_password>@127.0.0.1:5432/sentinelrx"` before starting Uvicorn.

---

## Further Documentation
- [docs/PROJECT_SPECIFICATION.md](docs/PROJECT_SPECIFICATION.md)
- [docs/research_protocol.md](docs/research_protocol.md)
- [docs/PROGRESS_AND_METRICS_GUIDE.md](docs/PROGRESS_AND_METRICS_GUIDE.md)
- [docs/threat_model.md](docs/threat_model.md)
- [docs/data_card.md](docs/data_card.md) · [docs/model_card.md](docs/model_card.md)

## Patient Reports
- https://civicdb.org/molecular-profiles/home
- https://www.cbioportal.org/
- https://portal.gdc.cancer.gov/analysis_page?app=Downloads

