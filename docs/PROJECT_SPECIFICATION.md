# SentinelRX Project Specification (v1.0 — 8 December 2026)

> **Positioning:** Reproducible, multi-modal research framework for predicting anticancer drug response in cancer cell lines, validating generalization across independent datasets, explaining model-associated molecular signals, quantifying uncertainty, and protecting the integrity of compounds, data, and model artifacts.
> **Boundary:** Preclinical cell-line scope only. Not a clinical decision-support system.

## Core Pillars
- **Predict:** Continuous *in-vitro* response estimate for a cancer cell-line × anticancer-drug pair.
- **Validate:** Per-drug performance, leakage-safe grouped (leave-cell-line-out) testing, and independent external dataset generalization.
- **Explain:** Model-associated genes, features, and pathway context with stability checks (explicitly non-causal).
- **Quantify Uncertainty:** Separate aleatoric and epistemic uncertainty, calibration, and OOD / domain-fit checks with abstention.
- **Protect (Security Shield):** Compound identity verification, raw-data immutability & hashing, poisoning screening/quarantine, model integrity verification, RBAC, and tamper-evident auditability.

## Staged Model Portfolio
- **M0:** Global mean & per-drug mean sanity baselines (mandatory)
- **M1:** Per-drug Elastic Net & LightGBM
- **M2:** TGSA (primary advanced multi-drug DL candidate)
- **M3:** UNO & GraphDRP (benchmark comparators)
- **M4:** GaussNNEns-style uncertainty ensemble + calibration + OOD detection
- **M5:** DrugCell comparator/design study (mutation + Morgan fingerprints + biological hierarchy)

## Implementation Roadmap (Phases 0–10)
0. Protocol / feasibility (data audit & lock Phase 0 decisions)
1. Secure ingestion (manifests, hashes, schema, compound identity, quarantine)
2. Baselines (M0–M1)
3. Primary deep model (M2: TGSA)
4. Comparators (M3/M5: UNO, GraphDRP, DrugCell)
5. Reliability (M4: GaussNNEns, calibration, OOD)
6. Explainability (SHAP / Integrated Gradients / pathway aggregation / stability)
7. Prediction Evidence Passport (PEP) & abstention
8. Application (FastAPI + Streamlit)
9. Security hardening & attack-defense acceptance tests
10. Research release
