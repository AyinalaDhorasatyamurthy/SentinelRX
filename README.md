

Uploading SentinelRX_LinkedIn_Showcase_45s.mp4…

# SentinelRX

A reproducible, multi-modal preclinical research framework for predicting anticancer drug response in cancer cell lines, validating cross-dataset generalization, quantifying aleatoric and epistemic uncertainty, explaining model-associated molecular signals, and enforcing end-to-end data, compound, and model security.


Uploading SentinelRX_LinkedIn_Showcase_45s.mp4…


> **Scope & Non-Clinical Notice**
> SentinelRX is a **preclinical cell-line research prototype**. It is **not** a clinical decision-support system and must never recommend treatment for individual patients, diagnose disease, or claim clinical validity.

## Core Pillars
1. **Predict** — Continuous *in-vitro* drug-response estimation for `cell-line × anticancer-drug` pairs.
2. **Validate** — Per-drug reporting, leakage-safe grouped (leave-cell-line-out) splits, and untouched external dataset validation.
3. **Explain** — Model-associated genes, chemical features, and pathway context with seed/fold stability checks (explicitly non-causal).
4. **Quantify Uncertainty** — Separate aleatoric and epistemic uncertainty, calibration, and OOD / domain-fit abstention.
5. **Protect (Security Shield)** — Immutable raw manifests, schema validation, canonicalized compound identity verification, poisoning screening/quarantine, model integrity hashes, RBAC, and tamper-evident audit logs.

## Implementation Order (Phases 0–10)
Follow the build-order rule: prove data compatibility, compound identity, raw-data protection, and a leakage-safe baseline before adding advanced deep-learning models or UI polish.

See [docs/PROJECT_SPECIFICATION.md](docs/PROJECT_SPECIFICATION.md) and [docs/research_protocol.md](docs/research_protocol.md).
