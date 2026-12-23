# SentinelRX Agent & Contributor Instructions

1. **Preclinical Boundary**: SentinelRX is strictly a preclinical cell-line research prototype. Never present predictions as clinical recommendations, diagnoses, or causal biological proof.
2. **Build-Order Rule**: Do not start with polished UI or implement all models simultaneously. Complete Phase 0 (data audit & feasibility) and Phase 1 (Security Shield: manifests, schema, compound identity, quarantine) before modeling.
3. **Leakage Prevention**: Fit all imputation, scaling, feature selection, and uncertainty calibration strictly on training folds. Keep the external validation dataset untouched during tuning and model selection.
4. **Security Shield Mandatory**: Never bypass raw-file hash checks, canonicalized compound identity checks, quarantine isolation, model artifact verification, or audit logging.
5. **Honest Reporting**: Always report per-drug metrics alongside aggregates, separate published findings from SentinelRX results, and report negative external R² or failed tests honestly.
