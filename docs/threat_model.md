# SentinelRX Threat Model & Security Shield Specification (Updated Phase 9)

## 1. Threat Model
| Threat | Example / Impact | Enforced Control |
|---|---|---|
| Compound substitution | Drug ID changed while structure retained (or vice versa); wrong compound predicted | Canonicalized SMILES & InChIKey verification against `compound_registry.parquet` (`compound.py`, `builder.py`) |
| Malformed molecular input | Invalid, ambiguous, or manipulated SMILES/fingerprints entering processing | Fail-closed RDKit sanitization & wildcard rejection; never silently substitutes compounds |
| Data poisoning / label tampering | Inserted, altered, duplicated, or relabelled rows biasing training | Automated range, Z-score, duplicate, and replicate-spread screening isolating rows into `data/quarantine/` |
| Dataset / pipeline tampering | Unauthorized modification of raw files, processed tables, mappings, scripts, or configs | Immutable `raw_manifest.json` & `processed_manifest.json` SHA-256 verification before ingestion/training/inference |
| Model tampering | Weights, serialized model, configuration, or inference code altered post-release | `ModelReleaseRegistry` SHA-256 verification of weights + config before loading; instant fail-closed rejection |
| Unauthorized action | Unapproved upload, approval, training, model release, export, or audit modification | Least-privilege RBAC (`rbac.py`) + FastAPI `X-API-Key` auth + append-only hash-chained `audit_log.jsonl` |
| API abuse | Malformed payloads, injection, excessive requests, or credential exposure | Pydantic schema bounds, injection-pattern rejection (`422`), sliding-window rate limits (`429`), no secrets in code |

## 2. Mandatory Security Pipeline
`Trusted source acquisition -> raw-file hash & manifest -> schema validation -> compound identity verification -> anomaly/poisoning screening -> quarantine or approval -> feature generation -> training/inference -> model integrity verification -> prediction & PEP -> audit event`

## 3. Attack-Defense Acceptance Tests (Section 6.4)
All 8 acceptance tests are automated in `tests/test_phase1_security.py`, `tests/test_phase7_pep.py`, `tests/test_phase8_api.py`, and `tests/test_phase9_security_hardening.py`:
1. Change drug ID while retaining structure -> mismatch detected and blocked/quarantined.
2. Change structure while retaining drug ID -> canonicalized structure check detects mismatch.
3. Submit malformed/ambiguous SMILES -> fail safely; never silently substitute another compound.
4. Modify raw data after manifest -> checksum verification detects change.
5. Inject duplicate, extreme, inconsistent, or relabelled rows -> flagged and excluded pending review.
6. Modify model weights/configuration after release -> rejected before inference.
7. Attempt unauthorized upload, approval, release, or audit modification -> denied and recorded.
8. Rollback -> restores known-good dataset/model while preserving incident history.

## 4. Documented Residual Risks (Phase 9 Exit Criteria)
1. **Unregistered novel compounds:** When `allow_unregistered_novel_smiles=True`, non-`GDSC2:` novel compounds cannot be verified against a known GDSC2 drug ID; they rely on RDKit syntactic validation + `DomainFitDetector` OOD abstention rather than external PubChem live lookup at inference time.
2. **Subtle in-range label poisoning:** Single-replicate label shifts that stay within `[0.0, 1.0]` and `|z| <= 6.0` (with no replicate pair) cannot be distinguished from genuine biological sensitivity without cross-assay replication.
3. **In-memory API rate limiter & local pickle serialization:** `SlidingWindowRateLimiter` resets on process restart (use Redis/reverse proxy in multi-worker deployments), and model artifacts rely on `pickle`—mitigated strictly by failing closed on SHA-256 verification *before* `pickle.load()`.
4. **Local key/filesystem boundary:** Cryptographic verification uses SHA-256 manifests and an unkeyed hash-chained audit log on disk; an attacker with full OS root/write access to both `artifacts/` and `data/manifests/` could recompute chains unless manifests/audit logs are shipped to external immutable storage or HMAC-signed with an external KMS key.
5. **Scope caveat (Section 6.5 & 12):** Passing controlled acceptance tests demonstrates resistance to these defined threat cases and does not guarantee protection against all possible attacks.
