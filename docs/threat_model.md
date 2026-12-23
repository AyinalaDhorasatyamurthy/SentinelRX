# SentinelRX Threat Model & Security Shield Specification

## 1. Threat Model
| Threat | Example / Impact |
|---|---|
| Compound substitution | Drug ID changed while structure retained (or vice versa); wrong compound predicted |
| Malformed molecular input | Invalid, ambiguous, or manipulated SMILES/fingerprints entering processing |
| Data poisoning / label tampering | Inserted, altered, duplicated, or relabelled rows biasing training |
| Dataset / pipeline tampering | Unauthorized modification of raw files, processed tables, mappings, scripts, or configs |
| Model tampering | Weights, serialized model, configuration, or inference code altered post-release |
| Unauthorized action | Unapproved upload, approval, training, model release, export, or audit modification |
| API abuse | Malformed payloads, injection, excessive requests, or credential exposure |

## 2. Mandatory Security Pipeline
`Trusted source acquisition -> raw-file hash & manifest -> schema validation -> compound identity verification -> anomaly/poisoning screening -> quarantine or approval -> feature generation -> training/inference -> model integrity verification -> prediction & PEP -> audit event`

## 3. Attack-Defense Acceptance Tests (Section 6.4)
1. Change drug ID while retaining structure -> mismatch detected and blocked/quarantined.
2. Change structure while retaining drug ID -> canonicalized structure check detects mismatch.
3. Submit malformed/ambiguous SMILES -> fail safely; never silently substitute another compound.
4. Modify raw data after manifest -> checksum verification detects change.
5. Inject duplicate, extreme, inconsistent, or relabelled rows -> flagged and excluded pending review.
6. Modify model weights/configuration after release -> rejected before inference.
7. Attempt unauthorized upload, approval, release, or audit modification -> denied and recorded.
8. Rollback -> restores known-good dataset/model while preserving incident history.
