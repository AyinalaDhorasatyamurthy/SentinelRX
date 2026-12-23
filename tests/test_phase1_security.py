"""Phase 1 Security Shield & attack-defense acceptance tests (Section 6.4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinelrx.data.schema import (
    SchemaValidationError,
    validate_omics_matrix,
    validate_response_table,
)
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.compound import canonicalize_smiles, verify_compound_identity
from sentinelrx.security.manifest import (
    IntegrityVerificationError,
    build_manifest,
    verify_manifest,
)
from sentinelrx.security.quarantine import approve_quarantined_records, screen_response_records
from sentinelrx.security.rbac import AuthorizationError, require_permission


def _sample_registry() -> tuple[dict[str, tuple[str, str]], dict[str, set[str]]]:
    # Aspirin & Caffeine trusted structures
    asp_c, asp_ik, _ = canonicalize_smiles("CC(=O)OC1=CC=CC=C1C(=O)O")
    caf_c, caf_ik, _ = canonicalize_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    assert asp_c and asp_ik and caf_c and caf_ik
    by_id = {
        "GDSC2:1001": (asp_c, asp_ik),
        "GDSC2:1002": (caf_c, caf_ik),
    }
    by_ik = {
        asp_ik: {"GDSC2:1001"},
        caf_ik: {"GDSC2:1002"},
    }
    return by_id, by_ik


def test_attack_drug_id_changed_structure_retained() -> None:
    by_id, by_ik = _sample_registry()
    # Submit Aspirin SMILES under Caffeine's ID -> must reject as MISMATCH_STRUCTURE
    res = verify_compound_identity(
        drug_id="GDSC2:1002",
        submitted_smiles="CC(=O)Oc1ccccc1C(=O)O",
        trusted_by_id=by_id,
        trusted_by_inchikey=by_ik,
    )
    assert res.passed is False
    assert res.status == "MISMATCH_STRUCTURE"

    # Submit Caffeine SMILES under an unknown spoofed ID -> must reject as MISMATCH_ID
    res_unknown = verify_compound_identity(
        drug_id="GDSC2:9999",
        submitted_smiles="CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        trusted_by_id=by_id,
        trusted_by_inchikey=by_ik,
    )
    assert res_unknown.passed is False
    assert res_unknown.status == "MISMATCH_ID"


def test_attack_structure_changed_id_retained_and_malformed_smiles() -> None:
    by_id, by_ik = _sample_registry()
    # Valid SMILES (Ethanol) submitted under Aspirin's ID -> rejected
    res = verify_compound_identity(
        drug_id="GDSC2:1001",
        submitted_smiles="CCO",
        trusted_by_id=by_id,
        trusted_by_inchikey=by_ik,
    )
    assert res.passed is False
    assert res.status == "MISMATCH_STRUCTURE"

    # Malformed SMILES and wildcard SMILES fail safely without substitution
    for bad in ("NOT_A_SMILES!!!", "*CC(=O)O", "", None):
        mal = verify_compound_identity(
            drug_id="GDSC2:1001",
            submitted_smiles=bad,
            trusted_by_id=by_id,
            trusted_by_inchikey=by_ik,
        )
        assert mal.passed is False
        assert mal.status == "MALFORMED_SMILES"


def test_attack_raw_data_modification_detected_after_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    target = raw / "gdsc_sample.csv"
    target.write_text("cell_line_id,drug_id,auc\nACH-000001,GDSC2:1001,0.50\n", encoding="utf-8")

    manifest = tmp_path / "raw_manifest.json"
    build_manifest(raw, manifest)
    assert verify_manifest(raw, manifest) == ["gdsc_sample.csv"]

    # Tamper with a single response value in raw data
    target.write_text("cell_line_id,drug_id,auc\nACH-000001,GDSC2:1001,0.99\n", encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="SHA-256 mismatch|Size mismatch"):
        verify_manifest(raw, manifest)


def test_attack_poisoned_duplicate_and_relabelled_rows_quarantined(tmp_path: Path) -> None:
    df = pd.DataFrame(
        [
            {"cell_line_id": "ACH-000001", "drug_id": "GDSC2:1001", "auc": 0.42, "z_score": 0.1, "compound_verified": True},
            # Exact duplicate
            {"cell_line_id": "ACH-000001", "drug_id": "GDSC2:1001", "auc": 0.42, "z_score": 0.1, "compound_verified": True},
            # Out-of-range poisoned AUC
            {"cell_line_id": "ACH-000002", "drug_id": "GDSC2:1001", "auc": 1.75, "z_score": 0.2, "compound_verified": True},
            # Extreme z-score outlier
            {"cell_line_id": "ACH-000003", "drug_id": "GDSC2:1001", "auc": 0.55, "z_score": 9.5, "compound_verified": True},
            # Conflicting replicate flip for same (cell_line, drug)
            {"cell_line_id": "ACH-000004", "drug_id": "GDSC2:1002", "auc": 0.10, "z_score": -1.0, "compound_verified": True},
            {"cell_line_id": "ACH-000004", "drug_id": "GDSC2:1002", "auc": 0.90, "z_score": 1.0, "compound_verified": True},
            # Unverified compound identity
            {"cell_line_id": "ACH-000005", "drug_id": "GDSC2:9999", "auc": 0.60, "z_score": 0.0, "compound_verified": False},
        ]
    )
    res = screen_response_records(df)
    assert len(res.clean_df) == 1
    assert res.clean_df.iloc[0]["cell_line_id"] == "ACH-000001"
    assert len(res.quarantined_df) == 6
    assert "EXACT_DUPLICATE_RECORD" in res.reason_counts
    assert "OUT_OF_RANGE_AUC" in res.reason_counts
    assert "EXTREME_ZSCORE_OUTLIER" in res.reason_counts
    assert "CONFLICTING_REPLICATE_LABEL" in res.reason_counts
    assert "UNVERIFIED_COMPOUND_IDENTITY" in res.reason_counts


def test_attack_unauthorized_action_and_audit_tampering_detected(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    audit = AuditTrail(log_path)
    q_path = tmp_path / "q.parquet"
    pd.DataFrame([{"cell_line_id": "ACH-000001", "quarantine_reason": "TEST"}]).to_parquet(q_path, index=False)

    # Researcher cannot approve quarantined records or release models
    with pytest.raises(AuthorizationError):
        approve_quarantined_records(
            quarantine_parquet=q_path,
            record_indices=[0],
            actor="alice",
            role="researcher",
            reason="Attempt bypass",
            audit=audit,
        )

    with pytest.raises(AuthorizationError):
        require_permission(
            actor="bob",
            role="viewer",
            permission="model:release",
            object_id="tgsa_v1",
            audit=audit,
        )

    # Nobody can edit or delete audit trail
    with pytest.raises(AuthorizationError):
        require_permission(
            actor="root",
            role="admin",
            permission="audit:modify",
            object_id="audit.jsonl",
            audit=audit,
        )

    ok, msg = audit.verify_chain()
    assert ok is True, msg
    events = audit.read_events()
    assert len(events) == 3
    assert all(e["outcome"] == "DENIED" for e in events)

    # Tamper directly with the audit JSONL file -> chain verification must fail
    tampered_text = log_path.read_text(encoding="utf-8").replace("DENIED", "ALLOWED", 1)
    log_path.write_text(tampered_text, encoding="utf-8")
    ok_after, msg_after = audit.verify_chain()
    assert ok_after is False
    assert "Tampered entry detected" in msg_after


def test_schema_rejects_malformed_inputs_and_nan_omics() -> None:
    bad_resp = pd.DataFrame([{"cell_line_id": "BAD_ID", "drug_id": "GDSC2:1", "auc": 0.5}])
    with pytest.raises(SchemaValidationError, match="ModelID"):
        validate_response_table(bad_resp)

    injected_text = pd.DataFrame([{"cell_line_id": "ACH-000001", "drug_id": "GDSC2:1", "auc": "DROP TABLE"}])
    with pytest.raises(SchemaValidationError, match="non-numeric"):
        validate_response_table(injected_text)

    omics_nan = pd.DataFrame({"G1": [1.0, np.nan]}, index=["ACH-000001", "ACH-000002"])
    with pytest.raises(SchemaValidationError, match="NaN or Inf"):
        validate_omics_matrix(omics_nan, matrix_name="test_rna")
