"""Phase 8 end-to-end API, RBAC, injection, rate-limit, and Streamlit syntax tests."""

from __future__ import annotations

import py_compile
from pathlib import Path

from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from tests.test_phase7_pep import _build_isolated_workspace


def test_api_auth_rbac_rate_limit_injection_and_passport_flow(tmp_path: Path) -> None:
    root, cid, did, asp_c = _build_isolated_workspace(tmp_path)
    # Create minimal Phase 4 & 5 reports for /v1/models/comparison & /v1/reliability
    p4_dir = root / "artifacts" / "phase4_comparators"
    p4_dir.mkdir(parents=True, exist_ok=True)
    (p4_dir / "all_models_comparison.json").write_text(
        '{"results": [{"model": "M1_LightGBM", "cv_global_oof": {"rmse": 0.0887}, "cv_per_drug_summary": {"pearson": {"median": 0.14}}, "external_ctrpv2": {"shared_drugs_unseen_cells": {"rmse": 0.1078}, "all_ctrpv2": {"r2": -0.099}}, "compute": {"cv_total_fit_sec": 65.9}}]}',
        encoding="utf-8",
    )
    (root / "artifacts" / "phase5_reliability" / "reliability_report.json").write_text(
        '{"model": "M4_GaussNNEns", "cv_global_oof": {"rmse": 0.0902}, "cv_fold_rmse_mean": 0.0901, "cv_fold_rmse_std": 0.003, "cv_per_drug_summary": {"pearson": {"median": 0.184}}, "external_ctrpv2_accuracy": {"shared_drugs_unseen_cells": {"rmse": 0.1097}, "all_ctrpv2": {"r2": -0.094}}, "compute": {"cv_total_fit_sec": 640.7}}',
        encoding="utf-8",
    )

    api_keys = {
        "viewer-key": {"actor": "viewer_user", "role": "viewer"},
        "admin-key": {"actor": "admin_user", "role": "admin"},
    }
    app = create_app(root, api_keys=api_keys, rate_limit_per_min=8)
    client = TestClient(app)

    # 1. Public health check reports preclinical scope and audit chain status
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["scope"] == "preclinical_cell_line_research"

    # 2. Missing / invalid key rejected with 401
    assert client.get("/v1/models/comparison").status_code == 401
    assert client.get("/v1/models/comparison", headers={"X-API-Key": "wrong"}).status_code == 401

    # 3. Viewer can read metrics & predict PEP, but cannot access audit/security admin endpoints (403)
    comp = client.get("/v1/models/comparison", headers={"X-API-Key": "viewer-key"})
    assert comp.status_code == 200
    assert len(comp.json()["models"]) == 2

    sec_denied = client.get("/v1/security/status", headers={"X-API-Key": "viewer-key"})
    assert sec_denied.status_code == 403

    # 4. Admin can inspect security status & audit events
    sec_ok = client.get("/v1/security/status", headers={"X-API-Key": "admin-key"})
    assert sec_ok.status_code == 200
    assert sec_ok.json()["audit_chain_ok"] is True

    # 5. Valid PEP request returns full passport; compound-swap returns abstained PEP
    pep_res = client.post(
        "/v1/predict/passport",
        headers={"X-API-Key": "viewer-key"},
        json={"cell_line_id": cid, "drug_id": did, "smiles": asp_c},
    )
    assert pep_res.status_code == 200
    assert pep_res.json()["abstained"] is False
    assert pep_res.json()["prediction"]["predicted_value"] is not None

    swap_res = client.post(
        "/v1/predict/passport?format=markdown",
        headers={"X-API-Key": "viewer-key"},
        json={"cell_line_id": cid, "drug_id": did, "smiles": "CCO"},
    )
    assert swap_res.status_code == 200
    assert "outside_validated_domain_abstain" in swap_res.text

    # 6. Injection string rejected with 422
    inj = client.post(
        "/v1/predict/passport",
        headers={"X-API-Key": "viewer-key"},
        json={"cell_line_id": cid, "drug_id": "GDSC2:1; DROP TABLE users", "smiles": asp_c},
    )
    assert inj.status_code == 422

    # 7. Rate limit triggers HTTP 429 after exceeding max_requests
    statuses = [
        client.get("/v1/models/comparison", headers={"X-API-Key": "viewer-key"}).status_code
        for _ in range(10)
    ]
    assert 429 in statuses


def test_streamlit_dashboard_compiles_cleanly() -> None:
    dash = Path(r"D:\sentinelrx\app\dashboard.py")
    py_compile.compile(str(dash), doraise=True)
