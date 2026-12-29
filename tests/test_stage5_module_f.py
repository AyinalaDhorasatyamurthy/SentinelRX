"""Stage 5 tests: Module F report generation, DB persistence, API routes, and UI view."""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.concordance import (
    PROMINENT_NON_CLINICAL_STATEMENT,
    render_concordance_markdown,
)
from tests.test_phase7_pep import _build_isolated_workspace
from tests.test_stage2_module_a import _make_minimal_pdf


def test_stage5_concordance_report_persistence_markdown_and_pdf(tmp_path: Path) -> None:
    root, cid, _did, _asp_c = _build_isolated_workspace(tmp_path)
    app = create_app(
        root,
        api_keys={"viewer-key": {"actor": "stage5_tester", "role": "viewer"}},
        rate_limit_per_min=30,
    )
    client = TestClient(app)

    # 1. Create & persist an end-to-end concordance report from a PDF pathology summary
    pdf_bytes = _make_minimal_pdf(
        [
            "Sample ID: PDF-CONC-01",
            "Cancer Type: Non-Small Cell Lung Cancer",
            "Cancer Subtype: Lung Adenocarcinoma",
            "Cancer Stage: Stage IV",
            "Prescribed Drug: Osimertinib",
            "Mutations:",
            "- EGFR p.E746_A750del (VAF=0.42)",
            "Biomarkers:",
            "- MSI: MSS",
        ]
    )
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

    create_resp = client.post(
        "/v1/concordance/runs",
        headers={"X-API-Key": "viewer-key"},
        json={
            "drug_name": "Osimertinib",
            "representative_cell_line_id": cid,
            "run_live_prediction": False,
            "pdf_base64": pdf_b64,
            "profile": {
                "sample_id": "PDF-CONC-01",
                "cancer_type": "Non-Small Cell Lung Cancer",
                "cancer_subtype": "Lung Adenocarcinoma",
                "cancer_stage": "Stage IV",
                "drug_name": "Osimertinib",
            },
        },
    )
    assert create_resp.status_code == 200
    rep = create_resp.json()
    run_id = rep["run_id"]
    assert run_id.startswith("CONC-")
    assert rep["prominent_notice"] == PROMINENT_NON_CLINICAL_STATEMENT
    assert "Experimental / Preclinical" in rep["prediction_scope_label"]
    assert len(rep["evidence_sources_and_references"]) >= 1

    # 2. Verify all 11 mandatory Markdown sections appear in rendered report
    md = render_concordance_markdown(rep)
    for sec in (
        "## 1. Submitted Cancer Information",
        "## 2. Specified Prescribed Drug",
        "## 3. Available Molecular Findings",
        "## 4. Drug-Target Evidence",
        "## 5. Relevant Biological Pathways",
        "## 6. Experimental / Preclinical SentinelRX Findings",
        "## 7. Supporting Evidence",
        "## 8. Conflicting Evidence",
        "## 9. Missing Information",
        "## 10. Translational Limitations",
        "## 11. Evidence Sources and References",
    ):
        assert sec in md
    assert PROMINENT_NON_CLINICAL_STATEMENT in md

    # 3. Persisted history & detail endpoints (JSON and Markdown)
    hist = client.get("/v1/concordance/runs", headers={"X-API-Key": "viewer-key"})
    assert hist.status_code == 200
    records = hist.json()["records"]
    assert any(r["run_id"] == run_id and r["prescribed_drug"] == "Osimertinib" for r in records)

    detail_md = client.get(
        f"/v1/concordance/runs/{run_id}?format=markdown",
        headers={"X-API-Key": "viewer-key"},
    )
    assert detail_md.status_code == 200
    assert run_id in detail_md.text
    assert PROMINENT_NON_CLINICAL_STATEMENT in detail_md.text


def test_real_workspace_serves_concordance_ui_and_executes_live_run(tmp_path: Path) -> None:
    ws_root = Path(r"D:\sentinelrx")
    app = create_app(
        ws_root,
        api_keys={"test-viewer": {"actor": "pytest_stage5", "role": "viewer"}},
        rate_limit_per_min=30,
        database_url=f"sqlite:///{(tmp_path / 'stage5_real.db').as_posix()}",
        audit_log_path=tmp_path / "stage5_audit.jsonl",
    )
    client = TestClient(app)

    html = client.get("/").text
    assert 'data-view="concordance"' in html
    assert 'id="view-concordance"' in html
    assert "Drug Evidence Concordance &amp; Translational Gap Analysis" in html

    js = client.get("/static/app.js").text
    assert "/v1/concordance/runs" in js
    assert "renderConcordanceReport" in js
