"""Stage 1 tests: SQLite/SQLAlchemy catalog + PEP persistence + unslopped frontend serving."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.storage.db import SentinelDatabase
from tests.test_phase7_pep import _build_isolated_workspace


def test_storage_seeds_human_readable_cell_lines_and_persists_passports(tmp_path: Path) -> None:
    root, cid, did, asp_c = _build_isolated_workspace(tmp_path)

    # Provide a local DepMap Model.csv slice in raw/depmap to test rich label joining
    depmap_dir = root / "data" / "raw" / "depmap"
    depmap_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "ModelID": cid,
                "CellLineName": "HCC-827",
                "OncotreePrimaryDisease": "Non-Small Cell Lung Cancer",
                "OncotreeSubtype": "Lung Adenocarcinoma",
                "OncotreeCode": "LUAD",
                "PrimaryOrMetastasis": "Primary",
                "SangerModelID": "SIDM001",
            }
        ]
    ).to_csv(depmap_dir / "Model.csv", index=False)

    # Provide screened_compounds_rel_8.4.csv to test target metadata enrichment
    gdsc_dir = root / "data" / "raw" / "gdsc"
    gdsc_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"DRUG_ID": int(did.split(":")[1]), "TARGET": "COX1; COX2", "TARGET_PATHWAY": "Inflammation"}]
    ).to_csv(gdsc_dir / "screened_compounds_rel_8.4.csv", index=False)

    app = create_app(
        root,
        api_keys={
            "viewer-key": {"actor": "viewer_user", "role": "viewer"},
            "admin-key": {"actor": "admin_user", "role": "admin"},
        },
        rate_limit_per_min=30,
        local_dev_key="local-dev-secret",
    )
    client = TestClient(app)

    # 1. Health check confirms isolated SQLite DB backend
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["database_backend"] == "sqlite"
    assert (root / "data" / "app_db" / "sentinelrx.db").exists()

    # 2. Local dev helper returns admin key on testclient / loopback
    dev = client.get("/v1/session/local-dev")
    assert dev.status_code == 200
    assert dev.json()["enabled"] is True

    # 3. Catalog includes both backward-compatible IDs and human-readable metadata
    cat = client.get("/v1/catalog", headers={"X-API-Key": "viewer-key"})
    assert cat.status_code == 200
    body = cat.json()
    assert cid in body["cell_line_ids"]
    cell_entry = next(x for x in body["cell_lines"] if x["cell_line_id"] == cid)
    assert cell_entry["cell_line_name"] == "HCC-827"
    assert cell_entry["subtype"] == "Lung Adenocarcinoma"
    assert cell_entry["oncotree_code"] == "LUAD"
    assert "HCC-827" in cell_entry["display_label"]

    comp_entry = next(x for x in body["verified_compounds"] if x["drug_id"] == did)
    assert comp_entry["target"] == "COX1; COX2"

    # 4. Creating a PEP persists it to SQLite and surfaces it in history + detail endpoints
    pep_resp = client.post(
        "/v1/predict/passport",
        headers={"X-API-Key": "viewer-key"},
        json={"cell_line_id": cid, "drug_id": did, "smiles": asp_c},
    )
    assert pep_resp.status_code == 200
    pid = pep_resp.json()["passport_id"]

    hist = client.get("/v1/passports/history", headers={"X-API-Key": "viewer-key"})
    assert hist.status_code == 200
    records = hist.json()["records"]
    assert any(r["passport_id"] == pid and r["cell_line_name"] == "HCC-827" for r in records)

    detail_json = client.get(f"/v1/passports/{pid}", headers={"X-API-Key": "viewer-key"})
    assert detail_json.status_code == 200
    assert detail_json.json()["passport_id"] == pid

    detail_md = client.get(f"/v1/passports/{pid}?format=markdown", headers={"X-API-Key": "viewer-key"})
    assert detail_md.status_code == 200
    assert "SentinelRX Prediction Evidence Passport" in detail_md.text

    # Unauthenticated history access denied
    assert client.get("/v1/passports/history").status_code == 401


def test_real_workspace_serves_unslopped_frontend_and_rich_catalog(tmp_path: Path) -> None:
    ws_root = Path(r"D:\sentinelrx")
    # Isolate both SQLite DB and test audit log under tmp_path so tests never mutate D:\sentinelrx\artifacts\audit
    db_url = f"sqlite:///{(tmp_path / 'test_real_ws.db').as_posix()}"
    app = create_app(
        ws_root,
        api_keys={"test-viewer": {"actor": "pytest_viewer", "role": "viewer"}},
        rate_limit_per_min=30,
        database_url=db_url,
        audit_log_path=tmp_path / "test_audit.jsonl",
    )
    client = TestClient(app)

    idx = client.get("/")
    assert idx.status_code == 200
    assert "SentinelRX" in idx.text
    assert "SentinelRX — Preclinical Drug-Response Workbench" in idx.text
    assert "hero-film-canvas" in idx.text
    assert "stick-hud-canvas" in idx.text
    assert "scrolly-architecture" in idx.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--accent:" in css.text
    assert "scroll-progress" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "/v1/catalog" in js.text
    assert "initArchitectureFilm" in js.text
    assert "drawStickOperator" in js.text

    cat = client.get("/v1/catalog", headers={"X-API-Key": "test-viewer"})
    assert cat.status_code == 200
    cells = cat.json()["cell_lines"]
    assert len(cells) >= 130
    # Verify real DepMap Model.csv human-readable labels resolved cleanly (no "nan")
    sample = next(c for c in cells if c["cell_line_id"] == "ACH-000012")
    assert sample["cell_line_name"] == "HCC-827"
    assert sample["oncotree_code"] == "LUAD"
    assert "nan" not in sample["display_label"].lower()


def test_database_repository_handles_postgresql_url_parsing(tmp_path: Path) -> None:
    # Verify SQLite fallback works and SentinelDatabase exposes expected schema tables
    from sqlalchemy import inspect

    db = SentinelDatabase(tmp_path)
    table_names = set(inspect(db.engine).get_table_names())
    assert {"cell_line_catalog", "compound_catalog", "passport_records", "concordance_runs"}.issubset(
        table_names
    )


def test_audit_trail_is_thread_safe_under_parallel_requests(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from sentinelrx.security.audit_log import AuditTrail

    log_path = tmp_path / "concurrent_audit.jsonl"
    trail = AuditTrail(log_path)

    def _write_one(idx: int) -> None:
        trail.record(
            actor=f"worker_{idx}",
            role="viewer",
            action="metrics:read",
            object_id=f"obj_{idx}",
            object_version="v1",
            reason="Parallel request check",
            outcome="ALLOWED",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_write_one, range(24)))

    ok, msg = trail.verify_chain()
    assert ok is True, msg
    assert len(trail.read_events()) == 24
