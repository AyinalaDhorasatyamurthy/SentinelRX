"""Tests for 3D RDKit molecular depiction, validation suite endpoint, and Patient Module A UI wiring."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.concordance.parsers import parse_expression_csv_text, parse_maf_text
from sentinelrx.security.compound import depict_molecule_2d, depict_molecule_3d


ROOT = Path("D:/sentinelrx")


def test_parsers_handle_expression_value_and_variant_table_headers():
    expr_bundle = parse_expression_csv_text("gene_symbol,expression_value,unit\nERBB1,6.2,log2(TPM+1)\nMET,0.0,log2(TPM+1)\n")
    assert len(expr_bundle.expression) == 2
    assert expr_bundle.expression[1]["value"] == "0.0"

    maf_bundle = parse_maf_text("Hugo_Symbol,HGVSp_Short,t_vaf\nEGFR,p.T790M,0.28\nKRAS,p.G12C,0.41\n")
    assert len(maf_bundle.mutations) == 2
    assert maf_bundle.mutations[0]["raw_variant"] == "p.T790M"


def test_depict_molecule_3d_generates_3d_conformer_and_descriptors():
    """Verify Osimertinib generates a valid 3D ETKDGv3 conformer with z coordinates."""
    osimertinib_smi = "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C"
    d = depict_molecule_3d(osimertinib_smi)
    assert d["valid"] is True
    assert d["is_3d"] is True
    assert d["formula"] == "C28H33N7O2"
    assert d["ring_count"] == 4
    assert len(d["atoms"]) == d["heavy_atom_count"]
    assert any(abs(a["z"]) > 0.01 for a in d["atoms"])

    # Backward-compatible 2D alias returns the same enriched payload
    d2 = depict_molecule_2d("CCO")
    assert d2["valid"] is True
    assert d2["is_3d"] is True
    assert d2["formula"] == "C2H6O"


def test_depict_molecule_3d_rejects_malformed_smiles():
    bad = depict_molecule_3d("NOT_VALID_SMILES_***")
    assert bad["valid"] is False
    assert "error" in bad


def test_api_3d_chemistry_validation_suite_and_patient_ui(tmp_path: Path):
    app = create_app(
        root=ROOT,
        api_keys={"test-viewer": {"actor": "pytest_stage6", "role": "viewer"}},
        rate_limit_per_min=60,
        database_url=f"sqlite:///{(tmp_path / 'stage6_real.db').as_posix()}",
        audit_log_path=tmp_path / "stage6_audit.jsonl",
    )
    client = TestClient(app)
    headers = {"X-API-Key": "test-viewer"}

    # 1. /v1/chemistry/molecule by drug_name & SMILES
    mol_res = client.get("/v1/chemistry/molecule", params={"drug_name": "Osimertinib"}, headers=headers)
    assert mol_res.status_code == 200
    mol_data = mol_res.json()
    assert mol_data["valid"] is True
    assert mol_data["is_3d"] is True
    assert "z" in mol_data["atoms"][0]

    bad_res = client.get("/v1/chemistry/molecule", params={"smiles": "bad***"}, headers=headers)
    assert bad_res.status_code == 200
    assert bad_res.json()["valid"] is False

    # 2. /v1/validation/suite AST test inventory
    suite_res = client.get("/v1/validation/suite", headers=headers)
    assert suite_res.status_code == 200
    suite_data = suite_res.json()
    assert suite_data["total_files"] >= 6
    assert suite_data["total_test_functions"] >= 40
    assert any(f["file"] == "test_stage2_module_a.py" for f in suite_data["files"])

    # 3. Frontend serves Patient Module A view & 3D molecule animators
    html = client.get("/").text
    assert 'id="view-patient"' in html
    assert 'data-view="patient"' in html
    assert 'id="passport-mol-canvas"' in html
    assert 'id="conc-mol-canvas"' in html
    assert 'id="mod-a-test-suite"' in html

    js = client.get("/static/app.js").text
    assert "class Molecule3DAnimator" in js
    assert "projectAndDraw3DMolecule" in js
    assert "validatePatientProfile" in js
