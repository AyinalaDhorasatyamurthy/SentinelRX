"""Stage 4 tests: Module D (Experimental Evidence) and Module E (Concordance Analysis)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.concordance import (
    AUC_EXPLANATION,
    CRITICAL_PATIENT_BOUNDARY,
    DrugEvidenceAnalyzer,
    EvidenceConcordanceAnalyzer,
    ExperimentalEvidenceIntegrator,
    MolecularProfileExtractor,
    ReactomePathwayAnalyzer,
)
from tests.test_phase7_pep import _build_isolated_workspace


def test_module_d_integrates_gdsc2_ctrpv2_and_readonly_m4_prediction() -> None:
    root = Path(r"D:\sentinelrx")
    extractor = MolecularProfileExtractor(root=root)
    drug_ev_engine = DrugEvidenceAnalyzer(root=root)
    exp_engine = ExperimentalEvidenceIntegrator(root=root)

    prof = extractor.validate_structured(
        {
            "sample_id": "SYN-STAGE4-01",
            "cancer": {"cancer_type": "Non-Small Cell Lung Cancer", "cancer_subtype": "LUAD"},
            "prescribed_drug": {"drug_name": "Gefitinib"},
            "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.L858R", "allele_frequency": 0.40}],
        }
    )
    drug_ev = drug_ev_engine.analyze_drug(drug_name="Gefitinib", profile=prof)
    exp_res = exp_engine.integrate(
        drug_evidence=drug_ev,
        profile=prof,
        representative_cell_line_id="ACH-000012",
        actor="stage4_test",
        role="researcher",
        run_live_prediction=True,
    )

    assert exp_res.gdsc2_evidence.found is True
    assert exp_res.gdsc2_evidence.n_unique_cell_lines > 50
    assert exp_res.gdsc2_evidence.model_cv_metrics["model"] == "M4_GaussNNEns"
    assert exp_res.ctrpv2_independent_validation.found is True
    assert exp_res.ctrpv2_independent_validation.n_unique_cell_lines > 10
    assert exp_res.auc_interpretation == AUC_EXPLANATION
    assert exp_res.translational_boundary_statement == CRITICAL_PATIENT_BOUNDARY
    assert exp_res.feature_compatibility.direct_patient_scoring_compatible is False
    assert exp_res.representative_prediction is not None
    assert exp_res.representative_prediction.cell_line_name == "HCC-827"
    assert exp_res.representative_prediction.abstained is False
    assert exp_res.representative_prediction.predicted_auc is not None

    # Erlotinib has GDSC2 lung screen data but is absent from external CTRPv2
    erlo_ev = drug_ev_engine.analyze_drug(drug_name="Erlotinib", profile=prof)
    erlo_exp = exp_engine.integrate(drug_evidence=erlo_ev, profile=prof, run_live_prediction=False)
    assert erlo_exp.gdsc2_evidence.found is True
    assert erlo_exp.ctrpv2_independent_validation.found is False


def test_module_e_identifies_support_conflicts_negatives_and_insufficient_evidence() -> None:
    root = Path(r"D:\sentinelrx")
    extractor = MolecularProfileExtractor(root=root)
    drug_ev_engine = DrugEvidenceAnalyzer(root=root)
    pw_engine = ReactomePathwayAnalyzer(root=root)
    exp_engine = ExperimentalEvidenceIntegrator(root=root)
    conc_engine = EvidenceConcordanceAnalyzer()

    # Case 1: EGFR T790M + Erlotinib -> must flag conflicting clinical resistance evidence
    prof_res = extractor.validate_structured(
        {
            "sample_id": "SYN-CONC-RES",
            "cancer": {"cancer_type": "Non-Small Cell Lung Cancer", "cancer_subtype": "LUAD"},
            "prescribed_drug": {"drug_name": "Erlotinib"},
            "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.T790M", "allele_frequency": 0.35}],
        }
    )
    ev1 = drug_ev_engine.analyze_drug(drug_name="Erlotinib", profile=prof_res)
    pw1 = pw_engine.analyze_pathways(profile=prof_res, drug_evidence=ev1)
    ex1 = exp_engine.integrate(drug_evidence=ev1, profile=prof_res, run_live_prediction=False)
    c1 = conc_engine.analyze(profile=prof_res, drug_evidence=ev1, pathway_analysis=pw1, experimental=ex1)

    assert c1.evidence_sufficiency_status == "conflicting_evidence_identified"
    assert any("Resistance biomarker match" in x.title for x in c1.conflicting_evidence)
    assert len(c1.translational_gaps) >= 2
    assert len(c1.missing_evidence) >= 1

    # Case 2: Confirmed negative EGFR wild-type + Erlotinib -> conflicting evidence (target wild-type)
    prof_wt = extractor.validate_structured(
        {
            "sample_id": "SYN-CONC-WT",
            "cancer": {"cancer_type": "Non-Small Cell Lung Cancer"},
            "prescribed_drug": {"drug_name": "Erlotinib"},
            "mutations": [{"gene_symbol": "EGFR", "raw_variant": "wild-type", "status": "negative"}],
        }
    )
    ev2 = drug_ev_engine.analyze_drug(drug_name="Erlotinib", profile=prof_wt)
    pw2 = pw_engine.analyze_pathways(profile=prof_wt, drug_evidence=ev2)
    ex2 = exp_engine.integrate(drug_evidence=ev2, profile=prof_wt, run_live_prediction=False)
    c2 = conc_engine.analyze(profile=prof_wt, drug_evidence=ev2, pathway_analysis=pw2, experimental=ex2)
    assert c2.evidence_sufficiency_status == "conflicting_evidence_identified"
    assert any("Confirmed negative for target biomarker EGFR" in x.title for x in c2.conflicting_evidence)

    # Case 3: Unsupported drug + empty molecular findings -> insufficient_for_concordance
    prof_empty = extractor.validate_structured(
        {
            "sample_id": "SYN-CONC-INSUFF",
            "prescribed_drug": {"drug_name": "UnsupportedCompoundXYZ"},
        }
    )
    ev3 = drug_ev_engine.analyze_drug(drug_name="UnsupportedCompoundXYZ", profile=prof_empty)
    pw3 = pw_engine.analyze_pathways(profile=prof_empty, drug_evidence=ev3)
    ex3 = exp_engine.integrate(drug_evidence=ev3, profile=prof_empty, run_live_prediction=False)
    c3 = conc_engine.analyze(profile=prof_empty, drug_evidence=ev3, pathway_analysis=pw3, experimental=ex3)
    assert c3.evidence_sufficiency_status == "insufficient_for_concordance"


def test_stage4_api_endpoints_and_audit_trail(tmp_path: Path) -> None:
    root, cid, did, _asp_c = _build_isolated_workspace(tmp_path)
    app = create_app(
        root,
        api_keys={"viewer-key": {"actor": "stage4_api", "role": "viewer"}},
        rate_limit_per_min=30,
    )
    client = TestClient(app)

    assert client.post("/v1/concordance/module-d/experimental", json={"drug_name": "Erlotinib"}).status_code == 401

    d_resp = client.post(
        "/v1/concordance/module-d/experimental",
        headers={"X-API-Key": "viewer-key"},
        json={
            "drug_name": "Osimertinib",
            "representative_cell_line_id": cid,
            "run_live_prediction": False,
        },
    )
    assert d_resp.status_code == 200
    assert "NOT a patient-specific clinical response prediction" in d_resp.json()["translational_boundary_statement"]

    e_resp = client.post(
        "/v1/concordance/module-e/concordance",
        headers={"X-API-Key": "viewer-key"},
        json={
            "drug_name": "Osimertinib",
            "run_live_prediction": False,
            "profile": {
                "sample_id": "API-STAGE4-01",
                "cancer_type": "Non-Small Cell Lung Cancer",
                "cancer_subtype": "Lung Adenocarcinoma",
                "drug_name": "Osimertinib",
                "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.E746_A750del"}],
            },
        },
    )
    assert e_resp.status_code == 200
    body = e_resp.json()
    assert body["module_e_concordance"]["evidence_sufficiency_status"] in {
        "partial_support_with_gaps",
        "mechanistic_and_experimental_concordance",
    }
    assert any(
        "Sensitivity biomarker match" in x["title"]
        for x in body["module_e_concordance"]["supporting_evidence"]
    )
