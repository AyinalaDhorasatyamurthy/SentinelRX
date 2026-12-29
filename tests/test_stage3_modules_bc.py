"""Stage 3 tests: Module B (Drug Mechanism & Evidence) and Module C (Reactome Pathways)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.concordance import (
    DrugEvidenceAnalyzer,
    MolecularProfileExtractor,
    REACTOME_NON_CAUSAL_CAVEAT,
    ReactomePathwayAnalyzer,
)
from sentinelrx.concordance.drug_evidence import _CatalogDrugRecord
from tests.test_phase7_pep import _build_isolated_workspace


def test_module_b_distinguishes_clinical_vs_preclinical_evidence_and_matches_alterations() -> None:
    root = Path(r"D:\sentinelrx")
    analyzer = DrugEvidenceAnalyzer(root=root)
    extractor = MolecularProfileExtractor(root=root)

    # 1. Clinical NSCLC drug: Osimertinib with sensitizing EGFR del19 + resistance MET amp
    prof = extractor.validate_structured(
        {
            "sample_id": "SYN-M3-01",
            "cancer": {"cancer_type": "Non-Small Cell Lung Cancer", "cancer_subtype": "LUAD"},
            "prescribed_drug": {"drug_name": "Osimertinib"},
            "mutations": [
                {"gene_symbol": "EGFR", "raw_variant": "p.E746_A750del", "allele_frequency": 0.42},
                {"gene_symbol": "TP53", "raw_variant": "p.R248W"},
            ],
            "copy_number": [{"gene_symbol": "MET", "alteration": "amplification", "copy_number_value": 6.2}],
        }
    )
    ev_osi = analyzer.analyze_drug(drug_name="Osimertinib", profile=prof)
    assert ev_osi.evidence_availability == "clinical_and_preclinical"
    assert ev_osi.chemical_identity_status in {"verified_in_registry", "catalog_only"}
    assert any(t.gene_symbol == "EGFR" for t in ev_osi.targets)
    assert any(b.evidence_tier == "established_clinical_evidence" for b in ev_osi.sensitivity_biomarkers)
    assert any(b.association == "resistance_associated" and b.gene_symbol == "MET" for b in ev_osi.resistance_biomarkers)
    assert all(c.publication_or_update_date for c in ev_osi.citations)
    assert len(ev_osi.matched_patient_alterations) == 2

    # 2. Preclinical tool compound: ABT737 must stay labeled preclinical_research_finding
    ev_abt = analyzer.analyze_drug(drug_name="ABT737")
    assert ev_abt.chemical_identity_status == "verified_in_registry"
    assert ev_abt.evidence_availability == "preclinical_catalog_only"
    assert all(b.evidence_tier == "preclinical_research_finding" for b in ev_abt.sensitivity_biomarkers)


def test_module_b_handles_unsupported_ambiguous_smiles_mismatch_and_no_evidence() -> None:
    root = Path(r"D:\sentinelrx")
    analyzer = DrugEvidenceAnalyzer(root=root)

    # Unsupported drug name -> never fabricates targets or citations
    bad = analyzer.analyze_drug(drug_name="NonExistentMiracleDrug999")
    assert bad.chemical_identity_status == "unsupported_drug"
    assert bad.evidence_availability == "unsupported_drug"
    assert bad.targets == []
    assert bad.citations == []

    # Real catalog compound without curated clinical biomarker entries -> reports no_curated_biomarker_evidence
    stauro = analyzer.analyze_drug(drug_name="Staurosporine")
    assert stauro.chemical_identity_status in {"verified_in_registry", "catalog_only"}
    assert stauro.evidence_availability == "no_curated_biomarker_evidence"

    # SMILES mismatch against verified GDSC2 compound ABT737
    mismatch = analyzer.analyze_drug(drug_name="ABT737", submitted_smiles="CCO")
    assert mismatch.chemical_identity_status == "smiles_mismatch"
    assert any("does not match catalog InChIKey" in w for w in mismatch.warnings)

    # Ambiguous synonym collision test across synthetic catalog entries
    amb_analyzer = DrugEvidenceAnalyzer(root=root)
    amb_analyzer.catalog = [
        _CatalogDrugRecord("CatA", "CompoundAlpha", "ID1", ("SHARED_SYN",), ("EGFR",), None, None, "C", "IK1", None, None, False),
        _CatalogDrugRecord("CatB", "CompoundBeta", "ID2", ("SHARED_SYN",), ("BRAF",), None, None, "CC", "IK2", None, None, False),
    ]
    amb = amb_analyzer.analyze_drug(drug_name="SHARED_SYN")
    assert amb.chemical_identity_status == "ambiguous_identity"
    assert any("Ambiguous compound match" in w for w in amb.warnings)


def test_module_c_maps_reactome_mechanism_and_bypass_pathways_without_causal_claims() -> None:
    root = Path(r"D:\sentinelrx")
    extractor = MolecularProfileExtractor(root=root)
    analyzer = DrugEvidenceAnalyzer(root=root)
    pw_analyzer = ReactomePathwayAnalyzer(root=root)

    prof = extractor.validate_structured(
        {
            "sample_id": "SYN-PW-01",
            "cancer": {"cancer_type": "Lung Adenocarcinoma"},
            "prescribed_drug": {"drug_name": "Osimertinib"},
            "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.L858R"}],
            "copy_number": [{"gene_symbol": "MET", "alteration": "amplification"}],
            "expression": [{"gene_symbol": "TP53", "value": 4.8, "unit": "log2_tpm_p1"}],
        }
    )
    ev = analyzer.analyze_drug(drug_name="Osimertinib", profile=prof)
    pw = pw_analyzer.analyze_pathways(profile=prof, drug_evidence=ev, top_k=10)

    assert {"EGFR", "MET", "TP53"}.issubset(set(pw.mapped_patient_genes))
    assert "EGFR" in pw.mapped_target_genes
    assert len(pw.mechanism_associated_pathways) > 0
    assert len(pw.potential_resistance_pathways) > 0
    assert pw.causation_and_activation_caveat == REACTOME_NON_CAUSAL_CAVEAT
    assert "does not establish functional pathway activation" in pw.causation_and_activation_caveat


def test_stage3_api_endpoints_end_to_end(tmp_path: Path) -> None:
    root, _cid, _did, _asp_c = _build_isolated_workspace(tmp_path)
    app = create_app(
        root,
        api_keys={"viewer-key": {"actor": "stage3_tester", "role": "viewer"}},
        rate_limit_per_min=30,
    )
    client = TestClient(app)

    assert client.post("/v1/concordance/module-b/drug-evidence", json={"drug_name": "Erlotinib"}).status_code == 401

    b_resp = client.post(
        "/v1/concordance/module-b/drug-evidence",
        headers={"X-API-Key": "viewer-key"},
        json={
            "drug_name": "Erlotinib",
            "profile": {
                "sample_id": "API-M3-01",
                "cancer_type": "NSCLC",
                "drug_name": "Erlotinib",
                "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.T790M"}],
            },
        },
    )
    assert b_resp.status_code == 200
    b_body = b_resp.json()
    assert b_body["evidence_availability"] == "clinical_and_preclinical"
    assert b_body["matched_patient_alterations"][0]["association"] == "resistance_associated"

    c_resp = client.post(
        "/v1/concordance/module-c/pathways",
        headers={"X-API-Key": "viewer-key"},
        json={
            "drug_name": "Erlotinib",
            "profile": {
                "sample_id": "API-M3-01",
                "cancer_type": "NSCLC",
                "drug_name": "Erlotinib",
                "mutations": [{"gene_symbol": "EGFR", "raw_variant": "p.T790M"}],
            },
        },
    )
    assert c_resp.status_code == 200
    c_body = c_resp.json()
    assert "REACTOME" in c_body["reactome_resource_version"].upper()
    assert "does not establish functional pathway activation" in c_body["causation_and_activation_caveat"]
