"""Stage 2 Module A unit and API tests for Molecular Profile Extraction & Validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from sentinelrx.api.app import create_app
from sentinelrx.concordance import (
    HGNCSymbolResolver,
    MeasurementStatus,
    MolecularProfileExtractor,
    PDFExtractionError,
    get_hgnc_resolver,
    parse_pdf_report,
    validate_variant_nomenclature,
)
from tests.test_phase7_pep import _build_isolated_workspace


def _make_minimal_pdf(lines: list[str]) -> bytes:
    """Create a valid uncompressed text-layer PDF byte stream for offline PDF tests."""
    content_ops = ["BT", "/F1 11 Tf", "50 740 Td"]
    for idx, ln in enumerate(lines):
        escaped = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            content_ops.append(f"({escaped}) Tj")
        else:
            content_ops.append(f"0 -16 Td ({escaped}) Tj")
    content_ops.append("ET")
    stream_bytes = "\n".join(content_ops).encode("latin-1")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >> endobj\n",
        f"4 0 obj << /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
        + stream_bytes
        + b"\nendstream endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    for obj in objs:
        out.extend(obj)
    out.extend(b"%%EOF\n")
    return bytes(out)


def test_hgnc_resolver_handles_aliases_ambiguous_invalid_and_real_gene_csv() -> None:
    resolver = HGNCSymbolResolver.from_records(
        [
            {"hgnc_id": "HGNC:3236", "symbol": "EGFR", "alias_symbol": "ERBB1|SHARED", "prev_symbol": "ERBB", "entrez_id": 1956},
            {"hgnc_id": "HGNC:3430", "symbol": "ERBB2", "alias_symbol": "HER2|SHARED", "prev_symbol": "NGL", "entrez_id": 2064},
            {"hgnc_id": "HGNC:11998", "symbol": "TP53", "alias_symbol": "p53", "prev_symbol": None, "entrez_id": 7157},
        ]
    )

    assert resolver.resolve("egfr").gene_symbol == "EGFR"
    assert resolver.resolve("egfr").status == "approved"
    assert resolver.resolve("ERBB1").gene_symbol == "EGFR"
    assert resolver.resolve("ERBB1").status == "alias_mapped"
    assert resolver.resolve("ERBB").gene_symbol == "EGFR"
    assert resolver.resolve("ERBB").status == "prev_symbol_mapped"
    assert resolver.resolve("HER2").gene_symbol == "ERBB2"

    # Ambiguous alias shared across two approved HGNC symbols must not guess
    amb = resolver.resolve("SHARED")
    assert amb.status == "ambiguous_symbol"
    assert amb.gene_symbol is None
    assert amb.candidates == ("EGFR", "ERBB2")

    # Multi-gene field & numeric / unknown / injection checks
    assert resolver.resolve("EGFR, KRAS").status == "ambiguous_symbol"
    assert resolver.resolve("EGFR / KRAS").status == "ambiguous_symbol"
    assert resolver.resolve("12345").status == "invalid_symbol"
    assert resolver.resolve("NOTAREALGENE").status == "unknown_symbol"

    with pytest.raises(HTTPException) as exc:
        resolver.resolve("EGFR; DROP TABLE users")
    assert exc.value.status_code == 422

    # Real workspace DepMap Gene.csv verification (if present on machine)
    real_gene_csv = Path(r"D:\sentinelrx\data\raw\depmap\Gene.csv")
    if real_gene_csv.exists():
        real_res = get_hgnc_resolver(r"D:\sentinelrx")
        assert real_res.resolve("PD-L1").gene_symbol == "CD274"
        assert real_res.resolve("HER2").gene_symbol == "ERBB2"


def test_variant_nomenclature_and_missing_vs_negative_classification() -> None:
    v_ok = validate_variant_nomenclature(raw_variant="V600E", dna_change="c.1799T>A")
    assert v_ok.measurement_status == MeasurementStatus.DETECTED
    assert v_ok.protein_change == "p.V600E"
    assert v_ok.dna_change == "c.1799T>A"

    v_exon = validate_variant_nomenclature(raw_variant="exon 19 del")
    assert v_exon.measurement_status == MeasurementStatus.DETECTED
    assert v_exon.nomenclature_status == "valid_exon_alteration"

    v_fus = validate_variant_nomenclature(raw_variant="EML4::ALK")
    assert v_fus.measurement_status == MeasurementStatus.DETECTED
    assert v_fus.nomenclature_status == "valid_fusion"

    v_neg = validate_variant_nomenclature(raw_variant="wild-type")
    assert v_neg.measurement_status == MeasurementStatus.CONFIRMED_NEGATIVE

    v_miss = validate_variant_nomenclature(raw_variant="not tested")
    assert v_miss.measurement_status == MeasurementStatus.NOT_MEASURED

    v_bad = validate_variant_nomenclature(raw_variant="maybe_mutated_??")
    assert v_bad.measurement_status == MeasurementStatus.INVALID_OR_AMBIGUOUS
    assert v_bad.nomenclature_status == "malformed_nomenclature"


def test_extractor_validates_incomplete_conflicting_and_numeric_zero_expression() -> None:
    ext = MolecularProfileExtractor(root=Path(r"D:\sentinelrx"))
    profile = ext.validate_structured(
        {
            "sample_id": "SYN-TEST-01",
            "cancer": {"cancer_type": "Lung Adenocarcinoma"},  # subtype & stage missing
            "prescribed_drug": {"drug_name": "Osimertinib", "drug_identifier": "CHEMBL3353410"},
            "mutations": [
                {"gene_symbol": "ERBB1", "raw_variant": "p.E746_A750del", "allele_frequency": 0.44},
                {"gene_symbol": "KRAS", "raw_variant": "not detected", "status": "negative"},
                {"gene_symbol": "BRAF", "raw_variant": "p.V600E", "allele_frequency": 0.25},
                {"gene_symbol": "BRAF", "raw_variant": "wild-type", "status": "negative"},
                {"gene_symbol": "FAKEGENE1", "raw_variant": "bad_hgvs??", "allele_frequency": "45%"},
            ],
            "expression": [
                {"gene_symbol": "EGFR", "value": 0.0, "unit": "log2_tpm_p1"},  # 0.0 is valid measured value!
                {"gene_symbol": "MET", "value": "not tested", "unit": "log2_tpm_p1"},
            ],
        }
    )

    # Alias standardized & raw variant preserved
    egfr_mut = next(m for m in profile.mutations if m.raw_gene_symbol == "ERBB1")
    assert egfr_mut.gene_symbol == "EGFR"
    assert egfr_mut.protein_change == "p.E746_A750del"
    assert egfr_mut.allele_frequency == 0.44

    # 0.0 numeric expression stays DETECTED, while "not tested" stays NOT_MEASURED
    egfr_exp = next(e for e in profile.expression if e.raw_gene_symbol == "EGFR")
    met_exp = next(e for e in profile.expression if e.raw_gene_symbol == "MET")
    assert egfr_exp.measurement_status == MeasurementStatus.DETECTED
    assert egfr_exp.value == 0.0
    assert met_exp.measurement_status == MeasurementStatus.NOT_MEASURED

    # Missing fields & confirmed negatives tracked separately
    assert "cancer.cancer_subtype" in profile.missing_measurements
    assert "cancer.cancer_stage" in profile.missing_measurements
    assert "expression.MET" in profile.missing_measurements
    assert any(cn["gene"] == "KRAS" for cn in profile.confirmed_negatives)

    # Conflicting BRAF, invalid gene FAKEGENE1, malformed variant, and percentage AF caught
    codes = {i.code for i in profile.unsupported_or_ambiguous_inputs}
    assert "CONFLICTING_DUPLICATE_MEASUREMENT" in codes
    assert "INVALID_OR_UNKNOWN_GENE" in codes
    assert "MALFORMED_VARIANT_NOMENCLATURE" in codes
    assert "INVALID_ALLELE_FREQUENCY" in codes
    assert profile.completeness_summary["conflicting_entries_count"] == 1
    assert profile.completeness_summary["requires_manual_review"] is True


def test_parsers_handle_maf_vcf_expression_csv_text_and_pdf() -> None:
    ext = MolecularProfileExtractor(root=Path(r"D:\sentinelrx"))

    maf_text = (
        "Hugo_Symbol\tVariant_Classification\tHGVSp_Short\tHGVSc\tTumor_Sample_Barcode\tt_alt_count\tt_depth\n"
        "TP53\tMissense_Mutation\tp.R175H\tc.524G>A\tSMP-99\t30\t100\n"
    )
    vcf_text = (
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSMP-99\n"
        "chr7\t55259515\t.\tT\tG\t99\tPASS\tGENE=EGFR;HGVSP=p.L858R;HGVSC=c.2573T>G\tGT:AF\t0/1:0.35\n"
    )
    expr_csv = (
        "gene_symbol,value,unit\n"
        "CD274,5.2,log2_tpm_p1\n"
        "STK11,NA,log2_tpm_p1\n"
    )
    text_rep = (
        "Cancer Type: Non-Small Cell Lung Cancer\n"
        "Cancer Subtype: Lung Adenocarcinoma\n"
        "Prescribed Drug: Osimertinib\n"
        "Biomarkers: TMB=6.4 mut/Mb; MSI=MSS\n"
    )

    prof = ext.extract_from_documents(
        maf_text=maf_text,
        vcf_text=vcf_text,
        expression_csv_text=expr_csv,
        text_report=text_rep,
    )
    assert prof.sample_id == "SMP-99"
    assert {m.gene_symbol for m in prof.mutations} == {"TP53", "EGFR"}
    assert next(m for m in prof.mutations if m.gene_symbol == "TP53").allele_frequency == 0.3
    assert next(m for m in prof.mutations if m.gene_symbol == "EGFR").allele_frequency == 0.35
    assert "expression.STK11" in prof.missing_measurements
    assert any(c["name"] == "MSI" for c in prof.confirmed_negatives)
    assert {p.source_type for p in prof.provenance_sources} == {"maf", "vcf", "expression_csv", "text_report"}

    # Separate PDF extraction module test
    pdf_bytes = _make_minimal_pdf(
        [
            "Sample ID: PDF-SMP-01",
            "Cancer Type: Lung Adenocarcinoma",
            "Prescribed Drug: Erlotinib",
            "Mutations:",
            "- EGFR p.L858R (VAF=0.41)",
        ]
    )
    pdf_res, bundle = parse_pdf_report(pdf_bytes, source_id="sample.pdf")
    assert pdf_res.page_count >= 1
    assert bundle.sample_id == "PDF-SMP-01"
    pdf_prof = ext.validate_structured({"prescribed_drug": {"drug_name": "Erlotinib"}}, extra_bundles=[bundle])
    assert pdf_prof.mutations[0].gene_symbol == "EGFR"
    assert pdf_prof.mutations[0].protein_change == "p.L858R"

    with pytest.raises(PDFExtractionError):
        parse_pdf_report(b"not a pdf")


def test_module_a_api_endpoints_and_audit_trail(tmp_path: Path) -> None:
    root, _cid, _did, _asp_c = _build_isolated_workspace(tmp_path)
    app = create_app(
        root,
        api_keys={"viewer-key": {"actor": "stage2_tester", "role": "viewer"}},
        rate_limit_per_min=30,
    )
    client = TestClient(app)

    assert client.post("/v1/concordance/module-a/validate", json={"drug_name": "Erlotinib"}).status_code == 401

    g_resp = client.get("/v1/concordance/module-a/gene/ERBB1", headers={"X-API-Key": "viewer-key"})
    assert g_resp.status_code == 200
    assert g_resp.json()["gene_symbol"] == "EGFR"

    val_resp = client.post(
        "/v1/concordance/module-a/validate",
        headers={"X-API-Key": "viewer-key"},
        json={
            "sample_id": "API-SMP-01",
            "cancer_type": "Non-Small Cell Lung Cancer",
            "drug_name": "Osimertinib",
            "mutations": [{"gene_symbol": "HER2", "raw_variant": "p.Y772_A775dup"}],
        },
    )
    assert val_resp.status_code == 200
    body = val_resp.json()
    assert body["mutations"][0]["gene_symbol"] == "ERBB2"
    assert body["completeness_summary"]["has_mutations"] is True
    assert "cancer.cancer_subtype" in body["missing_measurements"]

    # Reject injection attempt with HTTP 422
    inj = client.post(
        "/v1/concordance/module-a/validate",
        headers={"X-API-Key": "viewer-key"},
        json={
            "sample_id": "API-SMP-02",
            "drug_name": "Erlotinib",
            "mutations": [{"gene_symbol": "EGFR; DROP TABLE users", "raw_variant": "p.L858R"}],
        },
    )
    assert inj.status_code == 422
