"""Modular parsers for MAF, VCF, expression CSV/TSV, and structured NGS/pathology reports."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any

_REPORT_UNSAFE_RE = re.compile(r"(\bDROP\s+TABLE\b|\bSELECT\s+\*|<script\b|[\x00-\x08\x0b\x0c\x0e-\x1f])", re.IGNORECASE)


@dataclass
class RawExtractionBundle:
    """Intermediate unvalidated records parsed from a source document."""

    sample_id: str | None = None
    report_date: str | None = None
    assay_name: str | None = None
    cancer_type: str | None = None
    cancer_subtype: str | None = None
    cancer_stage: str | None = None
    drug_name: str | None = None
    drug_identifier: str | None = None
    mutations: list[dict[str, Any]] = field(default_factory=list)
    expression: list[dict[str, Any]] = field(default_factory=list)
    copy_number: list[dict[str, Any]] = field(default_factory=list)
    biomarkers: list[dict[str, Any]] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)


def _clean_cell(val: object) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def parse_maf_text(
    text: str,
    *,
    source_id: str = "uploaded.maf",
    sample_id: str | None = None,
) -> RawExtractionBundle:
    """Parse a standard Mutation Annotation Format (MAF) TSV/CSV string."""
    bundle = RawExtractionBundle(sample_id=sample_id)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        bundle.parse_warnings.append(f"Empty MAF document '{source_id}'.")
        return bundle

    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    for row_idx, raw_row in enumerate(reader, start=2):
        row = {str(k).strip().lower(): _clean_cell(v) for k, v in raw_row.items() if k is not None}
        gene = (
            row.get("hugo_symbol")
            or row.get("gene")
            or row.get("gene_symbol")
            or row.get("gene symbol")
            or row.get("symbol")
            or ""
        )
        raw_var_col = (
            row.get("hgvsp_short")
            or row.get("protein_change")
            or row.get("hgvsp")
            or row.get("hgvsc")
            or row.get("dna_change")
            or row.get("variant")
            or row.get("mutation")
            or row.get("alteration")
        )
        if not gene and (row.get("variants") or row.get("molecular_profile") or row.get("name")):
            blob = (row.get("variants") or row.get("molecular_profile") or row.get("name") or "").strip()
            parts = blob.split(None, 1)
            if parts:
                gene = parts[0]
                if len(parts) > 1 and not raw_var_col:
                    raw_var_col = parts[1]
        if not gene and not raw_var_col:
            continue
        bar = row.get("tumor_sample_barcode") or row.get("sample_id") or sample_id or "SAMPLE_UNSPECIFIED"
        if not bundle.sample_id and bar != "SAMPLE_UNSPECIFIED":
            bundle.sample_id = bar

        af = row.get("af") or row.get("vaf") or row.get("t_vaf")
        if af is None and row.get("t_alt_count") and row.get("t_depth"):
            try:
                depth = float(row["t_depth"])
                alt_c = float(row["t_alt_count"])
                if depth > 0:
                    af = str(round(alt_c / depth, 6))
            except ValueError:
                pass

        pos_val: int | None = None
        if row.get("start_position"):
            try:
                pos_val = int(float(row["start_position"]))
            except ValueError:
                bundle.parse_warnings.append(f"MAF row {row_idx}: invalid Start_Position '{row.get('start_position')}'.")

        bundle.mutations.append(
            {
                "gene_symbol": gene,
                "protein_change": row.get("hgvsp_short") or row.get("protein_change") or row.get("hgvsp"),
                "dna_change": row.get("hgvsc") or row.get("dna_change"),
                "raw_variant": raw_var_col,
                "variant_classification": row.get("variant_classification") or row.get("variant_type"),
                "chromosome": row.get("chromosome") or row.get("chrom"),
                "position": pos_val,
                "ref_allele": row.get("reference_allele") or row.get("ref"),
                "alt_allele": row.get("tumor_seq_allele2") or row.get("alt"),
                "exon": row.get("exon_number") or row.get("exon"),
                "allele_frequency": af,
                "status": row.get("status"),
                "sample_id": bar,
                "source_type": "maf",
                "source_id": source_id,
                "line_or_row": row_idx,
            }
        )
    return bundle


def parse_vcf_text(
    text: str,
    *,
    source_id: str = "uploaded.vcf",
    sample_id: str | None = None,
) -> RawExtractionBundle:
    """Parse a VCF v4.x string extracting gene/HGVS annotations and VAF/AF safely."""
    bundle = RawExtractionBundle(sample_id=sample_id)
    header_cols: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("##"):
            continue
        if line.startswith("#CHROM"):
            header_cols = line.lstrip("#").split("\t")
            if len(header_cols) >= 10 and not bundle.sample_id:
                bundle.sample_id = header_cols[9].strip()
            continue

        parts = line.split("\t")
        if len(parts) < 8:
            bundle.parse_warnings.append(f"VCF line {line_no}: fewer than 8 required columns.")
            continue

        chrom, pos_s, _vid, ref, alt, _qual, _flt, info = parts[:8]
        info_map: dict[str, str] = {}
        for item in info.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                info_map[k.strip().upper()] = v.strip()

        gene = info_map.get("GENE") or info_map.get("SYMBOL") or info_map.get("HUGO") or ""
        hgvs_p = info_map.get("HGVSP") or info_map.get("PROTEIN")
        hgvs_c = info_map.get("HGVSC") or info_map.get("CDNA")
        af = info_map.get("AF") or info_map.get("VAF")

        # Check VEP/SnpEff style ANN=Allele|Effect|Impact|Gene|...|HGVS.c|HGVS.p
        if not gene and "ANN" in info_map:
            ann_parts = info_map["ANN"].split(",")[0].split("|")
            if len(ann_parts) >= 4:
                gene = ann_parts[3].strip()
            if len(ann_parts) >= 10 and not hgvs_c:
                hgvs_c = ann_parts[9].strip() or None
            if len(ann_parts) >= 11 and not hgvs_p:
                hgvs_p = ann_parts[10].strip() or None

        # Extract FORMAT/SAMPLE AF if present
        if len(parts) >= 10 and not af:
            fmt_keys = parts[8].split(":")
            smp_vals = parts[9].split(":")
            fmt_map = dict(zip(fmt_keys, smp_vals))
            af = fmt_map.get("AF") or fmt_map.get("VAF")

        pos_int: int | None = None
        try:
            pos_int = int(pos_s)
        except ValueError:
            bundle.parse_warnings.append(f"VCF line {line_no}: non-integer POS '{pos_s}'.")

        bundle.mutations.append(
            {
                "gene_symbol": gene,
                "protein_change": hgvs_p,
                "dna_change": hgvs_c,
                "raw_variant": hgvs_p or hgvs_c or f"{chrom}:{pos_s}{ref}>{alt}",
                "variant_classification": info_map.get("EFFECT") or info_map.get("CONSEQUENCE") or "SNV",
                "chromosome": chrom,
                "position": pos_int,
                "ref_allele": ref,
                "alt_allele": alt,
                "allele_frequency": af,
                "sample_id": bundle.sample_id or "VCF_SAMPLE",
                "source_type": "vcf",
                "source_id": source_id,
                "line_or_row": line_no,
            }
        )
    return bundle


def parse_expression_csv_text(
    text: str,
    *,
    source_id: str = "expression.csv",
    sample_id: str | None = None,
    default_unit: str = "log2_tpm_p1",
) -> RawExtractionBundle:
    """Parse tidy or single-sample CSV/TSV gene-expression measurements."""
    bundle = RawExtractionBundle(sample_id=sample_id)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        bundle.parse_warnings.append(f"Empty expression CSV '{source_id}'.")
        return bundle

    delim = "\t" if "\t" in lines[0] else ","
    reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
    fieldnames = [f.strip().lower() for f in (reader.fieldnames or [])]

    # Tidy format: gene/gene_symbol + value/expression/tpm/z_score
    if any(k in fieldnames for k in ("gene", "gene_symbol", "hugo_symbol", "symbol")):
        for row_idx, raw_row in enumerate(reader, start=2):
            row = {str(k).strip().lower(): _clean_cell(v) for k, v in raw_row.items() if k is not None}
            gene = row.get("gene_symbol") or row.get("gene") or row.get("hugo_symbol") or row.get("symbol") or ""
            raw_val = (
                row.get("value")
                if row.get("value") is not None
                else row.get("expression_value")
                if row.get("expression_value") is not None
                else row.get("expression")
                if row.get("expression") is not None
                else row.get("log2_tpm_p1")
                if row.get("log2_tpm_p1") is not None
                else row.get("tpm")
                if row.get("tpm") is not None
                else row.get("z_score")
            )
            unit = row.get("unit") or default_unit
            smp = row.get("sample_id") or bundle.sample_id or "EXPR_SAMPLE"
            if not bundle.sample_id and smp != "EXPR_SAMPLE":
                bundle.sample_id = smp
            bundle.expression.append(
                {
                    "gene_symbol": gene,
                    "value": raw_val,
                    "unit": unit,
                    "qualitative_call": row.get("qualitative_call") or row.get("status"),
                    "sample_id": smp,
                    "source_type": "expression_csv",
                    "source_id": source_id,
                    "line_or_row": row_idx,
                }
            )
    else:
        # Wide format: first column sample_id, remaining columns gene symbols
        for row_idx, raw_row in enumerate(reader, start=2):
            items = list(raw_row.items())
            if not items:
                continue
            smp = _clean_cell(items[0][1]) or bundle.sample_id or f"SAMPLE_{row_idx}"
            if not bundle.sample_id:
                bundle.sample_id = smp
            for gene_col, val in items[1:]:
                bundle.expression.append(
                    {
                        "gene_symbol": str(gene_col).strip(),
                        "value": _clean_cell(val),
                        "unit": default_unit,
                        "sample_id": smp,
                        "source_type": "expression_csv",
                        "source_id": source_id,
                        "line_or_row": row_idx,
                    }
                )
    return bundle


_KV_LINE_RE = re.compile(r"^([A-Za-z0-9 _/\-]+?)\s*:\s*(.+)$")


def parse_text_report(
    text: str,
    *,
    source_id: str = "report.txt",
    sample_id: str | None = None,
) -> RawExtractionBundle:
    """Parse structured key-value / small pathology & NGS text reports deterministically."""
    if len(text) > 250000:
        raise ValueError("Text report exceeds 250,000 character limit.")
    if _REPORT_UNSAFE_RE.search(text):
        raise ValueError("Rejected unsafe script/SQL pattern or control character in text report.")
    bundle = RawExtractionBundle(sample_id=sample_id)

    section: str | None = None
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        # Detect section headers like "Mutations:" or "[Mutations]"
        clean_head = line.strip("[]: ").lower()
        if clean_head in {"mutations", "gene mutations", "variants", "somatic mutations"}:
            section = "mutations"
            continue
        if clean_head in {"expression", "gene expression"}:
            section = "expression"
            continue
        if clean_head in {"copy number", "copy_number", "cna", "cnv"}:
            section = "copy_number"
            continue
        if clean_head in {"biomarkers", "genomic biomarkers"}:
            section = "biomarkers"
            continue

        # Key: value metadata lines
        m_kv = _KV_LINE_RE.match(line)
        if m_kv and section is None:
            k = m_kv.group(1).strip().lower()
            v = m_kv.group(2).strip()
            if k in {"sample id", "sample_id", "patient/sample id"}:
                bundle.sample_id = v
                continue
            if k in {"report date", "date"}:
                bundle.report_date = v
                continue
            if k in {"assay", "assay name", "panel"}:
                bundle.assay_name = v
                continue
            if k in {"cancer type", "diagnosis", "primary disease"}:
                bundle.cancer_type = v
                continue
            if k in {"cancer subtype", "subtype", "histology"}:
                bundle.cancer_subtype = v
                continue
            if k in {"cancer stage", "stage"}:
                bundle.cancer_stage = v
                continue
            if k in {"prescribed drug", "drug", "drug name"}:
                bundle.drug_name = v
                continue
            if k in {"drug identifier", "drug id", "drug_id"}:
                bundle.drug_identifier = v
                continue
            if k in {"mutations", "gene mutations", "variants"}:
                for item in [x.strip() for x in v.split(";") if x.strip()]:
                    toks = item.split(None, 1)
                    bundle.mutations.append(
                        {
                            "gene_symbol": toks[0],
                            "raw_variant": toks[1] if len(toks) > 1 else None,
                            "source_type": "text_report",
                            "source_id": source_id,
                            "line_or_row": line_no,
                        }
                    )
                continue
            if k in {"biomarkers", "genomic biomarkers"}:
                for item in [x.strip() for x in v.split(";") if x.strip()]:
                    if "=" in item:
                        bk, bv = item.split("=", 1)
                    elif " " in item:
                        bk, bv = item.split(" ", 1)
                    else:
                        bk, bv = item, "detected"
                    bundle.biomarkers.append(
                        {
                            "name": bk.strip(),
                            "value": bv.strip(),
                            "source_type": "text_report",
                            "source_id": source_id,
                            "line_or_row": line_no,
                        }
                    )
                continue

        # Bullet or section item lines: "- EGFR p.L858R (VAF=0.38)" or "ERBB2: amplification (CN=6.2)"
        clean_item = line.lstrip("-*• ").strip()
        if section == "mutations":
            vaf_m = re.search(r"\b(?:VAF|AF)\s*[=:]\s*([0-9.%+-]+)", clean_item, re.IGNORECASE)
            af_val = vaf_m.group(1) if vaf_m else None
            stripped = re.sub(r"\(.*?\)", "", clean_item).strip()
            toks = re.split(r"[\s:]+", stripped, maxsplit=1)
            bundle.mutations.append(
                {
                    "gene_symbol": toks[0],
                    "raw_variant": toks[1].strip() if len(toks) > 1 else None,
                    "allele_frequency": af_val,
                    "source_type": "text_report",
                    "source_id": source_id,
                    "line_or_row": line_no,
                }
            )
        elif section == "expression":
            parts = [p.strip() for p in re.split(r"[:=\s]+", clean_item) if p.strip()]
            bundle.expression.append(
                {
                    "gene_symbol": parts[0] if parts else "",
                    "value": parts[1] if len(parts) > 1 else None,
                    "unit": parts[2] if len(parts) > 2 else "reported",
                    "source_type": "text_report",
                    "source_id": source_id,
                    "line_or_row": line_no,
                }
            )
        elif section == "copy_number":
            cn_m = re.search(r"\bCN\s*[=:]\s*([0-9.-]+)", clean_item, re.IGNORECASE)
            stripped = re.sub(r"\(.*?\)", "", clean_item).strip()
            parts = [p.strip() for p in re.split(r"[:=\s]+", stripped, maxsplit=1) if p.strip()]
            bundle.copy_number.append(
                {
                    "gene_symbol": parts[0] if parts else "",
                    "alteration": parts[1] if len(parts) > 1 else None,
                    "copy_number_value": cn_m.group(1) if cn_m else None,
                    "source_type": "text_report",
                    "source_id": source_id,
                    "line_or_row": line_no,
                }
            )
        elif section == "biomarkers":
            if ":" in clean_item:
                bk, bv = clean_item.split(":", 1)
            elif "=" in clean_item:
                bk, bv = clean_item.split("=", 1)
            else:
                bk, bv = clean_item, "not_measured"
            bundle.biomarkers.append(
                {
                    "name": bk.strip(),
                    "value": bv.strip(),
                    "source_type": "text_report",
                    "source_id": source_id,
                    "line_or_row": line_no,
                }
            )
    return bundle
