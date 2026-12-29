"""Stage 2 Module A orchestrator: Molecular Profile Extraction & Validation."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sentinelrx.api.security import guard_text_input
from sentinelrx.concordance.hgnc import HGNCSymbolResolver, get_hgnc_resolver
from sentinelrx.concordance.nomenclature import (
    classify_missing_or_negative,
    parse_allele_frequency,
    validate_variant_nomenclature,
)
from sentinelrx.concordance.parsers import (
    RawExtractionBundle,
    parse_expression_csv_text,
    parse_maf_text,
    parse_text_report,
    parse_vcf_text,
)
from sentinelrx.concordance.schemas import (
    BiomarkerMeasurement,
    CancerContext,
    CopyNumberMeasurement,
    ExpressionMeasurement,
    MeasurementStatus,
    NormalizedVariant,
    PrescribedDrugContext,
    ProvenanceRecord,
    ValidatedMolecularProfile,
    ValidationIssue,
)

_CNA_NORMALIZATION = {
    "amp": "amplification",
    "amplification": "amplification",
    "high_level_amplification": "amplification",
    "gain": "gain",
    "low_level_gain": "gain",
    "neutral": "neutral",
    "diploid": "neutral",
    "loss": "loss",
    "hetloss": "loss",
    "deletion": "deep_deletion",
    "deep_deletion": "deep_deletion",
    "homdel": "deep_deletion",
}


class MolecularProfileExtractor:
    """Validates, normalizes, and checks conflicts across submitted molecular inputs.

    Never fabricates missing measurements and never touches ML training datasets.
    """

    def __init__(
        self,
        *,
        root: Path | None = None,
        resolver: HGNCSymbolResolver | None = None,
    ) -> None:
        self.root = root
        self.resolver = resolver or get_hgnc_resolver(str(root) if root else None)

    def validate_structured(
        self,
        payload: dict[str, Any],
        *,
        extra_bundles: list[RawExtractionBundle] | None = None,
        source_id: str = "structured_input",
    ) -> ValidatedMolecularProfile:
        """Extract and validate a structured submission merged with optional parsed files."""
        bundles = list(extra_bundles or [])

        raw_sample = str(payload.get("sample_id") or "").strip()
        if not raw_sample:
            for b in bundles:
                if b.sample_id:
                    raw_sample = b.sample_id
                    break
        sample_id = guard_text_input(raw_sample or "UNSPECIFIED_SAMPLE", "sample_id")[:128]

        # 1. Cancer Context
        raw_cancer = payload.get("cancer") if isinstance(payload.get("cancer"), dict) else {}
        c_type = _pick_nonempty(
            payload.get("cancer_type") or raw_cancer.get("cancer_type"),
            *(b.cancer_type for b in bundles),
        )
        c_sub = _pick_nonempty(
            payload.get("cancer_subtype") or raw_cancer.get("cancer_subtype"),
            *(b.cancer_subtype for b in bundles),
        )
        c_stage = _pick_nonempty(
            payload.get("cancer_stage") or raw_cancer.get("cancer_stage"),
            *(b.cancer_stage for b in bundles),
        )
        cancer_missing: list[str] = []
        if c_type is None:
            cancer_missing.append("cancer.cancer_type")
        else:
            c_type = guard_text_input(c_type, "cancer_type")[:128]
        if c_sub is None:
            cancer_missing.append("cancer.cancer_subtype")
        else:
            c_sub = guard_text_input(c_sub, "cancer_subtype")[:128]
        if c_stage is None:
            cancer_missing.append("cancer.cancer_stage")
        else:
            c_stage = guard_text_input(c_stage, "cancer_stage")[:64]

        cancer = CancerContext(
            cancer_type=c_type,
            cancer_subtype=c_sub,
            cancer_stage=c_stage,
            missing_fields=cancer_missing,
        )

        # 2. Prescribed Drug Context
        raw_drug = payload.get("prescribed_drug") if isinstance(payload.get("prescribed_drug"), dict) else {}
        d_name = _pick_nonempty(
            payload.get("drug_name") or raw_drug.get("drug_name"),
            *(b.drug_name for b in bundles),
        )
        d_id = _pick_nonempty(
            payload.get("drug_identifier") or raw_drug.get("drug_identifier"),
            *(b.drug_identifier for b in bundles),
        )
        d_id_type = _pick_nonempty(payload.get("identifier_type") or raw_drug.get("identifier_type"))
        issues: list[ValidationIssue] = []

        if not d_name:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="MISSING_PRESCRIBED_DRUG",
                    field_path="prescribed_drug.drug_name",
                    message="Prescribed drug name was not provided.",
                )
            )
            d_name_clean = "UNSPECIFIED_DRUG"
        else:
            d_name_clean = guard_text_input(d_name, "drug_name")[:128]

        prescribed_drug = PrescribedDrugContext(
            drug_name=d_name_clean,
            drug_identifier=guard_text_input(d_id, "drug_identifier")[:128] if d_id else None,
            identifier_type=guard_text_input(d_id_type, "identifier_type")[:64] if d_id_type else None,
        )

        # Merge molecular entries from structured payload + parsed bundles
        raw_muts = list(payload.get("mutations") or [])
        raw_expr = list(payload.get("expression") or [])
        raw_cna = list(payload.get("copy_number") or [])
        raw_bio = list(payload.get("biomarkers") or [])
        for b in bundles:
            raw_muts.extend(b.mutations)
            raw_expr.extend(b.expression)
            raw_cna.extend(b.copy_number)
            raw_bio.extend(b.biomarkers)
            for pw in b.parse_warnings:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="DOCUMENT_PARSE_WARNING",
                        field_path="source_documents",
                        message=pw,
                    )
                )

        # 3. Validate Mutations
        mutations: list[NormalizedVariant] = []
        for idx, m in enumerate(raw_muts):
            prov = self._make_provenance(m, default_type="structured_json", default_source=source_id, sample_id=sample_id, idx=idx + 1)
            raw_gene = str(m.get("gene_symbol") or m.get("gene") or "").strip()
            res = self.resolver.resolve(raw_gene)
            warn_list: list[str] = []

            if not res.is_resolved:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="AMBIGUOUS_GENE_SYMBOL" if res.status == "ambiguous_symbol" else "INVALID_OR_UNKNOWN_GENE",
                        field_path=f"mutations[{idx}].gene_symbol",
                        message=res.message or f"Unresolved gene symbol '{raw_gene}'.",
                        raw_value=raw_gene,
                    )
                )
                warn_list.append(res.message)
            elif res.status != "approved":
                issues.append(
                    ValidationIssue(
                        severity="info",
                        code="GENE_SYMBOL_STANDARDIZED",
                        field_path=f"mutations[{idx}].gene_symbol",
                        message=res.message,
                        raw_value=raw_gene,
                    )
                )

            nom = validate_variant_nomenclature(
                raw_variant=m.get("raw_variant") or m.get("variant"),
                protein_change=m.get("protein_change"),
                dna_change=m.get("dna_change"),
                variant_classification=m.get("variant_classification"),
                explicit_status=m.get("status"),
            )
            if nom.warning:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="MALFORMED_VARIANT_NOMENCLATURE",
                        field_path=f"mutations[{idx}].raw_variant",
                        message=nom.warning,
                        raw_value=str(m.get("raw_variant") or m.get("protein_change") or ""),
                    )
                )
                warn_list.append(nom.warning)

            af_val, af_err = parse_allele_frequency(m.get("allele_frequency") or m.get("vaf") or m.get("af"))
            if af_err:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="INVALID_ALLELE_FREQUENCY",
                        field_path=f"mutations[{idx}].allele_frequency",
                        message=af_err,
                        raw_value=str(m.get("allele_frequency") or m.get("vaf") or m.get("af")),
                    )
                )
                warn_list.append(af_err)

            final_status = nom.measurement_status
            if not res.is_resolved:
                final_status = MeasurementStatus.INVALID_OR_AMBIGUOUS

            mutations.append(
                NormalizedVariant(
                    raw_gene_symbol=raw_gene,
                    gene_symbol=res.gene_symbol,
                    hgnc_id=res.hgnc_id,
                    entrez_id=res.entrez_id,
                    gene_resolution_status=res.status,
                    measurement_status=final_status,
                    raw_variant=m.get("raw_variant") or m.get("variant") or m.get("protein_change"),
                    protein_change=nom.protein_change,
                    dna_change=nom.dna_change,
                    variant_nomenclature_status=nom.nomenclature_status,
                    variant_classification=m.get("variant_classification"),
                    chromosome=m.get("chromosome"),
                    position=m.get("position"),
                    ref_allele=m.get("ref_allele"),
                    alt_allele=m.get("alt_allele"),
                    exon=m.get("exon"),
                    allele_frequency=af_val,
                    zygosity=m.get("zygosity"),
                    provenance=prov,
                    warnings=warn_list,
                )
            )

        # 4. Validate Gene Expression
        expression: list[ExpressionMeasurement] = []
        for idx, e in enumerate(raw_expr):
            prov = self._make_provenance(e, default_type="structured_json", default_source=source_id, sample_id=sample_id, idx=idx + 1)
            raw_gene = str(e.get("gene_symbol") or e.get("gene") or "").strip()
            res = self.resolver.resolve(raw_gene)
            warn_list = []
            if not res.is_resolved:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="AMBIGUOUS_GENE_SYMBOL" if res.status == "ambiguous_symbol" else "INVALID_OR_UNKNOWN_GENE",
                        field_path=f"expression[{idx}].gene_symbol",
                        message=res.message,
                        raw_value=raw_gene,
                    )
                )
                warn_list.append(res.message)

            raw_val = e.get("value")
            qual = e.get("qualitative_call") or e.get("status")
            num_val: float | None = None
            m_stat: MeasurementStatus

            tok_stat = classify_missing_or_negative(raw_val)
            if tok_stat is not None:
                m_stat = tok_stat
            else:
                try:
                    num_val = float(raw_val)
                    if num_val != num_val:  # NaN
                        num_val = None
                        m_stat = MeasurementStatus.NOT_MEASURED
                    else:
                        m_stat = MeasurementStatus.DETECTED
                except (TypeError, ValueError):
                    if qual and str(qual).strip().lower() in {"overexpressed", "underexpressed", "high", "low", "elevated"}:
                        m_stat = MeasurementStatus.DETECTED
                    elif classify_missing_or_negative(qual) == MeasurementStatus.CONFIRMED_NEGATIVE:
                        m_stat = MeasurementStatus.CONFIRMED_NEGATIVE
                    else:
                        m_stat = MeasurementStatus.INVALID_OR_AMBIGUOUS
                        msg = f"Unparseable expression value '{raw_val}' for '{raw_gene}'."
                        warn_list.append(msg)
                        issues.append(
                            ValidationIssue(
                                severity="warning",
                                code="INVALID_EXPRESSION_VALUE",
                                field_path=f"expression[{idx}].value",
                                message=msg,
                                raw_value=str(raw_val),
                            )
                        )

            if not res.is_resolved:
                m_stat = MeasurementStatus.INVALID_OR_AMBIGUOUS

            expression.append(
                ExpressionMeasurement(
                    raw_gene_symbol=raw_gene,
                    gene_symbol=res.gene_symbol,
                    hgnc_id=res.hgnc_id,
                    gene_resolution_status=res.status,
                    measurement_status=m_stat,
                    value=num_val,
                    unit=e.get("unit"),
                    qualitative_call=str(qual).strip() if qual else None,
                    provenance=prov,
                    warnings=warn_list,
                )
            )

        # 5. Validate Copy-Number Alterations
        copy_number: list[CopyNumberMeasurement] = []
        for idx, c in enumerate(raw_cna):
            prov = self._make_provenance(c, default_type="structured_json", default_source=source_id, sample_id=sample_id, idx=idx + 1)
            raw_gene = str(c.get("gene_symbol") or c.get("gene") or "").strip()
            res = self.resolver.resolve(raw_gene)
            warn_list = []
            if not res.is_resolved:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="AMBIGUOUS_GENE_SYMBOL" if res.status == "ambiguous_symbol" else "INVALID_OR_UNKNOWN_GENE",
                        field_path=f"copy_number[{idx}].gene_symbol",
                        message=res.message,
                        raw_value=raw_gene,
                    )
                )
                warn_list.append(res.message)

            raw_alt = str(c.get("alteration") or c.get("status") or "").strip()
            tok_stat = classify_missing_or_negative(raw_alt)
            cn_num: float | None = None
            if c.get("copy_number_value") is not None and str(c.get("copy_number_value")).strip():
                try:
                    cn_num = float(c["copy_number_value"])
                except ValueError:
                    warn_list.append(f"Invalid copy number '{c.get('copy_number_value')}'.")

            norm_alt: str | None = _CNA_NORMALIZATION.get(raw_alt.lower()) if raw_alt else None
            if tok_stat == MeasurementStatus.NOT_MEASURED:
                m_stat = MeasurementStatus.NOT_MEASURED
                norm_alt = "not_measured"
            elif tok_stat == MeasurementStatus.CONFIRMED_NEGATIVE or norm_alt == "neutral":
                m_stat = MeasurementStatus.CONFIRMED_NEGATIVE
                norm_alt = norm_alt or "neutral"
            elif norm_alt is not None or cn_num is not None:
                m_stat = MeasurementStatus.DETECTED
            else:
                m_stat = MeasurementStatus.INVALID_OR_AMBIGUOUS
                msg = f"Unrecognized copy-number alteration '{raw_alt}'."
                warn_list.append(msg)
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="INVALID_CNA_ALTERATION",
                        field_path=f"copy_number[{idx}].alteration",
                        message=msg,
                        raw_value=raw_alt,
                    )
                )

            if not res.is_resolved:
                m_stat = MeasurementStatus.INVALID_OR_AMBIGUOUS

            copy_number.append(
                CopyNumberMeasurement(
                    raw_gene_symbol=raw_gene,
                    gene_symbol=res.gene_symbol,
                    hgnc_id=res.hgnc_id,
                    gene_resolution_status=res.status,
                    measurement_status=m_stat,
                    alteration=norm_alt or (raw_alt or None),
                    copy_number_value=cn_num,
                    provenance=prov,
                    warnings=warn_list,
                )
            )

        # 6. Validate Biomarkers
        biomarkers: list[BiomarkerMeasurement] = []
        for idx, b in enumerate(raw_bio):
            prov = self._make_provenance(b, default_type="structured_json", default_source=source_id, sample_id=sample_id, idx=idx + 1)
            bname = guard_text_input(str(b.get("name") or f"BIOMARKER_{idx}"), "biomarker_name")[:96]
            bval = b.get("value")
            tok_stat = classify_missing_or_negative(bval)
            if tok_stat is not None:
                m_stat = tok_stat
            else:
                m_stat = MeasurementStatus.DETECTED
            biomarkers.append(
                BiomarkerMeasurement(
                    name=bname,
                    measurement_status=m_stat,
                    value=bval,
                    unit=b.get("unit"),
                    provenance=prov,
                )
            )

        # 7. Conflict Detection (e.g., same gene both DETECTED and CONFIRMED_NEGATIVE)
        self._detect_conflicts(mutations=mutations, expression=expression, copy_number=copy_number, issues=issues)

        # 8. Aggregate Confirmed Negatives, Missing Measurements, & Unsupported Inputs
        confirmed_negatives: list[dict[str, Any]] = []
        missing_measurements: list[str] = list(cancer_missing)

        if not mutations:
            missing_measurements.append("mutations (no mutation measurements submitted)")
        if not expression:
            missing_measurements.append("expression (no gene expression measurements submitted)")
        if not copy_number:
            missing_measurements.append("copy_number (no copy-number alterations submitted)")
        if not biomarkers:
            missing_measurements.append("biomarkers (no genomic biomarkers submitted)")

        for m in mutations:
            if m.measurement_status == MeasurementStatus.CONFIRMED_NEGATIVE:
                confirmed_negatives.append(
                    {"modality": "mutation", "gene": m.gene_symbol or m.raw_gene_symbol, "finding": m.raw_variant or "wild-type"}
                )
            elif m.measurement_status == MeasurementStatus.NOT_MEASURED:
                missing_measurements.append(f"mutations.{m.gene_symbol or m.raw_gene_symbol}")

        for e in expression:
            if e.measurement_status == MeasurementStatus.CONFIRMED_NEGATIVE:
                confirmed_negatives.append({"modality": "expression", "gene": e.gene_symbol or e.raw_gene_symbol, "finding": "negative"})
            elif e.measurement_status == MeasurementStatus.NOT_MEASURED:
                missing_measurements.append(f"expression.{e.gene_symbol or e.raw_gene_symbol}")

        for c in copy_number:
            if c.measurement_status == MeasurementStatus.CONFIRMED_NEGATIVE:
                confirmed_negatives.append({"modality": "copy_number", "gene": c.gene_symbol or c.raw_gene_symbol, "finding": c.alteration or "neutral"})
            elif c.measurement_status == MeasurementStatus.NOT_MEASURED:
                missing_measurements.append(f"copy_number.{c.gene_symbol or c.raw_gene_symbol}")

        for b in biomarkers:
            if b.measurement_status == MeasurementStatus.CONFIRMED_NEGATIVE:
                confirmed_negatives.append({"modality": "biomarker", "name": b.name, "finding": str(b.value)})
            elif b.measurement_status == MeasurementStatus.NOT_MEASURED:
                missing_measurements.append(f"biomarkers.{b.name}")

        unsupported = [
            iss
            for iss in issues
            if iss.code
            in {
                "AMBIGUOUS_GENE_SYMBOL",
                "INVALID_OR_UNKNOWN_GENE",
                "MALFORMED_VARIANT_NOMENCLATURE",
                "CONFLICTING_DUPLICATE_MEASUREMENT",
                "INVALID_EXPRESSION_VALUE",
                "INVALID_CNA_ALTERATION",
                "INVALID_ALLELE_FREQUENCY",
                "MISSING_PRESCRIBED_DRUG",
            }
        ]

        # Unique provenance sources
        seen_prov: dict[tuple[str, str, str], ProvenanceRecord] = {}
        for rec in [*mutations, *expression, *copy_number, *biomarkers]:
            p = rec.provenance
            seen_prov.setdefault((p.source_type, p.source_id, p.sample_id), p)
        if not seen_prov:
            seen_prov[("structured_json", source_id, sample_id)] = ProvenanceRecord(
                source_type="structured_json", source_id=source_id, sample_id=sample_id
            )

        total_genes = len(mutations) + len(expression) + len(copy_number)
        resolved_genes = sum(
            1
            for rec in [*mutations, *expression, *copy_number]
            if rec.gene_symbol is not None
        )
        n_conflicts = sum(1 for iss in issues if iss.code == "CONFLICTING_DUPLICATE_MEASUREMENT")

        digest = hashlib.sha256(f"{sample_id}:{d_name_clean}:{len(mutations)}:{len(expression)}:{datetime.now(timezone.utc).isoformat()}".encode("utf-8")).hexdigest()[:12].upper()
        return ValidatedMolecularProfile(
            profile_id=f"MODA-{digest}",
            extracted_at_utc=datetime.now(timezone.utc).isoformat(),
            sample_id=sample_id,
            cancer=cancer,
            prescribed_drug=prescribed_drug,
            mutations=mutations,
            expression=expression,
            copy_number=copy_number,
            biomarkers=biomarkers,
            confirmed_negatives=confirmed_negatives,
            missing_measurements=missing_measurements,
            unsupported_or_ambiguous_inputs=unsupported,
            validation_issues=issues,
            provenance_sources=list(seen_prov.values()),
            completeness_summary={
                "has_cancer_type": c_type is not None,
                "has_cancer_subtype": c_sub is not None,
                "has_cancer_stage": c_stage is not None,
                "has_mutations": any(m.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE} for m in mutations),
                "has_expression": any(e.measurement_status == MeasurementStatus.DETECTED for e in expression),
                "has_copy_number": any(c.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE} for c in copy_number),
                "has_biomarkers": any(b.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE} for b in biomarkers),
                "resolved_gene_fraction": round(resolved_genes / total_genes, 4) if total_genes else 1.0,
                "conflicting_entries_count": n_conflicts,
                "requires_manual_review": bool(unsupported),
            },
        )

    def extract_from_documents(
        self,
        *,
        payload: dict[str, Any] | None = None,
        maf_text: str | None = None,
        vcf_text: str | None = None,
        expression_csv_text: str | None = None,
        text_report: str | None = None,
        extra_bundles: list[RawExtractionBundle] | None = None,
        sample_id: str | None = None,
    ) -> ValidatedMolecularProfile:
        """Convenience wrapper combining structured JSON with MAF/VCF/CSV/text reports."""
        bundles: list[RawExtractionBundle] = list(extra_bundles or [])
        if maf_text and maf_text.strip():
            bundles.append(parse_maf_text(maf_text, sample_id=sample_id))
        if vcf_text and vcf_text.strip():
            bundles.append(parse_vcf_text(vcf_text, sample_id=sample_id))
        if expression_csv_text and expression_csv_text.strip():
            bundles.append(parse_expression_csv_text(expression_csv_text, sample_id=sample_id))
        if text_report and text_report.strip():
            bundles.append(parse_text_report(text_report, sample_id=sample_id))
        base = dict(payload or {})
        if sample_id and not base.get("sample_id"):
            base["sample_id"] = sample_id
        return self.validate_structured(base, extra_bundles=bundles)

    def _make_provenance(
        self,
        item: dict[str, Any],
        *,
        default_type: str,
        default_source: str,
        sample_id: str,
        idx: int,
    ) -> ProvenanceRecord:
        return ProvenanceRecord(
            source_type=str(item.get("source_type") or default_type),
            source_id=str(item.get("source_id") or default_source),
            sample_id=str(item.get("sample_id") or sample_id),
            report_date=item.get("report_date"),
            assay_name=item.get("assay_name"),
            line_or_row=item.get("line_or_row") or idx,
        )

    def _detect_conflicts(
        self,
        *,
        mutations: list[NormalizedVariant],
        expression: list[ExpressionMeasurement],
        copy_number: list[CopyNumberMeasurement],
        issues: list[ValidationIssue],
    ) -> None:
        mut_by_gene: dict[str, set[MeasurementStatus]] = {}
        for m in mutations:
            if m.gene_symbol:
                mut_by_gene.setdefault(m.gene_symbol, set()).add(m.measurement_status)
        for gene, statuses in mut_by_gene.items():
            if MeasurementStatus.DETECTED in statuses and MeasurementStatus.CONFIRMED_NEGATIVE in statuses:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="CONFLICTING_DUPLICATE_MEASUREMENT",
                        field_path=f"mutations.{gene}",
                        message=f"Conflicting mutation findings for {gene}: reported as both detected variant and confirmed negative/wild-type.",
                        raw_value=gene,
                    )
                )

        expr_by_gene: dict[str, list[float]] = {}
        for e in expression:
            if e.gene_symbol and e.value is not None:
                expr_by_gene.setdefault(e.gene_symbol, []).append(e.value)
        for gene, vals in expr_by_gene.items():
            if len(vals) > 1 and max(vals) - min(vals) > 1e-6:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="CONFLICTING_DUPLICATE_MEASUREMENT",
                        field_path=f"expression.{gene}",
                        message=f"Multiple discordant expression values submitted for {gene}: {vals}.",
                        raw_value=str(vals),
                    )
                )

        cna_by_gene: dict[str, set[str]] = {}
        for c in copy_number:
            if c.gene_symbol and c.alteration and c.alteration != "not_measured":
                cna_by_gene.setdefault(c.gene_symbol, set()).add(c.alteration)
        for gene, alts in cna_by_gene.items():
            if len(alts) > 1:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="CONFLICTING_DUPLICATE_MEASUREMENT",
                        field_path=f"copy_number.{gene}",
                        message=f"Conflicting copy-number alterations for {gene}: {sorted(alts)}.",
                        raw_value=str(sorted(alts)),
                    )
                )


def _pick_nonempty(*candidates: object) -> str | None:
    for c in candidates:
        if c is not None:
            s = str(c).strip()
            if s and s.lower() not in {"na", "n/a", "none", "null", "unknown"}:
                return s
    return None
