"""Variant nomenclature validation and missing-vs-negative measurement classification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sentinelrx.concordance.schemas import MeasurementStatus

MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    ".",
    "-",
    "--",
    "not tested",
    "not_tested",
    "not measured",
    "not_measured",
    "not reported",
    "not_reported",
    "unknown",
    "pending",
    "unavailable",
    "not assessed",
}

CONFIRMED_NEGATIVE_TOKENS = {
    "wt",
    "wild-type",
    "wild type",
    "wildtype",
    "negative",
    "neg",
    "not detected",
    "not_detected",
    "none detected",
    "no mutation",
    "no mutations detected",
    "no alteration",
    "absent",
    "undetected",
    "mss",
    "microsatellite stable",
}

# Valid IUPAC 1-letter (ACDEFGHIKLMNPQRSTVWY + U + X + *) and 3-letter amino acids
_AA1 = r"[ACDEFGHIKLMNPQRSTVWYXU\*]"
_AA3 = r"(?:Ala|Arg|Asn|Asp|Cys|Gln|Glu|Gly|His|Ile|Leu|Lys|Met|Phe|Pro|Ser|Thr|Trp|Tyr|Val|Sec|Ter|Stop|\*)"
_AA = rf"(?:{_AA3}|{_AA1})"

_HGVS_P_RE = re.compile(
    rf"^(?:p\.)?("
    rf"{_AA}\d+(?:_{_AA}\d+)?(?:delins{_AA}+|del|ins{_AA}+|dup|fs(?:\*\d+)?|ext(?:\*\d+|\?)?|{_AA}|=)"
    rf"|{_AA}\d+{_AA}"
    rf"|=|\?)$"
)
_HGVS_C_RE = re.compile(
    r"^c\.[*+-]?\d+(?:[+-]\d+)?(?:_[*+-]?\d+(?:[+-]\d+)?)?(?:[ACGT]+>[ACGT]+|del(?:[ACGT]+|\d+)?|ins[ACGT]+|dup[ACGT]*|delins[ACGT]+|inv[ACGT]*)$",
    re.IGNORECASE,
)
_EXON_ALT_RE = re.compile(r"^exon\s*\d+(?:-\d+)?\s*(?:del(?:etion)?|ins(?:ertion)?|skipping|mut(?:ation)?)$", re.IGNORECASE)
_FUSION_RE = re.compile(r"^[A-Za-z0-9\-]+(?:::|-)[A-Za-z0-9\-]+\s*(?:fusion)?$", re.IGNORECASE)
_VALID_MAF_CLASSES = {
    "missense_mutation",
    "nonsense_mutation",
    "frame_shift_del",
    "frame_shift_ins",
    "in_frame_del",
    "in_frame_ins",
    "splice_site",
    "splice_region",
    "nonstop_mutation",
    "translation_start_site",
    "silent",
    "5'flank",
    "3'flank",
    "5'utr",
    "3'utr",
    "intron",
    "igr",
    "rna",
    "lincrna",
    "targeted_region",
    "snv",
    "indel",
    "fusion",
    "rearrangement",
}


@dataclass(frozen=True)
class NomenclatureResult:
    """Validated nomenclature analysis for one submitted alteration/status string."""

    measurement_status: MeasurementStatus
    nomenclature_status: str
    protein_change: str | None = None
    dna_change: str | None = None
    warning: str | None = None


def classify_missing_or_negative(raw: object) -> MeasurementStatus | None:
    """Return NOT_MEASURED or CONFIRMED_NEGATIVE if raw represents a sentinel token, else None."""
    if raw is None:
        return MeasurementStatus.NOT_MEASURED
    s = str(raw).strip()
    low = s.lower()
    if low in MISSING_TOKENS:
        return MeasurementStatus.NOT_MEASURED
    if low in CONFIRMED_NEGATIVE_TOKENS:
        return MeasurementStatus.CONFIRMED_NEGATIVE
    return None


def validate_variant_nomenclature(
    *,
    raw_variant: str | None = None,
    protein_change: str | None = None,
    dna_change: str | None = None,
    variant_classification: str | None = None,
    explicit_status: str | None = None,
) -> NomenclatureResult:
    """Validate and normalize HGVS / exon / fusion nomenclature without inventing data."""
    if explicit_status:
        st = classify_missing_or_negative(explicit_status)
        if st == MeasurementStatus.NOT_MEASURED:
            return NomenclatureResult(st, "not_measured")
        if st == MeasurementStatus.CONFIRMED_NEGATIVE:
            return NomenclatureResult(st, "confirmed_negative_wt")

    candidate = (protein_change or raw_variant or "").strip()
    dna_str = (dna_change or "").strip()

    # Check missing/negative tokens when passed in the variant field itself
    st_cand = classify_missing_or_negative(candidate)
    if st_cand is not None and not dna_str and not (variant_classification and variant_classification.strip()):
        return NomenclatureResult(
            st_cand,
            "not_measured" if st_cand == MeasurementStatus.NOT_MEASURED else "confirmed_negative_wt",
        )

    # Validate HGVS c. notation if provided separately or in raw_variant
    norm_dna: str | None = None
    if dna_str:
        if _HGVS_C_RE.match(dna_str):
            norm_dna = dna_str
        else:
            return NomenclatureResult(
                MeasurementStatus.INVALID_OR_AMBIGUOUS,
                "malformed_nomenclature",
                dna_change=dna_str,
                warning=f"Malformed cDNA HGVS notation '{dna_str}'.",
            )

    if candidate:
        if _HGVS_C_RE.match(candidate):
            return NomenclatureResult(
                MeasurementStatus.DETECTED,
                "valid_hgvs_cdna",
                dna_change=candidate,
            )
        m_p = _HGVS_P_RE.match(candidate)
        if m_p:
            body = m_p.group(1)
            norm_p = body if body.startswith("p.") else f"p.{body}"
            return NomenclatureResult(
                MeasurementStatus.DETECTED,
                "valid_hgvs_protein",
                protein_change=norm_p,
                dna_change=norm_dna,
            )
        if _EXON_ALT_RE.match(candidate):
            return NomenclatureResult(
                MeasurementStatus.DETECTED,
                "valid_exon_alteration",
                protein_change=candidate,
                dna_change=norm_dna,
            )
        if _FUSION_RE.match(candidate):
            return NomenclatureResult(
                MeasurementStatus.DETECTED,
                "valid_fusion",
                protein_change=candidate,
                dna_change=norm_dna,
            )
        return NomenclatureResult(
            MeasurementStatus.INVALID_OR_AMBIGUOUS,
            "malformed_nomenclature",
            dna_change=norm_dna,
            warning=f"Unrecognized or malformed variant nomenclature '{candidate}'.",
        )

    if norm_dna:
        return NomenclatureResult(MeasurementStatus.DETECTED, "valid_hgvs_cdna", dna_change=norm_dna)

    if variant_classification and variant_classification.strip().lower() in _VALID_MAF_CLASSES:
        return NomenclatureResult(MeasurementStatus.DETECTED, "valid_vc_classification")

    if variant_classification and variant_classification.strip():
        return NomenclatureResult(
            MeasurementStatus.INVALID_OR_AMBIGUOUS,
            "malformed_nomenclature",
            warning=f"Unsupported variant classification '{variant_classification}'.",
        )

    return NomenclatureResult(MeasurementStatus.NOT_MEASURED, "not_specified")


def parse_allele_frequency(raw_af: object) -> tuple[float | None, str | None]:
    """Validate VAF/allele frequency strictly in [0.0, 1.0]; never silently rescale guesses."""
    if raw_af is None:
        return None, None
    s = str(raw_af).strip()
    if s.lower() in MISSING_TOKENS:
        return None, None
    if s.endswith("%"):
        return None, f"Allele frequency '{s}' supplied as percent string; expected fraction in [0, 1]."
    try:
        val = float(s)
    except ValueError:
        return None, f"Non-numeric allele frequency '{s}'."
    if not (0.0 <= val <= 1.0):
        return None, f"Allele frequency {val} out of valid [0.0, 1.0] bounds."
    return round(val, 6), None
