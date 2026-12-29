"""Pydantic domain schemas for Stage 2 Module A: Molecular Profile Extraction & Validation."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

RESEARCH_BOUNDARY_NOTICE = (
    "Preclinical/research extraction record only. Does not establish patient drug efficacy, "
    "predict individual patient outcomes, or recommend treatment."
)


class MeasurementStatus(str, Enum):
    """Explicit tri-state + error status separating negative from not-measured results."""

    DETECTED = "detected"
    CONFIRMED_NEGATIVE = "confirmed_negative"
    NOT_MEASURED = "not_measured"
    INVALID_OR_AMBIGUOUS = "invalid_or_ambiguous"


class ProvenanceRecord(BaseModel):
    """Source document and sample-level traceability metadata."""

    source_type: str = Field(..., min_length=1, max_length=64)
    source_id: str = Field(..., min_length=1, max_length=256)
    sample_id: str = Field(..., min_length=1, max_length=128)
    report_date: str | None = Field(default=None, max_length=64)
    assay_name: str | None = Field(default=None, max_length=128)
    line_or_row: int | None = Field(default=None, ge=1)


class CancerContext(BaseModel):
    """Reported cancer classification with explicit tracking of missing attributes."""

    cancer_type: str | None = None
    cancer_subtype: str | None = None
    cancer_stage: str | None = None
    missing_fields: list[str] = Field(default_factory=list)


class PrescribedDrugContext(BaseModel):
    """Prescribed drug specified by user/clinician context (not recommended by SentinelRX)."""

    drug_name: str = Field(..., min_length=1, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    identifier_type: str | None = Field(default=None, max_length=64)


class ValidationIssue(BaseModel):
    """Structured warning/error detected during extraction or validation."""

    severity: str  # "error" | "warning" | "info"
    code: str
    field_path: str
    message: str
    raw_value: str | None = None


class NormalizedVariant(BaseModel):
    """Validated gene mutation / alteration record preserving raw details."""

    raw_gene_symbol: str
    gene_symbol: str | None = None
    hgnc_id: str | None = None
    entrez_id: str | None = None
    gene_resolution_status: str
    measurement_status: MeasurementStatus
    raw_variant: str | None = None
    protein_change: str | None = None
    dna_change: str | None = None
    variant_nomenclature_status: str
    variant_classification: str | None = None
    chromosome: str | None = None
    position: int | None = None
    ref_allele: str | None = None
    alt_allele: str | None = None
    exon: str | None = None
    allele_frequency: float | None = None
    zygosity: str | None = None
    provenance: ProvenanceRecord
    warnings: list[str] = Field(default_factory=list)


class ExpressionMeasurement(BaseModel):
    """Gene expression record explicitly distinguishing missing from numeric values (incl. 0)."""

    raw_gene_symbol: str
    gene_symbol: str | None = None
    hgnc_id: str | None = None
    gene_resolution_status: str
    measurement_status: MeasurementStatus
    value: float | None = None
    unit: str | None = None
    qualitative_call: str | None = None
    provenance: ProvenanceRecord
    warnings: list[str] = Field(default_factory=list)


class CopyNumberMeasurement(BaseModel):
    """Copy-number alteration record."""

    raw_gene_symbol: str
    gene_symbol: str | None = None
    hgnc_id: str | None = None
    gene_resolution_status: str
    measurement_status: MeasurementStatus
    alteration: str | None = None
    copy_number_value: float | None = None
    provenance: ProvenanceRecord
    warnings: list[str] = Field(default_factory=list)


class BiomarkerMeasurement(BaseModel):
    """Genomic biomarker observation (e.g., TMB, MSI, PD-L1, fusions)."""

    name: str
    measurement_status: MeasurementStatus
    value: str | float | None = None
    unit: str | None = None
    provenance: ProvenanceRecord
    warnings: list[str] = Field(default_factory=list)


class ValidatedMolecularProfile(BaseModel):
    """Complete output of Stage 2 Module A extraction and validation."""

    profile_id: str
    schema_version: str = "module_a_v1.0"
    extracted_at_utc: str
    sample_id: str
    cancer: CancerContext
    prescribed_drug: PrescribedDrugContext
    mutations: list[NormalizedVariant] = Field(default_factory=list)
    expression: list[ExpressionMeasurement] = Field(default_factory=list)
    copy_number: list[CopyNumberMeasurement] = Field(default_factory=list)
    biomarkers: list[BiomarkerMeasurement] = Field(default_factory=list)
    confirmed_negatives: list[dict[str, Any]] = Field(default_factory=list)
    missing_measurements: list[str] = Field(default_factory=list)
    unsupported_or_ambiguous_inputs: list[ValidationIssue] = Field(default_factory=list)
    validation_issues: list[ValidationIssue] = Field(default_factory=list)
    provenance_sources: list[ProvenanceRecord] = Field(default_factory=list)
    completeness_summary: dict[str, Any] = Field(default_factory=dict)
    research_boundary_notice: str = RESEARCH_BOUNDARY_NOTICE


class EvidenceCitation(BaseModel):
    """Reference provenance and update date for drug/biomarker claims."""

    source: str
    source_id: str | None = None
    evidence_tier: str  # "established_clinical_evidence" | "preclinical_research_finding"
    publication_or_update_date: str
    summary: str
    reference_url: str | None = None


class DrugTargetInfo(BaseModel):
    """Molecular target standardized against HGNC."""

    gene_symbol: str
    hgnc_id: str | None = None
    entrez_id: str | None = None
    role: str = "primary_target"
    source: str


class BiomarkerAlterationEvidence(BaseModel):
    """Sensitivity- or resistance-associated alteration entry with evidence tier."""

    gene_symbol: str
    alteration: str
    association: str  # "sensitivity_associated" | "resistance_associated" | "context_dependent"
    evidence_tier: str  # "established_clinical_evidence" | "preclinical_research_finding"
    cancer_context: str
    rationale: str
    citations: list[EvidenceCitation] = Field(default_factory=list)


class DrugMechanismEvidence(BaseModel):
    """Module B output summarizing drug identity, targets, mechanism, and biomarker evidence."""

    drug_name: str
    submitted_identifier: str | None = None
    standardized_identifiers: dict[str, str | None] = Field(default_factory=dict)
    chemical_identity_status: str  # "verified_in_registry" | "catalog_only" | "ambiguous_identity" | "unsupported_drug" | "smiles_mismatch"
    canonical_smiles: str | None = None
    inchikey: str | None = None
    target_or_mechanism: str | None = None
    targets: list[DrugTargetInfo] = Field(default_factory=list)
    sensitivity_biomarkers: list[BiomarkerAlterationEvidence] = Field(default_factory=list)
    resistance_biomarkers: list[BiomarkerAlterationEvidence] = Field(default_factory=list)
    evidence_availability: str  # "clinical_and_preclinical" | "preclinical_catalog_only" | "no_curated_biomarker_evidence" | "unsupported_drug"
    matched_patient_alterations: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    research_boundary_notice: str = RESEARCH_BOUNDARY_NOTICE


class PathwayGeneEntry(BaseModel):
    """Reactome pathway annotation with mapped patient and drug-target genes."""

    pathway_id: str
    pathway_name: str
    patient_genes: list[str] = Field(default_factory=list)
    drug_target_genes: list[str] = Field(default_factory=list)
    overlap_genes: list[str] = Field(default_factory=list)
    evidence_codes: list[str] = Field(default_factory=list)
    relationship_role: str  # "drug_mechanism_associated" | "potential_resistance_bypass" | "patient_altered_context"
    biological_relationship: str
    caveat: str


class PathwayMechanismAnalysis(BaseModel):
    """Module C Reactome biological pathway analysis."""

    schema_version: str = "module_c_v1.0"
    reactome_resource_version: str
    mapped_patient_genes: list[str] = Field(default_factory=list)
    unmapped_patient_genes: list[str] = Field(default_factory=list)
    mapped_target_genes: list[str] = Field(default_factory=list)
    mechanism_associated_pathways: list[PathwayGeneEntry] = Field(default_factory=list)
    potential_resistance_pathways: list[PathwayGeneEntry] = Field(default_factory=list)
    other_patient_context_pathways: list[PathwayGeneEntry] = Field(default_factory=list)
    causation_and_activation_caveat: str
    warnings: list[str] = Field(default_factory=list)
