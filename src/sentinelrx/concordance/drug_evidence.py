"""Stage 3 Module B: Drug Mechanism & Molecular Evidence Retriever."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from sentinelrx.api.security import guard_text_input
from sentinelrx.concordance.evidence_kb import DRUG_BIOMARKER_KB
from sentinelrx.concordance.hgnc import HGNCSymbolResolver, get_hgnc_resolver
from sentinelrx.concordance.schemas import (
    BiomarkerAlterationEvidence,
    DrugMechanismEvidence,
    DrugTargetInfo,
    EvidenceCitation,
    MeasurementStatus,
    ValidatedMolecularProfile,
)
from sentinelrx.security.compound import canonicalize_smiles


@dataclass(frozen=True)
class _CatalogDrugRecord:
    source: str
    drug_name: str
    drug_id: str | None
    synonyms: tuple[str, ...]
    targets: tuple[str, ...]
    target_pathway: str | None
    mechanism: str | None
    smiles: str | None
    inchikey: str | None
    chembl_id: str | None
    pubchem_cid: str | None
    in_verified_registry: bool


def _split_tokens(raw: object, sep_regex: str = r"[,;|]") -> tuple[str, ...]:
    if raw is None or pd.isna(raw):
        return ()
    import re

    out = []
    for tok in re.split(sep_regex, str(raw)):
        t = tok.strip()
        if t and t.lower() not in {"nan", "none", "unk"}:
            out.append(t)
    return tuple(out)


@lru_cache(maxsize=4)
def _load_local_drug_catalog(root_str: str) -> list[_CatalogDrugRecord]:
    root = Path(root_str)
    records: list[_CatalogDrugRecord] = []
    reg_by_name: dict[str, dict[str, Any]] = {}
    reg_by_id: dict[str, dict[str, Any]] = {}

    reg_path = root / "data" / "processed" / "compound_registry.parquet"
    if reg_path.exists():
        reg_df = pd.read_parquet(reg_path)
        for _, r in reg_df[reg_df["registry_verified"].astype(bool)].iterrows():
            rec = {
                "drug_id": str(r["drug_id"]),
                "drug_name": str(r["drug_name"]).strip(),
                "canonical_smiles": str(r["canonical_smiles"]),
                "inchikey": str(r["inchikey"]),
            }
            reg_by_name[rec["drug_name"].lower()] = rec
            reg_by_id[rec["drug_id"].upper()] = rec

    sc_csv = root / "data" / "raw" / "gdsc" / "screened_compounds_rel_8.4.csv"
    if sc_csv.exists():
        sc_df = pd.read_csv(sc_csv)
        for _, r in sc_df.iterrows():
            dname = str(r["DRUG_NAME"]).strip()
            did = f"GDSC2:{int(r['DRUG_ID'])}"
            reg_hit = reg_by_id.get(did.upper())
            fallback_hit = reg_by_name.get(dname.lower())
            records.append(
                _CatalogDrugRecord(
                    source="GDSC2 screened_compounds_rel_8.4.csv",
                    drug_name=dname,
                    drug_id=did,
                    synonyms=_split_tokens(r.get("SYNONYMS")),
                    targets=_split_tokens(r.get("TARGET")),
                    target_pathway=str(r["TARGET_PATHWAY"]).strip() if pd.notna(r.get("TARGET_PATHWAY")) else None,
                    mechanism=str(r["TARGET_PATHWAY"]).strip() if pd.notna(r.get("TARGET_PATHWAY")) else None,
                    smiles=(reg_hit or fallback_hit or {}).get("canonical_smiles"),
                    inchikey=(reg_hit or fallback_hit or {}).get("inchikey"),
                    chembl_id=None,
                    pubchem_cid=None,
                    in_verified_registry=reg_hit is not None,
                )
            )

    pc_csv = root / "data" / "raw" / "depmap" / "PortalCompounds.csv"
    if pc_csv.exists():
        pc_df = pd.read_csv(
            pc_csv,
            usecols=[
                "CompoundID",
                "CompoundName",
                "GeneSymbolOfTargets",
                "TargetOrMechanism",
                "ChEMBLID",
                "InChIKey",
                "PubChemCID",
                "SMILES",
                "Synonyms",
            ],
            low_memory=False,
        )
        for _, r in pc_df.dropna(subset=["CompoundName"]).iterrows():
            dname = str(r["CompoundName"]).strip()
            reg_hit = reg_by_name.get(dname.lower())
            pcid = str(int(r["PubChemCID"])) if pd.notna(r.get("PubChemCID")) else None
            chembl = str(r["ChEMBLID"]).strip() if pd.notna(r.get("ChEMBLID")) else None
            records.append(
                _CatalogDrugRecord(
                    source="DepMap PortalCompounds.csv",
                    drug_name=dname,
                    drug_id=str(r["CompoundID"]).strip(),
                    synonyms=_split_tokens(r.get("Synonyms")),
                    targets=_split_tokens(r.get("GeneSymbolOfTargets"), sep_regex=r"[;,]"),
                    target_pathway=None,
                    mechanism=str(r["TargetOrMechanism"]).strip() if pd.notna(r.get("TargetOrMechanism")) else None,
                    smiles=str(r["SMILES"]).strip() if pd.notna(r.get("SMILES")) else (reg_hit["canonical_smiles"] if reg_hit else None),
                    inchikey=str(r["InChIKey"]).strip() if pd.notna(r.get("InChIKey")) else (reg_hit["inchikey"] if reg_hit else None),
                    chembl_id=chembl,
                    pubchem_cid=pcid,
                    in_verified_registry=reg_hit is not None,
                )
            )
    return records


class DrugEvidenceAnalyzer:
    """Module B: Retrieves verified targets, chemical identity, and sensitivity/resistance evidence."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        resolver: HGNCSymbolResolver | None = None,
    ) -> None:
        self.root = root or Path(__file__).resolve().parents[3]
        self.resolver = resolver or get_hgnc_resolver(str(self.root))
        self.catalog = _load_local_drug_catalog(str(self.root))

    def analyze_drug(
        self,
        *,
        drug_name: str,
        drug_identifier: str | None = None,
        submitted_smiles: str | None = None,
        profile: ValidatedMolecularProfile | None = None,
    ) -> DrugMechanismEvidence:
        """Analyze drug targets, chemical identity, and biomarker associations locally."""
        clean_name = guard_text_input(drug_name, "drug_name")
        clean_id = guard_text_input(drug_identifier, "drug_identifier") if drug_identifier else None
        q_low = clean_name.lower()

        # Optional SMILES verification if caller passed one
        sub_canon: str | None = None
        sub_ik: str | None = None
        warnings: list[str] = []
        if submitted_smiles:
            sub_canon, sub_ik, smi_err = canonicalize_smiles(submitted_smiles)
            if smi_err:
                warnings.append(smi_err)

        # Match local catalogs by exact name, ID, ChEMBL, PubChem, or synonym
        name_hits: list[_CatalogDrugRecord] = []
        id_hits: list[_CatalogDrugRecord] = []
        syn_hits: list[_CatalogDrugRecord] = []

        for rec in self.catalog:
            if rec.drug_name.lower() == q_low:
                name_hits.append(rec)
            elif any(s.lower() == q_low for s in rec.synonyms):
                syn_hits.append(rec)
            if clean_id:
                id_u = clean_id.upper()
                if (
                    (rec.drug_id and rec.drug_id.upper() == id_u)
                    or (rec.chembl_id and rec.chembl_id.upper() == id_u)
                    or (rec.pubchem_cid and rec.pubchem_cid == clean_id)
                ):
                    id_hits.append(rec)

        matched_records = name_hits or id_hits or syn_hits

        # Check for ambiguous identity across distinct canonical drug names or InChIKeys
        distinct_names = sorted({r.drug_name.lower() for r in matched_records})
        distinct_iks = sorted({r.inchikey for r in matched_records if r.inchikey})

        kb_key: str | None = None
        if q_low in DRUG_BIOMARKER_KB:
            kb_key = q_low
        else:
            for k, entry in DRUG_BIOMARKER_KB.items():
                if any(s.lower() == q_low for s in entry.get("synonyms", [])):
                    kb_key = k
                    break

        if not matched_records and kb_key is None:
            warnings.append(f"Prescribed drug '{clean_name}' was not found in local GDSC2, DepMap PortalCompounds, or curated evidence KB.")
            return DrugMechanismEvidence(
                drug_name=clean_name,
                submitted_identifier=clean_id,
                standardized_identifiers={},
                chemical_identity_status="unsupported_drug",
                canonical_smiles=sub_canon,
                inchikey=sub_ik,
                evidence_availability="unsupported_drug",
                warnings=warnings,
            )

        # Ambiguity check (e.g., synonym hitting >1 distinct compounds in PortalCompounds)
        ambiguous = len(distinct_names) > 1 or len(distinct_iks) > 1
        if ambiguous and not name_hits:
            warnings.append(
                f"Ambiguous compound match for '{clean_name}': multiple distinct catalog entries matched ({', '.join(distinct_names[:4])})."
            )

        # Synthesize chemical identity & standardized identifiers
        in_reg = any(r.in_verified_registry for r in matched_records)
        cat_smiles = next((r.smiles for r in matched_records if r.smiles), None)
        cat_ik = next((r.inchikey for r in matched_records if r.inchikey), None)
        chembl_id = next((r.chembl_id for r in matched_records if r.chembl_id), None)
        pubchem_cid = next((r.pubchem_cid for r in matched_records if r.pubchem_cid), None)
        gdsc_id = next(
            (r.drug_id for r in matched_records if r.in_verified_registry and r.drug_id and r.drug_id.startswith("GDSC2:")),
            next((r.drug_id for r in matched_records if r.drug_id and r.drug_id.startswith("GDSC2:")), None),
        )

        chem_status = "verified_in_registry" if in_reg else "catalog_only"
        if ambiguous and not name_hits:
            chem_status = "ambiguous_identity"
        elif sub_ik and cat_ik and sub_ik != cat_ik:
            chem_status = "smiles_mismatch"
            warnings.append(f"Submitted SMILES InChIKey '{sub_ik}' does not match catalog InChIKey '{cat_ik}'.")

        # Targets standardized via HGNC
        raw_targets: list[tuple[str, str]] = []
        for r in matched_records:
            for t in r.targets:
                raw_targets.append((t, r.source))
        if kb_key:
            for t in DRUG_BIOMARKER_KB[kb_key]["targets"]:
                raw_targets.append((t, "Curated Biomarker KB"))

        seen_targets: dict[str, DrugTargetInfo] = {}
        for raw_t, src in raw_targets:
            # Skip non-gene labels like "DNA" unless recognized
            if not raw_t or raw_t.upper() in {"DNA", "RNA", "PROTEASOME", "MICROTUBULES", "HDAC", "PI3K"}:
                continue
            try:
                res = self.resolver.resolve(raw_t)
            except Exception:
                continue
            std_sym = res.gene_symbol or raw_t
            if std_sym not in seen_targets:
                seen_targets[std_sym] = DrugTargetInfo(
                    gene_symbol=std_sym,
                    hgnc_id=res.hgnc_id,
                    entrez_id=res.entrez_id,
                    source=src,
                )

        # Target/mechanism description
        mech_parts = []
        if kb_key:
            mech_parts.append(DRUG_BIOMARKER_KB[kb_key]["mechanism"])
        for r in matched_records:
            if r.mechanism and r.mechanism not in mech_parts:
                mech_parts.append(r.mechanism)
        mechanism_str = "; ".join(mech_parts) if mech_parts else None

        # Curated biomarker associations & citations
        sens_list: list[BiomarkerAlterationEvidence] = []
        res_list: list[BiomarkerAlterationEvidence] = []
        all_citations: list[EvidenceCitation] = []
        seen_cites: set[tuple[str, str | None]] = set()

        for r in matched_records:
            cid_key = (r.source, r.drug_id)
            if cid_key not in seen_cites:
                seen_cites.add(cid_key)
                all_citations.append(
                    EvidenceCitation(
                        source=r.source,
                        source_id=r.drug_id,
                        evidence_tier="preclinical_research_finding",
                        publication_or_update_date="2026-12-10",
                        summary=f"Targets: {', '.join(r.targets) or 'unannotated'}; pathway/mechanism: {r.mechanism or 'unannotated'}.",
                    )
                )

        if kb_key:
            for item in DRUG_BIOMARKER_KB[kb_key]["biomarkers"]:
                cites = [EvidenceCitation(**c) for c in item["citations"]]
                for c in cites:
                    k = (c.source, c.source_id)
                    if k not in seen_cites:
                        seen_cites.add(k)
                        all_citations.append(c)
                entry = BiomarkerAlterationEvidence(
                    gene_symbol=item["gene_symbol"],
                    alteration=item["alteration"],
                    association=item["association"],
                    evidence_tier=item["evidence_tier"],
                    cancer_context=item["cancer_context"],
                    rationale=item["rationale"],
                    citations=cites,
                )
                if item["association"] == "sensitivity_associated":
                    sens_list.append(entry)
                else:
                    res_list.append(entry)

        # Compare against Module A validated patient alterations if provided
        matched_patient: list[dict[str, Any]] = []
        if profile is not None and kb_key:
            kb_entries = DRUG_BIOMARKER_KB[kb_key]["biomarkers"]
            for m in profile.mutations:
                if not m.gene_symbol or m.measurement_status != MeasurementStatus.DETECTED:
                    continue
                variant_text = f"{m.protein_change or ''} {m.dna_change or ''} {m.raw_variant or ''}".lower()
                for kb_item in kb_entries:
                    if kb_item["gene_symbol"] == m.gene_symbol and any(pat in variant_text for pat in kb_item["match_patterns"]):
                        matched_patient.append(
                            {
                                "gene_symbol": m.gene_symbol,
                                "patient_finding": m.protein_change or m.raw_variant,
                                "association": kb_item["association"],
                                "evidence_tier": kb_item["evidence_tier"],
                                "matched_curated_alteration": kb_item["alteration"],
                            }
                        )
            for c in profile.copy_number:
                if not c.gene_symbol or c.measurement_status != MeasurementStatus.DETECTED:
                    continue
                alt_text = str(c.alteration or "").lower()
                for kb_item in kb_entries:
                    if kb_item["gene_symbol"] == c.gene_symbol and any(pat in alt_text for pat in kb_item["match_patterns"]):
                        matched_patient.append(
                            {
                                "gene_symbol": c.gene_symbol,
                                "patient_finding": c.alteration,
                                "association": kb_item["association"],
                                "evidence_tier": kb_item["evidence_tier"],
                                "matched_curated_alteration": kb_item["alteration"],
                            }
                        )

        if sens_list or res_list:
            tiers = {b.evidence_tier for b in [*sens_list, *res_list]}
            availability = "clinical_and_preclinical" if "established_clinical_evidence" in tiers else "preclinical_catalog_only"
        else:
            availability = "no_curated_biomarker_evidence"
            warnings.append(
                f"No curated sensitivity/resistance biomarker evidence found locally for '{clean_name}'."
            )

        return DrugMechanismEvidence(
            drug_name=matched_records[0].drug_name if name_hits else clean_name,
            submitted_identifier=clean_id,
            standardized_identifiers={
                "gdsc_drug_id": gdsc_id,
                "chembl_id": chembl_id,
                "pubchem_cid": pubchem_cid,
            },
            chemical_identity_status=chem_status,
            canonical_smiles=sub_canon or cat_smiles,
            inchikey=sub_ik or cat_ik,
            target_or_mechanism=mechanism_str,
            targets=list(seen_targets.values()),
            sensitivity_biomarkers=sens_list,
            resistance_biomarkers=res_list,
            evidence_availability=availability,
            matched_patient_alterations=matched_patient,
            citations=all_citations,
            warnings=warnings,
        )
