"""Stage 3 Module C: Reactome Biological Pathway Analysis.

Maps standardized patient genes and Module B drug targets onto Reactome pathways
and explicitly separates pathway membership/association from activation or causation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sentinelrx.concordance.hgnc import HGNCSymbolResolver, get_hgnc_resolver
from sentinelrx.concordance.schemas import (
    DrugMechanismEvidence,
    MeasurementStatus,
    PathwayGeneEntry,
    PathwayMechanismAnalysis,
    ValidatedMolecularProfile,
)

REACTOME_NON_CAUSAL_CAVEAT = (
    "Reactome pathway mapping shows gene membership and statistical/biological association only. "
    "It does not establish functional pathway activation, pathway inhibition, or causal drug response "
    "(single-gene differential expression or mutation presence alone never proves pathway activation or inhibition)."
)

# Keywords identifying canonical signaling/bypass resistance pathways when altered patient genes map there
_RESISTANCE_BYPASS_KEYWORDS = (
    "mapk",
    "ras",
    "raf",
    "pi3k",
    "akt",
    "mtor",
    "erbb",
    "met ",
    "signaling by receptor tyrosine kinases",
    "apoptosis",
    "programmed cell death",
    "cell cycle",
    "tp53",
    "abc-family proteins",
    "drug",
)


class ReactomePathwayAnalyzer:
    """Maps Module A profiles + Module B drug targets to curated Reactome pathways."""

    def __init__(
        self,
        *,
        root: Path | None = None,
        resolver: HGNCSymbolResolver | None = None,
        reactome_df: pd.DataFrame | None = None,
    ) -> None:
        self.root = root or Path(__file__).resolve().parents[3]
        self.resolver = resolver or get_hgnc_resolver(str(self.root))
        self._reactome_df = reactome_df

    def _load_reactome(self) -> pd.DataFrame:
        if self._reactome_df is not None:
            return self._reactome_df
        p = self.root / "data" / "processed" / "reactome_human_pathways.parquet"
        if p.exists():
            self._reactome_df = pd.read_parquet(p)
        else:
            self._reactome_df = pd.DataFrame(columns=["ncbi_gene_id", "pathway_id", "pathway_name", "evidence_code"])
        return self._reactome_df

    def analyze_pathways(
        self,
        *,
        profile: ValidatedMolecularProfile,
        drug_evidence: DrugMechanismEvidence,
        max_pathway_size: int = 350,
        top_k: int = 12,
    ) -> PathwayMechanismAnalysis:
        """Map measured patient genes and known drug target genes onto Reactome pathways."""
        # Collect measured/detected/negative patient genes that resolved cleanly to Entrez IDs
        patient_entrez: dict[str, str] = {}
        unmapped_patient: set[str] = set()

        def _register_gene(sym: str | None, entrez_id: str | None) -> None:
            if not sym:
                return
            eid = entrez_id
            if not eid:
                res = self.resolver.resolve(sym)
                eid = res.entrez_id
            if eid:
                patient_entrez[sym] = str(eid)
            else:
                unmapped_patient.add(sym)

        for m in profile.mutations:
            if m.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE}:
                _register_gene(m.gene_symbol, m.entrez_id)
        for e in profile.expression:
            if e.measurement_status == MeasurementStatus.DETECTED:
                _register_gene(e.gene_symbol, None)
        for c in profile.copy_number:
            if c.measurement_status in {MeasurementStatus.DETECTED, MeasurementStatus.CONFIRMED_NEGATIVE}:
                _register_gene(c.gene_symbol, None)

        target_entrez: dict[str, str] = {}
        for t in drug_evidence.targets:
            eid = t.entrez_id
            if not eid:
                res = self.resolver.resolve(t.gene_symbol)
                eid = res.entrez_id
            if eid:
                target_entrez[t.gene_symbol] = str(eid)

        rdf = self._load_reactome()
        warnings: list[str] = []
        if rdf.empty:
            warnings.append("Reactome pathway table is empty or unavailable in this workspace.")
            return PathwayMechanismAnalysis(
                reactome_resource_version="Reactome_current_2026-12-10",
                mapped_patient_genes=sorted(patient_entrez),
                unmapped_patient_genes=sorted(unmapped_patient),
                mapped_target_genes=sorted(target_entrez),
                causation_and_activation_caveat=REACTOME_NON_CAUSAL_CAVEAT,
                warnings=warnings,
            )

        work = rdf.copy()
        work["_eid"] = work["ncbi_gene_id"].astype(str).str.strip()
        p_sizes = work.groupby("pathway_id")["_eid"].nunique()
        valid_pids = set(p_sizes[p_sizes <= max_pathway_size].index)

        patient_eid_to_sym: dict[str, list[str]] = {}
        for sym, eid in patient_entrez.items():
            patient_eid_to_sym.setdefault(eid, []).append(sym)
        target_eid_to_sym: dict[str, list[str]] = {}
        for sym, eid in target_entrez.items():
            target_eid_to_sym.setdefault(eid, []).append(sym)

        all_eids = set(patient_eid_to_sym) | set(target_eid_to_sym)
        sub = work[work["pathway_id"].isin(valid_pids) & work["_eid"].isin(all_eids)]

        mech_paths: list[PathwayGeneEntry] = []
        res_paths: list[PathwayGeneEntry] = []
        other_paths: list[PathwayGeneEntry] = []

        # Also track genes detected as mutated/amplified/overexpressed vs negative so we explain honestly
        altered_patient_genes = {
            m.gene_symbol
            for m in profile.mutations
            if m.gene_symbol and m.measurement_status == MeasurementStatus.DETECTED
        } | {
            c.gene_symbol
            for c in profile.copy_number
            if c.gene_symbol and c.measurement_status == MeasurementStatus.DETECTED
        }

        for (pid, pname), grp in sub.groupby(["pathway_id", "pathway_name"]):
            eids = set(grp["_eid"].astype(str))
            ev_codes = sorted({str(x) for x in grp["evidence_code"].dropna().unique()})
            p_genes = sorted({s for eid in eids for s in patient_eid_to_sym.get(eid, [])})
            t_genes = sorted({s for eid in eids for s in target_eid_to_sym.get(eid, [])})
            overlap = sorted(set(p_genes) & set(t_genes))

            pname_low = str(pname).lower()
            is_bypass = any(kw in pname_low for kw in _RESISTANCE_BYPASS_KEYWORDS) and any(
                g in altered_patient_genes for g in p_genes
            )

            if t_genes and p_genes:
                role = "drug_mechanism_associated"
                rel_desc = (
                    f"Co-membership: drug target(s) [{', '.join(t_genes)}] and reported patient gene(s) "
                    f"[{', '.join(p_genes)}] both annotate to Reactome pathway '{pname}'."
                )
            elif is_bypass:
                role = "potential_resistance_bypass"
                rel_desc = (
                    f"Potential bypass/resistance pathway context: altered patient gene(s) "
                    f"[{', '.join(sorted(set(p_genes) & altered_patient_genes))}] map to '{pname}'."
                )
            elif p_genes:
                role = "patient_altered_context"
                rel_desc = f"Reported patient gene(s) [{', '.join(p_genes)}] map to Reactome pathway '{pname}'."
            else:
                role = "drug_mechanism_associated"
                rel_desc = f"Drug target gene(s) [{', '.join(t_genes)}] map to Reactome pathway '{pname}'."

            entry = PathwayGeneEntry(
                pathway_id=str(pid),
                pathway_name=str(pname),
                patient_genes=p_genes,
                drug_target_genes=t_genes,
                overlap_genes=overlap,
                evidence_codes=ev_codes,
                relationship_role=role,
                biological_relationship=rel_desc,
                caveat="Pathway membership is associative only; gene expression or variant presence alone does not establish activation or inhibition.",
            )
            if role == "drug_mechanism_associated":
                mech_paths.append(entry)
            elif role == "potential_resistance_bypass":
                res_paths.append(entry)
            else:
                other_paths.append(entry)

        mech_paths.sort(key=lambda x: (len(x.overlap_genes), len(x.patient_genes), len(x.drug_target_genes)), reverse=True)
        res_paths.sort(key=lambda x: len(x.patient_genes), reverse=True)
        other_paths.sort(key=lambda x: len(x.patient_genes), reverse=True)

        return PathwayMechanismAnalysis(
            reactome_resource_version="Reactome_current_2026-12-10",
            mapped_patient_genes=sorted(patient_entrez),
            unmapped_patient_genes=sorted(unmapped_patient),
            mapped_target_genes=sorted(target_entrez),
            mechanism_associated_pathways=mech_paths[:top_k],
            potential_resistance_pathways=res_paths[:top_k],
            other_patient_context_pathways=other_paths[:top_k],
            causation_and_activation_caveat=REACTOME_NON_CAUSAL_CAVEAT,
            warnings=warnings,
        )
