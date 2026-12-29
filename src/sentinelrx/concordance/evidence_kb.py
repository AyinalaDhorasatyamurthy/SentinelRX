"""Curated local biomarker and mechanism evidence knowledge base (Module B).

Explicitly distinguishes established clinical biomarker evidence (e.g., FDA/guideline
indications and resistance mutations) from preclinical catalog/research findings,
with dated source citations and zero fabricated assertions.
"""

from __future__ import annotations

from typing import Any

# Each key is a canonical lower-case drug name or synonym mapping to curated biomarker entries.
DRUG_BIOMARKER_KB: dict[str, dict[str, Any]] = {
    "osimertinib": {
        "synonyms": ["azd9291", "tagrisso"],
        "mechanism": "Third-generation irreversible mutant-selective EGFR tyrosine kinase inhibitor",
        "targets": ["EGFR"],
        "biomarkers": [
            {
                "gene_symbol": "EGFR",
                "alteration": "Exon 19 deletion / p.L858R / p.T790M",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "Non-Small Cell Lung Cancer (LUAD / NSCLC)",
                "rationale": "Activating EGFR kinase domain mutations (exon 19 deletions, L858R) and gatekeeper T790M confer sensitivity to third-generation covalent EGFR inhibition.",
                "match_patterns": ["e746", "l747", "exon 19", "l858r", "t790m", "g719", "s768", "l861"],
                "citations": [
                    {
                        "source": "FDA Drug Label / NCCN NSCLC Reference",
                        "source_id": "NDA-208065",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2024-09-25",
                        "summary": "Approved for EGFR exon 19 deletion, exon 21 L858R, and T790M-positive NSCLC.",
                    },
                    {
                        "source": "CIViC / OncoKB Curated Summary (Local Reference)",
                        "source_id": "EID-OSI-EGFR",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2025-01-15",
                        "summary": "Canonical sensitizing EGFR mutations in NSCLC.",
                    },
                ],
            },
            {
                "gene_symbol": "EGFR",
                "alteration": "p.C797S",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC (acquired resistance)",
                "rationale": "Mutation of covalent binding residue C797 prevents irreversible osimertinib attachment to the ATP-binding pocket.",
                "match_patterns": ["c797s", "c797"],
                "citations": [
                    {
                        "source": "Thress et al., Nature Medicine / Acquired TKI Resistance",
                        "source_id": "PMID:25939061",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2015-05-04",
                        "summary": "EGFR C797S mediates acquired resistance to AZD9291 (osimertinib).",
                    }
                ],
            },
            {
                "gene_symbol": "MET",
                "alteration": "MET amplification",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "EGFR-mutant NSCLC",
                "rationale": "MET copy-number amplification activates ERBB3/PI3K bypass signaling independent of EGFR kinase inhibition.",
                "match_patterns": ["amplification", "gain"],
                "citations": [
                    {
                        "source": "Leonetti et al., British Journal of Cancer",
                        "source_id": "PMID:31564718",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2019-09-30",
                        "summary": "MET amplification is a frequent bypass mechanism of resistance to osimertinib.",
                    }
                ],
            },
        ],
    },
    "erlotinib": {
        "synonyms": ["osi-774", "tarceva", "cp-358774"],
        "mechanism": "First-generation reversible EGFR tyrosine kinase inhibitor",
        "targets": ["EGFR"],
        "biomarkers": [
            {
                "gene_symbol": "EGFR",
                "alteration": "Exon 19 deletion / p.L858R",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Classical activating EGFR kinase mutations increase ATP-competitive inhibitor affinity relative to wild-type EGFR.",
                "match_patterns": ["e746", "l747", "exon 19", "l858r"],
                "citations": [
                    {
                        "source": "FDA Drug Label (Tarceva / Erlotinib)",
                        "source_id": "NDA-021743",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2016-10-18",
                        "summary": "Indicated for metastatic NSCLC with EGFR exon 19 deletions or exon 21 L858R substitution.",
                    }
                ],
            },
            {
                "gene_symbol": "EGFR",
                "alteration": "p.T790M",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC (acquired resistance)",
                "rationale": "Gatekeeper T790M substitution increases ATP affinity and sterically hinders reversible 1st-generation EGFR TKIs.",
                "match_patterns": ["t790m"],
                "citations": [
                    {
                        "source": "Kobayashi et al., NEJM",
                        "source_id": "PMID:15728811",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2005-02-24",
                        "summary": "EGFR T790M mutation causes clinical resistance to gefitinib/erlotinib.",
                    }
                ],
            },
            {
                "gene_symbol": "KRAS",
                "alteration": "Activating KRAS codon 12/13/61 mutation",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Downstream constitutive RAS/MAPK activation bypasses upstream EGFR blockade.",
                "match_patterns": ["g12", "g13", "q61"],
                "citations": [
                    {
                        "source": "Pao et al., PLoS Medicine",
                        "source_id": "PMID:15737059",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2005-03-01",
                        "summary": "KRAS mutations are associated with primary resistance to EGFR TKIs in lung adenocarcinoma.",
                    }
                ],
            },
        ],
    },
    "gefitinib": {
        "synonyms": ["iressa", "zd1839"],
        "mechanism": "First-generation reversible EGFR tyrosine kinase inhibitor",
        "targets": ["EGFR"],
        "biomarkers": [
            {
                "gene_symbol": "EGFR",
                "alteration": "Exon 19 deletion / p.L858R",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Classical activating EGFR alterations sensitize tumors to reversible EGFR TKI.",
                "match_patterns": ["e746", "l747", "exon 19", "l858r"],
                "citations": [
                    {
                        "source": "FDA Drug Label (Iressa)",
                        "source_id": "NDA-206995",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2015-07-13",
                        "summary": "Indicated for metastatic NSCLC with EGFR exon 19 deletions or L858R.",
                    }
                ],
            },
            {
                "gene_symbol": "EGFR",
                "alteration": "p.T790M",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Gatekeeper T790M confers resistance to reversible EGFR TKIs.",
                "match_patterns": ["t790m"],
                "citations": [
                    {
                        "source": "Kobayashi et al., NEJM",
                        "source_id": "PMID:15728811",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2005-02-24",
                        "summary": "EGFR T790M resistance to gefitinib.",
                    }
                ],
            },
        ],
    },
    "afatinib": {
        "synonyms": ["gilotrif", "bibw 2992", "bibw2992"],
        "mechanism": "Second-generation irreversible pan-ERBB (EGFR/ERBB2/ERBB4) inhibitor",
        "targets": ["EGFR", "ERBB2", "ERBB4"],
        "biomarkers": [
            {
                "gene_symbol": "EGFR",
                "alteration": "Exon 19 deletion / p.L858R / uncommon S768I, L861Q, G719X",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Irreversible pan-ERBB inhibition active against classical and non-resistant uncommon EGFR mutations.",
                "match_patterns": ["e746", "exon 19", "l858r", "g719", "s768", "l861"],
                "citations": [
                    {
                        "source": "FDA Drug Label (Gilotrif)",
                        "source_id": "NDA-201292",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2018-01-12",
                        "summary": "Indicated for metastatic NSCLC with non-resistant EGFR mutations.",
                    }
                ],
            },
            {
                "gene_symbol": "EGFR",
                "alteration": "p.T790M",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Clinical resistance to 2nd-generation pan-ERBB inhibitors frequently arises via EGFR T790M.",
                "match_patterns": ["t790m"],
                "citations": [
                    {
                        "source": "Wu et al., Lung Cancer",
                        "source_id": "PMID:28290449",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2017-03-01",
                        "summary": "T790M emergence under afatinib therapy.",
                    }
                ],
            },
        ],
    },
    "dabrafenib": {
        "synonyms": ["tafinlar", "gsk2118436"],
        "mechanism": "ATP-competitive RAF kinase inhibitor selective for BRAF V600 mutants",
        "targets": ["BRAF"],
        "biomarkers": [
            {
                "gene_symbol": "BRAF",
                "alteration": "p.V600E",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC / Melanoma / Solid tumors",
                "rationale": "BRAF V600E monomer-driven RAF signaling is selectively inhibited by dabrafenib.",
                "match_patterns": ["v600e", "v600"],
                "citations": [
                    {
                        "source": "FDA Drug Label (Tafinlar)",
                        "source_id": "NDA-202806",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2023-03-16",
                        "summary": "Indicated for BRAF V600E mutation-positive NSCLC (with trametinib) and solid tumors.",
                    }
                ],
            },
            {
                "gene_symbol": "KRAS",
                "alteration": "Activating RAS mutation (in BRAF wild-type context)",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "Solid tumors",
                "rationale": "Class I BRAF inhibitors can paradoxically transactivate RAF dimers in RAS-mutant/BRAF-wildtype cells.",
                "match_patterns": ["g12", "g13", "q61"],
                "citations": [
                    {
                        "source": "Poulikakos et al., Nature",
                        "source_id": "PMID:20179705",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2010-03-18",
                        "summary": "RAF inhibitors transactivate RAF dimers and ERK signaling in wild-type BRAF/mutant RAS cells.",
                    }
                ],
            },
        ],
    },
    "crizotinib": {
        "synonyms": ["xalkori", "pf-02341066"],
        "mechanism": "Multitarget ALK, ROS1, and MET tyrosine kinase inhibitor",
        "targets": ["ALK", "MET", "ROS1"],
        "biomarkers": [
            {
                "gene_symbol": "ALK",
                "alteration": "ALK rearrangement / EML4-ALK fusion",
                "association": "sensitivity_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "NSCLC",
                "rationale": "Oncogenic ALK fusions drive constitutive kinase signaling sensitive to ALK inhibition.",
                "match_patterns": ["eml4", "alk", "fusion"],
                "citations": [
                    {
                        "source": "FDA Drug Label (Xalkori)",
                        "source_id": "NDA-202570",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2023-07-01",
                        "summary": "Indicated for ALK-positive or ROS1-positive metastatic NSCLC.",
                    }
                ],
            },
            {
                "gene_symbol": "ALK",
                "alteration": "p.L1196M / p.G1202R kinase resistance mutations",
                "association": "resistance_associated",
                "evidence_tier": "established_clinical_evidence",
                "cancer_context": "ALK+ NSCLC",
                "rationale": "Gatekeeper (L1196M) and solvent-front (G1202R) ALK mutations sterically impair crizotinib binding.",
                "match_patterns": ["l1196m", "g1202r", "g1269a"],
                "citations": [
                    {
                        "source": "Gainor et al., Cancer Discovery",
                        "source_id": "PMID:27432227",
                        "evidence_tier": "established_clinical_evidence",
                        "publication_or_update_date": "2016-07-18",
                        "summary": "Molecular mechanisms of resistance to first- and second-generation ALK inhibitors.",
                    }
                ],
            },
        ],
    },
    "abt737": {
        "synonyms": ["abt-737"],
        "mechanism": "Preclinical BH3-mimetic inhibitor of BCL2, BCL-XL (BCL2L1), and BCL-W (BCL2L2)",
        "targets": ["BCL2", "BCL2L1", "BCL2L2"],
        "biomarkers": [
            {
                "gene_symbol": "BCL2",
                "alteration": "Elevated BCL2 / BCL2L1 dependency",
                "association": "sensitivity_associated",
                "evidence_tier": "preclinical_research_finding",
                "cancer_context": "Preclinical cancer cell lines (SCLC/NSCLC/hematologic)",
                "rationale": "Preclinical cell-line studies associate higher BCL2 dependency/expression with BH3-mimetic response.",
                "match_patterns": ["overexpressed", "amplification"],
                "citations": [
                    {
                        "source": "GDSC2 Drug Screening Catalog",
                        "source_id": "GDSC2:1910",
                        "evidence_tier": "preclinical_research_finding",
                        "publication_or_update_date": "2023-08-01",
                        "summary": "Investigational BCL2/BCL-XL apoptosis regulator screened in GDSC2.",
                    }
                ],
            },
            {
                "gene_symbol": "MCL1",
                "alteration": "High MCL1 expression / amplification",
                "association": "resistance_associated",
                "evidence_tier": "preclinical_research_finding",
                "cancer_context": "Preclinical cell lines",
                "rationale": "ABT-737 has low affinity for MCL1; elevated MCL1 sequesters pro-apoptotic BIM and mediates preclinical resistance.",
                "match_patterns": ["amplification", "overexpressed"],
                "citations": [
                    {
                        "source": "van Delft et al., Cancer Cell",
                        "source_id": "PMID:17097561",
                        "evidence_tier": "preclinical_research_finding",
                        "publication_or_update_date": "2006-11-14",
                        "summary": "MCL1 neutralizes ABT-737 sensitivity unless co-targeted.",
                    }
                ],
            },
        ],
    },
}
