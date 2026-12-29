"""Phase 7 tests for Prediction Evidence Passport (PEP) schema and abstention gates."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sentinelrx.evaluation.uncertainty import DomainFitDetector
from sentinelrx.models.gauss_nn_ens import GaussNNEnsModel
from sentinelrx.passport.builder import PassportEngine
from sentinelrx.passport.schema import render_passport_markdown
from sentinelrx.security.compound import canonicalize_smiles
from sentinelrx.security.manifest import build_manifest


def _build_isolated_workspace(tmp_path: Path) -> tuple[Path, str, str, str]:
    root = tmp_path / "ws"
    for sub in (
        "configs",
        "data/processed",
        "data/manifests",
        "artifacts/phase5_reliability/models",
        "artifacts/phase6_explainability",
        "artifacts/audit",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)

    # Copy real phase7 config
    real_cfg = Path(r"D:\sentinelrx\configs\phase7_pep.yaml").read_text(encoding="utf-8")
    (root / "configs" / "phase7_pep.yaml").write_text(real_cfg, encoding="utf-8")

    rng = np.random.default_rng(77)
    cells = [f"ACH-{i:06d}" for i in range(1, 13)]
    asp_c, asp_ik, _ = canonicalize_smiles("CC(=O)OC1=CC=CC=C1C(=O)O")
    caf_c, caf_ik, _ = canonicalize_smiles("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
    assert asp_c and asp_ik and caf_c and caf_ik

    genes = [f"GENE{i} ({100 + i})" for i in range(8)]
    rna = pd.DataFrame(rng.normal(size=(len(cells), len(genes))).astype(np.float32), index=cells, columns=genes)
    mut = pd.DataFrame((rng.random((len(cells), len(genes))) > 0.7).astype(np.int8), index=cells, columns=genes)
    reactome = pd.DataFrame(
        [
            {"ncbi_gene_id": str(100 + i), "pathway_id": "R-HSA-1", "pathway_name": "Signal Transduction", "evidence_code": "TAS"}
            for i in range(8)
        ]
    )

    rows = []
    for cid in cells:
        for did, dname, smi, ik, base in [
            ("GDSC2:1001", "Aspirin", asp_c, asp_ik, 0.35),
            ("GDSC2:1002", "Caffeine", caf_c, caf_ik, 0.80),
        ]:
            rows.append(
                {
                    "cell_line_id": cid,
                    "drug_id": did,
                    "drug_name": dname,
                    "canonical_smiles": smi,
                    "inchikey": ik,
                    "auc": float(np.clip(base + 0.04 * rna.loc[cid, genes[0]], 0.05, 0.95)),
                }
            )
    dev_df = pd.DataFrame(rows)
    reg_df = pd.DataFrame(
        [
            {"drug_id": "GDSC2:1001", "gdsc_drug_id": 1001, "drug_name": "Aspirin", "canonical_smiles": asp_c, "inchikey": asp_ik, "registry_verified": True, "registry_error": ""},
            {"drug_id": "GDSC2:1002", "gdsc_drug_id": 1002, "drug_name": "Caffeine", "canonical_smiles": caf_c, "inchikey": caf_ik, "registry_verified": True, "registry_error": ""},
        ]
    )

    proc = root / "data" / "processed"
    rna.to_parquet(proc / "lung_rna_expression.parquet")
    mut.to_parquet(proc / "lung_mut_damaging.parquet")
    reactome.to_parquet(proc / "reactome_human_pathways.parquet", index=False)
    reg_df.to_parquet(proc / "compound_registry.parquet", index=False)
    build_manifest(proc, root / "data" / "manifests" / "processed_manifest.json")

    ens = GaussNNEnsModel(
        n_members=2, rna_top_k=6, mut_top_k=4, morgan_bits=512, hidden_dim=16, max_epochs=3, batch_size=8, use_amp=False
    ).fit(dev_df, rna, mut)
    assert ens.cell_transform_ is not None
    det = DomainFitDetector(pca_components=3, cell_quantile=0.95, drug_max_tanimoto_min=0.35, morgan_bits=512).fit(
        dev_df, ens.cell_transform_, rna, mut
    )

    mdir = root / "artifacts" / "phase5_reliability" / "models"
    with (mdir / "M4_GaussNNEns.pkl").open("wb") as f:
        pickle.dump({"model": ens, "ood_detector": det}, f)
    build_manifest(mdir, root / "artifacts" / "phase5_reliability" / "models_manifest.json")

    (root / "artifacts" / "phase6_explainability" / "explainability_report.json").write_text(
        json.dumps(
            {
                "stability": {
                    "gaussnn_5member_response_omics": {"spearman_mean": 0.72, "top_k_jaccard_mean": 0.37, "stability_tier": "moderate"},
                    "gaussnn_5member_uncertainty_omics": {"spearman_mean": 0.72, "top_k_jaccard_mean": 0.39, "stability_tier": "moderate"},
                }
            }
        ),
        encoding="utf-8",
    )
    scores = det.score_cells(cells, ens.cell_transform_, rna, mut)
    in_domain_cid = min(scores, key=lambda k: scores[k])
    return root, in_domain_cid, "GDSC2:1001", asp_c


def test_pep_supported_ood_compound_swap_and_tampering_gates(tmp_path: Path) -> None:
    root, cid, did, asp_c = _build_isolated_workspace(tmp_path)
    engine = PassportEngine(root)

    # 1. Valid in-domain query -> returns prediction, interval, separate explanations, and markdown
    pep_ok = engine.generate_passport(cell_line_id=cid, drug_id=did, smiles=asp_c)
    assert pep_ok.abstained is False
    assert pep_ok.prediction["predicted_value"] is not None
    assert pep_ok.prediction_interval is not None
    assert pep_ok.explanation["non_causal"] is True
    assert len(pep_ok.explanation["response_top_features"]) > 0
    assert len(pep_ok.explanation["uncertainty_top_features"]) > 0
    md = render_passport_markdown(pep_ok)
    assert "SentinelRX Prediction Evidence Passport" in md

    # 2. Compound swap attack -> abstains with null prediction & null interval
    pep_swap = engine.generate_passport(cell_line_id=cid, drug_id=did, smiles="CCO")
    assert pep_swap.abstained is True
    assert pep_swap.prediction["predicted_value"] is None
    assert pep_swap.prediction_interval is None
    assert pep_swap.limitations_and_action["action"] == "outside_validated_domain_abstain"
    assert any("COMPOUND_IDENTITY_FAILED" in r for r in pep_swap.abstention_reasons)

    # 3. Novel OOD drug scaffold -> abstains due to Tanimoto < 0.35
    pep_ood = engine.generate_passport(
        cell_line_id=cid, drug_id="EXT:NEW_DRUG", smiles="Cl[Pt](Cl)(N)N"
    )
    assert pep_ood.abstained is True
    assert pep_ood.domain_fit["drug_ood"] is True
    assert pep_ood.prediction["predicted_value"] is None
    assert pep_ood.prediction_interval is None

    # 4. Tampered model artifact -> fail-closed abstention before pickle load
    model_pkl = root / "artifacts" / "phase5_reliability" / "models" / "M4_GaussNNEns.pkl"
    model_pkl.write_bytes(b"corrupted_tampered_bytes")
    pep_tamper = engine.generate_passport(cell_line_id=cid, drug_id=did, smiles=asp_c)
    assert pep_tamper.abstained is True
    assert pep_tamper.security_state["model_integrity_ok"] is False
    assert any("MODEL_INTEGRITY_FAILED" in r for r in pep_tamper.abstention_reasons)
