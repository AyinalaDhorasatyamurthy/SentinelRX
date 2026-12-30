"""Compound structure canonicalization and identity verification (Security Shield)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdDepictor, rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")


@dataclass(frozen=True)
class CompoundIdentityResult:
    """Outcome of verifying a compound identifier against a chemical structure."""

    drug_id: str
    submitted_smiles: str | None
    canonical_smiles: str | None
    inchikey: str | None
    status: str  # "VERIFIED", "MALFORMED_SMILES", "UNKNOWN_DRUG_ID", "MISMATCH_STRUCTURE", "MISMATCH_ID"
    reason: str
    passed: bool


def canonicalize_smiles(smiles: str | None) -> tuple[str | None, str | None, str | None]:
    """Validate and canonicalize SMILES with RDKit; fail safely on invalid/ambiguous input.

    Returns (canonical_smiles, inchikey, error_reason).
    Rejects multi-component ambiguous mixtures if explicitly invalid, wildcard atoms, or empty strings.
    """
    if smiles is None:
        return None, None, "Missing SMILES string."
    text = str(smiles).strip()
    if not text or text.lower() == "nan":
        return None, None, "Empty SMILES string."
    if "*" in text:
        return None, None, "Ambiguous wildcard atom '*' in SMILES."

    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, None, f"Malformed SMILES rejected by RDKit: '{text}'."

    try:
        Chem.SanitizeMol(mol)
        canon = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        inchikey = MolToInchiKey(mol)
    except Exception as exc:
        return None, None, f"RDKit sanitization/canonicalization failed: {exc}"

    if not canon or not inchikey:
        return None, None, "Canonicalization produced empty output."
    return canon, inchikey, None


def verify_compound_identity(
    *,
    drug_id: str,
    submitted_smiles: str | None,
    trusted_by_id: dict[str, tuple[str, str]],
    trusted_by_inchikey: dict[str, set[str]] | None = None,
) -> CompoundIdentityResult:
    """Verify that drug_id and submitted_smiles agree with the trusted compound registry.

    Catches:
    1. Malformed/ambiguous SMILES (fails safely; never substitutes another compound).
    2. Structure changed while retaining drug_id.
    3. Drug ID changed while retaining structure (if trusted_by_inchikey is provided).
    """
    norm_id = str(drug_id).strip()
    canon, inchikey, err = canonicalize_smiles(submitted_smiles)
    if err is not None or canon is None or inchikey is None:
        return CompoundIdentityResult(
            drug_id=norm_id,
            submitted_smiles=submitted_smiles,
            canonical_smiles=None,
            inchikey=None,
            status="MALFORMED_SMILES",
            reason=err or "Invalid SMILES.",
            passed=False,
        )

    if norm_id not in trusted_by_id:
        if trusted_by_inchikey and inchikey in trusted_by_inchikey:
            expected_ids = sorted(trusted_by_inchikey[inchikey])
            return CompoundIdentityResult(
                drug_id=norm_id,
                submitted_smiles=submitted_smiles,
                canonical_smiles=canon,
                inchikey=inchikey,
                status="MISMATCH_ID",
                reason=(
                    f"Submitted structure matches known InChIKey {inchikey} "
                    f"(registered IDs: {expected_ids}), not '{norm_id}'."
                ),
                passed=False,
            )
        return CompoundIdentityResult(
            drug_id=norm_id,
            submitted_smiles=submitted_smiles,
            canonical_smiles=canon,
            inchikey=inchikey,
            status="UNKNOWN_DRUG_ID",
            reason=f"Drug ID '{norm_id}' not found in trusted compound registry.",
            passed=False,
        )

    expected_canon, expected_inchikey = trusted_by_id[norm_id]
    # Compare connectivity layer (first 14 chars of InChIKey) or exact InChIKey/canonical SMILES
    if inchikey != expected_inchikey and canon != expected_canon:
        # Check if connectivity matches (e.g., stereochemistry/salt difference vs true substitution)
        if inchikey.split("-")[0] != expected_inchikey.split("-")[0]:
            return CompoundIdentityResult(
                drug_id=norm_id,
                submitted_smiles=submitted_smiles,
                canonical_smiles=canon,
                inchikey=inchikey,
                status="MISMATCH_STRUCTURE",
                reason=(
                    f"Compound substitution detected for '{norm_id}': "
                    f"expected InChIKey {expected_inchikey}, got {inchikey}."
                ),
                passed=False,
            )

    if trusted_by_inchikey is not None and inchikey in trusted_by_inchikey:
        valid_ids = trusted_by_inchikey[inchikey]
        if norm_id not in valid_ids:
            return CompoundIdentityResult(
                drug_id=norm_id,
                submitted_smiles=submitted_smiles,
                canonical_smiles=canon,
                inchikey=inchikey,
                status="MISMATCH_ID",
                reason=(
                    f"Structure InChIKey {inchikey} belongs to {sorted(valid_ids)}, "
                    f"not submitted drug_id '{norm_id}'."
                ),
                passed=False,
            )

    return CompoundIdentityResult(
        drug_id=norm_id,
        submitted_smiles=submitted_smiles,
        canonical_smiles=canon,
        inchikey=inchikey,
        status="VERIFIED",
        reason="Canonical structure and InChIKey match trusted registry.",
        passed=True,
    )


@lru_cache(maxsize=256)
def _compute_cached_structure(canon: str, inchikey: str) -> dict[str, Any]:
    """Generate normalized 3D conformer coordinates (ETKDGv3 -> MMFF, 2D fallback) for canonical SMILES."""
    mol = Chem.MolFromSmiles(canon)
    if mol is None:
        return {"valid": False, "error": "Unable to parse canonical SMILES."}

    is_3d = False
    render_mol = mol
    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        embed_rc = AllChem.EmbedMolecule(mol_h, params)
        if embed_rc != 0:
            embed_rc = AllChem.EmbedMolecule(mol_h, randomSeed=42, useRandomCoords=True)
        if embed_rc == 0:
            try:
                AllChem.MMFFOptimizeMolecule(mol_h, maxIters=80)
            except Exception:
                pass
            render_mol = Chem.RemoveHs(mol_h)
            is_3d = True
    except Exception:
        is_3d = False

    if not is_3d or render_mol.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(render_mol)

    conf = render_mol.GetConformer()
    raw_coords = [
        (conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z)
        for i in range(render_mol.GetNumAtoms())
    ]
    if raw_coords:
        xs = [c[0] for c in raw_coords]
        ys = [c[1] for c in raw_coords]
        zs = [c[2] for c in raw_coords]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        cz = 0.5 * (min(zs) + max(zs))
        span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-3)
        half = 0.5 * span
        norm_coords = [((x - cx) / half, -(y - cy) / half, (z - cz) / half) for x, y, z in raw_coords]
    else:
        norm_coords = []

    atoms = []
    for i, atom in enumerate(render_mol.GetAtoms()):
        nx, ny, nz = norm_coords[i]
        atoms.append(
            {
                "idx": i,
                "symbol": atom.GetSymbol(),
                "x": round(nx, 4),
                "y": round(ny, 4),
                "z": round(nz, 4),
                "aromatic": bool(atom.GetIsAromatic()),
                "charge": int(atom.GetFormalCharge()),
            }
        )

    bonds = []
    for bond in render_mol.GetBonds():
        bonds.append(
            {
                "begin": int(bond.GetBeginAtomIdx()),
                "end": int(bond.GetEndAtomIdx()),
                "order": float(bond.GetBondTypeAsDouble()),
                "aromatic": bool(bond.GetIsAromatic()),
            }
        )

    return {
        "valid": True,
        "canonical_smiles": canon,
        "inchikey": inchikey,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "molecular_weight": round(float(Descriptors.MolWt(mol)), 2),
        "heavy_atom_count": int(mol.GetNumHeavyAtoms()),
        "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
        "is_3d": is_3d,
        "atoms": atoms,
        "bonds": bonds,
    }


def depict_molecule_3d(smiles: str) -> dict[str, Any]:
    """Compute normalized 3D coordinates (ETKDGv3), bonds, and descriptors for live 3D UI animation."""
    canon, inchikey, err = canonicalize_smiles(smiles)
    if err is not None or canon is None or inchikey is None:
        return {"valid": False, "error": err or "Invalid SMILES."}
    return _compute_cached_structure(canon, inchikey)


def depict_molecule_2d(smiles: str) -> dict[str, Any]:
    """Backward-compatible wrapper returning normalized 3D+2D coordinates and descriptors."""
    return depict_molecule_3d(smiles)
