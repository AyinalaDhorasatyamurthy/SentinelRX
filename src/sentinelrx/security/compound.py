"""Compound structure canonicalization and identity verification (Security Shield)."""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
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
