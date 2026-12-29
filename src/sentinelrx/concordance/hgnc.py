"""Offline HGNC gene symbol standardization using DepMap Gene.csv."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

from sentinelrx.api.security import guard_text_input

_MULTI_DELIM_RE = re.compile(r"[;,/\s]+|\|")
_NUMERIC_ONLY_RE = re.compile(r"^\d+$")
_VALID_SYMBOL_CHARS_RE = re.compile(r"^[A-Za-z0-9_.\-@]+$")


@dataclass(frozen=True)
class GeneResolution:
    """Result of standardizing a raw gene symbol against HGNC."""

    raw_symbol: str
    gene_symbol: str | None
    hgnc_id: str | None
    entrez_id: str | None
    ensembl_gene_id: str | None
    status: str  # approved | alias_mapped | prev_symbol_mapped | ambiguous_symbol | unknown_symbol | invalid_symbol
    candidates: tuple[str, ...] = ()
    message: str = ""

    @property
    def is_resolved(self) -> bool:
        return self.status in {"approved", "alias_mapped", "prev_symbol_mapped"}


@dataclass(frozen=True)
class _HGNCEntry:
    symbol: str
    hgnc_id: str
    entrez_id: str | None
    ensembl_gene_id: str | None


class HGNCSymbolResolver:
    """Lightweight deterministic resolver mapping raw gene strings to approved HGNC symbols."""

    def __init__(
        self,
        approved: dict[str, _HGNCEntry],
        prev_map: dict[str, list[_HGNCEntry]],
        alias_map: dict[str, list[_HGNCEntry]],
    ) -> None:
        self._approved = approved
        self._prev_map = prev_map
        self._alias_map = alias_map

    @classmethod
    def from_records(cls, rows: Iterable[dict[str, object]]) -> HGNCSymbolResolver:
        """Build resolver from an iterable of HGNC-style records (ideal for unit tests)."""
        approved: dict[str, _HGNCEntry] = {}
        prev_map: dict[str, list[_HGNCEntry]] = {}
        alias_map: dict[str, list[_HGNCEntry]] = {}

        for r in rows:
            sym = str(r.get("symbol") or "").strip()
            if not sym:
                continue
            hgnc_id = str(r.get("hgnc_id") or "").strip()
            entrez_raw = r.get("entrez_id")
            entrez_id: str | None = None
            if entrez_raw is not None and pd.notna(entrez_raw) and str(entrez_raw).strip():
                try:
                    entrez_id = str(int(float(str(entrez_raw))))
                except ValueError:
                    entrez_id = str(entrez_raw).strip()
            ens_raw = r.get("ensembl_gene_id")
            ens_id = str(ens_raw).strip() if ens_raw is not None and pd.notna(ens_raw) and str(ens_raw).strip() else None

            entry = _HGNCEntry(symbol=sym, hgnc_id=hgnc_id, entrez_id=entrez_id, ensembl_gene_id=ens_id)
            approved[sym.upper()] = entry

            prev_raw = r.get("prev_symbol")
            if prev_raw is not None and pd.notna(prev_raw):
                for tok in str(prev_raw).split("|"):
                    t = tok.strip().upper()
                    if t:
                        prev_map.setdefault(t, []).append(entry)

            alias_raw = r.get("alias_symbol")
            if alias_raw is not None and pd.notna(alias_raw):
                for tok in str(alias_raw).split("|"):
                    t = tok.strip().upper()
                    if t:
                        alias_map.setdefault(t, []).append(entry)

        return cls(approved=approved, prev_map=prev_map, alias_map=alias_map)

    @classmethod
    def from_csv(cls, csv_path: Path) -> HGNCSymbolResolver:
        """Load approved HGNC gene metadata from DepMap Gene.csv with minimal columns."""
        df = pd.read_csv(
            csv_path,
            usecols=["hgnc_id", "symbol", "status", "alias_symbol", "prev_symbol", "entrez_id", "ensembl_gene_id"],
            low_memory=False,
        )
        if "status" in df.columns:
            df = df[df["status"].astype(str).str.lower() == "approved"]
        return cls.from_records(df.to_dict("records"))

    def resolve(self, raw_symbol: str) -> GeneResolution:
        """Standardize one gene symbol while rejecting ambiguous or malformed strings."""
        raw = str(raw_symbol or "").strip()
        if not raw:
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=None,
                hgnc_id=None,
                entrez_id=None,
                ensembl_gene_id=None,
                status="invalid_symbol",
                message="Empty gene symbol.",
            )

        # Reject injection patterns / control chars via Security Shield helper
        if len(raw) > 64:
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=None,
                hgnc_id=None,
                entrez_id=None,
                ensembl_gene_id=None,
                status="invalid_symbol",
                message=f"Gene symbol exceeds max length 64: '{raw[:24]}...'.",
            )
        guard_text_input(raw, "gene_symbol")

        if len(_MULTI_DELIM_RE.split(raw)) > 1:
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=None,
                hgnc_id=None,
                entrez_id=None,
                ensembl_gene_id=None,
                status="ambiguous_symbol",
                message=f"Gene field '{raw}' appears to contain multiple tokens/delimiters.",
            )

        if _NUMERIC_ONLY_RE.match(raw) or not _VALID_SYMBOL_CHARS_RE.match(raw):
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=None,
                hgnc_id=None,
                entrez_id=None,
                ensembl_gene_id=None,
                status="invalid_symbol",
                message=f"'{raw}' is not a valid HGNC gene identifier format.",
            )

        key = raw.upper()
        if key in self._approved:
            e = self._approved[key]
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=e.symbol,
                hgnc_id=e.hgnc_id,
                entrez_id=e.entrez_id,
                ensembl_gene_id=e.ensembl_gene_id,
                status="approved",
            )

        for map_dict, status_label in ((self._prev_map, "prev_symbol_mapped"), (self._alias_map, "alias_mapped")):
            matches = map_dict.get(key)
            if not matches:
                continue
            unique_syms = {m.symbol: m for m in matches}
            if len(unique_syms) == 1:
                e = next(iter(unique_syms.values()))
                return GeneResolution(
                    raw_symbol=raw,
                    gene_symbol=e.symbol,
                    hgnc_id=e.hgnc_id,
                    entrez_id=e.entrez_id,
                    ensembl_gene_id=e.ensembl_gene_id,
                    status=status_label,
                    message=f"Mapped {status_label.replace('_', ' ')} '{raw}' -> '{e.symbol}'.",
                )
            cands = tuple(sorted(unique_syms.keys()))
            return GeneResolution(
                raw_symbol=raw,
                gene_symbol=None,
                hgnc_id=None,
                entrez_id=None,
                ensembl_gene_id=None,
                status="ambiguous_symbol",
                candidates=cands,
                message=f"Symbol '{raw}' maps ambiguously to multiple HGNC genes: {', '.join(cands)}.",
            )

        return GeneResolution(
            raw_symbol=raw,
            gene_symbol=None,
            hgnc_id=None,
            entrez_id=None,
            ensembl_gene_id=None,
            status="unknown_symbol",
            message=f"Symbol '{raw}' not found in HGNC approved/alias/previous symbols.",
        )


_FALLBACK_GENES = [
    {"hgnc_id": "HGNC:3236", "symbol": "EGFR", "alias_symbol": "ERBB1|ERRP", "prev_symbol": "ERBB", "entrez_id": 1956},
    {"hgnc_id": "HGNC:6407", "symbol": "KRAS", "alias_symbol": "KRAS1|K-Ras4B", "prev_symbol": "KRAS2", "entrez_id": 3845},
    {"hgnc_id": "HGNC:1097", "symbol": "BRAF", "alias_symbol": "BRAF1|BRAF-1", "prev_symbol": None, "entrez_id": 673},
    {"hgnc_id": "HGNC:11998", "symbol": "TP53", "alias_symbol": "p53|LFS1", "prev_symbol": None, "entrez_id": 7157},
    {"hgnc_id": "HGNC:3430", "symbol": "ERBB2", "alias_symbol": "HER2|HER-2|CD340", "prev_symbol": "NGL", "entrez_id": 2064},
    {"hgnc_id": "HGNC:17635", "symbol": "CD274", "alias_symbol": "PD-L1|PDL1|B7-H1", "prev_symbol": "PDCD1LG1", "entrez_id": 29126},
    {"hgnc_id": "HGNC:8975", "symbol": "PIK3CA", "alias_symbol": "p110alpha", "prev_symbol": None, "entrez_id": 5290},
    {"hgnc_id": "HGNC:427", "symbol": "ALK", "alias_symbol": "CD246", "prev_symbol": None, "entrez_id": 238},
    {"hgnc_id": "HGNC:7029", "symbol": "MET", "alias_symbol": "HGFR|AUTS9", "prev_symbol": None, "entrez_id": 4233},
    {"hgnc_id": "HGNC:10299", "symbol": "ROS1", "alias_symbol": "MCF3|c-ros-1", "prev_symbol": None, "entrez_id": 6098},
    {"hgnc_id": "HGNC:11432", "symbol": "STK11", "alias_symbol": "LKB1", "prev_symbol": None, "entrez_id": 6794},
    {"hgnc_id": "HGNC:6267", "symbol": "KEAP1", "alias_symbol": "INRF2|KLHL19", "prev_symbol": None, "entrez_id": 9817},
]


@lru_cache(maxsize=4)
def get_hgnc_resolver(root_str: str | None = None) -> HGNCSymbolResolver:
    """Return a cached HGNC resolver using DepMap Gene.csv if present, else core oncology fallback."""
    if root_str:
        candidate = Path(root_str) / "data" / "raw" / "depmap" / "Gene.csv"
        if candidate.exists():
            return HGNCSymbolResolver.from_csv(candidate)
    default_csv = Path(__file__).resolve().parents[3] / "data" / "raw" / "depmap" / "Gene.csv"
    if default_csv.exists():
        return HGNCSymbolResolver.from_csv(default_csv)
    return HGNCSymbolResolver.from_records(_FALLBACK_GENES)
