"""Phase 0 data-audit and hardware-feasibility utilities for SentinelRX."""

from __future__ import annotations

import json
import os
import platform
import shutil
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

TARGET_CANCER_TYPES = ("breast", "lung", "colorectal")


@dataclass(frozen=True)
class CancerFeasibilitySummary:
    """Feasibility counts and modality coverage for one candidate cancer type."""

    cancer_type: str
    eligible_cell_lines: int
    response_pairs: int
    unique_drugs: int
    auc_non_null_rate: float
    ic50_non_null_rate: float
    rna_coverage_rate: float
    mutation_coverage_rate: float
    external_cell_line_overlap: int
    external_drug_overlap: int
    meets_minimum_thresholds: bool


def _normalize_id_series(series: pd.Series) -> set[str]:
    """Return stripped, non-empty uppercase identifiers from a pandas Series."""
    cleaned = series.dropna().astype(str).str.strip()
    return {val.upper() for val in cleaned if val and val.lower() != "nan"}


def _safe_rate(numerator: int, denominator: int) -> float:
    """Compute a bounded [0.0, 1.0] ratio without ZeroDivisionError."""
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)


def inspect_environment(workspace_root: Path) -> dict[str, Any]:
    """Collect Python, library, disk, and GPU availability facts for Phase 0."""
    disk = shutil.disk_usage(workspace_root)
    env: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "disk_total_gb": round(disk.total / (1024**3), 2),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "packages": {},
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }

    for pkg in ("numpy", "pandas", "scipy", "pyarrow", "sklearn", "lightgbm", "rdkit", "torch"):
        try:
            mod = __import__(pkg)
            env["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            env["packages"][pkg] = None

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            env["cuda_available"] = True
            env["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            env["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    return env


def audit_cancer_feasibility(
    dev_responses: pd.DataFrame,
    rna_cell_line_ids: set[str],
    mutation_cell_line_ids: set[str],
    ext_responses: pd.DataFrame | None = None,
    *,
    cell_col: str = "cell_line_id",
    drug_col: str = "drug_id",
    cancer_col: str = "cancer_type",
    auc_col: str = "auc",
    ic50_col: str = "log_ic50",
    min_cell_lines: int = 30,
    min_drugs: int = 20,
    min_pairs: int = 500,
    min_ext_drug_overlap: int = 10,
    min_auc_coverage: float = 0.80,
) -> list[CancerFeasibilitySummary]:
    """Compute per-cancer feasibility, modality coverage, and external overlap.

    Expects pre-standardized column names; does not mix AUC and log(IC50).
    """
    required = {cell_col, drug_col, cancer_col}
    missing = required - set(dev_responses.columns)
    if missing:
        raise ValueError(f"Missing required columns in dev_responses: {sorted(missing)}")

    norm_rna = {cid.strip().upper() for cid in rna_cell_line_ids if cid.strip()}
    norm_mut = {cid.strip().upper() for cid in mutation_cell_line_ids if cid.strip()}

    ext_cells: set[str] = set()
    ext_drugs: set[str] = set()
    if ext_responses is not None and not ext_responses.empty:
        if cell_col in ext_responses.columns:
            ext_cells = _normalize_id_series(ext_responses[cell_col])
        if drug_col in ext_responses.columns:
            ext_drugs = _normalize_id_series(ext_responses[drug_col])

    df = dev_responses.copy()
    df["_cancer_norm"] = df[cancer_col].astype(str).str.strip().str.lower()

    summaries: list[CancerFeasibilitySummary] = []
    for cancer in TARGET_CANCER_TYPES:
        sub = df[df["_cancer_norm"] == cancer]
        cells = _normalize_id_series(sub[cell_col])
        drugs = _normalize_id_series(sub[drug_col])
        n_pairs = len(sub)

        auc_ok = int(sub[auc_col].notna().sum()) if auc_col in sub.columns else 0
        ic50_ok = int(sub[ic50_col].notna().sum()) if ic50_col in sub.columns else 0

        auc_rate = _safe_rate(auc_ok, n_pairs)
        ic50_rate = _safe_rate(ic50_ok, n_pairs)
        rna_rate = _safe_rate(len(cells & norm_rna), len(cells))
        mut_rate = _safe_rate(len(cells & norm_mut), len(cells))

        cell_overlap = len(cells & ext_cells)
        drug_overlap = len(drugs & ext_drugs)

        meets = (
            len(cells) >= min_cell_lines
            and len(drugs) >= min_drugs
            and n_pairs >= min_pairs
            and auc_rate >= min_auc_coverage
            and (ext_responses is None or drug_overlap >= min_ext_drug_overlap)
        )

        summaries.append(
            CancerFeasibilitySummary(
                cancer_type=cancer,
                eligible_cell_lines=len(cells),
                response_pairs=n_pairs,
                unique_drugs=len(drugs),
                auc_non_null_rate=auc_rate,
                ic50_non_null_rate=ic50_rate,
                rna_coverage_rate=rna_rate,
                mutation_coverage_rate=mut_rate,
                external_cell_line_overlap=cell_overlap,
                external_drug_overlap=drug_overlap,
                meets_minimum_thresholds=meets,
            )
        )

    return summaries


def select_pilot_cancer_type(summaries: list[CancerFeasibilitySummary]) -> str | None:
    """Select the pilot cancer type solely from feasibility counts and coverage."""
    passing = [s for s in summaries if s.meets_minimum_thresholds]
    pool = passing if passing else [s for s in summaries if s.response_pairs > 0]
    if not pool:
        return None
    best = max(
        pool,
        key=lambda s: (
            s.meets_minimum_thresholds,
            s.external_drug_overlap,
            min(s.rna_coverage_rate, s.mutation_coverage_rate),
            s.response_pairs,
        ),
    )
    return best.cancer_type


def write_phase0_report(
    output_dir: Path,
    env_info: dict[str, Any],
    summaries: list[CancerFeasibilitySummary],
    raw_inventory: list[dict[str, Any]],
) -> tuple[Path, Path]:
    """Write JSON and Markdown Phase 0 audit artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot = select_pilot_cancer_type(summaries)
    payload = {
        "environment": env_info,
        "raw_inventory": raw_inventory,
        "cancer_feasibility": [asdict(s) for s in summaries],
        "recommended_pilot_cancer": pilot,
    }

    json_path = output_dir / "phase0_audit.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# SentinelRX Phase 0 Data & Environment Audit",
        "",
        f"- **Timestamp (UTC):** {env_info.get('timestamp_utc')}",
        f"- **Python:** {env_info.get('python_version')}",
        f"- **Disk Free:** {env_info.get('disk_free_gb')} GB / {env_info.get('disk_total_gb')} GB",
        f"- **CUDA Available:** {env_info.get('cuda_available')} ({env_info.get('gpu_name')})",
        f"- **Recommended Pilot Cancer:** {pilot or 'Pending raw dataset download'}",
        "",
        "## Raw File Inventory",
    ]
    if raw_inventory:
        for item in raw_inventory:
            lines.append(f"- `{item['path']}` ({item['size_mb']} MB)")
    else:
        lines.append("- No files present in `data/raw/` yet.")

    lines.extend(["", "## Cancer Feasibility Summary"])
    if summaries:
        lines.append(
            "| Cancer | Cell lines | Pairs | Drugs | AUC % | IC50 % | RNA % | Mut % | Ext Cell Overlap | Ext Drug Overlap | Pass |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for s in summaries:
            lines.append(
                f"| {s.cancer_type} | {s.eligible_cell_lines} | {s.response_pairs} | "
                f"{s.unique_drugs} | {s.auc_non_null_rate:.1%} | {s.ic50_non_null_rate:.1%} | "
                f"{s.rna_coverage_rate:.1%} | {s.mutation_coverage_rate:.1%} | "
                f"{s.external_cell_line_overlap} | {s.external_drug_overlap} | {s.meets_minimum_thresholds} |"
            )
    else:
        lines.append("- Feasibility audit has not been run on response tables yet.")

    md_path = output_dir / "phase0_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def scan_raw_directory(raw_dir: Path) -> list[dict[str, Any]]:
    """List non-placeholder files in data/raw/ with sizes."""
    if not raw_dir.exists():
        return []
    items = []
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.name != ".gitkeep":
            items.append(
                {
                    "path": str(path.relative_to(raw_dir)),
                    "size_mb": round(path.stat().st_size / (1024**2), 3),
                }
            )
    return items


def main() -> None:
    """Run an environment and raw-inventory Phase 0 audit from the repo root."""
    root = Path(__file__).resolve().parents[3]
    env_info = inspect_environment(root)
    inventory = scan_raw_directory(root / "data" / "raw")
    json_path, md_path = write_phase0_report(
        root / "artifacts" / "phase0_audit",
        env_info=env_info,
        summaries=[],
        raw_inventory=inventory,
    )
    print(f"Wrote Phase 0 audit report: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
