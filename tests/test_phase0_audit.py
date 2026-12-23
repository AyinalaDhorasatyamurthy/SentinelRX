"""Tests for Phase 0 data audit and feasibility logic."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sentinelrx.data.audit import (
    audit_cancer_feasibility,
    inspect_environment,
    select_pilot_cancer_type,
    write_phase0_report,
)


def test_audit_cancer_feasibility_computes_coverage_and_overlap() -> None:
    dev = pd.DataFrame(
        [
            {"cell_line_id": "CL1", "drug_id": "D1", "cancer_type": "breast", "auc": 0.4, "log_ic50": 1.1},
            {"cell_line_id": "CL2", "drug_id": "D2", "cancer_type": "breast", "auc": 0.8, "log_ic50": None},
            {"cell_line_id": "CL3", "drug_id": "D1", "cancer_type": "lung", "auc": 0.5, "log_ic50": -0.2},
            {"cell_line_id": "CL4", "drug_id": "D3", "cancer_type": "colorectal", "auc": None, "log_ic50": 0.3},
        ]
    )
    ext = pd.DataFrame(
        [
            {"cell_line_id": "CL1", "drug_id": "D1"},
            {"cell_line_id": "CL99", "drug_id": "D2"},
        ]
    )

    summaries = audit_cancer_feasibility(
        dev,
        rna_cell_line_ids={"CL1", "CL2", "CL3"},
        mutation_cell_line_ids={"CL1", "CL3", "CL4"},
        ext_responses=ext,
        min_cell_lines=2,
        min_drugs=2,
        min_pairs=2,
        min_ext_drug_overlap=2,
        min_auc_coverage=0.80,
    )

    by_name = {s.cancer_type: s for s in summaries}
    assert by_name["breast"].eligible_cell_lines == 2
    assert by_name["breast"].auc_non_null_rate == 1.0
    assert by_name["breast"].ic50_non_null_rate == 0.5
    assert by_name["breast"].rna_coverage_rate == 1.0
    assert by_name["breast"].mutation_coverage_rate == 0.5
    assert by_name["breast"].external_cell_line_overlap == 1
    assert by_name["breast"].external_drug_overlap == 2
    assert by_name["breast"].meets_minimum_thresholds is True

    assert by_name["lung"].meets_minimum_thresholds is False
    assert by_name["colorectal"].auc_non_null_rate == 0.0
    assert select_pilot_cancer_type(summaries) == "breast"


def test_audit_requires_mandatory_columns() -> None:
    bad_df = pd.DataFrame([{"cell_line_id": "CL1"}])
    with pytest.raises(ValueError, match="Missing required columns"):
        audit_cancer_feasibility(bad_df, set(), set())


def test_inspect_environment_and_report_creation(tmp_path: Path) -> None:
    env = inspect_environment(tmp_path)
    assert "python_version" in env
    assert env["disk_free_gb"] > 0

    json_path, md_path = write_phase0_report(tmp_path / "out", env, [], [])
    assert json_path.exists()
    assert md_path.exists()
