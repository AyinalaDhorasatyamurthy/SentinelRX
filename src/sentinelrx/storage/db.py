"""Relational persistence layer (SQLite default, PostgreSQL via DATABASE_URL).

Strictly isolated from data/raw/ and data/processed/ so application records,
issued PEPs, and future patient concordance reports never contaminate ML data.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Boolean, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class CellLineCatalog(Base):
    """Human-readable cell-line metadata joined from DepMap Model.csv."""

    __tablename__ = "cell_line_catalog"

    cell_line_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    cell_line_name: Mapped[str] = mapped_column(String(128))
    primary_disease: Mapped[str] = mapped_column(String(128))
    subtype: Mapped[str] = mapped_column(String(128))
    oncotree_code: Mapped[str] = mapped_column(String(32))
    primary_or_metastasis: Mapped[str] = mapped_column(String(64))
    sanger_model_id: Mapped[str] = mapped_column(String(32))
    display_label: Mapped[str] = mapped_column(String(256))


class CompoundCatalog(Base):
    """Verified compound identity and target/mechanism metadata."""

    __tablename__ = "compound_catalog"

    drug_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    drug_name: Mapped[str] = mapped_column(String(128))
    canonical_smiles: Mapped[str] = mapped_column(Text)
    inchikey: Mapped[str] = mapped_column(String(64))
    target: Mapped[str] = mapped_column(String(256))
    target_pathway: Mapped[str] = mapped_column(String(256))
    target_mechanism: Mapped[str] = mapped_column(String(256))
    pubchem_cid: Mapped[str] = mapped_column(String(64))
    registry_verified: Mapped[bool] = mapped_column(Boolean, default=True)


class PassportRecord(Base):
    """Persisted Prediction Evidence Passports (issued or abstained)."""

    __tablename__ = "passport_records"

    passport_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at_utc: Mapped[str] = mapped_column(String(64), index=True)
    actor: Mapped[str] = mapped_column(String(128))
    cell_line_id: Mapped[str] = mapped_column(String(32), index=True)
    cell_line_name: Mapped[str] = mapped_column(String(128))
    drug_id: Mapped[str] = mapped_column(String(64), index=True)
    drug_name: Mapped[str] = mapped_column(String(128))
    abstained: Mapped[bool] = mapped_column(Boolean)
    action: Mapped[str] = mapped_column(String(64))
    predicted_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    calibrated_std: Mapped[float | None] = mapped_column(Float, nullable=True)
    interval_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    interval_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_ood: Mapped[bool] = mapped_column(Boolean)
    compound_status: Mapped[str] = mapped_column(String(64))
    passport_json: Mapped[str] = mapped_column(Text)


class ConcordanceRun(Base):
    """Reserved isolated table for Drug Evidence Concordance runs (Stages 2-5)."""

    __tablename__ = "concordance_runs"

    run_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at_utc: Mapped[str] = mapped_column(String(64), index=True)
    actor: Mapped[str] = mapped_column(String(128))
    cancer_type: Mapped[str] = mapped_column(String(128))
    prescribed_drug: Mapped[str] = mapped_column(String(128))
    evidence_status: Mapped[str] = mapped_column(String(64))
    n_supporting: Mapped[int] = mapped_column(Integer, default=0)
    n_conflicting: Mapped[int] = mapped_column(Integer, default=0)
    n_missing: Mapped[int] = mapped_column(Integer, default=0)
    report_json: Mapped[str] = mapped_column(Text)


class SentinelDatabase:
    """Thread-safe SQLAlchemy repository wrapping SQLite or PostgreSQL."""

    def __init__(self, root: Path, database_url: str | None = None) -> None:
        self.root = root
        url = database_url or os.environ.get("SENTINELRX_DATABASE_URL", "").strip()
        if not url:
            db_dir = root / "data" / "app_db"
            db_dir.mkdir(parents=True, exist_ok=True)
            url = f"sqlite:///{(db_dir / 'sentinelrx.db').as_posix()}"
        self.database_url = url
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
        Base.metadata.create_all(self.engine)

    def seed_catalog_from_workspace(self) -> tuple[int, int]:
        """Populate cell_line_catalog and compound_catalog read-only from existing files."""
        proc = self.root / "data" / "processed"
        raw = self.root / "data" / "raw"
        dev_path = proc / "gdsc2_lung_responses.parquet"
        rna_path = proc / "lung_rna_expression.parquet"
        reg_path = proc / "compound_registry.parquet"

        dev_df = pd.read_parquet(dev_path) if dev_path.exists() else None
        if dev_df is not None:
            lung_ids = sorted(dev_df["cell_line_id"].astype(str).unique().tolist())
        elif rna_path.exists():
            lung_ids = sorted(pd.read_parquet(rna_path).index.astype(str).unique().tolist())
        else:
            lung_ids = []

        reg_df = pd.read_parquet(reg_path) if reg_path.exists() else pd.DataFrame()
        if not lung_ids and reg_df.empty:
            return 0, 0

        # Join DepMap Model.csv if present for human-readable names & subtypes
        model_csv = raw / "depmap" / "Model.csv"
        model_lookup: dict[str, dict[str, str]] = {}
        if model_csv.exists():
            m_df = pd.read_csv(
                model_csv,
                usecols=[
                    "ModelID",
                    "CellLineName",
                    "OncotreePrimaryDisease",
                    "OncotreeSubtype",
                    "OncotreeCode",
                    "PrimaryOrMetastasis",
                    "SangerModelID",
                ],
                low_memory=False,
            )
            for _, r in m_df[m_df["ModelID"].isin(lung_ids)].iterrows():
                mid = str(r["ModelID"]).strip()
                cname = str(r["CellLineName"]).strip() if pd.notna(r["CellLineName"]) and str(r["CellLineName"]).strip() else mid
                pdisease = str(r["OncotreePrimaryDisease"]).strip() if pd.notna(r["OncotreePrimaryDisease"]) and str(r["OncotreePrimaryDisease"]).strip() else "Lung Cancer"
                subtype = str(r["OncotreeSubtype"]).strip() if pd.notna(r["OncotreeSubtype"]) and str(r["OncotreeSubtype"]).strip() else "Unspecified"
                ocode = str(r["OncotreeCode"]).strip() if pd.notna(r["OncotreeCode"]) and str(r["OncotreeCode"]).strip() else "LUNG"
                porm = str(r["PrimaryOrMetastasis"]).strip() if pd.notna(r["PrimaryOrMetastasis"]) and str(r["PrimaryOrMetastasis"]).strip() else "Unknown"
                smid = str(r["SangerModelID"]).strip() if pd.notna(r["SangerModelID"]) else ""
                model_lookup[mid] = {
                    "cell_line_name": cname,
                    "primary_disease": pdisease,
                    "subtype": subtype,
                    "oncotree_code": ocode,
                    "primary_or_metastasis": porm,
                    "sanger_model_id": smid,
                }

        # Fallback names from processed dev_df if available
        dev_names: dict[str, dict[str, Any]] = {}
        if dev_df is not None and {"cell_line_id", "cell_line_name", "sanger_model_id"}.issubset(dev_df.columns):
            dev_names = (
                dev_df[["cell_line_id", "cell_line_name", "sanger_model_id"]]
                .drop_duplicates("cell_line_id")
                .set_index("cell_line_id")
                .to_dict("index")
            )

        # Compound targets from GDSC screened_compounds & DepMap PortalCompounds
        gdsc_targets: dict[int, tuple[str, str]] = {}
        sc_csv = raw / "gdsc" / "screened_compounds_rel_8.4.csv"
        if sc_csv.exists():
            sc_df = pd.read_csv(sc_csv)
            for _, r in sc_df.iterrows():
                gdsc_targets[int(r["DRUG_ID"])] = (
                    str(r["TARGET"]) if pd.notna(r["TARGET"]) else "",
                    str(r["TARGET_PATHWAY"]) if pd.notna(r["TARGET_PATHWAY"]) else "",
                )

        pc_targets: dict[str, tuple[str, str]] = {}
        pc_csv = raw / "depmap" / "PortalCompounds.csv"
        if pc_csv.exists():
            pc_df = pd.read_csv(
                pc_csv,
                usecols=["CompoundName", "TargetOrMechanism", "PubChemCID"],
                low_memory=False,
            )
            for _, r in pc_df.dropna(subset=["CompoundName"]).iterrows():
                nm = str(r["CompoundName"]).strip().lower()
                mech = str(r["TargetOrMechanism"]) if pd.notna(r["TargetOrMechanism"]) else ""
                cid = str(int(r["PubChemCID"])) if pd.notna(r["PubChemCID"]) else ""
                pc_targets[nm] = (mech, cid)

        with self.SessionLocal() as session:
            cell_count = 0
            for cid in lung_ids:
                meta = model_lookup.get(cid)
                if meta is None:
                    fallback = dev_names.get(cid, {})
                    meta = {
                        "cell_line_name": str(fallback.get("cell_line_name", cid)),
                        "primary_disease": "Lung Cancer",
                        "subtype": "Lung Cell Line",
                        "oncotree_code": "LUNG",
                        "primary_or_metastasis": "Unknown",
                        "sanger_model_id": str(fallback.get("sanger_model_id", "")),
                    }
                label = (
                    f"{cid} — {meta['cell_line_name']} "
                    f"({meta['subtype']}, {meta['oncotree_code']}, {meta['primary_or_metastasis']})"
                )
                session.merge(
                    CellLineCatalog(
                        cell_line_id=cid,
                        cell_line_name=meta["cell_line_name"],
                        primary_disease=meta["primary_disease"],
                        subtype=meta["subtype"],
                        oncotree_code=meta["oncotree_code"],
                        primary_or_metastasis=meta["primary_or_metastasis"],
                        sanger_model_id=meta["sanger_model_id"],
                        display_label=label,
                    )
                )
                cell_count += 1

            comp_count = 0
            if not reg_df.empty and "registry_verified" in reg_df.columns:
                verified_reg = reg_df[reg_df["registry_verified"].astype(bool)]
                for _, r in verified_reg.iterrows():
                    did = str(r["drug_id"])
                    dname = str(r["drug_name"])
                    gdsc_int = int(r["gdsc_drug_id"])
                    tgt, tpw = gdsc_targets.get(gdsc_int, ("", ""))
                    mech, pcid = pc_targets.get(dname.strip().lower(), ("", ""))
                    session.merge(
                        CompoundCatalog(
                            drug_id=did,
                            drug_name=dname,
                            canonical_smiles=str(r["canonical_smiles"]),
                            inchikey=str(r["inchikey"]),
                            target=tgt,
                            target_pathway=tpw,
                            target_mechanism=mech,
                            pubchem_cid=pcid,
                            registry_verified=True,
                        )
                    )
                    comp_count += 1

            session.commit()
        return cell_count, comp_count

    def list_cell_lines(self) -> list[dict[str, str]]:
        with self.SessionLocal() as session:
            rows = session.scalars(
                select(CellLineCatalog).order_by(CellLineCatalog.cell_line_name)
            ).all()
            return [
                {
                    "cell_line_id": r.cell_line_id,
                    "cell_line_name": r.cell_line_name,
                    "primary_disease": r.primary_disease,
                    "subtype": r.subtype,
                    "oncotree_code": r.oncotree_code,
                    "primary_or_metastasis": r.primary_or_metastasis,
                    "sanger_model_id": r.sanger_model_id,
                    "display_label": r.display_label,
                }
                for r in rows
            ]

    def list_compounds(self) -> list[dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = session.scalars(
                select(CompoundCatalog).order_by(CompoundCatalog.drug_name)
            ).all()
            return [
                {
                    "drug_id": r.drug_id,
                    "drug_name": r.drug_name,
                    "canonical_smiles": r.canonical_smiles,
                    "inchikey": r.inchikey,
                    "target": r.target,
                    "target_pathway": r.target_pathway,
                    "target_mechanism": r.target_mechanism,
                    "pubchem_cid": r.pubchem_cid,
                    "registry_verified": r.registry_verified,
                }
                for r in rows
            ]

    def save_passport(self, pep_dict: dict[str, Any], *, actor: str) -> None:
        pred = pep_dict["prediction"]
        pi = pep_dict.get("prediction_interval")
        dom = pep_dict["domain_fit"]
        sec = pep_dict["security_state"]
        lim = pep_dict["limitations_and_action"]

        with self.SessionLocal() as session:
            cell_row = session.get(CellLineCatalog, str(pred["cell_line_id"]))
            cell_name = cell_row.cell_line_name if cell_row else str(pred["cell_line_id"])
            rec = PassportRecord(
                passport_id=str(pep_dict["passport_id"]),
                created_at_utc=str(pep_dict.get("timestamp_utc") or datetime.now(timezone.utc).isoformat()),
                actor=actor,
                cell_line_id=str(pred["cell_line_id"]),
                cell_line_name=cell_name,
                drug_id=str(pred["compound_id"]),
                drug_name=str(pred.get("drug_name") or pred["compound_id"]),
                abstained=bool(pep_dict["abstained"]),
                action=str(lim["action"]),
                predicted_auc=pred["predicted_value"],
                calibrated_std=pi["calibrated_std"] if pi else None,
                interval_low=pi["low"] if pi else None,
                interval_high=pi["high"] if pi else None,
                is_ood=bool(dom.get("is_ood", False)),
                compound_status=str(sec["compound_identity_status"]),
                passport_json=json.dumps(pep_dict),
            )
            session.merge(rec)
            session.commit()

    def list_passports(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = session.scalars(
                select(PassportRecord)
                .order_by(PassportRecord.created_at_utc.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "passport_id": r.passport_id,
                    "created_at_utc": r.created_at_utc,
                    "actor": r.actor,
                    "cell_line_id": r.cell_line_id,
                    "cell_line_name": r.cell_line_name,
                    "drug_id": r.drug_id,
                    "drug_name": r.drug_name,
                    "abstained": r.abstained,
                    "action": r.action,
                    "predicted_auc": r.predicted_auc,
                    "calibrated_std": r.calibrated_std,
                    "interval_low": r.interval_low,
                    "interval_high": r.interval_high,
                    "is_ood": r.is_ood,
                    "compound_status": r.compound_status,
                }
                for r in rows
            ]

    def get_passport(self, passport_id: str) -> dict[str, Any] | None:
        with self.SessionLocal() as session:
            row = session.get(PassportRecord, passport_id)
            return json.loads(row.passport_json) if row is not None else None

    def save_concordance_run(self, report_dict: dict[str, Any], *, actor: str) -> None:
        cancer = report_dict.get("submitted_cancer_information") or {}
        drug = report_dict.get("specified_prescribed_drug") or {}
        conc = report_dict.get("concordance_summary") or {}
        with self.SessionLocal() as session:
            rec = ConcordanceRun(
                run_id=str(report_dict["run_id"]),
                created_at_utc=str(report_dict.get("generated_at_utc") or datetime.now(timezone.utc).isoformat()),
                actor=actor,
                cancer_type=str(cancer.get("cancer_type") or "Unspecified")[:128],
                prescribed_drug=str(drug.get("prescribed_drug_name") or "Unspecified")[:128],
                evidence_status=str(conc.get("evidence_sufficiency_status") or "unknown")[:64],
                n_supporting=len(report_dict.get("supporting_evidence") or []),
                n_conflicting=len(report_dict.get("conflicting_evidence") or []),
                n_missing=len(report_dict.get("missing_information") or []),
                report_json=json.dumps(report_dict),
            )
            session.merge(rec)
            session.commit()

    def list_concordance_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = session.scalars(
                select(ConcordanceRun)
                .order_by(ConcordanceRun.created_at_utc.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "run_id": r.run_id,
                    "created_at_utc": r.created_at_utc,
                    "actor": r.actor,
                    "cancer_type": r.cancer_type,
                    "prescribed_drug": r.prescribed_drug,
                    "evidence_status": r.evidence_status,
                    "n_supporting": r.n_supporting,
                    "n_conflicting": r.n_conflicting,
                    "n_missing": r.n_missing,
                }
                for r in rows
            ]

    def get_concordance_run(self, run_id: str) -> dict[str, Any] | None:
        with self.SessionLocal() as session:
            row = session.get(ConcordanceRun, run_id)
            return json.loads(row.report_json) if row is not None else None
