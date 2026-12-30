"""FastAPI research service for SentinelRX models, PEPs, explainability, and Security Shield."""

from __future__ import annotations

import ast
import base64
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sentinelrx.api.security import (
    AuthenticatedPrincipal,
    SlidingWindowRateLimiter,
    authenticate_request,
    enforce_api_permission,
    guard_text_input,
    load_api_keys,
)
from sentinelrx.concordance.concordance_engine import EvidenceConcordanceAnalyzer
from sentinelrx.concordance.drug_evidence import DrugEvidenceAnalyzer
from sentinelrx.concordance.experimental import ExperimentalEvidenceIntegrator
from sentinelrx.concordance.extractor import MolecularProfileExtractor
from sentinelrx.concordance.hgnc import get_hgnc_resolver
from sentinelrx.concordance.pathway_analysis import ReactomePathwayAnalyzer
from sentinelrx.concordance.pdf_extractor import PDFExtractionError, parse_pdf_report
from sentinelrx.concordance.report_builder import ConcordanceReportBuilder, render_concordance_markdown
from sentinelrx.passport.builder import PassportEngine
from sentinelrx.passport.schema import render_passport_markdown
from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.compound import depict_molecule_2d
from sentinelrx.security.manifest import IntegrityVerificationError, verify_manifest
from sentinelrx.storage.db import SentinelDatabase

PRECLINICAL_NOTICE = (
    "Preclinical cancer cell-line research prototype only. "
    "Not a clinical decision-support system; must not recommend patient treatment or diagnose disease."
)


class PassportQueryRequest(BaseModel):
    """Validated prediction & Prediction Evidence Passport request payload."""

    cell_line_id: str = Field(..., min_length=5, max_length=32)
    drug_id: str = Field(..., min_length=2, max_length=64)
    smiles: str = Field(..., min_length=1, max_length=512)
    drug_name: str | None = Field(default=None, max_length=128)
    allow_unregistered_novel_smiles: bool = True


class ModuleAValidateRequest(BaseModel):
    """Stage 2 Module A request supporting structured fields and optional report files."""

    sample_id: str | None = Field(default=None, max_length=128)
    cancer: dict[str, Any] | None = None
    cancer_type: str | None = Field(default=None, max_length=128)
    cancer_subtype: str | None = Field(default=None, max_length=128)
    cancer_stage: str | None = Field(default=None, max_length=64)
    prescribed_drug: dict[str, Any] | None = None
    drug_name: str | None = Field(default=None, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    identifier_type: str | None = Field(default=None, max_length=64)
    mutations: list[dict[str, Any]] = Field(default_factory=list)
    expression: list[dict[str, Any]] = Field(default_factory=list)
    copy_number: list[dict[str, Any]] = Field(default_factory=list)
    biomarkers: list[dict[str, Any]] = Field(default_factory=list)
    maf_text: str | None = Field(default=None, max_length=5000000)
    vcf_text: str | None = Field(default=None, max_length=5000000)
    expression_csv_text: str | None = Field(default=None, max_length=5000000)
    text_report: str | None = Field(default=None, max_length=5000000)
    pdf_base64: str | None = Field(default=None, max_length=5000000)


class ModuleBDrugRequest(BaseModel):
    """Stage 3 Module B request evaluating drug targets and biomarker evidence."""

    drug_name: str = Field(..., min_length=1, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    submitted_smiles: str | None = Field(default=None, max_length=512)
    profile: dict[str, Any] | None = None


class ModuleCPathwaysRequest(BaseModel):
    """Stage 3 Module C request mapping validated genes and drug targets onto Reactome."""

    profile: dict[str, Any]
    drug_name: str | None = Field(default=None, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    top_k: int = Field(default=12, ge=1, le=50)


class ModuleDExperimentalRequest(BaseModel):
    """Stage 4 Module D request retrieving GDSC2, CTRPv2, and read-only M4 predictions."""

    drug_name: str = Field(..., min_length=1, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    submitted_smiles: str | None = Field(default=None, max_length=512)
    representative_cell_line_id: str | None = Field(default=None, max_length=32)
    profile: dict[str, Any] | None = None
    run_live_prediction: bool = True


class ModuleEConcordanceRequest(BaseModel):
    """Stage 4 Module E end-to-end A->B->C->D->E evidence concordance request."""

    profile: dict[str, Any]
    drug_name: str | None = Field(default=None, max_length=128)
    drug_identifier: str | None = Field(default=None, max_length=128)
    submitted_smiles: str | None = Field(default=None, max_length=512)
    representative_cell_line_id: str | None = Field(default=None, max_length=32)
    maf_text: str | None = Field(default=None, max_length=5000000)
    vcf_text: str | None = Field(default=None, max_length=5000000)
    expression_csv_text: str | None = Field(default=None, max_length=5000000)
    text_report: str | None = Field(default=None, max_length=5000000)
    pdf_base64: str | None = Field(default=None, max_length=5000000)
    pdf_base64: str | None = Field(default=None, max_length=2000000)
    run_live_prediction: bool = True


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Required artifact not found: {path.name}",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(
    root: Path | None = None,
    *,
    api_keys: dict[str, dict[str, str]] | None = None,
    rate_limit_per_min: int = 120,
    database_url: str | None = None,
    local_dev_key: str | None = None,
    audit_log_path: Path | None = None,
) -> FastAPI:
    """Construct a secured FastAPI app bound to a SentinelRX workspace root."""
    ws_root = root or Path(__file__).resolve().parents[3]
    resolved_keys = load_api_keys(api_keys)
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_per_min, window_seconds=60)
    audit = AuditTrail(audit_log_path or (ws_root / "artifacts" / "audit" / "audit_log.jsonl"))
    db = SentinelDatabase(ws_root, database_url=database_url)
    db.seed_catalog_from_workspace()

    frontend_dir = ws_root / "app" / "frontend"

    app = FastAPI(
        title="SentinelRX Research API",
        version="1.1.0",
        description=PRECLINICAL_NOTICE,
    )

    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    def _auth_and_permit(
        request: Request,
        x_api_key: str | None,
        permission: str,
        object_id: str,
    ) -> AuthenticatedPrincipal:
        client_id = request.client.host if request.client else "unknown"
        limiter.check(x_api_key or client_id)
        principal = authenticate_request(
            x_api_key=x_api_key,
            api_keys=resolved_keys,
            audit=audit,
            client_host=client_id,
        )
        enforce_api_permission(
            principal=principal,
            permission=permission,
            object_id=object_id,
            audit=audit,
        )
        return principal

    @app.get("/", include_in_schema=False)
    def serve_workbench() -> Any:
        index = frontend_dir / "index.html"
        if index.exists():
            return FileResponse(index)
        return {"service": "SentinelRX Research API", "notice": PRECLINICAL_NOTICE}

    @app.get("/health")
    def health() -> dict[str, Any]:
        chain_ok, chain_msg = audit.verify_chain()
        db_backend = "postgresql" if db.database_url.startswith("postgresql") else "sqlite"
        return {
            "status": "ok",
            "scope": "preclinical_cell_line_research",
            "notice": PRECLINICAL_NOTICE,
            "audit_chain_ok": chain_ok,
            "audit_message": chain_msg,
            "database_backend": db_backend,
        }

    @app.get("/v1/session/local-dev")
    def local_dev_session(request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else ""
        if local_dev_key and client_ip in {"127.0.0.1", "::1", "testclient"}:
            return {"enabled": True, "api_key": local_dev_key, "role": "admin"}
        return {"enabled": False}

    @app.get("/v1/catalog")
    def get_catalog(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "predict:read", "lung_catalog")
        cells = db.list_cell_lines()
        compounds = db.list_compounds()
        return {
            "notice": PRECLINICAL_NOTICE,
            "cell_line_ids": [c["cell_line_id"] for c in cells],
            "cell_lines": cells,
            "verified_compounds": compounds,
        }

    @app.get("/v1/models/comparison")
    def get_model_comparison(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "metrics:read", "models_comparison")
        p4 = _read_json(ws_root / "artifacts" / "phase4_comparators" / "all_models_comparison.json")
        p5 = _read_json(ws_root / "artifacts" / "phase5_reliability" / "reliability_report.json")
        combined = list(p4["results"]) + [
            {
                "model": p5["model"],
                "input_contract": "RNA (top-512) + DamagingMut (top-128+burden) + MorganFP (512)",
                "cv_global_oof": p5["cv_global_oof"],
                "cv_fold_rmse_mean": p5["cv_fold_rmse_mean"],
                "cv_fold_rmse_std": p5["cv_fold_rmse_std"],
                "cv_per_drug_summary": p5["cv_per_drug_summary"],
                "external_ctrpv2": p5["external_ctrpv2_accuracy"],
                "compute": p5["compute"],
            }
        ]
        return {"notice": PRECLINICAL_NOTICE, "models": combined}

    @app.get("/v1/models/per-drug")
    def get_per_drug_metrics(
        request: Request,
        model: str | None = Query(default=None, max_length=64),
        limit: int = Query(default=500, ge=1, le=2000),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "metrics:read", "per_drug_metrics")
        frames = []
        p2 = ws_root / "artifacts" / "phase2_baselines" / "per_drug_metrics.csv"
        p4 = ws_root / "artifacts" / "phase4_comparators" / "phase4_per_drug_metrics.csv"
        p5 = ws_root / "artifacts" / "phase5_reliability" / "gaussnn_per_drug_metrics.csv"
        if p2.exists():
            frames.append(pd.read_csv(p2))
        if p4.exists():
            frames.append(pd.read_csv(p4))
        if p5.exists():
            df5 = pd.read_csv(p5)
            df5["model"] = "M4_GaussNNEns"
            frames.append(df5)
        if not frames:
            raise HTTPException(status_code=404, detail="No per-drug metrics files found.")
        merged = pd.concat(frames, ignore_index=True)
        if model:
            clean_m = guard_text_input(model, "model")
            merged = merged[merged["model"] == clean_m]
        return {
            "notice": PRECLINICAL_NOTICE,
            "count": int(min(len(merged), limit)),
            "records": merged.head(limit).fillna("").to_dict("records"),
        }

    @app.get("/v1/reliability")
    def get_reliability(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "metrics:read", "reliability_report")
        rep = _read_json(ws_root / "artifacts" / "phase5_reliability" / "reliability_report.json")
        return {"notice": PRECLINICAL_NOTICE, **rep}

    @app.get("/v1/explainability")
    def get_explainability(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "metrics:read", "explainability_report")
        rep = _read_json(ws_root / "artifacts" / "phase6_explainability" / "explainability_report.json")
        return {"notice": PRECLINICAL_NOTICE, **rep}

    @app.get("/v1/security/status")
    def get_security_status(
        request: Request,
        include_raw: bool = Query(default=True),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "audit:read", "security_status")
        checks: dict[str, Any] = {}
        manifest_targets = [
            ("processed_data", ws_root / "data" / "processed", ws_root / "data" / "manifests" / "processed_manifest.json"),
            ("phase5_models", ws_root / "artifacts" / "phase5_reliability" / "models", ws_root / "artifacts" / "phase5_reliability" / "models_manifest.json"),
        ]
        if include_raw:
            manifest_targets.insert(
                0,
                ("raw_data", ws_root / "data" / "raw", ws_root / "data" / "manifests" / "raw_manifest.json"),
            )
        for label, dir_p, man_p in manifest_targets:
            if not man_p.exists():
                checks[label] = {"ok": False, "detail": "Manifest missing"}
                continue
            try:
                files = verify_manifest(dir_p, man_p)
                checks[label] = {"ok": True, "verified_files": len(files)}
            except IntegrityVerificationError as exc:
                checks[label] = {"ok": False, "detail": str(exc)}

        chain_ok, chain_msg = audit.verify_chain()
        q_sum_path = ws_root / "data" / "quarantine" / "gdsc2_lung_quarantine_summary.json"
        q_sum = json.loads(q_sum_path.read_text(encoding="utf-8")) if q_sum_path.exists() else {}
        return {
            "notice": PRECLINICAL_NOTICE,
            "integrity_checks": checks,
            "audit_chain_ok": chain_ok,
            "audit_chain_message": chain_msg,
            "quarantine_summary": q_sum,
        }

    @app.get("/v1/audit/events")
    def get_audit_events(
        request: Request,
        limit: int = Query(default=25, ge=1, le=200),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "audit:read", "audit_log")
        events = audit.read_events()
        chain_ok, chain_msg = audit.verify_chain()
        return {
            "audit_chain_ok": chain_ok,
            "audit_chain_message": chain_msg,
            "total_events": len(events),
            "events": events[-limit:][::-1],
        }

    @app.post("/v1/predict/passport")
    def create_passport(
        payload: PassportQueryRequest,
        request: Request,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
        x_api_key: str | None = Header(default=None),
    ) -> Any:
        principal = _auth_and_permit(
            request,
            x_api_key,
            "predict:read",
            f"{payload.cell_line_id}::{payload.drug_id}",
        )
        cid = guard_text_input(payload.cell_line_id, "cell_line_id")
        did = guard_text_input(payload.drug_id, "drug_id")
        smi = guard_text_input(payload.smiles, "smiles")
        dname = guard_text_input(payload.drug_name, "drug_name") if payload.drug_name else None

        engine = PassportEngine(ws_root)
        pep = engine.generate_passport(
            cell_line_id=cid,
            drug_id=did,
            smiles=smi,
            drug_name=dname,
            actor=principal.actor,
            role=principal.role,
            allow_unregistered_novel_smiles=payload.allow_unregistered_novel_smiles,
        )
        pep_dict = pep.to_dict()
        db.save_passport(pep_dict, actor=principal.actor)
        if format == "markdown":
            return PlainTextResponse(render_passport_markdown(pep), media_type="text/markdown")
        return pep_dict

    @app.get("/v1/passports/history")
    def list_passport_history(
        request: Request,
        limit: int = Query(default=30, ge=1, le=200),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "passport:read", "passport_history")
        return {"records": db.list_passports(limit=limit)}

    @app.get("/v1/passports/{passport_id}")
    def get_persisted_passport(
        passport_id: str,
        request: Request,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
        x_api_key: str | None = Header(default=None),
    ) -> Any:
        _auth_and_permit(request, x_api_key, "passport:read", passport_id)
        clean_id = guard_text_input(passport_id, "passport_id")
        pep = db.get_passport(clean_id)
        if pep is None:
            raise HTTPException(status_code=404, detail=f"Passport '{clean_id}' not found.")
        if format == "markdown":
            return PlainTextResponse(render_passport_markdown(pep), media_type="text/markdown")
        return pep

    @app.post("/v1/concordance/module-a/validate")
    def validate_module_a_profile(
        payload: ModuleAValidateRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        principal = _auth_and_permit(
            request,
            x_api_key,
            "predict:read",
            payload.sample_id or "module_a_profile",
        )
        extractor = MolecularProfileExtractor(root=ws_root)
        structured = payload.model_dump(
            exclude={"maf_text", "vcf_text", "expression_csv_text", "text_report"},
            exclude_none=True,
        )
        extra_bundles = []
        if payload.pdf_base64 and payload.pdf_base64.strip():
            try:
                raw_bytes = base64.b64decode(payload.pdf_base64.strip(), validate=True)
                _, pdf_bundle = parse_pdf_report(raw_bytes, source_id="uploaded_report.pdf")
                extra_bundles.append(pdf_bundle)
            except (ValueError, PDFExtractionError) as exc:
                raise HTTPException(status_code=422, detail=f"PDF extraction failed: {exc}") from exc

        profile = extractor.extract_from_documents(
            payload=structured,
            maf_text=payload.maf_text,
            vcf_text=payload.vcf_text,
            expression_csv_text=payload.expression_csv_text,
            text_report=payload.text_report,
            extra_bundles=extra_bundles,
            sample_id=payload.sample_id,
        )
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:module_a_validate",
            object_id=profile.profile_id,
            object_version="module_a_v1.0",
            reason=f"Extracted molecular profile for sample={profile.sample_id}",
            outcome="ALLOWED",
            details={"requires_manual_review": profile.completeness_summary.get("requires_manual_review")},
        )
        return profile.model_dump(mode="json")

    @app.get("/v1/concordance/module-a/gene/{symbol}")
    def resolve_module_a_gene(
        symbol: str,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "predict:read", symbol)
        resolver = get_hgnc_resolver(str(ws_root))
        res = resolver.resolve(symbol)
        return {
            "raw_symbol": res.raw_symbol,
            "gene_symbol": res.gene_symbol,
            "hgnc_id": res.hgnc_id,
            "entrez_id": res.entrez_id,
            "ensembl_gene_id": res.ensembl_gene_id,
            "status": res.status,
            "candidates": list(res.candidates),
            "message": res.message,
        }

    @app.get("/v1/concordance/module-a/samples")
    def get_module_a_samples(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "predict:read", "module_a_samples")
        sample_file = ws_root / "examples" / "concordance" / "sample_profiles.json"
        if not sample_file.exists():
            return {"samples": []}
        return {"samples": json.loads(sample_file.read_text(encoding="utf-8"))}

    @app.post("/v1/concordance/module-b/drug-evidence")
    def analyze_module_b_drug_evidence(
        payload: ModuleBDrugRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        principal = _auth_and_permit(request, x_api_key, "predict:read", payload.drug_name)
        extractor = MolecularProfileExtractor(root=ws_root)
        prof = extractor.validate_structured(payload.profile) if payload.profile else None
        analyzer = DrugEvidenceAnalyzer(root=ws_root)
        ev = analyzer.analyze_drug(
            drug_name=payload.drug_name,
            drug_identifier=payload.drug_identifier,
            submitted_smiles=payload.submitted_smiles,
            profile=prof,
        )
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:module_b_drug_evidence",
            object_id=ev.drug_name,
            object_version="module_b_v1.0",
            reason=f"Analyzed drug evidence availability={ev.evidence_availability}",
            outcome="ALLOWED",
        )
        return ev.model_dump(mode="json")

    @app.post("/v1/concordance/module-c/pathways")
    def analyze_module_c_pathways(
        payload: ModuleCPathwaysRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        principal = _auth_and_permit(
            request,
            x_api_key,
            "predict:read",
            payload.drug_name or "module_c_pathways",
        )
        extractor = MolecularProfileExtractor(root=ws_root)
        prof = extractor.validate_structured(payload.profile)
        drug_name = payload.drug_name or prof.prescribed_drug.drug_name
        drug_id = payload.drug_identifier or prof.prescribed_drug.drug_identifier
        drug_ev = DrugEvidenceAnalyzer(root=ws_root).analyze_drug(
            drug_name=drug_name,
            drug_identifier=drug_id,
            profile=prof,
        )
        pw = ReactomePathwayAnalyzer(root=ws_root).analyze_pathways(
            profile=prof,
            drug_evidence=drug_ev,
            top_k=payload.top_k,
        )
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:module_c_pathways",
            object_id=prof.profile_id,
            object_version="module_c_v1.0",
            reason=f"Mapped {len(pw.mapped_patient_genes)} patient genes onto Reactome",
            outcome="ALLOWED",
        )
        return pw.model_dump(mode="json")

    @app.post("/v1/concordance/module-d/experimental")
    def analyze_module_d_experimental(
        payload: ModuleDExperimentalRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        principal = _auth_and_permit(request, x_api_key, "predict:read", payload.drug_name)
        extractor = MolecularProfileExtractor(root=ws_root)
        prof = extractor.validate_structured(payload.profile) if payload.profile else None
        drug_ev = DrugEvidenceAnalyzer(root=ws_root).analyze_drug(
            drug_name=payload.drug_name,
            drug_identifier=payload.drug_identifier,
            submitted_smiles=payload.submitted_smiles,
            profile=prof,
        )
        exp_res = ExperimentalEvidenceIntegrator(root=ws_root).integrate(
            drug_evidence=drug_ev,
            profile=prof,
            representative_cell_line_id=payload.representative_cell_line_id,
            actor=principal.actor,
            role=principal.role,
            run_live_prediction=payload.run_live_prediction,
        )
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:module_d_experimental",
            object_id=exp_res.drug_name,
            object_version="module_d_v1.0",
            reason=f"Integrated GDSC2={exp_res.gdsc2_evidence.found} CTRPv2={exp_res.ctrpv2_independent_validation.found}",
            outcome="ALLOWED",
        )
        return exp_res.model_dump(mode="json")

    def _run_full_concordance_pipeline(
        payload: ModuleEConcordanceRequest,
        principal: AuthenticatedPrincipal,
    ) -> dict[str, Any]:
        extractor = MolecularProfileExtractor(root=ws_root)
        extra_bundles = []
        if payload.pdf_base64 and payload.pdf_base64.strip():
            try:
                raw_bytes = base64.b64decode(payload.pdf_base64.strip(), validate=True)
                _, pdf_bundle = parse_pdf_report(raw_bytes, source_id="uploaded_report.pdf")
                extra_bundles.append(pdf_bundle)
            except (ValueError, PDFExtractionError) as exc:
                raise HTTPException(status_code=422, detail=f"PDF extraction failed: {exc}") from exc

        prof = extractor.extract_from_documents(
            payload=payload.profile,
            maf_text=payload.maf_text,
            vcf_text=payload.vcf_text,
            expression_csv_text=payload.expression_csv_text,
            text_report=payload.text_report,
            extra_bundles=extra_bundles,
        )

        dname = payload.drug_name or prof.prescribed_drug.drug_name
        did = payload.drug_identifier or prof.prescribed_drug.drug_identifier
        drug_ev = DrugEvidenceAnalyzer(root=ws_root).analyze_drug(
            drug_name=dname,
            drug_identifier=did,
            submitted_smiles=payload.submitted_smiles,
            profile=prof,
        )
        pw = ReactomePathwayAnalyzer(root=ws_root).analyze_pathways(
            profile=prof,
            drug_evidence=drug_ev,
        )
        exp_res = ExperimentalEvidenceIntegrator(root=ws_root).integrate(
            drug_evidence=drug_ev,
            profile=prof,
            representative_cell_line_id=payload.representative_cell_line_id,
            actor=principal.actor,
            role=principal.role,
            run_live_prediction=payload.run_live_prediction,
        )
        conc = EvidenceConcordanceAnalyzer().analyze(
            profile=prof,
            drug_evidence=drug_ev,
            pathway_analysis=pw,
            experimental=exp_res,
        )
        report = ConcordanceReportBuilder().build(
            profile=prof,
            drug_evidence=drug_ev,
            pathway_analysis=pw,
            experimental=exp_res,
            concordance=conc,
        )
        return {
            "profile": prof,
            "drug_ev": drug_ev,
            "pw": pw,
            "exp_res": exp_res,
            "conc": conc,
            "report": report,
        }

    @app.post("/v1/concordance/module-e/concordance")
    def analyze_module_e_concordance(
        payload: ModuleEConcordanceRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        principal = _auth_and_permit(
            request,
            x_api_key,
            "predict:read",
            payload.drug_name or str(payload.profile.get("sample_id") or "concordance_e"),
        )
        out = _run_full_concordance_pipeline(payload, principal)
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:module_e_analyze",
            object_id=out["profile"].profile_id,
            object_version="module_e_v1.0",
            reason=f"Concordance status={out['conc'].evidence_sufficiency_status}",
            outcome="ALLOWED",
        )
        return {
            "module_a_profile": out["profile"].model_dump(mode="json"),
            "module_b_drug_evidence": out["drug_ev"].model_dump(mode="json"),
            "module_c_pathways": out["pw"].model_dump(mode="json"),
            "module_d_experimental": out["exp_res"].model_dump(mode="json"),
            "module_e_concordance": out["conc"].model_dump(mode="json"),
        }

    @app.post("/v1/concordance/runs")
    def create_concordance_run(
        payload: ModuleEConcordanceRequest,
        request: Request,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
        x_api_key: str | None = Header(default=None),
    ) -> Any:
        principal = _auth_and_permit(
            request,
            x_api_key,
            "predict:read",
            payload.drug_name or str(payload.profile.get("sample_id") or "concordance_run"),
        )
        out = _run_full_concordance_pipeline(payload, principal)
        report_dict = out["report"].model_dump(mode="json")
        db.save_concordance_run(report_dict, actor=principal.actor)
        audit.record(
            actor=principal.actor,
            role=principal.role,
            action="concordance:report_generate",
            object_id=report_dict["run_id"],
            object_version="module_f_v1.0",
            reason=f"Generated & persisted concordance report status={out['conc'].evidence_sufficiency_status}",
            outcome="ALLOWED",
        )
        if format == "markdown":
            return PlainTextResponse(render_concordance_markdown(report_dict), media_type="text/markdown")
        return report_dict

    @app.get("/v1/concordance/runs")
    def list_concordance_history(
        request: Request,
        limit: int = Query(default=30, ge=1, le=200),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "passport:read", "concordance_history")
        return {"records": db.list_concordance_runs(limit=limit)}

    @app.get("/v1/concordance/runs/{run_id}")
    def get_concordance_run_detail(
        run_id: str,
        request: Request,
        format: str = Query(default="json", pattern="^(json|markdown)$"),
        x_api_key: str | None = Header(default=None),
    ) -> Any:
        _auth_and_permit(request, x_api_key, "passport:read", run_id)
        clean_id = guard_text_input(run_id, "run_id")
        rep = db.get_concordance_run(clean_id)
        if rep is None:
            raise HTTPException(status_code=404, detail=f"Concordance run '{clean_id}' not found.")
        if format == "markdown":
            return PlainTextResponse(render_concordance_markdown(rep), media_type="text/markdown")
        return rep

    @app.get("/v1/chemistry/molecule")
    def depict_chemistry_molecule(
        request: Request,
        smiles: str | None = Query(default=None, max_length=512),
        drug_name: str | None = Query(default=None, max_length=128),
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "predict:read", drug_name or "molecule_depict")
        target_smiles = smiles
        resolved_name = drug_name
        if not target_smiles and drug_name:
            clean_dn = guard_text_input(drug_name, "drug_name")
            ev = DrugEvidenceAnalyzer(root=ws_root).analyze_drug(drug_name=clean_dn)
            target_smiles = ev.canonical_smiles
            resolved_name = ev.drug_name
        if not target_smiles:
            return {"valid": False, "drug_name": resolved_name, "error": "No SMILES available for compound depiction."}
        clean_smi = guard_text_input(target_smiles, "smiles")
        dep = depict_molecule_2d(clean_smi)
        dep["drug_name"] = resolved_name or clean_smi
        return dep

    @app.get("/v1/validation/suite")
    def get_validation_suite_inventory(
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _auth_and_permit(request, x_api_key, "metrics:read", "validation_suite_inventory")
        tests_dir = ws_root / "tests"
        files_out: list[dict[str, Any]] = []
        total_cases = 0
        if tests_dir.exists():
            for tf in sorted(tests_dir.glob("test_*.py")):
                try:
                    tree = ast.parse(tf.read_text(encoding="utf-8"))
                    mod_doc = ast.get_docstring(tree) or ""
                    cases = [
                        node.name
                        for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
                    ]
                    total_cases += len(cases)
                    files_out.append(
                        {
                            "file": tf.name,
                            "summary": mod_doc.splitlines()[0] if mod_doc else tf.stem,
                            "test_cases": cases,
                            "count": len(cases),
                        }
                    )
                except Exception:
                    continue
        return {
            "total_files": len(files_out),
            "total_test_functions": total_cases,
            "files": files_out,
        }

    return app


def _default_app() -> FastAPI:
    root = Path(__file__).resolve().parents[3]
    env_keys = load_api_keys(None)
    dev_key: str | None = None
    if not env_keys and os.environ.get("SENTINELRX_LOCAL_DEV") == "1":
        dev_key = "sentinelrx-local-admin-dev"
        env_keys = {dev_key: {"actor": "local_researcher", "role": "admin"}}
    return create_app(root, api_keys=env_keys, local_dev_key=dev_key)


app = _default_app()
