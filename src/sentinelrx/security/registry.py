"""Versioned model release registry with SHA-256 verification and rollback."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.manifest import IntegrityVerificationError, sha256_file
from sentinelrx.security.rbac import require_permission


@dataclass(frozen=True)
class ModelReleaseRecord:
    """Single immutable release record for a trained SentinelRX model artifact."""

    version: str
    model_name: str
    artifact_relpath: str
    artifact_sha256: str
    config_sha256: str
    released_by: str
    released_at_utc: str
    status: str  # "active", "archived", "compromised", "rolled_back"
    notes: str


class ModelReleaseRegistry:
    """Manages hashed model releases, pre-inference verification, and safe rollback."""

    def __init__(self, root: Path, registry_path: Path | None = None) -> None:
        self.root = root
        self.registry_path = registry_path or (root / "artifacts" / "registry" / "model_registry.json")
        self.audit = AuditTrail(root / "artifacts" / "audit" / "audit_log.jsonl")

    def _load(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"active_version": None, "releases": []}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save(self, payload: dict[str, Any]) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def release(
        self,
        *,
        version: str,
        model_name: str,
        artifact_path: Path,
        config_path: Path,
        actor: str,
        role: str,
        notes: str = "",
    ) -> ModelReleaseRecord:
        """Hash weights + config and publish a release (requires model:release RBAC)."""
        require_permission(
            actor=actor,
            role=role,
            permission="model:release",
            object_id=f"{model_name}:{version}",
            object_version=version,
            reason=notes or "Publish verified model release",
            audit=self.audit,
        )
        if not artifact_path.exists() or not config_path.exists():
            raise FileNotFoundError("Artifact or config file missing for release.")

        art_sha = sha256_file(artifact_path)
        cfg_sha = sha256_file(config_path)
        rel_art = artifact_path.resolve().relative_to(self.root.resolve()).as_posix()

        data = self._load()
        for rel in data["releases"]:
            if rel["version"] == version:
                raise ValueError(f"Release version '{version}' already exists.")
            if rel["status"] == "active":
                rel["status"] = "archived"

        rec = ModelReleaseRecord(
            version=version,
            model_name=model_name,
            artifact_relpath=rel_art,
            artifact_sha256=art_sha,
            config_sha256=cfg_sha,
            released_by=actor,
            released_at_utc=datetime.now(timezone.utc).isoformat(),
            status="active",
            notes=notes,
        )
        data["active_version"] = version
        data["releases"].append(asdict(rec))
        self._save(data)
        return rec

    def verify_active_release(self, config_path: Path | None = None) -> ModelReleaseRecord:
        """Verify active model weights and config hashes before allowing inference."""
        data = self._load()
        active_ver = data.get("active_version")
        if not active_ver:
            raise IntegrityVerificationError("No active model release found in registry.")

        matches = [r for r in data["releases"] if r["version"] == active_ver]
        if not matches:
            raise IntegrityVerificationError(f"Active release '{active_ver}' missing from registry.")
        rec = matches[-1]

        art_path = self.root / rec["artifact_relpath"]
        if not art_path.exists():
            raise IntegrityVerificationError(f"Active model artifact missing: {rec['artifact_relpath']}")
        actual_art_sha = sha256_file(art_path)
        if actual_art_sha != rec["artifact_sha256"]:
            raise IntegrityVerificationError(
                f"Model weights tampering detected for '{active_ver}': "
                f"expected {rec['artifact_sha256']}, got {actual_art_sha}"
            )

        if config_path is not None:
            if not config_path.exists():
                raise IntegrityVerificationError(f"Model config missing: {config_path}")
            actual_cfg_sha = sha256_file(config_path)
            if actual_cfg_sha != rec["config_sha256"]:
                raise IntegrityVerificationError(
                    f"Model config tampering detected for '{active_ver}': "
                    f"expected {rec['config_sha256']}, got {actual_cfg_sha}"
                )

        return ModelReleaseRecord(**rec)

    def rollback(
        self,
        *,
        target_version: str | None = None,
        actor: str,
        role: str,
        reason: str,
        mark_current_compromised: bool = True,
    ) -> ModelReleaseRecord:
        """Restore a verified previous release while preserving full incident history."""
        require_permission(
            actor=actor,
            role=role,
            permission="model:rollback",
            object_id=target_version or "previous_known_good",
            object_version=target_version or "rollback",
            reason=reason,
            audit=self.audit,
        )

        data = self._load()
        current_ver = data.get("active_version")
        releases = data["releases"]

        for rel in releases:
            if rel["version"] == current_ver and rel["status"] == "active":
                rel["status"] = "compromised" if mark_current_compromised else "rolled_back"

        candidates = [
            r
            for r in reversed(releases)
            if r["version"] != current_ver and r["status"] in {"archived", "rolled_back"}
        ]
        if target_version is not None:
            candidates = [r for r in candidates if r["version"] == target_version]

        if not candidates:
            raise IntegrityVerificationError("No valid previous known-good release available for rollback.")

        chosen = candidates[0]
        art_path = self.root / chosen["artifact_relpath"]
        if not art_path.exists() or sha256_file(art_path) != chosen["artifact_sha256"]:
            raise IntegrityVerificationError(
                f"Rollback target '{chosen['version']}' failed integrity verification."
            )

        chosen["status"] = "active"
        data["active_version"] = chosen["version"]
        self._save(data)

        self.audit.record(
            actor=actor,
            role=role,
            action="model:rollback_completed",
            object_id=chosen["model_name"],
            object_version=chosen["version"],
            reason=reason,
            outcome="ALLOWED",
            details={"rolled_back_from": current_ver, "restored_version": chosen["version"]},
        )
        return ModelReleaseRecord(**chosen)
