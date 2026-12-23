"""Cryptographic manifest generation and fail-closed integrity verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class IntegrityVerificationError(RuntimeError):
    """Raised when a file or artifact fails cryptographic manifest verification."""


@dataclass(frozen=True)
class ManifestEntry:
    """Tracked provenance and SHA-256 checksum for a single file."""

    relative_path: str
    sha256: str
    size_bytes: int
    source: str
    release: str
    licence: str


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    root_dir: Path,
    manifest_path: Path,
    metadata_by_relpath: dict[str, dict[str, str]] | None = None,
    *,
    ignore_names: set[str] | None = None,
) -> dict[str, Any]:
    """Scan root_dir, hash all files, and persist an immutable provenance manifest."""
    meta = metadata_by_relpath or {}
    ignored = ignore_names or {".gitkeep"}
    entries: list[ManifestEntry] = []

    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.name in ignored:
            continue
        rel = path.relative_to(root_dir).as_posix()
        info = meta.get(rel, {})
        entries.append(
            ManifestEntry(
                relative_path=rel,
                sha256=sha256_file(path),
                size_bytes=path.stat().st_size,
                source=info.get("source", "unspecified"),
                release=info.get("release", "unspecified"),
                licence=info.get("licence", "unspecified"),
            )
        )

    payload = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_dir": str(root_dir),
        "file_count": len(entries),
        "entries": [asdict(e) for e in entries],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_manifest(
    root_dir: Path,
    manifest_path: Path,
    *,
    allow_untracked: bool = False,
    ignore_names: set[str] | None = None,
) -> list[str]:
    """Verify every file in manifest_path matches its recorded size and SHA-256 hash.

    Raises IntegrityVerificationError on any missing, modified, or unexpected file.
    """
    if not manifest_path.exists():
        raise IntegrityVerificationError(f"Manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    expected_paths: set[str] = set()
    failures: list[str] = []

    for entry in entries:
        rel = entry["relative_path"]
        expected_paths.add(rel)
        target = root_dir / rel
        if not target.exists():
            failures.append(f"Missing file: {rel}")
            continue
        actual_size = target.stat().st_size
        if actual_size != int(entry["size_bytes"]):
            failures.append(
                f"Size mismatch for {rel}: expected {entry['size_bytes']}, got {actual_size}"
            )
            continue
        actual_hash = sha256_file(target)
        if actual_hash != entry["sha256"]:
            failures.append(
                f"SHA-256 mismatch for {rel}: expected {entry['sha256']}, got {actual_hash}"
            )

    if not allow_untracked:
        ignored = ignore_names or {".gitkeep"}
        for path in sorted(root_dir.rglob("*")):
            if path.is_file() and path.name not in ignored:
                rel = path.relative_to(root_dir).as_posix()
                if rel not in expected_paths:
                    failures.append(f"Untracked/unapproved file present: {rel}")

    if failures:
        raise IntegrityVerificationError("; ".join(failures))
    return sorted(expected_paths)
