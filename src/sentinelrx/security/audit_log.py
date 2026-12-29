"""Tamper-evident hash-chained audit trail for SentinelRX security events."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64
_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _lock_for_path(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


@dataclass(frozen=True)
class AuditEvent:
    """Single immutable audit-trail record."""

    timestamp_utc: str
    actor: str
    role: str
    action: str
    object_id: str
    object_version: str
    reason: str
    outcome: str
    details: dict[str, Any]
    prev_hash: str
    entry_hash: str


def _compute_entry_hash(payload: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex digest of an audit payload without entry_hash."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class AuditTrail:
    """Append-only JSONL audit log with SHA-256 hash chaining."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _lock_for_path(log_path)

    def _last_hash(self) -> str:
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            return GENESIS_HASH
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return GENESIS_HASH
        last = json.loads(lines[-1])
        return str(last["entry_hash"])

    def record(
        self,
        *,
        actor: str,
        role: str,
        action: str,
        object_id: str,
        object_version: str,
        reason: str,
        outcome: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Append a signed/chained audit event in a thread-safe critical section."""
        with self._lock:
            prev_hash = self._last_hash()
            body = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "actor": actor,
                "role": role,
                "action": action,
                "object_id": object_id,
                "object_version": object_version,
                "reason": reason,
                "outcome": outcome,
                "details": details or {},
                "prev_hash": prev_hash,
            }
            entry_hash = _compute_entry_hash(body)
            event = AuditEvent(entry_hash=entry_hash, **body)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(event), sort_keys=True) + "\n")
            return event

    def read_events(self) -> list[dict[str, Any]]:
        """Load all audit events from disk."""
        with self._lock:
            if not self.log_path.exists():
                return []
            lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            return [json.loads(ln) for ln in lines]

    def verify_chain(self) -> tuple[bool, str]:
        """Verify prev_hash linkage and entry_hash integrity across the entire log."""
        with self._lock:
            if not self.log_path.exists():
                return True, "Audit log does not exist yet (empty valid state)."
            expected_prev = GENESIS_HASH
            raw_lines = self.log_path.read_text(encoding="utf-8").splitlines()
            for idx, line in enumerate(raw_lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    return False, f"Corrupted JSON at audit line {idx}: {exc}"
                if record.get("prev_hash") != expected_prev:
                    return False, f"Hash-chain break at line {idx}: prev_hash mismatch."
                check_body = {k: v for k, v in record.items() if k != "entry_hash"}
                recomputed = _compute_entry_hash(check_body)
                if record.get("entry_hash") != recomputed:
                    return False, f"Tampered entry detected at line {idx}: entry_hash mismatch."
                expected_prev = str(record["entry_hash"])
            return True, "Audit chain verified."
