"""API authentication, RBAC dependency, sliding-window rate limiter, and payload guards."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from fastapi import Header, HTTPException, Request, status

from sentinelrx.security.audit_log import AuditTrail
from sentinelrx.security.rbac import AuthorizationError, require_permission

INJECTION_PATTERN = re.compile(r"(;|--|\bDROP\s+TABLE\b|\bSELECT\s+\*|<script\b)", re.IGNORECASE)


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Verified caller identity and role."""

    actor: str
    role: str
    key_fingerprint: str


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded ({self.max_requests} requests per {self.window_seconds}s).",
            )
        bucket.append(now)


def load_api_keys(explicit_keys: dict[str, dict[str, str]] | None = None) -> dict[str, dict[str, str]]:
    """Load API key mappings from explicit arg or SENTINELRX_API_KEYS_JSON env var."""
    if explicit_keys is not None:
        return explicit_keys
    raw = os.environ.get("SENTINELRX_API_KEYS_JSON", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("SENTINELRX_API_KEYS_JSON must decode to a JSON object.")
        return parsed
    return {}


def authenticate_request(
    *,
    x_api_key: str | None,
    api_keys: dict[str, dict[str, str]],
    audit: AuditTrail,
    client_host: str,
) -> AuthenticatedPrincipal:
    """Constant-time API key verification; fails closed if unauthenticated."""
    if not api_keys:
        audit.record(
            actor=client_host,
            role="anonymous",
            action="api:auth",
            object_id="sentinelrx_api",
            object_version="v1",
            reason="API called with no configured API keys",
            outcome="DENIED",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication keys are not configured.",
        )

    if not x_api_key:
        audit.record(
            actor=client_host,
            role="anonymous",
            action="api:auth",
            object_id="sentinelrx_api",
            object_version="v1",
            reason="Missing X-API-Key header",
            outcome="DENIED",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )

    matched: dict[str, str] | None = None
    for candidate, info in api_keys.items():
        if hmac.compare_digest(x_api_key.encode("utf-8"), candidate.encode("utf-8")):
            matched = info
            break

    if matched is None:
        fp = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()[:12]
        audit.record(
            actor=f"unknown:{fp}",
            role="anonymous",
            action="api:auth",
            object_id="sentinelrx_api",
            object_version="v1",
            reason="Invalid X-API-Key",
            outcome="DENIED",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid X-API-Key.",
        )

    fp = hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()[:12]
    return AuthenticatedPrincipal(
        actor=str(matched["actor"]),
        role=str(matched["role"]),
        key_fingerprint=fp,
    )


def enforce_api_permission(
    *,
    principal: AuthenticatedPrincipal,
    permission: str,
    object_id: str,
    audit: AuditTrail,
) -> None:
    """Delegate per-action RBAC check to Security Shield and map failures to HTTP 403."""
    try:
        require_permission(
            actor=principal.actor,
            role=principal.role,
            permission=permission,
            object_id=object_id,
            audit=audit,
        )
    except AuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc


def guard_text_input(value: str, field_name: str) -> str:
    """Reject basic script/SQL injection patterns in API string inputs."""
    cleaned = value.strip()
    if INJECTION_PATTERN.search(cleaned):
        raise HTTPException(
            status_code=422,
            detail=f"Rejected suspicious characters/pattern in field '{field_name}'.",
        )
    return cleaned


def extract_client_host(request: Request, x_api_key: str | None = Header(default=None)) -> str:
    if x_api_key:
        return hashlib.sha256(x_api_key.encode("utf-8")).hexdigest()[:12]
    return request.client.host if request.client else "unknown"
