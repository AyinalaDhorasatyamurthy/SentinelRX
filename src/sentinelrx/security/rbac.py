"""Least-privilege Role-Based Access Control (RBAC) for SentinelRX."""

from __future__ import annotations

from enum import Enum

from sentinelrx.security.audit_log import AuditTrail


class Role(str, Enum):
    """Supported least-privilege roles."""

    VIEWER = "viewer"
    RESEARCHER = "researcher"
    SECURITY_REVIEWER = "security_reviewer"
    RELEASE_MANAGER = "release_manager"
    ADMIN = "admin"


ROLE_PERMISSIONS: dict[Role, set[str]] = {
    Role.VIEWER: {"predict:read", "passport:read", "metrics:read"},
    Role.RESEARCHER: {
        "predict:read",
        "passport:read",
        "metrics:read",
        "data:ingest",
        "model:train",
    },
    Role.SECURITY_REVIEWER: {
        "predict:read",
        "passport:read",
        "metrics:read",
        "quarantine:review",
        "quarantine:approve",
        "audit:read",
    },
    Role.RELEASE_MANAGER: {
        "predict:read",
        "passport:read",
        "metrics:read",
        "model:release",
        "model:rollback",
        "audit:read",
    },
    Role.ADMIN: {
        "predict:read",
        "passport:read",
        "metrics:read",
        "data:upload",
        "data:ingest",
        "quarantine:review",
        "quarantine:approve",
        "model:train",
        "model:release",
        "model:rollback",
        "audit:read",
    },
}


class AuthorizationError(PermissionError):
    """Raised when an actor attempts an action outside their role permissions."""


def require_permission(
    *,
    actor: str,
    role: str | Role,
    permission: str,
    object_id: str,
    object_version: str = "v1",
    reason: str = "",
    audit: AuditTrail | None = None,
) -> None:
    """Enforce least-privilege permission and record denied attempts in audit log.

    Note: Direct modification or deletion of audit history is never permitted.
    """
    if permission in {"audit:modify", "audit:delete", "audit:truncate"}:
        if audit is not None:
            audit.record(
                actor=actor,
                role=str(role),
                action=permission,
                object_id=object_id,
                object_version=object_version,
                reason=reason or "Attempted prohibited audit mutation",
                outcome="DENIED",
            )
        raise AuthorizationError(f"Prohibited action '{permission}' denied for actor '{actor}'.")

    try:
        parsed_role = role if isinstance(role, Role) else Role(str(role).lower())
    except ValueError as exc:
        if audit is not None:
            audit.record(
                actor=actor,
                role=str(role),
                action=permission,
                object_id=object_id,
                object_version=object_version,
                reason=reason or "Unknown role",
                outcome="DENIED",
            )
        raise AuthorizationError(f"Unknown role '{role}' for actor '{actor}'.") from exc

    allowed = ROLE_PERMISSIONS.get(parsed_role, set())
    if permission not in allowed:
        if audit is not None:
            audit.record(
                actor=actor,
                role=parsed_role.value,
                action=permission,
                object_id=object_id,
                object_version=object_version,
                reason=reason or "Insufficient role permissions",
                outcome="DENIED",
            )
        raise AuthorizationError(
            f"Actor '{actor}' with role '{parsed_role.value}' lacks permission '{permission}'."
        )

    if audit is not None:
        audit.record(
            actor=actor,
            role=parsed_role.value,
            action=permission,
            object_id=object_id,
            object_version=object_version,
            reason=reason or "Authorized action",
            outcome="ALLOWED",
        )
