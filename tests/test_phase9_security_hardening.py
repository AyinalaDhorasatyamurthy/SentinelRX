"""Phase 9 security hardening tests: post-release model/config tampering & rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from sentinelrx.security.manifest import IntegrityVerificationError
from sentinelrx.security.rbac import AuthorizationError
from sentinelrx.security.registry import ModelReleaseRegistry


def test_post_release_tampering_rejected_and_rollback_preserves_history(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    (root / "models").mkdir(parents=True)
    cfg = root / "config.yaml"
    v1 = root / "models" / "m_v1.pkl"
    v2 = root / "models" / "m_v2.pkl"

    cfg.write_text("n_members: 5\n", encoding="utf-8")
    v1.write_bytes(b"clean_v1_artifact_bytes")
    v2.write_bytes(b"clean_v2_artifact_bytes")

    reg = ModelReleaseRegistry(root)

    # Unauthorized researcher cannot release or rollback
    with pytest.raises(AuthorizationError):
        reg.release(
            version="v1.0.0",
            model_name="M4_GaussNNEns",
            artifact_path=v1,
            config_path=cfg,
            actor="alice",
            role="researcher",
        )

    # Release manager publishes v1.0.0 then v2.0.0
    reg.release(
        version="v1.0.0",
        model_name="M4_GaussNNEns",
        artifact_path=v1,
        config_path=cfg,
        actor="rel_mgr",
        role="release_manager",
    )
    reg.release(
        version="v2.0.0",
        model_name="M4_GaussNNEns",
        artifact_path=v2,
        config_path=cfg,
        actor="rel_mgr",
        role="release_manager",
    )
    assert reg.verify_active_release(config_path=cfg).version == "v2.0.0"

    # Config tampering rejected before inference
    cfg.write_text("n_members: 999\n", encoding="utf-8")
    with pytest.raises(IntegrityVerificationError, match="config tampering"):
        reg.verify_active_release(config_path=cfg)
    # Restore config, then tamper weights post-release -> also rejected
    cfg.write_text("n_members: 5\n", encoding="utf-8")
    v2.write_bytes(b"malicious_weights")
    with pytest.raises(IntegrityVerificationError, match="weights tampering"):
        reg.verify_active_release(config_path=cfg)

    # Unauthorized rollback denied
    with pytest.raises(AuthorizationError):
        reg.rollback(actor="viewer1", role="viewer", reason="Try unauthorized rollback")

    # Authorized rollback restores v1.0.0 and preserves full incident + audit chain
    restored = reg.rollback(
        actor="rel_mgr",
        role="release_manager",
        reason="v2.0.0 weights failed SHA-256 verification",
    )
    assert restored.version == "v1.0.0"
    assert reg.verify_active_release(config_path=cfg).version == "v1.0.0"

    chain_ok, msg = reg.audit.verify_chain()
    assert chain_ok is True, msg
    events = reg.audit.read_events()
    actions = [e["action"] for e in events]
    outcomes = [e["outcome"] for e in events]
    assert "model:rollback_completed" in actions
    assert "DENIED" in outcomes
