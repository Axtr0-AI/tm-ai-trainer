"""Explicit exploration audit adapter; requires shared auditor support before live use."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.distributed_migration import load_migration_bundle
from tmrl_speedrun.qrsac_exploration_migration import (
    EXPLORATION_BRANCH_KIND,
    TARGET_CONFIG_SHA256,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
    validate_qrsac_exploration_bundle,
)
from tmrl_speedrun.qrsac_replay_ab_migration import (
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
)

EXPLORATION_SMOKE_AUDIT_KIND = "qrsac_exploration_production_live_smoke_audit"


def audit_qrsac_exploration_smoke(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: shared.SmokeExpectations,
    collector_state_root: Path | None = None,
    starting_checkpoint_path: Path | None = None,
    expected_starting_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit a 5,000-transition bundle start with retained replay and a 2,000-update freeze.

    Historical fresh-critic smoke contracts are not rewritten to look like this branch.
    The common auditor must explicitly implement this new migration kind; otherwise
    fail before reading results or publishing success evidence.
    """
    if (
        expected_config_sha256 != TARGET_CONFIG_SHA256
        or expectations.identity_sha256 != TARGET_IDENTITY_SHA256
        or expectations.parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expectations.lineage_id != TARGET_LINEAGE_ID
        or expectations.new_steps != 5000
    ):
        raise shared.QRSACSmokeAuditError(
            "exploration bounded-smoke identity/start contract mismatch"
        )
    if (starting_checkpoint_path is None) != (expected_starting_checkpoint_sha256 is None):
        raise shared.QRSACSmokeAuditError("exploration resume checkpoint/SHA-256 require pairing")
    if starting_checkpoint_path is None and (
        expectations.starting_environment_steps != SOURCE_ENVIRONMENT_STEPS
        or expectations.starting_training_updates != SOURCE_TRAINING_UPDATES
        or expectations.chain_anchor_sha256 != SOURCE_TRANSITION_SHA256
    ):
        raise shared.QRSACSmokeAuditError("exploration bundle-start boundary mismatch")
    if starting_checkpoint_path is not None and (
        expectations.starting_environment_steps < SOURCE_ENVIRONMENT_STEPS + 5000
        or expectations.starting_training_updates < SOURCE_TRAINING_UPDATES + 5000
        or expectations.starting_environment_steps - expectations.starting_training_updates
        != SOURCE_ENVIRONMENT_STEPS - SOURCE_TRAINING_UPDATES
    ):
        raise shared.QRSACSmokeAuditError("exploration audited-resume boundary mismatch")
    parameters = inspect.signature(shared.audit_qrsac_live_smoke).parameters
    if "expected_branch_kind" not in parameters:
        raise shared.QRSACSmokeAuditError(
            "shared auditor has no explicit exploration branch support; "
            "live packaging is incomplete"
        )
    if shared.file_sha256(bundle_path) != expected_bundle_sha256:
        raise shared.QRSACSmokeAuditError("exploration immutable bundle SHA-256 mismatch")
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    validate_qrsac_exploration_bundle(bundle)
    audit: Callable[..., dict[str, Any]] = shared.audit_qrsac_live_smoke
    report = audit(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root,
        collector_state_root=collector_state_root,
        learner_root=learner_root,
        expectations=expectations,
        expected_branch_kind=EXPLORATION_BRANCH_KIND,
        starting_checkpoint_path=starting_checkpoint_path,
        expected_starting_checkpoint_sha256=expected_starting_checkpoint_sha256,
    )
    if report.get("kind") != EXPLORATION_SMOKE_AUDIT_KIND or report.get("ok") is not True:
        raise shared.QRSACSmokeAuditError("shared auditor returned a different experiment contract")
    return report
