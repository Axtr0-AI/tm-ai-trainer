"""Fail-closed initial live-window audit for the isolated critic-calibrated branch.

This experiment restores the pinned faster actor and calibrates only value state.
A structurally valid smoke is not a speed comparison or a promotion authorization.
Historical independent-pedals audit contracts and protected replay semantics stay intact.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    CRITIC_CALIBRATED_BRANCH_KIND,
    DIAGNOSTIC_SHA256,
    OFFLINE_UPDATES,
    POLICY_CHECKPOINT_SHA256,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_ACTOR_LR,
    TARGET_CONFIG_SHA256,
    TARGET_GUARD,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
    TARGET_MAX_ACTOR_STEP_KL,
    validate_qrsac_critic_calibrated_bundle,
)

CRITIC_CALIBRATED_SMOKE_AUDIT_KIND = "qrsac_critic_calibrated_production_live_smoke_audit"


def _canonical_report_json(value: Any) -> str:
    """Compare the report's exact JSON wire view without Python bool/int equivalence."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise shared.QRSACSmokeAuditError("calibrated report contains non-JSON evidence") from exc


def _audit_critic_calibrated_algorithm(config: ProjectConfig) -> dict[str, Any]:
    for name, expected in (
        ("controller_pedal_semantics", "independent_pedals_v2"),
        ("mutually_exclusive_pedals", False),
        ("pedal_mode", "binary"),
        ("frequency_hz", 20.0),
        ("pedal_rate_limit_per_s", 20.0),
    ):
        shared._same(getattr(config.action, name), expected, f"calibrated action {name}")
    shared._same(config.replay.action_semantics, "requested_command_v2", "calibrated replay")
    shared._same(config.replay.batch_size, 32, "calibrated batch size")
    if config.protected_replay is None:
        raise shared.QRSACSmokeAuditError("calibrated protected replay is missing")
    shared._same(config.protected_replay.samples_per_batch, 4, "calibrated protected samples")
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("calibrated policy guard is missing")
    shared._same(asdict(config.policy_guard), TARGET_GUARD, "calibrated policy guard")
    expected_algorithm = {
        "pedal_modes": 4,
        "hybrid_mode_distribution": "joint_residual_v1",
        "actor_lr": TARGET_ACTOR_LR,
        "max_actor_step_kl": TARGET_MAX_ACTOR_STEP_KL,
        "actor_log_probability_semantics": "stable_pretanh_v2",
    }
    for name, expected_value in expected_algorithm.items():
        shared._same(
            getattr(config.algorithm, name), expected_value, f"calibrated algorithm {name}"
        )
    return expected_algorithm


def _audit_critic_calibrated_report(
    report: Mapping[str, Any],
    *,
    bundle: DistributedMigrationBundle,
    config_sha256: str,
    bundle_sha256: str,
    expectations: shared.SmokeExpectations,
) -> None:
    """Require a deeply reconstructed migration, not merely matching self-reported hashes."""
    validate_qrsac_critic_calibrated_bundle(bundle)
    if set(report) & {
        "actor_preserved_exactly",
        "critics_and_targets_preserved_exactly",
        "critic_optimizer_preserved_exactly",
    }:
        raise shared.QRSACSmokeAuditError(
            "calibrated report contains ambiguous source03 preservation claims"
        )
    for name, expected in (
        ("schema_version", 1),
        ("kind", CRITIC_CALIBRATED_BRANCH_KIND),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("source_checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
        ("policy_checkpoint_sha256", POLICY_CHECKPOINT_SHA256),
        ("diagnostic_sha256", DIAGNOSTIC_SHA256),
        ("target_config_sha256", config_sha256),
        ("target_continuation_identity_sha256", expectations.identity_sha256.lower()),
        ("target_lineage_id", expectations.lineage_id),
        ("bundle_sha256", bundle_sha256),
        ("baseline_policy_sections_preserved_exactly", True),
        ("baseline_reference_actor_preserved_exactly", True),
        ("baseline_actor_and_alpha_optimizers_preserved_exactly", True),
        ("calibrated_critic_sections_preserved_exactly", True),
        ("main_and_protected_replay_preserved_exactly", True),
        ("production_counters_preserved_exactly", True),
        ("replay_sampler_rng_preserved_exactly", True),
        ("offline_critic_updates", OFFLINE_UPDATES),
        ("offline_updates_are_not_production_updates", True),
        ("actor_freeze_updates", 0),
        ("actor_guard_anchor_update", SOURCE_TRAINING_UPDATES),
        ("named_production_rng_fresh", True),
        ("diagnostic_rng_not_used_for_production", True),
        ("diagnostic_remains_non_resumable", True),
        ("driving_improvement_proven", False),
        ("branch", bundle.provenance["branch"]),
        ("integrity", bundle.integrity),
        ("source_unchanged", True),
        ("live_launch_performed", False),
    ):
        value = report.get(name)
        if name in {"branch", "integrity"}:
            value, expected = _canonical_report_json(value), _canonical_report_json(expected)
        elif isinstance(expected, bool):
            value = shared._boolean(value, f"calibrated migration report {name}")
        elif isinstance(expected, int):
            value = shared._integer(value, f"calibrated migration report {name}")
        shared._same(value, expected, f"calibrated migration report {name}")
    replay = shared._mapping(bundle.migrated_checkpoint.get("replay"), "calibrated main replay")
    shared._same(replay.get("size"), 25000, "calibrated retained main rows")
    shared._same(replay.get("total_inserted"), SOURCE_ENVIRONMENT_STEPS, "calibrated replay count")


def _audit_critic_calibrated_learning_state(
    *,
    final_learner: Mapping[str, Any],
    migrated_learner: Mapping[str, Any],
    scheduled_attempts: int,
) -> dict[str, Any]:
    shared._same(scheduled_attempts, 1250, "calibrated initial bounded actor attempts")
    initial_guard = shared._mapping(migrated_learner.get("policy_guard"), "calibrated guard")
    final_guard = shared._mapping(final_learner.get("policy_guard"), "calibrated final guard")
    for name, expected in (
        ("anchor_start_updates", SOURCE_TRAINING_UPDATES),
        ("unfreeze_update", SOURCE_TRAINING_UPDATES),
        ("config", TARGET_GUARD),
    ):
        shared._same(initial_guard.get(name), expected, f"calibrated initial guard {name}")
        shared._same(final_guard.get(name), expected, f"calibrated final guard {name}")
    shared._same(
        state_digest(final_guard.get("reference_actor")),
        state_digest(migrated_learner.get("actor")),
        "calibrated immutable baseline reference actor",
    )
    for name in ("actor_optimizer", "alpha_optimizer", "critic_optimizer"):
        shared._tensor_tree_audit(final_learner.get(name), f"calibrated final {name}")
    if state_digest(final_learner.get("critic_optimizer")) == state_digest(
        migrated_learner.get("critic_optimizer")
    ):
        raise shared.QRSACSmokeAuditError("calibrated critic optimizer did not learn")
    return {
        "initial_5000_window_actor_attempts": scheduled_attempts,
        "actor_freeze_updates": 0,
        "offline_critic_updates_before_live_window": OFFLINE_UPDATES,
        "offline_updates_are_not_production_updates": True,
        "baseline_reference_actor_unchanged": True,
        "critic_optimizer_changed": True,
        "policy_speed_improvement_claimed": False,
        "promotion_authorized": False,
    }


def _calibrated_wsl_drive_path(raw: str) -> str | None:
    """Map only canonical repository-owned Windows artifacts into WSL's C mount."""
    candidate = PureWindowsPath(raw)
    if candidate.drive.startswith("\\\\") or raw.startswith("/"):
        return None  # Native Linux paths and existing WSL UNC rules use the shared resolver.
    if not candidate.drive:
        relative = candidate.parts
        if tuple(part.casefold() for part in relative[:2]) == ("dist", "operator"):
            if len(relative) < 3 or any(part in {"", ".", ".."} for part in relative):
                raise shared.QRSACSmokeAuditError("calibrated Windows evidence path is unsafe")
            return "/mnt/c/Projects/Trackmania-RL/" + "/".join(relative)
        if "\\" in raw:
            raise shared.QRSACSmokeAuditError("calibrated Windows evidence path is unsafe")
        return None
    parts = candidate.parts[1:]
    if (
        candidate.drive.casefold() != "c:"
        or not candidate.is_absolute()
        or len(parts) < 3
        or tuple(part.casefold() for part in parts[:2]) != ("projects", "trackmania-rl")
        or any(part in {"", ".", ".."} for part in parts)
    ):
        raise shared.QRSACSmokeAuditError("calibrated Windows evidence path is unsafe")
    return "/mnt/c/" + "/".join(parts)


def _resolve_critic_calibrated_evidence_path(raw: str) -> Path:
    mapped = _calibrated_wsl_drive_path(raw) if os.name != "nt" else None
    if mapped is not None:
        return Path(mapped).resolve()
    return shared._resolve_report_evidence_path(raw)


def _critic_calibrated_report_inputs(
    report: Mapping[str, Any],
) -> tuple[dict[str, Path], dict[str, str]]:
    """Re-hash the actual policy and diagnostic artifacts as immutable audit inputs."""
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for key, field, expected in (
        ("policy_checkpoint", "policy_checkpoint", POLICY_CHECKPOINT_SHA256),
        ("calibration_diagnostic", "diagnostic", DIAGNOSTIC_SHA256),
    ):
        raw = report.get(field)
        if not isinstance(raw, str) or not raw:
            raise shared.QRSACSmokeAuditError(f"calibrated report {field} path is missing")
        path = _resolve_critic_calibrated_evidence_path(raw)
        if path in paths.values():
            raise shared.QRSACSmokeAuditError(
                "calibrated immutable evidence paths must be distinct"
            )
        shared._same(shared.file_sha256(path), expected, f"calibrated immutable {field}")
        paths[key], hashes[key] = path, expected
    return paths, hashes


def audit_qrsac_critic_calibrated_smoke(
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
    if starting_checkpoint_path is not None or expected_starting_checkpoint_sha256 is not None:
        raise shared.QRSACSmokeAuditError("calibrated smoke does not authorize checkpoint resumes")
    if (
        expected_config_sha256 != TARGET_CONFIG_SHA256
        or expectations.identity_sha256 != TARGET_IDENTITY_SHA256
        or expectations.parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expectations.lineage_id != TARGET_LINEAGE_ID
        or expectations.new_steps != 5000
        or expectations.starting_environment_steps != SOURCE_ENVIRONMENT_STEPS
        or expectations.starting_training_updates != SOURCE_TRAINING_UPDATES
        or expectations.chain_anchor_sha256 != SOURCE_TRANSITION_SHA256
    ):
        raise shared.QRSACSmokeAuditError(
            "critic-calibrated bounded-smoke identity contract mismatch"
        )
    if "expected_branch_kind" not in inspect.signature(shared.audit_qrsac_live_smoke).parameters:
        raise shared.QRSACSmokeAuditError(
            "shared auditor has no explicit critic-calibrated support"
        )
    shared._same(shared.file_sha256(bundle_path), expected_bundle_sha256, "calibrated bundle SHA")
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    validate_qrsac_critic_calibrated_bundle(bundle)
    report = shared.audit_qrsac_live_smoke(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        expectations=expectations,
        collector_state_root=collector_state_root,
        expected_branch_kind=CRITIC_CALIBRATED_BRANCH_KIND,
    )
    if report.get("kind") != CRITIC_CALIBRATED_SMOKE_AUDIT_KIND or report.get("ok") is not True:
        raise shared.QRSACSmokeAuditError("shared auditor returned a different experiment contract")
    return report
