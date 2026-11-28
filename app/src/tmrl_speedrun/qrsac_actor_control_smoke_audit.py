"""Fail-closed audit facade for the bounded, explicitly trainable actor-control branch.

The parent is a migration bundle, not a final checkpoint or an actor-only capsule.
Fifty prepared actor updates are separate from all live counters and diagnostics.
The fixed reference remains the original actor, not the prepared actor.
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun import qrsac_actor_control_migration as migration
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.actor_control_preparation import (
    EXPECTED_ACTOR_OPTIMIZER_SHA256,
    EXPECTED_CONTROL_ACTOR_SHA256,
    EXPECTED_PREPARATION_PAYLOAD_SHA256,
)
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    CRITIC_CALIBRATED_BRANCH_KIND,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_GUARD,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    TARGET_CONFIG_SHA256 as SOURCE_CONFIG_SHA256,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    TARGET_IDENTITY_SHA256 as SOURCE_IDENTITY_SHA256,
)
from tmrl_speedrun.training import _continuation_identity

ACTOR_CONTROL_SMOKE_AUDIT_KIND = "qrsac_actor_control_production_live_smoke_audit"


def _canonical_report_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise shared.QRSACSmokeAuditError("actor-control report is not JSON evidence") from exc


def _audit_actor_control_algorithm(config: ProjectConfig) -> dict[str, Any]:
    shared._same(
        _continuation_identity(config, observation_dim=106)["sha256"],
        migration.TARGET_IDENTITY_SHA256,
        "actor-control complete target identity",
    )
    if config.policy_guard is None or config.protected_replay is None:
        raise shared.QRSACSmokeAuditError("actor-control guard/protected replay is missing")
    shared._same(asdict(config.policy_guard), TARGET_GUARD, "actor-control exact guard")
    shared._same(config.replay.action_semantics, "requested_command_v2", "actor-control replay")
    shared._same(config.replay.batch_size, 32, "actor-control batch size")
    shared._same(config.protected_replay.samples_per_batch, 4, "actor-control protected count")
    shared._same(config.checkpoint.evaluation_gate_relative_steps, (0, 5000),
                 "actor-control prepared initial/final full checkpoint gates")
    for name, expected in (
        ("controller_pedal_semantics", "independent_pedals_v2"),
        ("mutually_exclusive_pedals", False),
        ("frequency_hz", 20.0),
        ("pedal_mode", "binary"),
    ):
        shared._same(getattr(config.action, name), expected, f"actor-control action {name}")
    expected_algorithm = {
        "pedal_modes": 4,
        "hybrid_mode_distribution": "joint_residual_v1",
        "actor_lr": migration.TARGET_ACTOR_LR,
        "max_actor_step_kl": migration.TARGET_MAX_ACTOR_STEP_KL,
        "actor_log_probability_semantics": "stable_pretanh_v2",
    }
    for algorithm_name, algorithm_expected in expected_algorithm.items():
        shared._same(getattr(config.algorithm, algorithm_name), algorithm_expected,
                     f"actor-control algorithm {algorithm_name}")
    return expected_algorithm


def _audit_actor_control_report(
    report: Mapping[str, Any], *, bundle: DistributedMigrationBundle,
    config_sha256: str, bundle_sha256: str, expectations: shared.SmokeExpectations,
) -> None:
    migration.validate_qrsac_actor_control_bundle(bundle)
    source = shared._mapping(report.get("source"), "actor-control source artifact")
    source_path = report.get("source_bundle")
    if not isinstance(source_path, str) or not source_path:
        raise shared.QRSACSmokeAuditError("actor-control source bundle path is missing")
    for source_name, source_expected in (
        ("kind", "migration_bundle"),
        ("path", source_path),
        ("sha256", migration.SOURCE_BUNDLE_SHA256),
        ("migration_kind", CRITIC_CALIBRATED_BRANCH_KIND),
        ("payload_sha256", migration.SOURCE_PAYLOAD_SHA256),
        ("continuation_identity_sha256", SOURCE_IDENTITY_SHA256),
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
        ("next_transition_id", SOURCE_ENVIRONMENT_STEPS + 1),
        ("transition_sha256", SOURCE_TRANSITION_SHA256),
    ):
        shared._same(
            _canonical_report_json(source.get(source_name)),
            _canonical_report_json(source_expected), f"actor-control source {source_name}",
        )
    for name, expected in (
        ("schema_version", 1),
        ("kind", migration.ACTOR_CONTROL_BRANCH_KIND),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("source_kind", "migration_bundle"),
        ("source_checkpoint", source_path),
        ("source_checkpoint_sha256", migration.SOURCE_BUNDLE_SHA256),
        ("source_bundle_sha256", migration.SOURCE_BUNDLE_SHA256),
        ("source_config_sha256", SOURCE_CONFIG_SHA256),
        ("source_environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("source_training_updates", SOURCE_TRAINING_UPDATES),
        ("source_transition_sha256", SOURCE_TRANSITION_SHA256),
        ("target_config_sha256", config_sha256),
        ("target_continuation_identity_sha256", expectations.identity_sha256.lower()),
        ("target_lineage_id", expectations.lineage_id),
        ("bundle_sha256", bundle_sha256),
        ("preparation_sha256", migration._preparation_file_pin()),
        ("preparation_payload_sha256", EXPECTED_PREPARATION_PAYLOAD_SHA256),
        ("prepared_actor_sha256", EXPECTED_CONTROL_ACTOR_SHA256),
        ("prepared_actor_optimizer_sha256", EXPECTED_ACTOR_OPTIMIZER_SHA256),
        ("fixed_reference_actor_sha256", migration.SOURCE_REFERENCE_ACTOR_SHA256),
        ("fixed_reference_is_prepared_actor", False),
        ("actor_and_actor_optimizer_replaced_from_verified_preparation", True),
        ("prepared_actor_and_actual_optimizer_preserved_exactly", True),
        ("source_critic_target_critic_optimizer_preserved_exactly", True),
        ("source_entropy_state_preserved_exactly", True),
        ("source_fixed_reference_actor_preserved_exactly", True),
        ("source_policy_guard_preserved_exactly", True),
        ("critic_target_temperature_and_optimizers_preserved_exactly", True),
        ("main_and_protected_replay_preserved_exactly", True),
        ("production_counters_preserved_exactly", True),
        ("replay_sampler_rng_preserved_exactly", True),
        ("offline_actor_attempts", migration.OFFLINE_ACTOR_ATTEMPTS),
        ("offline_actor_attempts_are_not_production_updates", True),
        ("additional_actor_freeze_updates", 0),
        ("checkpoint_gate_relative_steps", [0, 5000]),
        ("prepared_initial_full_checkpoint_required", True),
        ("normal_initial_checkpoint_not_reinterpreted", True),
        ("actor_guard_anchor_update", SOURCE_TRAINING_UPDATES),
        ("fixed_reference_actor_preserved_exactly", True),
        ("named_production_rng_fresh", True),
        ("preparation_rng_not_used_for_production", True),
        ("preparation_remains_non_resumable", True),
        ("driving_improvement_proven_by_migration", False),
        ("promotion_authorized", False),
        ("infinite_training_authorized", False),
        ("branch", bundle.provenance["branch"]),
        ("integrity", bundle.integrity),
        ("source_unchanged", True),
        ("live_launch_performed", False),
    ):
        shared._same(
            _canonical_report_json(report.get(name)), _canonical_report_json(expected),
            f"actor-control migration report {name}",
        )
    learner = shared._mapping(bundle.migrated_checkpoint.get("learner"), "actor-control learner")
    guard = shared._mapping(learner.get("policy_guard"), "actor-control guard")
    shared._same(
        state_digest(guard.get("reference_actor")), migration.SOURCE_REFERENCE_ACTOR_SHA256,
        "actor-control original immutable reference",
    )
    shared._same(state_digest(learner.get("actor")), EXPECTED_CONTROL_ACTOR_SHA256,
                 "actor-control prepared actor")
    if state_digest(guard.get("reference_actor")) == state_digest(learner.get("actor")):
        raise shared.QRSACSmokeAuditError("actor-control reference incorrectly reanchored")


def _audit_actor_control_learning_state(
    *, final_learner: Mapping[str, Any], migrated_learner: Mapping[str, Any],
    scheduled_attempts: int, accepted_actor_updates: int,
) -> dict[str, Any]:
    shared._same(scheduled_attempts, 1250, "actor-control bounded live actor attempts")
    accepted = shared._integer(accepted_actor_updates, "actor-control accepted live actor updates")
    if not 0 <= accepted <= scheduled_attempts:
        raise shared.QRSACSmokeAuditError(
            "actor-control accepted updates exceed scheduled attempts",
        )
    initial_guard = shared._mapping(
        migrated_learner.get("policy_guard"), "initial actor-control guard",
    )
    final_guard = shared._mapping(final_learner.get("policy_guard"), "final actor-control guard")
    for name, expected in (
        ("anchor_start_updates", SOURCE_TRAINING_UPDATES),
        ("unfreeze_update", SOURCE_TRAINING_UPDATES),
        ("config", TARGET_GUARD),
    ):
        shared._same(_canonical_report_json(initial_guard.get(name)),
                     _canonical_report_json(expected), f"initial actor-control guard {name}")
        shared._same(_canonical_report_json(final_guard.get(name)),
                     _canonical_report_json(expected), f"final actor-control guard {name}")
    for guard in (initial_guard, final_guard):
        shared._same(state_digest(guard.get("reference_actor")),
                     migration.SOURCE_REFERENCE_ACTOR_SHA256, "actor-control fixed reference")
    shared._same(state_digest(migrated_learner.get("actor")), EXPECTED_CONTROL_ACTOR_SHA256,
                 "actor-control exact initial prepared actor")
    shared._same(state_digest(migrated_learner.get("actor_optimizer")),
                 EXPECTED_ACTOR_OPTIMIZER_SHA256, "actor-control exact prepared Adam")
    shared._same(TARGET_GUARD.get("freeze_alpha_with_actor"), True,
                 "actor-control accepted-only alpha schedule")
    adam_proof: dict[str, Any] = {}
    for optimizer_name, parameter_name, delta in (
        ("actor_optimizer", "actor", accepted),
        ("critic_optimizer", "critic", 5000),
        ("alpha_optimizer", "log_alpha", accepted),
    ):
        parameters = migrated_learner.get(parameter_name)
        if parameter_name == "log_alpha":
            parameters = {"log_alpha": parameters}
        parameter_state = shared._mapping(parameters, f"actor-control {parameter_name}")
        adam_proof[optimizer_name] = _audit_adam_step_delta(
            migrated_learner.get(optimizer_name), final_learner.get(optimizer_name),
            parameter_state=parameter_state, expected_delta=delta, label=optimizer_name,
        )
    return {
        "initial_5000_window_actor_attempts": scheduled_attempts,
        "accepted_live_actor_updates": accepted,
        "offline_actor_attempts_before_live_window": migration.OFFLINE_ACTOR_ATTEMPTS,
        "offline_actor_attempts_are_not_live_diagnostics_or_production_updates": True,
        "additional_actor_freeze_updates": 0,
        "fixed_reference_is_original_not_prepared_actor": True,
        "fixed_reference_actor_unchanged": True,
        "critic_optimizer_changed": True,
        "initial_actor_optimizer_sha256": EXPECTED_ACTOR_OPTIMIZER_SHA256,
        "actual_per_parameter_adam_steps": adam_proof,
        "policy_speed_improvement_claimed": False,
        "promotion_authorized": False,
    }


def _audit_adam_step_delta(
    initial: Any, final: Any, *, parameter_state: Mapping[str, Any],
    expected_delta: int, label: str,
) -> list[dict[str, Any]]:
    torch = _torch()
    shapes: list[tuple[int, ...]] = []
    for parameter in parameter_state.values():
        if not isinstance(parameter, torch.Tensor) or parameter.dtype != torch.float32:
            raise shared.QRSACSmokeAuditError(f"actor-control {label} parameter is invalid")
        shapes.append(tuple(parameter.shape))
    if not shapes:
        raise shared.QRSACSmokeAuditError(f"actor-control {label} parameter map is empty")

    def counts(raw: Any, stage: str) -> tuple[dict[int, int], Any]:
        value = shared._mapping(raw, f"actor-control {stage} {label}")
        if set(value) != {"state", "param_groups"}:
            raise shared.QRSACSmokeAuditError(f"actor-control {label} Adam fields changed")
        groups = value["param_groups"]
        if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict):
            raise shared.QRSACSmokeAuditError(f"actor-control {label} Adam groups changed")
        ids = groups[0].get("params")
        if (not isinstance(ids, list) or len(ids) != len(shapes)
                or any(type(v) is not int for v in ids) or ids != list(range(len(shapes)))):
            raise shared.QRSACSmokeAuditError(f"actor-control {label} parameter identity changed")
        slots = value["state"]
        if (not isinstance(slots, dict)
                or any(type(key) is not int or key not in ids for key in slots)):
            raise shared.QRSACSmokeAuditError(f"actor-control {label} Adam state identity changed")
        result: dict[int, int] = {}
        for parameter_id, slot in slots.items():
            if not isinstance(slot, dict) or set(slot) != {"step", "exp_avg", "exp_avg_sq"}:
                raise shared.QRSACSmokeAuditError(f"actor-control {label} Adam slot changed")
            step = slot["step"]
            if (not isinstance(step, torch.Tensor) or step.ndim != 0
                    or step.dtype != torch.float32 or step.requires_grad or step.grad is not None
                    or not bool(torch.isfinite(step))):
                raise shared.QRSACSmokeAuditError(f"actor-control {label} Adam step is invalid")
            number = float(step.item())
            if number < 0 or not number.is_integer():
                raise shared.QRSACSmokeAuditError(
                    f"actor-control {label} Adam step is not integral",
                )
            for field in ("exp_avg", "exp_avg_sq"):
                tensor = slot[field]
                if (not isinstance(tensor, torch.Tensor)
                        or tuple(tensor.shape) != shapes[parameter_id]
                        or tensor.dtype != torch.float32 or tensor.requires_grad
                        or tensor.grad is not None or not bool(torch.isfinite(tensor).all())
                        or (field == "exp_avg_sq" and bool((tensor < 0).any()))):
                    raise shared.QRSACSmokeAuditError(
                        f"actor-control {label} Adam moment is invalid",
                    )
            result[parameter_id] = int(number)
        return result, groups

    before, before_groups = counts(initial, "initial")
    after, after_groups = counts(final, "final")
    shared._same(_canonical_report_json(after_groups), _canonical_report_json(before_groups),
                 f"actor-control {label} unchanged Adam parameter mapping/settings")
    expected_ids = set(range(len(shapes))) if expected_delta else set(before)
    if set(after) != expected_ids:
        raise shared.QRSACSmokeAuditError(f"actor-control {label} missing final Adam parameters")
    proof: list[dict[str, Any]] = []
    for parameter_id in range(len(shapes)):
        first, last = before.get(parameter_id, 0), after.get(parameter_id, 0)
        shared._same(
            last - first, expected_delta, f"actor-control {label} parameter {parameter_id}",
        )
        proof.append({"parameter_id": parameter_id, "initial_step": first,
                      "final_step": last, "expected_live_delta": expected_delta})
    return proof


def _actor_control_wsl_drive_path(raw: str) -> str | None:
    candidate = PureWindowsPath(raw)
    if raw.startswith("/") or candidate.drive.startswith("\\\\"):
        return None
    parts = candidate.parts[1:] if candidate.drive else candidate.parts
    if candidate.drive:
        if (candidate.drive.casefold() != "c:" or not candidate.is_absolute()
                or len(parts) < 3
                or tuple(p.casefold() for p in parts[:2]) != ("projects", "trackmania-rl")):
            raise shared.QRSACSmokeAuditError("actor-control Windows evidence path is unsafe")
        prefix = "/mnt/c/"
    else:
        if not parts or parts[0].casefold() not in {"dist", "configs"}:
            if "\\" in raw:
                raise shared.QRSACSmokeAuditError("actor-control Windows evidence path is unsafe")
            return None
        prefix = "/mnt/c/Projects/Trackmania-RL/"
    if any(part in {"", ".", ".."} for part in parts):
        raise shared.QRSACSmokeAuditError("actor-control Windows evidence path is unsafe")
    return prefix + "/".join(parts)


def _resolve_actor_control_evidence_path(raw: str) -> Path:
    mapped = _actor_control_wsl_drive_path(raw) if os.name != "nt" else None
    if mapped is not None:
        return Path(mapped).resolve()
    return shared._resolve_report_evidence_path(raw)


def _actor_control_report_inputs(
    report: Mapping[str, Any],
) -> tuple[dict[str, Path], dict[str, str]]:
    source = shared._mapping(report.get("source"), "actor-control source artifact")
    raw_parent = report.get("source_bundle")
    if (not isinstance(raw_parent, str) or not raw_parent
            or report.get("source_checkpoint") != raw_parent
            or source.get("path") != raw_parent or source.get("kind") != "migration_bundle"
            or report.get("source_kind") != "migration_bundle"):
        raise shared.QRSACSmokeAuditError("actor-control source aliases/kind are inconsistent")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    for key, field, expected in (
        ("source_bundle", "source_bundle", migration.SOURCE_BUNDLE_SHA256),
        ("source_config", "source_config", SOURCE_CONFIG_SHA256),
        ("control_preparation", "preparation", migration._preparation_file_pin()),
    ):
        raw = report.get(field)
        if not isinstance(raw, str) or not raw:
            raise shared.QRSACSmokeAuditError(f"actor-control report {field} path is missing")
        path = _resolve_actor_control_evidence_path(raw)
        if path in paths.values():
            raise shared.QRSACSmokeAuditError("actor-control immutable paths must be distinct")
        shared._same(shared.file_sha256(path), expected, f"actor-control immutable {field}")
        paths[key], hashes[key] = path, expected
    return paths, hashes


def audit_qrsac_actor_control_smoke(
    *, config_path: Path, expected_config_sha256: str, bundle_path: Path,
    expected_bundle_sha256: str, migration_report_path: Path,
    expected_migration_report_sha256: str, collector_root: Path, learner_root: Path,
    expectations: shared.SmokeExpectations, collector_state_root: Path | None = None,
    starting_checkpoint_path: Path | None = None,
    expected_starting_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    if starting_checkpoint_path is not None or expected_starting_checkpoint_sha256 is not None:
        raise shared.QRSACSmokeAuditError("actor-control smoke does not authorize resumes")
    if (expected_config_sha256 != migration.TARGET_CONFIG_SHA256
            or expectations.identity_sha256 != migration.TARGET_IDENTITY_SHA256
            or expectations.parent_sha256 != migration.SOURCE_BUNDLE_SHA256
            or expectations.lineage_id != migration.TARGET_LINEAGE_ID
            or expectations.new_steps != 5000
            or expectations.starting_environment_steps != SOURCE_ENVIRONMENT_STEPS
            or expectations.starting_training_updates != SOURCE_TRAINING_UPDATES
            or expectations.chain_anchor_sha256 != SOURCE_TRANSITION_SHA256):
        raise shared.QRSACSmokeAuditError("actor-control bounded-smoke identity contract mismatch")
    if "expected_branch_kind" not in inspect.signature(shared.audit_qrsac_live_smoke).parameters:
        raise shared.QRSACSmokeAuditError("shared auditor lacks explicit actor-control support")
    shared._same(
        shared.file_sha256(bundle_path), expected_bundle_sha256, "actor-control bundle SHA",
    )
    bundle = load_migration_bundle(
        bundle_path, expected_parent_sha256=migration.SOURCE_BUNDLE_SHA256,
        expected_distributed_identity_sha256=migration.TARGET_IDENTITY_SHA256,
    )
    migration.validate_qrsac_actor_control_bundle(bundle)
    report = shared.audit_qrsac_live_smoke(
        config_path=config_path, expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path, expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root, learner_root=learner_root, expectations=expectations,
        collector_state_root=collector_state_root,
        expected_branch_kind=migration.ACTOR_CONTROL_BRANCH_KIND,
    )
    if report.get("kind") != ACTOR_CONTROL_SMOKE_AUDIT_KIND or report.get("ok") is not True:
        raise shared.QRSACSmokeAuditError("shared auditor returned a different experiment contract")
    return report
