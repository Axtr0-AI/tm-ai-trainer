"""Separate exact 5k persistence experiment audit; historical RNG evidence is never reinterpreted.

Only mode-neutral audit primitives are shared with historical validators. This entrypoint
requires retention v6 and reserved-RNG custody, and never authorizes automatic continuation.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as target
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, SessionHello, TransitionRecord
from tmrl_speedrun.bounded_transition_audit import (
    PERSISTENCE_VALIDATION_AUDIT_METADATA_FILENAME,
    AuditRetentionPolicy,
    BoundedTransitionAuditError,
    PersistenceValidationTransitionAuditPolicy,
    persistence_validation_declaration,
    validate_persistence_validation_run,
    verify_persistence_validation_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import (
    DistributedResumeState,
    PolicyGuardDiagnostics,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.qrsac_target_truncation_migration import (
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_CONFIG_NAME,
    TARGET_CONFIG_SHA256,
    TARGET_EXPERIMENT,
    TARGET_IDENTITY_SHA256,
    TARGET_TRUNCATION_BRANCH_KIND,
    validate_qrsac_target_truncation_bundle,
    verify_source_collector_rng,
)
from tmrl_speedrun.reserved_rng_audit import (
    ReservedRNGCustodyExpectations,
    audit_reserved_rng_final_custody,
)

AUDIT_KIND: Final = "qrsac_persistence_validation_audit_v1"
WINDOW_KIND: Final = "persistence_validation_v1"
GATE_STEPS: Final = (5000,)
BRANCH_RELATIVE: Final = target.BRANCH_RELATIVE
AUDIT_MODULE_RELATIVE: Final = "src/tmrl_speedrun/qrsac_persistence_validation_audit.py"
AUDIT_TOOL_RELATIVE: Final = "tools/audit_qrsac_persistence_validation.py"
REQUIRED_RUNTIME_SOURCES: Final = target.REQUIRED_RUNTIME_SOURCES | {
    AUDIT_MODULE_RELATIVE,
    AUDIT_TOOL_RELATIVE,
    "src/tmrl_speedrun/reserved_rng_audit.py",
    "src/tmrl_speedrun/rng_reservation_store.py",
    "src/tmrl_speedrun/rng_reservations.py",
    "src/tmrl_speedrun/async_transport.py",
    "src/tmrl_speedrun/distributed_training.py",
    "src/tmrl_speedrun/metrics.py",
}
_same = target._same
_root = target._root
_path = target._path
_pin = target._pin
_json = target._json
_initial = target._initial
_audit_target_algorithm = target._audit_target_algorithm
_finish_custody = target._finish_custody


@dataclass(frozen=True, slots=True)
class _PersistenceContract:
    steps: int = 5000
    gates: tuple[int, ...] = GATE_STEPS
    mode: str = "PersistenceValidation"
    key: str = "persistence_validation"
    audit_kind: str = AUDIT_KIND
    window_kind: str = WINDOW_KIND
    path_component: str = "persistence-validation-v1"
    binding_filename: str = "production-binding-persistence-validation-v1.json"
    terminal_status: str = "clean_stop_pending_persistence_validation_audit"
    module_relative: str = AUDIT_MODULE_RELATIVE
    tool_relative: str = AUDIT_TOOL_RELATIVE
    run_prefix: str = "tmrl-qrsac-persistence-validation-v1"

    @property
    def required_runtime_sources(self) -> frozenset[str]:
        if self is _CONTRACT:
            return REQUIRED_RUNTIME_SOURCES
        if self.mode == "PersistenceLearningValidation":
            from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
                _CONTRACT as learning_contract,
            )
            from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
                REQUIRED_RUNTIME_SOURCES as learning_sources,
            )
            if self is learning_contract:
                return learning_sources
        elif self.mode == "GroupedPersistenceLearningValidation":
            from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
                _CONTRACT as grouped_contract,
            )
            from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
                REQUIRED_RUNTIME_SOURCES as grouped_sources,
            )
            if self is grouped_contract:
                return grouped_sources
        raise shared.QRSACSmokeAuditError("unknown persistence contract identity")

    @property
    def foreign_declarations(self) -> frozenset[str]:
        return (
            target.FOREIGN_DECLARATIONS
            | {
                "target_truncation_learning_validation",
                "target_truncation_midpoint_validation",
                "persistence_validation",
                "persistence_learning_validation",
                "grouped_persistence_learning_validation",
            }
        ) - {self.key}

    def declaration(self, config: ProjectConfig) -> dict[str, Any]:
        if self is _CONTRACT:
            return persistence_validation_declaration(config)
        if self.mode == "PersistenceLearningValidation":
            from tmrl_speedrun.bounded_transition_audit import (
                persistence_learning_validation_declaration,
            )
            from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
                _CONTRACT as learning_contract,
            )
            if self is learning_contract:
                return persistence_learning_validation_declaration(config)
        elif self.mode == "GroupedPersistenceLearningValidation":
            from tmrl_speedrun.bounded_transition_audit import (
                grouped_persistence_learning_validation_declaration,
            )
            from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
                _CONTRACT as grouped_contract,
            )
            if self is grouped_contract:
                return grouped_persistence_learning_validation_declaration(config)
        raise shared.QRSACSmokeAuditError("unknown persistence contract identity")


_CONTRACT: Final = _PersistenceContract()


def _uses_grouped_storage(contract: _PersistenceContract) -> bool:
    if contract is _CONTRACT:
        return False
    if contract.mode == "PersistenceLearningValidation":
        from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
            _CONTRACT as learning_contract,
        )
        if contract is learning_contract:
            return False
    elif contract.mode == "GroupedPersistenceLearningValidation":
        from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
            _CONTRACT as grouped_contract,
        )
        if contract is grouped_contract:
            return True
    raise shared.QRSACSmokeAuditError("unknown persistence contract identity")


def _audit_rng_custody(
    *, collector_root: Path, collector: Mapping[str, Any],
    expectations: shared.SmokeExpectations, bundle: DistributedMigrationBundle,
    bundle_sha256: str, loaded: DistributedResumeState,
    transitions: Sequence[TransitionRecord], actor_history: Sequence[ActorSnapshotMetadata],
    checkpoint_sha256: str, runtime_summary_sha256: str, contract: _PersistenceContract,
) -> dict[str, Any]:
    _assert_expectations(expectations, contract=contract)
    published = shared._mapping(collector.get("reserved_rng_custody"), "runtime RNG final")
    state = base64.b64decode(published["generator_state_b64"], validate=True)
    values: dict[str, Any] = {
        "identity_sha256": TARGET_IDENTITY_SHA256, "run_id": expectations.run_id,
        "lineage_id": expectations.lineage_id, "migration_bundle_sha256": bundle_sha256,
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "initial_transition_id": SOURCE_ENVIRONMENT_STEPS,
        "initial_transition_sha256": SOURCE_TRANSITION_SHA256,
        "initial_sample_counter": SOURCE_COLLECTOR_SAMPLES,
        "initial_generator_state_sha256": bundle.collector_action_rng.reference_cpu_state_sha256,
        "final_transition_id": expectations.ending_environment_steps,
        "final_training_updates": expectations.ending_training_updates,
        "final_sample_counter": shared._integer(
            shared._mapping(collector.get("collector_policy"), "policy").get("sample_count"),
            "actual sampled counter",
        ),
        "final_generator_state_sha256": hashlib.sha256(state).hexdigest(),
        "final_checkpoint_sha256": checkpoint_sha256,
        "custody_final_sha256": shared._sha256_text(published.get("final_sha256"), "final SHA"),
        "runtime_summary_sha256": runtime_summary_sha256,
    }
    if _uses_grouped_storage(contract):
        from tmrl_speedrun.grouped_rng_audit import (
            GroupedRNGCustodyExpectations,
            audit_grouped_rng_final_custody,
        )
        values.update({
            "initial_training_updates": SOURCE_TRAINING_UPDATES,
            "custody_physical_final_sha256": shared._sha256_text(
                published.get("physical_final_sha256"), "physical final SHA",
            ),
            "custody_storage_sha256": shared._sha256_text(
                published.get("storage_sha256"), "storage descriptor SHA",
            ),
        })
        return audit_grouped_rng_final_custody(
            collector_root / "collector-rng-grouped-v2",
            expectations=GroupedRNGCustodyExpectations(**values), final_checkpoint=loaded,
            transitions=transitions, actor_history=actor_history,
            runtime_summary_path=collector_root / "collector-summary.json",
        )
    return audit_reserved_rng_final_custody(
        collector_root / "collector-rng-reserved-v1",
        expectations=ReservedRNGCustodyExpectations(**values), final_checkpoint=loaded,
        transitions=transitions, actor_history=actor_history,
        runtime_summary_path=collector_root / "collector-summary.json",
    )


def _runtime_and_learning(
    *,
    config: ProjectConfig,
    expectations: shared.SmokeExpectations,
    bundle: DistributedMigrationBundle,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    collector: Mapping[str, Any],
    loaded: DistributedResumeState,
    steps: Sequence[shared.StepEvidence],
    event_audit: Mapping[str, Any],
    boundaries: Mapping[str, Any],
    contract: _PersistenceContract = _CONTRACT,
) -> dict[str, Any]:
    """Mode-neutral numerical and runtime checks, with the new fixed 5k contract."""
    _assert_expectations(expectations, contract=contract)
    final_chain = str(event_audit["last_transition_sha256"])
    source = bundle.migrated_checkpoint
    final = loaded.payload
    collector_audit = shared._audit_collector_summary(
        collector,
        expectations=expectations,
        final_chain=final_chain,
    )
    collector_audit["exact_reset_accounting"] = shared._audit_exploration_reset_counters(
        source_counters=source["counters"],
        collector_summary=collector,
        event_audit=event_audit,
    )
    collector_audit["independent_pedal_evidence"] = independent._audit_independent_pedal_evidence(
        steps,
    )
    map_identity = shared._mapping(collector.get("map_identity"), "map identity")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "map fingerprint",
    )
    if not isinstance(map_identity.get("map_uid"), str) or not map_identity["map_uid"]:
        raise shared.QRSACSmokeAuditError("collector map UID missing")
    shared._sha256_text(map_identity.get("map_sha256"), "map SHA")
    for payload in (ready, summary):
        for key, expected in {
            "schema_version": 1,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "resume_checkpoint_sha256": None,
        }.items():
            _same(payload.get(key), expected, "fresh learner " + key)
    for key, expected in {
        "status": "ready",
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
    }.items():
        _same(ready.get(key), expected, "ready " + key)
    _same(summary.get("status"), "clean_stop", "learner clean stop")
    _same(summary.get("error"), None, "learner error")
    _same(loaded.environment_steps, expectations.ending_environment_steps, "loaded env count")
    _same(loaded.training_updates, expectations.ending_training_updates, "loaded update count")
    _same(loaded.transition_sha256, final_chain, "loaded chain")
    _same(loaded.clean_stop_reason, "max_environment_steps", "loaded bounded stop reason")
    initial = shared._mapping(ready.get("initial_checkpoint"), "initial watermark")
    for key, expected in {
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "checkpointed_transition_sha256": SOURCE_TRANSITION_SHA256,
    }.items():
        _same(initial.get(key), expected, "initial watermark " + key)
    learner = shared._mapping(summary.get("learner"), "learner counters")
    for key, expected in {
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "replay_total_inserted": expectations.ending_environment_steps,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": final_chain,
    }.items():
        _same(learner.get(key), expected, "learner counter " + key)
    for key, expected in loaded.policy_guard_diagnostics.to_snapshot_fields().items():
        _same(learner.get(key), expected, "checkpoint diagnostic " + key)
    transport = shared._mapping(summary.get("transport"), "learner transport")
    for key, expected in {
        "accepted_through": expectations.ending_environment_steps,
        "checkpointed_through": expectations.ending_environment_steps,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": contract.steps,
        "clean_stops": 1,
    }.items():
        _same(transport.get(key), expected, "learner transport " + key)
    stop = shared._mapping(summary.get("stop_checkpoint"), "stop checkpoint")
    _same(stop.get("resume_eligible"), True, "full final format eligibility")
    latest = shared._mapping(summary.get("latest_checkpoint"), "latest checkpoint")
    for key, expected in {
        "checkpoint_filename": loaded.source_path.name,
        "checkpoint_sha256": loaded.source_sha256,
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": final_chain,
    }.items():
        _same(latest.get(key), expected, "latest checkpoint " + key)
    assert config.policy_guard is not None
    if SOURCE_TRAINING_UPDATES < 1255445:
        raise shared.QRSACSmokeAuditError("original actor freeze is not complete")
    attempts = shared._actor_updates_in_window(
        starting_updates=SOURCE_TRAINING_UPDATES,
        ending_updates=expectations.ending_training_updates,
        freeze_boundary=1255445,
        interval=config.policy_guard.actor_update_interval,
    )
    _same(attempts, contract.steps // 4, "exact scheduled actor attempts")
    actor_audit = shared._audit_exploration_guard_counters(
        learner=learner,
        source=PolicyGuardDiagnostics.from_state_dict(
            source["distributed_runtime"]["policy_guard_diagnostics"],
        ),
        scheduled_attempts=attempts,
        new_steps=contract.steps,
        maximum_step_kl=0.001,
    )
    latest_step = shared._mapping(summary.get("latest_step"), "latest learner step")
    for key, expected in {
        "transition_id": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "updates_performed": 1,
    }.items():
        _same(latest_step.get(key), expected, "latest learner step " + key)
    metrics = shared._mapping(latest_step.get("last_metrics"), "latest metrics")
    finite = {
        key: shared._finite(metrics.get(key), "metric " + key)
        for key in (
            "critic_loss",
            "actor_loss",
            "entropy_alpha_loss",
            "entropy_alpha",
            "policy_entropy",
            "q_mean",
            "target_q_mean",
            "critic_gradient_norm",
            "actor_gradient_norm",
            "base_actor_loss",
            "reference_kl",
            "weighted_reference_kl",
            "quantile_spread",
            "critic_disagreement",
        )
    }
    if any(finite[key] < 0 for key in ("critic_loss", "quantile_spread", "critic_disagreement")):
        raise shared.QRSACSmokeAuditError("negative QR-SAC loss/spread/disagreement")
    latest_due = (expectations.ending_training_updates - 1 - 1255445) % 4 == 0
    if latest_due:
        if (metrics.get("actor_update_applied"), metrics.get("actor_update_rolled_back")) not in {
            (True, False),
            (False, True),
        }:
            raise shared.QRSACSmokeAuditError("latest actor update flags contradictory")
        step_kl = shared._finite(metrics.get("step_kl"), "step KL")
        rolled_back = metrics["actor_update_rolled_back"]
        if step_kl < 0 or (step_kl > 0.001) != rolled_back:
            raise shared.QRSACSmokeAuditError("latest actor step KL rollback mismatch")
    else:
        _same(metrics.get("actor_update_applied"), False, "latest skipped actor update")
        _same(metrics.get("actor_update_rolled_back"), False, "latest skipped actor rollback")
        shared._audit_frozen_actor_step_kl(metrics.get("step_kl"))
    _same(summary.get("gpu"), ready.get("gpu"), "GPU custody")
    gpu = shared._audit_gpu(shared._mapping(ready.get("gpu"), "GPU"))
    final_learner = shared._mapping(final.get("learner"), "final learner")
    _same(final_learner.get("algorithm"), "qrsac", "learner algorithm")
    exact_algorithm = _audit_target_algorithm(config)
    for key, expected in exact_algorithm.items():
        _same(final_learner["config"].get(key), expected, "unchanged algorithm " + key)
    tensor_audit: dict[str, Any] = {}
    for key in (
        "actor",
        "actor_optimizer",
        "critic",
        "critic_optimizer",
        "target_critic",
        "log_alpha",
        "alpha_optimizer",
    ):
        tensor_audit[key] = shared._tensor_tree_audit(final_learner.get(key), "finite " + key)
        if state_digest(final_learner.get(key)) == state_digest(source["learner"].get(key)):
            raise shared.QRSACSmokeAuditError("learned state did not change: " + key)
    _same(
        shared._mapping(final.get("n_step_accumulator"), "n-step").get("pending"),
        [],
        "clean final n-step drain",
    )
    _same(
        final["counters"].get("automatic_resets"),
        event_audit["exact_reset_accounting"]["ending_automatic_resets"],
        "exact resets",
    )
    replay = shared._audit_replay_rows(
        source_replay=source["replay"],
        final_replay=final["replay"],
        steps=steps,
        gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay["retained_source_state"] = shared._audit_retained_replay(
        source_replay=source["replay"],
        final_replay=final["replay"],
        new_steps=contract.steps,
    )
    replay["independent_pedal_telemetry_binding"] = (
        independent._audit_independent_rich_input_replay(
            source_replay=source["replay"],
            final_replay=final["replay"],
            steps=steps,
            gamma=config.algorithm.gamma,
        )
    )
    replay["protected_raw_fifo_proof"] = independent._audit_independent_protected_replay(
        source_payload=source,
        final_payload=final,
        steps=steps,
        episode_boundary_audit=boundaries,
    )
    return {
        "schema_version": 1,
        "ok": True,
        "status": "passed",
        "kind": contract.audit_kind,
        "window_kind": contract.window_kind,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "replay_action_semantics": "requested_command_v2",
        "identity": {
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        },
        "counters": {
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "ending_environment_steps": expectations.ending_environment_steps,
            "ending_training_updates": expectations.ending_training_updates,
            "environment_steps_added": contract.steps,
            "training_updates_added": contract.steps,
        },
        "collector": collector_audit,
        "event_and_transition_chain": dict(event_audit),
        "learner": {
            "clean_stop": True,
            "actor_attempt_audit": actor_audit,
            "finite_latest_metrics": finite,
            "algorithm": exact_algorithm,
            "original_actor_freeze_completed": True,
            "actor_freeze_restarted": False,
            "n_step_accumulator_empty": True,
            "tensor_state": tensor_audit,
        },
        "gpu": gpu,
        "replay": replay,
        "immutable_inputs": {},
        "checkpoints": {
            "final_sha256": loaded.source_sha256,
            "strict_production_resume_load": True,
            "resume_core_state_sha256": loaded.core_state_sha256,
        },
    }


@dataclass(frozen=True, slots=True)
class PersistenceValidationExpectations(shared.SmokeExpectations):
    new_steps: int = 5000

    def __post_init__(self) -> None:
        _assert_expectations(self)


def _assert_expectations(
    expectations: shared.SmokeExpectations,
    *,
    contract: _PersistenceContract = _CONTRACT,
) -> None:
    if contract is _CONTRACT:
        if type(expectations) is not PersistenceValidationExpectations:
            raise shared.QRSACSmokeAuditError("persistence requires exact versioned expectations")
        validate_run = validate_persistence_validation_run
    elif contract.mode == "PersistenceLearningValidation":
        from tmrl_speedrun.bounded_transition_audit import (
            validate_persistence_learning_validation_run,
        )
        from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
            _CONTRACT as learning_contract,
        )
        from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
            PersistenceLearningValidationExpectations,
        )

        if contract is not learning_contract or type(expectations) is not (
            PersistenceLearningValidationExpectations
        ):
            raise shared.QRSACSmokeAuditError("persistence requires exact versioned expectations")
        validate_run = validate_persistence_learning_validation_run
    elif contract.mode == "GroupedPersistenceLearningValidation":
        from tmrl_speedrun.bounded_transition_audit import (
            validate_grouped_persistence_learning_validation_run,
        )
        from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
            _CONTRACT as grouped_contract,
        )
        from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
            GroupedPersistenceLearningValidationExpectations,
        )
        if contract is not grouped_contract or type(expectations) is not (
            GroupedPersistenceLearningValidationExpectations
        ):
            raise shared.QRSACSmokeAuditError("persistence requires exact versioned expectations")
        validate_run = validate_grouped_persistence_learning_validation_run
    else:
        raise shared.QRSACSmokeAuditError("persistence requires exact versioned expectations")
    for name, expected in {
        "new_steps": contract.steps,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "identity_sha256": TARGET_IDENTITY_SHA256,
        "parent_sha256": SOURCE_CHECKPOINT_SHA256,
        "chain_anchor_sha256": SOURCE_TRANSITION_SHA256,
        "lineage_id": TARGET_EXPERIMENT + "-lineage-v1",
    }.items():
        _same(getattr(expectations, name), expected, "persistence expectations " + name)
    try:
        validate_run(expectations.run_id, expectations.lineage_id)
    except BoundedTransitionAuditError as exc:
        raise shared.QRSACSmokeAuditError(str(exc)) from exc


def _audit_target_report(
    report: Mapping[str, Any],
    *,
    bundle: DistributedMigrationBundle,
    config_sha256: str,
    bundle_sha256: str,
    expectations: shared.SmokeExpectations,
    contract: _PersistenceContract = _CONTRACT,
) -> None:
    _assert_expectations(expectations, contract=contract)
    validate_qrsac_target_truncation_bundle(bundle)
    for name, expected in {
        "schema_version": 1,
        "kind": TARGET_TRUNCATION_BRANCH_KIND,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "compiled_source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "target_config_sha256": config_sha256,
        "bundle_sha256": bundle_sha256,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "lineage_id": expectations.lineage_id,
        "branch": bundle.provenance["branch"],
        "integrity": bundle.integrity,
        "collector_donor_custody": bundle.provenance["branch"]["rng_preservation"],
        "source_unchanged": True,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "live_launch_performed": False,
        "production_admitted": False,
        "promotion_authorized": False,
        "infinite_training_authorized": False,
    }.items():
        _same(report.get(name), expected, "reference report " + name)


def _terminal(
    manifest: Mapping[str, Any],
    *,
    expectations: shared.SmokeExpectations,
    config: ProjectConfig,
    bundle_sha: str,
    collector_root: Path,
    learner_root: Path,
    contract: _PersistenceContract = _CONTRACT,
) -> None:
    _assert_expectations(expectations, contract=contract)
    if contract.foreign_declarations & set(manifest):
        raise shared.QRSACSmokeAuditError("reference validation cannot reuse another authority")
    for name, expected in {
        "schema_version": 1,
        "status": contract.terminal_status,
        "profile": "qrsac_nstep5_" + contract.mode.lower(),
        "algorithm": "qrsac",
        "n_step": 5,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "promotable": False,
        "resume_eligible": False,
        "continuation_authorized": False,
        "unbounded": False,
        "collection_mode": "bounded",
        "steps": contract.steps,
        "actual_run_steps": contract.steps,
        "stop_reason": "max_environment_steps",
        "run_id": expectations.run_id,
        "lineage_id": expectations.lineage_id,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "final_environment_steps": expectations.ending_environment_steps,
        "final_training_updates": expectations.ending_training_updates,
        "config_sha256": TARGET_CONFIG_SHA256,
        "bundle_sha256": bundle_sha,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        contract.key: contract.declaration(config),
    }.items():
        _same(manifest.get(name), expected, "reference terminal " + name)
    _same(
        shared._mapping(manifest.get("resume"), "no resume").get("enabled"), False, "migration only"
    )
    tag = manifest.get("session_tag")
    if (
        type(tag) is not str
        or not tag
        or any(not (char.isascii() and (char.isalnum() or char in "-_")) for char in tag)
    ):
        raise shared.QRSACSmokeAuditError("reference session tag unsafe")
    _same(expectations.run_id, contract.run_prefix + "-" + tag, "owned run ID")
    roots = shared._mapping(manifest.get("roots"), "reference roots")
    for name, path, expected in (
        (
            "collector_windows",
            collector_root,
            _root() / BRANCH_RELATIVE / f"windows-collector-{contract.path_component}-{tag}",
        ),
        (
            "learner_wsl",
            learner_root,
            Path(f"/home/user/tmrl-runs/qrsac-{contract.path_component}-{tag}"),
        ),
        (
            "service_windows",
            _path(roots.get("service_windows")),
            _root() / BRANCH_RELATIVE / f"service-{contract.path_component}-{tag}",
        ),
    ):
        shared._same(_path(roots.get(name)), path, "manifest root")
        shared._same(path, expected, "exact owned reference root")


def _binding(
    binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    binding_path: Path,
    binding_sha: str,
    config_path: Path,
    bundle_path: Path,
    bundle_sha: str,
    report_path: Path,
    report_sha: str,
    expectations: shared.SmokeExpectations,
    pins: dict[Path, str],
    contract: _PersistenceContract = _CONTRACT,
) -> None:
    _assert_expectations(expectations, contract=contract)
    root, runtime_root = _root(), Path(__file__).resolve().parents[2]
    canonical_bindings = {
        root / BRANCH_RELATIVE / contract.binding_filename,
    }
    if contract is _CONTRACT:
        canonical_bindings.add(
            root / BRANCH_RELATIVE / "production-binding-persistence-validation-v2.json"
        )
    if binding_path not in canonical_bindings:
        raise shared.QRSACSmokeAuditError("canonical reference binding mismatch")
    _same(binding.get("schema_version"), 1, "binding schema")
    _same(binding.get("kind"), "tmrl_qrsac_nstep5_production_binding", "binding kind")
    claim = shared._mapping(manifest.get("production_binding"), "trusted binding claim")
    _same(set(claim), {"path", "sha256"}, "binding claim fields")
    shared._same(_path(claim["path"]), binding_path, "binding path custody")
    _same(claim["sha256"], binding_sha, "external binding custody")
    for key, path, digest in (
        ("config", config_path, TARGET_CONFIG_SHA256),
        ("bundle", bundle_path, bundle_sha),
        ("report", report_path, report_sha),
    ):
        entry = shared._mapping(binding.get(key), "reference bound " + key)
        _same(entry.get("sha256"), digest, "bound artifact SHA")
        original = root / str(entry.get("windows_relative", "")).replace("\\", "/")
        _pin(original, digest, pins)
        if path != original:
            shared._same(_path(entry.get("wsl")), path, "exact executing artifact copy")
    source = shared._mapping(binding.get("source"), "bound source")
    for key, expected in {
        "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "transition_sha256": SOURCE_TRANSITION_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
    }.items():
        _same(source.get(key), expected, "bound source " + key)
    target = shared._mapping(binding.get("target"), "bound target")
    for key, expected in {
        "algorithm": "qrsac",
        "n_step": 5,
        "actor_payload_kind": "tmrl_qrsac_actor",
        "actor_freeze_until_update": 1255445,
        "clean_reset": False,
        "migration_kind": TARGET_TRUNCATION_BRANCH_KIND,
        "physical_pedal_modes": 4,
        "replay_action_semantics": "requested_command_v2",
        "observation_dim": 106,
        "target_truncation_mode": contract.mode,
        "target_quantiles_to_drop": 4,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
    }.items():
        _same(target.get(key), expected, "bound target " + key)
    _same(
        shared._mapping(binding.get("run"), "bound run").get("lineage_id"),
        expectations.lineage_id,
        "bound lineage",
    )
    audit = shared._mapping(binding.get("audit"), "bound audit")
    _same(audit.get("output_kind"), contract.audit_kind, "bound output kind")
    names: set[str] = set()
    rows = audit.get("runtime_sources")
    sync = manifest.get("code_sync")
    if type(rows) is not list or type(sync) is not list:
        raise shared.QRSACSmokeAuditError("missing externally bound runtime closure")
    for raw in rows:
        row = shared._mapping(raw, "runtime row")
        _same(set(row), {"windows_relative", "sha256"}, "runtime row fields")
        normalized = str(row["windows_relative"]).replace("\\", "/")
        if (
            normalized in names
            or not normalized
            or ":" in normalized
            or Path(normalized).is_absolute()
            or ".." in normalized.split("/")
        ):
            raise shared.QRSACSmokeAuditError("duplicate/unsafe runtime dependency")
        names.add(normalized)
        matches = [
            entry
            for entry in sync
            if type(entry) is dict
            and str(entry.get("relative_path", "")).replace("\\", "/") == normalized
        ]
        if len(matches) != 1:
            raise shared.QRSACSmokeAuditError("runtime dependency missing/duplicated in sync")
        _same(set(matches[0]), {"relative_path", "sha256"}, "sync fields")
        _same(matches[0]["sha256"], row["sha256"], "trusted sync hash")
        _pin(root / normalized, row["sha256"], pins)
        _pin(runtime_root / normalized, row["sha256"], pins)
    if not names >= contract.required_runtime_sources:
        raise shared.QRSACSmokeAuditError("reference runtime closure omits required dependencies")
    for prefix, relative in (
        ("module", contract.module_relative),
        ("tool", contract.tool_relative),
    ):
        _same(
            str(audit.get(prefix + "_windows_relative", "")).replace("\\", "/"),
            relative,
            "bound audit entrypoint",
        )
        _same(audit.get(prefix + "_sha256"), pins[root / relative], "actual audit entrypoint hash")
    if _uses_grouped_storage(contract):
        from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
            _audit_deployment_validation,
        )
        _audit_deployment_validation(binding, manifest, pins)


def _gates(
    *,
    config: ProjectConfig,
    config_path: Path,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    expectations: shared.SmokeExpectations,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    final_payload: Mapping[str, Any],
    checkpoint_root: Path,
    pins: dict[Path, str],
    contract: _PersistenceContract = _CONTRACT,
) -> dict[str, Any]:
    _assert_expectations(expectations, contract=contract)
    expected: Any
    value: Any
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "start_training_updates": SOURCE_TRAINING_UPDATES,
        "configured_relative_steps": [],
        "additional_relative_steps": list(contract.gates),
        "effective_relative_steps": list(contract.gates),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    _same(list(config.checkpoint.evaluation_gate_relative_steps), [], "no config gate mutation")
    for payload in (ready, summary):
        _same(payload.get("evaluation_gate_schedule"), schedule, "actual full-gate schedule")
        _same(
            payload.get(contract.key),
            contract.declaration(config),
            "actual reference gate declaration",
        )
    gates = summary.get("evaluation_gates")
    if type(gates) is not list or len(gates) != len(contract.gates) or len(steps) != contract.steps:
        raise shared.QRSACSmokeAuditError("target validation requires its genuine full gates")
    source = bundle.migrated_checkpoint
    source_guard = source["learner"]["policy_guard"]
    source_diag = PolicyGuardDiagnostics.from_state_dict(
        source["distributed_runtime"]["policy_guard_diagnostics"]
    )
    proof: list[dict[str, Any]] = []
    for relative, raw in zip(contract.gates, gates, strict=True):
        gate = shared._mapping(raw, "reference gate")
        _same(
            set(gate),
            {
                "relative_environment_steps",
                "environment_steps",
                "training_updates",
                "path",
                "sha256",
                "bytes",
            },
            "gate fields",
        )
        env, updates = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
        for key, value in {
            "relative_environment_steps": relative,
            "environment_steps": env,
            "training_updates": updates,
        }.items():
            _same(gate.get(key), value, "actual full gate counter")
        path = _path(gate.get("path"))
        shared._same(path.parent, checkpoint_root, "owned gate root")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "full gate filename",
        )
        _same(
            path.stat().st_size,
            shared._integer(gate.get("bytes"), "gate bytes", minimum=1),
            "full gate bytes",
        )
        _pin(path, gate.get("sha256"), pins)
        with shared._project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path,
                expected_checkpoint_sha256=pins[path],
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        for value, expected in (
            (loaded.environment_steps, env),
            (loaded.training_updates, updates),
            (loaded.transition_sha256, steps[relative - 1].content_sha256),
            (loaded.source_path, path),
            (loaded.source_sha256, pins[path]),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot"),
            (loaded.prior_service_generation, 0),
        ):
            shared._same(value, expected, "strict full gate identity/counters")
        payload = shared._mapping(loaded.payload, "full gate payload")
        _same(payload.get("kind"), "distributed_evaluation_gate", "nonresumable full gate")
        _same(payload.get("schema_version"), 2, "gate schema")
        for name in (
            "actor",
            "actor_optimizer",
            "critic",
            "critic_optimizer",
            "target_critic",
            "log_alpha",
            "alpha_optimizer",
        ):
            shared._tensor_tree_audit(payload["learner"].get(name), "gate finite " + name)
        runtime = shared._mapping(payload.get("distributed_runtime"), "gate runtime")
        _same(runtime.get("resume_eligible"), False, "gate never resume-authorized")
        guard = payload["learner"]["policy_guard"]
        for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            _same(
                state_digest(guard.get(key)),
                state_digest(source_guard.get(key)),
                "unchanged inherited guard",
            )
        attempts = shared._audit_exploration_guard_counters(
            learner=PolicyGuardDiagnostics.from_state_dict(
                runtime.get("policy_guard_diagnostics")
            ).to_snapshot_fields(),
            source=source_diag,
            scheduled_attempts=relative // 4,
            new_steps=relative,
            maximum_step_kl=0.001,
        )
        if relative == contract.steps:
            for key in ("learner", "counters"):
                _same(
                    state_digest(payload.get(key)),
                    state_digest(final_payload.get(key)),
                    "final gate exact learner/counters",
                )
            _same(
                state_digest(runtime.get("learner_gpu_generator_state")),
                state_digest(final_payload["distributed_runtime"]["learner_gpu_generator_state"]),
                "final gate exact update RNG",
            )
        proof.append({**gate, "actor_attempt_audit": attempts, "resume_eligible": False})
    return {
        "relative_steps": list(contract.gates),
        "gates": proof,
        "full_learner_counters_update_rng_match_final": True,
        "replay_nstep_core_clean_tail_equality_claimed": False,
    }


def _audit_persistence_contract(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    production_binding_path: Path,
    expected_binding_sha256: str,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    expectations: shared.SmokeExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
    contract: _PersistenceContract,
) -> dict[str, Any]:
    expected: Any
    _assert_expectations(expectations, contract=contract)
    _same(required_transition_schema_version, 2, "explicit required transition2")
    _same(required_recovery_evidence_schema_version, 2, "explicit required recovery2")
    _same(expected_config_sha256, TARGET_CONFIG_SHA256, "compiled target config")
    shared._sha256_text(expected_bundle_sha256, "external target-truncation bundle SHA")
    shared._sha256_text(expected_migration_report_sha256, "external target-truncation report SHA")
    (
        config_path,
        bundle_path,
        migration_report_path,
        production_binding_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ) = (
        path.expanduser().resolve()
        for path in (
            config_path,
            bundle_path,
            migration_report_path,
            production_binding_path,
            collector_root,
            learner_root,
            launch_manifest_path,
        )
    )
    pins: dict[Path, str] = {}
    for path, digest in (
        (config_path, expected_config_sha256),
        (bundle_path, expected_bundle_sha256),
        (migration_report_path, expected_migration_report_sha256),
        (production_binding_path, expected_binding_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        _pin(path, digest, pins)
    config = load_config(config_path)
    _same(config_path.name, TARGET_CONFIG_NAME, "target config filename")
    _audit_target_algorithm(config)
    manifest, binding = _json(launch_manifest_path), _json(production_binding_path)
    _terminal(
        manifest,
        expectations=expectations,
        config=config,
        bundle_sha=expected_bundle_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        contract=contract,
    )
    _binding(
        binding,
        manifest,
        binding_path=production_binding_path,
        binding_sha=expected_binding_sha256,
        config_path=config_path,
        bundle_path=bundle_path,
        bundle_sha=expected_bundle_sha256,
        report_path=migration_report_path,
        report_sha=expected_migration_report_sha256,
        expectations=expectations,
        pins=pins,
        contract=contract,
    )
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    _audit_target_report(
        _json(migration_report_path),
        bundle=bundle,
        config_sha256=expected_config_sha256,
        bundle_sha256=expected_bundle_sha256,
        expectations=expectations,
        contract=contract,
    )
    migrated = bundle.migrated_checkpoint
    report = _json(migration_report_path)
    _pin(_path(report.get("source_checkpoint")), SOURCE_CHECKPOINT_SHA256, pins)
    verify_source_collector_rng(project_root=_root())
    summaries: dict[str, dict[str, Any]] = {}
    evidence = shared._mapping(manifest.get("terminal_evidence"), "external terminal custody")
    _same(
        set(evidence),
        {
            "collector_summary_path",
            "collector_summary_sha256",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
            "learner_ready_path_wsl",
            "learner_ready_sha256",
        },
        "terminal evidence fields",
    )
    for role, path, path_field, hash_field in (
        (
            "collector",
            collector_root / "collector-summary.json",
            "collector_summary_path",
            "collector_summary_sha256",
        ),
        (
            "learner",
            learner_root / "summary.json",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
        ),
        ("ready", learner_root / "ready.json", "learner_ready_path_wsl", "learner_ready_sha256"),
    ):
        shared._same(_path(evidence.get(path_field)), path, "owned terminal evidence path")
        _pin(path, evidence.get(hash_field), pins)
        summaries[role] = _json(path)
        if contract.foreign_declarations & set(summaries[role]):
            raise shared.QRSACSmokeAuditError("foreign learner/collector declaration")
        _same(
            summaries[role].get(contract.key),
            contract.declaration(config),
            "exact actual mode declaration",
        )
    ready, summary, collector = (summaries[role] for role in ("ready", "learner", "collector"))
    watermark = shared._mapping(ready.get("initial_checkpoint"), "trusted initial watermark")
    checkpoint_root = learner_root / "checkpoints"
    initial_path = checkpoint_root / str(watermark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoint_root or not initial_path.name.endswith("-initial.pt"):
        raise shared.QRSACSmokeAuditError("initial checkpoint ownership invalid")
    _pin(initial_path, watermark.get("checkpoint_sha256"), pins)
    initial = shared._mapping(
        _torch().load(initial_path, map_location="cpu", weights_only=False), "trusted full initial"
    )
    _pin(initial_path, pins[initial_path], {})
    _initial(initial, bundle)
    events = collector_root / "collector-metrics/events.jsonl"
    _pin(events, shared.file_sha256(events), pins)
    steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    final_chain = str(event_audit["last_transition_sha256"])
    stop = shared._mapping(summary.get("stop_checkpoint"), "clean final")
    final_path = _path(stop.get("path"))
    if final_path.parent != checkpoint_root or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final checkpoint ownership invalid")
    _pin(final_path, stop.get("sha256"), pins)
    terminal_stop = shared._mapping(manifest.get("stop_checkpoint"), "terminal final")
    shared._same(_path(terminal_stop.get("path_wsl")), final_path, "terminal exact final path")
    _same(terminal_stop.get("sha256"), pins[final_path], "terminal exact final SHA")
    with shared._project_working_directory(config_path):
        loaded = load_distributed_resume_checkpoint(
            final_path,
            expected_checkpoint_sha256=pins[final_path],
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
        )
    final_payload = loaded.payload
    _same(loaded.prior_service_generation, 0, "fresh target service generation")
    for name in (
        "actor",
        "actor_optimizer",
        "critic",
        "critic_optimizer",
        "target_critic",
        "log_alpha",
        "alpha_optimizer",
    ):
        shared._tensor_tree_audit(final_payload["learner"].get(name), "final finite " + name)
    guard = final_payload["learner"]["policy_guard"]
    if state_digest(final_payload["learner"]["critic_optimizer"]) == state_digest(
        migrated["learner"]["critic_optimizer"]
    ):
        raise shared.QRSACSmokeAuditError("reference critic Adam state did not learn")
    for name in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        _same(
            state_digest(guard.get(name)),
            state_digest(migrated["learner"]["policy_guard"].get(name)),
            "unchanged original fixed guard",
        )
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=steps,
        source_counters=migrated["counters"],
        final_counters=final_payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    bodies: list[tuple[TransitionRecord, ...]] = []
    retained: dict[str, Any] = {}
    retention_policy: AuditRetentionPolicy
    for role, journal_root, payloads in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        manifest_path = journal_root / "transition-log-manifest.json"
        _pin(manifest_path, shared.file_sha256(manifest_path), pins)
        hello = SessionHello.from_payload(_json(manifest_path)["hello"])
        for field, expected in {
            "role": role,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        }.items():
            _same(getattr(hello, field), expected, "retention hello identity")
        if contract is _CONTRACT:
            retention_policy = PersistenceValidationTransitionAuditPolicy()
            metadata_filename = PERSISTENCE_VALIDATION_AUDIT_METADATA_FILENAME
            verify_retention = verify_persistence_validation_transition_audit
        elif _uses_grouped_storage(contract):
            from tmrl_speedrun.bounded_transition_audit import (
                GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME,
                GroupedPersistenceLearningValidationTransitionAuditPolicy,
                verify_grouped_persistence_learning_validation_transition_audit,
            )
            retention_policy = GroupedPersistenceLearningValidationTransitionAuditPolicy()
            metadata_filename = GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME
            verify_retention = verify_grouped_persistence_learning_validation_transition_audit
        else:
            from tmrl_speedrun.bounded_transition_audit import (
                PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME,
                PersistenceLearningValidationTransitionAuditPolicy,
                verify_persistence_learning_validation_transition_audit,
            )
            retention_policy = PersistenceLearningValidationTransitionAuditPolicy()
            metadata_filename = PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME
            verify_retention = verify_persistence_learning_validation_transition_audit
        retention_policy.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        metadata_sha: str | None = None
        for payload in payloads:
            _same(
                payload.get("bounded_transition_audit"),
                retention_policy.declaration(hello),
                "whole typed retention declaration",
            )
            metadata = shared._mapping(
                payload.get("bounded_transition_audit_metadata"), "retention metadata"
            )
            _same(set(metadata), {"filename", "role", "sha256"}, "retention metadata keys")
            _same(metadata.get("filename"), metadata_filename, "versioned retention metadata")
            _same(metadata.get("role"), role, "retention role")
            digest = shared._sha256_text(metadata.get("sha256"), "retention metadata SHA")
            if metadata_sha is not None:
                _same(digest, metadata_sha, "unchanged retention metadata")
            metadata_sha = digest
        assert metadata_sha is not None
        verified = verify_retention(
            journal_root,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        bodies.append(verified.records)
        retained[role] = verified.report
        _pin(journal_root / metadata_filename, metadata_sha, pins)
        for entry in verified.report["generations"]:
            _pin(journal_root / entry["filename"], entry["sha256"], pins)
    _same(
        [record.to_payload() for record in bodies[0]],
        [record.to_payload() for record in bodies[1]],
        "both full authenticated streams identical",
    )
    raw = target._records(
        bodies[0],
        steps,
        source_replay=migrated["replay"],
        final_replay=final_payload["replay"],
        contract=cast(Any, contract),
    )
    _finish_custody(bodies[0], source=migrated, final=final_payload, events_path=events)
    gates = _gates(
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=expectations,
        ready=ready,
        summary=summary,
        steps=steps,
        final_payload=final_payload,
        checkpoint_root=checkpoint_root,
        pins=pins,
        contract=contract,
    )
    publication_rows = summary.get("actor_publication_history")
    if type(publication_rows) is not list or not 1 <= len(publication_rows) <= 5001:
        raise shared.QRSACSmokeAuditError("missing bounded actual actor publication history")
    actor_history = [
        ActorSnapshotMetadata.from_payload(shared._mapping(row, "published actor metadata"))
        for row in publication_rows
    ]
    _same(actor_history[0].actor_revision, 0, "initial actual actor publication")
    _same(
        actor_history[0].source_transition_id,
        SOURCE_ENVIRONMENT_STEPS,
        "initial actor source boundary",
    )
    rng_audit = _audit_rng_custody(
        collector_root=collector_root, collector=collector, expectations=expectations,
        bundle=bundle, bundle_sha256=expected_bundle_sha256, loaded=loaded,
        transitions=bodies[0], actor_history=actor_history, checkpoint_sha256=pins[final_path],
        runtime_summary_sha256=pins[collector_root / "collector-summary.json"], contract=contract,
    )
    base = _runtime_and_learning(
        config=config,
        expectations=expectations,
        bundle=bundle,
        ready=ready,
        summary=summary,
        collector=collector,
        loaded=loaded,
        steps=steps,
        event_audit=event_audit,
        boundaries=boundaries,
        contract=contract,
    )
    tails: dict[str, Any] = {}
    for role, journal in (
        ("collector", collector_root / "spool"),
        ("learner", learner_root / "journal"),
    ):
        tails[role] = shared._audit_empty_manifest(
            _json(journal / "transition-log-manifest.json"),
            role=role,
            expectations=expectations,
            final_chain=final_chain,
        )
    base["durable_clean_tails"] = tails
    if contract is not _CONTRACT:
        if _uses_grouped_storage(contract):
            from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
                _audit_immediate_neutral,
            )
        else:
            from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
                _audit_immediate_neutral,
            )

        base["immediate_neutral"] = _audit_immediate_neutral(
            collector_root=collector_root,
            collector=collector,
            events_path=events,
            pins=pins,
        )
    safety_path = collector_root / "windows-runtime-safety.json"
    _pin(safety_path, shared.file_sha256(safety_path), pins)
    safety = _json(safety_path)
    for key, expected in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), expected, "keep-awake safety " + key)
    shared._integer(safety.get("owner_thread_id"), "same owner thread", minimum=1)
    shared._integer(safety.get("previous_execution_state"), "successful keep-awake call", minimum=1)
    preflight = shared._mapping(safety.get("unattended_preflight"), "unattended blockers")
    _same(preflight.get("ok"), True, "successful blockers preflight")
    _same(preflight.get("blockers"), [], "no unattended blockers")
    verify_source_collector_rng(project_root=_root())
    if _uses_grouped_storage(contract):
        from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
            _audit_deployment_validation,
        )
        base["deployment_validation"] = _audit_deployment_validation(binding, manifest, pins)
    for path, digest in pins.items():
        _pin(path, digest, {})
    base.update(
        {
            "kind": contract.audit_kind,
            "production_mode": contract.mode,
            "nonpromotable": True,
            "continuation_authorized": False,
            "required_transition_schema_version": 2,
            "required_recovery_evidence_schema_version": 2,
            contract.key: contract.declaration(config),
            "initial_full_learning_state_preserved": True,
            "episode_boundaries": boundaries,
            "retained_transition_audit": retained,
            "authenticated_record_content": raw,
            "collector_rng": rng_audit,
            "automatic_resume_authorized": False,
            "promotion_authorized": False,
            "keep_awake": {"activated_successfully": True, "cleared": True},
            "policy_speed_improvement_claimed": False,
        }
    )
    base["checkpoints"].update(
        {
            "final_path": str(final_path),
            "evaluation_gates": gates,
            "checkpoint_not_authorized_for_continuation_or_promotion": True,
        }
    )
    base["immutable_inputs"].update(
        {
            str(path): {"sha256_before": digest, "sha256_after": digest, "unchanged": True}
            for path, digest in pins.items()
        }
    )
    return base


def audit_qrsac_persistence_validation(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    production_binding_path: Path,
    expected_binding_sha256: str,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    expectations: PersistenceValidationExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    """Historical fixed5k entrypoint; it never accepts another mode or contract."""
    _assert_expectations(expectations, contract=_CONTRACT)
    return _audit_persistence_contract(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        production_binding_path=production_binding_path,
        expected_binding_sha256=expected_binding_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        launch_manifest_path=launch_manifest_path,
        expected_launch_manifest_sha256=expected_launch_manifest_sha256,
        expectations=expectations,
        required_transition_schema_version=required_transition_schema_version,
        required_recovery_evidence_schema_version=required_recovery_evidence_schema_version,
        contract=_CONTRACT,
    )
