"""Actual successor FULL-source audits; no controls, promotion or automatic resume.

The completed-window route remains strict. A distinct safety-stop route can
authenticate a nonempty prefix and durable FULL without relabelling it as a
completed window or inventing missing historical neutral evidence.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import qrsac_grouped_incident_continuation_audit as previous
from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as admission
from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as target
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    SessionHello,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.config import (
    DEFAULT_PEDAL_MODES,
    LEGACY_ALGORITHM_DEFAULTS,
    ProjectConfig,
    load_config,
)
from tmrl_speedrun.distributed_learner import (
    DistributedResumeState,
    PolicyGuardDiagnostics,
    _core_state_digest,
    _states_matching_checkpoint_schema,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.qrsac_actor_control_migration import (
    VerifiedReferenceControlFullStart,
    compose_reference_control_full_start,
    validate_reference_control_full_start,
)
from tmrl_speedrun.qrsac_actor_control_smoke_audit import _audit_adam_step_delta
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    IDENTITY_SHA,
    LINEAGE_ID,
    PARENT_SHA,
    RUN_ID,
    _record_path,
)
from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
    AUDIT_METADATA_FILENAME,
    LONG_DOSE_AUDIT_METADATA_FILENAME,
    GroupedSuccessorLongDoseTransitionAuditPolicy,
    GroupedSuccessorTransitionAuditPolicy,
    verify_grouped_successor_transition_audit,
)
from tmrl_speedrun.reserved_rng_audit import _checkpoint

AUDIT_KIND = "qrsac_grouped_successor_continuation_audit_v1"
MODE = "GroupedSuccessorContinuation"
SAFETY_STOP_PREFIX_AUDIT_KIND = admission.SAFETY_STOP_PREFIX_AUDIT_KIND
SAFETY_STOP_PREFIX_MODE = "GroupedSuccessorSafetyStopPrefixSource"
PROFILE = "qrsac-grouped-successor-continuation-v1"
EVALUATION_GATES = (5000, 10000, 25000)
AUDIT_MODULE_RELATIVE = "src/tmrl_speedrun/qrsac_grouped_successor_continuation_audit.py"
AUDIT_TOOL_RELATIVE = "tools/audit_qrsac_grouped_successor_continuation.py"
_same, _pin, _path, _json = previous._same, previous._pin, previous._path, previous._json


def _profile_for_identity(identity_sha256: str) -> admission.SourceProfile:
    """Expectations may use only registered identities, never caller-defined pins."""
    for case in (admission.TARGET_SOURCE_PROFILE, admission.INDEPENDENT_SOURCE_PROFILE):
        profile = admission.resolve_source_profile(case)
        if identity_sha256 == profile.identity_sha256:
            return profile
    raise shared.QRSACSmokeAuditError("unknown successor expectation identity")


def _audit_algorithm(config: ProjectConfig, profile: admission.SourceProfile) -> dict[str, Any]:
    if type(profile) is not admission.SourceProfile or (
        profile != admission.resolve_source_profile(profile.case_id)
    ):
        raise shared.QRSACSmokeAuditError("registered algorithm profile required")
    if profile.case_id == admission.TARGET_SOURCE_PROFILE:
        return target._audit_target_algorithm(config)
    expected = independent._audit_independent_algorithm(config)
    _same(config.observation.geometry_preview, "disabled", "unchanged106 layout")
    _same(config.observation.acceleration_timebase, "received_monotonic_v1", "unchanged timebase")
    _same(config.replay.batch_size, 32, "batch32")
    expected.update(
        {
            "name": "qrsac",
            "device": "cuda:0",
            "critic_type": "quantile",
            "num_quantiles": 32,
            "num_critics": 2,
            "drop_top_quantiles": 0,
            "quantile_huber_kappa": 1.0,
            "n_step": 5,
            "hidden_sizes": (64, 64),
            "updates_per_env_step": 1.0,
            "critic_lr": 0.0003,
            "entropy_lr": 0.0003,
        }
    )
    for name, wanted in expected.items():
        _same(getattr(config.algorithm, name), wanted, "independent continued algorithm " + name)
    return expected


@dataclass(frozen=True, slots=True)
class SuccessorAuditExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        profile = _profile_for_identity(self.identity_sha256)
        for key, expected in {
            "run_id": profile.run_id,
            "lineage_id": profile.lineage_id,
            "identity_sha256": profile.identity_sha256,
            "parent_sha256": profile.parent_sha256,
        }.items():
            _same(getattr(self, key), expected, "exact successor expectation " + key)
        _validate_dose_expectation(self.new_steps)
        shared._integer(self.starting_environment_steps, "source environment", minimum=1)
        shared._integer(self.starting_training_updates, "source updates", minimum=1)
        shared._sha256_text(self.chain_anchor_sha256, "actual source chain")


def _validate_dose_expectation(new_steps: int) -> None:
    """Expectations are evidence scope, not launch authority; main binds them to the token."""
    if type(new_steps) is not int or new_steps not in {25000, 250000}:
        raise shared.QRSACSmokeAuditError("unknown explicit successor audit budget")


def _dose_gates(expectations: SuccessorAuditExpectations | None) -> tuple[int, ...]:
    if expectations is None:
        return EVALUATION_GATES
    expectations.__post_init__()
    return (
        (25000, 50000, 100000, 150000, 200000, 250000)
        if expectations.new_steps == 250000 else EVALUATION_GATES
    )


@dataclass(frozen=True, slots=True)
class SafetyStopPrefixAuditExpectations(shared.SmokeExpectations):
    """A truthful accepted prefix of a requested25k window, never a completed window."""

    def __post_init__(self) -> None:
        profile = _profile_for_identity(self.identity_sha256)
        for key, expected in {
            "run_id": profile.run_id,
            "lineage_id": profile.lineage_id,
            "identity_sha256": profile.identity_sha256,
            "parent_sha256": profile.parent_sha256,
        }.items():
            _same(getattr(self, key), expected, "exact safety-stop expectation " + key)
        for name in ("starting_environment_steps", "starting_training_updates"):
            shared._integer(getattr(self, name), "safety-stop " + name, minimum=1)
        shared._sha256_text(self.chain_anchor_sha256, "safety-stop source chain")
        if type(self.new_steps) is not int or not 1 <= self.new_steps < 25000:
            raise shared.QRSACSmokeAuditError(
                "safety-stop audit requires a nonempty strict prefix below25000"
            )


def _expectations(
    source: DistributedResumeState,
    profile: admission.SourceProfile | None = None,
    *,
    content: Mapping[str, Any] | None = None,
) -> SuccessorAuditExpectations:
    if profile is None:
        profile = admission.resolve_source_profile()
    return SuccessorAuditExpectations(
        run_id=profile.run_id,
        lineage_id=profile.lineage_id,
        identity_sha256=profile.identity_sha256,
        parent_sha256=profile.parent_sha256,
        starting_environment_steps=source.environment_steps,
        starting_training_updates=source.training_updates,
        chain_anchor_sha256=source.transition_sha256,
        new_steps=25000 if content is None else admission.transition_budget_for_content(content),
    )


def _loaded(
    path: Path,
    digest: str,
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    config_path: Path,
    evaluation: bool = False,
    expectations: shared.SmokeExpectations | None = None,
) -> DistributedResumeState:
    """Strict-load using this audit's scope, never a previous helper's globals."""
    loader = (
        load_distributed_evaluation_checkpoint if evaluation else load_distributed_resume_checkpoint
    )
    with shared._project_working_directory(config_path=config_path):
        return loader(
            path,
            expected_checkpoint_sha256=digest,
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=PARENT_SHA
            if expectations is None
            else expectations.parent_sha256,
            expected_distributed_identity_sha256=(
                IDENTITY_SHA if expectations is None else expectations.identity_sha256
            ),
            run_id=RUN_ID if expectations is None else expectations.run_id,
            lineage_id=LINEAGE_ID if expectations is None else expectations.lineage_id,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SuccessorCustodyExpectations(grouped.GroupedRNGCustodyExpectations):
    admission_sha256: str

    def __post_init__(self) -> None:
        grouped.GroupedRNGCustodyExpectations.__post_init__(self)
        profile = _profile_for_identity(self.identity_sha256)
        shared._sha256_text(self.admission_sha256, "sealed successor custody admission")
        for key, expected in {
            "identity_sha256": profile.identity_sha256,
            "run_id": profile.run_id,
            "lineage_id": profile.lineage_id,
            "migration_bundle_sha256": profile.bundle_sha256,
            "parent_checkpoint_sha256": profile.parent_sha256,
        }.items():
            _same(getattr(self, key), expected, "successor custody identity " + key)
        start_updates = shared._integer(self.initial_training_updates, "source updates")
        new_transitions = self.final_transition_id - self.initial_transition_id
        _validate_dose_expectation(new_transitions)
        _same(self.final_training_updates, start_updates + new_transitions,
              "actual admitted updates")
        if self.final_sample_counter < self.initial_sample_counter + new_transitions:
            raise shared.QRSACSmokeAuditError("actual source+new draws are too few")


def _initial_full_preservation(
    initial: Mapping[str, Any],
    source: DistributedResumeState,
    *,
    preparation: VerifiedReferenceControlFullStart | None = None,
) -> dict[str, Any]:
    expected_core = source.core_state_sha256
    expected_learner = source.payload["learner"]
    source_ledger = source.payload.get("lineage", {}).get("offline_actor_preparation")
    expected_ledger = source_ledger
    if preparation is not None:
        validate_reference_control_full_start(preparation, source)
        expected_core = preparation.initial_core_state_sha256
        expected_learner = dict(expected_learner)
        expected_learner["actor"] = preparation.actor_state()
        expected_learner["actor_optimizer"] = preparation.actor_optimizer_state()
        expected_ledger = preparation.lineage_provenance()
        for key in ("actor", "actor_optimizer"):
            if state_digest(expected_learner[key]) == state_digest(source.payload["learner"][key]):
                raise shared.QRSACSmokeAuditError("prepared section did not change: " + key)
    _same(
        initial.get("lineage", {}).get("offline_actor_preparation"),
        expected_ledger,
        "exact separately recorded offline preparation lineage",
    )
    runtime = shared._mapping(initial.get("distributed_runtime"), "initial runtime")
    _same(initial.get("kind"), "distributed_resume-initial", "true FULL resume initial")
    _same(initial.get("schema_version"), 2, "initial schema")
    for name, expected in {
        "service_generation": source.prior_service_generation + 1,
        "transition_id": source.environment_steps,
        "transition_sha256": source.transition_sha256,
        "actor_revision": source.actor_revision + 1,
        "environment_temporal_state_restored": False,
    }.items():
        _same(runtime.get(name), expected, "initial preserved runtime " + name)
    projected_learner, projected_replay = _states_matching_checkpoint_schema(
        initial["learner"],
        initial["replay"],
        source_learner_state=source.payload["learner"],
        source_replay_state=source.payload["replay"],
    )
    # This source already has authenticated n-step horizons. Never hide altered
    # replay data behind the restore helper's legacy one-step projection.
    _same(
        state_digest(projected_replay),
        state_digest(initial["replay"]),
        "initial replay needs no synthesized horizon reinterpretation",
    )
    for name in (
        "learner",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
    ):
        _same(
            state_digest(projected_learner if name == "learner" else initial.get(name)),
            state_digest(expected_learner if name == "learner" else source.payload.get(name)),
            "source full initial equality " + name,
        )
    _same(
        state_digest(runtime.get("learner_gpu_generator_state")),
        state_digest(source.payload["distributed_runtime"]["learner_gpu_generator_state"]),
        "initial GPU update RNG retained",
    )
    raw_core = _core_state_digest(
        initial["learner"],
        initial["replay"],
        runtime["learner_gpu_generator_state"],
        initial.get("protected_success_replay"),
        initial.get("n_step_accumulator"),
    )
    _same(raw_core, runtime.get("core_state_sha256"), "recomputed RAW initial checkpoint core")
    projected_core = _core_state_digest(
        projected_learner,
        projected_replay,
        runtime["learner_gpu_generator_state"],
        initial.get("protected_success_replay"),
        initial.get("n_step_accumulator"),
    )
    _same(projected_core, expected_core, "recomputed source-schema FULL initial core")
    raw_config = shared._mapping(initial["learner"].get("config", {}), "raw initial config")
    projected_config = shared._mapping(
        projected_learner.get("config", {}), "projected initial config"
    )
    additions = {name: raw_config[name] for name in raw_config.keys() - projected_config.keys()}
    allowed_defaults = {**LEGACY_ALGORITHM_DEFAULTS, "pedal_modes": DEFAULT_PEDAL_MODES}
    for name, value in additions.items():
        if name not in allowed_defaults:
            raise shared.QRSACSmokeAuditError("unrecognized initial schema addition: " + name)
        _same(value, allowed_defaults[name], "exact typed initial additive default " + name)
    return {
        "source_checkpoint_sha256": source.source_sha256,
        "source_core_state_sha256": source.core_state_sha256,
        "initial_core_state_sha256": expected_core,
        "raw_checkpoint_core_state_sha256": raw_core,
        "recognized_additive_algorithm_metadata": additions,
        "allowed_changed_learner_sections": []
        if preparation is None
        else ["actor", "actor_optimizer"],
        "all_other_components_equal": True,
        "all_other_learning_components_equal": True,
        "all_other_raw_bytes_equal": not additions,
        "equality_scope": "original_checkpoint_schema_projection",
        "offline_updates_counted_as_online": False,
        "online_learning_baseline": "current_service_initial_learner",
    }


def _audit_resumed_lineage(
    *,
    source: DistributedResumeState,
    initial: Mapping[str, Any],
    final: DistributedResumeState,
    profile: admission.SourceProfile,
) -> dict[str, Any]:
    """Prove the constructor's exact one-generation lineage transform."""
    source_lineage = shared._mapping(source.payload.get("lineage"), "source lineage")
    initial_lineage = shared._mapping(initial.get("lineage"), "resume-initial lineage")
    final_lineage = shared._mapping(final.payload.get("lineage"), "final lineage")
    source_generation = shared._integer(
        source_lineage.get("generation"), "source lineage generation"
    )
    expected = copy.deepcopy(dict(source_lineage))
    expected["generation"] = source_generation + 1
    expected["distributed_service"] = {
        "run_id": profile.run_id,
        "lineage_id": profile.lineage_id,
        "service_generation": source.prior_service_generation + 1,
        "resume_parent_checkpoint_sha256": source.source_sha256,
        "resume_parent_transition_id": source.environment_steps,
        "resume_parent_transition_sha256": source.transition_sha256,
        "resume_source_runtime_schema_version": source.source_runtime_schema_version,
        "legacy_v1_attestation": copy.deepcopy(source.legacy_v1_attestation_provenance),
        "environment_temporal_state_restored": False,
    }
    _same(initial_lineage, expected, "exact resumed service lineage")
    _same(final_lineage, initial_lineage, "lineage unchanged during prefix learning")
    return {
        "source_lineage_sha256": state_digest(source_lineage),
        "resume_initial_lineage_sha256": state_digest(initial_lineage),
        "final_lineage_sha256": state_digest(final_lineage),
        "source_generation": source_generation,
        "continued_generation": source_generation + 1,
        "continued_service_generation": source.prior_service_generation + 1,
        "resume_parent_checkpoint_sha256": source.source_sha256,
        "resume_parent_transition_id": source.environment_steps,
        "resume_parent_transition_sha256": source.transition_sha256,
        "changed_source_fields": ["generation", "distributed_service"],
        "all_other_source_lineage_fields_preserved": True,
        "resume_initial_and_final_lineage_equal": True,
    }


def _prepared_start(
    source: DistributedResumeState,
    content: dict[str, Any],
    pins: dict[Path, str],
) -> VerifiedReferenceControlFullStart | None:
    """Re-compose the actual sealed two-state transform, not just declaration hashes."""
    record = admission.initial_preparation_for_content(content)
    if record is None:
        return None
    path = _record_path(record["preparation_path"])
    _pin(path, record["preparation_sha256"], pins)
    prepared = compose_reference_control_full_start(
        source,
        preparation_path=path,
        expected_preparation_sha256=record["preparation_sha256"],
    )
    _same(
        record,
        {
            "preparation_path": record["preparation_path"],
            "preparation_sha256": record["preparation_sha256"],
            "source_checkpoint_sha256": prepared.source_checkpoint_sha256,
            "source_core_state_sha256": prepared.source_core_state_sha256,
            "initial_core_state_sha256": prepared.initial_core_state_sha256,
            "initial_actor_sha256": prepared.initial_actor_sha256,
            "initial_actor_optimizer_sha256": prepared.initial_actor_optimizer_sha256,
            "lineage_provenance": prepared.lineage_provenance(),
        },
        "independently re-composed exact prepared initial state",
    )
    return prepared


def _runtime_learning(
    *,
    config: ProjectConfig,
    source: DistributedResumeState,
    final: DistributedResumeState,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    collector: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    event_audit: Mapping[str, Any],
    boundaries: Mapping[str, Any],
    expectations: SuccessorAuditExpectations,
    initial_learner: Mapping[str, Any] | None = None,
    long_dose_replay_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    expectations.__post_init__()
    if type(expectations) is not SuccessorAuditExpectations:
        raise shared.QRSACSmokeAuditError("v10 requires exact whole-run expectations")
    budget = expectations.new_steps
    src, payload = source.payload, final.payload
    collector_audit = shared._audit_collector_summary(
        collector,
        expectations=expectations,
        final_chain=final.transition_sha256,
    )
    map_identity = shared._mapping(collector.get("map_identity"), "actual collector map identity")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "actual training-map fingerprint",
    )
    if type(map_identity.get("map_uid")) is not str or not map_identity["map_uid"]:
        raise shared.QRSACSmokeAuditError("actual collector map UID is missing")
    shared._sha256_text(map_identity.get("map_sha256"), "actual collector map SHA")
    _same(
        collector.get("resume_checkpoint_sha256"),
        source.source_sha256,
        "collector FULL resume source",
    )
    for record in (ready, summary):
        for key, expected in {
            "schema_version": 1,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "service_generation": source.prior_service_generation + 1,
            "resume_checkpoint_sha256": source.source_sha256,
        }.items():
            _same(record.get(key), expected, "new continued learner " + key)
    _same(ready.get("status"), "ready", "learner readiness")
    _same(ready.get("next_transition_id"), source.environment_steps + 1, "new initial transition")
    _same(
        ready.get("continuation_identity_sha256"), expectations.identity_sha256, "learner identity"
    )
    _same(ready.get("parent_checkpoint_sha256"), expectations.parent_sha256, "original parent")
    _same(summary.get("status"), "clean_stop", "learner final status")
    _same(summary.get("error"), None, "learner final error")
    initial_watermark = shared._mapping(ready.get("initial_checkpoint"), "initial full watermark")
    for key, wanted in {
        "environment_steps": source.environment_steps,
        "training_updates": source.training_updates,
        "checkpointed_transition_sha256": source.transition_sha256,
    }.items():
        _same(initial_watermark.get(key), wanted, "initial full watermark " + key)
    _same(final.environment_steps, source.environment_steps + budget, "final env")
    _same(final.training_updates, source.training_updates + budget, "final updates")
    _same(
        final.prior_service_generation,
        source.prior_service_generation + 1,
        "continued physical generation",
    )
    _same(final.clean_stop_reason, "max_environment_steps", "final bounded stop")
    _same(
        final.transition_sha256, event_audit["last_transition_sha256"], "final authenticated chain"
    )
    learner = shared._mapping(summary.get("learner"), "final learner metrics")
    for key, expected in {
        "environment_steps": source.environment_steps + budget,
        "training_updates": source.training_updates + budget,
        "replay_total_inserted": source.environment_steps + budget,
        "checkpointed_transition_id": source.environment_steps + budget,
        "checkpointed_transition_sha256": final.transition_sha256,
    }.items():
        _same(learner.get(key), expected, "final continued counters " + key)
    for key, expected in final.policy_guard_diagnostics.to_snapshot_fields().items():
        _same(learner.get(key), expected, "final guard counters " + key)
    transport = shared._mapping(summary.get("transport"), "actual learner transport")
    for key, wanted in {
        "accepted_through": source.environment_steps + budget,
        "checkpointed_through": source.environment_steps + budget,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": budget,
        "clean_stops": 1,
    }.items():
        _same(transport.get(key), wanted, "actual learner transport " + key)
    _same(summary["stop_checkpoint"].get("resume_eligible"), True, "final full format eligibility")
    source_guard = src["learner"]["policy_guard"]
    final_guard = payload["learner"]["policy_guard"]
    _same(source_guard.get("anchor_start_updates"), 1250445, "original freeze anchor")
    _same(source_guard.get("unfreeze_update"), 1255445, "completed original freeze")
    for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        _same(
            state_digest(final_guard.get(key)),
            state_digest(source_guard.get(key)),
            "inherited fixed guard " + key,
        )
    assert config.policy_guard is not None
    attempts = shared._actor_updates_in_window(
        starting_updates=source.training_updates,
        ending_updates=source.training_updates + budget,
        freeze_boundary=1255445,
        interval=config.policy_guard.actor_update_interval,
    )
    _same(attempts, budget // config.policy_guard.actor_update_interval,
          "scheduled continued actor attempts")
    actor_audit = shared._audit_exploration_guard_counters(
        learner=learner,
        source=source.policy_guard_diagnostics,
        scheduled_attempts=attempts,
        new_steps=budget,
        maximum_step_kl=0.001,
    )
    last_step = shared._mapping(summary.get("latest_step"), "last step")
    for key, wanted in {
        "transition_id": source.environment_steps + budget,
        "training_updates": source.training_updates + budget,
        "updates_performed": 1,
    }.items():
        _same(last_step.get(key), wanted, "actual last learner step " + key)
    metrics = shared._mapping(last_step.get("last_metrics"), "last metrics")
    finite = {
        key: shared._finite(metrics.get(key), "finite metric " + key)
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
        raise shared.QRSACSmokeAuditError("negative quantile diagnostics")
    _same(metrics.get("actor_update_applied"), False, "last non-due actor update")
    _same(metrics.get("actor_update_rolled_back"), False, "last non-due actor rollback")
    shared._audit_frozen_actor_step_kl(metrics.get("step_kl"))
    algorithm = _audit_algorithm(config, _profile_for_identity(expectations.identity_sha256))
    for key, wanted in algorithm.items():
        _same(payload["learner"]["config"].get(key), wanted, "unchanged learner algorithm " + key)
    tensors: dict[str, Any] = {}
    for key in (
        "actor",
        "actor_optimizer",
        "critic",
        "critic_optimizer",
        "target_critic",
        "log_alpha",
        "alpha_optimizer",
    ):
        tensors[key] = shared._tensor_tree_audit(payload["learner"].get(key), "finite " + key)
        baseline = src["learner"] if initial_learner is None else initial_learner
        if state_digest(payload["learner"].get(key)) == state_digest(baseline.get(key)):
            raise shared.QRSACSmokeAuditError("continued learned state did not change: " + key)
    _same(payload["n_step_accumulator"].get("pending"), [], "final clean n-step tail")
    if state_digest(payload["distributed_runtime"]["learner_gpu_generator_state"]) == state_digest(
        src["distributed_runtime"]["learner_gpu_generator_state"]
    ):
        raise shared.QRSACSmokeAuditError("continued GPU update RNG did not advance")
    if state_digest(payload["replay"].get("rng_state")) == state_digest(
        src["replay"].get("rng_state")
    ):
        raise shared.QRSACSmokeAuditError("continued replay sampling RNG did not advance")
    if budget == 250000:
        if long_dose_replay_audit is None:
            raise shared.QRSACSmokeAuditError(
                "long dose lacks full authenticated ring replay proof"
            )
        replay = dict(long_dose_replay_audit)
    else:
        if long_dose_replay_audit is not None:
            raise shared.QRSACSmokeAuditError("legacy dose cannot substitute a long replay proof")
        replay = shared._audit_replay_rows(
            source_replay=src["replay"],
            final_replay=payload["replay"],
            steps=steps,
            gamma=config.algorithm.gamma,
            replay_action_semantics="requested_command_v2",
        )
        replay["retained_source_state"] = shared._audit_retained_replay(
            source_replay=src["replay"],
            final_replay=payload["replay"],
            new_steps=budget,
        )
        replay["independent_rich_inputs"] = independent._audit_independent_rich_input_replay(
            source_replay=src["replay"],
            final_replay=payload["replay"],
            steps=steps,
            gamma=config.algorithm.gamma,
        )
        replay["protected_complete_fifo"] = independent._audit_independent_protected_replay(
            source_payload=src,
            final_payload=payload,
            steps=steps,
            episode_boundary_audit=boundaries,
        )
    adam_proof: dict[str, Any] = {}
    if initial_learner is not None:
        accepted = shared._integer(
            actor_audit.get("accepted_updates"), "accepted online actor updates"
        )
        adam_proof = {
            "scope": "current_service_initial_actual_adam_plus_accepted_online_updates",
            "offline_updates_counted_as_online": False,
            "rolled_back_attempts_do_not_advance_adam": True,
            "parameter_steps": _audit_adam_step_delta(
                initial_learner["actor_optimizer"],
                payload["learner"]["actor_optimizer"],
                parameter_state=shared._mapping(initial_learner["actor"], "initial online actor"),
                expected_delta=accepted,
                label="actor_optimizer",
            ),
        }
    _same(ready.get("gpu"), summary.get("gpu"), "GPU declaration unchanged")
    return {
        "collector": collector_audit,
        "actor_attempts": actor_audit,
        "finite_metrics": finite,
        "finite_trees": tensors,
        "algorithm": algorithm,
        "gpu": shared._audit_gpu(shared._mapping(ready.get("gpu"), "GPU")),
        "replay": replay,
        **({"actor_optimizer_step_accounting": adam_proof} if initial_learner is not None else {}),
    }


def _custody(
    *,
    root: Path,
    token: admission.AdmittedSuccessorContinuation,
    expected: SuccessorCustodyExpectations,
    checkpoint: DistributedResumeState,
    transitions: Sequence[TransitionRecord],
    actors: Sequence[ActorSnapshotMetadata],
    runtime_path: Path,
    fresh_gate_observed_ns: int,
) -> dict[str, Any]:
    if type(expected) is not SuccessorCustodyExpectations:
        raise shared.QRSACSmokeAuditError("new continuation custody expectations required")
    expected.__post_init__()
    start_updates = shared._integer(expected.initial_training_updates, "source updates")
    _same(expected.admission_sha256, token.sha256, "custody bounded grant")
    content = admission.validate_admitted_token(token)
    budget = admission.transition_budget_for_content(content)
    _same(expected.final_transition_id - expected.initial_transition_id, budget,
          "custody admitted dose")
    shared._same(
        root,
        token.collector_boundary.target_grouped_custody_root,
        "exact admitted fresh custody root",
    )
    context = grouped._context(root, expected.identity_sha256)
    if content["schema_version"] == 4:
        _same(context.header.get("max_bytes"), admission.grouped_custody_limit_for_content(content),
              "physical grouped header matches admitted long-dose storage bound")
    actual_provenance = dict(context.header["provenance"])
    expected_provenance = token.collector_boundary.provenance()
    for name in (
        "target_collector_root",
        "target_collector_rng_root",
        "target_grouped_custody_root",
    ):
        shared._same(
            _record_path(actual_provenance.pop(name)),
            _record_path(expected_provenance.pop(name)),
            "canonical continued path " + name,
        )
    _same(actual_provenance, expected_provenance, "honest non-legacy continuation provenance")
    for key, wanted in {
        "initial_sample_counter": expected.initial_sample_counter,
        "initial_transition_id": expected.initial_transition_id,
        "initial_transition_sha256": expected.initial_transition_sha256,
    }.items():
        _same(context.header.get(key), wanted, "continued physical initial " + key)
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        expected.initial_generator_state_sha256,
        "physical actual source RNG",
    )
    metadata: dict[int, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    if not 1 <= len(actors) <= max(5001, budget // 20 + 1):
        raise shared.QRSACSmokeAuditError("actual actor history is not bounded/nonempty")
    for actor in actors:
        if type(actor) is not ActorSnapshotMetadata:
            raise shared.QRSACSmokeAuditError("exact published actor metadata required")
        raw = logical._actor(actor.to_payload(), expected.identity_sha256)
        logical._actor_order(previous, raw)
        if (
            actor.actor_revision in metadata
            or actor.actor_revision > checkpoint.actor_revision
            or actor.source_transition_id > expected.final_transition_id
            or actor.source_training_updates > start_updates + budget
            or (
                actor.source_transition_id <= expected.initial_transition_id
                and actor.source_training_updates > start_updates
            )
        ):
            raise shared.QRSACSmokeAuditError("future/duplicate continued actor publication")
        metadata[actor.actor_revision], previous = raw, raw
    _same(
        actors[0].actor_revision,
        token.collector_boundary.first_actor_revision,
        "fresh FULL actor publication",
    )
    _same(actors[0].source_transition_id, expected.initial_transition_id, "initial actor source")
    _same(actors[0].source_training_updates, start_updates, "initial actor updates")
    rows = iter(transitions)
    used: set[int] = set()

    def sample(sample_record: dict[str, Any]) -> None:
        revision = sample_record["applied_actor"]["actor_revision"]
        _same(sample_record["applied_actor"], metadata.get(revision), "sample/actual publication")
        _same(len(sample_record["observation"]), 106, "sample106")
        if (
            shared._integer(sample_record["sample_monotonic_ns"], "actual sampled clock", minimum=1)
            < fresh_gate_observed_ns
        ):
            raise shared.QRSACSmokeAuditError(
                "sample occurred before current post-reset physical gate"
            )
        used.add(revision)

    def link(_link: dict[str, Any], transition: TransitionRecord) -> None:
        external = next(rows, None)
        if type(external) is not TransitionRecord:
            raise shared.QRSACSmokeAuditError("custody has extra/missing authenticated link")
        external.verify_content_hash()
        _same(external.to_payload(), transition.to_payload(), "custody/actual raw WAL")
        _same(external.collector_session_id, expected.run_id, "custody run")

    core = _checkpoint(checkpoint, expected)
    final = grouped._verify(context, sample, link)  # Independent linear physical/RNG verifier.
    if next(rows, None) is not None:
        raise shared.QRSACSmokeAuditError("not every raw row was linked")
    for key, wanted in {
        "final_sha256": expected.custody_final_sha256,
        "physical_final_sha256": expected.custody_physical_final_sha256,
        "storage_sha256": expected.custody_storage_sha256,
        "sample_counter": expected.final_sample_counter,
        "transition_id": expected.final_transition_id,
        "transition_sha256": checkpoint.transition_sha256,
        "link_count": budget,
    }.items():
        _same(final.get(key), wanted, "continued final custody " + key)
    _same(
        hashlib.sha256(final["generator_state"]).hexdigest(),
        expected.final_generator_state_sha256,
        "actual final draw state",
    )
    grouped._runtime_summary(runtime_path, expected, final)
    _same(_checkpoint(checkpoint, expected), core, "full core unchanged through custody")
    return {key: value for key, value in final.items() if key != "generator_state"} | {
        "used_actor_revisions": sorted(used),
        "source_actual_sample_counter": expected.initial_sample_counter,
        "source_actual_state_sha256": expected.initial_generator_state_sha256,
        "legacy_bootstrap_only": False,
        "all_raw_transitions_linked": True,
        "unused_future_reservations_counted_as_actual": False,
    }


def _full_gates(
    *,
    config: ProjectConfig,
    config_path: Path,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    source: DistributedResumeState,
    final: DistributedResumeState,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    checkpoint_root: Path,
    pins: dict[Path, str],
    expectations: SuccessorAuditExpectations | None = None,
    initial_preparation_lineage: Mapping[str, Any] | None = None,
    initial_learner: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    gate_steps = _dose_gates(expectations)
    budget = gate_steps[-1]
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": source.environment_steps,
        "start_training_updates": source.training_updates,
        "configured_relative_steps": [],
        "additional_relative_steps": list(gate_steps),
        "effective_relative_steps": list(gate_steps),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    _same(list(config.checkpoint.evaluation_gate_relative_steps), [], "config gates unchanged")
    for record in (ready, summary):
        _same(record.get("evaluation_gate_schedule"), schedule, "continued actual gate schedule")
    gates = summary.get("evaluation_gates")
    if type(gates) is not list or len(gates) != len(gate_steps) or len(steps) != budget:
        raise shared.QRSACSmokeAuditError("all admitted full gates and exact dose rows required")
    proof: list[dict[str, Any]] = []
    source_guard = source.payload["learner"]["policy_guard"]
    for relative, raw in zip(gate_steps, gates, strict=True):
        gate = shared._mapping(raw, "full continued gate")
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
            "gate exact fields",
        )
        env, updates = source.environment_steps + relative, source.training_updates + relative
        for key, wanted in {
            "relative_environment_steps": relative,
            "environment_steps": env,
            "training_updates": updates,
        }.items():
            _same(gate.get(key), wanted, "full continued gate " + key)
        path = _path(gate["path"])
        shared._same(path.parent, checkpoint_root, "owned continued gate root")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "continued gate filename",
        )
        _same(path.stat().st_size, gate["bytes"], "actual full gate bytes")
        _pin(path, gate["sha256"], pins)
        loaded = _loaded(
            path,
            pins[path],
            config=config,
            config_path=config_path,
            bundle=bundle,
            bundle_path=bundle_path,
            evaluation=True,
            expectations=expectations,
        )
        for actual, gate_expected in (
            (loaded.environment_steps, env),
            (loaded.training_updates, updates),
            (loaded.transition_sha256, steps[relative - 1].content_sha256),
            (loaded.prior_service_generation, source.prior_service_generation + 1),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot"),
        ):
            _same(actual, gate_expected, "strict full continued gate")
        payload = loaded.payload
        expected_ledger = (
            source.payload.get("lineage", {}).get("offline_actor_preparation")
            if initial_preparation_lineage is None
            else dict(initial_preparation_lineage)
        )
        _same(
            payload.get("lineage", {}).get("offline_actor_preparation"),
            expected_ledger,
            "each gate retains exact offline preparation ledger",
        )
        _same(payload.get("kind"), "distributed_evaluation_gate", "nonresumable full gate")
        _same(payload["distributed_runtime"].get("resume_eligible"), False, "no gate resume")
        for name in (
            "actor",
            "actor_optimizer",
            "critic",
            "critic_optimizer",
            "target_critic",
            "log_alpha",
            "alpha_optimizer",
        ):
            shared._tensor_tree_audit(payload["learner"].get(name), "finite full gate " + name)
        for name in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            _same(
                state_digest(payload["learner"]["policy_guard"].get(name)),
                state_digest(source_guard.get(name)),
                "same completed guard in each gate",
            )
        diagnostic = PolicyGuardDiagnostics.from_state_dict(
            payload["distributed_runtime"]["policy_guard_diagnostics"]
        )
        attempts = shared._audit_exploration_guard_counters(
            learner=diagnostic.to_snapshot_fields(),
            source=source.policy_guard_diagnostics,
            scheduled_attempts=relative // 4,
            new_steps=relative,
            maximum_step_kl=0.001,
        )
        if relative == budget:
            for name in ("learner", "counters"):
                _same(
                    state_digest(payload.get(name)),
                    state_digest(final.payload.get(name)),
                    "end gate exact final " + name,
                )
            _same(
                state_digest(payload["distributed_runtime"]["learner_gpu_generator_state"]),
                state_digest(final.payload["distributed_runtime"]["learner_gpu_generator_state"]),
                "end gate exact final update RNG",
            )
        optimizer_proof = (
            None
            if initial_learner is None
            else _audit_adam_step_delta(
                initial_learner["actor_optimizer"],
                payload["learner"]["actor_optimizer"],
                parameter_state=shared._mapping(initial_learner["actor"], "initial online actor"),
                expected_delta=shared._integer(
                    attempts.get("accepted_updates"), "accepted gate updates"
                ),
                label="actor_optimizer",
            )
        )
        proof.append(
            {
                **gate,
                "actor_attempts": attempts,
                "resume_eligible": False,
                **(
                    {"actual_actor_adam_parameter_steps": optimizer_proof}
                    if initial_learner is not None
                    else {}
                ),
            }
        )
    return {
        "relative_steps": list(gate_steps),
        "gates": proof,
        "pending_gate_tail_not_misrepresented_as_clean_final": True,
    }


def _source_closure(content: Mapping[str, Any], pins: dict[Path, str]) -> dict[str, str]:
    closure = shared._mapping(content.get("runtime_source_sha256"), "successor runtime closure")
    _same(set(closure), set(admission.required_runtime_paths()), "exact complete current closure")
    if AUDIT_MODULE_RELATIVE not in closure or AUDIT_TOOL_RELATIVE not in closure:
        raise shared.QRSACSmokeAuditError("successor closure omits its executable whole-auditor")
    runtime_root = Path(__file__).resolve().parents[2]
    for name, digest in closure.items():
        _pin(target._root() / name, digest, pins)
        _pin(runtime_root / name, digest, pins)
    return dict(closure)


def _terminal_manifest(
    manifest: Mapping[str, Any],
    content: Mapping[str, Any],
    admission_sha256: str,
    collector_root: Path,
    learner_root: Path,
) -> None:
    profile = admission.profile_for_content(dict(content))
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_grouped_successor_bounded_launch_v1",
        "status": "completed_pending_independent_continuation_audit",
        "admission_kind": admission.KIND,
        "admission_sha256": admission_sha256,
        "target": content["target"],
        "source_checkpoint_sha256": content["source"]["checkpoint_sha256"],
        "original_parent_sha256": profile.parent_sha256,
        "new_transitions": admission.transition_budget_for_content(content),
        "promotion_authorized": False,
        "historical_failed_run_relabelled": False,
        "browser_opened": False,
        "error": None,
        "drivers_stopped": True,
        "helpers_stopped": True,
    }.items():
        _same(manifest.get(key), wanted, "genuine completed successor supervisor " + key)
    if content["schema_version"] == 4:
        _same(manifest.get("post_neutral_persistence_timeout_s"), 6000.0,
              "explicit long-dose neutral-only persistence allowance")
    if admission.source_evidence_schema_version(content) in {2, 3}:
        _same(manifest.get("source_profile"), profile.case_id, "supervised source profile")
        _same(
            manifest.get("initial_preparation"),
            admission.initial_preparation_for_content(dict(content)),
            "supervised separate initial preparation",
        )
    shared._same(
        collector_root, _record_path(content["target"]["collector_root"]), "collector scope"
    )
    shared._same(learner_root, _record_path(content["target"]["learner_root"]), "learner scope")
    if manifest.get("cleanup_error") is not None or manifest.get("helper_cleanup_errors"):
        raise shared.QRSACSmokeAuditError("successor supervisor cleanup is not proven clean")


def _neutral_shutdown(
    root: Path,
    collector: Mapping[str, Any],
    summary: Mapping[str, Any],
    events: Path,
    content: Mapping[str, Any],
    admission_sha256: str,
    pins: dict[Path, str],
) -> dict[str, Any]:
    from tools.launch_grouped_incident_continuation import verify_completed_learner_drain

    ack_path, post_path = (
        root / "pre-teardown-neutral-acknowledgment.json",
        root / "post-close-neutral-diagnostics.json",
    )
    proof_path, safety_path = (
        root / "immediate-neutral-proof.json",
        root / "windows-runtime-safety.json",
    )
    for path in (ack_path, post_path, proof_path, safety_path):
        _pin(path, shared.file_sha256(path), pins)
    ack, post, proof, safety = (
        _json(path) for path in (ack_path, post_path, proof_path, safety_path)
    )
    recomputed = verify_completed_learner_drain(
        summary,
        ack,
        post,
        target=content["target"],
        grant_sha256=admission_sha256,
        continuation=content,
    )
    closed = recomputed["environment_closed_monotonic_ns"]
    _same(collector["summary"].get("environment_closed_monotonic_ns"), closed, "actual close")
    _same(collector.get("immediate_neutral_proof"), proof, "actual first-eight proof")
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_immediate_neutral_observation_v1",
        "ok": True,
        "frames": 8,
        "environment_closed_monotonic_ns": closed,
        "diagnostics_sha256": pins[post_path],
        "first_sequence": recomputed["post_close_first_sequence"],
        "last_sequence": recomputed["post_close_last_sequence"],
        "max_abs_steer": 0.0,
        "max_gas": 0.0,
        "max_brake": 0.0,
    }.items():
        _same(proof.get(key), wanted, "independent actual neutral proof " + key)
    for frame in post["frames"]:
        for name in ("input_steer", "input_gas", "input_brake"):
            _same(frame[name], 0.0, "whole-audit exact post-close zero")
    published = shared._integer(proof.get("published_monotonic_ns"), "proof published")
    if not post["observer_started_monotonic_ns"] <= published <= closed + 3_000_000_000:
        raise shared.QRSACSmokeAuditError("actual post-close proof publication is delayed")
    with events.open("rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 65536))
        end = shared._mapping(json.loads(handle.read().splitlines()[-1]), "actual run_end")
    _same(end.get("event"), "run_end", "terminal persistence event")
    metrics = shared._mapping(end.get("metrics"), "run_end metrics")
    for key, wanted in {
        "environment_closed_monotonic_ns": closed,
        "environment_closed_before_transport_stop": True,
        "transport_stopped": True,
        "transport_stop_timeout_s": 600.0,
    }.items():
        _same(metrics.get(key), wanted, "neutral-before-drain " + key)
    if not published <= shared._integer(end.get("monotonic_ns"), "run_end clock"):
        raise shared.QRSACSmokeAuditError("proof was not before final persistence drain")
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), wanted, "actual keep-awake " + key)
    shared._integer(safety.get("previous_execution_state"), "keep-awake accepted", minimum=1)
    shared._integer(safety.get("owner_thread_id"), "keep-awake owner", minimum=1)
    _same(safety["unattended_preflight"].get("ok"), True, "unattended preflight")
    return {
        "keep_awake_cleared": True,
        "pre_device_ack_replayed": True,
        "postclose_first8_unfiltered": True,
        "proof_before_persistence_drain": True,
        "recomputed": recomputed,
        "quantized_receive_ties_require_producer_progress": True,
    }


def _historical_audit_token(
    content: Mapping[str, Any], expected_sha256: str,
) -> admission.HistoricalSuccessorAuditToken:
    """Read-only, domain-separated historical evidence; never current launch authority."""
    encoded = canonical_json_bytes(dict(content))
    return admission.make_historical_successor_audit_token(encoded, expected_sha256)


def _read_safety_stop_prefix_events(
    path: Path,
    *,
    expectations: SafetyStopPrefixAuditExpectations,
    requested_budget: int,
    declaration: Mapping[str, Any],
) -> tuple[list[shared.StepEvidence], dict[str, Any]]:
    """Decode the real failed event stream while keeping its requested25k budget truthful."""
    if type(requested_budget) is not int or requested_budget != 25000:
        raise shared.QRSACSmokeAuditError("historical run must retain its requested25k budget")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise shared.QRSACSmokeAuditError(f"could not read safety-stop events: {exc}") from exc
    if not raw or not raw.endswith(b"\n"):
        raise shared.QRSACSmokeAuditError("safety-stop events are empty or unterminated")
    events: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(), start=1):
        try:
            event = shared._mapping(
                json.loads(line, parse_constant=shared._reject_json_constant),
                f"safety-stop event {number}",
            )
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise shared.QRSACSmokeAuditError(
                f"safety-stop event {number} is invalid JSON: {exc}"
            ) from exc
        _same(event.get("schema_version"), 1, "safety-stop event schema")
        events.append(event)
    starts = [event for event in events if event.get("event") == "run_start"]
    failures = [event for event in events if event.get("event") == "run_failure"]
    ends = [event for event in events if event.get("event") == "run_end"]
    for rows, label in ((starts, "run_start"), (failures, "run_failure"), (ends, "run_end")):
        _same(len(rows), 1, "exact safety-stop " + label)
    start = shared._mapping(starts[0].get("metrics"), "safety-stop run_start")
    for key, wanted in {
        "training_source": "continued_pure_rl_policy",
        "manual_or_demonstration_data": False,
        "collection_mode": "bounded",
        "run_environment_step_budget": requested_budget,
        "first_transition_id": expectations.starting_environment_steps + 1,
        "starting_environment_steps": expectations.starting_environment_steps,
        "starting_training_updates": expectations.starting_training_updates,
        "chain_anchor_sha256": expectations.chain_anchor_sha256,
        "replay_action_semantics": "requested_command_v2",
        "grouped_successor_continuation": dict(declaration),
    }.items():
        _same(start.get(key), wanted, "safety-stop run_start " + key)
    step_events = [event for event in events if event.get("event") == "environment_step"]
    _same(len(step_events), expectations.new_steps, "accepted safety-stop prefix rows")
    steps: list[shared.StepEvidence] = []
    previous = expectations.chain_anchor_sha256
    for offset, event in enumerate(step_events, start=1):
        transition_id = expectations.starting_environment_steps + offset
        _same(event.get("step"), transition_id, "safety-stop event transition order")
        metrics = shared._mapping(event.get("metrics"), "safety-stop step metrics")
        for key, wanted in {
            "environment_step": transition_id,
            "transition_accepted": True,
            "replay_action_semantics": "requested_command_v2",
        }.items():
            _same(metrics.get(key), wanted, "safety-stop step " + key)
        episode = shared._integer(metrics.get("episode"), "safety-stop episode", minimum=1)
        requested = shared._vector3(metrics.get("requested_action"), "requested command")
        replay = shared._vector3(metrics.get("replay_action"), "replay requested command")
        executed = shared._vector3(metrics.get("executed_action"), "executed command")
        _same(replay, requested, "requested-command replay semantics")
        rich = shared._mapping(metrics.get("rich_input"), "safety-stop rich input")
        _same(set(rich), {"input_steer", "input_gas", "input_brake"},
              "safety-stop rich input fields")
        rich_input = tuple(
            shared._finite(rich[name], "safety-stop rich input " + name)
            for name in ("input_steer", "input_gas", "input_brake")
        )
        reward = shared._finite(metrics.get("step_reward"), "safety-stop reward")
        raw_components = shared._mapping(
            metrics.get("step_reward_components"), "safety-stop reward components"
        )
        components = {
            name: shared._finite(value, "safety-stop reward component " + name)
            for name, value in raw_components.items()
        }
        shared._approx(sum(components.values()), reward, "safety-stop reward sum")
        chain = shared._mapping(metrics.get("transition"), "safety-stop transition chain")
        _same(chain.get("transition_id"), transition_id, "safety-stop chain id")
        predecessor = shared._sha256_text(chain.get("previous_sha256"), "prefix predecessor")
        content_sha = shared._sha256_text(chain.get("content_sha256"), "prefix content")
        _same(predecessor, previous, "safety-stop chain continuity")
        previous = content_sha
        terminated = shared._boolean(metrics.get("terminated"), "prefix terminated")
        truncated = shared._boolean(metrics.get("truncated"), "prefix truncated")
        if terminated and truncated:
            raise shared.QRSACSmokeAuditError("prefix transition is both terminal modes")
        reason = metrics.get("reason")
        if reason is not None and (type(reason) is not str or not reason):
            raise shared.QRSACSmokeAuditError("prefix terminal reason is invalid")
        if (terminated or truncated) != (reason is not None):
            raise shared.QRSACSmokeAuditError("prefix terminal reason/flags differ")
        steps.append(shared.StepEvidence(
            transition_id=transition_id,
            episode=episode,
            reward=reward,
            reward_components=components,
            replay_action=replay,
            executed_action=executed,
            terminated=terminated,
            truncated=truncated,
            reason=reason,
            previous_sha256=predecessor,
            content_sha256=content_sha,
            requested_action=requested,
            rich_input=cast(tuple[float, float, float], rich_input),
        ))
    failure = shared._mapping(failures[0].get("metrics"), "safety-stop failure")
    end = shared._mapping(ends[0].get("metrics"), "safety-stop run_end")
    message = failure.get("failure_message")
    if type(message) is not str or not message:
        raise shared.QRSACSmokeAuditError("safety-stop failure message is missing")
    for metrics, label in ((failure, "failure"), (end, "run_end")):
        _same(metrics.get("failure_type"), "UnsafeInputError", label + " failure type")
        _same(metrics.get("failure_message"), message, label + " failure message")
        _same(metrics.get("grouped_successor_continuation"), dict(declaration),
              label + " declaration")
    for key, wanted in {
        "stopped_reason": "error:UnsafeInputError",
        "interrupted": False,
        "starting_environment_steps": expectations.starting_environment_steps,
        "run_environment_steps": expectations.new_steps,
        "attempted_environment_steps": expectations.new_steps,
        "environment_steps": expectations.ending_environment_steps,
        "last_transition_id": expectations.ending_environment_steps,
        "last_transition_sha256": previous,
        "manual_or_demonstration_data": False,
    }.items():
        _same(end.get(key), wanted, "safety-stop run_end " + key)
    _same(failures[0].get("step"), expectations.ending_environment_steps,
          "safety-stop failure boundary")
    _same(ends[0].get("step"), expectations.ending_environment_steps,
          "safety-stop run_end boundary")
    return steps, {
        "event_count": len(events),
        "environment_steps": len(steps),
        "last_transition_sha256": previous,
        "collector_failure_type": "UnsafeInputError",
        "collector_failure_message": message,
        "stopped_reason": "error:UnsafeInputError",
        "completed_window": False,
        "bounded_transition_audit": start.get("bounded_transition_audit"),
        "bounded_transition_audit_metadata": start.get(
            "bounded_transition_audit_metadata"
        ),
    }


def _prefix_record_coupling(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    *,
    source: DistributedResumeState,
    final: DistributedResumeState,
    config: ProjectConfig,
) -> dict[str, Any]:
    count = len(steps)
    if not count or len(records) != count:
        raise shared.QRSACSmokeAuditError("prefix WAL/event lengths differ")
    finishes: list[int] = []
    for record, step in zip(records, steps, strict=True):
        for actual, wanted in (
            (record.schema_version, 2), (record.transition_id, step.transition_id),
            (record.content_sha256, step.content_sha256),
            (record.previous_transition_sha256, step.previous_sha256),
            (record.collector.episodes_started, step.episode),
            (record.replay_action, step.replay_action), (record.reward, step.reward),
            (record.reward_components, step.reward_components),
            (record.terminated, step.terminated), (record.truncated, step.truncated),
            (record.terminal_reason, step.reason),
        ):
            _same(actual, wanted, "authenticated prefix body/event coupling")
        if len(record.observation) != 106 or len(record.next_observation) != 106:
            raise shared.QRSACSmokeAuditError("prefix body changed observation width")
        if record.episode_finish_time_ms is not None:
            finishes.append(record.episode_finish_time_ms)
    replay = shared._audit_replay_rows(
        source_replay=source.payload["replay"],
        final_replay=final.payload["replay"],
        steps=steps,
        gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay["retained_source_state"] = shared._audit_retained_replay(
        source_replay=source.payload["replay"],
        final_replay=final.payload["replay"],
        new_steps=count,
    )
    indices = shared._new_replay_indices(source.payload["replay"], count)
    expected_rows = list(shared._expected_n_step_rows(
        steps, gamma=config.algorithm.gamma, n_step=5
    ))
    data = shared._mapping(final.payload["replay"].get("data"), "prefix replay arrays")
    observations = np.asarray(data.get("observations"))
    next_observations = np.asarray(data.get("next_observations"))
    for offset, (physical, expected_row) in enumerate(
        zip(indices, expected_rows, strict=True)
    ):
        horizon = expected_row[3]
        if (
            observations.dtype != np.float32
            or next_observations.dtype != np.float32
            or not np.array_equal(
                observations[physical], np.asarray(records[offset].observation, np.float32)
            )
            or not np.array_equal(
                next_observations[physical],
                np.asarray(records[offset + horizon - 1].next_observation, np.float32),
            )
        ):
            raise shared.QRSACSmokeAuditError(
                "prefix replay observations differ from authenticated bodies"
            )
    return {
        "full_records": count,
        "required_schema_version": 2,
        "observation_dim": 106,
        "requested_action_schema2_authenticated": True,
        "nstep_body_observations_verified": True,
        "authoritative_episode_finish_times_ms": finishes,
        "replay": replay,
    }


def _prefix_learning_state(
    *,
    config: ProjectConfig,
    profile: admission.SourceProfile,
    source: DistributedResumeState,
    final: DistributedResumeState,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    boundaries: Mapping[str, Any],
) -> dict[str, Any]:
    count = len(steps)
    if not 1 <= count < 25000:
        raise shared.QRSACSmokeAuditError("invalid safety-stop learning prefix")
    for record in (ready, summary):
        for key, wanted in {
            "schema_version": 1,
            "run_id": profile.run_id,
            "lineage_id": profile.lineage_id,
            "service_generation": source.prior_service_generation + 1,
            "resume_checkpoint_sha256": source.source_sha256,
        }.items():
            _same(record.get(key), wanted, "prefix learner " + key)
    _same(ready.get("status"), "ready", "prefix learner readiness")
    _same(ready.get("next_transition_id"), source.environment_steps + 1,
          "prefix initial transition")
    _same(ready.get("continuation_identity_sha256"), profile.identity_sha256,
          "prefix learner identity")
    _same(ready.get("parent_checkpoint_sha256"), profile.parent_sha256,
          "prefix original parent")
    _same(summary.get("status"), "clean_stop", "prefix learner clean stop")
    _same(summary.get("error"), None, "prefix learner error")
    _same(ready.get("gpu"), summary.get("gpu"), "prefix GPU declaration unchanged")
    initial_watermark = shared._mapping(
        ready.get("initial_checkpoint"), "prefix initial full watermark"
    )
    for key, wanted in {
        "environment_steps": source.environment_steps,
        "training_updates": source.training_updates,
        "checkpointed_transition_sha256": source.transition_sha256,
    }.items():
        _same(initial_watermark.get(key), wanted, "prefix initial full watermark " + key)
    _same(final.environment_steps, source.environment_steps + count, "prefix final env")
    _same(final.training_updates, source.training_updates + count, "prefix final updates")
    _same(final.prior_service_generation, source.prior_service_generation + 1,
          "prefix service generation")
    if final.clean_stop_reason in {"", "max_environment_steps", "evaluation_gate_snapshot"}:
        raise shared.QRSACSmokeAuditError("partial checkpoint has a completed/gate stop reason")
    learner = shared._mapping(summary.get("learner"), "prefix learner counters")
    for key, wanted in {
        "environment_steps": final.environment_steps,
        "training_updates": final.training_updates,
        "replay_total_inserted": final.environment_steps,
        "checkpointed_transition_id": final.environment_steps,
        "checkpointed_transition_sha256": final.transition_sha256,
    }.items():
        _same(learner.get(key), wanted, "prefix final learner " + key)
    for key, wanted in final.policy_guard_diagnostics.to_snapshot_fields().items():
        _same(learner.get(key), wanted, "prefix guard counter " + key)
    transport = shared._mapping(summary.get("transport"), "prefix learner transport")
    for key, wanted in {
        "accepted_through": final.environment_steps,
        "checkpointed_through": final.environment_steps,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": count,
        "clean_stops": 1,
    }.items():
        _same(transport.get(key), wanted, "prefix transport " + key)
    _same(summary["stop_checkpoint"].get("resume_eligible"), True,
          "internal FULL serialization eligibility")
    src_learner, dst_learner = source.payload["learner"], final.payload["learner"]
    src_guard = shared._mapping(src_learner.get("policy_guard"), "source guard")
    dst_guard = shared._mapping(dst_learner.get("policy_guard"), "final guard")
    for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        _same(state_digest(dst_guard.get(key)), state_digest(src_guard.get(key)),
              "inherited prefix guard " + key)
    assert config.policy_guard is not None
    attempts = shared._actor_updates_in_window(
        starting_updates=source.training_updates,
        ending_updates=final.training_updates,
        freeze_boundary=shared._integer(src_guard.get("unfreeze_update"), "unfreeze update"),
        interval=config.policy_guard.actor_update_interval,
    )
    actor_audit = shared._audit_exploration_guard_counters(
        learner=learner,
        source=source.policy_guard_diagnostics,
        scheduled_attempts=attempts,
        new_steps=count,
        maximum_step_kl=0.001,
    )
    accepted = shared._integer(actor_audit.get("accepted_updates"), "accepted actor updates")
    last_step = shared._mapping(summary.get("latest_step"), "prefix last learner step")
    for key, wanted in {
        "transition_id": final.environment_steps,
        "training_updates": final.training_updates,
        "updates_performed": 1,
    }.items():
        _same(last_step.get(key), wanted, "prefix last learner step " + key)
    metrics = shared._mapping(last_step.get("last_metrics"), "prefix last metrics")
    finite_metrics = {
        key: shared._finite(metrics.get(key), "finite prefix metric " + key)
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
    if any(
        finite_metrics[key] < 0
        for key in ("critic_loss", "quantile_spread", "critic_disagreement")
    ):
        raise shared.QRSACSmokeAuditError("negative prefix quantile diagnostics")
    adam = _audit_adam_step_delta(
        src_learner["actor_optimizer"],
        dst_learner["actor_optimizer"],
        parameter_state=shared._mapping(src_learner["actor"], "source actual actor"),
        expected_delta=accepted,
        label="actor_optimizer",
    )
    algorithm = _audit_algorithm(config, profile)
    for key, wanted in algorithm.items():
        _same(dst_learner["config"].get(key), wanted, "prefix algorithm " + key)
    finite = {
        key: shared._tensor_tree_audit(dst_learner.get(key), "finite prefix " + key)
        for key in (
            "actor", "actor_optimizer", "critic", "critic_optimizer", "target_critic",
            "log_alpha", "alpha_optimizer",
        )
    }
    for key in ("critic", "critic_optimizer", "target_critic"):
        if state_digest(dst_learner.get(key)) == state_digest(src_learner.get(key)):
            raise shared.QRSACSmokeAuditError(
                "prefix learned state did not change: " + key
            )
    # This profile freezes alpha with the actor and rolls both actor and Adam
    # back on rejected guarded steps.  A short generic prefix can therefore
    # contain critic updates but zero accepted actor updates.
    for key in ("actor", "actor_optimizer", "log_alpha", "alpha_optimizer"):
        changed = state_digest(dst_learner.get(key)) != state_digest(src_learner.get(key))
        if changed != (accepted > 0):
            raise shared.QRSACSmokeAuditError(
                "prefix guarded policy state change differs: " + key
            )
    _same(final.payload["n_step_accumulator"].get("pending"), [],
          "durable prefix clean n-step tail")
    _same(final.payload["replay"].get("total_inserted"), final.environment_steps,
          "prefix replay total")
    if state_digest(final.payload["distributed_runtime"]["learner_gpu_generator_state"]) == (
        state_digest(source.payload["distributed_runtime"]["learner_gpu_generator_state"])
    ):
        raise shared.QRSACSmokeAuditError("prefix learner GPU RNG did not advance")
    if state_digest(final.payload["replay"].get("rng_state")) == state_digest(
        source.payload["replay"].get("rng_state")
    ):
        raise shared.QRSACSmokeAuditError("prefix replay sampling RNG did not advance")
    replay = shared._audit_replay_rows(
        source_replay=source.payload["replay"], final_replay=final.payload["replay"],
        steps=steps, gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay["retained_source_state"] = shared._audit_retained_replay(
        source_replay=source.payload["replay"], final_replay=final.payload["replay"],
        new_steps=count,
    )
    replay["independent_rich_inputs"] = independent._audit_independent_rich_input_replay(
        source_replay=source.payload["replay"], final_replay=final.payload["replay"],
        steps=steps, gamma=config.algorithm.gamma,
    )
    replay["protected_complete_fifo"] = independent._audit_independent_protected_replay(
        source_payload=source.payload, final_payload=final.payload, steps=steps,
        episode_boundary_audit=boundaries,
    )
    return {
        "actor_attempts": actor_audit,
        "actor_optimizer_step_accounting": {
            "scope": "actual_source_adam_plus_accepted_prefix_updates",
            "offline_updates_counted_as_online": False,
            "parameter_steps": adam,
        },
        "finite_trees": finite,
        "finite_metrics": finite_metrics,
        "algorithm": algorithm,
        "gpu": shared._audit_gpu(shared._mapping(ready.get("gpu"), "prefix GPU")),
        "replay": replay,
        "full_state_preserved": True,
    }


def _prefix_grouped_custody(
    *,
    root: Path,
    token: admission.HistoricalSuccessorAuditToken,
    profile: admission.SourceProfile,
    source: DistributedResumeState,
    final: DistributedResumeState,
    transitions: Sequence[TransitionRecord],
    actors: Sequence[ActorSnapshotMetadata],
    fresh_gate_observed_ns: int,
) -> dict[str, Any]:
    count = len(transitions)
    context = grouped._context(root, profile.identity_sha256)
    _same(context.header["initial_sample_counter"], token.collector_boundary.actual_sample_counter,
          "prefix custody source cursor")
    _same(context.header["initial_transition_id"], source.environment_steps,
          "prefix custody source transition")
    _same(context.header["initial_transition_sha256"], source.transition_sha256,
          "prefix custody source chain")
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        token.collector_boundary.generator_state_sha256,
        "prefix custody actual source generator state",
    )
    provenance = dict(context.header["provenance"])
    expected_provenance = token.collector_boundary.provenance()
    for name in ("target_collector_root", "target_collector_rng_root",
                 "target_grouped_custody_root"):
        _same(str(_record_path(provenance.pop(name))),
              str(_record_path(expected_provenance.pop(name))),
              "prefix custody path " + name)
    _same(provenance, expected_provenance, "prefix custody provenance")
    metadata: dict[int, dict[str, Any]] = {}
    previous_actor: dict[str, Any] | None = None
    if not 1 <= len(actors) <= 5001:
        raise shared.QRSACSmokeAuditError(
            "prefix actor publication history is not bounded/nonempty"
        )
    for actor in actors:
        if type(actor) is not ActorSnapshotMetadata:
            raise shared.QRSACSmokeAuditError("exact prefix actor metadata required")
        raw = logical._actor(actor.to_payload(), profile.identity_sha256)
        logical._actor_order(previous_actor, raw)
        if (
            actor.actor_revision in metadata
            or actor.actor_revision > final.actor_revision
            or actor.source_transition_id > final.environment_steps
            or actor.source_training_updates > final.training_updates
            or (
                actor.source_transition_id <= source.environment_steps
                and actor.source_training_updates > source.training_updates
            )
        ):
            raise shared.QRSACSmokeAuditError("future/duplicate prefix actor publication")
        metadata[actor.actor_revision] = raw
        previous_actor = raw
    _same(actors[0].actor_revision, source.actor_revision + 1,
          "prefix first actor revision")
    _same(actors[0].actor_revision, token.collector_boundary.first_actor_revision,
          "prefix admitted first actor revision")
    _same(actors[0].source_transition_id, source.environment_steps,
          "prefix first actor source transition")
    _same(actors[0].source_training_updates, source.training_updates,
          "prefix first actor source updates")
    rows = iter(transitions)

    def sample(record: dict[str, Any]) -> None:
        _same(record["applied_actor"], metadata.get(record["applied_actor"]["actor_revision"]),
              "prefix sampled actor publication")
        if shared._integer(record["sample_monotonic_ns"], "prefix sample clock", minimum=1) < (
            fresh_gate_observed_ns
        ):
            raise shared.QRSACSmokeAuditError("prefix sample predates its historical fresh gate")

    def link(_record: dict[str, Any], transition: TransitionRecord) -> None:
        external = next(rows, None)
        if type(external) is not TransitionRecord:
            raise shared.QRSACSmokeAuditError("prefix custody has an extra link")
        _same(external.to_payload(), transition.to_payload(), "prefix custody/WAL transition")

    verified = grouped._verify(context, sample, link)
    if next(rows, None) is not None:
        raise shared.QRSACSmokeAuditError("prefix custody omitted authenticated WAL rows")
    unlinked = verified["sampled_unlinked_count"]
    if unlinked not in {0, 1}:
        raise shared.QRSACSmokeAuditError("prefix has more than one unlinked sample")
    for key, wanted in {
        "link_count": count,
        "sample_count": count + unlinked,
        "transition_id": final.environment_steps,
        "transition_sha256": final.transition_sha256,
        "sample_counter": context.header["initial_sample_counter"] + count + unlinked,
        "last_bound_sample_index": context.header["initial_sample_counter"] + count,
    }.items():
        _same(verified.get(key), wanted, "prefix final custody " + key)
    samples = iter(grouped.iter_verified_grouped_records(
        root, profile.identity_sha256, "samples"
    ))
    links = iter(grouped.iter_verified_grouped_records(root, profile.identity_sha256, "links"))
    last_sample_index: int | None = None
    for offset in range(1, count + unlinked + 1):
        sample_row = next(samples, None)
        if type(sample_row) is not dict:
            raise shared.QRSACSmokeAuditError("prefix sample stream ended early")
        wanted_index = context.header["initial_sample_counter"] + offset
        _same(sample_row["sample_index"], wanted_index, "contiguous prefix sample cursor")
        last_sample_index = wanted_index
        if offset <= count:
            link_row = next(links, None)
            if type(link_row) is not dict:
                raise shared.QRSACSmokeAuditError("prefix link stream ended early")
            _same(link_row["sample_index"], wanted_index,
                  "every non-tail sample linked exactly once")
    if next(samples, None) is not None or next(links, None) is not None:
        raise shared.QRSACSmokeAuditError("prefix grouped stream contains extra records")
    tail = None if unlinked == 0 else last_sample_index
    _same(tail, None if unlinked == 0 else verified["sample_counter"],
          "sole unlinked sample is the final actual cursor")
    _same(hashlib.sha256(verified["generator_state"]).hexdigest(),
          hashlib.sha256(base64.b64decode(
              verified["generator_state_b64"], validate=True
          )).hexdigest(), "prefix final generator state")
    return {key: value for key, value in verified.items() if key != "generator_state"} | {
        "source_actual_sample_counter": context.header["initial_sample_counter"],
        "unlinked_tail_sample_index": tail,
        "unlinked_samples_are_final_tail_only": True,
        "actual_cursor_not_rewound": True,
        "all_raw_transitions_linked": True,
        "unused_reservations_counted_as_actual": False,
    }


def _historical_safety_stop_shutdown(
    collector_root: Path,
    *,
    launch_manifest: Mapping[str, Any],
    collector_failure_message: str,
    pins: dict[Path, str],
) -> dict[str, Any]:
    ack_path = collector_root / "pre-teardown-neutral-acknowledgment.json"
    safety_path = collector_root / "windows-runtime-safety.json"
    for path in (ack_path, safety_path):
        _pin(path, shared.file_sha256(path), pins)
    ack, safety = _json(ack_path), _json(safety_path)
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_owned_neutral_shutdown_observation_v1",
        "ok": False,
        "error_type": "UnsafeInputError",
        "error": collector_failure_message,
        "focus_or_restart_performed": False,
        "nonneutral_actions_sent": False,
        "transitions_written": False,
        "historical_failed_observations_reinterpreted": False,
        "independent_first_eight_post_close_proof_still_required": True,
    }.items():
        _same(ack.get(key), wanted, "historical failed neutral " + key)
    for name in ("post-close-neutral-diagnostics.json", "immediate-neutral-proof.json"):
        path = collector_root / name
        if path.exists() or path.is_symlink():
            raise shared.QRSACSmokeAuditError(
                "historical safety-stop unexpectedly contains post-close proof: " + name
            )
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), wanted, "historical keep-awake " + key)
    for key in ("drivers_stopped", "helpers_stopped"):
        _same(launch_manifest.get(key), True, "historical supervisor " + key)
    return {
        "historical_post_close_artifact_present": False,
        "historical_post_close_neutral_verified": False,
        "fresh_neutral_used_as_historical_evidence": False,
        "keep_awake_cleared": True,
        "pre_teardown_acknowledgment_ok": False,
        "failure_type": "UnsafeInputError",
    }


def _current_runtime_closure(pins: dict[Path, str]) -> dict[str, str]:
    closure: dict[str, str] = {}
    for name in admission.required_runtime_paths():
        path = target._root() / name
        digest = shared.file_sha256(path)
        _pin(path, digest, pins)
        closure[name] = digest
    return closure


def audit_qrsac_grouped_successor_safety_stop_prefix_source(
    *,
    config_path: Path,
    bundle_path: Path,
    historical_admission_path: Path,
    expected_historical_admission_sha256: str,
    historical_launch_manifest_path: Path,
    expected_historical_launch_manifest_sha256: str,
    historical_runtime_archive_root: Path,
    collector_root: Path,
    learner_root: Path,
    expected_final_checkpoint_sha256: str,
    required_transition_schema_version: int = 2,
    required_recovery_evidence_schema_version: int = 2,
) -> dict[str, Any]:
    """Audit a genuine fatal-stop prefix as data, never as a completed run or authority."""
    _same(required_transition_schema_version, 2, "prefix transition schema")
    _same(required_recovery_evidence_schema_version, 2, "prefix recovery schema")
    (
        config_path,
        bundle_path,
        historical_admission_path,
        historical_launch_manifest_path,
        historical_runtime_archive_root,
        collector_root,
        learner_root,
    ) = tuple(path.expanduser().resolve() for path in (
        config_path, bundle_path, historical_admission_path,
        historical_launch_manifest_path, historical_runtime_archive_root,
        collector_root, learner_root,
    ))
    pins: dict[Path, str] = {}
    for path, digest in (
        (historical_admission_path, expected_historical_admission_sha256),
        (historical_launch_manifest_path, expected_historical_launch_manifest_sha256),
    ):
        _pin(path, digest, pins)
    content, producer_archive = admission.validate_historical_successor_admission_archive(
        admission_path=historical_admission_path,
        expected_admission_sha256=expected_historical_admission_sha256,
        launch_manifest_path=historical_launch_manifest_path,
        expected_launch_manifest_sha256=expected_historical_launch_manifest_sha256,
        archive_root=historical_runtime_archive_root,
    )
    _same(content.get("schema_version"), 2, "historical completed-source admission schema")
    profile = admission.profile_for_content(content)
    _same(profile.case_id, admission.INDEPENDENT_SOURCE_PROFILE,
          "safety-stop source registered independent lineage")
    _same(admission.initial_preparation_for_content(content), None,
          "historical run did not reapply offline preparation")
    _same(str(_record_path(content["target"]["collector_root"])), str(collector_root),
          "historical safety-stop collector root")
    _same(str(_record_path(content["target"]["learner_root"])), str(learner_root),
          "historical safety-stop learner root")
    _same(content["target"]["new_transitions"], 25000,
          "historical requested bounded window")
    _same(str(config_path), str(target._root() / profile.config_relative),
          "registered config path")
    _same(str(bundle_path), str(target._root() / profile.bundle_relative),
          "registered bundle path")
    _pin(config_path, profile.config_sha256, pins)
    _pin(bundle_path, profile.bundle_sha256, pins)
    for name, digest in producer_archive["runtime_source_sha256"].items():
        _pin(historical_runtime_archive_root / name, digest, pins)
    _pin(historical_runtime_archive_root / "historical-admission.json",
         expected_historical_admission_sha256, pins)
    _pin(historical_runtime_archive_root / "historical-launch-manifest.json",
         expected_historical_launch_manifest_sha256, pins)
    manifest = _json(historical_launch_manifest_path)
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_grouped_successor_bounded_launch_v1",
        "status": "failed_recovery_required",
        "admission_kind": admission.KIND,
        "admission_sha256": expected_historical_admission_sha256,
        "target": content["target"],
        "source_checkpoint_sha256": content["source"]["checkpoint_sha256"],
        "original_parent_sha256": profile.parent_sha256,
        "new_transitions": 25000,
        "promotion_authorized": False,
        "historical_failed_run_relabelled": False,
        "browser_opened": False,
        "drivers_stopped": True,
        "helpers_stopped": True,
        "source_profile": profile.case_id,
        "initial_preparation": None,
    }.items():
        _same(manifest.get(key), wanted, "historical failed supervisor " + key)
    launch_error = manifest.get("error")
    if type(launch_error) is not str or not launch_error:
        raise shared.QRSACSmokeAuditError("historical failed supervisor error is missing")
    if manifest.get("stop_checkpoint") is not None or manifest.get("terminal_evidence") is not None:
        raise shared.QRSACSmokeAuditError(
            "failed supervisor cannot synthesize completed terminal evidence"
        )
    config = load_config(config_path)
    _audit_algorithm(config, profile)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=profile.parent_sha256,
        expected_distributed_identity_sha256=profile.identity_sha256,
    )
    src = content["source"]
    source_path = _record_path(src["checkpoint_path"])
    _pin(source_path, src["checkpoint_sha256"], pins)
    source_expectations = SuccessorAuditExpectations(
        run_id=profile.run_id, lineage_id=profile.lineage_id,
        identity_sha256=profile.identity_sha256, parent_sha256=profile.parent_sha256,
        starting_environment_steps=src["transition_id"],
        starting_training_updates=src["training_updates"],
        chain_anchor_sha256=src["transition_sha256"],
    )
    source = _loaded(
        source_path, src["checkpoint_sha256"], config=config, bundle=bundle,
        bundle_path=bundle_path, config_path=config_path, expectations=source_expectations,
    )
    for actual, wanted in (
        (source.environment_steps, src["transition_id"]),
        (source.training_updates, src["training_updates"]),
        (source.prior_service_generation, src["service_generation"]),
        (source.actor_revision, src["actor_revision"]),
        (source.transition_sha256, src["transition_sha256"]),
        (source.core_state_sha256, src["core_sha256"]),
        (state_digest(source.payload["learner"]["actor"]), src["actor_sha256"]),
        (state_digest(source.payload["learner"]["actor_optimizer"]),
         src["actor_optimizer_sha256"]),
    ):
        _same(actual, wanted, "historical admission actual source FULL")
    component_names = (
        "learner", "replay", "protected_success_replay", "n_step_accumulator",
        "counters", "achievements", "lineage",
    )
    for name in component_names:
        _same(state_digest(source.payload[name]), src["full_component_sha256"][name],
              "historical source component " + name)
    _same(
        state_digest(source.payload["distributed_runtime"]["learner_gpu_generator_state"]),
        src["full_component_sha256"]["learner_gpu_generator_state"],
        "historical source GPU RNG",
    )
    ready_path, summary_path = learner_root / "ready.json", learner_root / "summary.json"
    for path in (ready_path, summary_path):
        _pin(path, shared.file_sha256(path), pins)
    ready, summary = _json(ready_path), _json(summary_path)
    declaration = admission.declaration_for_content(content, expected_historical_admission_sha256)
    for record in (ready, summary):
        _same(record.get("grouped_successor_continuation"), declaration,
              "historical learner declaration")
    learner_metrics = shared._mapping(summary.get("learner"), "partial learner metrics")
    final_env = shared._integer(learner_metrics.get("environment_steps"), "partial final env")
    final_updates = shared._integer(
        learner_metrics.get("training_updates"), "partial final updates"
    )
    count = final_env - source.environment_steps
    _same(final_updates - source.training_updates, count, "equal accepted env/update prefix")
    expectations = SafetyStopPrefixAuditExpectations(
        run_id=profile.run_id, lineage_id=profile.lineage_id,
        identity_sha256=profile.identity_sha256, parent_sha256=profile.parent_sha256,
        starting_environment_steps=source.environment_steps,
        starting_training_updates=source.training_updates,
        chain_anchor_sha256=source.transition_sha256, new_steps=count,
    )
    initial_mark = shared._mapping(ready.get("initial_checkpoint"), "prefix initial watermark")
    checkpoints = learner_root / "checkpoints"
    initial_path = _record_path(initial_mark.get("checkpoint_path", "")) if (
        initial_mark.get("checkpoint_path") is not None
    ) else checkpoints / str(initial_mark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoints or not initial_path.name.endswith("-resume-initial.pt"):
        raise shared.QRSACSmokeAuditError("prefix initial checkpoint is outside learner root")
    _pin(initial_path, initial_mark.get("checkpoint_sha256"), pins)
    initial = shared._mapping(
        _torch().load(initial_path, map_location="cpu", weights_only=False),
        "prefix initial FULL",
    )
    initial_proof = _initial_full_preservation(initial, source, preparation=None)
    stop = shared._mapping(summary.get("stop_checkpoint"), "partial final checkpoint")
    _same(stop.get("resume_eligible"), True, "partial internal FULL format")
    _same(stop.get("sha256"), expected_final_checkpoint_sha256, "expected partial FULL SHA")
    final_path_raw = stop.get("path")
    if type(final_path_raw) is not str:
        raise shared.QRSACSmokeAuditError("partial final checkpoint path is missing")
    final_path = _record_path(final_path_raw)
    if final_path.parent != checkpoints or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("partial final checkpoint is outside learner root")
    _pin(final_path, expected_final_checkpoint_sha256, pins)
    final = _loaded(
        final_path, expected_final_checkpoint_sha256, config=config, bundle=bundle,
        bundle_path=bundle_path, config_path=config_path, expectations=expectations,
    )
    _same(final.environment_steps, final_env, "strict partial final env")
    _same(final.training_updates, final_updates, "strict partial final updates")
    lineage_proof = _audit_resumed_lineage(
        source=source, initial=initial, final=final, profile=profile,
    )
    events_path = collector_root / "collector-metrics/events.jsonl"
    _pin(events_path, shared.file_sha256(events_path), pins)
    steps, event_audit = _read_safety_stop_prefix_events(
        events_path, expectations=expectations, requested_budget=25000,
        declaration=declaration,
    )
    _same(final.transition_sha256, event_audit["last_transition_sha256"],
          "partial checkpoint/event final chain")
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events_path, steps=steps,
        source_counters=source.payload["counters"],
        final_counters=final.payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    token = _historical_audit_token(content, expected_historical_admission_sha256)
    fresh_gate_path = collector_root / "runtime-fresh-race-gate.json"
    fresh_observed = previous._runtime_fresh_gate(
        fresh_gate_path, cast(Any, token), pins=pins
    )
    policy = GroupedSuccessorTransitionAuditPolicy(admitted=token)
    streams: list[tuple[TransitionRecord, ...]] = []
    retained: dict[str, Any] = {}
    for role, root, claims in (
        ("collector", collector_root / "spool", (
            event_audit["bounded_transition_audit"],
            event_audit["bounded_transition_audit_metadata"],
        )),
        ("learner", learner_root / "journal", (
            ready.get("bounded_transition_audit_metadata"),
            summary.get("bounded_transition_audit_metadata"),
        )),
    ):
        manifest_path = root / "transition-log-manifest.json"
        _pin(manifest_path, shared.file_sha256(manifest_path), pins)
        manifest_row = _json(manifest_path)
        hello = SessionHello.from_payload(manifest_row["hello"])
        _same(hello.role, role, "partial WAL role")
        policy.validate_hello(hello, source.transition_sha256)
        metadata_claims: list[Mapping[str, Any]] = []
        if role == "collector":
            _same(claims[0], policy.declaration(hello), "partial collector WAL declaration")
            metadata_claims.append(shared._mapping(claims[1], "collector audit metadata"))
        else:
            _same(ready.get("bounded_transition_audit"), policy.declaration(hello),
                  "partial learner readiness WAL declaration")
            _same(summary.get("bounded_transition_audit"), policy.declaration(hello),
                  "partial learner summary WAL declaration")
            metadata_claims.extend(
                shared._mapping(claim, "learner audit metadata") for claim in claims
            )
        digests: set[str] = set()
        for claim in metadata_claims:
            _same(set(claim), {"filename", "role", "sha256"}, "partial metadata claim")
            _same(claim.get("filename"), AUDIT_METADATA_FILENAME, "partial metadata filename")
            _same(claim.get("role"), role, "partial metadata role")
            digests.add(shared._sha256_text(claim.get("sha256"), "partial metadata digest"))
        if len(digests) != 1:
            raise shared.QRSACSmokeAuditError("partial WAL metadata changed")
        metadata_sha = digests.pop()
        checked = verify_grouped_successor_transition_audit(
            root,
            admitted=token,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final.transition_sha256,
            require_complete=False,
        )
        _same(len(checked.records), count, "authenticated partial WAL length")
        streams.append(checked.records)
        retained[role] = checked.report
        _pin(root / AUDIT_METADATA_FILENAME, metadata_sha, pins)
        for generation in checked.report["generations"]:
            _pin(root / generation["filename"], generation["sha256"], pins)
        shared._audit_empty_manifest(
            manifest_row, role=role, expectations=expectations,
            final_chain=final.transition_sha256,
        )
    _same([row.to_payload() for row in streams[0]],
          [row.to_payload() for row in streams[1]],
          "ordered authenticated partial WAL streams identical")
    authenticated = _prefix_record_coupling(
        streams[0], steps, source=source, final=final, config=config,
    )
    learning = _prefix_learning_state(
        config=config, profile=profile, source=source, final=final,
        ready=ready, summary=summary, steps=steps, boundaries=boundaries,
    )
    learning["lineage"] = lineage_proof
    actor_rows = summary.get("actor_publication_history")
    if type(actor_rows) is not list or not 1 <= len(actor_rows) <= 5001:
        raise shared.QRSACSmokeAuditError("partial actor publication history is invalid")
    actors = [ActorSnapshotMetadata.from_payload(row) for row in actor_rows]
    custody = _prefix_grouped_custody(
        root=collector_root / "collector-rng-grouped-v2", token=token,
        profile=profile, source=source, final=final, transitions=streams[0],
        actors=actors, fresh_gate_observed_ns=fresh_observed,
    )
    shutdown = _historical_safety_stop_shutdown(
        collector_root, launch_manifest=manifest,
        collector_failure_message=event_audit["collector_failure_message"], pins=pins,
    )
    marker_root = collector_root / "collector-rng"
    _same(sorted(path.name for path in marker_root.iterdir()),
          ["grouped-rng-v2-active.json"], "partial marker-only legacy root")
    marker = marker_root / "grouped-rng-v2-active.json"
    _pin(marker, shared.file_sha256(marker), pins)
    closure = _current_runtime_closure(pins)
    for path, digest in tuple(pins.items()):
        _pin(path, digest, {})
    final_components = {
        name: state_digest(final.payload[name]) for name in component_names
    }
    final_components["learner_gpu_generator_state"] = state_digest(
        final.payload["distributed_runtime"]["learner_gpu_generator_state"]
    )
    unlinked = custody["sampled_unlinked_count"]
    prefix = {
        "source_transition_id": source.environment_steps,
        "source_training_updates": source.training_updates,
        "source_actual_sample_counter": src["actual_sample_counter"],
        "final_transition_id": final.environment_steps,
        "final_training_updates": final.training_updates,
        "final_actual_sample_counter": custody["sample_counter"],
        "transition_count": count,
        "sample_count": custody["sample_count"],
        "link_count": custody["link_count"],
        "sampled_unlinked_count": unlinked,
        "last_bound_sample_index": custody["last_bound_sample_index"],
        "unlinked_tail_sample_index": custody["unlinked_tail_sample_index"],
        "completed_window": False,
        "unlinked_samples_are_final_tail_only": True,
        "actual_cursor_not_rewound": True,
    }
    return {
        "schema_version": 1,
        "kind": SAFETY_STOP_PREFIX_AUDIT_KIND,
        "ok": True,
        "status": "passed",
        "production_mode": SAFETY_STOP_PREFIX_MODE,
        "source_profile": profile.case_id,
        "diagnostic_only": True,
        "resume_eligible": False,
        "continuation_authorized": False,
        "promotable": False,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "completed_window": False,
        "historical_failed_run_relabelled": False,
        "data_integrity_verified": True,
        "historical_post_close_neutral_verified": False,
        "historical_post_close_artifact_present": False,
        "predecessor_supervisor_passed": False,
        "partial_run_supervisor_passed": False,
        "original_parent_checkpoint_sha256": profile.parent_sha256,
        "source_parent_checkpoint_sha256": source.source_sha256,
        "source_parent_actor_sha256": state_digest(source.payload["learner"]["actor"]),
        "initial_preparation": None,
        "full_source_learning_state_preserved": True,
        "all_other_full_source_learning_state_preserved": True,
        "admission_sha256": expected_historical_admission_sha256,
        "source_checkpoint_sha256": source.source_sha256,
        "final_checkpoint_path": str(final_path),
        "final_checkpoint_sha256": final.source_sha256,
        "final_core_state_sha256": final.core_state_sha256,
        "final_actor_sha256": state_digest(final.payload["learner"]["actor"]),
        "ending_environment_steps": final.environment_steps,
        "ending_training_updates": final.training_updates,
        "prefix": prefix,
        "historical_failure": {
            "launch_status": "failed_recovery_required",
            "launch_error": launch_error,
            "collector_failure_type": "UnsafeInputError",
            "collector_failure_message": event_audit["collector_failure_message"],
            "drivers_stopped": True,
            "helpers_stopped": True,
            "post_close_artifact_present": False,
            "post_close_neutral_verified": False,
            "fresh_neutral_used_as_historical_evidence": False,
        },
        "historical_producer_archive": producer_archive,
        "runtime_source_sha256": closure,
        "retained_transition_audit": retained,
        "authenticated_record_content": authenticated,
        "episode_boundaries": boundaries,
        "initial_state_equality": initial_proof,
        "evidence": {
            "checkpoint": {
                "clean_stop_reason": final.clean_stop_reason,
                "resume_eligible_internal_format": True,
                "full_component_sha256": final_components,
            },
            "events": event_audit,
            "learning": learning,
            "collector_rng": custody,
            "historical_shutdown": shutdown,
        },
        "immutable_inputs": {
            str(path): {"sha256_before": digest, "sha256_after": digest, "unchanged": True}
            for path, digest in pins.items()
        },
        "new_native_process_queries_performed": False,
        "fresh_current_neutral_claimed_as_historical": False,
    }


def audit_qrsac_grouped_successor_continuation(
    *,
    config_path: Path,
    bundle_path: Path,
    admission_path: Path,
    expected_admission_sha256: str,
    expected_session_tag: str,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    required_transition_schema_version: int = 2,
    required_recovery_evidence_schema_version: int = 2,
) -> dict[str, Any]:
    """Real completed-window proof. Source fields come only from its sealed admission."""
    _same(required_transition_schema_version, 2, "transition schema")
    _same(required_recovery_evidence_schema_version, 2, "recovery schema")
    config_path, bundle_path, admission_path, collector_root, learner_root, launch_manifest_path = (
        path.expanduser().resolve()
        for path in (
            config_path,
            bundle_path,
            admission_path,
            collector_root,
            learner_root,
            launch_manifest_path,
        )
    )
    pins: dict[Path, str] = {}
    for path, digest in (
        (admission_path, expected_admission_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        _pin(path, digest, pins)
    token = admission.load_successor_continuation_admission(
        admission_path,
        expected_admission_sha256,
        expected_target_session_tag=expected_session_tag,
        consumer="learner",
    )
    if type(token) is not admission.AdmittedSuccessorContinuation:
        raise shared.QRSACSmokeAuditError("exact sealed successor admission required")
    content = admission.validate_admitted_token(token)
    profile = admission.profile_for_content(content)
    budget = admission.transition_budget_for_content(content)
    _pin(config_path, profile.config_sha256, pins)
    _pin(bundle_path, profile.bundle_sha256, pins)
    closure = _source_closure(content, pins)
    manifest = _json(launch_manifest_path)
    _terminal_manifest(manifest, content, token.sha256, collector_root, learner_root)
    deployment = previous._deployment_benchmark(manifest, cast(Any, token), pins=pins)
    config = load_config(config_path)
    _audit_algorithm(config, profile)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=profile.parent_sha256,
        expected_distributed_identity_sha256=profile.identity_sha256,
    )
    src = content["source"]
    admitted_expectations = SuccessorAuditExpectations(
        run_id=profile.run_id,
        lineage_id=profile.lineage_id,
        identity_sha256=profile.identity_sha256,
        parent_sha256=profile.parent_sha256,
        starting_environment_steps=src["transition_id"],
        starting_training_updates=src["training_updates"],
        chain_anchor_sha256=src["transition_sha256"],
        new_steps=budget,
    )
    source_path = _record_path(src["checkpoint_path"])
    _pin(source_path, src["checkpoint_sha256"], pins)
    source = _loaded(
        source_path,
        src["checkpoint_sha256"],
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=admitted_expectations,
    )
    for actual, wanted in (
        (source.environment_steps, src["transition_id"]),
        (source.training_updates, src["training_updates"]),
        (source.prior_service_generation, src["service_generation"]),
        (source.actor_revision, src["actor_revision"]),
        (source.transition_sha256, src["transition_sha256"]),
        (source.core_state_sha256, src["core_sha256"]),
        (state_digest(source.payload["learner"]["actor"]), src["actor_sha256"]),
    ):
        _same(actual, wanted, "actual full admitted successor source")
    expectations = _expectations(source, profile, content=content)
    preparation = _prepared_start(source, content, pins)
    # The reused throughput verifier measures its fixed synthetic source, not this
    # resumed full checkpoint or the new typed successor hot path.
    deployment.pop("v9_grant_hot_path_directly_benchmarked", None)
    deployment.pop("exact_resumed65k_checkpoint_cost_proven_by_benchmark", None)
    deployment["successor_grant_hot_path_directly_benchmarked"] = False
    deployment["source_replay_rows"] = source.payload["replay"]["size"]
    deployment["exact_resumed_source_checkpoint_cost_proven_by_benchmark"] = False
    declaration = admission.runtime_declaration(token)
    terminal = shared._mapping(manifest.get("terminal_evidence"), "pinned terminal inventory")
    summaries: dict[str, dict[str, Any]] = {}
    for role, path, path_key, digest_key in (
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
        shared._same(_path(terminal.get(path_key)), path, "actual terminal " + role)
        _pin(path, terminal.get(digest_key), pins)
        summaries[role] = _json(path)
        _same(
            summaries[role].get("grouped_successor_continuation"),
            declaration,
            "actual new successor declaration",
        )
    collector, summary, ready = (summaries[key] for key in ("collector", "learner", "ready"))
    for basename, prefix in (
        ("runtime-fresh-race-gate.json", "runtime_fresh_race_gate"),
        ("pre-teardown-neutral-acknowledgment.json", "pre_teardown_neutral_acknowledgment"),
        ("post-close-neutral-diagnostics.json", "post_close_neutral_diagnostics"),
        ("immediate-neutral-proof.json", "immediate_neutral_proof"),
        ("windows-runtime-safety.json", "windows_runtime_safety"),
    ):
        path = collector_root / basename
        shared._same(_path(terminal.get(prefix + "_path")), path, "actual standalone " + prefix)
        _pin(path, terminal.get(prefix + "_sha256"), pins)
    fresh_observed = previous._runtime_fresh_gate(
        collector_root / "runtime-fresh-race-gate.json",
        cast(Any, token),
        pins=pins,
    )
    checkpoints = learner_root / "checkpoints"
    initial_mark = shared._mapping(ready.get("initial_checkpoint"), "actual initial watermark")
    initial_path = checkpoints / str(initial_mark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoints or not initial_path.name.endswith("-resume-initial.pt"):
        raise shared.QRSACSmokeAuditError("source initial checkpoint is not in fresh generation")
    _pin(initial_path, initial_mark.get("checkpoint_sha256"), pins)
    initial = shared._mapping(
        _torch().load(initial_path, map_location="cpu", weights_only=False),
        "verified initial full state",
    )
    initial_proof = _initial_full_preservation(initial, source, preparation=preparation)
    events = collector_root / "collector-metrics/events.jsonl"
    shared._same(_path(terminal.get("collector_events_path")), events, "actual events path")
    _pin(events, terminal.get("collector_events_sha256"), pins)
    steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    stop = shared._mapping(summary.get("stop_checkpoint"), "actual full final checkpoint")
    _same(manifest.get("stop_checkpoint"), stop, "unchanged stop receipt")
    final_path = _path(stop.get("path"))
    if final_path.parent != checkpoints or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final checkpoint is outside fresh generation")
    _pin(final_path, stop.get("sha256"), pins)
    final = _loaded(
        final_path,
        pins[final_path],
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=expectations,
    )
    initial_ledger = initial.get("lineage", {}).get("offline_actor_preparation")
    _same(
        final.payload.get("lineage", {}).get("offline_actor_preparation"),
        initial_ledger,
        "final retains exact distinct offline preparation ledger",
    )
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=steps,
        source_counters=source.payload["counters"],
        final_counters=final.payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    policy = (
        GroupedSuccessorLongDoseTransitionAuditPolicy(admitted=token)
        if content["schema_version"] == 4 else GroupedSuccessorTransitionAuditPolicy(admitted=token)
    )
    metadata_filename = (
        LONG_DOSE_AUDIT_METADATA_FILENAME
        if content["schema_version"] == 4 else AUDIT_METADATA_FILENAME
    )
    streams: list[tuple[TransitionRecord, ...]] = []
    retained: dict[str, Any] = {}
    for role, root, rows in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        wal_manifest = root / "transition-log-manifest.json"
        _pin(wal_manifest, shared.file_sha256(wal_manifest), pins)
        hello = SessionHello.from_payload(_json(wal_manifest)["hello"])
        _same(hello.role, role, "actual WAL role")
        policy.validate_hello(hello, source.transition_sha256)
        digests: set[str] = set()
        for row in rows:
            _same(row.get("bounded_transition_audit"), policy.declaration(hello), "actual v10 WAL")
            claim = shared._mapping(row.get("bounded_transition_audit_metadata"), "v10 metadata")
            _same(set(claim), {"filename", "role", "sha256"}, "actual v10 pin fields")
            _same(claim.get("filename"), metadata_filename, "new v10 filename")
            _same(claim.get("role"), role, "actual metadata role")
            digests.add(shared._sha256_text(claim.get("sha256"), "v10 metadata digest"))
        if len(digests) != 1:
            raise shared.QRSACSmokeAuditError("new v10 metadata changed")
        metadata_sha = digests.pop()
        checked = verify_grouped_successor_transition_audit(
            root,
            admitted=token,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final.transition_sha256,
        )
        streams.append(checked.records)
        retained[role] = checked.report
        _pin(root / metadata_filename, metadata_sha, pins)
        for generation in checked.report["generations"]:
            _pin(root / generation["filename"], generation["sha256"], pins)
        shared._audit_empty_manifest(
            _json(wal_manifest),
            role=role,
            expectations=expectations,
            final_chain=final.transition_sha256,
        )
    _same(len(streams[0]), len(streams[1]), "actual authenticated WAL row counts")
    for left, right in zip(streams[0], streams[1], strict=True):
        _same(left.to_payload(), right.to_payload(),
              "ordered actual authenticated admitted-dose streams identical")
    # The learner stream is already completely authenticated and matched. Keep
    # only collector bodies for replay/custody reconstruction, not two JSON trees.
    streams.pop()
    del checked
    long_replay_proof: dict[str, Any] | None = None
    if content["schema_version"] == 4:
        from tmrl_speedrun.qrsac_long_dose_replay_audit import audit_long_dose_replay

        consumer_path = Path(__file__).with_name("qrsac_long_dose_replay_audit.py")
        _pin(consumer_path, shared.file_sha256(consumer_path), pins)
        long_replay_proof = audit_long_dose_replay(
            records=streams[0], steps=steps, source_payload=source.payload,
            final_payload=final.payload, gamma=config.algorithm.gamma,
            episode_boundary_audit=boundaries,
        )
        raw = long_replay_proof["authenticated_record_content"]
    else:
        raw = target._records(
            streams[0],
            steps,
            source_replay=source.payload["replay"],
            final_replay=final.payload["replay"],
        )
    target._finish_custody(
        streams[0], source=source.payload, final=final.payload, events_path=events
    )
    proof = _runtime_learning(
        config=config,
        source=source,
        final=final,
        ready=ready,
        summary=summary,
        collector=collector,
        steps=steps,
        event_audit=event_audit,
        boundaries=boundaries,
        expectations=expectations,
        initial_learner=(None if preparation is None and content["schema_version"] != 4
                         else initial["learner"]),
        **({"long_dose_replay_audit": long_replay_proof["replay"]}
           if long_replay_proof is not None else {}),
    )
    proof["full_evaluation_gates"] = _full_gates(
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        source=source,
        final=final,
        ready=ready,
        summary=summary,
        steps=steps,
        checkpoint_root=checkpoints,
        pins=pins,
        expectations=expectations,
        initial_preparation_lineage=initial_ledger,
        initial_learner=(None if preparation is None and content["schema_version"] != 4
                         else initial["learner"]),
    )
    actor_rows = summary.get("actor_publication_history")
    if type(actor_rows) is not list or not 1 <= len(actor_rows) <= max(5001, budget // 20 + 1):
        raise shared.QRSACSmokeAuditError("actual bounded actor history missing")
    actors = [ActorSnapshotMetadata.from_payload(row) for row in actor_rows]
    published = shared._mapping(collector.get("reserved_rng_custody"), "actual grouped final")
    custody_expected = SuccessorCustodyExpectations(
        identity_sha256=profile.identity_sha256,
        run_id=profile.run_id,
        lineage_id=profile.lineage_id,
        migration_bundle_sha256=profile.bundle_sha256,
        parent_checkpoint_sha256=profile.parent_sha256,
        initial_transition_id=source.environment_steps,
        initial_transition_sha256=source.transition_sha256,
        initial_sample_counter=src["actual_sample_counter"],
        initial_generator_state_sha256=src["generator_state_sha256"],
        initial_training_updates=source.training_updates,
        final_transition_id=source.environment_steps + budget,
        final_training_updates=source.training_updates + budget,
        final_sample_counter=shared._integer(
            collector["collector_policy"]["sample_count"], "actual draws"
        ),
        final_generator_state_sha256=hashlib.sha256(
            base64.b64decode(published["generator_state_b64"], validate=True)
        ).hexdigest(),
        final_checkpoint_sha256=pins[final_path],
        custody_final_sha256=published["final_sha256"],
        custody_physical_final_sha256=published["physical_final_sha256"],
        custody_storage_sha256=published["storage_sha256"],
        runtime_summary_sha256=pins[collector_root / "collector-summary.json"],
        admission_sha256=token.sha256,
    )
    proof["collector_rng"] = _custody(
        root=collector_root / "collector-rng-grouped-v2",
        token=token,
        expected=custody_expected,
        checkpoint=final,
        transitions=streams[0],
        actors=actors,
        runtime_path=collector_root / "collector-summary.json",
        fresh_gate_observed_ns=fresh_observed,
    )
    marker_root = collector_root / "collector-rng"
    _same(
        sorted(path.name for path in marker_root.iterdir()),
        ["grouped-rng-v2-active.json"],
        "marker-only fresh nonlegacy root",
    )
    marker_path = marker_root / "grouped-rng-v2-active.json"
    _pin(marker_path, shared.file_sha256(marker_path), pins)
    marker = _json(marker_path)
    shared._same(
        _path(marker.pop("custody_root")),
        collector_root / "collector-rng-grouped-v2",
        "custody marker",
    )
    _same(
        marker,
        {
            "schema_version": 2,
            "kind": "grouped_rng_v2",
            "identity_sha256": profile.identity_sha256,
            "legacy_v2_is_final_state": False,
        },
        "honest grouped marker",
    )
    proof["neutral_shutdown"] = _neutral_shutdown(
        collector_root,
        collector,
        summary,
        events,
        content,
        token.sha256,
        pins,
    )
    for path, digest in pins.items():
        _pin(path, digest, {})
    return {
        "schema_version": 1,
        "kind": AUDIT_KIND,
        "ok": True,
        "status": "passed",
        "production_mode": MODE,
        "profile": PROFILE,
        "admission_sha256": token.sha256,
        "source_checkpoint_sha256": source.source_sha256,
        "original_parent_checkpoint_sha256": profile.parent_sha256,
        "original_supervisor_passed": profile.source_production_run_success,
        # This completed window becomes the immediate predecessor of a future grant;
        # its source window's distinct historical status remains explicit below.
        "predecessor_supervisor_passed": True,
        "completed_window_supervisor_passed": True,
        "source_immediate_predecessor_supervisor_passed": src[
            "immediate_predecessor_supervisor_passed"
        ],
        "historical_failed_run_relabelled": False,
        "actor_freeze_restarted": False,
        "new_transitions": budget,
        "ending_environment_steps": source.environment_steps + budget,
        "ending_training_updates": source.training_updates + budget,
        "final_checkpoint_path": str(final_path),
        "final_checkpoint_sha256": pins[final_path],
        "final_core_state_sha256": final.core_state_sha256,
        "final_actor_sha256": state_digest(final.payload["learner"]["actor"]),
        "diagnostic_only": True,
        "resume_eligible": False,
        "continuation_authorized": False,
        "promotable": False,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "policy_speed_improvement_claimed": False,
        "full_source_learning_state_preserved": True,
        "runtime_source_sha256": closure,
        "retained_transition_audit": retained,
        "authenticated_record_content": raw,
        "episode_boundaries": boundaries,
        "evidence": proof,
        "deployment_validation": deployment,
        "target": content["target"],
        "immutable_inputs": {
            str(path): {"sha256_before": digest, "sha256_after": digest, "unchanged": True}
            for path, digest in pins.items()
        },
        "native_exit_evidence_scope": "pinned_supervisor_retained_owner_and_native_absence_checks",
        "new_native_process_queries_performed": False,
        **(
            {
                "admission_schema_version": 4,
                "source_evidence_schema_version": admission.source_evidence_schema_version(content),
                "long_dose": copy.deepcopy(content["long_dose"]),
                "long_dose_replay_consumer_source_sha256": pins[
                    Path(__file__).with_name("qrsac_long_dose_replay_audit.py")
                ],
            }
            if content["schema_version"] == 4 else {}
        ),
        **(
            {
                "schema_version": 2,
                "source_profile": profile.case_id,
                "source_historical_code_evidence": copy.deepcopy(
                    src.get("historical_code_evidence")
                ),
                "initial_preparation": admission.initial_preparation_for_content(content),
                "full_source_learning_state_preserved": preparation is None,
                "all_other_full_source_learning_state_preserved": True,
                "initial_state_equality": initial_proof,
            }
            if admission.source_evidence_schema_version(content) in {2, 3}
            else {}
        ),
    }
