"""Prospective whole-v9 bounded FULL6885 continuation audit, never promotion.

Historical first-v8 contracts and the failed source's shutdown status remain
unchanged. This separate entrypoint consumes the immutable bounded grant and
new physical generation. Only mode-neutral numerical/decoder primitives are
shared with older auditors; their public admission rules are not bypassed.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as target
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import (
    DistributedResumeState,
    PolicyGuardDiagnostics,
    _core_state_digest,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.neutral_acknowledgment import NeutralAcknowledgment
from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
    AUDIT_METADATA_FILENAME,
    ENDING_TRANSITION_ID,
    EVALUATION_GATES,
    IDENTITY_SHA256,
    LINEAGE_ID,
    PARENT_CHECKPOINT_SHA256,
    RUN_ID,
    SOURCE_CHAIN_SHA256,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_ID,
    GroupedFullContinuationTransitionAuditPolicy,
    verify_grouped_full_continuation_transition_audit,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
    ACTOR_SHA,
    BUNDLE_SHA,
    CONFIG_SHA,
    CORE_SHA,
    STATE_SHA,
    AdmittedIncidentContinuation,
    _record_path,
    load_incident_continuation_admission,
    runtime_declaration,
    validate_admitted_token,
)
from tmrl_speedrun.reserved_rng_audit import _checkpoint
from tmrl_speedrun.types import TelemetryFrame

AUDIT_KIND: Final = "qrsac_grouped_incident_continuation_audit_v1"
MODE: Final = "GroupedIncidentContinuation"
PROFILE: Final = "qrsac-grouped-incident-continuation-v1"
AUDIT_MODULE_RELATIVE: Final = "src/tmrl_speedrun/qrsac_grouped_incident_continuation_audit.py"
AUDIT_TOOL_RELATIVE: Final = "tools/audit_qrsac_grouped_incident_continuation.py"
REQUIRED_RUNTIME_SOURCES: Final = {
    AUDIT_MODULE_RELATIVE,
    AUDIT_TOOL_RELATIVE,
    "src/tmrl_speedrun/qrsac_grouped_incident_continuation_admission.py",
    "src/tmrl_speedrun/qrsac_grouped_collector_continuation.py",
    "src/tmrl_speedrun/qrsac_grouped_continuation_transition_audit.py",
    "src/tmrl_speedrun/grouped_continuation_fresh_gate.py",
    "src/tmrl_speedrun/grouped_rng_audit.py",
    "src/tmrl_speedrun/grouped_rng_store.py",
    "src/tmrl_speedrun/neutral_acknowledgment.py",
    "src/tmrl_speedrun/bridge/pump.py",
    "src/tmrl_speedrun/environment.py",
    "src/tmrl_speedrun/distributed_training.py",
    "src/tmrl_speedrun/distributed_collector.py",
    "src/tmrl_speedrun/distributed_learner.py",
    "src/tmrl_speedrun/async_durability.py",
    "src/tmrl_speedrun/async_transport.py",
    "src/tmrl_speedrun/async_ipc.py",
    "src/tmrl_speedrun/qrsac_smoke_audit.py",
    "src/tmrl_speedrun/qrsac_independent_pedals_smoke_audit.py",
    "src/tmrl_speedrun/qrsac_target_truncation_learning_validation_audit.py",
    "tools/run_windows_distributed_collector.py",
    "tools/run_wsl_distributed_learner.py",
    "tools/launch_grouped_incident_continuation.py",
    "tools/verify_grouped_persistence_benchmark.py",
}
SOURCE_LINUX: Final = (
    "/home/user/tmrl-runs/qrsac-grouped-persistence-learning-validation-v1-pb-grouped25k-20261014/"
    "checkpoints/learner-000001305477-000001305445-final.pt"
)
_same = target._same
_pin = target._pin
_path = target._path
_json = target._json


@dataclass(frozen=True, slots=True)
class GroupedIncidentContinuationExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        for name, expected in {
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "identity_sha256": IDENTITY_SHA256,
            "parent_sha256": PARENT_CHECKPOINT_SHA256,
            "starting_environment_steps": SOURCE_TRANSITION_ID,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "chain_anchor_sha256": SOURCE_CHAIN_SHA256,
            "new_steps": 25000,
        }.items():
            _same(getattr(self, name), expected, "exact v9 expectation " + name)


def _loaded(
    path: Path,
    digest: str,
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    config_path: Path,
    evaluation: bool = False,
) -> DistributedResumeState:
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
            expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=IDENTITY_SHA256,
            run_id=RUN_ID,
            lineage_id=LINEAGE_ID,
        )


def _initial_full_preservation(
    initial: Mapping[str, Any],
    source: DistributedResumeState,
) -> None:
    runtime = shared._mapping(initial.get("distributed_runtime"), "initial runtime")
    _same(initial.get("kind"), "distributed_resume-initial", "true FULL resume initial")
    _same(initial.get("schema_version"), 2, "initial schema")
    for name, expected in {
        "service_generation": 1,
        "transition_id": SOURCE_TRANSITION_ID,
        "transition_sha256": SOURCE_CHAIN_SHA256,
        "core_state_sha256": CORE_SHA,
        "actor_revision": 1251,
        "environment_temporal_state_restored": False,
    }.items():
        _same(runtime.get(name), expected, "initial preserved runtime " + name)
    for name in (
        "learner",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
    ):
        _same(
            state_digest(initial.get(name)),
            state_digest(source.payload.get(name)),
            "source full initial equality " + name,
        )
    _same(
        state_digest(runtime.get("learner_gpu_generator_state")),
        state_digest(source.payload["distributed_runtime"]["learner_gpu_generator_state"]),
        "initial GPU update RNG retained",
    )
    core = _core_state_digest(
        initial["learner"],
        initial["replay"],
        runtime["learner_gpu_generator_state"],
        initial.get("protected_success_replay"),
        initial.get("n_step_accumulator"),
    )
    _same(core, CORE_SHA, "recomputed FULL initial core")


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
    expectations: GroupedIncidentContinuationExpectations,
) -> dict[str, Any]:
    expectations.__post_init__()
    if type(expectations) is not GroupedIncidentContinuationExpectations:
        raise shared.QRSACSmokeAuditError("v9 requires exact whole-run expectations")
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
        SOURCE_CHECKPOINT_SHA256,
        "collector FULL resume source",
    )
    for record in (ready, summary):
        for key, expected in {
            "schema_version": 1,
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "service_generation": 1,
            "resume_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        }.items():
            _same(record.get(key), expected, "new continued learner " + key)
    _same(ready.get("status"), "ready", "learner readiness")
    _same(ready.get("next_transition_id"), SOURCE_TRANSITION_ID + 1, "new initial transition")
    _same(ready.get("continuation_identity_sha256"), IDENTITY_SHA256, "learner identity")
    _same(ready.get("parent_checkpoint_sha256"), PARENT_CHECKPOINT_SHA256, "original parent")
    _same(summary.get("status"), "clean_stop", "learner final status")
    _same(summary.get("error"), None, "learner final error")
    initial_watermark = shared._mapping(ready.get("initial_checkpoint"), "initial full watermark")
    for key, wanted in {
        "environment_steps": SOURCE_TRANSITION_ID,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "checkpointed_transition_sha256": SOURCE_CHAIN_SHA256,
    }.items():
        _same(initial_watermark.get(key), wanted, "initial full watermark " + key)
    _same(final.environment_steps, ENDING_TRANSITION_ID, "final env")
    _same(final.training_updates, SOURCE_TRAINING_UPDATES + 25000, "final updates")
    _same(final.prior_service_generation, 1, "continued physical generation")
    _same(final.clean_stop_reason, "max_environment_steps", "final bounded stop")
    _same(
        final.transition_sha256, event_audit["last_transition_sha256"], "final authenticated chain"
    )
    learner = shared._mapping(summary.get("learner"), "final learner metrics")
    for key, expected in {
        "environment_steps": ENDING_TRANSITION_ID,
        "training_updates": SOURCE_TRAINING_UPDATES + 25000,
        "replay_total_inserted": ENDING_TRANSITION_ID,
        "checkpointed_transition_id": ENDING_TRANSITION_ID,
        "checkpointed_transition_sha256": final.transition_sha256,
    }.items():
        _same(learner.get(key), expected, "final continued counters " + key)
    for key, expected in final.policy_guard_diagnostics.to_snapshot_fields().items():
        _same(learner.get(key), expected, "final guard counters " + key)
    transport = shared._mapping(summary.get("transport"), "actual learner transport")
    for key, wanted in {
        "accepted_through": ENDING_TRANSITION_ID,
        "checkpointed_through": ENDING_TRANSITION_ID,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": 25000,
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
        starting_updates=SOURCE_TRAINING_UPDATES,
        ending_updates=SOURCE_TRAINING_UPDATES + 25000,
        freeze_boundary=1255445,
        interval=config.policy_guard.actor_update_interval,
    )
    _same(attempts, 6250, "scheduled continued actor attempts")
    actor_audit = shared._audit_exploration_guard_counters(
        learner=learner,
        source=source.policy_guard_diagnostics,
        scheduled_attempts=attempts,
        new_steps=25000,
        maximum_step_kl=0.001,
    )
    last_step = shared._mapping(summary.get("latest_step"), "last step")
    for key, wanted in {
        "transition_id": ENDING_TRANSITION_ID,
        "training_updates": SOURCE_TRAINING_UPDATES + 25000,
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
    algorithm = target._audit_target_algorithm(config)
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
        if state_digest(payload["learner"].get(key)) == state_digest(src["learner"].get(key)):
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
        new_steps=25000,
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
    _same(ready.get("gpu"), summary.get("gpu"), "GPU declaration unchanged")
    return {
        "collector": collector_audit,
        "actor_attempts": actor_audit,
        "finite_metrics": finite,
        "finite_trees": tensors,
        "algorithm": algorithm,
        "gpu": shared._audit_gpu(shared._mapping(ready.get("gpu"), "GPU")),
        "replay": replay,
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class _ContinuationCustodyExpectations(grouped.GroupedRNGCustodyExpectations):
    admission_sha256: str

    def __post_init__(self) -> None:
        grouped.GroupedRNGCustodyExpectations.__post_init__(self)
        shared._sha256_text(self.admission_sha256, "continued custody admission SHA")
        _same(self.initial_transition_id, SOURCE_TRANSITION_ID, "continued custody source")
        _same(self.initial_sample_counter, 55022, "all actual source draws")
        _same(self.initial_generator_state_sha256, STATE_SHA, "actual source state")
        _same(self.initial_training_updates, SOURCE_TRAINING_UPDATES, "actual initial updates")
        for name, wanted in {
            "identity_sha256": IDENTITY_SHA256,
            "run_id": RUN_ID,
            "lineage_id": LINEAGE_ID,
            "migration_bundle_sha256": BUNDLE_SHA,
            "parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
            "initial_transition_sha256": SOURCE_CHAIN_SHA256,
            "final_transition_id": ENDING_TRANSITION_ID,
            "final_training_updates": SOURCE_TRAINING_UPDATES + 25000,
        }.items():
            _same(getattr(self, name), wanted, "typed v9 custody " + name)
        if self.final_sample_counter < 55022 + 25000:
            raise shared.QRSACSmokeAuditError(
                "continued actual draw count is too small for25000 rows"
            )


def _custody(
    *,
    root: Path,
    token: AdmittedIncidentContinuation,
    expected: _ContinuationCustodyExpectations,
    checkpoint: DistributedResumeState,
    transitions: Sequence[TransitionRecord],
    actors: Sequence[ActorSnapshotMetadata],
    runtime_path: Path,
    fresh_gate_observed_ns: int,
) -> dict[str, Any]:
    if type(expected) is not _ContinuationCustodyExpectations:
        raise shared.QRSACSmokeAuditError("new continuation custody expectations required")
    expected.__post_init__()
    _same(expected.admission_sha256, token.sha256, "custody bounded grant")
    shared._same(
        root,
        token.collector_boundary.target_grouped_custody_root,
        "exact admitted fresh custody root",
    )
    context = grouped._context(root, IDENTITY_SHA256)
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
        "initial_sample_counter": 55022,
        "initial_transition_id": SOURCE_TRANSITION_ID,
        "initial_transition_sha256": SOURCE_CHAIN_SHA256,
    }.items():
        _same(context.header.get(key), wanted, "continued physical initial " + key)
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        STATE_SHA,
        "physical actual source RNG",
    )
    metadata: dict[int, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    if not 1 <= len(actors) <= 5001:
        raise shared.QRSACSmokeAuditError("actual actor history is not bounded/nonempty")
    for actor in actors:
        if type(actor) is not ActorSnapshotMetadata:
            raise shared.QRSACSmokeAuditError("exact published actor metadata required")
        raw = logical._actor(actor.to_payload(), IDENTITY_SHA256)
        logical._actor_order(previous, raw)
        if (
            actor.actor_revision in metadata
            or actor.actor_revision > checkpoint.actor_revision
            or actor.source_transition_id > ENDING_TRANSITION_ID
            or actor.source_training_updates > SOURCE_TRAINING_UPDATES + 25000
            or (
                actor.source_transition_id <= SOURCE_TRANSITION_ID
                and actor.source_training_updates > SOURCE_TRAINING_UPDATES
            )
        ):
            raise shared.QRSACSmokeAuditError("future/duplicate continued actor publication")
        metadata[actor.actor_revision], previous = raw, raw
    _same(actors[0].actor_revision, 1251, "fresh FULL actor publication")
    _same(actors[0].source_transition_id, SOURCE_TRANSITION_ID, "initial actor source")
    _same(actors[0].source_training_updates, SOURCE_TRAINING_UPDATES, "initial actor updates")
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
        _same(external.collector_session_id, RUN_ID, "custody run")

    core = _checkpoint(checkpoint, expected)
    final = grouped._verify(context, sample, link)  # Independent linear physical/RNG verifier.
    if next(rows, None) is not None:
        raise shared.QRSACSmokeAuditError("not every raw row was linked")
    for key, wanted in {
        "final_sha256": expected.custody_final_sha256,
        "physical_final_sha256": expected.custody_physical_final_sha256,
        "storage_sha256": expected.custody_storage_sha256,
        "sample_counter": expected.final_sample_counter,
        "transition_id": ENDING_TRANSITION_ID,
        "transition_sha256": checkpoint.transition_sha256,
        "link_count": 25000,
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
        "source_actual_sample_counter": 55022,
        "source_actual_state_sha256": STATE_SHA,
        "legacy_bootstrap_only": False,
        "all_raw_transitions_linked": True,
        "unused_future_reservations_counted_as_actual": False,
    }


def _frame(raw: Any) -> TelemetryFrame:
    value = shared._mapping(raw, "recorded exact telemetry frame")
    names = {item.name for item in dataclasses.fields(TelemetryFrame)}
    if set(value) != names:
        raise shared.QRSACSmokeAuditError("recorded neutral packet shape differs from producer")
    values = dict(value)
    for name in ("position", "velocity", "left", "up", "forward"):
        vector = values[name]
        if type(vector) not in {list, tuple} or len(vector) != 3:
            raise shared.QRSACSmokeAuditError("recorded neutral vector malformed")
        values[name] = tuple(vector)
    return TelemetryFrame(**values)


def _neutral_artifacts(
    *,
    collector_root: Path,
    collector: Mapping[str, Any],
    events: Path,
    pins: dict[Path, str],
) -> dict[str, Any]:
    ack_path = collector_root / "pre-teardown-neutral-acknowledgment.json"
    post_path = collector_root / "post-close-neutral-diagnostics.json"
    proof_path = collector_root / "immediate-neutral-proof.json"
    safety_path = collector_root / "windows-runtime-safety.json"
    for path in (ack_path, post_path, proof_path, safety_path):
        _pin(path, shared.file_sha256(path), pins)
    ack, post, proof, safety = (
        _json(path) for path in (ack_path, post_path, proof_path, safety_path)
    )
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_owned_neutral_shutdown_observation_v1",
        "ok": True,
        "error_type": None,
        "error": None,
        "transitions_written": False,
        "nonneutral_actions_sent": False,
        "focus_or_restart_performed": False,
        "independent_first_eight_post_close_proof_still_required": True,
        "historical_failed_observations_reinterpreted": False,
    }.items():
        _same(ack.get(key), wanted, "new owned neutral ACK " + key)
    record = shared._mapping(ack.get("acknowledgment"), "actual pre-teardown ACK")
    anchor = _frame(record.get("anchor"))
    _same(anchor.map_uid_fingerprint, 8943129, "neutral source map")
    written = shared._integer(ack.get("neutral_written_monotonic_ns"), "neutral write", minimum=1)
    verifier = NeutralAcknowledgment(anchor, written)
    batches = ack.get("complete_submitted_history_batches")
    if type(batches) is not list or not 1 <= len(batches) <= 512:
        raise shared.QRSACSmokeAuditError("bounded complete neutral history batches missing")
    for batch in batches:
        batch = shared._mapping(batch, "complete neutral prefix")
        _same(set(batch), {"frames", "observed_monotonic_ns"}, "neutral batch shape")
        if type(batch["frames"]) is not list or not 2 <= len(batch["frames"]) <= 513:
            raise shared.QRSACSmokeAuditError("bounded complete neutral packets missing")
        verifier.observe_history(
            tuple(_frame(item) for item in batch["frames"]),
            observed_monotonic_ns=batch["observed_monotonic_ns"],
        )
    _same(verifier.record(), record, "independently replayed actual neutral suffix")
    _same(record.get("ok"), True, "neutral prefix/suffix passed")
    _same(ack.get("unverified_history_failure_evidence"), [], "no hidden ACK prefix failure")
    requested = shared._integer(ack.get("prewrite_snapshot_requested_monotonic_ns"), "query time")
    completed = shared._integer(ack.get("completed_monotonic_ns"), "ACK publication time")
    closed = shared._integer(collector["summary"]["environment_closed_monotonic_ns"], "close time")
    if not 0 < requested <= written < completed <= closed:
        raise shared.QRSACSmokeAuditError("neutral ACK was not before device/environment release")
    _same(collector.get("immediate_neutral_proof"), proof, "same post-close proof")
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_immediate_neutral_observation_v1",
        "ok": True,
        "frames": 8,
        "environment_closed_monotonic_ns": closed,
        "diagnostics_sha256": pins[post_path],
    }.items():
        _same(proof.get(key), wanted, "independent post-close proof " + key)
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_post_close_neutral_diagnostics_v1",
        "ok": True,
        "controls_created": False,
        "inputs_sent": False,
        "valid_frames_required": 8,
        "timeout_s": 2.0,
        "environment_closed_monotonic_ns": closed,
        "historical_failed_observations_reinterpreted": False,
    }.items():
        _same(post.get(key), wanted, "independent raw post-close evidence " + key)
    frames = post.get("frames")
    if type(frames) is not list or len(frames) != 8:
        raise shared.QRSACSmokeAuditError(
            "first eight post-close packets must all qualify unfiltered"
        )
    previous: Mapping[str, Any] | None = None
    for item in frames:
        item = shared._mapping(item, "first-eight post-close packet")
        for key, wanted in {
            "protocol": "v1",
            "valid": True,
            "session_id": anchor.session_id,
            "map_uid_fingerprint": anchor.map_uid_fingerprint,
            "input_steer": 0.0,
            "input_gas": 0.0,
            "input_brake": 0.0,
        }.items():
            _same(item.get(key), wanted, "unfiltered post-close packet " + key)
        receive = shared._integer(item.get("received_monotonic_ns"), "post-close packet receive")
        observed = shared._integer(item.get("observed_monotonic_ns"), "post-close packet observe")
        if not closed <= receive <= observed <= closed + 3_000_000_000:
            raise shared.QRSACSmokeAuditError("post-close packet timing is delayed or regressed")
        if previous is not None and (
            item["sequence"] != previous["sequence"] + 1
            or receive <= previous["received_monotonic_ns"]
        ):
            raise shared.QRSACSmokeAuditError("first-eight packets are reordered/duplicated/gapped")
        previous = item
    _same(proof.get("first_sequence"), frames[0]["sequence"], "first actual packet")
    _same(proof.get("last_sequence"), frames[-1]["sequence"], "eighth actual packet")
    for key in ("max_abs_steer", "max_gas", "max_brake"):
        _same(proof.get(key), 0.0, "observed post-close control " + key)
    started = shared._integer(post.get("observer_started_monotonic_ns"), "post-close start")
    published = shared._integer(proof.get("published_monotonic_ns"), "post-close proof time")
    if (
        not closed <= started <= closed + 250_000_000
        or not started <= published <= closed + 3_000_000_000
    ):
        raise shared.QRSACSmokeAuditError("post-close observer was not prompt")
    with events.open("rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 65536))
        tail = handle.read(65536)
    end = shared._mapping(json.loads(tail.splitlines()[-1]), "terminal drain event")
    _same(end.get("event"), "run_end", "terminal drain event")
    end_metrics = shared._mapping(end.get("metrics"), "terminal drain metrics")
    for key, wanted in {
        "environment_closed_monotonic_ns": closed,
        "environment_closed_before_transport_stop": True,
        "transport_stopped": True,
        "transport_stop_timeout_s": 600.0,
    }.items():
        _same(end_metrics.get(key), wanted, "post-neutral drain " + key)
    if not published <= shared._integer(end.get("monotonic_ns"), "drain end"):
        raise shared.QRSACSmokeAuditError("neutral proof was not before final persistence drain")
    for key, wanted in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), wanted, "session keep-awake " + key)
    shared._integer(safety.get("previous_execution_state"), "keep-awake accepted", minimum=1)
    shared._integer(safety.get("owner_thread_id"), "keep-awake owner", minimum=1)
    _same(safety["unattended_preflight"].get("ok"), True, "unattended preflight")
    _same(safety["unattended_preflight"].get("blockers"), [], "unattended blockers")
    return {
        "pre_device_ack_replayed": True,
        "postclose_first8_unfiltered": True,
        "proof_before_persistence_drain": True,
        "keep_awake_cleared": True,
        "artifact_sha256": {
            str(path): pins[path] for path in (ack_path, post_path, proof_path, safety_path)
        },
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
) -> dict[str, Any]:
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": SOURCE_TRANSITION_ID,
        "start_training_updates": SOURCE_TRAINING_UPDATES,
        "configured_relative_steps": [],
        "additional_relative_steps": list(EVALUATION_GATES),
        "effective_relative_steps": list(EVALUATION_GATES),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    _same(list(config.checkpoint.evaluation_gate_relative_steps), [], "config gates unchanged")
    for record in (ready, summary):
        _same(record.get("evaluation_gate_schedule"), schedule, "continued actual gate schedule")
    gates = summary.get("evaluation_gates")
    if type(gates) is not list or len(gates) != 3 or len(steps) != 25000:
        raise shared.QRSACSmokeAuditError("three full continued gates and25000 rows required")
    proof: list[dict[str, Any]] = []
    source_guard = source.payload["learner"]["policy_guard"]
    for relative, raw in zip(EVALUATION_GATES, gates, strict=True):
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
        env, updates = SOURCE_TRANSITION_ID + relative, SOURCE_TRAINING_UPDATES + relative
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
        )
        for actual, gate_expected in (
            (loaded.environment_steps, env),
            (loaded.training_updates, updates),
            (loaded.transition_sha256, steps[relative - 1].content_sha256),
            (loaded.prior_service_generation, 1),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot"),
        ):
            _same(actual, gate_expected, "strict full continued gate")
        payload = loaded.payload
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
        if relative == 25000:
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
        proof.append({**gate, "actor_attempts": attempts, "resume_eligible": False})
    return {
        "relative_steps": list(EVALUATION_GATES),
        "gates": proof,
        "pending_gate_tail_not_misrepresented_as_clean_final": True,
    }


def _source_closure(
    token: AdmittedIncidentContinuation,
    *,
    pins: dict[Path, str],
) -> dict[str, str]:
    content = validate_admitted_token(token)
    closure = shared._mapping(content.get("runtime_source_sha256"), "grant source closure")
    if not set(closure) >= REQUIRED_RUNTIME_SOURCES:
        raise shared.QRSACSmokeAuditError("new v9 source closure omits required audit/runtime code")
    runtime_root = Path(__file__).resolve().parents[2]
    for name, digest in closure.items():
        if (
            type(name) is not str
            or ":" in name
            or "\\" in name
            or name.startswith("/")
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise shared.QRSACSmokeAuditError("unsafe admitted runtime source path")
        _pin(target._root() / name, digest, pins)
        _pin(runtime_root / name, digest, pins)
    return dict(closure)


def _runtime_fresh_gate(
    path: Path,
    token: AdmittedIncidentContinuation,
    *,
    pins: dict[Path, str],
) -> int:
    """Validate historical admission evidence without pretending its focus is current."""
    _pin(path, shared.file_sha256(path), pins)
    record = _json(path)
    for name, wanted in {
        "schema_version": 1,
        "kind": "tmrl_grouped_continuation_runtime_fresh_gate_v1",
        "admission_sha256": token.sha256,
        "before_any_policy_sample": True,
        "extra_reset_sent": False,
        "foreground_forced": False,
        "ok": True,
    }.items():
        _same(record.get(name), wanted, "actual pre-action physical gate " + name)
    gate = shared._mapping(record.get("gate"), "recorded current race gate")
    original = token.to_payload()["external_fresh_identity_gate"]
    for name in (
        "process_id",
        "process_creation_filetime_100ns",
        "foreground_hwnd",
        "trackmania_hwnd",
        "windows_session_id",
        "telemetry_session_id",
    ):
        _same(gate.get(name), original[name], "same exact admitted game owner " + name)
    for name, wanted in {
        "kind": "tmrl_qrsac_grouped_continuation_fresh_race_gate_v1",
        "controls": [0.0, 0.0, 0.0],
        "starting_region_verified": True,
        "process_identity_verified": True,
        "visible": True,
        "minimized": False,
        "cloaked": False,
        "workstation_locked": False,
        "valid": True,
        "finished": False,
        "race_phase": "active",
        "input_desktop": "Default",
        "window_station": "WinSta0",
        "bridge_version": "0.1.4",
        "map_fingerprint": 8943129,
    }.items():
        _same(gate.get(name), wanted, "physical pre-action gate " + name)
    observed = shared._integer(gate.get("observed_monotonic_ns"), "physical gate clock", minimum=1)
    started = shared._integer(
        record.get("observed_monotonic_ns"), "physical observer start", minimum=1
    )
    if not started <= observed <= started + 1_000_000_000:
        raise shared.QRSACSmokeAuditError("pre-action physical observation was not bounded")
    shared._integer(gate.get("receive_generation"), "current receive generation", minimum=1)
    shared._integer(gate.get("start_time_ms"), "current owned race generation", minimum=1)
    timer = shared._integer(gate.get("race_time_ms"), "current initial race time")
    first = shared._integer(gate.get("first_sequence"), "first fresh packet")
    last = shared._integer(gate.get("last_sequence"), "last fresh packet")
    count = shared._integer(gate.get("frames"), "fresh neutral packet count", minimum=8)
    reset = shared._integer(record.get("owned_initial_reset_sequence"), "owned reset packet")
    if (
        not 0 < timer <= 2500
        or not reset <= first < last
        or count > 513
        or last - first != count - 1
    ):
        raise shared.QRSACSmokeAuditError("initial gate did not follow owned fresh reset")
    return observed


def _terminal_manifest(
    manifest: Mapping[str, Any],
    token: AdmittedIncidentContinuation,
    collector_root: Path,
    learner_root: Path,
) -> None:
    content = validate_admitted_token(token)
    for name, wanted in {
        "schema_version": 1,
        "kind": "tmrl_grouped_incident_bounded_launch_v1",
        "status": "completed_pending_independent_continuation_audit",
        "admission_sha256": token.sha256,
        "target": content["target"],
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "original_parent_sha256": PARENT_CHECKPOINT_SHA256,
        "new_transitions": 25000,
        "promotion_authorized": False,
        "historical_failed_run_relabelled": False,
        "browser_opened": False,
        "error": None,
        "drivers_stopped": True,
        "helpers_stopped": True,
    }.items():
        _same(manifest.get(name), wanted, "new bounded terminal " + name)
    shared._same(
        collector_root, token.collector_boundary.target_collector_root, "exact new collector root"
    )
    shared._same(
        learner_root, _record_path(content["target"]["learner_root"]), "exact new learner root"
    )


def _deployment_benchmark(
    manifest: Mapping[str, Any],
    token: AdmittedIncidentContinuation,
    *,
    pins: dict[Path, str],
) -> dict[str, Any]:
    """Actual physical recipe evidence; not an invented production-model binding."""
    from tools import verify_grouped_persistence_benchmark as verifier

    claim = shared._mapping(manifest.get("deployment_validation"), "fresh throughput receipt")
    _same(set(claim), {"kind", "report_path", "report_sha256", "proof"}, "throughput receipt keys")
    _same(
        claim.get("kind"),
        "tmrl_grouped_persistence_throughput_admission_v1",
        "explicit fresh benchmark admission",
    )
    report_path = _path(claim.get("report_path"))
    if not report_path.is_relative_to(target._root() / "dist"):
        raise shared.QRSACSmokeAuditError("real throughput report must stay project-owned")
    digest = shared._sha256_text(claim.get("report_sha256"), "fresh throughput report SHA")
    _pin(report_path, digest, pins)
    expected_tool = (
        Path(__file__).resolve().parents[2] / "tools/verify_grouped_persistence_benchmark.py"
    )
    if Path(verifier.__file__).resolve() != expected_tool:
        raise shared.QRSACSmokeAuditError("throughput verifier is not the executing pinned tool")
    actual = verifier.verify_benchmark(report_path, digest, project_root=target._root())
    recorded = shared._mapping(claim.get("proof"), "actual independent benchmark proof")
    actual_without_path, recorded_without_path = dict(actual), dict(recorded)
    shared._same(
        _path(actual_without_path.pop("report_path")), report_path, "actual benchmark path"
    )
    shared._same(
        _path(recorded_without_path.pop("report_path")), report_path, "recorded benchmark path"
    )
    _same(actual_without_path, recorded_without_path, "unchanged genuine throughput admission")
    report = _json(report_path)
    measured = shared._mapping(report["source_pins"]["runtime_source_sha256"], "measured17 closure")
    bound = token.to_payload()["runtime_source_sha256"]
    for name, measured_sha in measured.items():
        _same(bound.get(name), measured_sha, "fresh measured/executing dependency " + name)
    return {
        "report_path": str(report_path),
        "report_sha256": digest,
        "proof": actual,
        "recipe": "real_isolated_learner_real_fsync_real_ACK_real_fullsize_model_checkpoints",
        "v9_grant_hot_path_directly_benchmarked": False,
        "source_replay_rows": 65000,
        "benchmark_unchanged_migration_replay_rows": 40000,
        "exact_resumed65k_checkpoint_cost_proven_by_benchmark": False,
        "live25k_clean_drain_and_learning_still_required": True,
    }


def audit_qrsac_grouped_incident_continuation(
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
    expectations: GroupedIncidentContinuationExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    """Read-only completed-window proof; cannot authorize an infinite run or promote."""
    if type(expectations) is not GroupedIncidentContinuationExpectations:
        raise shared.QRSACSmokeAuditError("exact v9 expectations are required")
    expectations.__post_init__()
    _same(required_transition_schema_version, 2, "required raw transition schema")
    _same(required_recovery_evidence_schema_version, 2, "required recovery schema")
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
        (config_path, CONFIG_SHA),
        (bundle_path, BUNDLE_SHA),
        (admission_path, expected_admission_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        _pin(path, digest, pins)
    token = load_incident_continuation_admission(
        admission_path,
        expected_admission_sha256,
        expected_target_session_tag=expected_session_tag,
        consumer="learner",
    )
    content = validate_admitted_token(token)
    closure = _source_closure(token, pins=pins)
    manifest = _json(launch_manifest_path)
    _terminal_manifest(manifest, token, collector_root, learner_root)
    deployment = _deployment_benchmark(manifest, token, pins=pins)
    config = load_config(config_path)
    target._audit_target_algorithm(config)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=PARENT_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=IDENTITY_SHA256,
    )
    source_path = _record_path(SOURCE_LINUX)
    _pin(source_path, SOURCE_CHECKPOINT_SHA256, pins)
    source = _loaded(
        source_path,
        SOURCE_CHECKPOINT_SHA256,
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
    )
    _same(source.core_state_sha256, CORE_SHA, "actual incident FULL core")
    _same(state_digest(source.payload["learner"]["actor"]), ACTOR_SHA, "actual FULL source actor")
    _same(source.payload["replay"].get("size"), 65000, "complete65000 source replay")
    declaration = runtime_declaration(token)
    summaries: dict[str, dict[str, Any]] = {}
    terminal = shared._mapping(manifest.get("terminal_evidence"), "externally pinned terminal data")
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
        shared._same(_path(terminal.get(path_key)), path, "externally owned " + role)
        _pin(path, terminal.get(digest_key), pins)
        summaries[role] = _json(path)
        _same(
            summaries[role].get("grouped_incident_continuation"),
            declaration,
            "same genuine v9 runtime declaration",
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
        shared._same(_path(terminal.get(prefix + "_path")), path, "external standalone " + prefix)
        _pin(path, terminal.get(prefix + "_sha256"), pins)
    fresh_observed_ns = _runtime_fresh_gate(
        collector_root / "runtime-fresh-race-gate.json",
        token,
        pins=pins,
    )
    checkpoints = learner_root / "checkpoints"
    initial_watermark = shared._mapping(ready.get("initial_checkpoint"), "full initial watermark")
    initial_path = checkpoints / str(initial_watermark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoints or not initial_path.name.endswith("-resume-initial.pt"):
        raise shared.QRSACSmokeAuditError("initial full resume file is not in new generation")
    _pin(initial_path, initial_watermark.get("checkpoint_sha256"), pins)
    initial = shared._mapping(
        _torch().load(initial_path, map_location="cpu", weights_only=False), "verified full initial"
    )
    _initial_full_preservation(initial, source)
    events = collector_root / "collector-metrics/events.jsonl"
    shared._same(_path(terminal.get("collector_events_path")), events, "externally pinned events")
    _pin(events, terminal.get("collector_events_sha256"), pins)
    steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    stop = shared._mapping(summary.get("stop_checkpoint"), "new full final checkpoint")
    _same(manifest.get("stop_checkpoint"), stop, "unchanged actual terminal checkpoint receipt")
    final_path = _path(stop.get("path"))
    if final_path.parent != checkpoints or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final full checkpoint escaped its new generation")
    _pin(final_path, stop.get("sha256"), pins)
    final = _loaded(
        final_path,
        pins[final_path],
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
    )
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=steps,
        source_counters=source.payload["counters"],
        final_counters=final.payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    streams: list[tuple[TransitionRecord, ...]] = []
    retained: dict[str, Any] = {}
    policy = GroupedFullContinuationTransitionAuditPolicy(admitted=token)
    for role, root, rows in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        manifest_path = root / "transition-log-manifest.json"
        _pin(manifest_path, shared.file_sha256(manifest_path), pins)
        hello = SessionHello.from_payload(_json(manifest_path)["hello"])
        _same(hello.role, role, "retained stream role")
        policy.validate_hello(hello, SOURCE_CHAIN_SHA256)
        digests: set[str] = set()
        for row in rows:
            _same(
                row.get("bounded_transition_audit"),
                policy.declaration(hello),
                "actual v9 retention",
            )
            claim = shared._mapping(row.get("bounded_transition_audit_metadata"), "v9 metadata pin")
            _same(set(claim), {"filename", "role", "sha256"}, "v9 metadata keys")
            _same(claim.get("filename"), AUDIT_METADATA_FILENAME, "v9 only filename")
            _same(claim.get("role"), role, "v9 metadata role")
            digests.add(shared._sha256_text(claim.get("sha256"), "v9 metadata SHA"))
        if len(digests) != 1:
            raise shared.QRSACSmokeAuditError("continued metadata changed")
        metadata_sha = digests.pop()
        checked = verify_grouped_full_continuation_transition_audit(
            root,
            admitted=token,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final.transition_sha256,
        )
        streams.append(checked.records)
        retained[role] = checked.report
        _pin(root / AUDIT_METADATA_FILENAME, metadata_sha, pins)
        for row in checked.report["generations"]:
            _pin(root / row["filename"], row["sha256"], pins)
        shared._audit_empty_manifest(
            _json(manifest_path),
            role=role,
            expectations=expectations,
            final_chain=final.transition_sha256,
        )
    _same(
        [row.to_payload() for row in streams[0]],
        [row.to_payload() for row in streams[1]],
        "ordered25000 authenticated WAL streams identical",
    )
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
    )
    actor_rows = summary.get("actor_publication_history")
    if type(actor_rows) is not list or not 1 <= len(actor_rows) <= 5001:
        raise shared.QRSACSmokeAuditError("new physical actor history missing")
    actors = [ActorSnapshotMetadata.from_payload(row) for row in actor_rows]
    published = shared._mapping(collector.get("reserved_rng_custody"), "runtime grouped final")
    actual_counter = shared._integer(
        collector["collector_policy"]["sample_count"], "actual samples"
    )
    custody_expected = _ContinuationCustodyExpectations(
        identity_sha256=IDENTITY_SHA256,
        run_id=RUN_ID,
        lineage_id=LINEAGE_ID,
        migration_bundle_sha256=BUNDLE_SHA,
        parent_checkpoint_sha256=PARENT_CHECKPOINT_SHA256,
        initial_transition_id=SOURCE_TRANSITION_ID,
        initial_transition_sha256=SOURCE_CHAIN_SHA256,
        initial_sample_counter=55022,
        initial_generator_state_sha256=STATE_SHA,
        initial_training_updates=SOURCE_TRAINING_UPDATES,
        final_transition_id=ENDING_TRANSITION_ID,
        final_training_updates=SOURCE_TRAINING_UPDATES + 25000,
        final_sample_counter=actual_counter,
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
        fresh_gate_observed_ns=fresh_observed_ns,
    )
    marker_root = collector_root / "collector-rng"
    _same(
        sorted(path.name for path in marker_root.iterdir()),
        ["grouped-rng-v2-active.json"],
        "fresh marker-only old RNG root, no copied journal/rebind",
    )
    marker_path = marker_root / "grouped-rng-v2-active.json"
    _pin(marker_path, shared.file_sha256(marker_path), pins)
    marker = _json(marker_path)
    shared._same(
        _path(marker.pop("custody_root")),
        collector_root / "collector-rng-grouped-v2",
        "canonical marker custody path",
    )
    _same(
        marker,
        {
            "schema_version": 2,
            "kind": "grouped_rng_v2",
            "identity_sha256": IDENTITY_SHA256,
            "legacy_v2_is_final_state": False,
        },
        "honest fresh grouped marker",
    )
    proof["neutral_shutdown"] = _neutral_artifacts(
        collector_root=collector_root,
        collector=collector,
        events=events,
        pins=pins,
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
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "original_parent_checkpoint_sha256": PARENT_CHECKPOINT_SHA256,
        "source_production_run_success": False,
        "historical_failed_run_relabelled": False,
        "new_transitions": 25000,
        "ending_environment_steps": ENDING_TRANSITION_ID,
        "ending_training_updates": SOURCE_TRAINING_UPDATES + 25000,
        "final_checkpoint_path": str(final_path),
        "final_checkpoint_sha256": pins[final_path],
        "final_core_state_sha256": final.core_state_sha256,
        "diagnostic_only": True,
        "resume_eligible": False,
        "continuation_authorized": False,
        "promotable": False,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "policy_speed_improvement_claimed": False,
        "source65000_full_learning_state_preserved": True,
        "actor_freeze_restarted": False,
        "runtime_source_sha256": closure,
        "retained_transition_audit": retained,
        "authenticated_record_content": raw,
        "episode_boundaries": boundaries,
        "evidence": proof,
        "deployment_validation": deployment,
        "immutable_inputs": {
            str(path): {"sha256_before": digest, "sha256_after": digest, "unchanged": True}
            for path, digest in pins.items()
        },
        "target": content["target"],
    }
