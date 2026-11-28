"""Additional, version-specific custody checks for reserved collector RNG.

This is deliberately not a historical-audit replacement or a checkpoint loader.
The caller must obtain ``final_checkpoint`` from
``load_distributed_resume_checkpoint`` first. This helper rechecks its pinned
file and loaded core-state digest, then binds that state to the complete RNG
custody, authenticated transitions, and independently validated published actor
metadata. It never authorizes resume or claims physical action execution.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import stat
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.distributed_learner import DistributedResumeState, _core_state_digest
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.rng_reservation_store import (
    RESERVED_RNG_FINAL_KIND,
    ReservedRNGStoreError,
    verify_reserved_rng_session,
)

AUDIT_KIND = "tmrl_reserved_rng_final_custody_audit_v1"
SAMPLER = "portable_qrsac_joint_residual_v1_batch1_float32_cpu"
TORCH_VERSION = "2.9.1+cpu"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_MAX_JSON_BYTES = 4 * 1024 * 1024


class ReservedRNGAuditError(RuntimeError):
    """Final reserved-RNG custody is not established; do not authorize continuation."""


def _same(actual: Any, expected: Any, label: str) -> None:
    def equal(left: Any, right: Any) -> bool:
        if type(left) is not type(right):
            return False
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)):
            return len(left) == len(right) and all(
                equal(a, b) for a, b in zip(left, right, strict=True)
            )
        return bool(left == right)

    if not equal(actual, expected):
        raise ReservedRNGAuditError(f"{label} mismatch")


def _sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ReservedRNGAuditError(f"{label} must be lowercase SHA-256")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or not 0 <= value < 10**20:
        raise ReservedRNGAuditError(f"{label} must be a bounded nonnegative integer")
    return int(value)


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ReservedRNGAuditError(f"{label} must be an object")
    return value


def _file_sha(path: Path) -> str:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 0x400):
        raise ReservedRNGAuditError("audit input must be a regular non-reparse file")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, *, canonical: bool = True) -> dict[str, Any]:
    with path.open("rb") as handle:
        encoded = handle.read(_MAX_JSON_BYTES + 1)
    if not 0 < len(encoded) <= _MAX_JSON_BYTES:
        raise ReservedRNGAuditError("custody JSON exceeds its record bound")
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in items:
            if key in result:
                raise ReservedRNGAuditError("duplicate JSON evidence key")
            result[key] = item
        return result

    value = json.loads(encoded, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ReservedRNGAuditError("custody evidence must be a JSON object")
    normalized = canonical_json_bytes(value)  # Also rejects nonfinite values in runtime JSON.
    if canonical and normalized != encoded:
        raise ReservedRNGAuditError("custody evidence is not canonical JSON")
    return value


@dataclass(frozen=True, slots=True)
class ReservedRNGCustodyExpectations:
    identity_sha256: str
    run_id: str
    lineage_id: str
    migration_bundle_sha256: str
    parent_checkpoint_sha256: str
    initial_transition_id: int
    initial_transition_sha256: str
    initial_sample_counter: int
    initial_generator_state_sha256: str
    final_transition_id: int
    final_training_updates: int
    final_sample_counter: int
    final_generator_state_sha256: str
    final_checkpoint_sha256: str
    custody_final_sha256: str
    runtime_summary_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "identity_sha256", "migration_bundle_sha256", "parent_checkpoint_sha256",
            "initial_transition_sha256", "initial_generator_state_sha256",
            "final_generator_state_sha256", "final_checkpoint_sha256", "custody_final_sha256",
            "runtime_summary_sha256",
        ):
            _sha(getattr(self, name), name)
        for name in (
            "initial_transition_id", "initial_sample_counter", "final_transition_id",
            "final_training_updates", "final_sample_counter",
        ):
            _integer(getattr(self, name), name)
        for name in ("run_id", "lineage_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ReservedRNGAuditError(f"{name} must be a nonempty identifier")
        transitions = self.final_transition_id - self.initial_transition_id
        if not 0 < transitions <= 1_000_000 or (
            self.final_sample_counter - self.initial_sample_counter < transitions
        ):
            raise ReservedRNGAuditError("expected sample/transition boundaries are inconsistent")


def _checkpoint(
    state: DistributedResumeState, expected: ReservedRNGCustodyExpectations,
) -> str:
    if not isinstance(state, DistributedResumeState):
        raise ReservedRNGAuditError("a strictly loaded DistributedResumeState is required")
    _same(state.source_sha256, expected.final_checkpoint_sha256, "loaded checkpoint hash")
    _same(_file_sha(state.source_path), expected.final_checkpoint_sha256, "checkpoint file hash")
    payload = state.payload
    _same(payload.get("schema_version"), 2, "checkpoint schema")
    _same(payload.get("kind"), "distributed_final", "checkpoint kind")
    _same(payload.get("training_source"), "continued_pure_rl_policy", "checkpoint source")
    _same(payload.get("effective_device"), "cuda:0", "checkpoint device")
    identity = _mapping(payload.get("continuation_identity"), "checkpoint identity")
    _same(identity.get("sha256"), expected.identity_sha256, "checkpoint identity")
    runtime = _mapping(payload.get("distributed_runtime"), "checkpoint runtime")
    for key, value in {
        "schema_version": 2, "run_id": expected.run_id, "lineage_id": expected.lineage_id,
        "migration_bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
        "transition_id": expected.final_transition_id,
        "resume_eligible": True, "environment_temporal_state_restored": False,
    }.items():
        _same(runtime.get(key), value, "checkpoint runtime " + key)
    _same(state.source_runtime_schema_version, 2, "loaded runtime schema")
    status = _mapping(payload.get("status"), "checkpoint status")
    _same(status.get("interrupted"), False, "checkpoint interruption")
    reason = runtime.get("clean_stop_reason")
    if not isinstance(reason, str) or not reason:
        raise ReservedRNGAuditError("checkpoint clean stop reason is absent")
    _same(status.get("stopped_reason"), reason, "checkpoint stop reason")
    _same(state.clean_stop_reason, reason, "loaded checkpoint stop reason")
    lineage = _mapping(payload.get("lineage"), "checkpoint lineage")
    _same(lineage.get("parent_checkpoint_sha256"), expected.parent_checkpoint_sha256,
          "checkpoint lineage parent")
    service = _mapping(lineage.get("distributed_service"), "checkpoint distributed lineage")
    _same(service.get("run_id"), expected.run_id, "lineage run ID")
    _same(service.get("lineage_id"), expected.lineage_id, "lineage ID")
    counters = _mapping(payload.get("counters"), "checkpoint counters")
    _same(counters.get("environment_steps"), expected.final_transition_id, "checkpoint steps")
    _same(counters.get("training_updates"), expected.final_training_updates, "checkpoint updates")
    _same(state.environment_steps, expected.final_transition_id, "loaded steps")
    _same(state.training_updates, expected.final_training_updates, "loaded updates")
    learner = _mapping(payload.get("learner"), "checkpoint learner")
    replay = _mapping(payload.get("replay"), "checkpoint replay")
    for name in (
        "actor", "critic", "target_critic", "actor_optimizer", "critic_optimizer",
        "alpha_optimizer", "log_alpha", "numpy_random_state", "python_random_state",
        "torch_random_state",
    ):
        if name not in learner or learner[name] is None:
            raise ReservedRNGAuditError("checkpoint full learner state missing " + name)
    _same(learner.get("updates"), expected.final_training_updates, "learner update counter")
    _same(learner.get("observation_dim"), 106, "learner observation width")
    _same(learner.get("action_dim"), 3, "learner action width")
    _same(replay.get("total_inserted"), expected.final_transition_id, "materialized replay rows")
    if replay.get("rng_state") is None or replay.get("data") is None:
        raise ReservedRNGAuditError("checkpoint replay data/RNG state is missing")
    pending = _mapping(payload.get("n_step_accumulator"), "checkpoint n-step state")
    _same(pending.get("pending"), [], "clean checkpoint pending n-step tail")
    _same(state_digest(state.n_step_accumulator_state), state_digest(pending),
          "loaded n-step state")
    protected = payload.get("protected_success_replay")
    if protected is not None:
        protected = _mapping(protected, "protected replay")
    _same(state_digest(state.protected_success_state), state_digest(protected), "protected replay")
    generator = runtime.get("learner_gpu_generator_state")
    if generator is None:
        raise ReservedRNGAuditError("checkpoint learner RNG state is missing")
    core = _core_state_digest(learner, replay, generator, protected, pending)
    _same(runtime.get("core_state_sha256"), core, "recomputed full learning state")
    _same(state.core_state_sha256, core, "loaded full learning state")
    replay_config = _mapping(_mapping(payload.get("config"), "config").get("replay"), "replay")
    _same(replay_config.get("action_semantics"), "requested_command_v2", "sample action semantics")
    return core


def audit_reserved_rng_final_custody(
    root: str | Path,
    *,
    expectations: ReservedRNGCustodyExpectations,
    final_checkpoint: DistributedResumeState,
    transitions: Sequence[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
    runtime_summary_path: str | Path,
) -> dict[str, Any]:
    """Check reserved-v1 custody against independently authenticated run evidence.

    ``actor_history`` must come from the caller's validated published actor
    artifacts; unused publications are allowed, missing or contradictory used
    actors are not. All actual sample records, including unlinked/rejected ones,
    are checked. No models are loaded and no runtime state is mutated here.
    """
    try:
        return _audit(
            Path(root), expectations, final_checkpoint, transitions, actor_history,
            Path(runtime_summary_path),
        )
    except ReservedRNGAuditError:
        raise
    except (ReservedRNGStoreError, OSError, KeyError, TypeError, ValueError) as exc:
        raise ReservedRNGAuditError(f"reserved RNG final custody audit failed: {exc}") from exc


def _audit(
    root: Path, expected: ReservedRNGCustodyExpectations,
    checkpoint: DistributedResumeState, transitions: Sequence[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
    runtime_summary_path: Path,
) -> dict[str, Any]:
    if type(expected) is not ReservedRNGCustodyExpectations:
        raise ReservedRNGAuditError("explicit reserved RNG custody expectations are required")
    core = _checkpoint(checkpoint, expected)
    custody = verify_reserved_rng_session(root, expected.identity_sha256)
    _same(custody.get("kind"), RESERVED_RNG_FINAL_KIND, "reserved custody kind")
    _same(custody.get("final_sha256"), expected.custody_final_sha256, "custody final file hash")
    _same(custody.get("sample_counter"), expected.final_sample_counter, "final sampled counter")
    _same(custody.get("transition_id"), expected.final_transition_id, "final bound transition")
    _runtime_summary(runtime_summary_path, expected, custody)
    state = custody.get("generator_state")
    if type(state) is not bytes or not state:
        raise ReservedRNGAuditError("verified final full RNG state is missing")
    _same(hashlib.sha256(state).hexdigest(), expected.final_generator_state_sha256,
          "final full RNG state")
    header = _json(root / "session.json")
    _same(header.get("record_sha256"), custody["session_sha256"], "custody source header")
    _same(header.get("initial_sample_counter"), expected.initial_sample_counter, "source samples")
    _same(header.get("initial_transition_id"), expected.initial_transition_id, "source transition")
    _same(header.get("initial_transition_sha256"), expected.initial_transition_sha256,
          "source transition chain")
    initial = base64.b64decode(header["initial_state_b64"], validate=True)
    _same(hashlib.sha256(initial).hexdigest(), expected.initial_generator_state_sha256,
          "initial full RNG state")
    provenance = _mapping(header.get("provenance"), "custody provenance")
    _same(dict(provenance), {
        "bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
        "torch_version": TORCH_VERSION, "sampler": SAMPLER,
        "observation_dim": 106, "legacy_bootstrap_only": True,
    }, "reserved sampler/source provenance")

    actors: dict[int, dict[str, Any]] = {}
    previous_revision = -1
    for actor in actor_history:
        if not isinstance(actor, ActorSnapshotMetadata):
            raise ReservedRNGAuditError("published actor history metadata is invalid")
        payload = ActorSnapshotMetadata.from_payload(actor.to_payload()).to_payload()
        _same(payload["continuation_identity_sha256"], expected.identity_sha256, "actor identity")
        if actor.actor_revision <= previous_revision:
            raise ReservedRNGAuditError("published actor history is duplicated or unordered")
        if (actor.source_transition_id > expected.final_transition_id
                or actor.source_training_updates > expected.final_training_updates
                or actor.actor_revision > checkpoint.actor_revision):
            raise ReservedRNGAuditError("published actor source exceeds final checkpoint")
        actors[actor.actor_revision] = payload
        previous_revision = actor.actor_revision
    if not actors:
        raise ReservedRNGAuditError("published actor history is empty")
    used_revisions: set[int] = set()
    sampled_sources: list[tuple[int, int]] = []
    for index in range(expected.initial_sample_counter + 1, expected.final_sample_counter + 1):
        sample = _json(root / "samples" / f"{index:020d}.json")
        applied = _mapping(sample.get("applied_actor"), "sample actor")
        revision = _integer(applied.get("actor_revision"), "sample actor revision")
        _same(dict(applied), actors.get(revision), "sample versus published actor metadata")
        _same(len(sample["observation"]), 106, "sample observation width")
        used_revisions.add(revision)
        sampled_sources.append((index, applied["source_transition_id"]))

    count = expected.final_transition_id - expected.initial_transition_id
    _same(len(transitions), count, "authenticated transition count")
    _same(custody["link_count"], count, "custody transition link count")
    previous_sha = expected.initial_transition_sha256
    bound_samples: list[int] = []
    for index, transition in enumerate(transitions, start=expected.initial_transition_id + 1):
        if not isinstance(transition, TransitionRecord):
            raise ReservedRNGAuditError("authenticated TransitionRecord evidence is required")
        transition.verify_content_hash()
        _same(transition.transition_id, index, "transition ordering")
        _same(transition.collector_session_id, expected.run_id, "transition run ID")
        _same(transition.previous_transition_sha256, previous_sha, "transition predecessor")
        link = _json(root / "links" / f"{index:020d}.json")
        _same(canonical_json_bytes(link["transition"]),
              canonical_json_bytes(transition.to_payload()),
              "external authenticated transition versus custody link")
        bound_samples.append(link["sample_index"])
        previous_sha = transition.content_sha256
    for sample_index, source_transition in sampled_sources:
        # A new action cannot come from learning its own (not-yet-generated)
        # transition, even if an internally resealed custody chain says so.
        preceding_transition = expected.initial_transition_id + bisect_left(
            bound_samples, sample_index,
        )
        if source_transition > preceding_transition:
            raise ReservedRNGAuditError("sample actor was trained on a future transition")
    _same(custody["transition_sha256"], previous_sha, "custody final transition chain")
    runtime = checkpoint.payload["distributed_runtime"]
    _same(runtime.get("transition_sha256"), previous_sha, "checkpoint final transition chain")
    _same(checkpoint.transition_sha256, previous_sha, "loaded final transition chain")
    final_counter = transitions[-1].collector
    for name in ("episodes_started", "episodes_completed", "automatic_resets", "finishes"):
        _same(checkpoint.payload["counters"].get(name), getattr(final_counter, name),
              "checkpoint final collector " + name)
        _same(getattr(checkpoint, name), getattr(final_counter, name), "loaded collector " + name)
    _same(custody["applied_actor"], actors[max(used_revisions)], "final sampled actor")
    checked_again = verify_reserved_rng_session(root, expected.identity_sha256)
    _same(checked_again, custody, "immutable custody through audit")
    _same(_file_sha(checkpoint.source_path), expected.final_checkpoint_sha256,
          "immutable checkpoint through audit")
    _same(_checkpoint(checkpoint, expected), core, "immutable loaded core state through audit")
    _same(_file_sha(runtime_summary_path), expected.runtime_summary_sha256,
          "immutable runtime summary through audit")
    return {
        "schema_version": 1, "kind": AUDIT_KIND, "ok": True,
        "rng_persistence_mode": "reserved_rng_v1", "run_id": expected.run_id,
        "lineage_id": expected.lineage_id, "identity_sha256": expected.identity_sha256,
        "checkpoint_sha256": expected.final_checkpoint_sha256,
        "checkpoint_core_state_sha256": core, "custody_final_sha256": expected.custody_final_sha256,
        "runtime_summary_sha256": expected.runtime_summary_sha256,
        "transition_id": expected.final_transition_id, "transition_sha256": previous_sha,
        "transition_count": count, "sample_counter": expected.final_sample_counter,
        "sample_count": custody["sample_count"],
        "sampled_unlinked_count": custody["sampled_unlinked_count"],
        "unused_reserved_count": custody["unused_reserved_count"],
        "generator_state_sha256": expected.final_generator_state_sha256,
        "generator_state_bytes": len(state), "used_actor_revisions": sorted(used_revisions),
        "bound_sample_indices": bound_samples,
        "published_actor_history_sha256": hashlib.sha256(
            canonical_json_bytes(list(actors.values())),
        ).hexdigest(),
        "actual_last_sampled_state_verified": True,
        "unused_reservations_counted_as_samples": False,
        "all_authenticated_transitions_linked": True,
        "full_checkpoint_core_state_verified": True,
        "automatic_resume_authorized": False, "physical_execution_proven": False,
    }


def _runtime_summary(
    path: Path, expected: ReservedRNGCustodyExpectations, custody: Mapping[str, Any],
) -> None:
    """Reject a late custody final that the runtime never certified as clean."""
    _same(_file_sha(path), expected.runtime_summary_sha256, "runtime summary file hash")
    runtime = _json(path, canonical=False)
    for key, value in {
        "schema_version": 1, "ok": True, "pure_rl": True,
        "manual_or_demonstration_data": False, "run_id": expected.run_id,
        "lineage_id": expected.lineage_id, "distributed_identity_sha256": expected.identity_sha256,
        "migration_bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
    }.items():
        _same(runtime.get(key), value, "runtime summary " + key)
    final = _mapping(runtime.get("reserved_rng_custody"), "runtime-published RNG final")
    for key, value in custody.items():
        if key not in {"generator_state", "final_path"}:
            _same(final.get(key), value, "runtime-published RNG final " + key)
    policy = _mapping(runtime.get("collector_policy"), "runtime policy")
    for key, value in {
        "healthy": True, "failure_type": None, "sample_count": expected.final_sample_counter,
        "rng_persistence_mode": "reserved_rng_v1", "rng_evidence_pending": 0,
        "rng_reservations_ready": 0,
    }.items():
        _same(policy.get(key), value, "runtime policy " + key)
    summary = _mapping(runtime.get("summary"), "runtime collection summary")
    count = expected.final_transition_id - expected.initial_transition_id
    for key, value in {
        "interrupted": False, "starting_environment_steps": expected.initial_transition_id,
        "run_environment_steps": count, "environment_steps": expected.final_transition_id,
        "first_transition_id": expected.initial_transition_id + 1,
        "last_transition_id": expected.final_transition_id,
        "last_transition_sha256": custody["transition_sha256"],
    }.items():
        _same(summary.get(key), value, "runtime collection " + key)
    if summary.get("stopped_reason") not in {
        "max_environment_steps", "max_episodes", "operator_graceful_stop",
    }:
        raise ReservedRNGAuditError("runtime collection did not stop successfully")
    if _integer(summary.get("environment_closed_monotonic_ns"), "environment close time") == 0:
        raise ReservedRNGAuditError("runtime environment close evidence is absent")
    for transport in (
        _mapping(runtime.get("collector_transport"), "runtime transport"),
        _mapping(summary.get("transport"), "summary transport"),
    ):
        for key, value in {
            "healthy": True, "cleanly_stopped": True, "connected": False,
            "worker_failure_type": None, "persistence_mode": "background_wal_v1",
            "queue_depth": 0, "inflight": 0, "volatile_pending": 0,
            "transport_accepted_lag": 0, "transport_checkpoint_lag": 0,
            "submitted_through": expected.final_transition_id,
            "spool_accepted_through": expected.final_transition_id,
            "spool_checkpointed_through": expected.final_transition_id,
            "learner_accepted_through": expected.final_transition_id,
        }.items():
            _same(transport.get(key), value, "runtime transport " + key)
    neutral = _mapping(runtime.get("immediate_neutral_proof"), "runtime neutral proof")
    _same(neutral.get("ok"), True, "runtime neutral proof")
    if _integer(neutral.get("frames"), "neutral frames") < 1:
        raise ReservedRNGAuditError("neutral telemetry proof has no frames")
    for name in ("max_abs_steer", "max_gas", "max_brake"):
        value = neutral.get(name)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 0.001):
            raise ReservedRNGAuditError("neutral telemetry proof contains non-neutral controls")
