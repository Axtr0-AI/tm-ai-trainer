"""Read-only whole-window proof for the fresh, explicitly typed soft-return arms.

No historical continuation is reinterpreted. A successful report establishes saved
data/runtime integrity only, never performance, game-origin authentication or
permission to promote, resume or run indefinitely.
"""

from __future__ import annotations

import copy
import hashlib
import json
import stat
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

import numpy as np

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, SessionHello, TransitionRecord
from tmrl_speedrun.bounded_transition_audit import verify_soft_return_pair_transition_audit
from tmrl_speedrun.config import ProjectConfig, load_config, normalized_algorithm_config
from tmrl_speedrun.distributed_learner import PolicyGuardDiagnostics, _core_state_digest
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import FreshRaceIdentityGate
from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _record_path
from tmrl_speedrun.qrsac_soft_return_pair_migration import (
    SOURCE_CHECKPOINT_SHA256,
    TARGETS,
    ZERO_CHAIN_SHA256,
    _preserve_global_rng,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.soft_return_pair_validation import (
    SOFT_RETURN_PAIR_METADATA_FILENAME,
    evaluation_gates,
    grouped_custody_max_bytes,
    soft_return_pair_declaration,
)

AUDIT_KIND = "qrsac_soft_return_pair_whole_validation_audit_v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FIELDS = {
    "observations",
    "actions",
    "rewards",
    "next_observations",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
}


def _same(actual: Any, expected: Any, context: str) -> None:
    if isinstance(actual, Path) and isinstance(expected, Path):
        actual, expected = str(actual), str(expected)
    if isinstance(actual, set) and isinstance(expected, set):
        actual, expected = sorted(actual), sorted(expected)
    if state_digest(actual) != state_digest(expected):
        raise shared.QRSACSmokeAuditError("soft-return " + context + " mismatch")


def _pin(path: Path, pins: dict[Path, str], expected: str | None = None) -> str:
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or path.is_symlink()
        or before.st_nlink != 1
        or getattr(before, "st_file_attributes", 0) & 0x400
    ):
        raise shared.QRSACSmokeAuditError("regular non-aliased audit file required: " + str(path))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.lstat()
    for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_nlink"):
        _same(getattr(before, field), getattr(after, field), "unchanged file identity " + str(path))
    if expected is not None:
        _same(
            digest, shared._sha256_text(expected, "expected file digest"), "input SHA " + str(path)
        )
    if path in pins:
        _same(digest, pins[path], "immutable re-read " + str(path))
    pins[path] = digest
    return digest


def _json(path: Path, pins: dict[Path, str], expected: str | None = None) -> dict[str, Any]:
    _pin(path, pins, expected)
    if not 0 < path.stat().st_size <= 16 * 1024 * 1024:
        raise shared.QRSACSmokeAuditError("bounded JSON input required")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise shared.QRSACSmokeAuditError("duplicate JSON evidence key")
            result[key] = value
        return result

    value = json.loads(
        path.read_bytes(), object_pairs_hook=pairs, parse_constant=shared._reject_json_constant
    )
    _pin(path, pins)
    return shared._mapping(value, str(path))


@dataclass(frozen=True, slots=True)
class SoftReturnExpectations(shared.SmokeExpectations):
    new_steps: int = 5200

    def __post_init__(self) -> None:
        evaluation_gates(self.new_steps)
        _same(self.starting_environment_steps, 0, "fresh event environment origin")
        _same(self.starting_training_updates, 0, "fresh event update origin")
        _same(self.chain_anchor_sha256, ZERO_CHAIN_SHA256, "fresh event chain")

    @property
    def ending_training_updates(self) -> int:
        return self.new_steps - 32


def _storage(value: Any, dtype: Any, context: str) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(value, dtype=dtype)
    if result.dtype.kind == "f" and not np.isfinite(result).all():
        raise shared.QRSACSmokeAuditError("nonfinite storage representation: " + context)
    return result


def _raw_row(record: TransitionRecord) -> dict[str, Any]:
    return {
        "observations": record.observation,
        "actions": record.replay_action,
        "rewards": record.reward,
        "next_observations": record.next_observation,
        "terminated": record.terminated,
        "truncated": record.truncated,
        "n_steps": 1,
        "reward_components": [record.reward_components[name] for name in REWARD_COMPONENTS],
    }


def _arrays(rows: Sequence[Mapping[str, Any]], observation_dim: int = 106) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for name in _FIELDS:
        dtype = (
            np.bool_
            if name in {"terminated", "truncated"}
            else (np.uint8 if name == "n_steps" else np.float32)
        )
        values = [row[name] for row in rows]
        shape = (
            (len(rows), observation_dim)
            if name in {"observations", "next_observations"}
            else (len(rows), 3)
            if name == "actions"
            else (len(rows), len(REWARD_COMPONENTS))
            if name == "reward_components"
            else (len(rows),)
        )
        result[name] = _storage(values, dtype, name).reshape(shape)
    return result


def _compare_arrays(
    actual: Mapping[str, Any], expected: Mapping[str, np.ndarray], label: str
) -> None:
    _same(set(actual), _FIELDS, label + " array inventory")
    for name, value in expected.items():
        observed = actual[name]
        if (
            not isinstance(observed, np.ndarray)
            or observed.dtype != value.dtype
            or observed.shape != value.shape
            or not np.array_equal(observed, value)
        ):
            raise shared.QRSACSmokeAuditError(label + " exact physical array mismatch: " + name)


def _authenticated_records(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    final: Mapping[str, Any],
    *,
    run_id: str,
) -> dict[str, Any]:
    _same(len(records), len(steps), "raw/event count")
    previous, starts, resets, completed, finishes = ZERO_CHAIN_SHA256, 0, 0, 0, 0
    best_time: int | None = None
    best_progress = 0.0
    closed = False
    times: list[dict[str, int]] = []
    for offset, (record, step) in enumerate(zip(records, steps, strict=True)):
        record.verify_content_hash()
        for actual, expected in (
            (record.schema_version, 2),
            (record.collector_session_id, run_id),
            (record.transition_id, offset + 1),
            (record.previous_transition_sha256, previous),
            (record.transition_id, step.transition_id),
            (record.content_sha256, step.content_sha256),
            (record.previous_transition_sha256, step.previous_sha256),
            (record.replay_action, step.replay_action),
            (record.replay_action, step.requested_action),
            (record.reward, step.reward),
            (record.reward_components, step.reward_components),
            (record.terminated, step.terminated),
            (record.truncated, step.truncated),
            (record.terminal_reason, step.reason),
            (record.collector.episodes_started, step.episode),
            (record.collector.environment_steps, offset + 1),
        ):
            _same(actual, expected, "authenticated full body/event binding")
        _same(len(record.observation), 106, "raw observation106")
        _same(len(record.next_observation), 106, "raw next observation106")
        _arrays(
            [_raw_row(record)]
        )  # Validate every raw float32 representation, not only n-step sums.
        if step.rich_input is None:
            raise shared.QRSACSmokeAuditError("authenticated rich-input event missing")
        for value, expected in (
            (record.next_observation[68:71], step.rich_input),
            (record.next_observation[103:106], step.executed_action),
        ):
            if not np.allclose(value, expected, rtol=0, atol=1e-6):
                raise shared.QRSACSmokeAuditError("current observed input/action channels differ")
        if offset and steps[offset - 1].episode == step.episode:
            prior = steps[offset - 1]
            if prior.rich_input is None:
                raise shared.QRSACSmokeAuditError("prior rich input missing")
            for value, expected in (
                (record.observation[68:71], prior.rich_input),
                (record.observation[103:106], prior.executed_action),
                (record.next_observation[15:18], prior.rich_input),
                (record.next_observation[50:53], prior.executed_action),
            ):
                if not np.allclose(value, expected, rtol=0, atol=1e-6):
                    raise shared.QRSACSmokeAuditError("adjacent input/action history differs")
        if offset >= 2 and steps[offset - 2].episode == step.episode:
            prior = steps[offset - 2]
            if prior.rich_input is None:
                raise shared.QRSACSmokeAuditError("older rich input missing")
            for value, expected in (
                (record.observation[15:18], prior.rich_input),
                (record.observation[50:53], prior.executed_action),
            ):
                if not np.allclose(value, expected, rtol=0, atol=1e-6):
                    raise shared.QRSACSmokeAuditError("older input/action history differs")
        ds = record.collector.episodes_started - starts
        dr = record.collector.automatic_resets - resets
        if ds:
            if ds != 1 or dr != 1 or (offset and not closed):
                raise shared.QRSACSmokeAuditError("unexpected reset or incomplete race generation")
            closed = False
        elif dr != 0 or closed or offset == 0:
            raise shared.QRSACSmokeAuditError("unproven initial/reopened episode generation")
        boundary = record.terminated or record.truncated
        completed += int(boundary)
        current_time = record.episode_finish_time_ms
        if current_time is not None:
            finishes += 1
            best_time = current_time if best_time is None else min(best_time, current_time)
            times.append(
                {
                    "transition_id": record.transition_id,
                    "episode": step.episode,
                    "episode_finish_time_ms": current_time,
                }
            )
        for actual, expected in (
            (record.collector.episodes_completed, completed),
            (record.collector.finishes, finishes),
            (record.collector.best_finish_time_ms, best_time),
        ):
            _same(actual, expected, "authenticated episode/own-time watermark")
        if record.collector.best_progress_m < best_progress:
            raise shared.QRSACSmokeAuditError("authenticated best progress regressed")
        starts, resets, best_progress = (
            record.collector.episodes_started,
            record.collector.automatic_resets,
            record.collector.best_progress_m,
        )
        previous, closed = record.content_sha256, boundary
    counters = final["counters"]
    for key, counter_value in {
        "environment_steps": len(records),
        "episodes_started": starts,
        "episodes_completed": completed,
        "automatic_resets": resets,
        "finishes": finishes,
    }.items():
        _same(counters.get(key), counter_value, "final authenticated counter " + key)
    _same(
        final["achievements"],
        {"best_progress_m": best_progress, "best_finish_time_ms": best_time},
        "final own achievements",
    )
    _same(final["distributed_runtime"]["transition_sha256"], previous, "final full body chain")
    return {
        "records": len(records),
        "schema_version": 2,
        "all_body_hashes_verified": True,
        "full_event_content_bound": True,
        "all_rich106_history_channels_bound": True,
        "terminal_own_finish_times": times,
        "unexpected_resets": 0,
        "network_hmac_independently_redecoded": False,
        "raw_game_telemetry_authentication_claimed": False,
    }


def _audit_replay(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    *,
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
    horizon: int,
    gamma: float,
    eligible_episode_ids: Sequence[int],
    warmup: int = 32,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Independent math and sampler-counter reconstruction; fresh rings never wrap here."""
    if horizon not in {1, 5} or not records or len(records) != len(steps):
        raise shared.QRSACSmokeAuditError(
            "declared paired horizon and complete raw window required"
        )
    before, after = initial["replay"], final["replay"]
    capacity = before["capacity"]
    if len(records) > capacity:
        raise shared.QRSACSmokeAuditError("fresh bounded proof cannot overwrite its main ring")
    for key, value in {"size": 0, "position": 0, "total_inserted": 0}.items():
        _same(before[key], value, "empty source main " + key)
    expected_rows: list[dict[str, Any]] = []
    for offset, (_, reward, components, n, terminated, truncated) in enumerate(
        shared._expected_n_step_rows(steps, gamma=gamma, n_step=horizon)
    ):
        row = _raw_row(records[offset])
        row.update(
            rewards=reward,
            reward_components=[components[name] for name in REWARD_COMPONENTS],
            next_observations=records[offset + n - 1].next_observation,
            n_steps=n,
            terminated=terminated,
            truncated=truncated,
        )
        expected_rows.append(row)
    _compare_arrays(after["data"], _arrays(expected_rows), "main n-step")
    for key, value in {
        "capacity": capacity,
        "size": len(records),
        "position": len(records) % capacity,
        "total_inserted": len(records),
        "component_names": tuple(REWARD_COMPONENTS),
        "observation_dim": 106,
        "action_dim": 3,
        "storage_dtype": "float32",
        "schema_version": 2,
    }.items():
        _same(after[key], value, "final main " + key)
    protected_before, protected_after = (
        initial["protected_success_replay"],
        final["protected_success_replay"],
    )
    for key, protected_value in {
        "schema_version": 1,
        "kind": "protected_success_replay",
        "samples_per_batch": 4,
    }.items():
        _same(protected_after[key], protected_value, "protected raw FIFO " + key)
        _same(protected_before[key], protected_value, "source protected " + key)
    _same(protected_after["capacity"], protected_before["capacity"], "protected unchanged capacity")
    main_rng = np.random.default_rng()
    main_rng.bit_generator.state = copy.deepcopy(before["rng_state"])
    protected_rng = np.random.default_rng()
    protected_rng.bit_generator.state = copy.deepcopy(protected_before["replay"]["rng_state"])
    protected_capacity = protected_before["capacity"]
    retained: deque[list[TransitionRecord]] = deque()
    retained_size, archived, archived_rows, updates, inserted = 0, 0, 0, 0, 0
    main_only, mixed = 0, 0
    candidate: list[TransitionRecord] = []
    pending: deque[TransitionRecord] = deque()
    eligible = set(eligible_episode_ids)
    seen: set[int] = set()
    for offset, record in enumerate(records, start=1):
        if pending and pending[-1].collector.episodes_started != record.collector.episodes_started:
            inserted += len(pending)
            pending.clear()
        pending.append(record)
        if record.terminated or record.truncated:
            inserted += len(pending)
            pending.clear()
        elif len(pending) >= horizon:
            pending.popleft()
            inserted += 1
        if (
            candidate
            and candidate[-1].collector.episodes_started != record.collector.episodes_started
        ):
            candidate = []
        candidate.append(record)
        if record.terminated or record.truncated:
            episode = record.collector.episodes_started
            if episode in eligible:
                if (
                    episode in seen
                    or record.terminal_reason != "finish"
                    or record.episode_finish_time_ms is None
                ):
                    raise shared.QRSACSmokeAuditError("duplicate/invalid protected success")
                seen.add(episode)
                incoming = len(candidate)
                if incoming > protected_capacity:
                    raise shared.QRSACSmokeAuditError("protected episode exceeds capacity")
                while retained and retained_size + incoming > protected_capacity:
                    retained_size -= len(retained.popleft())
                retained.append(candidate)
                retained_size += incoming
                archived += 1
                archived_rows += incoming
            candidate = []
        desired = max(0, offset - warmup)
        while inserted >= batch_size and updates < desired:
            protected_count = 4 if retained_size >= 4 else 0
            main_rng.integers(0, inserted, size=batch_size - protected_count)
            if protected_count:
                protected_rng.integers(0, retained_size, size=protected_count)
                mixed += 1
            else:
                main_only += 1
            updates += 1
    _same(seen, eligible, "all complete authenticated protected episodes")
    _same(updates, len(records) - warmup, "actual update dose including warmup")
    _same(after["rng_state"], main_rng.bit_generator.state, "main sampler RNG schedule")
    protected_rows = [_raw_row(record) for episode in retained for record in episode]
    _compare_arrays(
        protected_after["replay"]["data"], _arrays(protected_rows), "protected raw FIFO"
    )
    for key, protected_metadata in {
        "successful_episodes_archived": archived,
        "successful_transitions_archived": archived_rows,
        "retained_episode_lengths": [len(episode) for episode in retained],
    }.items():
        _same(protected_after[key], protected_metadata, "protected complete episode " + key)
    for key, value in {
        "size": retained_size,
        "position": retained_size % protected_capacity,
        "total_inserted": archived_rows,
        "capacity": protected_capacity,
    }.items():
        _same(protected_after["replay"][key], value, "protected replay " + key)
    _same(
        protected_after["replay"]["rng_state"],
        protected_rng.bit_generator.state,
        "protected sampler RNG exact4of32",
    )
    return {
        "rows": len(records),
        "main_n_step": horizon,
        "main_physical_arrays_exact": True,
        "terminal_and_final_interrupted_tails_verified": True,
        "horizon_counts": dict(Counter(row["n_steps"] for row in expected_rows)),
        "protected_raw_n_step": 1,
        "protected_complete_fifo_episodes": archived,
        "protected_rows_archived": archived_rows,
        "protected_rows_retained": retained_size,
        "main_only_batches": main_only,
        "mixed_batches": mixed,
        "protected_samples_per_mixed_batch": 4,
        "total_batch_size": batch_size,
        "main_and_protected_sampler_rng_schedule_verified": True,
        "individual_sample_indices_were_not_logged": True,
        "actual_updates": updates,
    }


def _checkpoint(
    path: Path,
    digest: str,
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_sha: str,
    run_id: str,
    env: int,
    updates: int,
    kind: str,
    pins: dict[Path, str],
) -> dict[str, Any]:
    _pin(path, pins, digest)
    with _preserve_global_rng():
        payload = shared._mapping(
            _torch().load(path, map_location="cpu", weights_only=False), "typed full checkpoint"
        )
        for key, value in {
            "schema_version": 2,
            "kind": kind,
            "training_source": "continued_pure_rl_policy",
            "effective_device": "cuda:0",
        }.items():
            _same(payload.get(key), value, "checkpoint " + key)
        _same(
            payload["continuation_identity"],
            bundle.distributed_continuation_identity,
            "checkpoint map/config identity",
        )
        _same(payload["counters"]["environment_steps"], env, "checkpoint environment dose")
        _same(payload["counters"]["training_updates"], updates, "checkpoint update dose")
        learner_state = shared._mapping(payload["learner"], "full learner")
        _same(learner_state["updates"], updates, "learner actual updates")
        _same(
            normalized_algorithm_config(learner_state["config"]),
            normalized_algorithm_config(bundle.migrated_checkpoint["learner"]["config"]),
            "unchanged learning algorithm",
        )
        portable = copy.deepcopy(learner_state)
        portable["config"]["device"] = "cpu"
        learner = SACLearner(
            106,
            replace(config.algorithm, device="cpu"),
            seed=config.experiment.seed,
            policy_guard=config.policy_guard,
        )
        learner.load_state_dict(portable)  # Strict dimensions, finite tensors, optimizers and RNG.
        runtime = shared._mapping(payload["distributed_runtime"], "checkpoint runtime")
        accumulator = NStepAccumulator(
            n_step=config.algorithm.n_step,
            gamma=config.algorithm.gamma,
            observation_dim=106,
            action_dim=3,
            component_names=REWARD_COMPONENTS,
        )
        accumulator.load_state_dict(copy.deepcopy(payload["n_step_accumulator"]))
        for key, value in {
            "schema_version": 2,
            "run_id": run_id,
            "lineage_id": bundle.provenance["branch"]["target_lineage_id"],
            "migration_bundle_sha256": bundle_sha,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "transition_id": env,
            "service_generation": 0,
            "resume_parent_checkpoint_sha256": None,
            "resume_parent_transition_id": None,
            "resume_parent_transition_sha256": None,
            "environment_temporal_state_restored": False,
        }.items():
            _same(runtime.get(key), value, "fresh checkpoint runtime " + key)
        _same(
            runtime["learner_gpu_rng_derivation"],
            bundle.learner_gpu_rng.to_state_dict(),
            "fresh learner RNG split",
        )
        _same(
            runtime["collector_action_rng_derivation"],
            bundle.collector_action_rng.to_state_dict(),
            "fresh collector RNG split",
        )
        generator = runtime["learner_gpu_generator_state"]
        torch = _torch()
        if (
            not torch.is_tensor(generator)
            or generator.dtype != torch.uint8
            or generator.ndim != 1
            or generator.numel() == 0
        ):
            raise shared.QRSACSmokeAuditError("full backend-native learner RNG is absent")
        _same(
            runtime["core_state_sha256"],
            _core_state_digest(
                learner_state,
                payload["replay"],
                generator,
                payload["protected_success_replay"],
                payload["n_step_accumulator"],
            ),
            "full core digest",
        )
        _same(
            payload["lineage"]["root_checkpoint_sha256"],
            SOURCE_CHECKPOINT_SHA256,
            "own-policy new lineage root",
        )
        _same(
            payload["lineage"]["parent_checkpoint_sha256"],
            SOURCE_CHECKPOINT_SHA256,
            "own-policy lineage parent",
        )
        _same(
            payload["lineage"]["parent_counters"],
            bundle.migrated_checkpoint["counters"],
            "ZERO lineage counter origin",
        )
        _same(payload["lineage"]["generation"], 1, "new first service lineage")
        _same(
            payload["lineage"]["substrate_migration"]["kind"],
            bundle.kind,
            "typed lineage migration",
        )
        _same(
            payload["normalization"],
            bundle.migrated_checkpoint["normalization"],
            "unchanged fixed normalization",
        )
        _same(
            payload["environment_state"],
            bundle.migrated_checkpoint["environment_state"],
            "fresh non-restorable environment boundary",
        )
    _pin(path, pins)
    return payload


def _gpu(ready: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    saved = shared._mapping(ready.get("gpu"), "saved native GPU attestation")
    _same(summary.get("gpu"), saved, "same native GPU attestation throughout run")
    for key, value in {
        "backend": "rocm",
        "cuda_api_available": True,
        "device_index": 0,
        "architecture": "gfx1100",
        "parameter_devices": ["cuda:0"],
        "update_generator_device": "cuda:0",
        "probe_device": "cuda:0",
        "probe_result": 1240.0,
        "silent_cpu_fallback": False,
    }.items():
        _same(saved.get(key), value, "saved GPU " + key)
    if "7900 XTX" not in str(saved.get("device_name")):
        raise shared.QRSACSmokeAuditError("saved GPU is not RX 7900 XTX")
    shared._integer(saved.get("allocated_bytes"), "native allocation", minimum=1)
    return {
        "saved_native_rocm_probe_verified": True,
        "architecture": "gfx1100",
        "device_name": saved["device_name"],
        "auditor_executed_native_probe": False,
    }


def _adam_steps(value: Mapping[str, Any], expected: int, context: str) -> None:
    states = shared._mapping(value.get("state"), context + " states")
    if expected == 0:
        _same(states, {}, context + " empty frozen moments")
        return
    if not states:
        raise shared.QRSACSmokeAuditError(context + " learned optimizer state absent")
    _same(
        set(states),
        {parameter for group in value["param_groups"] for parameter in group["params"]},
        context + " complete registered parameter moments",
    )
    for state in states.values():
        raw = state["step"]
        step = float(raw.item()) if _torch().is_tensor(raw) else shared._finite(raw, "Adam step")
        _same(step, float(expected), context + " exact accepted step count")


def _learning(
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
    bundle: DistributedMigrationBundle,
    summary: Mapping[str, Any],
    *,
    expected_updates: int,
) -> dict[str, Any]:
    for key in (
        "learner",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
        "normalization",
        "environment_state",
    ):
        _same(initial[key], bundle.migrated_checkpoint[key], "exact initial fresh " + key)
    _same(
        initial["distributed_runtime"]["transition_sha256"],
        ZERO_CHAIN_SHA256,
        "initial ZERO transition chain",
    )
    for key in ("anchor_start_updates", "unfreeze_update", "reference_actor", "config"):
        _same(
            final["learner"]["policy_guard"][key],
            initial["learner"]["policy_guard"][key],
            "unchanged initial freeze/reference " + key,
        )
    _same(initial["learner"]["policy_guard"]["anchor_start_updates"], 0, "zero freeze anchor")
    _same(
        initial["learner"]["policy_guard"]["unfreeze_update"], 5000, "actual-update freeze boundary"
    )
    diagnostics = PolicyGuardDiagnostics.from_state_dict(
        final["distributed_runtime"]["policy_guard_diagnostics"]
    )
    start_diagnostics = PolicyGuardDiagnostics.from_state_dict(
        initial["distributed_runtime"]["policy_guard_diagnostics"]
    )
    _same(
        start_diagnostics.to_state_dict(),
        PolicyGuardDiagnostics().to_state_dict(),
        "fresh policy diagnostics",
    )
    metrics = shared._mapping(summary.get("learner"), "final learner summary")
    for key, value in diagnostics.to_snapshot_fields().items():
        _same(metrics.get(key), value, "checkpoint/summary guard " + key)
    attempts = shared._actor_updates_in_window(
        starting_updates=0, ending_updates=expected_updates, freeze_boundary=5000, interval=4
    )
    guard = shared._audit_exploration_guard_counters(
        learner=metrics,
        source=start_diagnostics,
        scheduled_attempts=attempts,
        new_steps=expected_updates,
        maximum_step_kl=0.001,
    )
    accepted = diagnostics.actor_updates_applied
    for key, count in (
        ("actor_optimizer", accepted),
        ("alpha_optimizer", accepted),
        ("critic_optimizer", expected_updates),
    ):
        _same(
            final["learner"][key]["param_groups"],
            initial["learner"][key]["param_groups"],
            "unchanged optimizer learning rate/settings " + key,
        )
        _adam_steps(final["learner"][key], count, key)
    _same(final["learner"]["updates"], expected_updates, "all actual updates")
    if state_digest(initial["distributed_runtime"]["learner_gpu_generator_state"]) == state_digest(
        final["distributed_runtime"]["learner_gpu_generator_state"]
    ):
        raise shared.QRSACSmokeAuditError("learner GPU update RNG never advanced")
    last = shared._mapping(summary.get("latest_step"), "last learner step")
    _same(last.get("training_updates"), expected_updates, "latest actual update count")
    for key, value in shared._mapping(last.get("last_metrics"), "last metrics").items():
        if type(value) in {int, float}:
            shared._finite(value, "last metric " + key)
    return {
        "initial_full_learning_state_exact": True,
        "source_actor_alpha_only": True,
        "all_other_initial_learning_state_fresh": True,
        "actual_updates": expected_updates,
        "freeze_anchor": 0,
        "unfreeze_actual_update": 5000,
        "actor_and_alpha_optimizer_steps_equal_accepted_updates": True,
        "actor_step_kl_guard": guard,
        "backend_rng_split_pins_verified": True,
        "initial_gpu_backend_seed_instantiation_attested_by_pinned_producer": True,
    }


def _custody(
    root: Path,
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_sha: str,
    collector: Mapping[str, Any],
    summary: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    declaration: Mapping[str, Any],
    fresh_gate: Mapping[str, Any],
    steps: int,
) -> dict[str, Any]:
    context = grouped._context(root, bundle.distributed_continuation_identity["sha256"])
    for key, value in {
        "initial_sample_counter": 0,
        "initial_transition_id": 0,
        "initial_transition_sha256": ZERO_CHAIN_SHA256,
        "max_bytes": grouped_custody_max_bytes(steps),
    }.items():
        _same(context.header.get(key), value, "fresh grouped RNG " + key)
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        bundle.collector_action_rng.reference_cpu_state_sha256,
        "fresh actual collector RNG",
    )
    provenance = shared._mapping(context.header["provenance"], "new custody provenance")
    for key, value in {
        "bundle_sha256": bundle_sha,
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "torch_version": "2.9.1+cpu",
        "sampler": "portable_qrsac_joint_residual_v1_batch1_float32_cpu",
        "observation_dim": 106,
        "legacy_bootstrap_only": False,
        "soft_return_pair_validation": dict(declaration),
    }.items():
        _same(provenance.get(key), value, "typed custody provenance " + key)
    _same(
        set(provenance),
        {
            "bundle_sha256",
            "parent_checkpoint_sha256",
            "torch_version",
            "sampler",
            "observation_dim",
            "legacy_bootstrap_only",
            "soft_return_pair_validation",
        },
        "exact typed custody provenance",
    )
    raw_history = summary.get("actor_publication_history")
    if type(raw_history) is not list or len(raw_history) != 1 + (steps - 32) // 20:
        raise shared.QRSACSmokeAuditError("bounded actual actor publication history required")
    actors: dict[int, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    for raw in raw_history:
        metadata = ActorSnapshotMetadata.from_payload(raw)
        actor = logical._actor(
            metadata.to_payload(), bundle.distributed_continuation_identity["sha256"]
        )
        logical._actor_order(previous, actor)
        _same(metadata.actor_revision, len(actors), "contiguous actual published revisions")
        if (
            metadata.source_transition_id > steps
            or metadata.source_training_updates > steps - 32
            or metadata.source_training_updates != metadata.actor_revision * 20
        ):
            raise shared.QRSACSmokeAuditError("future or nonperiodic actual actor publication")
        if metadata.actor_revision == 0:
            _same(metadata.source_transition_id, 0, "fresh actor0 source")
        actors[metadata.actor_revision], previous = actor, actor
    cursor = iter(records)
    used: set[int] = set()

    def sample(value: dict[str, Any]) -> None:
        revision = value["applied_actor"]["actor_revision"]
        _same(value["applied_actor"], actors.get(revision), "sample actual publication")
        _same(len(value["observation"]), 106, "sample rich106")
        if value["sample_monotonic_ns"] < max(
            fresh_gate["observed_monotonic_ns"], fresh_gate["gate"]["observed_monotonic_ns"]
        ):
            raise shared.QRSACSmokeAuditError("policy sample preceded current physical reset gate")
        used.add(revision)

    def link(_value: dict[str, Any], record: TransitionRecord) -> None:
        actual = next(cursor, None)
        if actual is None:
            raise shared.QRSACSmokeAuditError("RNG custody has extra authenticated transition")
        _same(record.to_payload(), actual.to_payload(), "grouped custody/full raw WAL body")

    final = grouped._verify(context, sample, link)
    if next(cursor, None) is not None:
        raise shared.QRSACSmokeAuditError("grouped custody omitted an authenticated transition")
    _same(final["link_count"], steps, "all raw rows policy-linked")
    _same(final["transition_id"], steps, "final RNG custody transition")
    _same(final["transition_sha256"], records[-1].content_sha256, "final RNG custody chain")
    published = collector["reserved_rng_custody"]
    for key, value in final.items():
        if key not in {"generator_state", "final_path", "physical_final_path"}:
            _same(published.get(key), value, "collector published RNG final " + key)
    policy = collector["collector_policy"]
    for key, value in {
        "healthy": True,
        "failure_type": None,
        "sample_count": final["sample_counter"],
        "rng_persistence_mode": "grouped_rng_v2",
        "rng_evidence_pending": 0,
        "rng_reservations_ready": 0,
    }.items():
        _same(policy.get(key), value, "final sampled policy " + key)
    return {
        key: value
        for key, value in final.items()
        if key not in {"generator_state", "generator_state_b64"}
    } | {
        "all_raw_transitions_linked": True,
        "used_actor_revisions": sorted(used),
        "source_actual_rng_counter": 0,
        "fresh_actor0_publication_verified": True,
        "physical_game_action_execution_claimed": False,
    }


def _archive(
    manifest: Mapping[str, Any], manifest_path: Path, pins: dict[Path, str]
) -> dict[str, Any]:
    closure = shared._mapping(manifest.get("runtime_source_sha256"), "producer runtime inventory")
    archive = shared._mapping(manifest.get("runtime_source_archive"), "raw producer archive")
    for key, value in {
        "schema_version": 1,
        "kind": "soft_return_pair_raw_runtime_archive_v1",
        "closed_inventory": True,
    }.items():
        _same(archive.get(key), value, "producer archive " + key)
    root = manifest_path.parent / "runtime-source-archive"
    _same(_record_path(archive["root"]).resolve(), root.resolve(), "owned source archive root")
    rows = shared._mapping(archive.get("files"), "archived source files")
    launch_plan = shared._mapping(archive.get("launch_plan"), "archived pre-child launch plan")
    _same(set(launch_plan), {"path", "sha256", "size_bytes"}, "launch plan archive fields")
    plan_path = manifest_path.parent / "launch-plan.json"
    _same(_record_path(launch_plan["path"]).resolve(), plan_path.resolve(), "owned raw launch plan")
    plan = _json(plan_path, pins, launch_plan["sha256"])
    _same(
        plan_path.read_bytes(),
        (
            json.dumps(
                plan, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
            )
            + "\n"
        ).encode(),
        "canonical exact pre-child launch plan bytes",
    )
    _same(plan_path.stat().st_size, launch_plan["size_bytes"], "raw launch plan byte size")
    for key, value in plan.items():
        _same(manifest.get(key), value, "unchanged pre-child launch plan " + key)
    _same(set(rows), set(closure), "complete producer/archive inventory")
    observed = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
            raise shared.QRSACSmokeAuditError("aliased raw archive directory or file")
    _same(observed, set(rows), "no extra/missing archived source files")
    if not closure:
        raise shared.QRSACSmokeAuditError("empty producer source closure")
    for name, digest in closure.items():
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or "\\" in name
            or ":" in name
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise shared.QRSACSmokeAuditError("unsafe runtime source inventory entry")
        current, saved = PROJECT_ROOT.joinpath(*relative.parts), root.joinpath(*relative.parts)
        _same(set(rows[name]), {"sha256", "size_bytes"}, "archive record fields")
        _same(rows[name]["sha256"], digest, "archive/current hash inventory")
        _pin(saved, pins, digest)
        _pin(current, pins, digest)
        _same(saved.stat().st_size, rows[name]["size_bytes"], "archived raw byte count")
        _same(current.stat().st_size, rows[name]["size_bytes"], "executing raw byte count")
    required = {
        "src/tmrl_speedrun/qrsac_soft_return_pair_migration.py",
        "src/tmrl_speedrun/qrsac_soft_return_pair_validation_audit.py",
        "src/tmrl_speedrun/soft_return_pair_validation.py",
        "src/tmrl_speedrun/algorithms/sac.py",
        "tools/launch_soft_return_pair.py",
        "tools/audit_qrsac_soft_return_pair_validation.py",
    }
    required |= {
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in (PROJECT_ROOT / "src/tmrl_speedrun").rglob("*.py")
    }
    if not required.issubset(closure):
        raise shared.QRSACSmokeAuditError("new producer/auditor dependencies missing from closure")
    return {
        "raw_archived_sources": len(rows),
        "current_and_archived_bytes_match": True,
        "closed_inventory": True,
    }


def _terminal_pins(
    manifest: Mapping[str, Any],
    *,
    collector_root: Path,
    learner_root: Path,
    pins: dict[Path, str],
) -> None:
    """Bind actual bytes to the externally pinned final manifest, not self-declarations."""
    evidence = shared._mapping(manifest.get("terminal_evidence"), "sealed terminal evidence")
    files = [
        (
            collector_root / "collector-summary.json",
            "collector_summary_path",
            "collector_summary_sha256",
        ),
        (learner_root / "summary.json", "learner_summary_path_wsl", "learner_summary_sha256"),
        (learner_root / "ready.json", "learner_ready_path_wsl", "learner_ready_sha256"),
        (
            collector_root / "collector-metrics/events.jsonl",
            "collector_events_path",
            "collector_events_sha256",
        ),
    ]
    for basename, prefix in (
        ("runtime-fresh-race-gate.json", "runtime_fresh_race_gate"),
        ("pre-teardown-neutral-acknowledgment.json", "pre_teardown_neutral_acknowledgment"),
        ("post-close-neutral-diagnostics.json", "post_close_neutral_diagnostics"),
        ("immediate-neutral-proof.json", "immediate_neutral_proof"),
        ("windows-runtime-safety.json", "windows_runtime_safety"),
    ):
        files.append((collector_root / basename, prefix + "_path", prefix + "_sha256"))
    _same(
        set(evidence),
        {key for _, path_key, digest_key in files for key in (path_key, digest_key)},
        "complete exact terminal evidence inventory",
    )
    for path, path_key, digest_key in files:
        _same(
            _record_path(evidence[path_key]).resolve(),
            path.resolve(),
            "terminal owned path " + path_key,
        )
        _pin(path, pins, evidence[digest_key])


def _final_checkpoint_metadata(
    manifest: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    metadata = shared._mapping(summary.get("stop_checkpoint"), "final checkpoint metadata")
    _same(manifest.get("stop_checkpoint"), metadata, "sealed manifest/final checkpoint metadata")
    shared._sha256_text(metadata.get("sha256"), "sealed final checkpoint digest")
    return metadata


def _shutdown(
    root: Path,
    *,
    collector: Mapping[str, Any],
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    pins: dict[Path, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from tools.launch_soft_return_pair import verify_neutral_drain

    ack = _json(root / "pre-teardown-neutral-acknowledgment.json", pins)
    post = _json(root / "post-close-neutral-diagnostics.json", pins)
    proof = _json(root / "immediate-neutral-proof.json", pins)
    safety = _json(root / "windows-runtime-safety.json", pins)
    fresh = _json(root / "runtime-fresh-race-gate.json", pins)
    closed = verify_neutral_drain(summary, ack, post, plan=manifest)
    _same(collector["summary"]["environment_closed_monotonic_ns"], closed, "actual neutral close")
    _same(collector["immediate_neutral_proof"], proof, "same prompt eight-frame proof")
    for key, value in {
        "ok": True,
        "frames": 8,
        "environment_closed_monotonic_ns": closed,
        "diagnostics_sha256": pins[root / "post-close-neutral-diagnostics.json"],
        "max_abs_steer": 0.0,
        "max_gas": 0.0,
        "max_brake": 0.0,
    }.items():
        _same(proof.get(key), value, "post-close proof " + key)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), value, "session keep-awake " + key)
    for key in ("owner_thread_id", "previous_execution_state", "pid"):
        shared._integer(safety.get(key), "keep-awake " + key, minimum=1)
    _same(safety["pid"], manifest["children"]["collector"]["pid"], "owned keep-awake PID")
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_soft_return_pair_runtime_fresh_gate_v1",
        "ok": True,
        "before_any_policy_sample": True,
        "extra_reset_sent": False,
        "foreground_forced": False,
        "migration_bundle_sha256": manifest["bundle_sha256"],
        "soft_return_pair_validation": manifest["soft_return_pair_validation"],
    }.items():
        _same(fresh.get(key), value, "physical fresh start " + key)
    gate_payload = dict(fresh["gate"])
    gate_payload["controls"] = tuple(gate_payload["controls"])
    gate = FreshRaceIdentityGate(**gate_payload)
    gate.validate(
        prepared_at_ns=0, require_current=False
    )  # Historical proof, never focus authority.
    owner = fresh["expected_game_owner"]
    for key in ("process_id", "process_creation_filetime_100ns", "trackmania_hwnd"):
        _same(getattr(gate, key), owner[key], "exact initial game owner " + key)
    with (root / "collector-metrics/events.jsonl").open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 65536))
        end = shared._mapping(json.loads(stream.read().splitlines()[-1]), "run_end tail")
    _same(end.get("event"), "run_end", "last durable collector event")
    for key, value in {
        "environment_closed_monotonic_ns": closed,
        "environment_closed_before_transport_stop": True,
        "transport_stopped": True,
        "transport_stop_timeout_s": 600.0,
    }.items():
        _same(end["metrics"].get(key), value, "neutral-before-custody-drain " + key)
    if not closed <= proof["published_monotonic_ns"] <= end["monotonic_ns"]:
        raise shared.QRSACSmokeAuditError("prompt neutral proof was not before final persistence")
    return {
        "owned_ack_recomputed": True,
        "unfiltered_first_eight_postclose_verified": True,
        "keep_awake_request_accepted_and_cleared": True,
        "neutral_before_custody_drain": True,
        "fresh_physical_start_verified": True,
    }, fresh


def _gates(
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_sha: str,
    learner_root: Path,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    run_id: str,
    steps: int,
    pins: dict[Path, str],
) -> list[dict[str, Any]]:
    schedule = evaluation_gates(steps)
    if 5032 not in schedule:
        raise shared.QRSACSmokeAuditError("prospective actual-update5000 freeze-end gate missing")
    declared = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": 0,
        "start_training_updates": 0,
        "configured_relative_steps": [],
        "additional_relative_steps": list(schedule),
        "effective_relative_steps": list(schedule),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    for record in (ready, summary):
        _same(record.get("evaluation_gate_schedule"), declared, "matched prospective gate schedule")
    rows = summary.get("evaluation_gates")
    if type(rows) is not list or len(rows) != len(schedule):
        raise shared.QRSACSmokeAuditError("all frozen whole-state gates are required")
    proof = []
    for env, row in zip(schedule, rows, strict=True):
        updates = max(0, env - 32)
        filename = f"evaluation-gate-rel-{env:06d}-env-{env:012d}-upd-{updates:012d}.pt"
        _same(PurePosixPath(row["path"]).name, filename, "exact gate filename")
        for key, value in {
            "relative_environment_steps": env,
            "environment_steps": env,
            "training_updates": updates,
        }.items():
            _same(row.get(key), value, "gate metadata " + key)
        path = learner_root / "checkpoints" / filename
        _same(path.stat().st_size, row["bytes"], "gate raw size")
        payload = _checkpoint(
            path,
            row["sha256"],
            config=config,
            bundle=bundle,
            bundle_sha=bundle_sha,
            run_id=run_id,
            env=env,
            updates=updates,
            kind="distributed_evaluation_gate",
            pins=pins,
        )
        _same(
            payload["distributed_runtime"]["transition_sha256"],
            records[env - 1].content_sha256,
            "gate authenticated transition",
        )
        _same(payload["distributed_runtime"]["resume_eligible"], False, "gate cannot resume")
        if updates <= 5000:
            for field in ("actor", "log_alpha", "actor_optimizer", "alpha_optimizer"):
                _same(
                    payload["learner"][field],
                    bundle.migrated_checkpoint["learner"][field],
                    "actual freeze-through-update5000 " + field,
                )
            _adam_steps(payload["learner"]["critic_optimizer"], updates, "freeze critic")
            diagnostics = PolicyGuardDiagnostics.from_state_dict(
                payload["distributed_runtime"]["policy_guard_diagnostics"]
            )
            _same(diagnostics.actor_updates_applied, 0, "no early accepted actor update")
            _same(diagnostics.actor_update_rollbacks, 0, "no early attempted actor update")
        proof.append(
            {
                "environment_steps": env,
                "actual_updates": updates,
                "sha256": row["sha256"],
                "actor_alpha_exact_initial": updates <= 5000,
                "resume_eligible": False,
            }
        )
    return proof


def audit_qrsac_soft_return_pair_validation(
    *,
    arm: str,
    config_path: Path,
    bundle_path: Path,
    migration_report_path: Path,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_config_sha256: str,
    expected_bundle_sha256: str,
    expected_migration_report_sha256: str,
    expected_launch_manifest_sha256: str,
    steps: int = 5200,
) -> dict[str, Any]:
    evaluation_gates(steps)
    if arm not in TARGETS:
        raise shared.QRSACSmokeAuditError("explicit new soft-return arm required")
    target = TARGETS[arm]
    pins: dict[Path, str] = {}
    _same(expected_config_sha256, target["config_sha256"], "registered arm TOML pin")
    for path, digest in (
        (config_path, expected_config_sha256),
        (bundle_path, expected_bundle_sha256),
    ):
        _pin(path, pins, digest)
    config = load_config(config_path)
    with _preserve_global_rng():
        bundle = load_migration_bundle(
            bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=target["identity_sha256"],
        )
    _same(bundle.provenance["branch"]["arm"], arm, "typed migration arm")
    pair_report = _json(migration_report_path, pins, expected_migration_report_sha256)
    _same(pair_report.get("kind"), "qrsac_soft_return_pair_migration_report_v1", "pair report kind")
    report_arm = pair_report["arms"][arm]
    _same(report_arm["bundle_sha256"], expected_bundle_sha256, "published paired bundle")
    _same(report_arm["integrity"], bundle.integrity, "published migration integrity")
    _same(report_arm["branch"], bundle.provenance["branch"], "published branch proof")
    manifest = _json(launch_manifest_path, pins, expected_launch_manifest_sha256)
    declaration = soft_return_pair_declaration(config, steps=steps)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_fresh_soft_return_pair_launch_plan_v1",
        "arm": arm,
        "steps": steps,
        "lineage_id": target["lineage_id"],
        "identity_sha256": target["identity_sha256"],
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "bundle_sha256": expected_bundle_sha256,
        "soft_return_pair_validation": declaration,
        "browser_opened": False,
        "resume": False,
        "promotion_authorized": False,
        "infinite_authorized": False,
        "status": "completed_pending_independent_soft_return_pair_audit",
        "error": None,
        "drivers_stopped": True,
        "helpers_stopped": True,
    }.items():
        _same(manifest.get(key), value, "terminal typed launch " + key)
    run_id = manifest["run_id"]
    if type(run_id) is not str or not run_id.startswith(target["experiment"] + "-"):
        raise shared.QRSACSmokeAuditError("fresh arm run identity missing")
    _same(
        _record_path(manifest["collector_root"]).resolve(),
        collector_root.resolve(),
        "exact owned collector root",
    )
    _same(
        _record_path(manifest["learner_root"]).resolve(),
        learner_root.resolve(),
        "exact owned learner root",
    )
    source_archive = _archive(manifest, launch_manifest_path, pins)
    _terminal_pins(manifest, collector_root=collector_root, learner_root=learner_root, pins=pins)
    ready = _json(learner_root / "ready.json", pins)
    summary = _json(learner_root / "summary.json", pins)
    collector = _json(collector_root / "collector-summary.json", pins)
    for record in (ready, summary, collector):
        for key, value in {
            "schema_version": 1,
            "run_id": run_id,
            "lineage_id": target["lineage_id"],
            "migration_bundle_sha256": expected_bundle_sha256,
            "resume_checkpoint_sha256": None,
            "soft_return_pair_validation": declaration,
        }.items():
            _same(record.get(key), value, "fresh producer declaration " + key)
    for parent_record in (ready, collector):
        _same(
            parent_record.get("parent_checkpoint_sha256"),
            SOURCE_CHECKPOINT_SHA256,
            "fresh producer own parent",
        )
    _same(
        ready.get("continuation_identity_sha256"), target["identity_sha256"], "ready arm identity"
    )
    _same(ready.get("status"), "ready", "ready state")
    _same(ready.get("next_transition_id"), 1, "fresh first transition")
    _same(summary.get("status"), "clean_stop", "learner bounded stop")
    _same(summary.get("error"), None, "learner bounded error")
    _same(summary.get("service_generation"), 0, "not a resumed service")
    initial_meta = ready["initial_checkpoint"]
    initial_path = learner_root / "checkpoints" / "learner-000000000000-000000000000-initial.pt"
    _same(PurePosixPath(initial_meta["path"]).name, initial_path.name, "fresh initial filename")
    initial = _checkpoint(
        initial_path,
        initial_meta["sha256"],
        config=config,
        bundle=bundle,
        bundle_sha=expected_bundle_sha256,
        run_id=run_id,
        env=0,
        updates=0,
        kind="distributed_initial",
        pins=pins,
    )
    updates = steps - 32
    final_meta = _final_checkpoint_metadata(manifest, summary)
    final_path = learner_root / "checkpoints" / f"learner-{steps:012d}-{updates:012d}-final.pt"
    _same(PurePosixPath(final_meta["path"]).name, final_path.name, "final checkpoint filename")
    final = _checkpoint(
        final_path,
        final_meta["sha256"],
        config=config,
        bundle=bundle,
        bundle_sha=expected_bundle_sha256,
        run_id=run_id,
        env=steps,
        updates=updates,
        kind="distributed_final",
        pins=pins,
    )
    _same(
        final["status"],
        {"stopped_reason": "max_environment_steps", "interrupted": False},
        "clean bounded final status",
    )
    _same(final["n_step_accumulator"]["pending"], [], "final n-step shutdown flush")
    expectations = SoftReturnExpectations(
        run_id,
        target["lineage_id"],
        target["identity_sha256"],
        SOURCE_CHECKPOINT_SHA256,
        0,
        0,
        ZERO_CHAIN_SHA256,
        steps,
    )
    events_path = collector_root / "collector-metrics/events.jsonl"
    _pin(events_path, pins)
    event_steps, event_audit = shared._read_event_evidence(
        events_path,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    final_chain = event_audit["last_transition_sha256"]
    retained = {}
    for role, root in (
        ("collector", collector_root / "spool"),
        ("learner", learner_root / "journal"),
    ):
        hello = SessionHello(
            cast(Literal["collector", "learner"], role),
            run_id,
            target["lineage_id"],
            target["identity_sha256"],
            SOURCE_CHECKPOINT_SHA256,
            106,
            3,
            REWARD_COMPONENTS,
            1,
        )
        metadata_sha = _pin(root / SOFT_RETURN_PAIR_METADATA_FILENAME, pins)
        retained[role] = verify_soft_return_pair_transition_audit(
            root,
            arm=arm,
            steps=steps,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
    records = retained["collector"].records
    _same(
        [row.to_payload() for row in records],
        [row.to_payload() for row in retained["learner"].records],
        "collector/learner exact raw bodies",
    )
    authenticated = _authenticated_records(records, event_steps, final, run_id=run_id)
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events_path,
        steps=event_steps,
        source_counters=initial["counters"],
        final_counters=final["counters"],
        required_recovery_evidence_schema_version=2,
    )
    _same(boundaries["same_race_rebaselines"], [], "uninterrupted matched validation")
    if not boundaries["eligible_finish_episode_ids"] or not any(
        row.terminal_reason == "finish" and row.transition_id < steps for row in records
    ):
        raise shared.QRSACSmokeAuditError(
            "bounded window did not prove finish and automatic recovery"
        )
    episode_times = {
        event["step"]: event["metrics"].get("finish_time_ms")
        for event in shared._EventFileSequence(events_path)
        if event.get("event") == "episode"
    }
    for terminal_record in records:
        if terminal_record.terminated or terminal_record.truncated:
            _same(
                episode_times[terminal_record.transition_id],
                terminal_record.episode_finish_time_ms,
                "terminal event current-episode finish time",
            )
    collector_proof = shared._audit_collector_summary(
        collector, expectations=expectations, final_chain=final_chain
    )
    for key, value in {
        "accepted_through": steps,
        "checkpointed_through": steps,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": steps,
        "clean_stops": 1,
    }.items():
        _same(summary["transport"].get(key), value, "learner drained transport " + key)
    neutral, fresh = _shutdown(
        collector_root, collector=collector, summary=summary, manifest=manifest, pins=pins
    )
    replay = _audit_replay(
        records,
        event_steps,
        initial=initial,
        final=final,
        horizon=target["n_step"],
        gamma=config.algorithm.gamma,
        eligible_episode_ids=boundaries["eligible_finish_episode_ids"],
    )
    learning = _learning(initial, final, bundle, summary, expected_updates=updates)
    gates = _gates(
        config=config,
        bundle=bundle,
        bundle_sha=expected_bundle_sha256,
        learner_root=learner_root,
        ready=ready,
        summary=summary,
        records=records,
        run_id=run_id,
        steps=steps,
        pins=pins,
    )
    custody = _custody(
        collector_root / "collector-rng-grouped-v2",
        config=config,
        bundle=bundle,
        bundle_sha=expected_bundle_sha256,
        collector=collector,
        summary=summary,
        records=records,
        declaration=declaration,
        fresh_gate=fresh,
        steps=steps,
    )
    gpu = _gpu(ready, summary)
    for path in list(pins):
        _pin(path, pins)
    return {
        "schema_version": 1,
        "kind": AUDIT_KIND,
        "ok": True,
        "passed": True,
        "arm": arm,
        "steps": steps,
        "actual_updates": updates,
        "run_id": run_id,
        "diagnostic_only": True,
        "performance_improvement_claimed": False,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "infinite_training_authorized": False,
        "goal_achieved": False,
        "final_checkpoint_sha256": pins[final_path],
        "source_runtime_archive": source_archive,
        "authenticated_record_content": authenticated,
        "events": event_audit,
        "retained_wals": {role: value.report for role, value in retained.items()},
        "episode_boundaries": boundaries,
        "collector": collector_proof,
        "replay": replay,
        "learning": learning,
        "gates": gates,
        "custody": custody,
        "neutral_shutdown": neutral,
        "gpu": gpu,
        "immutable_input_sha256": {str(path): digest for path, digest in pins.items()},
    }
