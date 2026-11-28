"""Independent authenticated replay proof when a learning window wraps the ring.

This read-only consumer does not instantiate a learner, replay buffer, controller,
or RNG. Every source body remains authenticated even after its materialized replay
row has legitimately been overwritten. Only final surviving physical slots are
compared with the final checkpoint. Protected FIFO episodes use raw authenticated
one-step bodies, never overwritten main-replay rows.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.async_ipc import TransitionRecord
from tmrl_speedrun.reward import REWARD_COMPONENTS

_ARRAY_FIELDS = {
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
}
_REPLAY_FIELDS = {
    "schema_version",
    "capacity",
    "observation_dim",
    "action_dim",
    "storage_dtype",
    "component_names",
    "position",
    "size",
    "total_inserted",
    "rng_state",
    "data",
}
_PROTECTED_FIELDS = {
    "schema_version",
    "kind",
    "capacity",
    "samples_per_batch",
    "successful_episodes_archived",
    "successful_transitions_archived",
    "retained_episode_lengths",
    "replay",
}


def _same(actual: Any, expected: Any, label: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise shared.QRSACSmokeAuditError("long-dose " + label + " differs")


def _arrays(state: Mapping[str, Any], *, label: str) -> dict[str, NDArray[Any]]:
    """Validate occupied physical arrays without coercing a malformed dtype."""
    _same(set(state), _REPLAY_FIELDS, label + " replay fields")
    for name, expected in (
        ("schema_version", 2),
        ("observation_dim", 106),
        ("action_dim", 3),
        ("storage_dtype", "float32"),
    ):
        _same(state.get(name), expected, label + " " + name)
    if tuple(state.get("component_names", ())) != REWARD_COMPONENTS:
        raise shared.QRSACSmokeAuditError("long-dose reward component order differs")
    capacity = shared._integer(state.get("capacity"), label + " capacity", minimum=1)
    size = shared._integer(state.get("size"), label + " size")
    position = shared._integer(state.get("position"), label + " position")
    total = shared._integer(state.get("total_inserted"), label + " inserted total")
    if (
        size > capacity
        or total < size
        or position >= capacity
        or (size < capacity and position != size)
    ):
        raise shared.QRSACSmokeAuditError("long-dose replay ring counters are inconsistent")
    data = shared._mapping(state.get("data"), label + " arrays")
    _same(set(data), _ARRAY_FIELDS, label + " array fields")
    shapes = {
        "observations": (size, 106),
        "next_observations": (size, 106),
        "actions": (size, 3),
        "reward_components": (size, len(REWARD_COMPONENTS)),
        **{name: (size,) for name in ("rewards", "terminated", "truncated", "n_steps")},
    }
    result: dict[str, NDArray[Any]] = {}
    for name in sorted(_ARRAY_FIELDS):
        array = np.asarray(data[name])
        dtype = np.dtype(
            np.bool_
            if name in {"terminated", "truncated"}
            else np.uint8
            if name == "n_steps"
            else np.float32
        )
        if array.shape != shapes[name] or array.dtype != dtype:
            raise shared.QRSACSmokeAuditError("long-dose " + label + " array schema: " + name)
        if not np.isfinite(array).all():
            raise shared.QRSACSmokeAuditError("long-dose non-finite replay array: " + name)
        result[name] = array
    if np.any(result["n_steps"] < 1) or np.any(result["n_steps"] > 5):
        raise shared.QRSACSmokeAuditError("long-dose replay horizon is outside1..5")
    if np.any(result["terminated"] & result["truncated"]):
        raise shared.QRSACSmokeAuditError("long-dose replay has contradictory terminal flags")
    return result


def _finite_storage(expected: Any, *, dtype: Any, label: str) -> NDArray[Any]:
    """Check representability even when a historical physical row was overwritten."""
    with np.errstate(over="ignore", invalid="ignore"):
        expected_array = np.asarray(expected, dtype=dtype)
    if not np.isfinite(expected_array).all():
        raise shared.QRSACSmokeAuditError("long-dose non-finite float32 storage: " + label)
    return expected_array


def _equal_stored(actual: Any, expected: Any, *, dtype: Any, label: str) -> None:
    expected_array = _finite_storage(expected, dtype=dtype, label=label)
    if not np.array_equal(actual, expected_array):
        raise shared.QRSACSmokeAuditError("long-dose stored row differs: " + label)


def _channels(actual: Any, expected: Any, label: str) -> None:
    first, second = np.asarray(actual), np.asarray(expected)
    if (
        first.shape != (3,)
        or second.shape != (3,)
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
        or not np.allclose(first, second, rtol=1e-6, atol=1e-6)
    ):
        raise shared.QRSACSmokeAuditError("long-dose rich-input/history differs: " + label)


def _authenticated_stream(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    source_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
) -> tuple[dict[str, Any], list[tuple[int, int, int]]]:
    source_counters = shared._mapping(source_payload.get("counters"), "source counters")
    final_counters = shared._mapping(final_payload.get("counters"), "final counters")
    source_runtime = shared._mapping(source_payload.get("distributed_runtime"), "source runtime")
    final_runtime = shared._mapping(final_payload.get("distributed_runtime"), "final runtime")
    source_achievements = shared._mapping(source_payload.get("achievements"), "source achievements")
    final_achievements = shared._mapping(final_payload.get("achievements"), "final achievements")
    counters = {
        name: shared._integer(source_counters.get(name), "source " + name)
        for name in (
            "environment_steps",
            "episodes_started",
            "episodes_completed",
            "automatic_resets",
            "finishes",
        )
    }
    _same(
        source_runtime.get("transition_id"),
        counters["environment_steps"],
        "source transition watermark",
    )
    previous_hash = source_runtime.get("transition_sha256")
    best = source_achievements.get("best_finish_time_ms")
    if best is not None:
        shared._integer(best, "source best finish", minimum=1)
    progress = shared._finite(source_achievements.get("best_progress_m"), "source best progress")
    successful: list[tuple[int, int, int]] = []
    finish_times: list[int] = []
    current_start = 0
    eligible = False
    closed = False
    first_session: str | None = None
    for offset, (record, step) in enumerate(zip(records, steps, strict=True)):
        if type(record) is not TransitionRecord or type(step) is not shared.StepEvidence:
            raise shared.QRSACSmokeAuditError("long-dose exact typed record and event required")
        record.verify_content_hash()
        if first_session is None:
            first_session = record.collector_session_id
        _same(record.collector_session_id, first_session, "single admitted collector session")
        for actual, expected in (
            (record.schema_version, 2),
            (record.transition_id, step.transition_id),
            (record.previous_transition_sha256, step.previous_sha256),
            (record.content_sha256, step.content_sha256),
            (record.collector.episodes_started, step.episode),
            (record.replay_action, step.replay_action),
            (record.reward, step.reward),
            (record.reward_components, step.reward_components),
            (record.terminated, step.terminated),
            (record.truncated, step.truncated),
            (record.terminal_reason, step.reason),
        ):
            _same(actual, expected, "authenticated body/event coupling")
        _same(record.previous_transition_sha256, previous_hash, "continuous authenticated chain")
        _same(record.transition_id, counters["environment_steps"] + 1, "ordered transition id")
        _same(record.collector.environment_steps, record.transition_id, "watermark transition")
        if (
            len(record.observation) != 106
            or len(record.next_observation) != 106
            or len(record.replay_action) != 3
            or set(record.reward_components) != set(REWARD_COMPONENTS)
            or not np.isfinite(record.observation).all()
            or not np.isfinite(record.next_observation).all()
        ):
            raise shared.QRSACSmokeAuditError("long-dose full body schema/finite values differ")
        for name, value in (
            ("observations", record.observation),
            ("next_observations", record.next_observation),
            ("actions", record.replay_action),
            ("rewards", record.reward),
            ("reward_components", list(record.reward_components.values())),
        ):
            _finite_storage(value, dtype=np.float32, label=f"raw offset{offset} {name}")
        _same(step.requested_action, step.replay_action, "requested-command replay binding")
        if step.rich_input is None:
            raise shared.QRSACSmokeAuditError("long-dose event rich input is missing")
        _channels(record.next_observation[68:71], step.rich_input, "next current input")
        _channels(record.next_observation[103:106], step.executed_action, "next current action")
        if offset and steps[offset - 1].episode == step.episode:
            previous = steps[offset - 1]
            _channels(record.observation[68:71], previous.rich_input, "current input")
            _channels(record.observation[103:106], previous.executed_action, "current action")
            _channels(record.next_observation[15:18], previous.rich_input, "next older input")
            _channels(record.next_observation[50:53], previous.executed_action, "next older action")
        if offset >= 2 and steps[offset - 2].episode == step.episode:
            older = steps[offset - 2]
            _channels(record.observation[15:18], older.rich_input, "current older input")
            _channels(record.observation[50:53], older.executed_action, "current older action")
        start_delta = record.collector.episodes_started - counters["episodes_started"]
        reset_delta = record.collector.automatic_resets - counters["automatic_resets"]
        if start_delta < 0 or reset_delta < 0 or (start_delta == 0 and reset_delta != 0):
            raise shared.QRSACSmokeAuditError(
                "long-dose episode/reset counters regressed or drifted"
            )
        terminal = record.terminated or record.truncated
        if start_delta:
            current_start, closed = offset, False
            eligible = start_delta == 1 and reset_delta == 1 and not terminal
        elif closed:
            raise shared.QRSACSmokeAuditError("long-dose terminal episode was reopened")
        if offset == 0 and (start_delta != 1 or reset_delta != 1):
            raise shared.QRSACSmokeAuditError("long-dose initial fresh reset is not exactly1/1")
        finish = record.episode_finish_time_ms
        if record.terminal_reason == "finish":
            if (
                not record.terminated
                or record.truncated
                or finish is None
                or type(finish) is not int
                or finish <= 0
                or record.reward_components["finish"] <= 0
            ):
                raise shared.QRSACSmokeAuditError("long-dose successful finish lacks its own time")
            finish_times.append(finish)
            best = finish if best is None else min(best, finish)
            if eligible:
                successful.append((step.episode, current_start, offset + 1))
        elif finish is not None:
            raise shared.QRSACSmokeAuditError("long-dose finish time on an unsuccessful record")
        for name, expected in (
            ("episodes_completed", counters["episodes_completed"] + int(terminal)),
            ("finishes", counters["finishes"] + int(finish is not None)),
            ("best_finish_time_ms", best),
        ):
            _same(getattr(record.collector, name), expected, "authenticated counter " + name)
        if record.collector.best_progress_m < progress:
            raise shared.QRSACSmokeAuditError("long-dose best progress regressed")
        progress = record.collector.best_progress_m
        counters.update(
            environment_steps=record.transition_id,
            episodes_started=record.collector.episodes_started,
            automatic_resets=record.collector.automatic_resets,
            episodes_completed=record.collector.episodes_completed,
            finishes=record.collector.finishes,
        )
        previous_hash = record.content_sha256
        if terminal:
            closed, eligible = True, False
    for name, expected in counters.items():
        _same(final_counters.get(name), expected, "final counter " + name)
    _same(final_runtime.get("transition_id"), counters["environment_steps"], "final transition")
    _same(final_runtime.get("transition_sha256"), previous_hash, "final authenticated chain")
    _same(final_achievements.get("best_finish_time_ms"), best, "final separate run best")
    _same(final_achievements.get("best_progress_m"), progress, "final best progress")
    return {
        "full_records": len(records),
        "observation_dim": 106,
        "required_schema_version": 2,
        "all_record_content_hashes_and_event_coupling_verified": True,
        "all_records_including_overwritten_rows_authenticated": True,
        "authoritative_current_episode_finish_times_ms": finish_times,
        "run_best_not_used_as_terminal_time": True,
        "rich_input_events_bound_to_authenticated_records": len(records),
        "current_and_historical_action_channels_verified": True,
        "episode_event_finish_times_checked_by_separate_finish_custody_audit": True,
    }, successful


def _main_replay(
    source: Mapping[str, Any],
    final: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    gamma: float,
) -> dict[str, Any]:
    before, after = _arrays(source, label="source main"), _arrays(final, label="final main")
    count = len(records)
    capacity, position, size = int(source["capacity"]), int(source["position"]), int(source["size"])
    _same(position, source["total_inserted"] % capacity, "source physical ring position")
    _same(size, min(capacity, source["total_inserted"]), "source physical occupied size")
    _same(final["capacity"], capacity, "unchanged main capacity")
    _same(final["total_inserted"], source["total_inserted"] + count, "main inserted total")
    _same(final["position"], (position + count) % capacity, "main physical write position")
    _same(final["size"], min(capacity, size + count), "main occupied size")
    surviving = min(count, capacity)
    overwritten_offsets = count - surviving
    written = {(position + offset) % capacity for offset in range(min(count, capacity))}
    retained = [index for index in range(size) if index not in written]
    for name in sorted(_ARRAY_FIELDS):
        if not np.array_equal(before[name][retained], after[name][retained]):
            raise shared.QRSACSmokeAuditError("long-dose untouched historical main row changed")
    horizons: Counter[int] = Counter()
    for offset, row in enumerate(shared._expected_n_step_rows(steps, gamma=gamma, n_step=5)):
        first, reward, components, horizon, terminated, truncated = row
        horizons[horizon] += 1
        physical = (position + offset) % capacity
        expected = {
            "observations": records[offset].observation,
            "next_observations": records[offset + horizon - 1].next_observation,
            "actions": first.replay_action,
            "rewards": reward,
            "terminated": terminated,
            "truncated": truncated,
            "n_steps": horizon,
            "reward_components": [components[name] for name in REWARD_COMPONENTS],
        }
        expected_stored = {
            name: _finite_storage(
                expected[name], dtype=after[name].dtype, label=f"main offset{offset} {name}"
            )
            for name in sorted(_ARRAY_FIELDS)
        }
        if offset < overwritten_offsets:
            continue
        for name in sorted(_ARRAY_FIELDS):
            if not np.array_equal(after[name][physical], expected_stored[name]):
                raise shared.QRSACSmokeAuditError(
                    f"long-dose stored row differs: main offset{offset} physical{physical} {name}"
                )
    return {
        "source_total_inserted": source["total_inserted"],
        "final_total_inserted": final["total_inserted"],
        "new_rows": count,
        "new_physical_indices_first_last": [position, (position + count - 1) % capacity],
        "surviving_new_rows_compared": surviving,
        "authenticated_new_rows_legitimately_overwritten": overwritten_offsets,
        "all_new_rows_claimed_still_retained": overwritten_offsets == 0,
        "all_raw_and_nstep_rows_float32_finite_including_overwritten": True,
        "starting_size": size,
        "ending_size": final["size"],
        "valid_prior_rows_preserved": len(retained),
        "prior_valid_rows_outside_insert_window_unchanged": True,
        "physical_ring_order_reconstructed": True,
        "n_step": 5,
        "horizon_counts": {str(key): value for key, value in sorted(horizons.items())},
        "discounted_rewards_and_components_exact": True,
        "stored_float32_values_compared_exactly": True,
        "replay_action_semantics": "requested_command_v2",
        "replay_actions_match_requested_events": True,
        "nstep_body_observations_verified": True,
    }


def _protected_replay(
    source_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    successful: list[tuple[int, int, int]],
    episode_boundary_audit: Mapping[str, Any],
) -> dict[str, Any]:
    source = shared._mapping(source_payload.get("protected_success_replay"), "source protected")
    final = shared._mapping(final_payload.get("protected_success_replay"), "final protected")
    for label, value in (("source", source), ("final", final)):
        _same(set(value), _PROTECTED_FIELDS, label + " protected fields")
        for name, expected in (
            ("schema_version", 1),
            ("kind", "protected_success_replay"),
            ("samples_per_batch", 4),
        ):
            _same(value.get(name), expected, label + " protected " + name)
    before = shared._mapping(source.get("replay"), "source protected buffer")
    after = shared._mapping(final.get("replay"), "final protected buffer")
    old, new = _arrays(before, label="source protected"), _arrays(after, label="final protected")
    capacity, old_size = int(before["capacity"]), int(before["size"])
    for value in (source, final, after):
        _same(value.get("capacity"), capacity, "unchanged protected capacity")
    eligible_ids = episode_boundary_audit.get("eligible_finish_episode_ids")
    if (
        type(eligible_ids) is not list
        or any(type(value) is not int for value in eligible_ids)
        or len(set(eligible_ids)) != len(eligible_ids)
    ):
        raise shared.QRSACSmokeAuditError("long-dose protected eligible episode ids are invalid")
    _same([item[0] for item in successful], eligible_ids, "authenticated eligible finish groups")
    lengths = source.get("retained_episode_lengths")
    if (
        type(lengths) is not list
        or any(type(n) is not int or n <= 0 for n in lengths)
        or sum(lengths) != old_size
    ):
        raise shared.QRSACSmokeAuditError("long-dose source protected episode lengths differ")
    for value in (source, final):
        episodes = shared._integer(value.get("successful_episodes_archived"), "protected episodes")
        transitions = shared._integer(
            value.get("successful_transitions_archived"), "protected transitions"
        )
        raw = shared._mapping(value.get("replay"), "protected buffer")
        _same(raw.get("total_inserted"), transitions, "protected total consistency")
        if episodes < len(value["retained_episode_lengths"]):
            raise shared.QRSACSmokeAuditError(
                "long-dose protected archived episode count is too small"
            )
    groups: deque[tuple[str, int, int]] = deque()
    cursor = 0
    for length in lengths:
        groups.append(("source", cursor, length))
        cursor += length
    retained_size = old_size
    added = 0
    for _episode, start, stop in successful:
        incoming = stop - start
        if incoming <= 0 or incoming > capacity:
            raise shared.QRSACSmokeAuditError(
                "long-dose complete finish exceeds protected capacity"
            )
        added += incoming
        while groups and retained_size + incoming > capacity:
            retained_size -= groups.popleft()[2]
        groups.append(("new", start, incoming))
        retained_size += incoming
    expected_lengths = [item[2] for item in groups]
    _same(
        final.get("retained_episode_lengths"), expected_lengths, "complete FIFO protected lengths"
    )
    _same(
        final.get("successful_episodes_archived"),
        source["successful_episodes_archived"] + len(successful),
        "protected successful episode count",
    )
    _same(
        final.get("successful_transitions_archived"),
        source["successful_transitions_archived"] + added,
        "protected successful transition count",
    )
    _same(after.get("total_inserted"), before["total_inserted"] + added, "protected inserted total")
    _same(after.get("size"), retained_size, "protected rebuilt size")
    expected_position = (
        (0 if retained_size == capacity else retained_size) if successful else (before["position"])
    )
    _same(after.get("position"), expected_position, "protected rebuilt physical order")
    if not np.all(new["n_steps"] == 1) or not np.all(old["n_steps"] == 1):
        raise shared.QRSACSmokeAuditError("long-dose protected data must remain raw one-step")
    old_position = int(before["position"])
    old_indices = (
        list(range(old_size))
        if old_size < capacity
        else list(range(old_position, capacity)) + list(range(old_position))
    )
    old_cursor = 0
    finish_column = REWARD_COMPONENTS.index("finish")
    for length in lengths:
        episode_indices = old_indices[old_cursor : old_cursor + length]
        if (
            np.any(old["truncated"][episode_indices])
            or np.any(old["terminated"][episode_indices[:-1]])
            or not bool(old["terminated"][episode_indices[-1]])
            or old["reward_components"][episode_indices[-1], finish_column] <= 0
        ):
            raise shared.QRSACSmokeAuditError("long-dose source protected episode is incomplete")
        old_cursor += length
    if not successful:
        for name in sorted(_ARRAY_FIELDS):
            if not np.array_equal(old[name], new[name]):
                raise shared.QRSACSmokeAuditError(
                    "long-dose protected rows changed without a finish"
                )
        # No FIFO rebuild occurred, so keep its original physical ordering.
        old_indices = list(range(old_size))
    row = preserved = 0
    for kind, start, length in groups:
        for offset in range(start, start + length):
            if kind == "source":
                physical = old_indices[offset]
                for name in sorted(_ARRAY_FIELDS):
                    if not np.array_equal(new[name][row], old[name][physical]):
                        raise shared.QRSACSmokeAuditError(
                            "long-dose historical protected row changed"
                        )
                preserved += 1
            else:
                record = records[offset]
                expected_fields: dict[str, Any] = {
                    "observations": record.observation,
                    "next_observations": record.next_observation,
                    "actions": record.replay_action,
                    "rewards": record.reward,
                    "terminated": record.terminated,
                    "truncated": record.truncated,
                    "n_steps": 1,
                    "reward_components": [
                        record.reward_components[name] for name in REWARD_COMPONENTS
                    ],
                }
                for name in sorted(_ARRAY_FIELDS):
                    _equal_stored(
                        new[name][row],
                        expected_fields[name],
                        dtype=new[name].dtype,
                        label=f"protected raw offset{offset} {name}",
                    )
            row += 1
    _same(row, retained_size, "protected complete row accounting")
    return {
        "schema_version_preserved": 1,
        "protected_n_step_preserved": 1,
        "complete_fifo_episode_retention_proven": True,
        "new_finish_episodes": len(successful),
        "new_raw_finish_rows": added,
        "historical_rows_preserved": preserved,
        "raw_observations_from_authenticated_bodies_not_main_ring": True,
        "historical_hashes_or_terminal_times_reinterpreted": False,
        "protected_samples_per_batch": 4,
        "batch_size": 32,
        "protected_sampler_rng_audited_by_separate_runtime_audit": True,
    }


def audit_long_dose_replay(
    *,
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    source_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
    gamma: float,
    episode_boundary_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Prove the complete window and its surviving replay without mutating inputs.

    Source and final FULL checkpoints must already have passed strict decoding.
    The caller separately proves terminal episode-event finish times, fresh race
    boundaries, sampler RNG, checkpoint lineage, learner updates and safe shutdown.
    """
    if not records or len(records) != len(steps):
        raise shared.QRSACSmokeAuditError("long-dose complete body/event window required")
    if type(gamma) not in {int, float} or not math.isfinite(gamma) or not 0 < gamma <= 1:
        raise shared.QRSACSmokeAuditError("long-dose gamma must be finite and in(0,1]")
    for label, payload in (("source", source_payload), ("final", final_payload)):
        accumulator = shared._mapping(payload.get("n_step_accumulator"), label + " n-step tail")
        _same(accumulator.get("n_step"), 5, label + " n-step setting")
        if shared._finite(accumulator.get("gamma"), label + " gamma") != gamma:
            raise shared.QRSACSmokeAuditError("long-dose checkpoint gamma differs")
        _same(accumulator.get("pending"), [], label + " fully flushed n-step tail")
        replay_state = shared._mapping(payload.get("replay"), label + " replay")
        counters = shared._mapping(payload.get("counters"), label + " counters")
        _same(
            replay_state.get("total_inserted"),
            counters.get("environment_steps"),
            label + " replay/environment total",
        )
    authenticated, successful = _authenticated_stream(records, steps, source_payload, final_payload)
    replay = _main_replay(
        shared._mapping(source_payload.get("replay"), "source main replay"),
        shared._mapping(final_payload.get("replay"), "final main replay"),
        records,
        steps,
        gamma,
    )
    authenticated["nstep_body_observations_verified"] = True
    replay["protected_replay"] = _protected_replay(
        source_payload,
        final_payload,
        records,
        successful,
        episode_boundary_audit,
    )
    return {"authenticated_record_content": authenticated, "replay": replay}
