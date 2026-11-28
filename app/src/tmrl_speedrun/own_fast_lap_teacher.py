"""One immutable own-gameplay teacher, never a checkpoint or a transport decoder.

Original schema-v2 content hashes are reconstructed from compiled-pinned source03
arrays and the immutable window01 metrics. Pruned HMAC frames are not re-decoded.
The complete lap retains its disclosed 157ms scheduling miss, not a clean-lap claim.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.async_ipc import AsyncProtocolError, TransitionRecord
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.episode_returns import EpisodeReturnError, complete_episode_n_step_arrays
from tmrl_speedrun.reward import REWARD_COMPONENTS

SOURCE_PAYLOAD_SHA256 = "ff3157c793387f82e1d0e0494911063b69abe3796c15d400bae997f5d193bb20"
SOURCE_CHECKPOINT_SHA256 = "9cb7bb58cfa28260d5af77aec0381ea6a7ef0ecdd09a43e50a9eb10e9127c7db"
EXPECTED_TEACHER_PROOF_SHA256 = "bcf40a57077ceea53cdb6505d6f9a4465a6c5c6dbcbdda0be76c8aa24d69ae77"
EVENTS_SHA256 = "85d0c9707cbbc61a02e76369d829e66a0e21aebcfc0c6c76310759c7971e79f6"
EVENTS_RELATIVE_PATH = (
    "dist/gpu/qrsac-speed-vnext/"
    "windows-collector-speed-vnext-pb-goal-window01-20261009/collector-metrics/events.jsonl"
)
COLLECTOR_SESSION_ID = "tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4"
WINDOW_ANCHOR_SHA256 = "8a8636c4f014c1fe077c6d52ff0cf159f928afdd0c40ae45beb41e0c3bec82c3"
WINDOW_FINAL_SHA256 = "1b44bf73cb6cbba309cc62943b2d56fea132c3c8a0cd115810939c6db39642c5"
PREVIOUS_TERMINAL_SHA256 = "53c16845f2542762c469c777348cf1ac9840d50e3f51b750f012b1b29889ef40"
TERMINAL_SHA256 = "30e1b2383c97c70f2d5ddb0a683f33f18fe5819ea401248f322c3c19fd116deb"
FIRST_TRANSITION_ID, LAST_TRANSITION_ID = 1_246_565, 1_247_639
TIMING_EXCEPTION_TRANSITION_ID = 1_246_735
TEACHER_ROWS = 1_075
ROWS = TEACHER_ROWS
PROTECTED_START, MAIN_START = 4_307, 6_087
FINISH_TIME_MS, RUN_BEST_TIME_MS = 53_900, 53_830
SOURCE_EPISODE_LENGTHS = (
    1080,
    1060,
    1080,
    1087,
    1075,
    1091,
    1082,
    1108,
    1130,
    1096,
    1098,
    1104,
    1091,
    1104,
    1100,
    1098,
    1126,
    1109,
)


class OwnFastLapTeacherError(ValueError):
    """The specific immutable teacher is incomplete, changed or ambiguous."""


@dataclass(frozen=True, slots=True)
class VerifiedOwnFastLapTeacher:
    observations: NDArray[np.float32]
    requested_actions: NDArray[np.float32]
    proof: dict[str, Any]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise OwnFastLapTeacherError(message)


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise OwnFastLapTeacherError(f"{label} must be an object")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise OwnFastLapTeacherError(f"{label} must be a nonnegative exact integer")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OwnFastLapTeacherError(f"{label} must be a finite number")
    result = float(value)
    _require(math.isfinite(result), f"non-finite {label}")
    return result


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _array(value: Any, shape: tuple[int, ...], dtype: Any, label: str) -> NDArray[Any]:
    _require(isinstance(value, np.ndarray), f"{label} must be an array")
    assert isinstance(value, np.ndarray)
    _require(value.shape == shape and value.dtype == np.dtype(dtype), f"{label} shape/dtype")
    _require(bool(np.isfinite(value).all()), f"non-finite {label}")
    return value


def _action(value: Any) -> tuple[float, float, float]:
    action = _object(value, "action")
    _require(set(action) == {"steering", "throttle", "brake"}, "action fields changed")
    return (
        _number(action["steering"], "steering"),
        _number(action["throttle"], "throttle"),
        _number(action["brake"], "brake"),
    )


def _read_events(encoded: bytes) -> list[dict[str, Any]]:
    events = []
    for line in encoded.decode("utf-8").splitlines():
        event = _object(json.loads(line, object_pairs_hook=_pairs), "event")
        _require(
            type(event.get("schema_version")) is int and event["schema_version"] == 1,
            "metrics event schema mismatch",
        )
        _integer(event["step"], "event step")
        _object(event["metrics"], "event metrics")
        events.append(event)
    return events


def _window(events: list[dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    starts = [event["metrics"] for event in events if event["event"] == "run_start"]
    ends = [event["metrics"] for event in events if event["event"] == "run_end"]
    _require(len(starts) == len(ends) == 1, "missing/duplicate run boundary")
    start, end = starts[0], ends[0]
    _require(
        start.get("manual_or_demonstration_data") is False
        and end.get("manual_or_demonstration_data") is False,
        "not own-gameplay data",
    )
    _require(
        start.get("replay_action_semantics") == "requested_command_v2",
        "requested-command source identity changed",
    )
    _require(
        start.get("starting_environment_steps") == 1_245_477
        and start.get("starting_training_updates") == 1_245_445
        and start.get("chain_anchor_sha256") == WINDOW_ANCHOR_SHA256,
        "source window boundary changed",
    )
    _require(
        end.get("environment_steps") == 1_250_477
        and end.get("last_transition_sha256") == WINDOW_FINAL_SHA256
        and end.get("automatic_resets") == 10
        and end.get("best_finish_time_ms") == RUN_BEST_TIME_MS
        and end.get("interrupted") is False
        and end.get("failure_type") is None,
        "source window did not end cleanly",
    )
    ordered = [event for event in events if event["event"] == "environment_step"]
    _require(len(ordered) == 5_000, "source window rows missing/duplicated")
    steps: dict[int, dict[str, Any]] = {}
    previous = WINDOW_ANCHOR_SHA256
    for offset, event in enumerate(ordered):
        tid = 1_245_478 + offset
        metric = event["metrics"]
        transition = _object(metric["transition"], "transition evidence")
        _require(
            event["step"] == metric["environment_step"] == transition["transition_id"] == tid
            and transition["previous_sha256"] == previous,
            "source window transition chain gap/order mismatch",
        )
        previous = transition["content_sha256"]
        steps[tid] = metric
    _require(previous == WINDOW_FINAL_SHA256, "source window head mismatch")
    return steps, end


def _fresh_start(events: list[dict[str, Any]], steps: dict[int, dict[str, Any]]) -> dict[str, Any]:
    resets = [
        event["metrics"]
        for event in events
        if event["event"] == "reset" and event["step"] == FIRST_TRANSITION_ID - 1
    ]
    _require(
        len(resets) == 2 and [r["status"] for r in resets] == ["requested", "confirmed"],
        "fresh reset request/confirmation missing or duplicated",
    )
    reset = _object(resets[-1], "fresh reset")
    _require(
        all(
            r.get("kind") == "automatic"
            and r.get("trigger_reason") == "finish"
            and r.get("episode") == 9
            for r in resets
        ),
        "fresh reset identity changed",
    )
    _require(
        reset["race_time_ms"] == 30
        and reset["progress_m"] == 0
        and reset["start_time_ms"] == 1_501_000,
        "fresh start region/timer changed",
    )
    trace = reset["trace"]
    _require(isinstance(trace, list) and len(trace) >= 2, "fresh reset trace missing")
    old, fresh = _object(trace[0], "baseline frame"), _object(trace[-1], "fresh frame")
    _require(
        old["role"] == "baseline"
        and old["finished"] is True
        and old["race_time_ms"] == 54_700
        and fresh["role"] == "observed"
        and fresh["race_time_ms"] == 30
        and fresh["race_phase"] == "active"
        and fresh["finished"] is False
        and fresh["valid"] is True
        and fresh["spawn_status"] == 2
        and fresh["start_time_ms"] == 1_501_000
        and fresh["start_time_ms"] > old["start_time_ms"],
        "fresh race not positively proven",
    )
    _require(
        old["session_id"] == fresh["session_id"] == 1_935_127_307
        and old["map_uid_fingerprint"] == fresh["map_uid_fingerprint"] == 8_943_129,
        "fresh race session/map changed",
    )
    first = steps[FIRST_TRANSITION_ID]
    _require(
        first["race_time_ms"] == 90 and first["progress_m"] == 0,
        "teacher omits initial fresh-race rows",
    )
    _require(
        reset["reset_status"]["last_reset_result"] == "fresh_race_confirmed",
        "fresh reset unconfirmed",
    )
    return reset


def _admit_teacher(
    source: dict[str, Any],
    events: list[dict[str, Any]],
) -> VerifiedOwnFastLapTeacher:
    steps, end = _window(events)
    reset = _fresh_start(events, steps)
    archive = source["protected_success_replay"]
    _require(
        type(archive["schema_version"]) is int and archive["schema_version"] == 1,
        "raw FIFO source schema changed",
    )
    _require(
        tuple(archive["retained_episode_lengths"]) == SOURCE_EPISODE_LENGTHS,
        "whole source episode boundaries changed",
    )
    raw = archive["replay"]["data"]
    main = source["replay"]["data"]
    dtype_shapes = {
        "observations": ((106,), np.float32),
        "next_observations": ((106,), np.float32),
        "actions": ((3,), np.float32),
        "rewards": ((), np.float32),
        "reward_components": ((len(REWARD_COMPONENTS),), np.float32),
        "terminated": ((), np.bool_),
        "truncated": ((), np.bool_),
        "n_steps": ((), np.uint8),
    }
    for name, (tail, dtype) in dtype_shapes.items():
        _array(raw[name], (sum(SOURCE_EPISODE_LENGTHS), *tail), dtype, f"raw.{name}")
        _array(main[name], (25_000, *tail), dtype, f"main.{name}")
    selected = slice(PROTECTED_START, PROTECTED_START + ROWS)
    _require(bool(np.all(raw["n_steps"][selected] == 1)), "teacher is not raw one-step data")
    resets = [
        event
        for event in events
        if event["event"] == "reset" and event["metrics"]["status"] == "confirmed"
    ]
    episodes = [
        event
        for event in events
        if event["event"] == "episode"
        and event["step"] in {FIRST_TRANSITION_ID - 1, LAST_TRANSITION_ID}
    ]
    _require(
        len(episodes) == 2
        and episodes[0]["metrics"]["episode"] == 5
        and episodes[1]["metrics"]["episode"] == 6
        and episodes[1]["metrics"].get("finish_time_ms") == FINISH_TIME_MS
        and episodes[1]["metrics"].get("steps") == ROWS,
        "current episode terminal time/boundary missing or contradictory",
    )
    _require(
        not any(
            FIRST_TRANSITION_ID <= event["step"] < LAST_TRANSITION_ID
            and event["event"] != "environment_step"
            for event in events
        ),
        "teacher has interior reset/recovery/episode markers",
    )
    records = []
    metrics = []
    for index in range(ROWS):
        tid, row = FIRST_TRANSITION_ID + index, PROTECTED_START + index
        m = steps[tid]
        metrics.append(m)
        _require(
            m["episode"] == 9
            and m["episode_step"] == index + 1
            and m["transition_accepted"] is True
            and m["replay_action_semantics"] == "requested_command_v2",
            "teacher episode/accepted/requested-command identity changed",
        )
        _require(
            m["safety_abort_reason"] is None
            and m["respawns"] == 0
            and m["session_id"] == 1_935_127_307
            and m["map_uid_fingerprint"] == 8_943_129
            and m["reward_suppressed"] is False
            and m["is_in_offzone"] is False
            and m["projection"]["off_track"] is False
            and m["projection"]["jump_rejected"] is False,
            "teacher contains unsafe/respawn/offtrack telemetry",
        )
        _require(
            m["finished"] is (index == ROWS - 1)
            and m["race_phase"] == ("finished" if index == ROWS - 1 else "active"),
            "teacher race phase contradicts the successful terminal",
        )
        _require(
            "episode_finish_time_ms" not in m
            or m["episode_finish_time_ms"] == (FINISH_TIME_MS if index == ROWS - 1 else None),
            "finish time placed on a nonterminal or contradicts terminal",
        )
        status = m["reset_status"]
        _require(
            status["reset_command_id"] == reset["reset_status"]["reset_command_id"]
            and status["unexpected_mid_lap_reset_count"] == 0,
            "teacher reset generation changed",
        )
        watchdog = m["watchdog_status"]
        _require(
            watchdog["status"] == "armed"
            and watchdog["failure_type"] is None
            and watchdog["failure_message"] is None
            and watchdog["project_restart_sent"] is False,
            "teacher watchdog recovery",
        )
        components = _object(m["step_reward_components"], "reward components")
        _require(
            components["backward"]
            == components["stuck"]
            == components["invalid_reset"]
            == components["off_track"]
            == 0,
            "teacher invalid episode reward",
        )
        auto = _integer(end["automatic_resets"], "automatic resets") - sum(
            event["step"] >= tid for event in resets
        )
        _require(auto == 7, "teacher automatic reset watermark changed")
        action = _action(m["replay_action"])
        _require(action == _action(m["requested_action"]), "teacher labels are not requested")
        _require(
            np.array_equal(np.asarray(action, np.float32), raw["actions"][row])
            and np.float32(_number(m["step_reward"], "reward")) == raw["rewards"][row],
            "raw teacher action/reward mismatch",
        )
        payload = {
            "schema_version": 2,
            "collector_session_id": COLLECTOR_SESSION_ID,
            "transition_id": tid,
            "previous_transition_sha256": m["transition"]["previous_sha256"],
            "policy_revision": m["policy"]["actor_revision"],
            "policy_source_training_updates": m["policy"]["source_training_updates"],
            "policy_source_transition_id": m["policy"]["source_transition_id"],
            "observation": raw["observations"][row].tolist(),
            "replay_action": list(action),
            "reward": m["step_reward"],
            "next_observation": raw["next_observations"][row].tolist(),
            "terminated": m["terminated"],
            "truncated": m["truncated"],
            "terminal_reason": m["reason"],
            "reward_components": components,
            "episode_finish_time_ms": FINISH_TIME_MS if index == ROWS - 1 else None,
            "collector": {
                "environment_steps": tid,
                "episodes_started": 9,
                "episodes_completed": 6 if index == ROWS - 1 else 5,
                "automatic_resets": auto,
                "finishes": m["finishes"],
                "best_progress_m": m["best_progress_m"],
                "best_finish_time_ms": RUN_BEST_TIME_MS,
            },
            "content_sha256": m["transition"]["content_sha256"],
        }
        record = TransitionRecord.from_payload(
            payload,
            observation_dim=106,
            action_dim=3,
            component_names=REWARD_COMPONENTS,
        )
        _require(
            record.terminated == (index == ROWS - 1)
            and not record.truncated
            and record.terminal_reason == ("finish" if index == ROWS - 1 else None),
            "teacher has an incomplete/extra terminal",
        )
        _require(
            np.array_equal(
                np.asarray(list(record.reward_components.values()), np.float32),
                raw["reward_components"][row],
            )
            and bool(raw["terminated"][row]) == record.terminated
            and bool(raw["truncated"][row]) == record.truncated,
            "raw terminal/components drift",
        )
        records.append(record)
    _require(
        records[0].previous_transition_sha256 == PREVIOUS_TERMINAL_SHA256
        and records[-1].content_sha256 == TERMINAL_SHA256,
        "teacher terminal pins changed",
    )
    rebuilt = complete_episode_n_step_arrays(
        observations=raw["observations"][selected],
        actions=raw["actions"][selected],
        rewards=[r.reward for r in records],
        next_observations=raw["next_observations"][selected],
        terminated=raw["terminated"][selected],
        truncated=raw["truncated"][selected],
        reward_components=[r.reward_components for r in records],
        n_step=5,
        gamma=0.999,
        observation_dim=106,
        action_dim=3,
        component_names=REWARD_COMPONENTS,
        storage_dtype="float32",
    )
    for key, value in rebuilt.items():
        _require(
            np.array_equal(value, main[key][MAIN_START : MAIN_START + ROWS]),
            f"complete main five-step teacher reconstruction failed: {key}",
        )
    timing = _timing(metrics)
    observations = np.ascontiguousarray(raw["observations"][selected]).copy()
    actions = np.ascontiguousarray(raw["actions"][selected]).copy()
    _require(
        bool(np.all(np.isin(actions[:, 1:], [0, 1])))
        and bool(np.all(actions[:, 1:].sum(axis=1) <= 1)),
        "teacher physical pedal overlap",
    )
    mismatches = sum(
        abs(_action(m["requested_action"])[0] - _action(m["executed_action"])[0]) > 1e-7
        for m in metrics
    )
    _require(mismatches == 143, "teacher requested/executed-label evidence changed")
    proof: dict[str, Any] = {
        "schema_version": 1,
        "kind": "own_fast_lap_teacher_v1",
        "pure_own_gameplay": True,
        "manual_or_demonstration_data": False,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "events_relative_path": EVENTS_RELATIVE_PATH,
        "events_sha256": EVENTS_SHA256,
        "transition_schema_version": 2,
        "time_attestation_kind": "transition_record_v2",
        "pruned_hmac_frames_redecoded": False,
        "historical_schema1_times_synthesized": False,
        "transition_range": [FIRST_TRANSITION_ID, LAST_TRANSITION_ID],
        "terminal_sha256": TERMINAL_SHA256,
        "actual_episode_finish_time_ms": FINISH_TIME_MS,
        "run_best_finish_time_ms": RUN_BEST_TIME_MS,
        "rows": ROWS,
        "protected_row_slice": [PROTECTED_START, PROTECTED_START + ROWS],
        "main_row_slice": [MAIN_START, MAIN_START + ROWS],
        "all_original_schema2_hashes_verified": True,
        "complete_n_step_arrays_exact": True,
        "transition_records_sha256": state_digest([r.to_payload() for r in records]),
        "raw_episode_arrays_sha256": state_digest({k: raw[k][selected] for k in dtype_shapes}),
        "observations_sha256": state_digest(observations),
        "requested_actions_sha256": state_digest(actions),
        "labels": "requested_command_v2",
        "requested_executed_steering_mismatch_rows": mismatches,
        "joint_pedal_teacher_rows": 0,
        "fresh_start": {
            "start_time_ms": 1_501_000,
            "confirmation_timer_ms": 30,
            "first_accepted_timer_ms": 90,
            "first_progress_m": 0.0,
            "session_id": 1_935_127_307,
            "map_uid_fingerprint": 8_943_129,
            "same_reset_generation_through_episode": True,
        },
        "timing": timing,
        "control_recoveries": 0,
        "respawns": 0,
        "unexpected_resets": 0,
        "offtrack_rows": 0,
        "backward_rows": 0,
    }
    proof["integrity_sha256"] = state_digest(proof)
    observations.setflags(write=False)
    actions.setflags(write=False)
    return VerifiedOwnFastLapTeacher(observations, actions, proof)


def _timing(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    exceptions = []
    dt_ms = [_number(m["dt_s"], "accepted dt") * 1000 for m in metrics]
    sample_gaps = []
    timer_gaps = []
    _require(all(0 < dt <= 250 for dt in dt_ms), "accepted control interval exceeds 250ms")
    _require(
        metrics[0]["missed_deadlines"] == 3 and metrics[-1]["missed_deadlines"] == 4,
        "teacher missed-deadline bounds changed",
    )
    for index in range(1, ROWS):
        previous, current = metrics[index - 1], metrics[index]
        _require(
            current["session_id"] == previous["session_id"]
            and current["sequence"] > previous["sequence"],
            "teacher telemetry sequence gap",
        )
        sample_gap = (
            _integer(current["policy"]["sampled_monotonic_ns"], "sample time")
            - _integer(previous["policy"]["sampled_monotonic_ns"], "sample time")
        ) / 1e6
        timer_gap = _integer(current["race_time_ms"], "race timer") - _integer(
            previous["race_time_ms"],
            "race timer",
        )
        _require(
            0 < sample_gap <= 250 and 0 < timer_gap <= 250,
            "teacher observed sampling/timer interval exceeds 250ms",
        )
        _require(
            current["policy"]["sample_index"] == previous["policy"]["sample_index"] + 1,
            "teacher policy sampling sequence missing/duplicated",
        )
        delta = _integer(current["missed_deadlines"], "missed deadlines") - _integer(
            previous["missed_deadlines"],
            "missed deadlines",
        )
        sample_gaps.append(sample_gap)
        timer_gaps.append(timer_gap)
        if delta or dt_ms[index] > 100:
            _require(
                current["environment_step"] == TIMING_EXCEPTION_TRANSITION_ID
                and delta == 1
                and dt_ms[index] == 157
                and sample_gap == 156
                and timer_gap == 160,
                "undisclosed/changed scheduling exception",
            )
            exceptions.append(
                {
                    "transition_id": TIMING_EXCEPTION_TRANSITION_ID,
                    "accepted_dt_ms": 157,
                    "sample_gap_ms": 156,
                    "race_timer_gap_ms": 160,
                    "missed_deadlines_before": 3,
                    "missed_deadlines_after": 4,
                }
            )
    _require(len(exceptions) == 1, "disclosed scheduling exception missing")
    _require(metrics[-1]["race_time_ms"] == FINISH_TIME_MS, "terminal timer contradicts finish")
    return {
        "kind": "complete_v2_observed_interval_exception_v1",
        "max_allowed_interval_ms": 250,
        "max_accepted_dt_ms": max(dt_ms),
        "max_policy_sample_gap_ms": max(sample_gaps),
        "max_race_timer_gap_ms": max(timer_gaps),
        "exceptions": exceptions,
        "zero_scheduling_miss_claim": False,
        "exact_latched_control_duration_proven": False,
        "watchdog_threshold_changed": False,
        "whole_episode_retained": True,
    }


def load_teacher(
    *,
    repo_root: Path,
    source_payload: dict[str, Any],
) -> VerifiedOwnFastLapTeacher:
    """Admit only the exact pinned source/log episode; never read arbitrary pickle."""
    try:
        _require(
            state_digest(source_payload) == SOURCE_PAYLOAD_SHA256,
            "compiled source03 full payload digest mismatch",
        )
        path = repo_root / EVENTS_RELATIVE_PATH
        encoded = path.read_bytes()
        _require(
            hashlib.sha256(encoded).hexdigest() == EVENTS_SHA256,
            "immutable teacher event-file hash mismatch",
        )
        teacher = _admit_teacher(source_payload, _read_events(encoded))
        _require(
            state_digest(teacher.proof) == EXPECTED_TEACHER_PROOF_SHA256,
            "compiled complete teacher proof fingerprint mismatch",
        )
        _require(
            hashlib.sha256(path.read_bytes()).hexdigest() == EVENTS_SHA256,
            "teacher events changed during verification",
        )
        _require(
            state_digest(source_payload) == SOURCE_PAYLOAD_SHA256,
            "teacher verification mutated source03",
        )
        return teacher
    except (
        KeyError,
        TypeError,
        IndexError,
        UnicodeError,
        json.JSONDecodeError,
        AsyncProtocolError,
        EpisodeReturnError,
    ) as exc:
        raise OwnFastLapTeacherError(f"incomplete/invalid own-fast-lap evidence: {exc}") from exc
