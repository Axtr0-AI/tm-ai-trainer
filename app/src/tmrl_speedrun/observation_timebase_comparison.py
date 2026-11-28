"""Pure, authenticated reconstruction of paired observation timebases.

This is an offline diagnostic, not a simulator or policy-performance estimate. The
caller pins files and admits any frozen actor separately; this module never opens
files, creates models, or changes the saved actions/trajectory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.progress import Centerline, OrderedProgressTracker, Projection
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame

_TOP = frozenset({
    "complete", "controller_closed", "coverage", "diagnostic_only", "failure",
    "finalized_clock_ns", "gradient_updates", "kind", "measurement_limits", "observer_overhead_ns",
    "pending", "promotable", "replay_write", "resets", "resume_eligible", "schema_version", "steps",
    "stream_sha256", "trace_content_sha256", "training_data", "valid_trace_claim",
})
_STEP = frozenset({
    "attempt", "control_timing", "executed", "finish_time_ms", "finish_time_source", "input_frame",
    "input_frame_deltas", "input_state_sha256", "next_observation", "observation",
    "observer_overhead_ns", "output_frame", "output_state_sha256", "projection", "reason",
    "requested", "step", "telemetry_controls", "terminated", "timebase", "timing_ns", "truncated",
})
_RESET = frozenset({
    "after_attempt", "clock_ns", "frame", "initial_observation", "initial_state_sha256",
    "observer_overhead_ns", "projection", "reason", "reset",
})
_PROJECTION = frozenset({
    "arc_length_m", "checkpoint", "delta_m", "jump_rejected", "lateral_distance_m",
    "max_arc_length_m", "off_track", "progress_fraction", "signed_lateral_m", "vertical_offset_m",
})
_VOLATILE = frozenset({
    "plugin_time_ms", "receive_generation", "received_monotonic_ns", "sequence", "session_id",
    "start_time_ms",
})
_VECTORS = frozenset({"position", "velocity", "left", "up", "forward"})
_BOOLS = frozenset({
    "valid", "finished", "is_touching_ground", "is_in_air", "is_in_water", "is_in_offzone",
})
_FLOATS = frozenset({
    "speed_mps", "distance_m", "input_steer", "input_gas", "input_brake", "engine_rpm",
    "skidding_distance_m", "flying_distance_m",
})
_FRAME_FIELDS = frozenset(field.name for field in dataclasses.fields(TelemetryFrame))


class ObservationTimebaseComparisonError(ValueError):
    """Evidence cannot support an exact paired observation claim."""


@dataclass(frozen=True, slots=True)
class ObservationTimebaseComparison:
    proof: dict[str, Any]
    legacy_policy_observations: NDArray[np.float32]
    race_policy_observations: NDArray[np.float32]
    attempts: tuple[int, ...]
    steps: tuple[int, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ObservationTimebaseComparisonError(message)


def _object(value: Any, keys: frozenset[str], label: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping) and set(value) == keys, f"{label} schema mismatch")
    return value  # type: ignore[no-any-return]


def _integer(value: Any, label: str, minimum: int = 0, maximum: int | None = None) -> int:
    _require(type(value) is int and value >= minimum
             and (maximum is None or value <= maximum), f"invalid {label}")
    return value  # type: ignore[no-any-return]


def _number(value: Any, label: str) -> float:
    _require(type(value) in {int, float}, f"invalid {label}")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ObservationTimebaseComparisonError(f"invalid {label}") from exc
    _require(math.isfinite(result), f"non-finite {label}")
    return result


def _digest(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ObservationTimebaseComparisonError("non-canonical trace content") from exc
    return hashlib.sha256(encoded).hexdigest()


def _frame(value: Any) -> TelemetryFrame:
    data = _object(value, _FRAME_FIELDS | {"speed_kph", "race_phase"}, "frame")
    _require(data["protocol"] == "v1", "paired comparison requires rich v1 telemetry")
    fields: dict[str, Any] = {}
    for name in _FRAME_FIELDS:
        v = data[name]
        if name == "protocol":
            fields[name] = v
        elif name in _VECTORS:
            _require(isinstance(v, (list, tuple)) and len(v) == 3, f"invalid frame.{name}")
            fields[name] = tuple(_number(x, f"frame.{name}") for x in v)
        elif name in _BOOLS:
            _require(type(v) is bool, f"invalid frame.{name}")
            fields[name] = v
        elif name in _FLOATS:
            fields[name] = _number(v, f"frame.{name}")
        else:
            lower = -1 if name in {"gear", "end_time_ms", "lap_time_ms"} else 0
            fields[name] = _integer(v, f"frame.{name}", lower)
    frame = TelemetryFrame(**fields)
    _require(frame.valid and frame.race_phase in {RacePhase.ACTIVE, RacePhase.FINISHED},
             "frame is not a valid active/finished race")
    _require(frame.race_phase.name.lower() == data["race_phase"]
             and frame.speed_mps * 3.6 == _number(data["speed_kph"], "speed_kph"),
             "derived telemetry fields disagree")
    _require(frame.sequence > 0 and frame.plugin_time_ms > 0
             and frame.received_monotonic_ns > 0 and frame.session_id > 0
             and frame.race_time_ms > 0 and 0 < frame.map_uid_fingerprint < (1 << 24),
             "invalid frame provenance")
    _require(0 <= frame.wheels_contact_count <= 4 and 0 <= frame.wheels_skidding_count <= 4
             and -1 <= frame.gear <= 100 and frame.speed_mps >= 0
             and frame.distance_m >= 0 and frame.engine_rpm >= 0
             and frame.skidding_distance_m >= 0 and frame.flying_distance_m >= 0
             and -1 <= frame.input_steer <= 1 and 0 <= frame.input_gas <= 1
             and 0 <= frame.input_brake <= 1, "invalid telemetry bounds")
    return frame


def _frame_dict(frame: TelemetryFrame) -> dict[str, Any]:
    return frame.as_dict() | {"receive_generation": frame.receive_generation}


def _state_digest(frame: TelemetryFrame) -> str:
    return _digest({k: v for k, v in _frame_dict(frame).items() if k not in _VOLATILE})


def _chain(before: TelemetryFrame, after: TelemetryFrame, *, reset: bool = False) -> None:
    for name in ("protocol", "session_id", "map_uid_fingerprint", "receive_generation"):
        _require(getattr(before, name) == getattr(after, name), f"frame changed {name}")
    for name in ("sequence", "plugin_time_ms", "received_monotonic_ns"):
        _require(getattr(after, name) > getattr(before, name), f"frame did not advance {name}")
    if reset:
        _require(after.start_time_ms > before.start_time_ms,
                 "reset did not advance race generation")
    else:
        _require(after.start_time_ms == before.start_time_ms and after.respawns == before.respawns
                 and after.race_time_ms >= before.race_time_ms,
                 "untyped race boundary or regressed timer")
        _require(1 <= after.race_time_ms - before.race_time_ms <= 500,
                 "paired race-time delta must be in [1, 500] ms")


def _deltas(before: TelemetryFrame, after: TelemetryFrame) -> dict[str, int]:
    return {"receive_dt_ns": after.received_monotonic_ns - before.received_monotonic_ns,
            "plugin_dt_ms": after.plugin_time_ms - before.plugin_time_ms,
            "race_dt_ms": after.race_time_ms - before.race_time_ms,
            "sequence_delta": after.sequence - before.sequence}


def _action(value: Any) -> tuple[Action, bytes]:
    data = _object(value, frozenset({"values", "encoding", "bytes_sha256"}), "action")
    _require(data["encoding"] == "big_endian_float64_steer_gas_brake", "action encoding mismatch")
    v = data["values"]
    _require(isinstance(v, (list, tuple)) and len(v) == 3, "invalid action shape")
    values = tuple(_number(x, "action") for x in v)
    _require(-1 <= values[0] <= 1 and all(0 <= x <= 1 for x in values[1:]), "invalid action bounds")
    raw = struct.pack(">ddd", *values)
    _require(hashlib.sha256(raw).hexdigest() == data["bytes_sha256"], "action hash mismatch")
    return Action(*values), raw


def _observation_bytes(value: Any, dimension: int) -> bytes:
    data = _object(value, frozenset({"byte_order", "bytes_sha256", "dtype", "shape",
                                    "size_bytes", "values"}), "observation")
    _require(data["byte_order"] == "C" and data["dtype"] == np.dtype(np.float32).str
             and data["shape"] == [dimension] and type(data["size_bytes"]) is int
             and data["size_bytes"] == dimension * 4, "observation format mismatch")
    values = data["values"]
    _require(isinstance(values, (list, tuple)) and len(values) == dimension,
             "observation dimension mismatch")
    numbers = [_number(v, "observation") for v in values]
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.asarray(numbers, dtype=np.float32)
    _require(bool(np.isfinite(array).all())
             and all(float(a) == v for a, v in zip(array, numbers, strict=True)),
             "observation is not an exact finite float32 vector")
    raw = array.tobytes(order="C")
    _require(hashlib.sha256(raw).hexdigest() == data["bytes_sha256"], "observation hash mismatch")
    return raw


def _projection(projection: Projection, value: Any) -> None:
    data = _object(value, _PROJECTION, "projection")
    for name, v in data.items():
        if name in {"off_track", "jump_rejected"}:
            _require(type(v) is bool, "invalid projection flag")
        elif name == "checkpoint":
            _integer(v, "projection checkpoint")
        else:
            _number(v, "projection")
        _require(getattr(projection, name) == v, f"reconstructed projection differs: {name}")


def _immutable_array(rows: list[NDArray[np.float32]], dimension: int) -> NDArray[np.float32]:
    # Immutable bytes as the ultimate owner prevent callers enabling writable flags.
    raw = b"".join(row.tobytes(order="C") for row in rows)
    return np.frombuffer(raw, dtype=np.float32).reshape(len(rows), dimension)


def compare_observation_timebases(
    *, trace: Mapping[str, Any], config: ProjectConfig, centerline: Centerline,
    max_steps: int = 30_000,
) -> ObservationTimebaseComparison:
    """Authenticate a complete own trace and reconstruct both fixed trajectories.

    Only acceleration features (including their history) may differ. Saved
    executed actions are held fixed for both builders; treatment actions must not
    be fed back into this counterfactual trajectory.
    """
    _integer(max_steps, "max_steps", 1, 30_000)
    data = _object(trace, _TOP, "trace")
    _require(type(data["schema_version"]) is int and data["schema_version"] == 1
             and data["kind"] == "tmrl_passive_control_timebase_diagnostics",
             "trace version mismatch")
    for key in ("complete", "controller_closed", "diagnostic_only", "valid_trace_claim"):
        _require(data[key] is True, f"trace does not attest {key}")
    for key in ("gradient_updates", "promotable", "replay_write", "resume_eligible",
                "training_data"):
        _require(data[key] is False, f"trace forbidden claim: {key}")
    _require(data["failure"] is None and data["pending"] is None, "incomplete trace")
    coverage = _object(data["coverage"], frozenset({
        "all_terminal_steps_included", "expected_attempts",
        "expected_typed_resets", "max_steps", "observed_steps", "observed_typed_resets",
        "pending_phase", "successful_terminals_observed"}), "coverage")
    attempts_count = _integer(coverage["expected_attempts"], "expected attempts", 3, 10)
    rows, resets = data["steps"], data["resets"]
    _require(isinstance(rows, list) and 1 <= len(rows) <= max_steps
             and isinstance(resets, list) and len(resets) == attempts_count + 1,
             "trace bounded coverage mismatch")
    _integer(coverage["max_steps"], "trace max_steps", len(rows), 30_000)
    for key, expected in (("observed_steps", len(rows)), ("expected_typed_resets", len(resets)),
                          ("observed_typed_resets", len(resets)),
                          ("successful_terminals_observed", attempts_count)):
        _require(type(coverage[key]) is int and coverage[key] == expected,
                 "coverage counters mismatch")
    _require(coverage["all_terminal_steps_included"] is True
             and coverage["pending_phase"] is None, "terminal coverage not sealed")
    content_sha = _digest({k: v for k, v in data.items() if k != "trace_content_sha256"})
    _require(content_sha == data["trace_content_sha256"], "trace content hash mismatch")
    _require(config.observation.acceleration_timebase == "received_monotonic_v1",
             "source observation config must retain the legacy timebase")
    _require(config.observation.include_kinematics, "acceleration comparison requires kinematics")
    legacy = ObservationBuilder(config.observation, centerline)
    treatment = ObservationBuilder(dataclasses.replace(
        config.observation, acceleration_timebase="race_time_v1"), centerline)
    _require(legacy.spec.names == treatment.spec.names and 1 <= legacy.spec.dimension <= 1024,
             "paired observation names/dimensions differ")
    dimension = legacy.spec.dimension
    indices = tuple(i for i, name in enumerate(legacy.spec.names)
                    if name.rsplit("/", 1)[-1].startswith("acceleration_"))
    mask = np.ones(dimension, dtype=np.bool_)
    mask[list(indices)] = False
    tracker = OrderedProgressTracker(centerline, config.progress)
    streams = {name: hashlib.sha256() for name in ("observations", "requested", "executed")}
    race_stream = hashlib.sha256()
    original_rows: list[NDArray[np.float32]] = []
    treatment_rows: list[NDArray[np.float32]] = []
    attempt_ids: list[int] = []
    step_ids: list[int] = []
    previous_frame: TelemetryFrame | None = None
    previous_clock = 0
    row_index = 0
    changed_input = changed_output = zero_race_dt = 0

    def paired_check(a: NDArray[np.float32], b: NDArray[np.float32]) -> bool:
        _require(a.shape == b.shape == (dimension,) and bool(np.isfinite(b).all()),
                 "invalid paired observation")
        _require(a.view(np.uint32)[mask].tobytes() == b.view(np.uint32)[mask].tobytes(),
                 "a non-acceleration feature changed")
        return a.tobytes() != b.tobytes()

    for attempt, reset_value in enumerate(resets, 1):
        reset = _object(reset_value, _RESET, "reset")
        _require(type(reset["reset"]) is int and reset["reset"] == attempt
                 and type(reset["after_attempt"]) is int and reset["after_attempt"] == attempt - 1
                 and reset["reason"] == ("evaluation_start" if attempt == 1 else "finish"),
                 "reset ledger order mismatch")
        frame = _frame(reset["frame"])
        _require(frame.race_phase == RacePhase.ACTIVE and frame.spawn_status == 2,
                 "reset is not an active fresh race")
        _require(frame.map_uid_fingerprint == config.progress.expected_map_uid_fingerprint,
                 "trace/config map fingerprint mismatch")
        if centerline.identity is not None:
            _require(frame.map_uid_fingerprint == centerline.identity.map_uid_fingerprint,
                     "trace/centerline map fingerprint mismatch")
        if previous_frame is not None:
            _chain(previous_frame, frame, reset=True)
        clock = _integer(reset["clock_ns"], "reset clock", previous_clock)
        _require(clock >= frame.received_monotonic_ns, "reset clock precedes receipt")
        _integer(reset["observer_overhead_ns"], "reset overhead")
        _require(_state_digest(frame) == reset["initial_state_sha256"], "reset state hash mismatch")
        tracker.reset()
        legacy.reset()
        treatment.reset()
        projection = tracker.update(frame.position, frame.checkpoint_count)
        _projection(projection, reset["projection"])
        current = legacy.build(frame, projection, Action.neutral())
        current_race = treatment.build(frame, projection, Action.neutral())
        _require(current.tobytes() == _observation_bytes(reset["initial_observation"], dimension),
                 "legacy reset observation reconstruction mismatch")
        _require(not paired_check(current, current_race), "reset acceleration/history changed")
        previous_input: TelemetryFrame | None = None
        previous_frame, previous_clock = frame, clock
        terminal_seen = False
        while row_index < len(rows):
            row = _object(rows[row_index], _STEP, "step")
            if row["attempt"] != attempt:
                break
            _require(not terminal_seen and type(row["attempt"]) is int
                     and type(row["step"]) is int and row["step"] == row_index + 1,
                     "step ledger order mismatch")
            input_frame = _frame(row["input_frame"])
            _require(_frame_dict(input_frame) == _frame_dict(frame),
                     "accepted input frame chain mismatch")
            _require(_state_digest(input_frame) == row["input_state_sha256"],
                     "input state hash mismatch")
            expected_deltas = _deltas(previous_input, frame) if previous_input is not None else None
            _require(row["input_frame_deltas"] == expected_deltas, "input frame delta mismatch")
            observed_raw = _observation_bytes(row["observation"], dimension)
            _require(current.tobytes() == observed_raw,
                     "legacy policy input reconstruction mismatch")
            changed_input += int(paired_check(current, current_race))
            original_rows.append(current)
            treatment_rows.append(current_race)
            attempt_ids.append(attempt)
            step_ids.append(row_index + 1)
            prefix = struct.pack(">QQ", attempt, row_index + 1)
            streams["observations"].update(prefix + observed_raw)
            race_stream.update(prefix + current_race.tobytes())
            requested, requested_raw = _action(row["requested"])
            executed, executed_raw = _action(row["executed"])
            del requested  # Diagnostic recipe never recomputes or applies an action.
            streams["requested"].update(prefix + requested_raw)
            streams["executed"].update(prefix + executed_raw)
            output = _frame(row["output_frame"])
            _chain(frame, output)
            _require(_state_digest(output) == row["output_state_sha256"],
                     "output state hash mismatch")
            for key, expected in _deltas(frame, output).items():
                _require(isinstance(row["timebase"], Mapping)
                         and row["timebase"].get(key) == expected,
                         "recorded timebase delta mismatch")
            zero_race_dt += int(output.race_time_ms == frame.race_time_ms)
            controls = {"input": [frame.input_steer, frame.input_gas, frame.input_brake],
                        "output": [output.input_steer, output.input_gas, output.input_brake]}
            _require(row["telemetry_controls"] == controls, "telemetry control ledger mismatch")
            timing = row["timing_ns"]
            _require(isinstance(timing, Mapping), "missing step timing")
            before = _integer(timing.get("before_policy_clock_ns"), "policy start", previous_clock)
            after = _integer(timing.get("after_policy_clock_ns"), "policy end", before)
            clock = _integer(timing.get("after_step_clock_ns"), "step end", after)
            _require(before >= frame.received_monotonic_ns
                     and clock >= output.received_monotonic_ns,
                     "timing precedes accepted receipt")
            _require(type(row["terminated"]) is bool and row["truncated"] is False,
                     "invalid terminal flags")
            terminal_seen = row["terminated"]
            expected_finish = output.end_time_ms if output.end_time_ms > 0 else output.race_time_ms
            if terminal_seen:
                _integer(row["finish_time_ms"], "terminal finish time", 1)
            finish_source = ("official_end_time_ms" if output.end_time_ms > 0
                             else "current_race_time_ms") if terminal_seen else None
            _require(output.finished == terminal_seen
                     and row["reason"] == ("finish" if terminal_seen else None)
                     and row["finish_time_ms"] == (expected_finish if terminal_seen else None)
                     and row["finish_time_source"] == finish_source,
                     "successful terminal ledger mismatch")
            _require(terminal_seen or (output.race_phase == RacePhase.ACTIVE
                                      and output.spawn_status == 2),
                     "nonterminal output is not active")
            projection = tracker.update(output.position, output.checkpoint_count)
            _projection(projection, row["projection"])
            current = legacy.build(output, projection, executed)
            current_race = treatment.build(output, projection, executed)
            _require(current.tobytes() == _observation_bytes(row["next_observation"], dimension),
                     "legacy next observation reconstruction mismatch")
            changed_output += int(paired_check(current, current_race))
            previous_input, frame = frame, output
            previous_frame, previous_clock = output, clock
            row_index += 1
        _require(terminal_seen if attempt <= attempts_count else not terminal_seen,
                 "attempt is missing exactly one successful terminal")
    _require(row_index == len(rows), "unconsumed/out-of-order trace steps")
    _integer(data["finalized_clock_ns"], "finalized clock", previous_clock)
    observed_streams = {name: digest.hexdigest() for name, digest in streams.items()}
    _require(data["stream_sha256"] == observed_streams, "trace stream hash mismatch")
    a = _immutable_array(original_rows, dimension)
    b = _immutable_array(treatment_rows, dimension)
    differences = np.linalg.norm((b[:, indices] - a[:, indices]).astype(np.float64), axis=1)
    proof = {
        "schema_version": 1, "kind": "tmrl_offline_observation_timebase_comparison",
        "diagnostic_only": True, "promotable": False, "resume_eligible": False,
        "replay_write": False, "gradient_updates": False, "training_data": False,
        "trace_content_sha256": content_sha, "steps": len(rows), "attempts": attempts_count,
        "resets_verified": len(resets), "projections_verified": len(rows) + len(resets),
        "legacy_observations_verified": 2 * len(rows) + len(resets),
        "legacy_byte_exact": True, "non_acceleration_byte_exact": True,
        "observation_dimension": dimension, "acceleration_indices": list(indices),
        "acceleration_names": [legacy.spec.names[i] for i in indices],
        "legacy_timebase": "received_monotonic_v1", "treatment_timebase": "race_time_v1",
        "changed_policy_inputs": changed_input, "changed_next_observations": changed_output,
        "zero_race_dt_steps": zero_race_dt, "fixed_recorded_executed_actions": True,
        "counterfactual_not_closed_loop": True, "legacy_stream_sha256": observed_streams,
        "race_observation_stream_sha256": race_stream.hexdigest(),
        "acceleration_difference_l2": {"median": float(np.median(differences)),
            "p95": float(np.quantile(differences, .95)), "max": float(np.max(differences))},
    }
    proof["proof_content_sha256"] = _digest(proof)
    return ObservationTimebaseComparison(proof, a, b, tuple(attempt_ids), tuple(step_ids))
