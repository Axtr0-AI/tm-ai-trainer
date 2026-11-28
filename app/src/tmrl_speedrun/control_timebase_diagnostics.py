"""Passive, bounded own-lap timing evidence; never an action or replay source.

Hooks only validate and copy accepted data in memory. Export is unavailable until
the caller explicitly acknowledges controller shutdown. Measured hook overhead is
reported because observing the control loop can itself affect its timebase.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import time
from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame

if TYPE_CHECKING:
    from tmrl_speedrun.environment import EnvironmentStep, ResetResult
    from tmrl_speedrun.progress import Projection

MAX_STEPS = 30_000
_MAX_CLOCK_NS = (1 << 63) - 1
_MAX_OBSERVATION_DIM = 4096
_HOOKS = ("on_reset", "before_policy", "after_policy", "after_step")
_VOLATILE_FRAME_FIELDS = frozenset({
    "sequence", "plugin_time_ms", "session_id", "start_time_ms",
    "received_monotonic_ns", "receive_generation",
})


class ControlTimebaseDiagnosticError(ValueError):
    """A passive diagnostic admission, ordering, identity or capacity failed."""


def _integer(value: object, label: str, minimum: int = 0, maximum: int = _MAX_CLOCK_NS) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ControlTimebaseDiagnosticError(
            f"{label} must be an integer in [{minimum}, {maximum}]",
        )
    return value


def _finite(value: object, label: str, minimum: float = -1e12, maximum: float = 1e12) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ControlTimebaseDiagnosticError(f"{label} must be a finite real scalar")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        raise ControlTimebaseDiagnosticError(f"{label} must be finite in [{minimum}, {maximum}]")
    return result


def _digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _observation(observation: NDArray[np.float32]) -> tuple[dict[str, Any], bytes]:
    if (not isinstance(observation, np.ndarray) or observation.dtype != np.dtype(np.float32)
            or observation.ndim != 1 or not 1 <= observation.size <= _MAX_OBSERVATION_DIM
            or not bool(np.isfinite(observation).all())):
        raise ControlTimebaseDiagnosticError("observation must be a bounded finite float32 vector")
    # Never coerce or mutate the caller's array. Python float exactly represents every
    # finite float32 (including signed zero); the original C-order bytes are hashed.
    raw = observation.tobytes(order="C")
    return {
        "dtype": observation.dtype.str, "shape": [observation.size],
        "values": tuple(float(value) for value in observation),
        "bytes_sha256": hashlib.sha256(raw).hexdigest(),
        "byte_order": "C", "size_bytes": len(raw),
    }, raw


def _action(action: Action, label: str) -> tuple[dict[str, Any], bytes]:
    if not isinstance(action, Action):
        raise ControlTimebaseDiagnosticError(f"{label} must be an Action")
    values = (
        _finite(action.steering, f"{label}.steering", -1.0, 1.0),
        _finite(action.throttle, f"{label}.throttle", 0.0, 1.0),
        _finite(action.brake, f"{label}.brake", 0.0, 1.0),
    )
    raw = struct.pack(">ddd", *values)
    return {"values": values, "encoding": "big_endian_float64_steer_gas_brake",
            "bytes_sha256": hashlib.sha256(raw).hexdigest()}, raw


def _frame(frame: TelemetryFrame) -> dict[str, Any]:
    if not isinstance(frame, TelemetryFrame):
        raise ControlTimebaseDiagnosticError("accepted input/result must be a TelemetryFrame")
    if type(frame.protocol) is not str or not frame.protocol or len(frame.protocol) > 32:
        raise ControlTimebaseDiagnosticError("frame protocol must be a bounded nonempty string")
    for name in ("valid", "finished", "is_touching_ground", "is_in_air", "is_in_water",
                 "is_in_offzone"):
        if type(getattr(frame, name)) is not bool:
            raise ControlTimebaseDiagnosticError(f"frame.{name} must be a bool")
    if not frame.valid or frame.race_phase not in {RacePhase.ACTIVE, RacePhase.FINISHED}:
        raise ControlTimebaseDiagnosticError(
            f"frame is not a valid active/finished race (phase={frame.race_phase.name.lower()})",
        )
    for name in ("sequence", "plugin_time_ms", "start_time_ms",
                 "received_monotonic_ns"):
        _integer(getattr(frame, name), f"frame.{name}", 1)
    _integer(frame.race_time_ms, "frame.race_time_ms")
    _integer(frame.session_id, "frame.session_id", 1, (1 << 32) - 1)
    _integer(frame.map_uid_fingerprint, "frame.map_uid_fingerprint", 1, (1 << 24) - 1)
    for name in ("receive_generation", "checkpoint_count", "lap", "respawns", "race_state",
                 "spawn_status", "skidding_duration_ms", "flying_duration_ms"):
        _integer(getattr(frame, name), f"frame.{name}")
    # The wire/client permit -1 for an unset time. Preserve the sentinel; never
    # reinterpret it as a successful finish or change the caller's telemetry.
    for name in ("end_time_ms", "lap_time_ms"):
        _integer(getattr(frame, name), f"frame.{name}", -1)
    _integer(frame.gear, "frame.gear", -1, 100)
    for name in ("wheels_contact_count", "wheels_skidding_count"):
        _integer(getattr(frame, name), f"frame.{name}", 0, 4)
    for name in ("position", "velocity", "left", "up", "forward"):
        values = getattr(frame, name)
        if type(values) is not tuple or len(values) != 3:
            raise ControlTimebaseDiagnosticError(f"frame.{name} must be a three-vector")
        for index, value in enumerate(values):
            _finite(value, f"frame.{name}[{index}]")
    for name in ("speed_mps", "distance_m", "engine_rpm", "skidding_distance_m",
                 "flying_distance_m"):
        _finite(getattr(frame, name), f"frame.{name}", 0.0)
    _finite(frame.input_steer, "frame.input_steer", -1.0, 1.0)
    _finite(frame.input_gas, "frame.input_gas", 0.0, 1.0)
    _finite(frame.input_brake, "frame.input_brake", 0.0, 1.0)
    result = frame.as_dict()
    result["receive_generation"] = frame.receive_generation
    return result


def _projection(projection: Projection) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("arc_length_m", "max_arc_length_m", "progress_fraction", "delta_m",
                 "lateral_distance_m", "signed_lateral_m", "vertical_offset_m"):
        result[name] = _finite(getattr(projection, name), f"projection.{name}")
    if (result["arc_length_m"] < 0 or result["max_arc_length_m"] < result["arc_length_m"]
            or not 0 <= result["progress_fraction"] <= 1
            or result["lateral_distance_m"] < 0):
        raise ControlTimebaseDiagnosticError("projection progress bounds are inconsistent")
    for name in ("off_track", "jump_rejected"):
        value = getattr(projection, name)
        if type(value) is not bool:
            raise ControlTimebaseDiagnosticError(f"projection.{name} must be a bool")
        result[name] = value
    result["checkpoint"] = _integer(projection.checkpoint, "projection.checkpoint")
    return result


def _chain(before: dict[str, Any], after: dict[str, Any], *, reset: bool = False) -> None:
    for name in ("protocol", "session_id", "map_uid_fingerprint", "receive_generation"):
        if before[name] != after[name]:
            raise ControlTimebaseDiagnosticError(f"accepted frame changed {name}")
    for name in ("sequence", "plugin_time_ms", "received_monotonic_ns"):
        if after[name] <= before[name]:
            raise ControlTimebaseDiagnosticError(f"accepted frame did not advance {name}")
    if reset:
        if after["start_time_ms"] <= before["start_time_ms"]:
            raise ControlTimebaseDiagnosticError("typed reset did not advance race start time")
    elif (after["start_time_ms"] != before["start_time_ms"]
          or after["respawns"] != before["respawns"]
          or after["race_time_ms"] < before["race_time_ms"]):
        raise ControlTimebaseDiagnosticError("untyped race/reset boundary or regressed race timer")


def _dt(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    return {
        "receive_dt_ns": after["received_monotonic_ns"] - before["received_monotonic_ns"],
        "plugin_dt_ms": after["plugin_time_ms"] - before["plugin_time_ms"],
        "race_dt_ms": after["race_time_ms"] - before["race_time_ms"],
        "sequence_delta": after["sequence"] - before["sequence"],
    }


def _kinematics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    dt = _dt(before, after)
    receive_s, race_s = dt["receive_dt_ns"] / 1e9, dt["race_dt_ms"] / 1000.0
    velocity_delta = tuple(b - a for a, b in zip(before["velocity"], after["velocity"],
                                                 strict=True))
    position_delta = tuple(b - a for a, b in zip(before["position"], after["position"],
                                                 strict=True))
    speed_delta = after["speed_mps"] - before["speed_mps"]
    receive_acceleration = tuple(value / receive_s for value in velocity_delta)
    race_acceleration = tuple(value / race_s for value in velocity_delta) if race_s else None
    return {
        **dt, "race_to_receive_dt_ratio": race_s / receive_s,
        "plugin_to_receive_dt_ratio": dt["plugin_dt_ms"] / 1000.0 / receive_s,
        "receive_minus_race_dt_ns": dt["receive_dt_ns"] - dt["race_dt_ms"] * 1_000_000,
        "velocity_delta_mps": velocity_delta, "position_delta_m": position_delta,
        "receive_acceleration_mps2": receive_acceleration,
        "race_acceleration_mps2": race_acceleration,
        "receive_minus_race_acceleration_mps2": (
            tuple(a - b for a, b in zip(receive_acceleration, race_acceleration, strict=True))
            if race_acceleration is not None else None
        ),
        "receive_speed_acceleration_mps2": speed_delta / receive_s,
        "race_speed_acceleration_mps2": speed_delta / race_s if race_s else None,
        "receive_minus_race_speed_acceleration_mps2": (
            speed_delta / receive_s - speed_delta / race_s if race_s else None
        ),
        "race_dt_zero": race_s == 0.0,
    }


def _control_timing(info: Mapping[str, Any]) -> dict[str, Any]:
    """Copy only explicitly observed control timing fields, not opaque environment info."""

    missed = info.get("missed_deadlines")
    if missed is not None:
        _integer(missed, "info.missed_deadlines")
    semantics = info.get("control_semantics")
    watchdog = info.get("watchdog_status")
    if watchdog is not None and not isinstance(watchdog, Mapping):
        raise ControlTimebaseDiagnosticError("watchdog_status must be a mapping or None")
    failure_type = watchdog.get("failure_type") if watchdog is not None else None
    age = watchdog.get("last_action_age_s") if watchdog is not None else None
    for value, name in ((semantics, "control_semantics"), (failure_type, "failure_type")):
        if value is not None and (
            type(value) is not str or not value or len(value) > 128
        ):
            raise ControlTimebaseDiagnosticError(f"info.{name} must be a bounded string or None")
    if age is not None:
        age = _finite(age, "watchdog.last_action_age_s", 0.0)
    return {
        "missed_deadlines": missed, "control_semantics": semantics,
        "watchdog_failure_type": failure_type, "watchdog_last_action_age_s": age,
    }


class ControlTimebaseDiagnosticsAccumulator:
    """One fixed-capacity, ordered passive observer for a 3--10-attempt block."""

    def __init__(self, *, expected_attempts: int, max_steps: int = MAX_STEPS) -> None:
        self.expected_attempts = _integer(expected_attempts, "expected_attempts", 3, 10)
        self.max_steps = _integer(max_steps, "max_steps", 1, MAX_STEPS)
        self._steps: list[dict[str, Any]] = []
        self._resets: list[dict[str, Any]] = []
        self._pending: dict[str, Any] | None = None
        self._last_frame: dict[str, Any] | None = None
        self._last_observation: dict[str, Any] | None = None
        self._previous_policy_input: dict[str, Any] | None = None
        self._last_clock_ns = 0
        self._previous_control_clock_ns = 0
        self._terminal_reason: str | None = None
        self._finish_count = 0
        self._observation_dim: int | None = None
        self._finalized = False
        self._streams = {
            name: hashlib.sha256() for name in ("observations", "requested", "executed")
        }
        self._overhead = {name: {"calls": 0, "total_ns": 0, "max_ns": 0} for name in _HOOKS}

    def _clock(self, value: int) -> int:
        if self._finalized:
            raise ControlTimebaseDiagnosticError("diagnostic observer is finalized")
        clock = _integer(value, "clock_ns", 1)
        if clock < self._last_clock_ns:
            raise ControlTimebaseDiagnosticError("diagnostic host clock regressed")
        return clock

    def _overhead_record(self, hook: str, started: int) -> int:
        elapsed = max(0, time.perf_counter_ns() - started)
        total = self._overhead[hook]
        total["calls"] += 1
        total["total_ns"] += elapsed
        total["max_ns"] = max(total["max_ns"], elapsed)
        return elapsed

    def on_reset(self, reset: ResetResult, *, reason: str, clock_ns: int) -> None:
        started = time.perf_counter_ns()
        clock = self._clock(clock_ns)
        if self._pending is not None:
            raise ControlTimebaseDiagnosticError("reset overlaps an in-flight policy/step")
        expected_reason = "evaluation_start" if not self._resets else "finish"
        if reason != expected_reason or (self._resets and self._terminal_reason != "finish"):
            raise ControlTimebaseDiagnosticError(
                "only one start and successful-finish resets qualify",
            )
        if len(self._resets) >= self.expected_attempts + 1:
            raise ControlTimebaseDiagnosticError("typed reset ledger exceeds bounded attempt count")
        frame = _frame(reset.frame)
        if (frame["finished"] or frame["spawn_status"] != 2
                or reset.frame.race_phase != RacePhase.ACTIVE):
            raise ControlTimebaseDiagnosticError(
                "typed reset requires an accepted active fresh race",
            )
        if frame["received_monotonic_ns"] > clock:
            raise ControlTimebaseDiagnosticError("reset receive timestamp exceeds diagnostic clock")
        if self._last_frame is not None:
            _chain(self._last_frame, frame, reset=True)
        observation, _ = _observation(reset.observation)
        dimension = observation["shape"][0]
        if self._observation_dim is not None and dimension != self._observation_dim:
            raise ControlTimebaseDiagnosticError("observation dimension changed at reset")
        projection = _projection(reset.projection)
        record = {
            "reset": len(self._resets) + 1, "reason": reason,
            "after_attempt": self._finish_count, "clock_ns": clock,
            "frame": frame, "initial_observation": observation, "projection": projection,
            "initial_state_sha256": _digest({k: v for k, v in frame.items()
                                              if k not in _VOLATILE_FRAME_FIELDS}),
        }
        record["observer_overhead_ns"] = self._overhead_record("on_reset", started)
        self._resets.append(record)
        self._last_frame, self._last_observation = frame, observation
        self._observation_dim = dimension
        self._previous_policy_input = None
        self._last_clock_ns = self._previous_control_clock_ns = clock
        self._terminal_reason = None

    def before_policy(
        self, observation: NDArray[np.float32], input_frame: TelemetryFrame, *, clock_ns: int,
    ) -> None:
        started = time.perf_counter_ns()
        clock = self._clock(clock_ns)
        # Capacity is checked before policy.act or environment.step can issue another action.
        if len(self._steps) >= self.max_steps:
            raise ControlTimebaseDiagnosticError("diagnostic step capacity exhausted before action")
        if (self._last_frame is None or self._pending is not None
                or self._terminal_reason is not None
                or self._finish_count >= self.expected_attempts):
            raise ControlTimebaseDiagnosticError(
                "policy hook is outside an accepted active attempt",
            )
        frame = _frame(input_frame)
        snapshot, raw = _observation(observation)
        if frame != self._last_frame or snapshot != self._last_observation:
            raise ControlTimebaseDiagnosticError(
                "policy input is not the exact last accepted state",
            )
        if (input_frame.race_phase != RacePhase.ACTIVE
                or frame["spawn_status"] != 2 or frame["received_monotonic_ns"] > clock):
            raise ControlTimebaseDiagnosticError(
                "policy input is not an active, already-received frame",
            )
        pending: dict[str, Any] = {
            "step": len(self._steps) + 1, "attempt": self._finish_count + 1,
            "input_frame": frame, "observation": snapshot,
            "before_policy_clock_ns": clock,
            "input_frame_deltas": (_dt(self._previous_policy_input, frame)
                                   if self._previous_policy_input is not None else None),
            "observer_overhead_ns": {}, "_observation_bytes": raw,
        }
        pending["observer_overhead_ns"]["before_policy"] = self._overhead_record(
            "before_policy", started,
        )
        self._pending = pending
        self._last_clock_ns = clock

    def after_policy(self, requested: Action, *, clock_ns: int) -> None:
        started = time.perf_counter_ns()
        clock = self._clock(clock_ns)
        if self._pending is None or "requested" in self._pending:
            raise ControlTimebaseDiagnosticError(
                "after_policy must follow exactly one before_policy",
            )
        action, raw = _action(requested, "requested")
        self._pending.update(requested=action, _requested_bytes=raw, after_policy_clock_ns=clock)
        self._pending["observer_overhead_ns"]["after_policy"] = self._overhead_record(
            "after_policy", started,
        )
        self._last_clock_ns = clock

    def after_step(self, result: EnvironmentStep, *, clock_ns: int) -> None:
        started = time.perf_counter_ns()
        clock = self._clock(clock_ns)
        pending = self._pending
        if pending is None or "requested" not in pending:
            raise ControlTimebaseDiagnosticError(
                "after_step must follow an accepted requested action",
            )
        frame = _frame(result.frame)
        before = pending["input_frame"]
        _chain(before, frame)
        if frame["received_monotonic_ns"] > clock:
            raise ControlTimebaseDiagnosticError(
                "result receive timestamp exceeds diagnostic clock",
            )
        observation, _ = _observation(result.observation)
        if observation["shape"] != pending["observation"]["shape"]:
            raise ControlTimebaseDiagnosticError("observation dimension changed during step")
        executed, executed_raw = _action(result.executed_action, "executed")
        projection = _projection(result.projection)
        for name in ("terminated", "truncated"):
            if type(getattr(result, name)) is not bool:
                raise ControlTimebaseDiagnosticError(f"result.{name} must be a bool")
        terminal = result.terminated or result.truncated
        if result.reason is not None and (
            type(result.reason) is not str or not result.reason or len(result.reason) > 128
        ):
            raise ControlTimebaseDiagnosticError("result reason must be a bounded string or None")
        if terminal != (result.reason is not None):
            raise ControlTimebaseDiagnosticError("terminal reason placement is inconsistent")
        successful = result.reason == "finish"
        if successful != frame["finished"] or (successful and (
            not result.terminated or result.truncated
        )):
            raise ControlTimebaseDiagnosticError(
                "successful terminal/finished telemetry is inconsistent",
            )
        if not terminal and (result.frame.race_phase != RacePhase.ACTIVE
                             or frame["spawn_status"] != 2):
            raise ControlTimebaseDiagnosticError("nonterminal result is not active")
        finish_time = (frame["end_time_ms"] if frame["end_time_ms"] > 0
                       else frame["race_time_ms"]) if successful else None
        if successful:
            _integer(finish_time, "successful current-episode finish time", 1)
        if not isinstance(result.info, Mapping):
            raise ControlTimebaseDiagnosticError("result.info must be a mapping")
        control_timing = _control_timing(result.info)
        before_ns, after_ns = pending["before_policy_clock_ns"], pending["after_policy_clock_ns"]
        overhead = pending["observer_overhead_ns"]
        timing = {
            "before_policy_clock_ns": before_ns, "after_policy_clock_ns": after_ns,
            "after_step_clock_ns": clock,
            "policy_call_window_ns": after_ns - before_ns,
            "step_call_window_ns": clock - after_ns,
            "policy_observer_adjusted_ns_estimate": max(
                0, after_ns - before_ns - overhead["before_policy"],
            ),
            "step_observer_adjusted_ns_estimate": max(
                0, clock - after_ns - overhead["after_policy"],
            ),
            "wall_control_interval_ns": clock - self._previous_control_clock_ns,
            "input_age_at_policy_begin_ns": before_ns - before["received_monotonic_ns"],
            "input_age_at_requested_action_ns": after_ns - before["received_monotonic_ns"],
        }
        record = {key: value for key, value in pending.items()
                  if not key.startswith("_") and not key.endswith("_clock_ns")}
        record.update(
            output_frame=frame, next_observation=observation, executed=executed,
            telemetry_controls={"input": (before["input_steer"], before["input_gas"],
                                           before["input_brake"]),
                                "output": (frame["input_steer"], frame["input_gas"],
                                            frame["input_brake"])},
            projection=projection, timing_ns=timing, timebase=_kinematics(before, frame),
            terminated=result.terminated, truncated=result.truncated, reason=result.reason,
            finish_time_ms=finish_time,
            finish_time_source=(("official_end_time_ms" if frame["end_time_ms"] > 0
                                 else "current_race_time_ms") if successful else None),
            control_timing=control_timing,
            input_state_sha256=_digest({k: v for k, v in before.items()
                                        if k not in _VOLATILE_FRAME_FIELDS}),
            output_state_sha256=_digest({k: v for k, v in frame.items()
                                         if k not in _VOLATILE_FRAME_FIELDS}),
        )
        record["observer_overhead_ns"]["after_step"] = self._overhead_record("after_step", started)
        prefix = struct.pack(">QQ", record["attempt"], record["step"])
        for name, raw in (("observations", pending["_observation_bytes"]),
                          ("requested", pending["_requested_bytes"]), ("executed", executed_raw)):
            self._streams[name].update(prefix + raw)
        self._steps.append(record)
        self._pending = None
        self._last_frame, self._last_observation = frame, observation
        self._previous_policy_input = before
        self._last_clock_ns = self._previous_control_clock_ns = clock
        if terminal:
            self._terminal_reason = result.reason
            self._finish_count += int(successful)

    def finalize(
        self, *, controller_closed: bool, clock_ns: int, failure: str | None = None,
    ) -> dict[str, Any]:
        """Export only after shutdown; incomplete evidence requires explicit failure."""

        clock = self._clock(clock_ns)
        if controller_closed is not True:
            raise ControlTimebaseDiagnosticError(
                "trace export requires explicit controller-close proof",
            )
        if failure is not None and (type(failure) is not str or not failure or len(failure) > 4096):
            raise ControlTimebaseDiagnosticError("failure must be a bounded nonempty string")
        complete = (failure is None and self._pending is None
                    and self._finish_count == self.expected_attempts
                    and len(self._resets) == self.expected_attempts + 1)
        if failure is None and not complete:
            raise ControlTimebaseDiagnosticError(
                "incomplete trace needs explicit failure, never valid claim",
            )
        pending = ({k: v for k, v in self._pending.items() if not k.startswith("_")}
                   if self._pending is not None else None)
        payload = {
            "schema_version": 1, "kind": "tmrl_passive_control_timebase_diagnostics",
            "diagnostic_only": True, "promotable": False, "resume_eligible": False,
            "training_data": False, "replay_write": False, "gradient_updates": False,
            "controller_closed": True, "finalized_clock_ns": clock,
            "complete": complete, "valid_trace_claim": complete, "failure": failure,
            "coverage": {"expected_attempts": self.expected_attempts,
                         "successful_terminals_observed": self._finish_count,
                         "observed_steps": len(self._steps), "max_steps": self.max_steps,
                         "observed_typed_resets": len(self._resets),
                         "expected_typed_resets": self.expected_attempts + 1,
                         "all_terminal_steps_included": self._pending is None,
                         "pending_phase": ("step" if pending and "requested" in pending else
                                           "policy" if pending else None)},
            "measurement_limits": {
                "observing_can_perturb_control_timing": True,
                "observer_adjusted_elapsed_is_estimate": True,
                "observer_overhead_excludes_final_commit_and_caller_hook_dispatch": True,
                "action_age_is_selection_not_actuator_apply_timestamp": True,
                "observer_never_authorizes_race_or_controller_actions": True,
                "state_hash_excludes": sorted(_VOLATILE_FRAME_FIELDS),
                "no_per_step_disk_io": True, "no_rng_or_models_created": True,
            },
            "observer_overhead_ns": copy.deepcopy(self._overhead),
            "stream_sha256": {name: digest.hexdigest() for name, digest in self._streams.items()},
            "resets": copy.deepcopy(self._resets), "steps": copy.deepcopy(self._steps),
            "pending": copy.deepcopy(pending),
        }
        payload["trace_content_sha256"] = _digest(payload)
        self._finalized = True
        return payload
