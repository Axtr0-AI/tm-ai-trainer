"""Bounded startup observation and pure evidence for passive-start admission.

The settle observer only reads a new pump and calls the supplied native safety
check; it never operates controls or resets. The original passive admission
criteria remain separate and unchanged. Pure record helpers call no native APIs.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict
from datetime import datetime, timedelta
from numbers import Integral, Real
from typing import Any, Protocol

from tmrl_speedrun.bridge.pump import CONTINUITY_HISTORY_CAPACITY, TelemetryPumpSnapshot
from tmrl_speedrun.protocol import ProtocolError, validate_frame
from tmrl_speedrun.types import RacePhase, TelemetryFrame

NEUTRAL_INPUT_TOLERANCE = 0.001
STARTUP_NEUTRAL_REQUIRED_FRAMES = 8
STARTUP_NEUTRAL_MIN_SPAN_NS = 50_000_000
STARTUP_NEUTRAL_TIMEOUT_NS = 2_000_000_000
STARTUP_NEUTRAL_MAX_AGE_NS = 100_000_000
_FRAME_FIELDS = (
    "protocol",
    "sequence",
    "plugin_time_ms",
    "session_id",
    "map_uid_fingerprint",
    "valid",
    "race_state",
    "finished",
    "race_time_ms",
    "start_time_ms",
    "end_time_ms",
    "lap_time_ms",
    "spawn_status",
    "position",
    "speed_mps",
    "input_steer",
    "input_gas",
    "input_brake",
    "checkpoint_count",
    "lap",
    "respawns",
    "receive_generation",
)


def _safe_value(value: Any, *, field: str, issues: list[dict[str, str]]) -> Any:
    """Copy JSON-compatible observations; never replace invalid evidence with good data."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Integral):
        integer = int(value)
        # Preserve exact custody timestamps when another reader uses JavaScript JSON.
        return str(integer) if abs(integer) > 2**53 - 1 else integer
    if isinstance(value, Real):
        number = float(value)
        if math.isfinite(number):
            return number
        issues.append({"field": field, "reason": "non_finite_numeric_value"})
        return None
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for index, (key, child) in enumerate(value.items()):
            if not isinstance(key, str):
                issues.append({"field": f"{field}.keys[{index}]", "reason": "non_string_key"})
                continue
            result[key] = _safe_value(child, field=f"{field}.{key}", issues=issues)
        return result
    if isinstance(value, (tuple, list)):
        return [
            _safe_value(child, field=f"{field}[{index}]", issues=issues)
            for index, child in enumerate(value)
        ]
    issues.append({"field": field, "reason": "unsupported_value_type"})
    return None


def passive_race_admission_record(
    frame: TelemetryFrame,
    *,
    observed_at_utc: str,
    observed_monotonic_ns: int,
    foreground_diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record ONLY the existing ACTIVE/not-finished/finite-neutral admission criteria.

    Chronology and optional foreground observations are separately labeled evidence,
    not additional gates or proof that the preceding native safety checks passed.
    No clock, game, model, filesystem, or Windows API is called here.
    """
    if not isinstance(frame, TelemetryFrame):
        raise TypeError("passive admission evidence requires an actual TelemetryFrame")
    if type(observed_monotonic_ns) is not int or observed_monotonic_ns <= 0:
        raise ValueError("observed_monotonic_ns must be a positive integer")
    if type(observed_at_utc) is not str:
        raise ValueError("observed_at_utc must be an explicit UTC ISO timestamp")
    try:
        timestamp = datetime.fromisoformat(observed_at_utc)
    except ValueError as exc:
        raise ValueError("observed_at_utc must be an explicit UTC ISO timestamp") from exc
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("observed_at_utc must be an explicit UTC ISO timestamp")
    if foreground_diagnostics is not None and not isinstance(foreground_diagnostics, Mapping):
        raise TypeError("foreground_diagnostics must be a mapping or absent")

    issues: list[dict[str, str]] = []
    try:
        phase: RacePhase | None = frame.race_phase
    except (TypeError, ValueError, OverflowError):
        phase = None
        issues.append({"field": "frame.race_phase", "reason": "lifecycle_classification_failed"})
    criteria = {"race_phase_active": phase == RacePhase.ACTIVE, "not_finished": not frame.finished}
    for name in ("input_steer", "input_gas", "input_brake"):
        value = getattr(frame, name)
        try:
            finite = math.isfinite(value)
            neutral = finite and abs(value) <= NEUTRAL_INPUT_TOLERANCE
        except (TypeError, ValueError, OverflowError):
            finite = neutral = False
        criteria[name + "_finite"] = bool(finite)
        criteria[name + "_neutral"] = bool(neutral)

    fields = {
        name: _safe_value(getattr(frame, name), field="frame." + name, issues=issues)
        for name in _FRAME_FIELDS
    }
    fields["race_phase"] = None if phase is None else phase.name.lower()
    received = frame.received_monotonic_ns
    timing: dict[str, Any] = {
        "observed_monotonic_ns_decimal": str(observed_monotonic_ns),
        "received_monotonic_ns_decimal": str(received) if type(received) is int else None,
        "receive_age_s": None,
        "received_not_after_observation": None,
        "clock_domain": "caller_supplied_monotonic",
        "nanosecond_units_are_not_a_clock_accuracy_claim": True,
    }
    if type(received) is not int or received <= 0:
        issues.append({"field": "frame.received_monotonic_ns", "reason": "unavailable_timestamp"})
    else:
        delta = observed_monotonic_ns - received
        timing["observed_minus_received_ns_decimal"] = str(delta)
        timing["received_not_after_observation"] = delta >= 0
        if delta >= 0:
            timing["receive_age_s"] = delta / 1_000_000_000
        else:
            issues.append({"field": "frame.received_monotonic_ns", "reason": "future_receipt"})

    foreground = _safe_value(foreground_diagnostics, field="foreground", issues=issues)
    foreground_findings: list[str] = []
    if foreground_diagnostics is not None:
        if foreground_diagnostics.get("foreground_is_null") is True:
            foreground_findings.append("foreground_window_is_null")
        foreground_hwnd = foreground_diagnostics.get("foreground_hwnd")
        trackmania_hwnd = foreground_diagnostics.get("trackmania_hwnd")
        if (
            type(foreground_hwnd) is int
            and type(trackmania_hwnd) is int
            and foreground_hwnd != trackmania_hwnd
        ):
            foreground_findings.append("foreground_and_trackmania_hwnd_differ")
        if foreground_diagnostics.get("foreground_is_trackmania") is False:
            foreground_findings.append("foreground_is_not_trackmania")

    failed = [name for name, passed in criteria.items() if not passed]
    return {
        "schema_version": 1,
        "kind": "tmrl_evaluation_passive_race_admission_v1",
        "observed_at_utc": observed_at_utc,
        "diagnostic_only": True,
        "gate_scope": "existing_active_neutral_check_only",
        "neutral_input_tolerance": NEUTRAL_INPUT_TOLERANCE,
        "passed": not failed,
        "criteria": criteria,
        "failed_criteria": failed,
        "failure_message": None
        if not failed
        else (
            "bounded unattended evaluation requires an active neutral race; failed criteria: "
            + ", ".join(failed)
        ),
        "frame": fields,
        "timing": timing,
        "foreground_diagnostics": foreground,
        "foreground_findings": foreground_findings,
        "foreground_findings_are_not_additional_admission_gates": True,
        "diagnostic_issues": issues,
        "fresh_race_or_map_or_foreground_safety_proven_by_this_record": False,
        "controls_or_focus_or_recovery_performed_by_helper": False,
    }


class StartupNeutralSettleError(RuntimeError):
    """A bounded observational gate failed; retain its complete observed prefix."""

    def __init__(self, message: str, evidence: dict[str, Any]) -> None:
        super().__init__(message)
        self.evidence = evidence


class _StartupPump(Protocol):
    def start(self) -> None: ...

    def startup_history_snapshot(
        self,
    ) -> tuple[TelemetryPumpSnapshot, tuple[TelemetryFrame, ...], int]: ...


def observe_startup_neutral_settle(
    pump: _StartupPump,
    *,
    owned_neutral_completed_monotonic_ns: int,
    expected_map_uid_fingerprint: int,
    ensure_foreground_safe: Callable[[], None],
    clock_ns: Callable[[], int] = time.monotonic_ns,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Observe <=2s of one new pump; never reset, apply input, or restore focus.

    Only a finite valid nonneutral prefix may settle. Every packet is retained;
    identity, lifecycle, provenance, freshness, ordering and native safety failures
    abort immediately. The original current-baseline admission remains mandatory.
    """
    issues: list[dict[str, str]] = []
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "kind": "tmrl_evaluation_startup_neutral_settle_v1",
        "passed": False,
        "required_neutral_frames": STARTUP_NEUTRAL_REQUIRED_FRAMES,
        "required_neutral_span_ns": STARTUP_NEUTRAL_MIN_SPAN_NS,
        "deadline_s": 2.0,
        "neutral_input_tolerance": NEUTRAL_INPUT_TOLERANCE,
        "owned_neutral_completed_monotonic_ns_decimal": str(owned_neutral_completed_monotonic_ns),
        "frames": [],
        "diagnostic_issues": issues,
        "consecutive_neutral_frames": 0,
        "nonneutral_prefix_or_interruption_frames": 0,
        "reader_start_clock_fence_wait_count": 0,
        "reader_start_clock_fence_completed_monotonic_ns_decimal": None,
        "controls_or_reset_or_focus_performed": False,
        "fresh_race_or_performance_or_transition_authority": False,
        "existing_single_passive_admission_still_required": True,
    }
    frames: tuple[TelemetryFrame, ...] = ()
    retained: tuple[TelemetryFrame, ...] = ()
    processed = 0
    suffix: list[TelemetryFrame] = []
    first: TelemetryFrame | None = None
    previous: TelemetryFrame | None = None
    try:
        if (
            type(owned_neutral_completed_monotonic_ns) is not int
            or owned_neutral_completed_monotonic_ns <= 0
            or type(expected_map_uid_fingerprint) is not int
            or expected_map_uid_fingerprint <= 0
        ):
            raise ValueError(
                "startup settle requires exact owned-neutral timestamp and expected map"
            )
        deadline_ns = owned_neutral_completed_monotonic_ns + STARTUP_NEUTRAL_TIMEOUT_NS
        before, prior, count = pump.startup_history_snapshot()
        if (
            type(count) is not int
            or count != 0
            or prior
            or type(before.connection_generation) is not int
            or before.connection_generation != 0
            or before.frame is not None
            or before.connected
        ):
            raise RuntimeError("startup settle requires a completely fresh reader-only pump")
        ensure_foreground_safe()
        while True:
            fence_now = clock_ns()
            if fence_now < owned_neutral_completed_monotonic_ns:
                raise RuntimeError("startup monotonic clock regressed before starting the reader")
            if fence_now >= deadline_ns:
                raise TimeoutError("startup settle deadline expired before starting the reader")
            if fence_now > owned_neutral_completed_monotonic_ns:
                break
            # A monotonic_ns clock can expose a coarse Windows clock bucket.
            # Start the fresh reader only after a strictly later tick, preserving
            # the strict post-neutral receipt check below without dropping data.
            sleep(min(0.01, (deadline_ns - fence_now) / 1_000_000_000))
            evidence["reader_start_clock_fence_wait_count"] += 1
            ensure_foreground_safe()
        if evidence["reader_start_clock_fence_wait_count"]:
            before, prior, count = pump.startup_history_snapshot()
            if (
                type(count) is not int
                or count != 0
                or prior
                or type(before.connection_generation) is not int
                or before.connection_generation != 0
                or before.frame is not None
                or before.connected
            ):
                raise RuntimeError("startup reader changed during the owned-neutral clock fence")
        fence_now = clock_ns()
        if fence_now <= owned_neutral_completed_monotonic_ns:
            raise RuntimeError("startup monotonic clock regressed before starting the reader")
        if fence_now >= deadline_ns:
            raise TimeoutError("startup settle deadline expired before starting the reader")
        evidence["reader_start_clock_fence_completed_monotonic_ns_decimal"] = str(fence_now)
        pump.start()
        while True:
            ensure_foreground_safe()
            now = clock_ns()
            if now >= deadline_ns:
                raise TimeoutError("startup neutral telemetry did not settle within two seconds")
            snapshot, frames, count = pump.startup_history_snapshot()
            now = clock_ns()
            captured = [
                _safe_value(asdict(frame), field=f"frames[{index}]", issues=issues)
                for index, frame in enumerate(frames)
            ]
            # Reconnect clears the pump buffer. Keep the already observed prefix
            # rather than replacing it with the new, rejected generation.
            prefix_preserved = len(frames) >= len(retained) and all(
                actual == prior_frame
                and actual.received_monotonic_ns == prior_frame.received_monotonic_ns
                and actual.receive_generation == prior_frame.receive_generation
                for actual, prior_frame in zip(frames, retained, strict=False)
            )
            if prefix_preserved:
                evidence["frames"] = captured
                retained = frames
            else:
                evidence["unexpected_replacement_history"] = captured
            evidence["received_frame_count"] = count
            evidence["connection_generation"] = snapshot.connection_generation
            if now >= deadline_ns:
                raise TimeoutError("startup settle deadline expired while observing history")
            if (
                not prefix_preserved
                or type(count) is not int
                or count != len(frames)
                or count > CONTINUITY_HISTORY_CAPACITY
                or count < processed
            ):
                raise RuntimeError("startup telemetry prefix was truncated or counters regressed")
            if (
                type(snapshot.connection_generation) is not int
                or snapshot.connection_generation not in {0, 1}
                or (first is not None and not snapshot.frame_is_current)
            ):
                raise RuntimeError("startup telemetry reconnected or lost its current generation")
            if frames and (not snapshot.frame_is_current or snapshot.frame != frames[-1]):
                raise RuntimeError("startup telemetry is not an atomic current history")
            if issues:
                raise RuntimeError("startup telemetry contains non-finite or unsupported values")
            for frame in frames[processed:]:
                validate_frame(frame)
                if (
                    any(
                        type(getattr(frame, name)) is not int
                        for name in (
                            "sequence",
                            "plugin_time_ms",
                            "session_id",
                            "race_time_ms",
                            "start_time_ms",
                            "map_uid_fingerprint",
                            "receive_generation",
                        )
                    )
                    or type(frame.valid) is not bool
                    or type(frame.finished) is not bool
                    or frame.protocol != "v1"
                    or not frame.valid
                    or frame.finished
                    or frame.race_phase is not RacePhase.ACTIVE
                    or frame.map_uid_fingerprint != expected_map_uid_fingerprint
                    or frame.session_id <= 0
                    or frame.receive_generation != 1
                ):
                    raise RuntimeError(
                        "startup frame has invalid active/map/session/generation identity"
                    )
                received = frame.received_monotonic_ns
                if (
                    type(received) is not int
                    or received <= owned_neutral_completed_monotonic_ns
                    or not 0 <= now - received <= STARTUP_NEUTRAL_MAX_AGE_NS
                ):
                    raise RuntimeError("startup frame is stale, future, or precedes owned neutral")
                if first is None:
                    first = frame
                if (
                    frame.session_id != first.session_id
                    or frame.start_time_ms != first.start_time_ms
                    or frame.receive_generation != first.receive_generation
                ):
                    raise RuntimeError("startup telemetry changed race or receive generation")
                if previous is not None and (
                    frame.sequence != previous.sequence + 1
                    or received < previous.received_monotonic_ns
                    or frame.plugin_time_ms < previous.plugin_time_ms
                    or frame.race_time_ms < previous.race_time_ms
                ):
                    raise RuntimeError("startup telemetry is missing, reordered, or regressing")
                if all(
                    abs(value) <= NEUTRAL_INPUT_TOLERANCE
                    for value in (frame.input_steer, frame.input_gas, frame.input_brake)
                ):
                    suffix.append(frame)
                else:
                    suffix.clear()
                    evidence["nonneutral_prefix_or_interruption_frames"] += 1
                previous = frame
                processed += 1
            evidence["consecutive_neutral_frames"] = len(suffix)
            span = (
                0
                if not suffix
                else suffix[-1].received_monotonic_ns - suffix[0].received_monotonic_ns
            )
            evidence["neutral_suffix_span_ns"] = span
            if (
                len(suffix) >= STARTUP_NEUTRAL_REQUIRED_FRAMES
                and span >= STARTUP_NEUTRAL_MIN_SPAN_NS
            ):
                # This iteration's native query preceded its atomic full-history
                # snapshot. Validate that snapshot, not a packet-free interval:
                # telemetry is allowed to keep arriving during native queries.
                final_now = clock_ns()
                if final_now >= deadline_ns:
                    raise TimeoutError("startup settle deadline expired while validating history")
                if (
                    not snapshot.frame_is_current
                    or snapshot.connection_generation != 1
                    or snapshot.frame is None
                    or snapshot.frame.receive_generation != 1
                    or not 0
                    <= final_now - snapshot.frame.received_monotonic_ns
                    <= STARTUP_NEUTRAL_MAX_AGE_NS
                ):
                    raise RuntimeError(
                        "startup telemetry became stale or disconnected before admission"
                    )
                evidence["passed"] = True
                evidence["completed_monotonic_ns_decimal"] = str(final_now)
                evidence["session_id"] = first.session_id if first is not None else None
                evidence["start_time_ms"] = first.start_time_ms if first is not None else None
                evidence["map_uid_fingerprint"] = expected_map_uid_fingerprint
                evidence["receive_generation"] = 1
                evidence["last_frame_sequence"] = snapshot.frame.sequence
                evidence["last_received_monotonic_ns_decimal"] = str(
                    snapshot.frame.received_monotonic_ns
                )
                return evidence
            sleep(min(0.01, max(0, deadline_ns - clock_ns()) / 1_000_000_000))
    except BaseException as exc:
        evidence["failure_type"] = type(exc).__name__
        evidence["failure_message"] = str(exc)
        raise StartupNeutralSettleError(str(exc), evidence) from exc


def startup_neutral_baseline_handoff_record(
    frame: TelemetryFrame,
    settle: Mapping[str, Any],
    *,
    history_snapshot: tuple[TelemetryPumpSnapshot, tuple[TelemetryFrame, ...], int],
    observed_monotonic_ns: int,
) -> dict[str, Any]:
    """Check the complete settle-to-baseline history, never latest-only endpoints.

    This pure check follows the original passive admission. No invalid, lifecycle
    or nonneutral packet may hide between its latest-value baseline and the
    settled anchor. The caller supplies a snapshot after its native safety query.
    """
    issues: list[dict[str, str]] = []
    criteria = {"settle_passed": settle.get("passed") is True}
    for name in ("session_id", "start_time_ms", "map_uid_fingerprint", "receive_generation"):
        expected = settle.get(name)
        criteria[name + "_unchanged"] = (
            type(expected) is int
            and type(getattr(frame, name)) is int
            and getattr(frame, name) == expected
        )
    last_sequence = settle.get("last_frame_sequence")
    criteria["packet_not_older_than_settle"] = (
        type(last_sequence) is int
        and type(frame.sequence) is int
        and frame.sequence >= last_sequence
    )
    try:
        receipt = settle["last_received_monotonic_ns_decimal"]
        if type(receipt) is not str or not receipt.isascii() or not receipt.isdigit():
            raise ValueError("settle receipt must be the recorded decimal timestamp")
        last_received = int(receipt)
        criteria["fresh_current_receipt"] = (
            type(observed_monotonic_ns) is int
            and observed_monotonic_ns > 0
            and last_received > 0
            and type(frame.received_monotonic_ns) is int
            and last_received <= frame.received_monotonic_ns <= observed_monotonic_ns
            and observed_monotonic_ns - frame.received_monotonic_ns <= STARTUP_NEUTRAL_MAX_AGE_NS
        )
    except (KeyError, TypeError, ValueError):
        criteria["fresh_current_receipt"] = False
    snapshot, history, count = history_snapshot
    captured = [
        _safe_value(asdict(item), field=f"history[{index}]", issues=issues)
        for index, item in enumerate(history)
    ]
    result = {
        "schema_version": 1,
        "kind": "tmrl_evaluation_startup_neutral_baseline_handoff_v1",
        "passed": False,
        "criteria": criteria,
        "frame": _safe_value(asdict(frame), field="frame", issues=issues),
        "history": captured,
        "received_frame_count": count,
        "connection_generation": snapshot.connection_generation,
        "observed_monotonic_ns_decimal": str(observed_monotonic_ns),
        "diagnostic_issues": issues,
        "existing_passive_neutral_criteria_changed": False,
        "controls_or_reset_or_focus_performed": False,
    }
    criteria["complete_uninterrupted_neutral_history"] = False
    try:
        settled_count = settle["received_frame_count"]
        if (
            issues
            or type(settled_count) is not int
            or settled_count < STARTUP_NEUTRAL_REQUIRED_FRAMES
            or type(count) is not int
            or not settled_count <= count == len(history) <= CONTINUITY_HISTORY_CAPACITY
            or type(snapshot.connection_generation) is not int
            or snapshot.connection_generation != 1
            or not snapshot.frame_is_current
            or snapshot.frame != history[-1]
            or snapshot.frame.received_monotonic_ns != history[-1].received_monotonic_ns
            or snapshot.frame.receive_generation != 1
            or captured[:settled_count] != settle.get("frames")
        ):
            raise ValueError("handoff history lost the complete settled prefix or generation")
        if not all(
            criteria[name] for name in criteria if name != "complete_uninterrupted_neutral_history"
        ):
            raise ValueError("handoff baseline identity or freshness changed")
        baseline_found = False
        previous: TelemetryFrame | None = None
        for item in history[settled_count - 1 :]:
            validate_frame(item)
            if (
                item.valid is not True
                or item.finished is not False
                or item.race_phase is not RacePhase.ACTIVE
                or any(
                    type(getattr(item, name)) is not int or getattr(item, name) != settle[name]
                    for name in (
                        "session_id",
                        "start_time_ms",
                        "map_uid_fingerprint",
                        "receive_generation",
                    )
                )
                or type(item.sequence) is not int
                or type(item.plugin_time_ms) is not int
                or type(item.race_time_ms) is not int
                or type(item.received_monotonic_ns) is not int
                or item.received_monotonic_ns > observed_monotonic_ns
                or not all(
                    math.isfinite(value) and abs(value) <= NEUTRAL_INPUT_TOLERANCE
                    for value in (item.input_steer, item.input_gas, item.input_brake)
                )
            ):
                raise ValueError(
                    "handoff contains invalid, nonneutral, or changed-identity telemetry"
                )
            if previous is not None and (
                item.sequence != previous.sequence + 1
                or item.received_monotonic_ns < previous.received_monotonic_ns
                or item.plugin_time_ms < previous.plugin_time_ms
                or item.race_time_ms < previous.race_time_ms
            ):
                raise ValueError("handoff telemetry is missing, reordered, or regressing")
            baseline_found |= (
                item == frame
                and item.received_monotonic_ns == frame.received_monotonic_ns
                and item.receive_generation == frame.receive_generation
            )
            previous = item
        if (
            not baseline_found
            or not 0
            <= observed_monotonic_ns - history[-1].received_monotonic_ns
            <= STARTUP_NEUTRAL_MAX_AGE_NS
        ):
            raise ValueError("handoff baseline is absent or current history is stale")
        criteria["complete_uninterrupted_neutral_history"] = True
    except (KeyError, TypeError, ValueError, OverflowError, ProtocolError) as exc:
        result["history_failure_type"] = type(exc).__name__
        result["history_failure_message"] = str(exc)
    result["passed"] = all(criteria.values())
    return result
