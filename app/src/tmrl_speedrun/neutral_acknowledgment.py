"""Pure prospective pre-teardown neutral observation; never operates a device.

The caller writes neutral FIRST, keeps its pump/device alive, and supplies the
complete retained packet path from a pre-write anchor. Receipt timestamps do
not establish cross-clock producer-after-write causality. This extra evidence
does NOT replace the independent first-eight-frame post-close proof.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from tmrl_speedrun.types import RacePhase, TelemetryFrame

KIND = "tmrl_pre_teardown_neutral_acknowledgment_v1"
ACK_TIMEOUT_NS = 250_000_000
MIN_NEUTRAL_SUFFIX_NS = 50_000_000
REQUIRED_NEUTRAL_FRAMES = 8
NEUTRAL_TOLERANCE = 0.001
MAX_OBSERVED_FRAMES = 512


def _integer(value: Any) -> bool:
    return type(value) is int and value >= 0


def _safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_repr": repr(value)}
    if isinstance(value, dict):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(item) for item in value]
    return value


def frame_evidence(frame: TelemetryFrame) -> dict[str, Any]:
    """Detached JSON-safe raw evidence, not validation or control authority."""
    if type(frame) is not TelemetryFrame:
        raise TypeError("frame evidence requires an exact telemetry frame")
    result: dict[str, Any] = _safe(dataclasses.asdict(frame))
    return result


def _same_frame(left: TelemetryFrame, right: TelemetryFrame) -> bool:
    return (
        left == right
        and left.receive_generation == right.receive_generation
        and left.received_monotonic_ns == right.received_monotonic_ns
    )


def _frame_integer_fields(frame: TelemetryFrame) -> bool:
    return (
        all(
            _integer(getattr(frame, name))
            for name in (
                "sequence",
                "plugin_time_ms",
                "session_id",
                "race_time_ms",
                "start_time_ms",
                "lap",
                "respawns",
                "receive_generation",
                "received_monotonic_ns",
                "race_state",
                "spawn_status",
                "map_uid_fingerprint",
            )
        )
        and 0 < frame.map_uid_fingerprint <= 0xFFFFFF
        and frame.sequence <= 0xFFFFFFFF
        and frame.plugin_time_ms <= 0xFFFFFFFF
        and 0 < frame.session_id <= 0xFFFFFFFF
        and type(frame.valid) is bool
        and type(frame.finished) is bool
    )


def _rich_input_failure(frame: TelemetryFrame) -> str | None:
    channels = (frame.input_steer, frame.input_gas, frame.input_brake)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in channels):
        return "nonfinite_or_invalid_rich_input"
    if not (
        -1.05 <= channels[0] <= 1.05
        and -0.05 <= channels[1] <= 1.05
        and min(abs(channels[2]), abs(channels[2] - 1)) <= 1e-5
    ):
        return "out_of_range_rich_input"
    return None


class NeutralAcknowledgmentError(RuntimeError):
    """Failed evidence is detached and retained for the caller's durable journal."""

    def __init__(self, reason: str, evidence: dict[str, Any]) -> None:
        super().__init__("pre-teardown neutral acknowledgment failed: " + reason)
        self.reason = reason
        self.evidence = evidence


class NeutralAcknowledgment:
    """Bounded complete-prefix verifier, with no I/O, clock reads or controls.

    An initial non-neutral prefix is retained, not hidden. Success requires a
    final contiguous neutral suffix advancing BOTH producer and receive clocks
    for >=50 ms, with >=8 distinct packets. The caller must validate every
    trailing packet in a history slice before acting on the returned success.
    """

    def __init__(self, anchor: TelemetryFrame, neutral_written_monotonic_ns: int) -> None:
        self._anchor = anchor
        self._last = anchor
        self._written = neutral_written_monotonic_ns
        self._observed: list[dict[str, Any]] = []
        self._status = "pending"
        self._failure: str | None = None
        self._last_observed_ns = neutral_written_monotonic_ns
        self._suffix_first: TelemetryFrame | None = None
        self._suffix_count = 0
        self._nonneutral_count = 0
        if (
            type(anchor) is not TelemetryFrame
            or not _integer(neutral_written_monotonic_ns)
            or neutral_written_monotonic_ns == 0
        ):
            self._fail("invalid_anchor_or_write_clock")
        assert isinstance(anchor, TelemetryFrame)
        if not _frame_integer_fields(anchor) or not self._rich(anchor):
            self._fail("anchor_rich_race_unavailable")
        input_failure = _rich_input_failure(anchor)
        if input_failure is not None:
            self._fail("anchor_" + input_failure)
        if (
            anchor.receive_generation <= 0
            or anchor.session_id <= 0
            or anchor.map_uid_fingerprint <= 0
            or anchor.start_time_ms <= 0
            or not _integer(anchor.received_monotonic_ns)
            or not 0
            <= neutral_written_monotonic_ns - anchor.received_monotonic_ns
            <= ACK_TIMEOUT_NS
        ):
            self._fail("anchor_not_fresh_before_neutral_write")

    @staticmethod
    def _rich(frame: TelemetryFrame) -> bool:
        if not (
            frame.protocol == "v1"
            and frame.valid is True
            and frame.spawn_status == 2
            and frame.race_time_ms > 0
        ):
            return False
        if frame.race_phase is RacePhase.ACTIVE:
            return not frame.finished and frame.race_state == 1
        return (
            frame.race_phase is RacePhase.FINISHED
            and frame.finished is True
            and frame.race_state == 11
        )

    @property
    def last_frame(self) -> TelemetryFrame:
        return self._last

    def _fail(self, reason: str) -> None:
        self._status, self._failure = "failed", reason
        raise NeutralAcknowledgmentError(reason, self.record())

    def observe(self, frame: TelemetryFrame, *, observed_monotonic_ns: int) -> bool:
        """Record one actual packet. Prefer observe_history for pump integration."""
        if self._failure is not None:
            raise NeutralAcknowledgmentError(self._failure, self.record())
        entry = self._capture(frame, observed_monotonic_ns)
        return self._consume(frame, observed_monotonic_ns, entry)

    def _capture(self, frame: TelemetryFrame, observed_monotonic_ns: int) -> dict[str, Any]:
        entry = {
            "frame": frame_evidence(frame)
            if type(frame) is TelemetryFrame
            else {"invalid_frame_type": type(frame).__name__},
            "observed_monotonic_ns": _safe(observed_monotonic_ns),
            "eligible_post_write_receipt": False,
            "neutral": False,
            "validation_status": "not_validated",
        }
        self._observed.append(entry)
        return entry

    def _consume(
        self, frame: TelemetryFrame, observed_monotonic_ns: int, entry: dict[str, Any]
    ) -> bool:
        if self._failure is not None:
            raise NeutralAcknowledgmentError(self._failure, self.record())
        if type(frame) is not TelemetryFrame:
            self._fail("observation_is_not_an_immutable_telemetry_frame")
        if len(self._observed) > MAX_OBSERVED_FRAMES:
            self._fail("bounded_frame_capacity_exceeded")
        if not _frame_integer_fields(frame):
            self._fail("invalid_packet_integer_fields")
        if (
            not _integer(observed_monotonic_ns)
            or observed_monotonic_ns < self._last_observed_ns
            or observed_monotonic_ns < frame.received_monotonic_ns
        ):
            self._fail("observation_clock_invalid_or_regressed")
        self._last_observed_ns = observed_monotonic_ns
        if observed_monotonic_ns - self._written >= ACK_TIMEOUT_NS:
            self._fail("neutral_acknowledgment_timeout")
        if not self._rich(frame):
            self._fail("rich_race_telemetry_unavailable_or_unknown")
        for name in (
            "session_id",
            "map_uid_fingerprint",
            "receive_generation",
            "start_time_ms",
            "lap",
            "respawns",
        ):
            if getattr(frame, name) != getattr(self._anchor, name):
                self._fail("race_identity_changed:" + name)
        if (
            not _integer(frame.sequence)
            or frame.sequence > 0xFFFFFFFF
            or frame.sequence != self._last.sequence + 1
        ):
            self._fail("packet_gap_duplicate_reorder_or_wrap")
        for name in ("received_monotonic_ns", "plugin_time_ms", "race_time_ms"):
            current, previous = getattr(frame, name), getattr(self._last, name)
            if (
                not _integer(current)
                or current < previous
                or current - previous > (ACK_TIMEOUT_NS if name.endswith("ns") else 250)
            ):
                self._fail("packet_clock_regressed_or_gap:" + name)
        if (
            frame.plugin_time_ms > 0xFFFFFFFF
            or observed_monotonic_ns - frame.received_monotonic_ns > ACK_TIMEOUT_NS
        ):
            self._fail("stale_packet_or_producer_clock_wrap")
        channels = (frame.input_steer, frame.input_gas, frame.input_brake)
        input_failure = _rich_input_failure(frame)
        if input_failure is not None:
            self._fail(input_failure)
        self._last = frame
        eligible = frame.received_monotonic_ns > self._written
        neutral = all(abs(value) <= NEUTRAL_TOLERANCE for value in channels)
        entry.update(
            eligible_post_write_receipt=eligible, neutral=neutral, validation_status="validated"
        )
        if eligible and neutral:
            if self._suffix_first is None:
                self._suffix_first = frame
            self._suffix_count += 1
        else:
            self._suffix_first, self._suffix_count = None, 0
            if not neutral:
                self._nonneutral_count += 1
        first = self._suffix_first
        passed = bool(
            first is not None
            and self._suffix_count >= REQUIRED_NEUTRAL_FRAMES
            and frame.received_monotonic_ns - first.received_monotonic_ns >= MIN_NEUTRAL_SUFFIX_NS
            and frame.plugin_time_ms - first.plugin_time_ms >= 50
        )
        self._status = "passed" if passed else "pending"
        return passed

    def observe_history(
        self, frames: tuple[TelemetryFrame, ...], *, observed_monotonic_ns: int
    ) -> bool:
        """Validate the complete inclusive slice, including any trailing failures."""
        if self._failure is not None:
            raise NeutralAcknowledgmentError(self._failure, self.record())
        if (
            type(frames) is not tuple
            or not 2 <= len(frames) <= MAX_OBSERVED_FRAMES + 1
            or type(frames[0]) is not TelemetryFrame
            or not _same_frame(frames[0], self._last)
        ):
            self._fail("complete_exact_history_anchor_missing")
        result = False
        # Capture the entire bounded actual slice BEFORE validation. An invalid
        # middle packet must not erase already supplied failure/trailing frames.
        if len(self._observed) + len(frames) - 1 > MAX_OBSERVED_FRAMES:
            self._fail("bounded_frame_capacity_exceeded")
        entries = [self._capture(frame, observed_monotonic_ns) for frame in frames[1:]]
        for frame, entry in zip(frames[1:], entries, strict=True):
            result = self._consume(frame, observed_monotonic_ns, entry)
        return result

    def expire(self, observed_monotonic_ns: int) -> None:
        """Check the deadline during a wait; never turn a timeout into a pass."""
        if self._failure is not None:
            raise NeutralAcknowledgmentError(self._failure, self.record())
        if not _integer(observed_monotonic_ns) or observed_monotonic_ns < self._last_observed_ns:
            self._fail("observation_clock_invalid_or_regressed")
        self._last_observed_ns = observed_monotonic_ns
        if observed_monotonic_ns - self._written >= ACK_TIMEOUT_NS:
            self._fail("neutral_acknowledgment_timeout")

    def record(self) -> dict[str, Any]:
        first = self._suffix_first
        return {
            "schema_version": 1,
            "kind": KIND,
            "ok": self._status == "passed",
            "status": self._status,
            "failure_reason": self._failure,
            "neutral_written_monotonic_ns": _safe(self._written),
            "deadline_monotonic_ns": self._written + ACK_TIMEOUT_NS
            if _integer(self._written)
            else None,
            "observed_monotonic_ns": _safe(self._last_observed_ns),
            "timeout_ns": ACK_TIMEOUT_NS,
            "neutral_tolerance": NEUTRAL_TOLERANCE,
            "required_neutral_frames": REQUIRED_NEUTRAL_FRAMES,
            "required_suffix_duration_ns": MIN_NEUTRAL_SUFFIX_NS,
            "anchor": _safe(dataclasses.asdict(self._anchor))
            if type(self._anchor) is TelemetryFrame
            else None,
            "observations": [_safe(item) for item in self._observed],
            "nonneutral_frames": self._nonneutral_count,
            "neutral_suffix_frames": self._suffix_count,
            "neutral_suffix_received_span_ns": 0
            if first is None
            else self._last.received_monotonic_ns - first.received_monotonic_ns,
            "neutral_suffix_producer_span_ms": 0
            if first is None
            else self._last.plugin_time_ms - first.plugin_time_ms,
            "producer_after_write_cross_clock_causality_claimed": False,
            "independent_first_eight_post_close_proof_still_required": True,
            "control_or_focus_or_restart_performed": False,
            "transitions_written": False,
            "historical_gate_changed": False,
        }
