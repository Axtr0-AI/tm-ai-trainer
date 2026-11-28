"""Passive one-finish lifecycle observation with a frozen deterministic policy.

This module deliberately has no replay, learner, optimizer, checkpoint writer, stochastic
policy, or results-screen input surface.  It drives exactly one normal deterministic attempt,
releases the controller at the legitimate finish, and then observes raw rich-v1 lifecycle
heartbeats while sending no further actions or restart requests.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.environment import EnvironmentStep, ResetResult
from tmrl_speedrun.training import _finish_time_ms, _unsafe_live_boundary_reason
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame


class PassiveFinishObservationError(RuntimeError):
    """Raised when the passive observation cannot prove every safety invariant."""


class PassiveObservationEnvironment(Protocol):
    def start(self) -> None: ...

    def reset(
        self,
        *,
        perform_restart: bool,
        timeout_s: float,
        restart_intent: str | None = None,
    ) -> ResetResult: ...

    def step(self, requested: Action) -> EnvironmentStep: ...

    def neutral(self) -> None: ...

    def close(self) -> None: ...


class PassiveObservationPolicy(Protocol):
    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action: ...

    def require_unchanged(self) -> str: ...


class PassiveLifecycleSource(Protocol):
    @property
    def connected(self) -> bool: ...

    @property
    def connection_count(self) -> int: ...

    def wait_for_frame(
        self,
        *,
        after_received_ns: int | None = None,
        valid_only: bool = True,
        timeout_s: float = 1.0,
    ) -> TelemetryFrame: ...


class PassiveObservationActuator(Protocol):
    def arm_no_restart_observation(self) -> None: ...

    def begin_lifecycle_capture(self, *, finish_received_monotonic_ns: int) -> None: ...

    def diagnostic_attestation(self) -> Mapping[str, Any]: ...


class _Clock(Protocol):
    def monotonic(self) -> float: ...

    def monotonic_ns(self) -> int: ...


@dataclass(frozen=True, slots=True)
class LifecycleFrameRecord:
    sample: int
    received_offset_ms: float
    protocol: str
    sequence: int
    plugin_time_ms: int
    session_id: int
    valid: bool
    race_time_ms: int
    finished: bool
    race_state: int
    start_time_ms: int
    end_time_ms: int
    spawn_status: int
    map_uid_fingerprint: int
    race_phase: str


@dataclass(frozen=True, slots=True)
class LifecycleSignatureCount:
    valid: bool
    session_id: int
    map_uid_fingerprint: int
    finished: bool
    race_state: int
    start_time_ms: int
    end_time_ms: int
    spawn_status: int
    race_phase: str
    frames: int


@dataclass(frozen=True, slots=True)
class PassiveFinishObservationResult:
    attempt_count: int
    finish_time_ms: int
    steps: int
    attempt_duration_s: float
    maximum_progress_m: float
    start_sequence: int
    finish_sequence: int
    start_time_ms: int
    finish_start_time_ms: int
    initial_reset_attempts: tuple[dict[str, Any], ...]
    capture_requested_s: float
    capture_observed_s: float
    capture_started_monotonic_ns: int
    capture_finished_monotonic_ns: int
    telemetry_connection_count_before: int
    telemetry_connection_count_after: int
    captured_frames: tuple[LifecycleFrameRecord, ...]
    lifecycle_signatures: tuple[LifecycleSignatureCount, ...]
    valid_frames: int
    invalid_frames: int
    first_sequence: int
    last_sequence: int
    maximum_inter_frame_gap_ms: float
    neutral_proof: dict[str, Any]
    actuator_attestation: dict[str, Any]
    parameter_digest_before: str
    parameter_digest_after: str
    environment_closed_monotonic_ns: int


def _attempts(environment: PassiveObservationEnvironment) -> list[dict[str, Any]]:
    attempts = getattr(environment, "last_reset_attempts", None)
    if not isinstance(attempts, list) or any(not isinstance(value, dict) for value in attempts):
        raise PassiveFinishObservationError(
            "environment did not expose the initial reset-attempt audit"
        )
    copied = [dict(value) for value in attempts]
    if (
        len(copied) != 1
        or copied[0].get("request_kind") != "configured_restart"
        or copied[0].get("physical_key") != "delete"
        or copied[0].get("restart_intent") is not None
        or copied[0].get("sent") is not True
        or copied[0].get("status") != "confirmed"
    ):
        raise PassiveFinishObservationError(
            "initial fresh start was not one confirmed production Delete"
        )
    return copied


def _require_active_identity(
    reset: ResetResult,
    *,
    expected_session_id: int,
    expected_map_uid_fingerprint: int,
) -> None:
    frame = reset.frame
    if (
        frame.protocol != "v1"
        or not frame.valid
        or frame.race_phase is not RacePhase.ACTIVE
        or frame.finished
        or frame.session_id != expected_session_id
        or frame.map_uid_fingerprint != expected_map_uid_fingerprint
        or frame.race_time_ms <= 0
        or frame.race_time_ms > 2500
    ):
        raise PassiveFinishObservationError(
            "initial restart did not prove a fresh same-session/map active race"
        )


def _record(frame: TelemetryFrame, *, sample: int, capture_started_ns: int) -> LifecycleFrameRecord:
    return LifecycleFrameRecord(
        sample=sample,
        received_offset_ms=(frame.received_monotonic_ns - capture_started_ns) / 1_000_000.0,
        protocol=frame.protocol,
        sequence=frame.sequence,
        plugin_time_ms=frame.plugin_time_ms,
        session_id=frame.session_id,
        valid=frame.valid,
        race_time_ms=frame.race_time_ms,
        finished=frame.finished,
        race_state=frame.race_state,
        start_time_ms=frame.start_time_ms,
        end_time_ms=frame.end_time_ms,
        spawn_status=frame.spawn_status,
        map_uid_fingerprint=frame.map_uid_fingerprint,
        race_phase=frame.race_phase.name.lower(),
    )


def _signatures(records: Sequence[LifecycleFrameRecord]) -> tuple[LifecycleSignatureCount, ...]:
    keys = [
        (
            record.valid,
            record.session_id,
            record.map_uid_fingerprint,
            record.finished,
            record.race_state,
            record.start_time_ms,
            record.end_time_ms,
            record.spawn_status,
            record.race_phase,
        )
        for record in records
    ]
    counts = Counter(keys)
    ordered = dict.fromkeys(keys)
    return tuple(
        LifecycleSignatureCount(
            valid=key[0],
            session_id=key[1],
            map_uid_fingerprint=key[2],
            finished=key[3],
            race_state=key[4],
            start_time_ms=key[5],
            end_time_ms=key[6],
            spawn_status=key[7],
            race_phase=key[8],
            frames=counts[key],
        )
        for key in ordered
    )


def _require_actuator_attestation(attestation: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(attestation)
    if (
        copied.get("armed_no_restart_observation") is not True
        or copied.get("lifecycle_capture_started") is not True
        or copied.get("initial_restart_requests") != 1
        or copied.get("post_arm_restart_requests") != 0
        or copied.get("finish_results_requests") != 0
        or copied.get("physical_restart_or_results_requests_delivered") != 1
        or copied.get("applied_actions_during_capture") != 0
        or copied.get("neutral_before_capture") is not True
    ):
        raise PassiveFinishObservationError(
            "actuator did not prove a neutral, input-free passive results capture"
        )
    latency_ms = copied.get("neutral_latency_from_finish_frame_ms")
    if (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or latency_ms < 0
        or latency_ms > 250.0
    ):
        raise PassiveFinishObservationError(
            "controller neutrality was not attested within 250 ms of the finish frame"
        )
    return copied


def run_passive_finish_lifecycle_observation(
    *,
    environment: PassiveObservationEnvironment,
    policy: PassiveObservationPolicy,
    lifecycle_source: PassiveLifecycleSource,
    observation_actuator: PassiveObservationActuator,
    initial_baseline: ResetResult,
    reset_timeout_s: float,
    maximum_attempt_s: float,
    maximum_steps: int,
    capture_duration_s: float,
    minimum_capture_frames: int = 8,
    _clock: _Clock = time,
) -> PassiveFinishObservationResult:
    """Drive one finish, then record lifecycle-only telemetry with no further input."""

    if reset_timeout_s <= 0 or maximum_attempt_s <= 0 or maximum_steps <= 0:
        raise ValueError("observation bounds must be positive")
    if not 8.0 <= capture_duration_s <= 10.0:
        raise ValueError("passive lifecycle capture duration must be in [8, 10] seconds")
    if minimum_capture_frames < 2:
        raise ValueError("minimum_capture_frames must be at least two")

    parameter_before = policy.require_unchanged()
    baseline = initial_baseline.frame
    if (
        baseline.protocol != "v1"
        or not baseline.valid
        or baseline.race_phase is not RacePhase.ACTIVE
        or baseline.finished
        or baseline.map_uid_fingerprint == 0
    ):
        raise PassiveFinishObservationError(
            "observation must be armed from a valid active rich-v1 map frame"
        )
    expected_session_id = baseline.session_id
    expected_map_uid_fingerprint = baseline.map_uid_fingerprint

    failure: BaseException | None = None
    result: PassiveFinishObservationResult | None = None
    closed_ns = 0
    try:
        environment.start()
        initial = environment.reset(
            perform_restart=True,
            timeout_s=reset_timeout_s,
            restart_intent=None,
        )
        _require_active_identity(
            initial,
            expected_session_id=expected_session_id,
            expected_map_uid_fingerprint=expected_map_uid_fingerprint,
        )
        initial_attempts = _attempts(environment)
        observation_actuator.arm_no_restart_observation()

        observation = initial.observation
        maximum_progress = initial.projection.max_arc_length_m
        steps = 0
        attempt_started = _clock.monotonic()
        terminal: EnvironmentStep | None = None
        while terminal is None:
            if steps >= maximum_steps or _clock.monotonic() - attempt_started >= maximum_attempt_s:
                raise PassiveFinishObservationError(
                    "the deterministic attempt exceeded its hard observation bound"
                )
            requested = policy.act(observation)
            step = environment.step(requested)
            unsafe = _unsafe_live_boundary_reason(
                step,
                expected_session_id=expected_session_id,
                expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            )
            if unsafe is not None:
                raise PassiveFinishObservationError("unsafe live attempt boundary: " + unsafe)
            steps += 1
            observation = step.observation
            maximum_progress = max(maximum_progress, step.projection.max_arc_length_m)
            if step.terminated or step.truncated:
                terminal = step

        if (
            terminal.reason != "finish"
            or not terminal.terminated
            or terminal.truncated
            or not terminal.frame.finished
            or terminal.frame.race_phase is not RacePhase.FINISHED
        ):
            raise PassiveFinishObservationError(
                "the one allowed deterministic attempt did not end in a legitimate finish"
            )
        finish_time_ms = _finish_time_ms(terminal.frame)
        if finish_time_ms <= 0:
            raise PassiveFinishObservationError("the legitimate finish has no positive final time")
        policy.require_unchanged()

        # RealtimeTrackmaniaEnvironment already neutralizes terminal steps. Repeat the write
        # synchronously before opening the passive window so this diagnostic has its own
        # explicit, auditable neutral boundary.
        environment.neutral()
        observation_actuator.begin_lifecycle_capture(
            finish_received_monotonic_ns=terminal.frame.received_monotonic_ns
        )
        capture_started_ns = _clock.monotonic_ns()
        capture_started = _clock.monotonic()
        capture_deadline = capture_started + capture_duration_s
        connection_before = lifecycle_source.connection_count
        if not lifecycle_source.connected:
            raise PassiveFinishObservationError(
                "telemetry was disconnected when passive lifecycle capture began"
            )

        records: list[LifecycleFrameRecord] = []
        valid_neutral_frames = 0
        max_abs_steer = 0.0
        max_gas = 0.0
        max_brake = 0.0
        after_ns = terminal.frame.received_monotonic_ns
        received_times: list[int] = []
        while _clock.monotonic() < capture_deadline:
            if not lifecycle_source.connected:
                raise PassiveFinishObservationError(
                    "telemetry disconnected during passive lifecycle capture"
                )
            remaining = capture_deadline - _clock.monotonic()
            try:
                frame = lifecycle_source.wait_for_frame(
                    after_received_ns=after_ns,
                    valid_only=False,
                    timeout_s=min(0.25, max(0.001, remaining)),
                )
            except TimeoutError:
                if _clock.monotonic() >= capture_deadline:
                    break
                raise PassiveFinishObservationError(
                    "fresh telemetry stopped during passive lifecycle capture"
                ) from None
            if frame.received_monotonic_ns <= after_ns:
                raise PassiveFinishObservationError(
                    "passive lifecycle source returned a stale telemetry frame"
                )
            after_ns = frame.received_monotonic_ns
            if records and frame.sequence <= records[-1].sequence:
                raise PassiveFinishObservationError(
                    "telemetry sequence did not strictly advance during passive capture"
                )
            if frame.protocol != "v1":
                raise PassiveFinishObservationError(
                    "passive lifecycle capture left the rich-v1 protocol"
                )
            if frame.session_id != expected_session_id:
                raise PassiveFinishObservationError(
                    "telemetry session identity changed during passive lifecycle capture"
                )
            if (
                frame.map_uid_fingerprint != 0
                and frame.map_uid_fingerprint != expected_map_uid_fingerprint
            ):
                raise PassiveFinishObservationError(
                    "telemetry map identity changed during passive lifecycle capture"
                )
            if frame.valid and (frame.map_uid_fingerprint != expected_map_uid_fingerprint):
                raise PassiveFinishObservationError(
                    "valid telemetry omitted the expected map identity during passive capture"
                )
            if frame.valid:
                valid_neutral_frames += 1
                max_abs_steer = max(max_abs_steer, abs(frame.input_steer))
                max_gas = max(max_gas, frame.input_gas)
                max_brake = max(max_brake, frame.input_brake)
            received_times.append(frame.received_monotonic_ns)
            records.append(
                _record(frame, sample=len(records) + 1, capture_started_ns=capture_started_ns)
            )

        capture_finished_ns = _clock.monotonic_ns()
        capture_observed_s = _clock.monotonic() - capture_started
        connection_after = lifecycle_source.connection_count
        if not lifecycle_source.connected or connection_after != connection_before:
            raise PassiveFinishObservationError(
                "telemetry connection changed during passive lifecycle capture"
            )
        if capture_observed_s + 0.001 < capture_duration_s:
            raise PassiveFinishObservationError(
                "passive lifecycle capture ended before its requested duration"
            )
        if len(records) < minimum_capture_frames:
            raise PassiveFinishObservationError(
                f"passive lifecycle capture observed {len(records)}/{minimum_capture_frames} frames"
            )
        if any(value > 0.001 for value in (max_abs_steer, max_gas, max_brake)):
            raise PassiveFinishObservationError(
                "valid post-finish telemetry showed non-neutral controller input"
            )

        attestation = _require_actuator_attestation(observation_actuator.diagnostic_attestation())
        parameter_after = policy.require_unchanged()
        maximum_gap_ms = max(
            ((later - earlier) / 1_000_000.0 for earlier, later in pairwise(received_times)),
            default=0.0,
        )
        result = PassiveFinishObservationResult(
            attempt_count=1,
            finish_time_ms=finish_time_ms,
            steps=steps,
            attempt_duration_s=_clock.monotonic() - attempt_started - capture_observed_s,
            maximum_progress_m=maximum_progress,
            start_sequence=initial.frame.sequence,
            finish_sequence=terminal.frame.sequence,
            start_time_ms=initial.frame.start_time_ms,
            finish_start_time_ms=terminal.frame.start_time_ms,
            initial_reset_attempts=tuple(initial_attempts),
            capture_requested_s=capture_duration_s,
            capture_observed_s=capture_observed_s,
            capture_started_monotonic_ns=capture_started_ns,
            capture_finished_monotonic_ns=capture_finished_ns,
            telemetry_connection_count_before=connection_before,
            telemetry_connection_count_after=connection_after,
            captured_frames=tuple(records),
            lifecycle_signatures=_signatures(records),
            valid_frames=sum(record.valid for record in records),
            invalid_frames=sum(not record.valid for record in records),
            first_sequence=records[0].sequence,
            last_sequence=records[-1].sequence,
            maximum_inter_frame_gap_ms=maximum_gap_ms,
            neutral_proof={
                "ok": True,
                "command_attested": True,
                "telemetry_valid_samples": valid_neutral_frames,
                "telemetry_neutrality": (
                    "confirmed" if valid_neutral_frames else "unavailable_on_invalid_frames"
                ),
                "max_abs_steer": max_abs_steer,
                "max_gas": max_gas,
                "max_brake": max_brake,
                "neutral_latency_from_finish_frame_ms": attestation[
                    "neutral_latency_from_finish_frame_ms"
                ],
                "post_finish_policy_actions": attestation["applied_actions_during_capture"],
                "post_finish_restart_requests": attestation["post_arm_restart_requests"],
                "post_finish_results_requests": attestation["finish_results_requests"],
            },
            actuator_attestation=attestation,
            parameter_digest_before=parameter_before,
            parameter_digest_after=parameter_after,
            environment_closed_monotonic_ns=0,
        )
    except BaseException as exc:
        failure = exc
    finally:
        try:
            environment.neutral()
        except BaseException as exc:
            if failure is None:
                failure = exc
        try:
            environment.close()
        except BaseException as exc:
            if failure is None:
                failure = exc
        closed_ns = _clock.monotonic_ns()

    if failure is not None:
        raise failure
    if result is None:
        raise PassiveFinishObservationError("passive lifecycle observation ended without a result")
    if result.parameter_digest_before != result.parameter_digest_after:
        raise PassiveFinishObservationError("frozen actor parameters changed during observation")
    final_attestation = _require_actuator_attestation(observation_actuator.diagnostic_attestation())
    return replace(
        result,
        actuator_attestation=final_attestation,
        environment_closed_monotonic_ns=closed_ns,
    )
