"""One-attempt live proof for the tightly gated Finish-results restart fallback.

This is diagnostic orchestration, not evaluation or training.  It accepts only a frozen
deterministic policy, stores no observations or actions, and exercises exactly one policy
attempt before proving the diagnostic actuator/audit boundary around the Finish UI.
"""

from __future__ import annotations

import hashlib
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.environment import EnvironmentStep, ResetResult
from tmrl_speedrun.training import _finish_time_ms, _unsafe_live_boundary_reason
from tmrl_speedrun.types import Action, RacePhase


class FinishResultsDiagnosticError(RuntimeError):
    """Raised when the bounded live diagnostic cannot prove every required invariant."""


class DiagnosticEnvironment(Protocol):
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


class DiagnosticPolicy(Protocol):
    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action: ...

    def require_unchanged(self) -> str: ...


class DiagnosticProbeActuator(Protocol):
    def arm_finished_results_probe(self) -> None: ...

    def diagnostic_attestation(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class FinishResultsDiagnosticResult:
    attempt_count: int
    finish_time_ms: int
    steps: int
    duration_s: float
    total_reward: float
    maximum_progress_m: float
    start_sequence: int
    finish_sequence: int
    initial_start_time_ms: int
    finish_start_time_ms: int
    restarted_sequence: int
    restarted_start_time_ms: int
    restarted_race_time_ms: int
    reset_evidence: tuple[str, ...]
    initial_reset_attempts: tuple[dict[str, Any], ...]
    finish_reset_attempts: tuple[dict[str, Any], ...]
    actuator_attestation: dict[str, Any]
    action_stream_sha256: str
    parameter_digest_before: str
    parameter_digest_after: str
    environment_closed_monotonic_ns: int


def _attempts(environment: DiagnosticEnvironment) -> list[dict[str, Any]]:
    attempts = getattr(environment, "last_reset_attempts", None)
    if not isinstance(attempts, list) or any(not isinstance(value, dict) for value in attempts):
        raise FinishResultsDiagnosticError("environment did not expose the reset-attempt audit")
    return [dict(value) for value in attempts]


def _evidence(environment: DiagnosticEnvironment) -> tuple[str, ...]:
    evidence = getattr(environment, "last_reset_evidence", None)
    if not isinstance(evidence, tuple) or any(not isinstance(value, str) for value in evidence):
        raise FinishResultsDiagnosticError("environment did not expose reset evidence")
    return evidence


def _require_active_identity(
    reset: ResetResult,
    *,
    expected_session_id: int,
    expected_map_uid_fingerprint: int,
    label: str,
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
        raise FinishResultsDiagnosticError(
            f"{label} did not prove a fresh same-session/map active race"
        )


def _require_initial_reset_audit(attempts: list[dict[str, Any]]) -> None:
    if len(attempts) != 1 or attempts[0].get("status") != "confirmed":
        raise FinishResultsDiagnosticError(
            "initial production restart was not confirmed by exactly one physical Delete"
        )
    if any(attempt.get("restart_intent") is not None for attempt in attempts):
        raise FinishResultsDiagnosticError("initial restart unexpectedly carried finish intent")
    if any(attempt.get("request_kind") != "configured_restart" for attempt in attempts):
        raise FinishResultsDiagnosticError("initial restart used a non-production request kind")


def _require_fallback_audit(
    *,
    attempts: list[dict[str, Any]],
    attestation: Mapping[str, Any],
    expected_session_id: int,
    expected_map_uid_fingerprint: int,
    reset_timeout_s: float,
) -> tuple[str, ...]:
    if len(attempts) != 2:
        raise FinishResultsDiagnosticError(
            f"finish fallback must contain exactly two audited requests, observed {len(attempts)}"
        )
    delete, fallback = attempts
    if (
        delete.get("request_kind") != "configured_restart"
        or delete.get("physical_key") != "delete"
        or delete.get("restart_intent") != "finish"
        or delete.get("sent") is not True
        or delete.get("status") != "results_screen_attested"
        or delete.get("evidence")
    ):
        raise FinishResultsDiagnosticError(
            "the positively attested normal Delete audit is not exact"
        )
    gate = fallback.get("gate")
    if (
        fallback.get("request_kind") != "finish_results_improve_fallback"
        or fallback.get("physical_key") != "enter"
        or fallback.get("restart_intent") != "finish"
        or fallback.get("sent") is not True
        or fallback.get("status") != "confirmed"
        or not isinstance(gate, dict)
        or gate.get("baseline_finish_ui_proven") is not True
        or gate.get("baseline_session_id") != expected_session_id
        or gate.get("baseline_map_uid_fingerprint") != expected_map_uid_fingerprint
        or type(gate.get("baseline_start_time_ms")) is not int
        or gate["baseline_start_time_ms"] <= 0
        or gate.get("caller_restart_intent") != "finish"
        or gate.get("configured_restart_attempts") != 1
        or type(gate.get("invalid_results_heartbeats")) is not int
        or gate["invalid_results_heartbeats"] < 2
        or gate.get("positive_end_round_results_heartbeats") is not True
        or type(gate.get("evidence_window_ms")) is not int
        or type(gate.get("minimum_confirmation_ms")) is not int
        or not 750 <= gate["minimum_confirmation_ms"] <= 1500
        or gate["evidence_window_ms"] < gate["minimum_confirmation_ms"]
        or gate.get("same_map_session_episode_generation") is not True
        or gate.get("same_connection_generation") is not True
        or gate.get("fixed_physical_key") != "enter"
    ):
        raise FinishResultsDiagnosticError("the one-shot Enter fallback audit is not exact")

    delete_baseline = delete.get("baseline")
    if (
        not isinstance(delete_baseline, dict)
        or delete_baseline.get("role") != "baseline"
        or delete_baseline.get("protocol") != "v1"
        or delete_baseline.get("valid") is not True
        or delete_baseline.get("session_id") != expected_session_id
        or delete_baseline.get("map_uid_fingerprint") != expected_map_uid_fingerprint
        or delete_baseline.get("start_time_ms") != gate["baseline_start_time_ms"]
        or delete_baseline.get("race_phase") != "finished"
        or delete_baseline.get("race_state") != 11
        or delete_baseline.get("finished") is not True
    ):
        raise FinishResultsDiagnosticError(
            "normal Delete was not bound to the accepted rich-v1 Finish(11) frame"
        )

    delete_started_ns = delete.get("request_started_monotonic_ns")
    delete_completed_ns = delete.get("request_completed_monotonic_ns")
    delete_attested_ns = delete.get("confirmation_finished_monotonic_ns")
    fallback_started_ns = fallback.get("request_started_monotonic_ns")
    if (
        type(delete_started_ns) is not int
        or type(delete_completed_ns) is not int
        or type(delete_attested_ns) is not int
        or type(fallback_started_ns) is not int
        or not delete_started_ns <= delete_completed_ns <= delete_attested_ns
        or fallback_started_ns < delete_attested_ns
    ):
        raise FinishResultsDiagnosticError(
            "the Enter attempt did not begin after the results-screen attestation completed"
        )
    evidence_window_ns = gate["evidence_window_ms"] * 1_000_000
    delete_attestation_ns = delete_attested_ns - delete_started_ns
    if delete_attestation_ns < evidence_window_ns:
        raise FinishResultsDiagnosticError(
            "the Delete attestation is shorter than its positive results evidence window"
        )
    if delete_attestation_ns >= int(reset_timeout_s * 1_000_000_000):
        raise FinishResultsDiagnosticError(
            "the results-screen attestation waited for the full reset timeout"
        )

    delete_trace = delete.get("trace")
    if not isinstance(delete_trace, list) or not delete_trace:
        raise FinishResultsDiagnosticError("normal Delete attestation trace is missing")
    positive_end_round = [
        record
        for record in delete_trace
        if isinstance(record, dict)
        and record.get("role") == "observed"
        and record.get("protocol") == "v1"
        and record.get("session_id") == expected_session_id
        and record.get("map_uid_fingerprint") == expected_map_uid_fingerprint
        and record.get("valid") is False
        and record.get("race_phase") == "unavailable"
        and record.get("race_state") == 6
        and record.get("spawn_status") == 0
        and record.get("finished") is False
        and record.get("race_time_ms") == 0
        and record.get("start_time_ms") == 0
        and record.get("end_time_ms") == 0
    ]
    if len(positive_end_round) != gate["invalid_results_heartbeats"]:
        raise FinishResultsDiagnosticError(
            "normal Delete trace does not match its positive EndRound attestation"
        )
    latest_end_round_sequence = fallback.get("latest_end_round_sequence_before_input")
    positive_sequences = [record.get("sequence") for record in positive_end_round]
    positive_received_ns = [
        record.get("received_monotonic_ns") for record in positive_end_round
    ]
    if (
        type(latest_end_round_sequence) is not int
        or any(type(sequence) is not int for sequence in positive_sequences)
        or any(type(received_ns) is not int for received_ns in positive_received_ns)
    ):
        raise FinishResultsDiagnosticError(
            "Enter was not bound to the newest attested EndRound heartbeat"
        )
    latest_end_round_sequence_value = latest_end_round_sequence
    positive_sequence_values = cast(list[int], positive_sequences)
    positive_received_values = cast(list[int], positive_received_ns)
    if any(
        later <= earlier for earlier, later in pairwise(positive_sequence_values)
    ) or any(
        later <= earlier for earlier, later in pairwise(positive_received_values)
    ):
        raise FinishResultsDiagnosticError(
            "the positive EndRound heartbeat trace was not continuous and advancing"
        )
    if (
        positive_received_values[-1] - positive_received_values[0]
        < evidence_window_ns
        or latest_end_round_sequence_value < positive_sequence_values[-1]
    ):
        raise FinishResultsDiagnosticError(
            "Enter was not bound to the newest attested EndRound heartbeat"
        )

    delete_command_id = delete.get("command_id")
    if (
        not isinstance(delete_command_id, str)
        or not delete_command_id
        or fallback.get("command_id") != delete_command_id
    ):
        raise FinishResultsDiagnosticError(
            "Delete and Enter were not owned by one reset command"
        )

    suppressed = attestation.get("post_arm_restart_requests")
    enters = attestation.get("finish_results_requests")
    initial_restarts = attestation.get("initial_restart_requests")
    if (
        attestation.get("schema_version") != 1
        or attestation.get("kind")
        != "tmrl_finish_results_fallback_actuator_attestation"
        or attestation.get("armed") is not True
        or attestation.get("fixed_finish_results_key") != "enter"
        or not isinstance(initial_restarts, list)
        or len(initial_restarts) != 1
        or initial_restarts[0].get("status") != "delivered"
        or initial_restarts[0].get("delivered") is not True
        or not isinstance(suppressed, list)
        or len(suppressed) != 1
        or suppressed[0].get("suppressed") is not True
        or suppressed[0].get("delivered") is not False
        or not isinstance(enters, list)
        or len(enters) != 1
        or enters[0].get("physical_key") != "enter"
        or enters[0].get("status") != "delivered"
        or attestation.get("physical_requests_delivered") != 2
        or attestation.get("maximum_physical_requests") != 2
    ):
        raise FinishResultsDiagnosticError(
            "diagnostic actuator did not prove one suppressed Delete and one delivered Enter"
        )

    trace = fallback.get("trace")
    if not isinstance(trace, list):
        raise FinishResultsDiagnosticError("fallback trace is missing")
    countdown_indices: list[int] = []
    active_indices: list[int] = []
    for index, record in enumerate(trace):
        if not isinstance(record, dict) or record.get("session_id") != expected_session_id:
            raise FinishResultsDiagnosticError("fallback trace changed or omitted session identity")
        if record.get("valid") is True and (
            record.get("map_uid_fingerprint") != expected_map_uid_fingerprint
        ):
            raise FinishResultsDiagnosticError("fallback trace changed map identity")
        phase = record.get("race_phase")
        if phase == "countdown":
            countdown_indices.append(index)
        elif phase == "active":
            active_indices.append(index)
    if not countdown_indices or not active_indices or min(active_indices) <= min(countdown_indices):
        raise FinishResultsDiagnosticError(
            "fallback trace did not prove countdown followed by active race telemetry"
        )
    evidence = fallback.get("evidence")
    required = {"start_time_advanced", "active_timer_progressed", "effective_spawned"}
    if not isinstance(evidence, list) or not required.issubset(evidence):
        raise FinishResultsDiagnosticError("fallback reset evidence is incomplete")
    return tuple(str(value) for value in evidence)


def run_finish_results_fallback_diagnostic(
    *,
    environment: DiagnosticEnvironment,
    policy: DiagnosticPolicy,
    probe_actuator: DiagnosticProbeActuator,
    initial_baseline: ResetResult,
    reset_timeout_s: float,
    maximum_attempt_s: float,
    maximum_steps: int,
) -> FinishResultsDiagnosticResult:
    """Drive one deterministic finish, prove the gated Enter fallback, then close neutral."""

    if reset_timeout_s <= 0 or maximum_attempt_s <= 0 or maximum_steps <= 0:
        raise ValueError("diagnostic bounds must be positive")
    parameter_before = policy.require_unchanged()
    baseline = initial_baseline.frame
    if (
        baseline.protocol != "v1"
        or not baseline.valid
        or baseline.race_phase is not RacePhase.ACTIVE
        or baseline.finished
        or baseline.map_uid_fingerprint == 0
    ):
        raise FinishResultsDiagnosticError(
            "diagnostic must be armed from a valid active rich-v1 map frame"
        )
    expected_session_id = baseline.session_id
    expected_map_uid_fingerprint = baseline.map_uid_fingerprint
    failure: BaseException | None = None
    result: FinishResultsDiagnosticResult | None = None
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
            label="initial production restart",
        )
        initial_attempts = _attempts(environment)
        _require_initial_reset_audit(initial_attempts)
        probe_actuator.arm_finished_results_probe()

        observation = initial.observation
        maximum_progress = initial.projection.max_arc_length_m
        total_reward = 0.0
        steps = 0
        action_digest = hashlib.sha256()
        started = time.perf_counter()
        terminal: EnvironmentStep | None = None
        while terminal is None:
            if steps >= maximum_steps or time.perf_counter() - started >= maximum_attempt_s:
                raise FinishResultsDiagnosticError(
                    "the single deterministic attempt exceeded its hard diagnostic bound"
                )
            requested = policy.act(observation)
            step = environment.step(requested)
            unsafe = _unsafe_live_boundary_reason(
                step,
                expected_session_id=expected_session_id,
                expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            )
            if unsafe is not None:
                raise FinishResultsDiagnosticError("unsafe live attempt boundary: " + unsafe)
            steps += 1
            observation = step.observation
            total_reward += step.reward
            maximum_progress = max(maximum_progress, step.projection.max_arc_length_m)
            action_digest.update(struct.pack(">Q", steps))
            action_digest.update(struct.pack(">ddd", *step.executed_action.as_tuple()))
            if step.terminated or step.truncated:
                terminal = step

        if (
            terminal.reason != "finish"
            or not terminal.terminated
            or terminal.truncated
            or not terminal.frame.finished
            or terminal.frame.race_phase is not RacePhase.FINISHED
        ):
            raise FinishResultsDiagnosticError(
                "the one allowed deterministic attempt did not end in a legitimate finish"
            )
        finish_time_ms = _finish_time_ms(terminal.frame)
        if finish_time_ms <= 0:
            raise FinishResultsDiagnosticError("the legitimate finish has no positive final time")
        policy.require_unchanged()

        environment.neutral()
        restarted = environment.reset(
            perform_restart=True,
            timeout_s=reset_timeout_s,
            restart_intent="finish",
        )
        _require_active_identity(
            restarted,
            expected_session_id=expected_session_id,
            expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            label="finish-results fallback",
        )
        finish_attempts = _attempts(environment)
        attestation = dict(probe_actuator.diagnostic_attestation())
        reset_evidence = _require_fallback_audit(
            attempts=finish_attempts,
            attestation=attestation,
            expected_session_id=expected_session_id,
            expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            reset_timeout_s=reset_timeout_s,
        )
        if restarted.frame.start_time_ms <= terminal.frame.start_time_ms:
            raise FinishResultsDiagnosticError("fallback did not advance the race start time")
        parameter_after = policy.require_unchanged()
        result = FinishResultsDiagnosticResult(
            attempt_count=1,
            finish_time_ms=finish_time_ms,
            steps=steps,
            duration_s=time.perf_counter() - started,
            total_reward=total_reward,
            maximum_progress_m=maximum_progress,
            start_sequence=initial.frame.sequence,
            finish_sequence=terminal.frame.sequence,
            initial_start_time_ms=initial.frame.start_time_ms,
            finish_start_time_ms=terminal.frame.start_time_ms,
            restarted_sequence=restarted.frame.sequence,
            restarted_start_time_ms=restarted.frame.start_time_ms,
            restarted_race_time_ms=restarted.frame.race_time_ms,
            reset_evidence=reset_evidence,
            initial_reset_attempts=tuple(initial_attempts),
            finish_reset_attempts=tuple(finish_attempts),
            actuator_attestation=attestation,
            action_stream_sha256=action_digest.hexdigest(),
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
        closed_ns = time.monotonic_ns()

    if failure is not None:
        raise failure
    if result is None:
        raise FinishResultsDiagnosticError("diagnostic ended without a result")
    if result.parameter_digest_before != result.parameter_digest_after:
        raise FinishResultsDiagnosticError("frozen actor parameters changed during diagnostic")
    return replace(result, environment_closed_monotonic_ns=closed_ns)
