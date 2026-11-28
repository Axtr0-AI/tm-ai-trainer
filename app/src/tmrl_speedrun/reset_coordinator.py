"""Single typed authority for project-generated Trackmania reset commands."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ResetCoordinatorError(RuntimeError):
    """A reset request was stale, duplicated, or inconsistent with live identity."""


@dataclass(frozen=True, slots=True)
class ResetBinding:
    session_id: int
    map_fingerprint: int
    episode_id: int
    telemetry_generation: int
    start_time_ms: int

    def __post_init__(self) -> None:
        for name in (
            "session_id",
            "map_fingerprint",
            "episode_id",
            "telemetry_generation",
            "start_time_ms",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"reset binding {name} must be a non-negative integer")
        if self.session_id == 0 or self.map_fingerprint == 0:
            raise ValueError("reset binding requires a nonzero session and map fingerprint")


@dataclass(frozen=True, slots=True)
class ResetRequest:
    binding: ResetBinding
    source: str
    reason_code: str
    race_state: int
    finished_recently: bool
    progress_m: float
    speed_kmh: float
    evidence_window_ms: int = 0

    def __post_init__(self) -> None:
        if not self.source or not self.reason_code:
            raise ValueError("reset request source and reason code must be nonempty")
        if not math.isfinite(self.progress_m) or not math.isfinite(self.speed_kmh):
            raise ValueError("reset request progress and speed must be finite")
        if self.evidence_window_ms < 0:
            raise ValueError("reset evidence window must be non-negative")


@dataclass(slots=True)
class ResetCommand:
    command_id: str
    request: ResetRequest
    created_monotonic_ns: int
    actions_sent: set[str] = field(default_factory=set)
    actions_delivered: set[str] = field(default_factory=set)
    state: str = "pending"


@dataclass(frozen=True, slots=True)
class RespawnProbeRequest:
    """Identity-bound request for one diagnostic Backspace command.

    A respawn probe is deliberately not an episode reset.  It is audited by the same
    authority, but it does not consume the episode's one normal-restart allowance or
    participate in the post-reset cooldown.
    """

    binding: ResetBinding
    source: str
    reason_code: str
    race_state: int
    progress_m: float
    speed_kmh: float
    baseline_respawns: int
    respawn_applicable: bool
    finished_recently: bool = False
    evidence_window_ms: int = 0

    def __post_init__(self) -> None:
        if not self.source or not self.reason_code:
            raise ValueError("respawn probe source and reason code must be nonempty")
        if not math.isfinite(self.progress_m) or not math.isfinite(self.speed_kmh):
            raise ValueError("respawn probe progress and speed must be finite")
        if (
            isinstance(self.baseline_respawns, bool)
            or not isinstance(self.baseline_respawns, int)
            or self.baseline_respawns < 0
        ):
            raise ValueError(
                "respawn probe baseline respawns must be a non-negative integer"
            )
        if not isinstance(self.respawn_applicable, bool):
            raise ValueError("respawn probe applicability must be boolean")


@dataclass(slots=True)
class RespawnProbeCommand:
    """One typed, audited, non-episode-ending physical respawn command."""

    command_id: str
    request: RespawnProbeRequest
    created_monotonic_ns: int
    action_authorized: bool = False
    action_delivered: bool = False
    state: str = "pending"


class ResetCoordinator:
    """Deduplicate, identity-bind, audit, and expire every physical reset request."""

    def __init__(
        self,
        audit_path: Path | None,
        *,
        cooldown_s: float = 2.0,
    ) -> None:
        if cooldown_s < 0.0 or not math.isfinite(cooldown_s):
            raise ValueError("reset cooldown must be finite and non-negative")
        self.audit_path = None if audit_path is None else audit_path.resolve()
        self.cooldown_ns = int(cooldown_s * 1e9)
        self._lock = threading.RLock()
        self._counter = 0
        self._active: ResetCommand | None = None
        self._active_probe: RespawnProbeCommand | None = None
        self._consumed_bindings: set[ResetBinding] = set()
        self._probed_bindings: set[ResetBinding] = set()
        self._last_completed_monotonic_ns: int | None = None
        self._last_record: dict[str, Any] | None = None
        self._unexpected_mid_lap_resets = 0
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            if self.audit_path.exists():
                raise RuntimeError("reset-event audit path must be new for each run")

    @property
    def active_command(self) -> ResetCommand | None:
        with self._lock:
            return self._active

    @property
    def active_respawn_probe(self) -> RespawnProbeCommand | None:
        with self._lock:
            return self._active_probe

    def begin(self, request: ResetRequest) -> ResetCommand:
        with self._lock:
            now_ns = time.monotonic_ns()
            if self._active_probe is not None:
                self._append(
                    self._record(
                        self._active_probe,
                        action="none",
                        result="overlapping_episode_reset_rejected",
                        timestamp_ns=now_ns,
                    )
                )
                raise ResetCoordinatorError(
                    "a diagnostic respawn probe is already pending for this environment"
                )
            if self._active is not None:
                self._append(
                    self._record(
                        self._active,
                        action="none",
                        result="duplicate_request_rejected",
                        timestamp_ns=now_ns,
                    )
                )
                raise ResetCoordinatorError(
                    "another reset command is already pending for this environment"
                )
            if request.binding in self._consumed_bindings:
                raise ResetCoordinatorError(
                    "a reset command was already consumed for this exact episode generation"
                )
            if (
                self._last_completed_monotonic_ns is not None
                and now_ns - self._last_completed_monotonic_ns < self.cooldown_ns
            ):
                raise ResetCoordinatorError(
                    "reset request arrived during the confirmed-new-race cooldown"
                )
            self._counter += 1
            command = ResetCommand(
                command_id=(
                    f"{request.binding.session_id:08x}-"
                    f"{request.binding.telemetry_generation:06d}-"
                    f"{now_ns:016x}-{self._counter:06d}"
                ),
                request=request,
                created_monotonic_ns=now_ns,
            )
            self._active = command
            self._consumed_bindings.add(request.binding)
            self._append(
                self._record(
                    command,
                    action="none",
                    result="requested",
                    timestamp_ns=now_ns,
                )
            )
            return command

    def begin_respawn_probe(
        self,
        request: RespawnProbeRequest,
    ) -> RespawnProbeCommand:
        """Begin one Backspace probe without consuming the episode reset binding."""

        with self._lock:
            now_ns = time.monotonic_ns()
            if self._active is not None:
                self._append(
                    self._record(
                        self._active,
                        action="none",
                        result="overlapping_respawn_probe_rejected",
                        timestamp_ns=now_ns,
                    )
                )
                raise ResetCoordinatorError(
                    "an episode reset command is already pending for this environment"
                )
            if self._active_probe is not None:
                self._append(
                    self._record(
                        self._active_probe,
                        action="none",
                        result="duplicate_probe_request_rejected",
                        timestamp_ns=now_ns,
                    )
                )
                raise ResetCoordinatorError(
                    "another diagnostic respawn probe is already pending"
                )
            if request.binding in self._consumed_bindings:
                raise ResetCoordinatorError(
                    "the episode reset binding was already consumed before the respawn probe"
                )
            if request.binding in self._probed_bindings:
                raise ResetCoordinatorError(
                    "a respawn probe was already consumed for this exact episode generation"
                )
            self._counter += 1
            command = RespawnProbeCommand(
                command_id=(
                    f"probe-{request.binding.session_id:08x}-"
                    f"{request.binding.telemetry_generation:06d}-"
                    f"{now_ns:016x}-{self._counter:06d}"
                ),
                request=request,
                created_monotonic_ns=now_ns,
            )
            self._active_probe = command
            self._probed_bindings.add(request.binding)
            self._append(
                self._record(
                    command,
                    action="none",
                    result="requested",
                    timestamp_ns=now_ns,
                )
            )
            return command

    def authorize_respawn_probe(
        self,
        command: RespawnProbeCommand,
        *,
        current_binding: ResetBinding,
    ) -> None:
        """Authorize exactly one Backspace after revalidating the original binding."""

        with self._lock:
            self._require_active_probe(command)
            if current_binding != command.request.binding:
                self._expire_probe_locked(command, "stale_generation_or_episode")
                raise ResetCoordinatorError(
                    "respawn probe identity became stale before physical input"
                )
            if command.action_authorized:
                self._append(
                    self._record(
                        command,
                        action="backspace_once",
                        result="duplicate_action_rejected",
                    )
                )
                raise ResetCoordinatorError(
                    "respawn probe already authorized its one Backspace action"
                )
            command.action_authorized = True
            command.state = "action_sent"
            self._append(
                self._record(
                    command,
                    action="backspace_once",
                    result="authorized",
                )
            )

    def record_respawn_probe_sent(self, command: RespawnProbeCommand) -> None:
        """Durably attest Backspace delivery after the actuator returned."""

        with self._lock:
            self._require_active_probe(command)
            if not command.action_authorized:
                raise ResetCoordinatorError("respawn probe Backspace was not authorized")
            if command.action_delivered:
                raise ResetCoordinatorError(
                    "respawn probe Backspace was already recorded as delivered"
                )
            command.action_delivered = True
            self._append(
                self._record(command, action="backspace_once", result="sent")
            )

    def validate_respawn_probe_binding(
        self,
        command: RespawnProbeCommand,
        *,
        current_binding: ResetBinding,
    ) -> None:
        """Fail closed on session, map, episode, or connection-generation drift."""

        with self._lock:
            self._require_active_probe(command)
            baseline = command.request.binding
            same_identity = (
                current_binding.session_id == baseline.session_id
                and current_binding.map_fingerprint == baseline.map_fingerprint
                and current_binding.episode_id == baseline.episode_id
                and current_binding.telemetry_generation
                == baseline.telemetry_generation
            )
            valid_start = (
                current_binding.start_time_ms == baseline.start_time_ms
                if command.request.respawn_applicable
                else current_binding.start_time_ms >= baseline.start_time_ms
            )
            if not same_identity or not valid_start:
                self._expire_probe_locked(command, "stale_generation_or_episode")
                raise ResetCoordinatorError(
                    "respawn probe identity became stale while awaiting confirmation"
                )

    def confirm_respawn_probe(
        self,
        command: RespawnProbeCommand,
        *,
        observed_start_time_ms: int,
        observed_respawns: int,
        classification: str,
    ) -> None:
        """Confirm only the topology-specific effect of the delivered Backspace."""

        with self._lock:
            self._require_active_probe(command)
            if not command.action_delivered:
                raise ResetCoordinatorError(
                    "respawn probe confirmation is forbidden before Backspace delivery"
                )
            request = command.request
            if request.respawn_applicable:
                valid = (
                    classification == "respawn"
                    and observed_start_time_ms == request.binding.start_time_ms
                    and observed_respawns == request.baseline_respawns + 1
                )
                result = "same_race_respawn_confirmed"
            else:
                valid = (
                    classification == "restart_before_first_checkpoint"
                    and observed_start_time_ms > request.binding.start_time_ms
                )
                result = "checkpointless_restart_confirmed"
            if not valid:
                raise ResetCoordinatorError(
                    "respawn probe confirmation did not match the requested map topology"
                )
            command.state = "confirmed"
            self._append(
                self._record(
                    command,
                    action="none",
                    result=result,
                    new_start_time_ms=observed_start_time_ms,
                    respawn_delta=observed_respawns - request.baseline_respawns,
                    classification=classification,
                )
            )
            self._active_probe = None

    def fail_respawn_probe(
        self,
        command: RespawnProbeCommand,
        *,
        result: str,
        error: str | None = None,
    ) -> None:
        with self._lock:
            self._require_active_probe(command)
            command.state = "failed"
            self._append(
                self._record(command, action="none", result=result, error=error)
            )
            self._active_probe = None

    def authorize_action(
        self,
        command: ResetCommand,
        *,
        action: str,
        current_binding: ResetBinding,
    ) -> None:
        with self._lock:
            self._require_active(command)
            if current_binding != command.request.binding:
                self._expire_locked(command, "stale_generation_or_episode")
                raise ResetCoordinatorError(
                    "reset command identity became stale before physical input"
                )
            if action in command.actions_sent:
                self._append(
                    self._record(
                        command,
                        action=action,
                        result="duplicate_action_rejected",
                    )
                )
                raise ResetCoordinatorError(
                    f"reset command already sent physical action {action!r}"
                )
            if action not in {"delete_once", "enter_once"}:
                raise ResetCoordinatorError(f"unsupported physical reset action {action!r}")
            if action == "enter_once" and "delete_once" not in command.actions_delivered:
                raise ResetCoordinatorError("Enter is forbidden before the one normal restart")
            command.actions_sent.add(action)
            command.state = "action_sent"
            self._append(self._record(command, action=action, result="authorized"))

    def validate_binding(
        self,
        command: ResetCommand,
        *,
        current_binding: ResetBinding,
    ) -> None:
        """Expire a pending command as soon as its bound episode/generation is stale."""

        with self._lock:
            self._require_active(command)
            if current_binding != command.request.binding:
                self._expire_locked(command, "stale_generation_or_episode")
                raise ResetCoordinatorError(
                    "reset command identity became stale while awaiting confirmation"
                )

    def record_action_sent(self, command: ResetCommand, *, action: str) -> None:
        """Durably record delivery only after the actuator call returned successfully."""

        with self._lock:
            self._require_active(command)
            if action not in command.actions_sent:
                raise ResetCoordinatorError(
                    f"physical action {action!r} was not authorized for this command"
                )
            if action in command.actions_delivered:
                raise ResetCoordinatorError(
                    f"physical action {action!r} was already recorded as delivered"
                )
            command.actions_delivered.add(action)
            self._append(self._record(command, action=action, result="sent"))

    def update_evidence_window(self, command: ResetCommand, evidence_window_ms: int) -> None:
        if evidence_window_ms < 0:
            raise ValueError("reset evidence window must be non-negative")
        with self._lock:
            self._require_active(command)
            self._append(
                self._record(
                    command,
                    action="none",
                    result="results_screen_attested",
                    evidence_window_ms=evidence_window_ms,
                )
            )

    def confirm(
        self,
        command: ResetCommand,
        *,
        new_start_time_ms: int,
        result: str = "fresh_race_confirmed",
    ) -> None:
        with self._lock:
            self._require_active(command)
            if "delete_once" not in command.actions_delivered:
                raise ResetCoordinatorError(
                    "reset confirmation is forbidden before the normal restart was delivered"
                )
            if (
                "enter_once" in command.actions_sent
                and "enter_once" not in command.actions_delivered
            ):
                raise ResetCoordinatorError(
                    "reset confirmation is forbidden before authorized Enter was delivered"
                )
            if new_start_time_ms <= command.request.binding.start_time_ms:
                raise ResetCoordinatorError(
                    "reset confirmation did not advance the race generation"
                )
            command.state = "confirmed"
            now_ns = time.monotonic_ns()
            self._append(
                self._record(
                    command,
                    action="none",
                    result=result,
                    timestamp_ns=now_ns,
                    new_start_time_ms=new_start_time_ms,
                )
            )
            self._active = None
            self._last_completed_monotonic_ns = now_ns

    def fail(self, command: ResetCommand, *, result: str, error: str | None = None) -> None:
        with self._lock:
            self._require_active(command)
            command.state = "failed"
            self._append(
                self._record(command, action="none", result=result, error=error)
            )
            self._active = None

    def record_same_race_rebaseline(
        self,
        request: ResetRequest,
        *,
        result: str = "same_race_rebaselined_without_restart",
    ) -> None:
        with self._lock:
            if self._active is not None or self._active_probe is not None:
                raise ResetCoordinatorError(
                    "cannot rebaseline while a physical command is pending"
                )
            if request.binding in self._consumed_bindings:
                raise ResetCoordinatorError(
                    "a reset decision was already consumed for this exact episode generation"
                )
            self._consumed_bindings.add(request.binding)
            self._counter += 1
            now_ns = time.monotonic_ns()
            command = ResetCommand(
                command_id=(
                    f"{request.binding.session_id:08x}-"
                    f"{request.binding.telemetry_generation:06d}-"
                    f"{now_ns:016x}-{self._counter:06d}"
                ),
                request=request,
                created_monotonic_ns=now_ns,
                state="confirmed",
            )
            self._append(
                self._record(command, action="neutral_rebaseline", result=result)
            )

    def observe_external_restart(
        self,
        request: ResetRequest,
        *,
        new_start_time_ms: int,
    ) -> None:
        with self._lock:
            if self._active is not None or self._active_probe is not None:
                return
            if request.binding in self._consumed_bindings:
                return
            self._consumed_bindings.add(request.binding)
            self._counter += 1
            now_ns = time.monotonic_ns()
            command = ResetCommand(
                command_id=(
                    f"external-{request.binding.session_id:08x}-"
                    f"{request.binding.telemetry_generation:06d}-"
                    f"{now_ns:016x}-{self._counter:06d}"
                ),
                request=request,
                created_monotonic_ns=now_ns,
                state="observed",
            )
            # A game-generated fresh race after a legitimate Finish is external to the
            # project, but it is not an unexpected *mid-lap* restart.  Keep the dashboard
            # counter scoped to active-race disruptions while preserving the same durable
            # external/game classification for both cases.
            if not request.finished_recently:
                self._unexpected_mid_lap_resets += 1
            self._append(
                self._record(
                    command,
                    action="none",
                    result="external_or_game_generated_restart",
                    new_start_time_ms=new_start_time_ms,
                )
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now_ns = time.monotonic_ns()
            last = None if self._last_record is None else dict(self._last_record)
            last_timestamp = None if last is None else last.get("timestamp_monotonic_ns")
            active = self._active if self._active is not None else self._active_probe
            return {
                "active_command_id": (
                    None if active is None else active.command_id
                ),
                "last_command_kind": None if last is None else last.get("command_kind"),
                "last_reset_reason": None if last is None else last.get("reason_code"),
                "reset_source": None if last is None else last.get("source"),
                "reset_command_id": None if last is None else last.get("command_id"),
                "episode_reset_occurred_in": (
                    None if last is None else last.get("episode_id")
                ),
                "last_reset_result": None if last is None else last.get("result"),
                "time_since_last_reset_s": (
                    None
                    if not isinstance(last_timestamp, int)
                    else max(0.0, (now_ns - last_timestamp) / 1e9)
                ),
                "unexpected_mid_lap_reset_count": self._unexpected_mid_lap_resets,
            }

    def _require_active(self, command: ResetCommand) -> None:
        if self._active is not command or command.state in {"confirmed", "failed", "expired"}:
            raise ResetCoordinatorError("reset command is no longer active")

    def _require_active_probe(self, command: RespawnProbeCommand) -> None:
        if self._active_probe is not command or command.state in {
            "confirmed",
            "failed",
            "expired",
        }:
            raise ResetCoordinatorError("respawn probe command is no longer active")

    def _expire_locked(self, command: ResetCommand, result: str) -> None:
        command.state = "expired"
        self._append(self._record(command, action="none", result=result))
        if self._active is command:
            self._active = None

    def _expire_probe_locked(self, command: RespawnProbeCommand, result: str) -> None:
        command.state = "expired"
        self._append(self._record(command, action="none", result=result))
        if self._active_probe is command:
            self._active_probe = None

    def _record(
        self,
        command: ResetCommand | RespawnProbeCommand,
        *,
        action: str,
        result: str,
        timestamp_ns: int | None = None,
        evidence_window_ms: int | None = None,
        new_start_time_ms: int | None = None,
        respawn_delta: int | None = None,
        classification: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        request = command.request
        binding = request.binding
        when_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        return {
            "schema_version": 1,
            "event": "reset_command",
            "command_kind": (
                "respawn_probe"
                if isinstance(command, RespawnProbeCommand)
                else "episode_reset"
            ),
            "command_id": command.command_id,
            "timestamp_monotonic": when_ns / 1e9,
            "timestamp_monotonic_ns": when_ns,
            "session_id": binding.session_id,
            "map_fingerprint": binding.map_fingerprint,
            "episode_id": binding.episode_id,
            "telemetry_generation": binding.telemetry_generation,
            "start_time_ms": binding.start_time_ms,
            "new_start_time_ms": new_start_time_ms,
            "respawn_delta": respawn_delta,
            "classification": classification,
            "source": request.source,
            "reason_code": request.reason_code,
            "race_state": request.race_state,
            "finished_recently": request.finished_recently,
            "progress_m": request.progress_m,
            "speed_kmh": request.speed_kmh,
            "evidence_window_ms": (
                request.evidence_window_ms
                if evidence_window_ms is None
                else evidence_window_ms
            ),
            "action": action,
            "result": result,
            "error": error,
        }

    def _append(self, payload: dict[str, Any]) -> None:
        self._last_record = dict(payload)
        if self.audit_path is None:
            return
        line = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with self.audit_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
