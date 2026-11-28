"""Telemetry-confirmed episode lifecycle and unattended failure detection."""

from __future__ import annotations

from dataclasses import dataclass

from tmrl_speedrun.config import EpisodeConfig
from tmrl_speedrun.progress import Projection
from tmrl_speedrun.types import RacePhase, TelemetryFrame


@dataclass(frozen=True, slots=True)
class EpisodeDecision:
    terminated: bool
    truncated: bool
    needs_reset: bool
    reason: str | None
    stuck: bool = False


class RestartSessionChanged(RuntimeError):
    """A map or bridge-session transition occurred while confirming a race restart."""


class RestartConfirmation:
    """Confirm a fresh race from a sequence of rich telemetry frames.

    A low timer alone is insufficient: the detector requires a reset marker relative to the
    pre-command baseline, followed by two active-race frames with an increasing timer.  It
    also requires the v0.1.3 map fingerprint and rejects map/plugin-session changes instead
    of mistaking them for a same-map restart.
    """

    def __init__(self, baseline: TelemetryFrame, *, start_window_ms: int = 2500) -> None:
        if baseline.protocol != "v1" or not baseline.valid:
            raise ValueError("restart confirmation requires a valid rich v1 baseline")
        if baseline.map_uid_fingerprint == 0:
            raise ValueError(
                "restart confirmation requires the bridge's nonzero map UID fingerprint"
            )
        if start_window_ms <= 0:
            raise ValueError("start_window_ms must be positive")
        self.baseline = baseline
        self.start_window_ms = start_window_ms
        self.markers: set[str] = set()
        self.transition_seen = False
        self.candidate: TelemetryFrame | None = None

    def _check_identity(self, frame: TelemetryFrame) -> None:
        if frame.session_id != self.baseline.session_id:
            raise RestartSessionChanged(
                "bridge/map session changed while waiting for a same-map restart"
            )
        if (
            frame.valid
            and frame.map_uid_fingerprint != self.baseline.map_uid_fingerprint
        ) or (
            not frame.valid
            and frame.map_uid_fingerprint not in (0, self.baseline.map_uid_fingerprint)
        ):
            raise RestartSessionChanged(
                "map UID fingerprint changed while waiting for a same-map restart"
            )

    def _observe_markers(self, frame: TelemetryFrame) -> None:
        baseline = self.baseline
        if frame.race_time_ms + 100 < baseline.race_time_ms:
            self.markers.add("race_time_regressed")
        if frame.start_time_ms > baseline.start_time_ms:
            self.markers.add("start_time_advanced")
        if baseline.respawns > 0 and frame.respawns < baseline.respawns:
            self.markers.add("respawn_counter_reset")
        if baseline.checkpoint_count > 0 and frame.checkpoint_count < baseline.checkpoint_count:
            self.markers.add("checkpoint_count_reset")

    def observe(self, frame: TelemetryFrame) -> TelemetryFrame | None:
        """Consume a frame and return it only when a new active race is confirmed."""

        self._check_identity(frame)
        if not frame.valid:
            self.transition_seen = True
            self.candidate = None
            return None

        self._observe_markers(frame)
        if frame.race_phase is not RacePhase.ACTIVE:
            self.transition_seen = True
            self.candidate = None
            return None
        corroborated = self.transition_seen or bool(
            self.markers
            & {
                "race_time_regressed",
                "respawn_counter_reset",
                "checkpoint_count_reset",
            }
        )
        if (
            "start_time_advanced" not in self.markers
            or not corroborated
            or frame.race_time_ms > self.start_window_ms
        ):
            self.candidate = None
            return None

        candidate = self.candidate
        if candidate is None:
            self.candidate = frame
            return None

        stable_lifecycle = (
            frame.sequence > candidate.sequence
            and frame.start_time_ms == candidate.start_time_ms
            and frame.respawns == candidate.respawns
            and frame.checkpoint_count == candidate.checkpoint_count
        )
        if stable_lifecycle and frame.race_time_ms > candidate.race_time_ms:
            self.markers.add("active_timer_progressed")
            self.markers.add("effective_spawned")
            return frame

        self.candidate = frame
        return None

    @property
    def evidence(self) -> tuple[str, ...]:
        return tuple(sorted(self.markers))


class EpisodeManager:
    _STUCK_LOW_SPEED_CONFIRMATION_S = 1.0

    def __init__(self, config: EpisodeConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.started_ns: int | None = None
        self.last_progress_ns: int | None = None
        self.last_frame_ns: int | None = None
        self.last_race_time_ms: int | None = None
        self.start_time_ms: int | None = None
        self.session_id: int | None = None
        self.map_uid_fingerprint: int | None = None
        self.respawns: int | None = None
        self.max_progress_m = 0.0
        self.backward_since_ns: int | None = None
        self.low_speed_since_ns: int | None = None

    def update(self, frame: TelemetryFrame, projection: Projection) -> EpisodeDecision:
        now = frame.received_monotonic_ns
        if not frame.valid:
            return EpisodeDecision(False, False, False, None)
        if self.started_ns is None:
            if frame.finished:
                return EpisodeDecision(True, False, False, "finish")
            if frame.race_phase is not RacePhase.ACTIVE:
                return EpisodeDecision(False, False, False, None)
            self.started_ns = now
            self.last_progress_ns = now
            self.last_frame_ns = now
            self.last_race_time_ms = frame.race_time_ms
            self.start_time_ms = frame.start_time_ms
            self.session_id = frame.session_id
            self.map_uid_fingerprint = frame.map_uid_fingerprint
            self.respawns = frame.respawns
            self.max_progress_m = projection.arc_length_m
            return EpisodeDecision(False, False, False, None)

        if frame.session_id != self.session_id:
            return EpisodeDecision(False, True, False, "bridge_session_changed")
        if frame.map_uid_fingerprint != self.map_uid_fingerprint:
            return EpisodeDecision(False, True, False, "map_changed")
        if frame.finished:
            return EpisodeDecision(True, False, False, "finish")
        if self.last_frame_ns is not None:
            gap_s = (now - self.last_frame_ns) / 1e9
            if gap_s > self.config.telemetry_timeout_s:
                return EpisodeDecision(False, True, True, "telemetry_gap")
        self.last_frame_ns = now

        if self.respawns is not None and frame.respawns > self.respawns:
            return EpisodeDecision(True, False, True, "respawn")
        if self.start_time_ms is not None and frame.start_time_ms > self.start_time_ms:
            return EpisodeDecision(False, True, False, "external_restart")
        if self.last_race_time_ms is not None and frame.race_time_ms + 100 < self.last_race_time_ms:
            return EpisodeDecision(False, True, False, "external_restart")
        self.last_race_time_ms = frame.race_time_ms

        if frame.race_phase is not RacePhase.ACTIVE:
            return EpisodeDecision(False, True, False, "race_transition")

        elapsed_s = (now - self.started_ns) / 1e9
        if elapsed_s >= self.config.timeout_s:
            return EpisodeDecision(False, True, True, "episode_timeout")

        if projection.arc_length_m > self.max_progress_m + 0.10:
            self.max_progress_m = projection.arc_length_m
            self.last_progress_ns = now
            self.low_speed_since_ns = None
        no_progress_s = (
            (now - self.last_progress_ns) / 1e9 if self.last_progress_ns is not None else 0.0
        )
        stuck_candidate = (
            no_progress_s >= self.config.no_progress_timeout_s
            and frame.speed_mps <= self.config.minimum_progress_speed_mps
        )
        if stuck_candidate:
            if self.low_speed_since_ns is None:
                self.low_speed_since_ns = now
            elif (
                now - self.low_speed_since_ns
            ) / 1e9 >= self._STUCK_LOW_SPEED_CONFIRMATION_S:
                return EpisodeDecision(True, False, True, "stuck", stuck=True)
        else:
            self.low_speed_since_ns = None

        forward_speed = sum(a * b for a, b in zip(frame.velocity, projection.tangent, strict=True))
        if forward_speed < -self.config.backward_speed_mps:
            if self.backward_since_ns is None:
                self.backward_since_ns = now
            elif (now - self.backward_since_ns) / 1e9 >= self.config.backward_timeout_s:
                return EpisodeDecision(True, False, True, "sustained_backward")
        else:
            self.backward_since_ns = None

        return EpisodeDecision(False, False, False, None)
