"""Live real-time and deterministic mock environments sharing one research pipeline."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from copy import copy, deepcopy
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.bridge.mock import MockTrackmania
from tmrl_speedrun.bridge.pump import TelemetryPump, TelemetryPumpSnapshot
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.control.base import ActionRateLimiter
from tmrl_speedrun.episode import EpisodeManager, RestartConfirmation
from tmrl_speedrun.observation_factory import make_observation_builder
from tmrl_speedrun.progress import Centerline, OrderedProgressTracker, Projection
from tmrl_speedrun.protocol import validate_frame
from tmrl_speedrun.reset_coordinator import (
    ResetBinding,
    ResetCommand,
    ResetCoordinator,
    ResetCoordinatorError,
    ResetRequest,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS, RewardCalculator
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame
from tmrl_speedrun.windows_session_safety import TransientForegroundWindowError


class RecoverableLatchedWatchdogTimeout(RuntimeError):
    """The v3 deadman neutralized a stale held action but the process can safely rebaseline."""

    def __init__(self, *, timeout_s: float, observed_s: float) -> None:
        self.timeout_s = float(timeout_s)
        self.observed_s = float(observed_s)
        super().__init__(
            "latched action was not refreshed within "
            f"{self.timeout_s:.3f}s (observed {self.observed_s:.3f}s)"
        )


class FinishResultsScreenAttested(RuntimeError):
    """A continuous positive EndRound window authorizes the one Enter fallback."""

    def __init__(self, gate: dict[str, Any]) -> None:
        self.gate = dict(gate)
        super().__init__("positive v0.1.4 EndRound results screen attested")


class Actuator(Protocol):
    def apply(self, action: Action) -> None: ...

    def neutral(self) -> None: ...

    def ensure_safe(self) -> None: ...

    def request_restart(self) -> None: ...

    def request_finish_results_fallback(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ResetResult:
    observation: NDArray[np.float32]
    frame: TelemetryFrame
    projection: Projection


@dataclass(frozen=True, slots=True)
class EnvironmentStep:
    observation: NDArray[np.float32]
    reward: float
    terminated: bool
    truncated: bool
    executed_action: Action
    frame: TelemetryFrame
    projection: Projection
    reward_components: dict[str, float]
    reason: str | None
    info: dict[str, Any]


def _same_frame_with_provenance(left: TelemetryFrame, right: TelemetryFrame) -> bool:
    """Payload equality alone intentionally excludes these local receipt/binding fields."""
    return (
        left == right
        and left.received_monotonic_ns == right.received_monotonic_ns
        and left.receive_generation == right.receive_generation
    )


_FRAME_FIELD_NAMES = tuple(field.name for field in dataclasses.fields(TelemetryFrame))


class _Pipeline:
    def __init__(self, config: ProjectConfig, centerline: Centerline) -> None:
        self.config = config
        self.centerline = centerline
        self.progress = OrderedProgressTracker(centerline, config.progress)
        self.observations = make_observation_builder(config.observation, centerline)
        self.reward = RewardCalculator(config.reward)
        self.episodes = EpisodeManager(config.episode)
        self.previous_action = Action.neutral()
        self.previous_frame: TelemetryFrame | None = None

    def reset(self, frame: TelemetryFrame) -> ResetResult:
        self.progress.reset()
        self.observations.reset()
        self.episodes.reset()
        self.previous_action = Action.neutral()
        projection = self.progress.update(frame.position, frame.checkpoint_count)
        self.reward.reset(
            initial_arc_m=projection.arc_length_m,
            checkpoint_count=frame.checkpoint_count,
            respawns=frame.respawns,
        )
        self.episodes.update(frame, projection)
        observation = self.observations.build(frame, projection, self.previous_action)
        self.previous_frame = frame
        return ResetResult(observation, frame, projection)

    def rebaseline_same_race(self, frame: TelemetryFrame) -> ResetResult:
        """Clear the unobserved action/history tail, not the physical race's progress."""

        projection = self.progress.rebaseline_same_race(frame.position, frame.checkpoint_count)
        started_ns = self.episodes.started_ns
        self.observations.reset()
        self.episodes.reset()
        self.previous_action = Action.neutral()
        self.reward.reset(
            initial_arc_m=projection.arc_length_m,
            checkpoint_count=frame.checkpoint_count,
            respawns=frame.respawns,
        )
        # No reward is assigned to the unobserved gap, and regaining previously visited
        # track after recovery must not earn another new-max-progress bonus.
        self.reward.max_arc_m = projection.max_arc_length_m
        self.episodes.update(frame, projection)
        self.episodes.max_progress_m = projection.max_arc_length_m
        # A logical replay segment boundary must not extend the physical race timeout.
        if started_ns is not None:
            self.episodes.started_ns = started_ns
        observation = self.observations.build(frame, projection, self.previous_action)
        self.previous_frame = frame
        return ResetResult(observation, frame, projection)

    def preview_same_race_rebaseline(
        self, frame: TelemetryFrame, progress: OrderedProgressTracker,
    ) -> tuple[_Pipeline, ResetResult]:
        """Build a complete neutral boundary without changing the trusted live pipeline."""
        staged = _Pipeline(self.config, self.centerline)
        staged.progress = progress
        staged.episodes.started_ns = self.episodes.started_ns
        return staged, staged.rebaseline_same_race(frame)

    def preview_transition(self) -> _Pipeline:
        """Isolate mutable temporal state until the post-computation deadman admits it."""
        staged = copy(self)
        # These components contain only scalar temporal state and shared configuration /
        # centerline references. Observation history additionally owns mutable arrays.
        staged.progress = copy(self.progress)
        staged.reward = copy(self.reward)
        staged.episodes = copy(self.episodes)
        staged.observations = deepcopy(self.observations, {
            id(self.centerline): self.centerline,
            id(self.config.observation): self.config.observation,
            id(self.observations._previous_race_frame): self.observations._previous_race_frame,
        })
        return staged

    def transition(self, frame: TelemetryFrame, action: Action) -> EnvironmentStep:
        if self.previous_frame is None:
            raise RuntimeError("environment must be reset before stepping")
        projection = self.progress.update(frame.position, frame.checkpoint_count)
        decision = self.episodes.update(frame, projection)
        dt_s = max(
            0.0,
            min(
                2.0,
                (frame.received_monotonic_ns - self.previous_frame.received_monotonic_ns) / 1e9,
            ),
        )
        suppress_reward = decision.reason in {
            "bridge_session_changed",
            "map_changed",
            "external_restart",
            "race_transition",
            "telemetry_gap",
        }
        reward = (
            None
            if suppress_reward
            else self.reward.step(frame, projection, action, dt_s, stuck=decision.stuck)
        )
        observation = self.observations.build(frame, projection, action)
        self.previous_action = action
        self.previous_frame = frame
        return EnvironmentStep(
            observation=observation,
            reward=0.0 if reward is None else reward.total,
            terminated=decision.terminated,
            truncated=decision.truncated,
            executed_action=action,
            frame=frame,
            projection=projection,
            reward_components=(
                {name: 0.0 for name in REWARD_COMPONENTS} if reward is None else reward.components
            ),
            reason=decision.reason,
            info={
                "dt_s": dt_s,
                "needs_reset": decision.needs_reset,
                "progress_m": projection.arc_length_m,
                "progress_fraction": projection.progress_fraction,
                "max_progress_m": projection.max_arc_length_m,
                "jump_rejected": projection.jump_rejected,
                "reward_suppressed": suppress_reward,
            },
        )


class MockResearchEnvironment:
    def __init__(self, config: ProjectConfig, centerline: Centerline | None = None) -> None:
        self.config = config
        self.centerline = centerline or Centerline.from_csv(config.progress.centerline_path)
        self.pipeline = _Pipeline(config, self.centerline)
        self.game = MockTrackmania(
            dt_s=1.0 / config.action.frequency_hz,
            seed=config.experiment.seed,
        )
        self.limiter = ActionRateLimiter(
            config.action.steering_rate_limit_per_s,
            config.action.pedal_rate_limit_per_s,
            mutually_exclusive_pedals=config.action.mutually_exclusive_pedals,
            pedal_mode=config.action.pedal_mode,
            pedal_activation_threshold=config.action.pedal_activation_threshold,
        )

    @property
    def observation_dim(self) -> int:
        return self.pipeline.observations.spec.dimension

    def reset(self) -> ResetResult:
        self.limiter.reset()
        return self.pipeline.reset(self.game.reset())

    def step(self, requested: Action) -> EnvironmentStep:
        action = self.limiter.apply(requested, self.game.dt_s)
        return self.pipeline.transition(self.game.step(action), action)


class RealtimeTrackmaniaEnvironment:
    """Hard-deadline action loop backed by a render-rate latest-value telemetry pump."""

    _SAFETY_POLL_INTERVAL_S = 0.025
    _MAX_CONFIRMED_START_PROGRESS_FRACTION = 0.05

    def __init__(
        self,
        config: ProjectConfig,
        pump: TelemetryPump,
        actuator: Actuator,
        centerline: Centerline | None = None,
        *,
        reset_audit_path: Path | None = None,
        initial_episode_id: int = 0,
        finish_results_confirmation_s: float = 1.0,
        reset_cooldown_s: float = 2.0,
        on_neutral_written: Callable[[RealtimeTrackmaniaEnvironment, int], None] | None = None,
    ) -> None:
        if on_neutral_written is not None and not callable(on_neutral_written):
            raise ValueError("on_neutral_written must be a callable or None")
        if initial_episode_id < 0:
            raise ValueError("initial_episode_id must be non-negative")
        if not 0.75 <= finish_results_confirmation_s <= 1.5:
            raise ValueError("finish-results confirmation must be in [0.75, 1.5] seconds")
        self.config = config
        self.pump = pump
        self.actuator = actuator
        self._on_neutral_written = on_neutral_written
        self._neutral_shutdown_snapshot: TelemetryPumpSnapshot | None = None
        self._neutral_shutdown_snapshot_requested_monotonic_ns: int | None = None
        self._neutral_shutdown_snapshot_error: BaseException | None = None
        self._owned_controller_released = False
        self.centerline = centerline or Centerline.from_csv(config.progress.centerline_path)
        self.pipeline = _Pipeline(config, self.centerline)
        self.limiter = ActionRateLimiter(
            config.action.steering_rate_limit_per_s,
            config.action.pedal_rate_limit_per_s,
            mutually_exclusive_pedals=config.action.mutually_exclusive_pedals,
            pedal_mode=config.action.pedal_mode,
            pedal_activation_threshold=config.action.pedal_activation_threshold,
        )
        self.period_s = 1.0 / config.action.frequency_hz
        self._next_deadline: float | None = None
        self.missed_deadlines = 0
        self.last_reset_evidence: tuple[str, ...] = ()
        self.last_reset_trace: list[dict[str, int | bool | str]] = []
        self.last_reset_attempts: list[dict[str, Any]] = []
        self._last_reset_observed_frame: TelemetryFrame | None = None
        self._last_same_race_rebaseline_audit: dict[str, Any] | None = None
        self._same_race_recovery_diagnostics: dict[str, Any] | None = None
        self._latched_control = config.action.control_semantics in {
            "latched_watchdog_v2",
            "latched_recoverable_watchdog_v3",
        }
        self._recoverable_watchdog = (
            config.action.control_semantics == "latched_recoverable_watchdog_v3"
        )
        self._actuator_lock = threading.RLock()
        self._hold_active = False
        self._last_action_refresh = 0.0
        self._last_latched_action = Action.neutral()
        self._watchdog_failure: BaseException | None = None
        self._watchdog_status: dict[str, Any] = {
            "status": "armed" if self._latched_control else "disabled",
            "failure_type": None,
            "failure_message": None,
            "failure_monotonic_ns": None,
            "last_action_age_s": None,
            "project_restart_sent": False,
        }
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._episode_id = int(initial_episode_id)
        self._terminal_sealed = False
        self._finish_results_confirmation_s = float(finish_results_confirmation_s)
        self.reset_coordinator = ResetCoordinator(
            reset_audit_path,
            cooldown_s=reset_cooldown_s,
        )

    @property
    def observation_dim(self) -> int:
        return self.pipeline.observations.spec.dimension

    def _start_watchdog(self) -> None:
        if not self._latched_control or self._watchdog_thread is not None:
            return
        self._watchdog_stop.clear()
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name="tmrl-control-hold-watchdog",
            daemon=True,
        )
        self._watchdog_thread.start()

    def start(self) -> None:
        self.pump.start()
        self._start_watchdog()

    def _raise_watchdog_failure(self) -> None:
        failure = self._watchdog_failure
        if failure is None:
            return
        if isinstance(failure, TransientForegroundWindowError):
            raise failure
        if self._recoverable_watchdog and isinstance(failure, RecoverableLatchedWatchdogTimeout):
            raise failure
        raise RuntimeError(
            "latched control watchdog tripped: "
            f"{type(failure).__name__}: {failure}"
        ) from failure

    def watchdog_status(self) -> dict[str, Any]:
        """Return the exact last deadman/focus failure without touching controller state."""

        with self._actuator_lock:
            status = dict(self._watchdog_status)
            if (
                self._same_race_recovery_diagnostics is not None
                and not self._same_race_recovery_diagnostics["confirmed"]
            ):
                status["same_race_recovery_diagnostics"] = deepcopy(
                    self._same_race_recovery_diagnostics,
                )
            return status

    def same_race_recovery_diagnostics(self) -> dict[str, Any] | None:
        """Passive bounded diagnostics, separate from authenticated recovery proof bytes."""
        return deepcopy(self._same_race_recovery_diagnostics)

    def reset_status(self) -> dict[str, Any]:
        """Expose reset authority state for metrics and the dashboard."""

        return self.reset_coordinator.snapshot()

    def same_race_rebaseline_audit(self) -> dict[str, Any] | None:
        """Return evidence from this recovery, never a prior physical reset trace."""

        audit = self._last_same_race_rebaseline_audit
        return None if audit is None else deepcopy({
            **audit,
            "binding": dict(audit["binding"]),
            "previous": dict(audit["previous"]),
            "current": dict(audit["current"]),
            "evidence": list(audit["evidence"]),
            "trace": [dict(record) for record in audit["trace"]],
        })

    def _preview_history_rebaseline(
        self, previous: TelemetryFrame, target: TelemetryFrame, *, neutral_requested_ns: int,
        prior_preview: tuple[_Pipeline, ResetResult, dict[str, Any]] | None = None,
        supplied_history: tuple[TelemetryFrame, ...] | None = None,
        encode_proof: bool = True,
    ) -> tuple[_Pipeline, ResetResult, dict[str, Any]]:
        """Keep bounded endpoint/stage diagnostics even when no proof can be published."""
        def endpoint_window(anchor: TelemetryFrame) -> dict[str, Any]:
            receive_delta_ns = target.received_monotonic_ns - anchor.received_monotonic_ns
            plugin_delta_ms = target.plugin_time_ms - anchor.plugin_time_ms
            race_delta_ms = target.race_time_ms - anchor.race_time_ms
            return {
                "previous_sequence": anchor.sequence,
                "target_sequence": target.sequence,
                "previous_receive_generation": anchor.receive_generation,
                "target_receive_generation": target.receive_generation,
                "previous_received_monotonic_ns": anchor.received_monotonic_ns,
                "target_received_monotonic_ns": target.received_monotonic_ns,
                "previous_plugin_time_ms": anchor.plugin_time_ms,
                "target_plugin_time_ms": target.plugin_time_ms,
                "previous_race_time_ms": anchor.race_time_ms,
                "target_race_time_ms": target.race_time_ms,
                "receive_delta_ns": receive_delta_ns,
                "plugin_delta_ms": plugin_delta_ms,
                "race_delta_ms": race_delta_ms,
                "receive_zero": receive_delta_ns == 0,
                "plugin_zero": plugin_delta_ms == 0,
                "race_zero": race_delta_ms == 0,
                "receive_over_bound": receive_delta_ns > 3_000_000_000,
                "plugin_over_bound": plugin_delta_ms > 3000,
                "race_over_bound": race_delta_ms > 3000,
            }

        started_ns = time.perf_counter_ns()
        diagnostic: dict[str, Any] = {
            "status": "in_progress",
            "stage": "pump_history",
            "started_perf_counter_ns": started_ns,
            "stage_perf_counter_ns": {"pump_history": started_ns},
            "original_window": endpoint_window(previous),
            "incremental_window": endpoint_window(
                previous if prior_preview is None else prior_preview[1].frame,
            ),
            "full_original_history_requested": True,
            "transition_accepted": False,
            "project_restart_sent": False,
        }
        diagnostics = self._same_race_recovery_diagnostics
        if diagnostics is None:
            diagnostics = {
                "schema_version": 1,
                "kind": "tmrl_same_race_recovery_diagnostics_v1",
                "clock": "perf_counter_ns",
                "confirmed": False,
                "attempts": [],
            }
            self._same_race_recovery_diagnostics = diagnostics
        # At most four previews before and four after the durable recovery journal.
        diagnostics["attempts"] = [*diagnostics["attempts"][-7:], diagnostic]
        try:
            result = self._build_history_rebaseline(
                previous, target, neutral_requested_ns=neutral_requested_ns,
                prior_preview=prior_preview, diagnostic=diagnostic,
                supplied_history=supplied_history, encode_proof=encode_proof,
            )
        except BaseException as exc:
            diagnostic.update(
                status="failed", error_type=type(exc).__name__, error_message=str(exc),
            )
            raise
        else:
            diagnostic.update(status="preview_proven", stage="complete")
            return result
        finally:
            finished_ns = time.perf_counter_ns()
            diagnostic["preview_build_finished_perf_counter_ns"] = finished_ns
            diagnostic["preview_build_ms"] = (finished_ns - started_ns) / 1_000_000.0
            diagnostic["finished_perf_counter_ns"] = finished_ns
            diagnostic["total_ms"] = (finished_ns - started_ns) / 1_000_000.0

    def _build_history_rebaseline(
        self, previous: TelemetryFrame, target: TelemetryFrame, *, neutral_requested_ns: int,
        prior_preview: tuple[_Pipeline, ResetResult, dict[str, Any]] | None,
        diagnostic: dict[str, Any],
        supplied_history: tuple[TelemetryFrame, ...] | None = None,
        encode_proof: bool = True,
    ) -> tuple[_Pipeline, ResetResult, dict[str, Any]]:
        """Prove the actual retained packet path; never invent samples for a telemetry gap."""
        history_reader = getattr(self.pump, "continuity_history", None)
        if not callable(history_reader):
            raise RuntimeError("same-race history recovery requires a complete observed slice")
        history = supplied_history if supplied_history is not None else history_reader(
            previous, target, max_gap_s=self.config.bridge.max_staleness_s, max_span_s=3.0,
        )
        diagnostic["stage"] = "anchors_and_bounds"
        diagnostic["stage_perf_counter_ns"]["anchors_and_bounds"] = time.perf_counter_ns()
        if (
            not isinstance(history, tuple) or not 2 <= len(history) <= 2048
            or any(not isinstance(frame, TelemetryFrame) for frame in history)
            or not _same_frame_with_provenance(history[0], previous)
            or not _same_frame_with_provenance(history[-1], target)
        ):
            raise RuntimeError("same-race history recovery has incomplete or substituted anchors")
        max_gap_ms = self.config.bridge.max_staleness_s * 1000.0
        if target.received_monotonic_ns <= neutral_requested_ns or not (
            abs(target.input_steer) <= 0.001 and abs(target.input_gas) <= 0.001
            and abs(target.input_brake) <= 0.001
        ):
            raise RuntimeError("same-race history recovery has no fresh observed neutral endpoint")
        span_ns = target.received_monotonic_ns - previous.received_monotonic_ns
        if not 0 < span_ns <= 3_000_000_000 or not 0 < (
            target.race_time_ms - previous.race_time_ms
        ) <= 3000 or not 0 <= target.plugin_time_ms - previous.plugin_time_ms <= 3000:
            raise RuntimeError("same-race history recovery exceeds its bounded evidence window")
        if prior_preview is None:
            progress = copy(self.pipeline.progress)
            projected_arc_lengths = [progress.arc_length_m]
            projected_max_arc_lengths = [progress.max_arc_length_m]
            trusted_point, _, _ = self.centerline.sample(progress.arc_length_m)
            trusted_lateral = float(np.linalg.norm(np.asarray(previous.position) - trusted_point))
            if not np.isfinite(trusted_lateral) or (
                trusted_lateral > self.config.progress.max_lateral_distance_m
            ):
                raise RuntimeError("same-race history recovery baseline is off track")
            projected_lateral_distances = [trusted_lateral]
            serialized_frames = [dataclasses.asdict(previous)]
        else:
            # The pump's positive overall time bound applies to the ORIGINAL accepted
            # anchor, not a short suffix whose valid packets may share coarse clock buckets.
            # Prove that its full retained prefix is exactly the private prior proof, then
            # project only new packets. Compare all immutable values, including the two
            # provenance fields omitted by TelemetryFrame equality, without deep-copying
            # the entire prefix on every bounded trailing-packet validation.
            diagnostic["stage"] = "prefix_verification"
            diagnostic["stage_perf_counter_ns"]["prefix_verification"] = time.perf_counter_ns()
            prior_stage, prior_reset, prior_proof = prior_preview
            prefix = prior_proof["frames"]
            prefix_count = len(prefix)
            if (
                not 2 <= prefix_count <= len(history)
                or not _same_frame_with_provenance(history[prefix_count - 1], prior_reset.frame)
                or any(
                    any(getattr(frame, name) != expected[name] for name in _FRAME_FIELD_NAMES)
                    for frame, expected in zip(history[:prefix_count], prefix, strict=True)
                )
            ):
                raise RuntimeError("same-race history recovery changed its proven prefix")
            if prefix_count == len(history):
                # Recheck retention/prefix after journaling even when the latest endpoint
                # has not advanced. The already-built immutable proof needs no projection
                # or canonical re-encoding when there are no new actual packets.
                return prior_preview
            history = history[prefix_count - 1:]
            progress = copy(prior_stage.progress)
            projected_arc_lengths = list(prior_proof["projected_arc_lengths_m"])
            projected_max_arc_lengths = list(prior_proof["projected_max_arc_lengths_m"])
            projected_lateral_distances = list(prior_proof["projected_lateral_distances_m"])
            serialized_frames = list(prior_proof["frames"])
        if len(serialized_frames) + len(history) - 1 > 2048:
            raise RuntimeError("same-race history recovery exceeds its bounded packet capacity")
        diagnostic["stage"] = "lifecycle_geometry_projection"
        diagnostic["stage_perf_counter_ns"]["lifecycle_geometry_projection"] = (
            time.perf_counter_ns()
        )
        for index, frame in enumerate(history):
            validate_frame(frame)
            if (
                frame.protocol != "v1" or not frame.valid
                or frame.race_phase is not RacePhase.ACTIVE or frame.finished
                or frame.is_in_offzone
                or frame.session_id != previous.session_id
                or frame.map_uid_fingerprint != previous.map_uid_fingerprint
                or frame.start_time_ms != previous.start_time_ms
                or frame.receive_generation != previous.receive_generation
                or frame.respawns != previous.respawns or frame.lap != previous.lap
            ):
                raise RuntimeError("same-race history recovery contains an unsafe lifecycle frame")
            if index == 0:
                continue
            preceding = history[index - 1]
            received_delta = frame.received_monotonic_ns - preceding.received_monotonic_ns
            plugin_delta = frame.plugin_time_ms - preceding.plugin_time_ms
            race_delta = frame.race_time_ms - preceding.race_time_ms
            if (
                frame.sequence != preceding.sequence + 1
                or not 0 <= received_delta <= int(max_gap_ms * 1_000_000.0)
                or not 0 <= plugin_delta <= max_gap_ms
                or not 0 <= race_delta <= max_gap_ms
                or frame.checkpoint_count < preceding.checkpoint_count
            ):
                raise RuntimeError("same-race history recovery contains a packet or clock gap")
            # 500m/s is the existing rich-protocol physical ceiling. The producer/race
            # clocks are millisecond-quantized, so allow one timestamp quantum, not an
            # arbitrary track-specific speed or displacement margin.
            elapsed_upper_s = (max(plugin_delta, race_delta) + 1) / 1000.0
            displacement = float(np.linalg.norm(
                np.asarray(frame.position) - np.asarray(preceding.position),
            ))
            if not np.isfinite(displacement) or displacement > 500.0 * elapsed_upper_s:
                raise RuntimeError("same-race history recovery contains implausible motion")
            # Unlike update(), this selects the nearest LOCAL candidate first, then checks
            # the unchanged forward/backward/off-track bounds. No eligible-worse fallback.
            projection = progress.rebaseline_same_race(frame.position, frame.checkpoint_count)
            projected_arc_lengths.append(projection.arc_length_m)
            projected_max_arc_lengths.append(projection.max_arc_length_m)
            projected_lateral_distances.append(projection.lateral_distance_m)
            serialized_frames.append(dataclasses.asdict(frame))
        staged, reset = self.pipeline.preview_same_race_rebaseline(target, progress)
        diagnostic["stage"] = "canonical_evidence"
        diagnostic["stage_perf_counter_ns"]["canonical_evidence"] = time.perf_counter_ns()
        proof: dict[str, Any] = {
            "schema_version": 1,
            "kind": "tmrl_same_race_history_continuity_v1",
            "complete_observed_slice": True,
            "transition_accepted": False,
            "project_restart_sent": False,
            "capacity": 2048,
            "max_span_s": 3.0,
            "max_gap_s": self.config.bridge.max_staleness_s,
            "max_forward_jump_m": self.config.progress.max_forward_jump_m,
            "max_backward_jump_m": self.config.progress.max_backward_jump_m,
            "max_lateral_distance_m": self.config.progress.max_lateral_distance_m,
            "physical_speed_ceiling_mps": 500.0,
            "producer_clock_quantum_ms": 1,
            "neutral_requested_monotonic_ns": neutral_requested_ns,
            "neutral_control_tolerance": 0.001,
            "trusted_arc_length_m": self.pipeline.progress.arc_length_m,
            "trusted_max_arc_length_m": self.pipeline.progress.max_arc_length_m,
            "final_arc_length_m": reset.projection.arc_length_m,
            "final_max_arc_length_m": reset.projection.max_arc_length_m,
            "frame_count": len(serialized_frames),
            "frames": serialized_frames,
            "projected_arc_lengths_m": projected_arc_lengths,
            "projected_max_arc_lengths_m": projected_max_arc_lengths,
            "projected_lateral_distances_m": projected_lateral_distances,
        }
        # Canonical bytes retain all packet values/provenance and reject non-finite evidence.
        if encode_proof:
            self._encode_history_proof(proof)
        return staged, reset, proof

    @staticmethod
    def _encode_history_proof(proof: dict[str, Any]) -> None:
        content = {name: value for name, value in proof.items() if name != "content_sha256"}
        encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
        proof["content_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _require_fresh_same_race_recovery_target(
        self, previous: TelemetryFrame, target: TelemetryFrame, binding: ResetBinding,
        *, check_foreground: bool = True,
    ) -> bool:
        """Final positive safety/current-generation check immediately before committing."""
        if check_foreground:
            self.ensure_safe()
        if self._reset_binding(previous) != binding or self._reset_binding(target) != binding:
            raise RuntimeError("same-race history recovery target changed its binding")
        # Read current provenance last, after the positive safety and binding checks.
        snapshot = self.pump.latest_with_generation
        latest = snapshot.frame
        age_ns = time.monotonic_ns() - target.received_monotonic_ns
        if (
            not snapshot.frame_is_current or latest is None
            or not 0 <= age_ns <= int(self.config.bridge.max_staleness_s * 1e9)
            or latest.race_phase is not RacePhase.ACTIVE or latest.finished
            or latest.session_id != target.session_id
            or latest.map_uid_fingerprint != target.map_uid_fingerprint
            or latest.start_time_ms != target.start_time_ms
            or latest.respawns != target.respawns or latest.lap != target.lap
            or latest.receive_generation != target.receive_generation
        ):
            raise RuntimeError("same-race history recovery target is no longer fresh and safe")
        return _same_frame_with_provenance(latest, target)

    def _prepare_current_history_rebaseline(
        self, previous: TelemetryFrame, target: TelemetryFrame, binding: ResetBinding,
        *, neutral_requested_ns: int,
        prior_preview: tuple[_Pipeline, ResetResult, dict[str, Any]] | None = None,
        install_pipeline: bool = False,
    ) -> tuple[_Pipeline, ResetResult, dict[str, Any]]:
        # Stage the long prefix without pausing publication. A real pump then validates
        # its complete prefix and bounded actual suffix at one lock-held linearization
        # point, rather than chasing a 240Hz moving target through expensive encoding.
        commit_guard = getattr(self.pump, "continuity_commit_guard", None)
        if isinstance(self.pump, TelemetryPump) and not callable(commit_guard):
            raise RuntimeError("real telemetry recovery requires the bounded commit guard")
        trusted_pipeline = self.pipeline
        for _ in range(4):
            staged, reset, proof = self._preview_history_rebaseline(
                previous, target, neutral_requested_ns=neutral_requested_ns,
                prior_preview=prior_preview,
            )
            attempts = self._same_race_recovery_diagnostics
            diagnostic = None if attempts is None else attempts["attempts"][-1]
            if diagnostic is not None:
                diagnostic["stage"] = "final_freshness"
                diagnostic["stage_perf_counter_ns"]["final_freshness"] = time.perf_counter_ns()
            try:
                if callable(commit_guard):
                    # Native foreground confirmation is deliberately OUTSIDE the pump
                    # lock. No input, durable write or actor inference runs under it.
                    self.ensure_safe()
                    if diagnostic is not None:
                        diagnostic["stage"] = "pump_history"
                    with commit_guard(
                        previous, reset.frame, max_gap_s=self.config.bridge.max_staleness_s,
                        max_span_s=3.0,
                    ) as guard:
                        staged, reset, proof = self._preview_history_rebaseline(
                            previous, guard.frames[-1], neutral_requested_ns=neutral_requested_ns,
                            prior_preview=(staged, reset, proof), supplied_history=guard.frames,
                            encode_proof=False,
                        )
                        diagnostics = self._same_race_recovery_diagnostics
                        diagnostic = None if diagnostics is None else diagnostics["attempts"][-1]
                        if diagnostic is not None:
                            diagnostic["stage"] = "final_freshness"
                            diagnostic["stage_perf_counter_ns"]["final_freshness"] = (
                                time.perf_counter_ns()
                            )
                        if not self._require_fresh_same_race_recovery_target(
                            previous, reset.frame, binding, check_foreground=False,
                        ):
                            raise RuntimeError("same-race history commit endpoint was substituted")
                        if install_pipeline:
                            guard.commit(
                                partial(setattr, self, "pipeline", staged),
                                partial(setattr, self, "pipeline", trusted_pipeline),
                            )
                    # Later packets remain normal future observations, not a substituted
                    # recovery endpoint. Check native safety again before encoding/unseal.
                    self._require_fresh_same_race_recovery_target(previous, reset.frame, binding)
                    if diagnostic is not None:
                        diagnostic["stage"] = "canonical_evidence"
                    self._encode_history_proof(proof)
                    if diagnostic is not None:
                        diagnostic["stage"] = "final_freshness"
                    self._require_fresh_same_race_recovery_target(previous, reset.frame, binding)
                    if diagnostic is not None:
                        diagnostic["stage"] = "linearized_target_proven"
                    return staged, reset, proof
                current = self._require_fresh_same_race_recovery_target(previous, target, binding)
            except BaseException as exc:
                self.pipeline = trusted_pipeline
                if diagnostic is not None:
                    diagnostic.update(
                        status="failed", error_type=type(exc).__name__, error_message=str(exc),
                    )
                if self._same_race_recovery_diagnostics is not None:
                    self._same_race_recovery_diagnostics.update(
                        failure_stage=None if diagnostic is None else diagnostic["stage"],
                        failure_reason=str(exc),
                        error_type=type(exc).__name__,
                        bounded_preview_attempts=len(
                            self._same_race_recovery_diagnostics["attempts"],
                        ),
                    )
                raise
            finally:
                if diagnostic is not None:
                    finished_ns = time.perf_counter_ns()
                    diagnostic["finished_perf_counter_ns"] = finished_ns
                    diagnostic["total_ms"] = (
                        finished_ns - diagnostic["started_perf_counter_ns"]
                    ) / 1_000_000.0
            if current:
                if diagnostic is not None:
                    diagnostic["stage"] = "current_target_proven"
                return staged, reset, proof
            latest = self.pump.latest_with_generation.frame
            if latest is None:
                raise RuntimeError("same-race history recovery lost its current frame")
            prior_preview = staged, reset, proof
            target = latest
        message = "same-race history recovery target advanced through all bounded previews"
        if self._same_race_recovery_diagnostics is not None:
            self._same_race_recovery_diagnostics.update(
                failure_stage="bounded_preview_exhaustion", failure_reason=message,
                bounded_preview_attempts=4, target_sequence=reset.frame.sequence,
                latest_sequence=target.sequence,
                target_received_monotonic_ns=reset.frame.received_monotonic_ns,
                latest_received_monotonic_ns=target.received_monotonic_ns,
            )
        raise RuntimeError(message)

    def _reset_binding(self, frame: TelemetryFrame) -> ResetBinding:
        snapshot = self.pump.latest_with_generation
        generation = frame.receive_generation
        if (
            type(generation) is not int
            or generation <= 0
            or not snapshot.frame_is_current
            or generation != snapshot.connection_generation
        ):
            raise ResetCoordinatorError(
                "frame receive generation does not match the current telemetry connection"
            )
        return ResetBinding(
            session_id=frame.session_id,
            map_fingerprint=frame.map_uid_fingerprint,
            episode_id=self._episode_id,
            telemetry_generation=generation,
            start_time_ms=frame.start_time_ms,
        )

    def _reset_request(
        self,
        frame: TelemetryFrame,
        *,
        source: str,
        reason_code: str,
        evidence_window_ms: int = 0,
    ) -> ResetRequest:
        return ResetRequest(
            binding=self._reset_binding(frame),
            source=source,
            reason_code=reason_code,
            race_state=frame.race_state,
            finished_recently=bool(frame.finished or source == "finish_recovery"),
            progress_m=float(self.pipeline.progress.arc_length_m),
            speed_kmh=float(frame.speed_mps * 3.6),
            evidence_window_ms=evidence_window_ms,
        )

    @staticmethod
    def _reset_source(restart_intent: str | None) -> tuple[str, str]:
        intent = restart_intent or "unspecified"
        if intent == "finish":
            return "finish_recovery", "valid_finish_normal_restart"
        if intent in {"stuck", "sustained_backward", "episode_timeout", "respawn"}:
            return "episode_boundary", intent
        if intent in {"training_start", "distributed_start", "evaluation_start"}:
            return "startup", intent
        return "lifecycle", intent

    def rebaseline_same_race(
        self,
        *,
        timeout_s: float,
        source: str,
        reason_code: str,
        clear_watchdog_timeout: bool = False,
    ) -> ResetResult:
        """Resume from fresh same-race telemetry without sending a restart key.

        This is the only recovery used for short scheduler/transport pauses.  The unobserved
        tail is ended as a logical replay segment, while the physical race is preserved.
        """

        self._last_same_race_rebaseline_audit = None
        self._same_race_recovery_diagnostics = None
        self.neutral()
        history_available = callable(getattr(self.pump, "continuity_history", None))
        neutral_requested_ns = time.monotonic_ns()
        # Any rejected recovery stays sealed and neutral, even if a caller mistakenly
        # catches the error and tries to step again without a confirmed reset.
        self._terminal_sealed = True
        previous = self.pipeline.previous_frame
        if previous is None or previous.race_phase is not RacePhase.ACTIVE:
            raise RuntimeError("same-race rebaseline requires an accepted active telemetry frame")
        request = self._reset_request(
            previous,
            source=source,
            reason_code=reason_code,
        )
        if clear_watchdog_timeout:
            self.recover_watchdog_timeout()
        else:
            self.ensure_safe()
        frame = self._wait_for_frame_safely(
            after_received_ns=(
                max(previous.received_monotonic_ns, neutral_requested_ns)
                if history_available else previous.received_monotonic_ns
            ),
            timeout_s=timeout_s,
        )
        if history_available:
            neutral_deadline = time.perf_counter() + min(timeout_s, 3.0)
            while not (
                abs(frame.input_steer) <= 0.001 and abs(frame.input_gas) <= 0.001
                and abs(frame.input_brake) <= 0.001
            ):
                if frame.race_phase is not RacePhase.ACTIVE or frame.finished:
                    raise RuntimeError("same-race history recovery lost the active neutral race")
                remaining = neutral_deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise RuntimeError(
                        "same-race history recovery could not observe neutral controls",
                    )
                frame = self._wait_for_frame_safely(
                    after_received_ns=frame.received_monotonic_ns, timeout_s=remaining,
                )
        if (
            frame.session_id != previous.session_id
            or frame.map_uid_fingerprint != previous.map_uid_fingerprint
            or frame.start_time_ms != previous.start_time_ms
            or frame.race_phase is not RacePhase.ACTIVE
            or frame.finished
            or frame.sequence <= previous.sequence
            or frame.received_monotonic_ns <= previous.received_monotonic_ns
            or frame.race_time_ms <= previous.race_time_ms
            or frame.respawns != previous.respawns
            or frame.checkpoint_count < previous.checkpoint_count
            or self._reset_binding(frame) != request.binding
            or self._reset_binding(previous) != request.binding
        ):
            if (
                frame.session_id == previous.session_id
                and frame.map_uid_fingerprint == previous.map_uid_fingerprint
                and frame.start_time_ms > previous.start_time_ms
            ):
                self.reset_coordinator.observe_external_restart(
                    request,
                    new_start_time_ms=frame.start_time_ms,
                )
            raise RuntimeError(
                "same-race rebaseline refused because the live race identity or phase changed"
            )
        history_proof: dict[str, Any] | None = None
        if history_available:
            staged, reset, history_proof = self._prepare_current_history_rebaseline(
                previous, frame, request.binding, neutral_requested_ns=neutral_requested_ns,
            )
            # Durable recovery journaling is deliberately performed while sealed/neutral.
            # It may itself stall, so re-prove all packets through the newest target after
            # journaling, rather than unsealing a stale prepared observation.
            self.reset_coordinator.record_same_race_rebaseline(request)
            latest = self.pump.latest_with_generation.frame
            if latest is None:
                raise RuntimeError("same-race history recovery lost its current frame")
            staged, reset, history_proof = self._prepare_current_history_rebaseline(
                previous, latest, request.binding, neutral_requested_ns=neutral_requested_ns,
                prior_preview=(staged, reset, history_proof),
                install_pipeline=True,
            )
            frame = reset.frame
            self.pipeline = staged
        else:
            # Historical fake adapters expose only latest-value telemetry. Preserve their
            # original two-endpoint behavior; a real pump never bypasses missing history.
            reset = self.pipeline.rebaseline_same_race(frame)
            self.reset_coordinator.record_same_race_rebaseline(request)
        self._episode_id += 1
        self.limiter.reset()
        self._next_deadline = time.perf_counter()
        self._terminal_sealed = False
        if self._same_race_recovery_diagnostics is not None:
            self._same_race_recovery_diagnostics["confirmed"] = True
        self._watchdog_status = {
            **self._watchdog_status,
            "status": "same_race_rebaselined",
            "project_restart_sent": False,
        }
        previous_trace = {
            **self._lifecycle_trace_record(previous, "baseline"),
            "receive_generation": previous.receive_generation,
        }
        current_trace = {
            **self._lifecycle_trace_record(frame, "observed"),
            "receive_generation": frame.receive_generation,
        }
        self._last_same_race_rebaseline_audit = {
            "schema_version": 2 if history_proof is not None else 1,
            "kind": "tmrl_same_race_rebaseline",
            "source": source,
            "reason_code": reason_code,
            "transition_accepted": False,
            "project_restart_sent": False,
            "neutral_requested": True,
            "binding": dataclasses.asdict(request.binding),
            "previous": previous_trace,
            "current": current_trace,
            "evidence": [
                "same_session", "same_map", "same_telemetry_generation", "same_race_start",
                "active_timer_progressed", "checkpoint_nondecreasing", "respawns_unchanged",
            ],
            "trace": [previous_trace, current_trace],
        }
        if history_proof is not None:
            self._last_same_race_rebaseline_audit["history_continuity"] = history_proof
        return reset

    def recover_watchdog_timeout(self) -> dict[str, float]:
        """Clear only a v3 timing deadman after controls are neutral and focus is still safe.

        Foreground/focus failures are intentionally never recoverable here.  The caller must
        restart/rebaseline the race before sending another policy action because Trackmania
        advanced while the watchdog held neutral.
        """

        if not self._recoverable_watchdog:
            raise RuntimeError("recoverable watchdog is not enabled for this environment")
        with self._actuator_lock:
            failure = self._watchdog_failure
            if not isinstance(failure, RecoverableLatchedWatchdogTimeout):
                raise RuntimeError("no recoverable latched watchdog timeout is pending")
            # The watchdog already neutralized, but repeat the write before clearing the
            # failure so the boundary is explicit and fail-safe.
            self.actuator.neutral()
            self._hold_active = False
            # Focus loss remains fatal: do not clear the timeout if the foreground guard fails.
            self.actuator.ensure_safe()
            self._watchdog_failure = None
            self._last_action_refresh = 0.0
            self._watchdog_status = {
                **self._watchdog_status,
                "status": "same_race_rebaseline_pending",
                "project_restart_sent": False,
            }
            return {
                "timeout_s": failure.timeout_s,
                "observed_s": failure.observed_s,
            }

    def recover_foreground_ambiguity(
        self,
        failure: TransientForegroundWindowError,
        *,
        observation_s: float = 3.0,
    ) -> dict[str, Any]:
        """Hold neutral and prove focus plus telemetry identity after one NULL HWND."""

        previous = self.pipeline.previous_frame
        if previous is None:
            raise RuntimeError("foreground recovery requires an accepted telemetry baseline")
        binding_before = self._reset_binding(previous)
        recover = getattr(self.actuator, "recover_transient_foreground", None)
        if not callable(recover):
            raise RuntimeError("actuator does not support bounded foreground recovery") from failure
        with self._actuator_lock:
            self.actuator.neutral()
            self._hold_active = False
            pending = self._watchdog_failure
            if pending is not None and not isinstance(
                pending, TransientForegroundWindowError
            ):
                self._raise_watchdog_failure()
        evidence = cast(dict[str, Any], recover(observation_s=observation_s))
        snapshot = self.pump.latest_with_generation
        latest = snapshot.frame
        if (
            not snapshot.frame_is_current
            or latest is None
            or snapshot.connection_generation != binding_before.telemetry_generation
            or latest.session_id != previous.session_id
            or latest.map_uid_fingerprint != previous.map_uid_fingerprint
            or latest.start_time_ms != previous.start_time_ms
            or latest.race_phase is not RacePhase.ACTIVE
            or latest.finished
            or latest.sequence <= previous.sequence
            or latest.respawns != previous.respawns
        ):
            raise RuntimeError(
                "foreground returned but the telemetry connection or race generation changed"
            ) from failure
        with self._actuator_lock:
            pending = self._watchdog_failure
            if pending is None or isinstance(pending, TransientForegroundWindowError):
                self._watchdog_failure = None
            else:
                self._raise_watchdog_failure()
            self._watchdog_status = {
                **self._watchdog_status,
                "status": "foreground_recovered_rebaseline_pending",
                "failure_type": type(failure).__name__,
                "failure_message": str(failure),
                "project_restart_sent": False,
                "foreground_recovery": evidence,
            }
        return evidence

    def _apply_action(self, action: Action) -> None:
        with self._actuator_lock:
            self._raise_watchdog_failure()
            self._check_latched_action_timeout_locked(detector_stage="before_action")
            self._raise_watchdog_failure()
            first_write_started_at = (
                time.monotonic() if self._latched_control and not self._hold_active else None
            )
            try:
                self.actuator.apply(action)
            except TransientForegroundWindowError as exc:
                self._hold_active = False
                if self._watchdog_failure is None:
                    self._watchdog_failure = exc
                    self._watchdog_status = {
                        "status": "foreground_ambiguity_neutralized",
                        "failure_type": type(exc).__name__,
                        "failure_message": str(exc),
                        "failure_monotonic_ns": time.monotonic_ns(),
                        "last_action_age_s": max(
                            0.0, time.monotonic() - self._last_action_refresh
                        ),
                        "project_restart_sent": False,
                    }
                raise
            if self._latched_control:
                self._last_latched_action = action
                if first_write_started_at is not None:
                    # The physical write may happen before apply() returns. Bound a first
                    # write conservatively from call entry rather than forgiving its entire
                    # duration because there was no previously armed hold.
                    self._last_action_refresh = first_write_started_at
                    self._hold_active = True
                # A controller write can itself block while this lock excludes the polling
                # watchdog. The candidate was written, so retain its identity in failure
                # evidence, but do not hide an expired prior hold by refreshing afterward.
                checked_at = self._check_latched_action_timeout_locked(
                    detector_stage="after_action",
                )
                self._raise_watchdog_failure()
                self._last_action_refresh = (
                    time.monotonic() if checked_at is None else checked_at
                )
                self._hold_active = True

    def _check_latched_action_timeout_locked(self, *, detector_stage: str) -> float | None:
        """Check the held-action deadline while the caller owns the actuator lock.

        Polling alone is insufficient: an unscheduled watchdog must not let the action loop
        overwrite an expired hold or renew its heartbeat. Return the checked timestamp so a
        healthy caller cannot renew to a later, unchecked time.
        """

        if not self._latched_control or not self._hold_active:
            return None
        checked_at = time.monotonic()
        age_s = checked_at - self._last_action_refresh
        timeout_s = self.config.action.hold_watchdog_timeout_s
        if age_s <= timeout_s:
            return checked_at
        neutral_failure: BaseException | None = None
        try:
            self.actuator.neutral()
        except BaseException as exc:
            neutral_failure = exc
        finally:
            self._hold_active = False
        if self._watchdog_failure is None:
            failure = neutral_failure or RecoverableLatchedWatchdogTimeout(
                timeout_s=timeout_s,
                observed_s=age_s,
            )
            self._watchdog_failure = failure
            self._watchdog_status = {
                "status": (
                    "timing_deadman_neutralized" if neutral_failure is None
                    else "fatal_controller_neutral_failure"
                ),
                "failure_type": type(failure).__name__,
                "failure_message": str(failure),
                "failure_monotonic_ns": time.monotonic_ns(),
                "last_action_age_s": age_s,
                "last_action_refresh_monotonic_ns": int(self._last_action_refresh * 1e9),
                "timeout_observed_monotonic_ns": int(checked_at * 1e9),
                "detector_stage": detector_stage,
                "latched_action": dataclasses.asdict(self._last_latched_action),
                "neutral_applied": neutral_failure is None,
                "project_restart_sent": False,
            }
        return None

    def neutral(self) -> None:
        """Immediately release all controls and disarm the latched-action watchdog."""

        with self._actuator_lock:
            self.actuator.neutral()
            self._hold_active = False

    def ensure_safe(self) -> None:
        """Expose foreground/deadman safety while preserving latched-control semantics."""

        # In recoverable-v3 mode a timing deadman is intentionally surfaced at the next
        # attempted environment action, where the collector can discard the unobserved tail
        # and rebaseline the same physical race. Transport/backpressure safety polls verify the
        # foreground guard, but they must not turn that already-neutralized timing event into
        # a fatal transport exception before the action loop can recover it.
        failure = self._watchdog_failure
        if not (
            self._recoverable_watchdog and isinstance(failure, RecoverableLatchedWatchdogTimeout)
        ):
            self._raise_watchdog_failure()
        with self._actuator_lock:
            try:
                self.actuator.ensure_safe()
            except BaseException as exc:
                self._hold_active = False
                if (
                    isinstance(exc, TransientForegroundWindowError)
                    and self._watchdog_failure is None
                ):
                    self._watchdog_failure = exc
                    self._watchdog_status = {
                        "status": "foreground_ambiguity_neutralized",
                        "failure_type": type(exc).__name__,
                        "failure_message": str(exc),
                        "failure_monotonic_ns": time.monotonic_ns(),
                        "last_action_age_s": max(
                            0.0, time.monotonic() - self._last_action_refresh
                        ),
                        "project_restart_sent": False,
                    }
                raise

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(self._SAFETY_POLL_INTERVAL_S):
            if not self._hold_active:
                continue
            with self._actuator_lock:
                if not self._hold_active:
                    continue
                try:
                    self.actuator.ensure_safe()
                except BaseException as exc:
                    self._hold_active = False
                    if self._watchdog_failure is None:
                        self._watchdog_failure = exc
                        self._watchdog_status = {
                            "status": "fatal_foreground_or_controller_failure",
                            "failure_type": type(exc).__name__,
                            "failure_message": str(exc),
                            "failure_monotonic_ns": time.monotonic_ns(),
                            "last_action_age_s": max(
                                0.0, time.monotonic() - self._last_action_refresh
                            ),
                            "latched_action": dataclasses.asdict(
                                self._last_latched_action
                            ),
                            "neutral_applied": True,
                            "project_restart_sent": False,
                        }
                    continue
                self._check_latched_action_timeout_locked(detector_stage="watchdog_poll")

    @staticmethod
    def _looks_like_fresh_race_after(
        baseline: TelemetryFrame,
        frame: TelemetryFrame | None,
    ) -> bool:
        return bool(
            frame is not None
            and frame.protocol == "v1"
            and frame.valid
            and not frame.finished
            and frame.race_phase is RacePhase.ACTIVE
            and frame.session_id == baseline.session_id
            and frame.map_uid_fingerprint == baseline.map_uid_fingerprint
            and frame.start_time_ms > baseline.start_time_ms
            and 0 <= frame.race_time_ms <= 2500
            and frame.sequence > baseline.sequence
        )

    def _reset_confirmed_new_race(self, frame: TelemetryFrame) -> ResetResult:
        """Reset temporal state only after proving the car is near this map's start."""

        reset = self.pipeline.reset(frame)
        if (
            reset.projection.progress_fraction
            > self._MAX_CONFIRMED_START_PROGRESS_FRACTION
        ):
            self._terminal_sealed = True
            raise RuntimeError(
                "fresh-race confirmation was not near the map start: "
                f"progress={reset.projection.arc_length_m:.3f}m "
                f"({reset.projection.progress_fraction:.3%})"
            )
        self._terminal_sealed = False
        return reset

    @staticmethod
    def _restart_lifecycle_already_in_progress(
        baseline: TelemetryFrame,
        latest: TelemetryFrame | None,
        *,
        restart_intent: str | None,
    ) -> bool:
        """Return true when a newer lifecycle frame makes a Delete request stale.

        The reset coordinator binds the command to ``baseline``.  This final telemetry
        check is deliberately performed by the caller immediately before authorizing the
        physical action.  Loading/countdown/new-race evidence must be adopted instead of
        allowing an old terminal decision to restart the next race.  The measured v0.1.4
        EndRound results heartbeat is the one invalid shape that still permits the initial
        normal Delete; it does not itself prove that a new race is underway.
        """

        if latest is None or latest.received_monotonic_ns <= baseline.received_monotonic_ns:
            return False
        if latest.protocol != "v1":
            raise ResetCoordinatorError(
                "restart command became stale because rich-v1 telemetry disappeared"
            )
        if latest.session_id != baseline.session_id:
            raise ResetCoordinatorError(
                "restart command became stale because the bridge session changed"
            )
        if latest.map_uid_fingerprint not in (0, baseline.map_uid_fingerprint):
            raise ResetCoordinatorError(
                "restart command became stale because the map fingerprint changed"
            )
        if latest.start_time_ms > baseline.start_time_ms:
            return True

        if not latest.valid:
            exact_end_round_results = (
                restart_intent == "finish"
                and latest.map_uid_fingerprint == baseline.map_uid_fingerprint
                and latest.race_phase is RacePhase.UNAVAILABLE
                and latest.race_state == 6
                and not latest.finished
                and latest.spawn_status == 0
                and latest.race_time_ms == 0
                and latest.start_time_ms == 0
                and latest.end_time_ms == 0
            )
            stale_invalid_copy = (
                latest.map_uid_fingerprint == baseline.map_uid_fingerprint
                and latest.finished == baseline.finished
                and latest.race_state == baseline.race_state
                and latest.start_time_ms == baseline.start_time_ms
                and latest.race_time_ms >= baseline.race_time_ms
            )
            return not (exact_end_round_results or stale_invalid_copy)

        if not baseline.finished:
            return latest.race_phase is not RacePhase.ACTIVE

        same_finish = (
            latest.race_phase is RacePhase.FINISHED
            and latest.finished
            and latest.race_state == 11
            and latest.start_time_ms == baseline.start_time_ms
        )
        measured_results_prefix = (
            latest.race_phase is RacePhase.TRANSITION
            and not latest.finished
            and latest.race_state in {1, 6}
            and latest.spawn_status == 0
            and latest.start_time_ms == baseline.start_time_ms
        )
        return not (same_finish or measured_results_prefix)

    def _adopt_external_restart_in_progress(
        self,
        baseline: TelemetryFrame,
        *,
        timeout_s: float,
        restart_intent: str | None,
    ) -> ResetResult:
        """Confirm and adopt a lifecycle that began before the project sent Delete."""

        source, reason_code = self._reset_source(restart_intent)
        request = self._reset_request(
            baseline,
            source=source,
            reason_code=f"{reason_code}_already_completed_externally",
        )
        frame = self._wait_for_confirmed_restart(baseline, timeout_s)
        confirmed = self._reset_confirmed_new_race(frame)
        self.reset_coordinator.observe_external_restart(
            request,
            new_start_time_ms=frame.start_time_ms,
        )
        self._episode_id += 1
        self.limiter.reset()
        self._next_deadline = time.perf_counter()
        return confirmed

    def reset(
        self,
        *,
        perform_restart: bool = False,
        timeout_s: float = 10.0,
        restart_intent: str | None = None,
    ) -> ResetResult:
        if not self.pump.running:
            self.pump.start()
        self._start_watchdog()
        confirmed_reset: ResetResult | None = None
        if perform_restart:
            # Reset audit state before any restart-specific safety or baseline operation. A
            # failure before request 1 must never inherit evidence from an earlier success.
            self.last_reset_evidence = ()
            self.last_reset_trace = []
            self.last_reset_attempts = []
            self._last_reset_observed_frame = None
        if self._latched_control:
            self.neutral()
        if perform_restart:
            self.neutral()
            try:
                previous = self.pipeline.previous_frame
                if previous is not None:
                    with self._actuator_lock:
                        lifecycle_already_in_progress = (
                            self._restart_lifecycle_already_in_progress(
                                previous,
                                self.pump.latest,
                                restart_intent=restart_intent,
                            )
                        )
                    if lifecycle_already_in_progress:
                        return self._adopt_external_restart_in_progress(
                            previous,
                            timeout_s=timeout_s,
                            restart_intent=restart_intent,
                        )
                baseline = self._restart_baseline(
                    timeout_s,
                    restart_intent=restart_intent,
                )
                if baseline.protocol == "legacy_tmrl":
                    raise RuntimeError(
                        "automatic reset cannot be telemetry-confirmed with the legacy TMRL feed"
                    )

                self.last_reset_evidence = ()
                self.last_reset_trace = [self._lifecycle_trace_record(baseline, "baseline")]
                self._last_reset_observed_frame = None
                command: ResetCommand | None = None
                attempt: dict[str, Any] | None = None
                lifecycle_already_in_progress = False
                try:
                    with self._actuator_lock:
                        # Re-read the newest telemetry at the last controller boundary.  The
                        # earlier check handles the common case; this second check closes the
                        # window in which loading or a fresh race can appear while the reset
                        # baseline is being prepared.
                        lifecycle_already_in_progress = (
                            self._restart_lifecycle_already_in_progress(
                                baseline,
                                self.pump.latest,
                                restart_intent=restart_intent,
                            )
                        )
                        if not lifecycle_already_in_progress:
                            source, reason_code = self._reset_source(restart_intent)
                            command = self.reset_coordinator.begin(
                                self._reset_request(
                                    baseline,
                                    source=source,
                                    reason_code=reason_code,
                                )
                            )
                            attempt = self._new_reset_attempt(
                                1,
                                baseline,
                                request_kind="configured_restart",
                                physical_key=self.config.action.restart_key.casefold(),
                                restart_intent=restart_intent,
                            )
                            attempt["command_id"] = command.command_id
                            self.last_reset_attempts.append(attempt)
                            attempt["request_started_monotonic_ns"] = time.monotonic_ns()
                            self.reset_coordinator.authorize_action(
                                command,
                                action="delete_once",
                                current_binding=self._reset_binding(baseline),
                            )
                            self.actuator.request_restart()
                            self.reset_coordinator.record_action_sent(
                                command,
                                action="delete_once",
                            )
                            attempt["request_completed_monotonic_ns"] = time.monotonic_ns()
                            attempt["sent"] = True
                            attempt["status"] = "awaiting_confirmation"
                    if lifecycle_already_in_progress:
                        return self._adopt_external_restart_in_progress(
                            baseline,
                            timeout_s=timeout_s,
                            restart_intent=restart_intent,
                        )
                    if command is None or attempt is None:
                        raise RuntimeError(
                            "restart action path did not create its coordinator command"
                        )
                    try:
                        frame = self._wait_for_confirmed_restart(
                            baseline,
                            timeout_s,
                            reset_command=command,
                            allow_finish_fallback=restart_intent == "finish",
                        )
                        self._finish_reset_attempt(attempt, status="confirmed")
                    except FinishResultsScreenAttested as attested:
                        self._finish_reset_attempt(attempt, status="results_screen_attested")
                        self._validate_restart_resend_safety(
                            attempt,
                            failure=attested,
                            purpose="finish-results fallback",
                        )
                        frame = self._request_finish_results_fallback(
                            baseline,
                            timeout_s=timeout_s,
                            gate=attested.gate,
                            restart_intent="finish",
                            command=command,
                        )
                    confirmed_reset = self._reset_confirmed_new_race(frame)
                    self.reset_coordinator.confirm(
                        command,
                        new_start_time_ms=frame.start_time_ms,
                    )
                    self._episode_id += 1
                except BaseException as exc:
                    if attempt is not None and attempt.get("status") not in {
                        "confirmed",
                        "results_screen_attested",
                    }:
                        self._finish_reset_attempt(
                            attempt,
                            status=(
                                "confirmation_timeout"
                                if isinstance(exc, TimeoutError)
                                else "failed"
                            ),
                            failure=exc,
                        )
                    if command is not None and self.reset_coordinator.active_command is command:
                        self.reset_coordinator.fail(
                            command,
                            result="restart_confirmation_failed",
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    raise
            except BaseException:
                self.neutral()
                raise
        else:
            frame = self.pump.wait_for_frame(valid_only=True, timeout_s=timeout_s)
            confirmed_reset = self.pipeline.reset(frame)
            self._terminal_sealed = False
        self.limiter.reset()
        self._next_deadline = time.perf_counter()
        if confirmed_reset is None:
            raise RuntimeError("reset completed without a validated environment baseline")
        return confirmed_reset

    def _restart_baseline(
        self,
        timeout_s: float,
        *,
        restart_intent: str | None,
    ) -> TelemetryFrame:
        """Return a recent valid rich baseline without waiting past a results transition."""

        previous = self.pipeline.previous_frame
        latest = self.pump.latest
        now_ns = time.monotonic_ns()

        # Prefer the newest valid pump sample when one exists. During the results UI,
        # ``latest`` is normally an invalid heartbeat, so this naturally falls back to
        # the pipeline's last accepted terminal frame without waiting for another valid
        # sample that cannot exist until after a successful restart.
        candidates: tuple[TelemetryFrame | None, ...]
        if restart_intent == "finish":
            exact_terminal = (
                previous is not None
                and previous.protocol == "v1"
                and previous.valid
                and previous.finished
                and previous.race_phase is RacePhase.FINISHED
                and previous.race_state == 11
                and previous.map_uid_fingerprint != 0
                and previous.start_time_ms > 0
            )
            if not exact_terminal:
                raise ResetCoordinatorError(
                    "finish recovery requires the exact accepted rich-v1 Finish(11) terminal"
                )
            candidates = (previous,)
        else:
            candidates = (latest, previous)
        for candidate in candidates:
            if candidate is None or not candidate.valid or candidate.protocol != "v1":
                continue
            age_s = (now_ns - candidate.received_monotonic_ns) / 1e9
            if age_s < 0.0 or age_s > self.config.bridge.max_staleness_s:
                continue
            if previous is not None:
                if candidate.session_id != previous.session_id:
                    raise RuntimeError("bridge session changed before automatic restart")
                if candidate.map_uid_fingerprint != previous.map_uid_fingerprint:
                    raise RuntimeError("map changed before automatic restart")
            if (
                latest is not None
                and latest.received_monotonic_ns > candidate.received_monotonic_ns
            ):
                if latest.session_id != candidate.session_id:
                    raise RuntimeError("bridge session changed before automatic restart")
                if latest.valid and latest.map_uid_fingerprint != candidate.map_uid_fingerprint:
                    raise RuntimeError("map changed before automatic restart")
            return candidate

        # A brand-new environment has no accepted frame yet, so retain the established
        # initial-run behavior. Once the pipeline has accepted a frame, never wait through
        # a results-screen invalid-heartbeat interval merely to obtain another valid sample.
        if previous is not None:
            raise TimeoutError("no recent valid rich telemetry baseline for automatic restart")

        snapshot = self.pump.latest
        return self.pump.wait_for_frame(
            after_received_ns=(snapshot.received_monotonic_ns if snapshot is not None else None),
            valid_only=True,
            timeout_s=timeout_s,
        )

    def _validate_restart_resend_safety(
        self,
        attempt: dict[str, Any],
        *,
        failure: BaseException,
        purpose: str,
    ) -> None:
        """Revalidate neutral, foreground, connection generation, and freshness."""

        self.neutral()
        self.actuator.ensure_safe()
        if not self.pump.running or not self.pump.connected:
            raise TimeoutError(
                f"refusing {purpose} because the telemetry pump is not connected"
            ) from failure

        pump_after = attempt.get("pump_after")
        if not isinstance(pump_after, dict):
            raise TimeoutError(
                f"refusing {purpose} because the post-request pump audit is unavailable"
            ) from failure
        connection_counts = (
            attempt["pump_before"].get("connection_count"),
            pump_after.get("connection_count"),
            getattr(self.pump, "connection_count", None),
        )
        if (
            any(type(value) is not int for value in connection_counts)
            or len(set(connection_counts)) != 1
        ):
            raise TimeoutError(
                f"refusing {purpose} because the telemetry connection generation changed "
                "or is unavailable"
            ) from failure

        post_request_frame = self._last_reset_observed_frame
        if post_request_frame is None:
            raise TimeoutError(
                f"refusing {purpose} because no post-request telemetry was observed"
            ) from failure
        telemetry_age_s = (time.monotonic_ns() - post_request_frame.received_monotonic_ns) / 1e9
        if telemetry_age_s < 0.0 or telemetry_age_s > self.config.bridge.max_staleness_s:
            raise TimeoutError(
                f"refusing {purpose} because post-request telemetry has an unsafe age: "
                f"{telemetry_age_s:.3f}s"
            ) from failure

    def _finish_results_fallback_gate(
        self,
        baseline: TelemetryFrame,
        *,
        restart_intent: str | None,
        delete_attempt: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        """Prove the one UI state where a single Enter fallback is permitted."""

        if restart_intent != "finish":
            raise TimeoutError(
                "refusing finish-results fallback without explicit caller finish intent"
            )
        if self.config.action.restart_key.casefold() != "delete":
            raise TimeoutError(
                "refusing finish-results fallback because request one was not configured Delete"
            )
        previous = self.pipeline.previous_frame
        exact_finish_ui = (
            baseline.protocol == "v1"
            and baseline.valid
            and baseline.finished
            and baseline.race_state == 11
            and baseline.race_phase is RacePhase.FINISHED
            and baseline.map_uid_fingerprint != 0
            and baseline.start_time_ms > 0
            and baseline.race_time_ms > 0
            and previous is not None
            and previous.protocol == "v1"
            and previous.valid
            and previous.finished
            and previous.race_state == 11
            and previous.session_id == baseline.session_id
            and previous.map_uid_fingerprint == baseline.map_uid_fingerprint
            and previous.start_time_ms == baseline.start_time_ms
        )
        if not exact_finish_ui:
            raise TimeoutError(
                "refusing finish-results fallback because the accepted baseline does not "
                "prove the exact rich-v1 Finish UI session/map/start"
            )

        if (
            len(self.last_reset_attempts) != 1
            or self.last_reset_attempts[0] is not delete_attempt
            or delete_attempt.get("request_kind") != "configured_restart"
            or delete_attempt.get("physical_key") != self.config.action.restart_key.casefold()
            or delete_attempt.get("restart_intent") != "finish"
            or delete_attempt.get("sent") is not True
            or delete_attempt.get("status") != "confirmation_timeout"
            or delete_attempt.get("evidence")
        ):
            raise TimeoutError(
                "refusing finish-results fallback because one clean timed-out configured "
                "restart request with finish intent was not proven"
            )

        request_started_ns = delete_attempt.get("request_started_monotonic_ns")
        confirmation_finished_ns = delete_attempt.get("confirmation_finished_monotonic_ns")
        full_confirmation_window = (
            type(request_started_ns) is int
            and type(confirmation_finished_ns) is int
            and confirmation_finished_ns - request_started_ns >= int(timeout_s * 1e9)
        )
        if not full_confirmation_window:
            raise TimeoutError(
                "refusing finish-results fallback because Delete did not receive its full "
                "confirmation window"
            )
        assert isinstance(request_started_ns, int)
        assert isinstance(confirmation_finished_ns, int)

        trace = delete_attempt.get("trace")
        observed = trace[1:] if isinstance(trace, list) else []
        if len(observed) < 3 or any(
            record.get("role") != "observed"
            or record.get("protocol") != "v1"
            or record.get("session_id") != baseline.session_id
            for record in observed
        ):
            raise TimeoutError(
                "refusing finish-results fallback because the post-Delete rich-v1 stream "
                "did not preserve the bridge session"
            )

        # The frozen v0.1.4 passive proof (2026-08-19) measured the real post-finish
        # results screen as a valid Finish(11) prefix followed by continuous invalid
        # EndRound(6) heartbeats.  Timer fields are unavailable there, while the v1
        # header still positively preserves the bridge session and map fingerprint.
        positive_suffix_start = next(
            (
                index
                for index, record in enumerate(observed)
                if record.get("valid") is False
                and record.get("race_phase") == "unavailable"
                and record.get("map_uid_fingerprint") == baseline.map_uid_fingerprint
                and record.get("race_time_ms") == 0
                and record.get("start_time_ms") == 0
                and record.get("end_time_ms") == 0
                and record.get("race_state") == 6
                and record.get("spawn_status") == 0
                and record.get("finished") is False
            ),
            None,
        )
        if positive_suffix_start is None:
            raise TimeoutError(
                "refusing finish-results fallback because no positive v0.1.4 EndRound "
                "results-screen invalid-heartbeat attestation was observed"
            )
        pre_attestation = observed[:positive_suffix_start]
        positive_suffix = observed[positive_suffix_start:]
        if any(
            record.get("valid") is not True
            or record.get("map_uid_fingerprint") != baseline.map_uid_fingerprint
            or record.get("start_time_ms") != baseline.start_time_ms
            or record.get("race_phase") not in {"finished", "transition"}
            or (
                record.get("race_phase") == "finished"
                and (
                    record.get("finished") is not True
                    or record.get("race_state") != 11
                )
            )
            or (
                record.get("race_phase") == "transition"
                and (
                    record.get("finished") is not False
                    or record.get("race_state") not in {1, 6}
                    or record.get("spawn_status") != 0
                )
            )
            for record in pre_attestation
        ) or any(
            record.get("valid") is not False
            or record.get("race_phase") != "unavailable"
            or record.get("map_uid_fingerprint") != baseline.map_uid_fingerprint
            or record.get("race_time_ms") != 0
            or record.get("start_time_ms") != 0
            or record.get("end_time_ms") != 0
            or record.get("race_state") != 6
            or record.get("spawn_status") != 0
            or record.get("finished") is not False
            for record in positive_suffix
        ):
            raise TimeoutError(
                "refusing finish-results fallback because the positive v0.1.4 EndRound "
                "attestation was preceded or followed by contradictory lifecycle telemetry"
            )

        received_ns = [record.get("received_monotonic_ns") for record in observed]
        sequences = [record.get("sequence") for record in observed]
        if not all(type(value) is int for value in received_ns) or not all(
            type(value) is int for value in sequences
        ):
            raise TimeoutError(
                "refusing finish-results fallback because heartbeat timing or sequence "
                "metadata is unavailable"
            )
        received_times = cast(list[int], received_ns)
        sequence_values = cast(list[int], sequences)
        request_completed_ns = delete_attempt.get("request_completed_monotonic_ns")
        if type(request_completed_ns) is not int:
            raise TimeoutError(
                "refusing finish-results fallback because Delete completion time is unavailable"
            )
        assert isinstance(request_completed_ns, int)
        maximum_gap_ns = int(self.config.bridge.max_staleness_s * 1e9)
        inter_heartbeat_gaps = [later - earlier for earlier, later in pairwise(received_times)]
        first_delay_ns = received_times[0] - request_started_ns
        last_trailing_ns = confirmation_finished_ns - received_times[-1]
        positive_suffix_received = received_times[positive_suffix_start:]
        minimum_positive_suffix_ns = 2_000_000_000
        maximum_positive_suffix_start_ns = 5_000_000_000
        positive_suffix_start_delay_ns = positive_suffix_received[0] - request_started_ns
        persistent_heartbeat_stream = (
            all(later > earlier for earlier, later in pairwise(received_times))
            and all(later > earlier for earlier, later in pairwise(sequence_values))
            and first_delay_ns >= 0
            and first_delay_ns <= maximum_gap_ns
            and received_times[-1] >= request_completed_ns
            and last_trailing_ns >= 0
            and last_trailing_ns <= maximum_gap_ns
            and bool(inter_heartbeat_gaps)
            and max(inter_heartbeat_gaps) <= maximum_gap_ns
            and len(positive_suffix_received) >= 3
            and 0 <= positive_suffix_start_delay_ns <= maximum_positive_suffix_start_ns
            and positive_suffix_received[-1] - positive_suffix_received[0]
            >= minimum_positive_suffix_ns
        )
        if not persistent_heartbeat_stream:
            raise TimeoutError(
                "refusing finish-results fallback because the rich-v1 stream did not cover "
                "the full Delete window with bounded gaps and end in at least two seconds "
                "of uninterrupted positive EndRound results-screen heartbeats"
            )

        if getattr(self.actuator, "finish_results_key", None) != "enter" or not callable(
            getattr(self.actuator, "request_finish_results_fallback", None)
        ):
            raise RuntimeError(
                "refusing finish-results fallback because the actuator does not expose the "
                "fixed Enter fallback"
            )

        return {
            "baseline_finish_ui_proven": True,
            "baseline_session_id": baseline.session_id,
            "baseline_map_uid_fingerprint": baseline.map_uid_fingerprint,
            "baseline_start_time_ms": baseline.start_time_ms,
            "caller_restart_intent": "finish",
            "configured_restart_attempts": 1,
            "delete_confirmation_window_s": (confirmation_finished_ns - request_started_ns) / 1e9,
            "pre_attestation_frames": len(pre_attestation),
            "invalid_results_heartbeats": len(positive_suffix),
            "positive_end_round_results_heartbeats": True,
            "same_map_and_session_heartbeats": True,
            "invalid_heartbeat_timer_fields_unavailable": True,
            "invalid_heartbeat_span_ms": (
                positive_suffix_received[-1] - positive_suffix_received[0]
            )
            / 1_000_000.0,
            "minimum_positive_finish_suffix_ms": minimum_positive_suffix_ns / 1_000_000.0,
            "positive_finish_suffix_start_delay_ms": positive_suffix_start_delay_ns / 1_000_000.0,
            "maximum_positive_finish_suffix_start_delay_ms": (
                maximum_positive_suffix_start_ns / 1_000_000.0
            ),
            "first_heartbeat_delay_ms": first_delay_ns / 1_000_000.0,
            "last_heartbeat_to_confirmation_ms": last_trailing_ns / 1_000_000.0,
            "maximum_inter_heartbeat_gap_ms": max(inter_heartbeat_gaps) / 1_000_000.0,
            "maximum_allowed_heartbeat_gap_ms": maximum_gap_ns / 1_000_000.0,
            "strictly_advancing_heartbeat_sequence": True,
            "no_restart_confirmation_markers": True,
            "same_connection_generation": True,
            "fixed_physical_key": "enter",
        }

    def _request_finish_results_fallback(
        self,
        baseline: TelemetryFrame,
        *,
        timeout_s: float,
        gate: dict[str, Any],
        restart_intent: str,
        command: ResetCommand,
    ) -> TelemetryFrame:
        """Send the single gated Enter pulse and require the normal fresh-race proof."""

        if self._looks_like_fresh_race_after(baseline, self.pump.latest):
            return self._wait_for_confirmed_restart(
                baseline,
                timeout_s,
                reset_command=command,
            )
        attested_frame = self._last_reset_observed_frame
        self.last_reset_evidence = ()
        self.last_reset_trace = [self._lifecycle_trace_record(baseline, "baseline")]
        self._last_reset_observed_frame = None
        attempt = self._new_reset_attempt(
            len(self.last_reset_attempts) + 1,
            baseline,
            request_kind="finish_results_improve_fallback",
            physical_key="enter",
            restart_intent=restart_intent,
        )
        attempt["command_id"] = command.command_id
        attempt["gate"] = dict(gate)
        self.last_reset_attempts.append(attempt)
        try:
            with self._actuator_lock:
                latest = self.pump.latest
                last_observed = attested_frame
                latest_age_s = (
                    float("inf")
                    if latest is None
                    else (time.monotonic_ns() - latest.received_monotonic_ns) / 1e9
                )
                exact_current_end_round = (
                    latest is not None
                    and last_observed is not None
                    and latest.received_monotonic_ns
                    >= last_observed.received_monotonic_ns
                    and latest.sequence >= last_observed.sequence
                    and latest.protocol == "v1"
                    and not latest.valid
                    and latest.race_phase is RacePhase.UNAVAILABLE
                    and latest.session_id == baseline.session_id
                    and latest.map_uid_fingerprint == baseline.map_uid_fingerprint
                    and latest.race_state == 6
                    and not latest.finished
                    and latest.spawn_status == 0
                    and latest.race_time_ms == 0
                    and latest.start_time_ms == 0
                    and latest.end_time_ms == 0
                    and 0.0 <= latest_age_s <= self.config.bridge.max_staleness_s
                    and self._reset_binding(baseline) == command.request.binding
                )
                if not exact_current_end_round:
                    raise ResetCoordinatorError(
                        "finish-results Enter was canceled because the newest telemetry no "
                        "longer attested the bound EndRound results screen"
                    )
                assert latest is not None
                attempt["request_started_monotonic_ns"] = time.monotonic_ns()
                evidence_window_ms = int(gate.get("evidence_window_ms", 0))
                self.reset_coordinator.update_evidence_window(
                    command,
                    evidence_window_ms,
                )
                self.reset_coordinator.authorize_action(
                    command,
                    action="enter_once",
                    current_binding=self._reset_binding(baseline),
                )
                self.actuator.request_finish_results_fallback()
                self.reset_coordinator.record_action_sent(
                    command,
                    action="enter_once",
                )
                attempt["request_completed_monotonic_ns"] = time.monotonic_ns()
                attempt["sent"] = True
                attempt["status"] = "awaiting_confirmation"
                attempt["latest_end_round_sequence_before_input"] = latest.sequence
            frame = self._wait_for_confirmed_restart(
                baseline,
                timeout_s,
                reset_command=command,
            )
            self._finish_reset_attempt(attempt, status="confirmed")
            return frame
        except BaseException as exc:
            self._finish_reset_attempt(
                attempt,
                status=("confirmation_timeout" if isinstance(exc, TimeoutError) else "failed"),
                failure=exc,
            )
            raise

    def _pump_audit(self) -> dict[str, Any]:
        latest = self.pump.latest
        return {
            "running": bool(self.pump.running),
            "connected": bool(getattr(self.pump, "connected", False)),
            "connection_count": getattr(self.pump, "connection_count", None),
            "received_frames": getattr(self.pump, "received_frames", None),
            "last_error": getattr(self.pump, "last_error", None),
            "latest_sequence": None if latest is None else latest.sequence,
            "latest_received_monotonic_ns": (
                None if latest is None else latest.received_monotonic_ns
            ),
            "latest_valid": None if latest is None else latest.valid,
            "latest_protocol": None if latest is None else latest.protocol,
        }

    def _new_reset_attempt(
        self,
        attempt_number: int,
        baseline: TelemetryFrame,
        *,
        request_kind: str = "configured_restart",
        physical_key: str | None = None,
        restart_intent: str | None = None,
    ) -> dict[str, Any]:
        return {
            "attempt": attempt_number,
            "request_kind": request_kind,
            "physical_key": physical_key,
            "restart_intent": restart_intent,
            "sent": False,
            "status": "pending_send",
            "baseline": self._lifecycle_trace_record(baseline, "baseline"),
            "pump_before": self._pump_audit(),
            "request_started_monotonic_ns": None,
            "request_completed_monotonic_ns": None,
            "failure_type": None,
            "failure_message": None,
            "evidence": [],
            "trace": [],
            "pump_after": None,
        }

    def _finish_reset_attempt(
        self,
        attempt: dict[str, Any],
        *,
        status: str,
        failure: BaseException | None = None,
    ) -> None:
        attempt["confirmation_finished_monotonic_ns"] = time.monotonic_ns()
        attempt["status"] = status
        attempt["failure_type"] = None if failure is None else type(failure).__name__
        attempt["failure_message"] = None if failure is None else str(failure)
        attempt["evidence"] = list(self.last_reset_evidence)
        attempt["trace"] = list(self.last_reset_trace)
        attempt["pump_after"] = self._pump_audit()

    def _wait_for_confirmed_restart(
        self,
        baseline: TelemetryFrame,
        timeout_s: float,
        *,
        reset_command: ResetCommand | None = None,
        allow_finish_fallback: bool = False,
    ) -> TelemetryFrame:
        confirmation = RestartConfirmation(baseline)
        self.last_reset_evidence = ()
        self.last_reset_trace = [self._lifecycle_trace_record(baseline, "baseline")]
        self._last_reset_observed_frame = None
        deadline = time.monotonic() + timeout_s
        after_ns = baseline.received_monotonic_ns
        results_suffix_started_ns: int | None = None
        results_suffix_last_ns: int | None = None
        results_suffix_last_sequence: int | None = None
        results_suffix_frames = 0
        results_fallback_disarmed = not allow_finish_fallback
        results_disarm_reason: str | None = None
        exact_finish_baseline = (
            allow_finish_fallback
            and reset_command is not None
            and baseline.protocol == "v1"
            and baseline.valid
            and baseline.finished
            and baseline.race_state == 11
            and baseline.race_phase is RacePhase.FINISHED
            and baseline.map_uid_fingerprint != 0
            and baseline.start_time_ms > 0
            and reset_command.request.binding == self._reset_binding(baseline)
        )
        if allow_finish_fallback and not exact_finish_baseline:
            results_fallback_disarmed = True
            results_disarm_reason = "accepted baseline was not exact Finish(11)"
        while time.monotonic() < deadline:
            remaining = max(0.01, deadline - time.monotonic())
            wait_started = time.monotonic()
            try:
                frame = self.pump.wait_for_frame(
                    after_received_ns=after_ns,
                    valid_only=False,
                    timeout_s=min(remaining, self.config.bridge.max_staleness_s),
                )
            except TimeoutError:
                wait_finished = time.monotonic()
                if wait_finished >= deadline or wait_finished <= wait_started:
                    break
                if results_suffix_started_ns is not None:
                    results_fallback_disarmed = True
                    results_disarm_reason = "positive EndRound heartbeat stream was interrupted"
                continue
            except BaseException:
                # Preserve partial lifecycle evidence even when the telemetry wait itself
                # raises; the recovery gate must remain fail-closed.
                self.last_reset_evidence = confirmation.evidence
                raise
            after_ns = frame.received_monotonic_ns
            self._last_reset_observed_frame = frame
            if reset_command is not None:
                self.reset_coordinator.validate_binding(
                    reset_command,
                    current_binding=self._reset_binding(baseline),
                )
            if len(self.last_reset_trace) < 4096:
                self.last_reset_trace.append(self._lifecycle_trace_record(frame, "observed"))
            try:
                confirmed = confirmation.observe(frame)
            except BaseException:
                self.last_reset_evidence = confirmation.evidence
                raise
            if confirmed is not None:
                self.last_reset_evidence = confirmation.evidence
                return confirmed

            if results_fallback_disarmed:
                continue
            assert reset_command is not None
            same_header_identity = (
                frame.protocol == "v1"
                and frame.session_id == baseline.session_id
                and frame.map_uid_fingerprint == baseline.map_uid_fingerprint
                and self._reset_binding(baseline) == reset_command.request.binding
            )
            positive_end_round = (
                same_header_identity
                and not frame.valid
                and frame.race_phase is RacePhase.UNAVAILABLE
                and frame.race_state == 6
                and not frame.finished
                and frame.spawn_status == 0
                and frame.race_time_ms == 0
                and frame.start_time_ms == 0
                and frame.end_time_ms == 0
            )
            allowed_prefix = (
                same_header_identity
                and frame.valid
                and frame.start_time_ms == baseline.start_time_ms
                and (
                    (
                        frame.race_phase is RacePhase.FINISHED
                        and frame.finished
                        and frame.race_state == 11
                    )
                    or (
                        frame.race_phase is RacePhase.TRANSITION
                        and not frame.finished
                        and frame.race_state in {1, 6}
                        and frame.spawn_status == 0
                    )
                )
            )
            if positive_end_round:
                if results_suffix_started_ns is None:
                    results_suffix_started_ns = frame.received_monotonic_ns
                    results_suffix_last_ns = frame.received_monotonic_ns
                    results_suffix_last_sequence = frame.sequence
                    results_suffix_frames = 1
                    continue
                assert results_suffix_last_ns is not None
                assert results_suffix_last_sequence is not None
                gap_ns = frame.received_monotonic_ns - results_suffix_last_ns
                if (
                    gap_ns <= 0
                    or gap_ns > int(self.config.bridge.max_staleness_s * 1e9)
                    or frame.sequence <= results_suffix_last_sequence
                ):
                    results_fallback_disarmed = True
                    results_disarm_reason = "positive EndRound heartbeat timing was not continuous"
                    continue
                results_suffix_last_ns = frame.received_monotonic_ns
                results_suffix_last_sequence = frame.sequence
                results_suffix_frames += 1
                evidence_ns = results_suffix_last_ns - results_suffix_started_ns
                if evidence_ns >= int(self._finish_results_confirmation_s * 1e9):
                    evidence_window_ms = int(evidence_ns // 1_000_000)
                    raise FinishResultsScreenAttested(
                        {
                            "baseline_finish_ui_proven": True,
                            "baseline_session_id": baseline.session_id,
                            "baseline_map_uid_fingerprint": baseline.map_uid_fingerprint,
                            "baseline_start_time_ms": baseline.start_time_ms,
                            "caller_restart_intent": "finish",
                            "configured_restart_attempts": 1,
                            "positive_end_round_results_heartbeats": True,
                            "invalid_results_heartbeats": results_suffix_frames,
                            "evidence_window_ms": evidence_window_ms,
                            "minimum_confirmation_ms": int(
                                self._finish_results_confirmation_s * 1000
                            ),
                            "same_map_session_episode_generation": True,
                            "same_connection_generation": True,
                            "fixed_physical_key": "enter",
                        }
                    )
                continue
            if allowed_prefix and results_suffix_started_ns is None:
                continue
            results_fallback_disarmed = True
            results_disarm_reason = "results lifecycle evidence became contradictory"
        self.last_reset_evidence = confirmation.evidence
        if reset_command is not None:
            self.reset_coordinator.validate_binding(
                reset_command,
                current_binding=self._reset_binding(baseline),
            )
        evidence = ", ".join(confirmation.evidence) or "none"
        fallback = (
            ""
            if results_disarm_reason is None
            else f"; finish fallback disarmed: {results_disarm_reason}"
        )
        raise TimeoutError(
            "restart was not confirmed by a new active telemetry lifecycle; "
            f"reset markers: {evidence}{fallback}"
        )

    @staticmethod
    def _lifecycle_trace_record(frame: TelemetryFrame, role: str) -> dict[str, int | bool | str]:
        return {
            "role": role,
            "protocol": frame.protocol,
            "sequence": frame.sequence,
            "received_monotonic_ns": frame.received_monotonic_ns,
            "valid": frame.valid,
            "session_id": frame.session_id,
            "map_uid_fingerprint": frame.map_uid_fingerprint,
            "race_phase": frame.race_phase.name.lower(),
            "race_time_ms": frame.race_time_ms,
            "start_time_ms": frame.start_time_ms,
            "end_time_ms": frame.end_time_ms,
            "checkpoint_count": frame.checkpoint_count,
            "respawns": frame.respawns,
            "finished": frame.finished,
            "race_state": frame.race_state,
            "spawn_status": frame.spawn_status,
        }

    def _wait_until_safely(self, deadline: float) -> None:
        """Hold the current action only while foreground safety remains true."""

        while True:
            self.ensure_safe()
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return
            time.sleep(min(remaining, self._SAFETY_POLL_INTERVAL_S))

    def _wait_for_frame_safely(self, *, after_received_ns: int, timeout_s: float) -> TelemetryFrame:
        """Poll foreground safety while waiting for a post-action telemetry frame."""

        deadline = time.monotonic() + timeout_s
        while True:
            self.ensure_safe()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no fresh telemetry within {timeout_s:.3f}s")
            try:
                frame = self.pump.wait_for_frame(
                    after_received_ns=after_received_ns,
                    valid_only=True,
                    timeout_s=min(remaining, self._SAFETY_POLL_INTERVAL_S),
                )
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"no fresh telemetry within {timeout_s:.3f}s") from None
                continue
            self.ensure_safe()
            return frame

    def step(self, requested: Action) -> EnvironmentStep:
        if self._next_deadline is None or self.pipeline.previous_frame is None:
            raise RuntimeError("environment must be reset before stepping")
        if self._terminal_sealed:
            raise RuntimeError(
                "terminal episode is sealed; a confirmed reset is required before policy resumes"
            )
        self._raise_watchdog_failure()
        now = time.perf_counter()
        action = self.limiter.apply(requested, self.period_s)
        try:
            self._apply_action(action)
            self._next_deadline += self.period_s
            if now > self._next_deadline:
                self.missed_deadlines += 1
                self._next_deadline = now + self.period_s
            self._wait_until_safely(self._next_deadline)
            previous_frame = self.pipeline.previous_frame
            previous_ns = previous_frame.received_monotonic_ns
            frame = self._wait_for_frame_safely(
                after_received_ns=previous_ns,
                timeout_s=self.config.episode.telemetry_timeout_s,
            )
            # Check synchronously as well as polling: a delayed watchdog thread must not
            # permit an expired action to mutate the accepted transition pipeline.
            with self._actuator_lock:
                self._raise_watchdog_failure()
                self._check_latched_action_timeout_locked(detector_stage="before_transition")
                self._raise_watchdog_failure()
            # Keep the lock free during computation so the independent watchdog can still
            # release controls. If computation trips the deadman, discard the result; v3
            # same-race recovery rebaselines the local temporal tail before another action.
            staged_pipeline = (
                self.pipeline.preview_transition() if self._recoverable_watchdog else self.pipeline
            )
            result = staged_pipeline.transition(frame, action)
            with self._actuator_lock:
                self._raise_watchdog_failure()
                checked_at = self._check_latched_action_timeout_locked(
                    detector_stage="after_transition",
                )
                self._raise_watchdog_failure()
                # A rejected computation must never become the next recovery's trusted
                # frame, reward baseline, progress, observation history, or episode state.
                self.pipeline = staged_pipeline
                if (
                    checked_at is not None and not result.terminated and not result.truncated
                ):
                    # A healthy full step retains the existing caller-side watchdog window,
                    # but never advances its heartbeat past an unchecked deadline.
                    self._last_action_refresh = checked_at
        except TimeoutError:
            self.neutral()
            self._terminal_sealed = True
            previous = self.pipeline.previous_frame
            assert previous is not None  # The accepted anchor is retained across staged failures.
            projection = self.pipeline.progress.update(previous.position, previous.checkpoint_count)
            return EnvironmentStep(
                observation=self.pipeline.observations.build(previous, projection, action),
                reward=0.0,
                terminated=False,
                truncated=True,
                executed_action=action,
                frame=previous,
                projection=projection,
                reward_components={name: 0.0 for name in REWARD_COMPONENTS},
                reason="telemetry_timeout",
                info={
                    "needs_reset": False,
                    "missed_deadlines": self.missed_deadlines,
                    "reset_status": self.reset_status(),
                    "watchdog_status": self.watchdog_status(),
                },
            )
        except BaseException:
            self.neutral()
            raise

        # Legacy mode preserves the old pulse-to-neutral behavior exactly. Latched mode keeps
        # a non-terminal action physically held until the next action replaces it. Terminal
        # boundaries still release immediately before caller-side logging/reset work.
        if not self._latched_control or result.terminated or result.truncated:
            self.neutral()
        if result.reason == "external_restart":
            request = self._reset_request(
                previous_frame,
                source="external_observer",
                reason_code="active_race_generation_changed_without_project_command",
            )
            self.reset_coordinator.observe_external_restart(
                request,
                new_start_time_ms=result.frame.start_time_ms,
            )
            self._episode_id += 1
        if result.terminated or result.truncated:
            self._terminal_sealed = True
        result.info["missed_deadlines"] = self.missed_deadlines
        result.info["control_semantics"] = self.config.action.control_semantics
        result.info["reset_status"] = self.reset_status()
        result.info["watchdog_status"] = self.watchdog_status()
        return result

    @property
    def neutral_shutdown_snapshot(self) -> TelemetryPumpSnapshot | None:
        """Opt-in pre-write memory snapshot, NOT a neutral acknowledgment."""
        return getattr(self, "_neutral_shutdown_snapshot", None)

    @property
    def neutral_shutdown_snapshot_requested_monotonic_ns(self) -> int | None:
        """Time immediately before the opt-in bounded in-memory snapshot query."""
        return getattr(self, "_neutral_shutdown_snapshot_requested_monotonic_ns", None)

    @property
    def neutral_shutdown_snapshot_error(self) -> BaseException | None:
        """Fatal anchor-capture error exposed for the hook's durable diagnostics."""
        return getattr(self, "_neutral_shutdown_snapshot_error", None)

    @property
    def owned_controller_released(self) -> bool:
        """Opt-in neutral+device-release return status, NOT game-neutral proof.

        This remains separate from successful close/telemetry acknowledgment.
        A failed observation may permit post-release persistence draining only;
        it never becomes an acknowledged environment close or successful run.
        """
        return getattr(self, "_owned_controller_released", False)

    def close(self) -> None:
        """Release controls; optionally prove neutral before telemetry teardown.

        The opt-in hook receives this environment (including the pump's FULL
        continuity history) and a monotonic timestamp taken strictly AFTER the
        neutral write returns. It must only observe, never send actions/reset/
        UI input, and must enforce its own bounded observation deadline. A hook
        failure never skips teardown or becomes a successful close.

        The pre-write ``neutral_shutdown_snapshot`` uses the pump's fixed5ms
        memory-only query. It is an anchor, not proof of zero inputs; any query
        failure still immediately attempts neutral and every teardown. After a
        successful write the hook also runs on capture failure, so it can record
        ``neutral_shutdown_snapshot_error`` / bad anchor durably. A returned hook
        cannot erase that failure or turn it into an acknowledged close.

        No-hook callers retain the historical shutdown/exception behavior.
        """
        hook = getattr(self, "_on_neutral_written", None)
        if hook is not None:
            self._close_with_neutral_hook(hook)
            return
        try:
            self.neutral()
        finally:
            self._watchdog_stop.set()
            thread = self._watchdog_thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0.1, 2.0 * self._SAFETY_POLL_INTERVAL_S))
            self._watchdog_thread = None
            try:
                self.pump.stop()
            finally:
                self.actuator.close()

    def _close_with_neutral_hook(
        self, hook: Callable[[RealtimeTrackmaniaEnvironment, int], None],
    ) -> None:
        failures: list[BaseException] = []
        self._owned_controller_released = False
        neutral_written = False
        self._neutral_shutdown_snapshot = None
        self._neutral_shutdown_snapshot_requested_monotonic_ns = None
        self._neutral_shutdown_snapshot_error = None
        try:
            self._neutral_shutdown_snapshot_requested_monotonic_ns = time.monotonic_ns()
            self._neutral_shutdown_snapshot = self.pump.shutdown_snapshot()
        except BaseException as exc:
            self._neutral_shutdown_snapshot_error = exc
            failures.append(exc)
        try:
            self.neutral()
            neutral_written = True
        except BaseException as exc:
            # Failure to write neutral is authoritative even if a preceding
            # memory-only anchor query also failed; never call the observer.
            failures.insert(0, exc)
        else:
            try:
                neutral_written_monotonic_ns = time.monotonic_ns()
                snapshot = self._neutral_shutdown_snapshot
                if self._neutral_shutdown_snapshot_error is None and (
                    snapshot is None or not snapshot.connected
                    or not snapshot.frame_is_current or snapshot.frame is None
                ):
                    error = RuntimeError("pre-write shutdown snapshot is absent or not current")
                    self._neutral_shutdown_snapshot_error = error
                    failures.append(error)
                hook(self, neutral_written_monotonic_ns)
            except BaseException as exc:
                failures.append(exc)
        # Keep the earliest neutral/observation error as the primary failure,
        # but attempt EVERY resource teardown even if another cleanup fails.
        try:
            self._watchdog_stop.set()
        except BaseException as exc:
            failures.append(exc)
        thread = self._watchdog_thread
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=max(0.1, 2.0 * self._SAFETY_POLL_INTERVAL_S))
            except BaseException as exc:
                failures.append(exc)
        self._watchdog_thread = None
        try:
            self.pump.stop()
        except BaseException as exc:
            failures.append(exc)
        try:
            self.actuator.close()
        except BaseException as exc:
            failures.append(exc)
        else:
            self._owned_controller_released = neutral_written
        if failures:
            primary = failures[0]
            for secondary in failures[1:]:
                # Diagnostic formatting is best-effort, never a replacement
                # for the original neutral/observer/cleanup failure.
                with suppress(BaseException):
                    primary.add_note(
                        "additional shutdown failure: " + type(secondary).__name__
                        + ": " + str(secondary)
                    )
            raise primary
