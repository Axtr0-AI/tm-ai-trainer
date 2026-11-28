"""Guarded Windows collection loop for an asynchronous pure-SAC learner.

The validated Trackmania environment remains the sole owner of telemetry, reward, lifecycle,
reset, action limiting, foreground checks, and controller neutralization.  This loop never
creates replay or performs an optimizer update.  It durably emits only transitions generated
by the current stochastic SAC actor and carries exact global counters to the WSL learner.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    CollectorWatermark,
    TransitionRecord,
)
from tmrl_speedrun.environment import (
    EnvironmentStep,
    RecoverableLatchedWatchdogTimeout,
    ResetResult,
)
from tmrl_speedrun.metrics import MetricsWriter
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.training import (
    LiveTrainingEnvironment,
    _exception_chain,
    _finish_time_ms,
    _live_identity_change_reason,
    _reset_audit,
    _unsafe_live_boundary_reason,
    replay_action_for_transition,
)
from tmrl_speedrun.types import Action
from tmrl_speedrun.windows_session_safety import TransientForegroundWindowError


class CollectorPolicySample(Protocol):
    @property
    def action(self) -> tuple[float, float, float]: ...

    @property
    def applied_actor(self) -> ActorSnapshotMetadata: ...

    @property
    def sample_index(self) -> int: ...

    @property
    def sample_monotonic_ns(self) -> int: ...

    @property
    def rng_fsync_latency_ms(self) -> float: ...


class DistributedCollectorPolicy(Protocol):
    def sample(
        self, observation: Sequence[float] | NDArray[np.floating[Any]]
    ) -> CollectorPolicySample: ...


class DistributedTransitionTransport(Protocol):
    def start(self) -> None: ...

    def wait_until_ready(self, timeout_s: float) -> bool: ...

    def ensure_healthy(self) -> None: ...

    def wait_until_below_soft_limit(
        self, timeout_s: float, safety_poll: Any | None = None
    ) -> bool: ...

    def enqueue(self, transition: TransitionRecord) -> Any: ...

    def metrics(self) -> Any: ...

    def stop(self, *, reason: str, timeout_s: float) -> None: ...


def _enqueue_diagnostics_snapshot(value: Any, *, depth: int = 0) -> Any:
    """Copy bounded JSON-only timing metadata; never retain a live mutable envelope."""

    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict) and depth < 8 and len(value) <= 512:
        if not all(isinstance(key, str) for key in value):
            raise TypeError("enqueue diagnostics contain a non-string key")
        return {key: _enqueue_diagnostics_snapshot(item, depth=depth + 1)
                for key, item in value.items()}
    raise TypeError("enqueue diagnostics are not bounded finite JSON metadata")


def _enqueue_diagnostics_for_history(result: Any, transition_id: int) -> dict[str, Any] | None:
    """Optional additive evidence must not change legacy/fake transport behavior."""

    diagnostics = getattr(result, "diagnostics", None)
    if not isinstance(diagnostics, dict):
        return None
    if (
        type(diagnostics.get("schema_version")) is not int
        or diagnostics.get("schema_version") != 1
        or diagnostics.get("clock") != "perf_counter_ns"
        or diagnostics.get("operation") != "background_enqueue"
        or type(diagnostics.get("transition_id")) is not int
        or diagnostics.get("transition_id") != transition_id
        or diagnostics.get("completed") is not True
        or not isinstance(diagnostics.get("timing_ms"), dict)
    ):
        return None
    started = diagnostics.get("started_perf_counter_ns")
    finished = diagnostics.get("finished_perf_counter_ns")
    if type(started) is not int or type(finished) is not int or not 0 < started <= finished:
        return None
    try:
        snapshot = _enqueue_diagnostics_snapshot(diagnostics)
    except TypeError:
        return None
    assert isinstance(snapshot, dict)
    return snapshot


@dataclass(frozen=True, slots=True)
class DistributedCollectorStart:
    environment_steps: int
    training_updates: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None
    chain_anchor_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "environment_steps",
            "training_updates",
            "episodes_started",
            "episodes_completed",
            "automatic_resets",
            "finishes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"collector start {name} must be a non-negative integer")
        if self.episodes_completed > self.episodes_started:
            raise ValueError("collector start completed episodes exceed starts")
        if self.finishes > self.episodes_completed:
            raise ValueError("collector start finishes exceed completed episodes")
        if not math.isfinite(self.best_progress_m) or self.best_progress_m < 0:
            raise ValueError("collector start best progress is invalid")
        if self.best_finish_time_ms is not None and self.best_finish_time_ms <= 0:
            raise ValueError("collector start best finish time is invalid")
        if len(self.chain_anchor_sha256) != 64 or any(
            character not in "0123456789abcdefABCDEF" for character in self.chain_anchor_sha256
        ):
            raise ValueError("collector start chain anchor must be SHA-256")


@dataclass(frozen=True, slots=True)
class DistributedCollectionSummary:
    starting_environment_steps: int
    run_environment_steps: int
    environment_steps: int
    learner_training_updates_at_start: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None
    attempted_environment_steps: int
    stopped_reason: str
    interrupted: bool
    elapsed_s: float
    run_dir: str
    first_transition_id: int | None
    last_transition_id: int | None
    last_transition_sha256: str
    last_actor_revision: int
    last_actor_source_training_updates: int
    transport: dict[str, Any]
    environment_closed_monotonic_ns: int


def _as_metrics(value: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        raw = dataclasses.asdict(value)
    elif isinstance(value, dict):
        raw = dict(value)
    else:
        raise RuntimeError("distributed transport metrics must be a dataclass or mapping")
    return raw


def _environment_ensure_safe(environment: LiveTrainingEnvironment) -> None:
    ensure = getattr(environment, "ensure_safe", None)
    if ensure is None or not callable(ensure):
        raise RuntimeError("live distributed environment has no foreground safety check")
    ensure()


def _environment_neutral(environment: LiveTrainingEnvironment) -> None:
    neutral = getattr(environment, "neutral", None)
    if neutral is None or not callable(neutral):
        raise RuntimeError("live distributed environment has no explicit neutral boundary")
    neutral()


def _environment_rebaseline_same_race(
    environment: LiveTrainingEnvironment,
    *,
    timeout_s: float,
    source: str,
    reason_code: str,
    clear_watchdog_timeout: bool,
) -> ResetResult:
    rebaseline = getattr(environment, "rebaseline_same_race", None)
    if rebaseline is None or not callable(rebaseline):
        raise RuntimeError("live distributed environment has no same-race rebaseline boundary")
    result = rebaseline(
        timeout_s=timeout_s,
        source=source,
        reason_code=reason_code,
        clear_watchdog_timeout=clear_watchdog_timeout,
    )
    if not isinstance(result, ResetResult):
        raise RuntimeError("same-race rebaseline returned an invalid result")
    return result


def _same_race_rebaseline_audit(environment: LiveTrainingEnvironment) -> dict[str, Any]:
    """Only the concrete recovery may supply authoritative same-race frame evidence."""

    audit: dict[str, Any] = {"evidence": [], "trace": []}
    getter = getattr(environment, "same_race_rebaseline_audit", None)
    current = getter() if callable(getter) else None
    if isinstance(current, dict):
        audit.update({
            "evidence": list(current.get("evidence", ())),
            "trace": list(current.get("trace", ())),
            "same_race_rebaseline": current,
        })
    for name in ("reset_status", "watchdog_status"):
        status = getattr(environment, name, None)
        if callable(status):
            audit[name] = status()
    return audit


def _sample_diagnostics(sample: CollectorPolicySample | None) -> dict[str, Any] | None:
    if sample is None:
        return None
    return {
        "action": list(sample.action),
        "applied_actor": sample.applied_actor.to_payload(),
        "sample_index": sample.sample_index,
        "sample_monotonic_ns": sample.sample_monotonic_ns,
        "rng_fsync_ms": sample.rng_fsync_latency_ms,
        **_rng_sample_metadata(sample),
        "timing_ms": dict(getattr(sample, "timing_ms", {})),
    }


def _rng_sample_metadata(sample: CollectorPolicySample) -> dict[str, Any]:
    reservation = getattr(sample, "rng_reservation", None)
    if reservation is None:
        return {}
    return {
        "rng_persistence_mode": "reserved_rng_v1",
        "rng_fsync_scope": "control_thread_only_not_background_durability_cost",
        "rng_reservation_index": reservation.index,
        "rng_reservation_block_sha256": reservation.block_sha256,
    }


def _action_attempt_diagnostics(
    *,
    sample: CollectorPolicySample | None,
    phase: str,
    attempt_started_ns: int,
    phase_started_ns: int,
    phase_timings: dict[str, float],
    preceding_housekeeping: dict[str, Any],
) -> dict[str, Any]:
    observed_ns = time.perf_counter_ns()
    return {
        "schema_version": 1,
        "clock": "perf_counter_ns",
        "attempt_started_perf_counter_ns": attempt_started_ns,
        "observed_perf_counter_ns": observed_ns,
        "phase": phase,
        "phase_completed": False,
        "timing_ms": {
            **phase_timings,
            f"{phase}_ms": (observed_ns - phase_started_ns) / 1_000_000.0,
            "attempt_total_ms": (observed_ns - attempt_started_ns) / 1_000_000.0,
        },
        "preceding_housekeeping": dict(preceding_housekeeping),
        "rejected_sample": _sample_diagnostics(sample),
    }


def _environment_step_metrics(
    *,
    result: EnvironmentStep,
    requested: Action,
    sample: CollectorPolicySample,
    transition: TransitionRecord,
    episode: int,
    episode_step: int,
    episode_reward: float,
    episode_components: dict[str, float],
    rolling_episode_reward: float | None,
    best_progress_m: float,
    finishes: int,
    episodes_completed: int,
    transport_metrics: dict[str, Any],
    replay_action_semantics: str,
    submission_result: Any = None,
) -> dict[str, Any]:
    return {
        "environment_step": transition.transition_id,
        "episode": episode,
        "episode_step": episode_step,
        "episode_reward": episode_reward,
        "episode_reward_components": episode_components,
        "rolling_episode_reward_100": rolling_episode_reward,
        "requested_action": {
            "steering": requested.steering,
            "throttle": requested.throttle,
            "brake": requested.brake,
        },
        "replay_action": {
            "steering": transition.replay_action[0],
            "throttle": transition.replay_action[1],
            "brake": transition.replay_action[2],
        },
        "replay_action_semantics": replay_action_semantics,
        "executed_action": {
            "steering": result.executed_action.steering,
            "throttle": result.executed_action.throttle,
            "brake": result.executed_action.brake,
        },
        "rich_input": {
            "input_steer": result.frame.input_steer,
            "input_gas": result.frame.input_gas,
            "input_brake": result.frame.input_brake,
        },
        "dt_s": result.info.get("dt_s"),
        "position": {
            "x": result.frame.position[0],
            "y": result.frame.position[1],
            "z": result.frame.position[2],
        },
        "speed_mps": result.frame.speed_mps,
        "respawns": result.frame.respawns,
        "is_in_offzone": result.frame.is_in_offzone,
        "projection": {
            "segment_index": result.projection.segment_index,
            "segment_fraction": result.projection.segment_fraction,
            "delta_m": result.projection.delta_m,
            "lateral_distance_m": result.projection.lateral_distance_m,
            "signed_lateral_m": result.projection.signed_lateral_m,
            "vertical_offset_m": result.projection.vertical_offset_m,
            "off_track": result.projection.off_track,
            "jump_rejected": result.projection.jump_rejected,
            "checkpoint": result.projection.checkpoint,
        },
        "step_reward": result.reward,
        "step_reward_components": result.reward_components,
        "reward_suppressed": bool(result.info.get("reward_suppressed", False)),
        "progress_m": result.projection.arc_length_m,
        "max_progress_m": result.projection.max_arc_length_m,
        "best_progress_m": best_progress_m,
        "checkpoint_count": result.frame.checkpoint_count,
        "race_time_ms": result.frame.race_time_ms,
        "finished": result.frame.finished,
        "finishes": finishes,
        "finish_rate": finishes / episodes_completed if episodes_completed else 0.0,
        "terminated": result.terminated,
        "truncated": result.truncated,
        "reason": result.reason,
        "needs_reset": result.info.get("needs_reset"),
        "transition_accepted": True,
        # Environment acceptance is distinct from WAL/learner durability. Preserve
        # that historical field, and make the new volatile receipt explicit. The
        # worker might already have fsynced by logging time; no receipt is proof of it.
        **({
            "transition_submitted": True,
            "transition_durability_state": "volatile_submitted",
            "transition_submission": {
                "state": "volatile_submitted",
                "durable_ack_received": False,
                "enqueued_monotonic_ns": submission_result.enqueued_monotonic_ns,
            },
        } if getattr(submission_result, "durability_state", None) == "volatile_submitted" else {}),
        "automatic_restart_allowed": result.terminated or result.truncated,
        "safety_abort_reason": None,
        "sequence": result.frame.sequence,
        "session_id": result.frame.session_id,
        "map_uid_fingerprint": result.frame.map_uid_fingerprint,
        "race_phase": result.frame.race_phase.name.lower(),
        "missed_deadlines": int(result.info.get("missed_deadlines", 0)),
        "reset_status": result.info.get("reset_status"),
        "watchdog_status": result.info.get("watchdog_status"),
        "policy": {
            "actor_revision": sample.applied_actor.actor_revision,
            "source_training_updates": sample.applied_actor.source_training_updates,
            "source_transition_id": sample.applied_actor.source_transition_id,
            "sample_index": sample.sample_index,
            "sampled_monotonic_ns": sample.sample_monotonic_ns,
            "rng_fsync_ms": sample.rng_fsync_latency_ms,
            **_rng_sample_metadata(sample),
            **({"timing_ms": dict(sample_timings)}
               if (sample_timings := getattr(sample, "timing_ms", {})) else {}),
        },
        "transition": {
            "transition_id": transition.transition_id,
            "previous_sha256": transition.previous_transition_sha256,
            "content_sha256": transition.content_sha256,
        },
        "transport": transport_metrics,
        # This is the update watermark of the actor used for the action, not a claim that the
        # Windows process performed optimizer work.
        "training_updates": sample.applied_actor.source_training_updates,
        "replay_size": None,
        "distributed_collection": True,
    }


def run_live_distributed_collection(
    *,
    environment: LiveTrainingEnvironment,
    policy: DistributedCollectorPolicy,
    transport: DistributedTransitionTransport,
    start: DistributedCollectorStart,
    max_environment_steps: int | None,
    max_episodes: int | None,
    reset_timeout_s: float,
    metrics_writer: MetricsWriter,
    collector_session_id: str,
    replay_action_semantics: str = "legacy_path_v1",
    initial_baseline: ResetResult | None = None,
    backpressure_timeout_s: float = 5.0,
    stop_requested: Callable[[], bool] | None = None,
    transport_already_started: bool = False,
    shutdown_timeout_s: float | None = None,
    on_environment_closed: Callable[[int], None] | None = None,
    on_initial_reset: Callable[[LiveTrainingEnvironment, ResetResult], None] | None = None,
) -> DistributedCollectionSummary:
    """Collect real transitions while the authenticated WSL learner updates.

    ``max_environment_steps=None`` is the explicit unbounded mode.  It has no episode or
    transition-count terminal condition and therefore ends only through an operator stop or
    a fatal/safety path.
    """

    if max_environment_steps is not None and max_environment_steps <= 0:
        raise ValueError("max_environment_steps must be positive when provided")
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided")
    if max_environment_steps is None and max_episodes is not None:
        raise ValueError("unbounded collection cannot have an episode limit")
    if max_environment_steps is None and stop_requested is None:
        raise ValueError("unbounded collection requires an operator stop callback")
    if reset_timeout_s <= 0 or backpressure_timeout_s <= 0:
        raise ValueError("reset and backpressure timeouts must be positive")
    if shutdown_timeout_s is not None and (
        not math.isfinite(shutdown_timeout_s) or shutdown_timeout_s <= 0
    ):
        raise ValueError("shutdown timeout must be finite and positive")
    if not collector_session_id:
        raise ValueError("collector_session_id is required")
    if replay_action_semantics not in {"legacy_path_v1", "requested_command_v2"}:
        raise ValueError(f"unsupported replay action semantics: {replay_action_semantics}")

    writer = metrics_writer
    environment_steps = start.environment_steps
    starting_environment_steps = environment_steps
    episodes_started = start.episodes_started
    episodes_completed = start.episodes_completed
    starting_episodes_completed = episodes_completed
    automatic_resets = start.automatic_resets
    finishes = start.finishes
    best_progress_m = start.best_progress_m
    best_finish_time_ms = start.best_finish_time_ms
    previous_transition_sha256 = start.chain_anchor_sha256.lower()
    accepted_steps = 0
    attempted_steps = 0
    first_transition_id: int | None = None
    last_transition_id: int | None = None
    last_actor_revision = 0
    last_actor_source_updates = start.training_updates
    stopped_reason: str | None = None
    interrupted = False
    failure: BaseException | None = None
    started_at = time.perf_counter()
    environment_closed = False
    environment_closed_monotonic_ns = 0
    transport_stopped = False
    failure_reset_audit: dict[str, Any] | None = None
    preceding_housekeeping: dict[str, Any] = {}

    try:
        if not transport_already_started:
            transport.start()
        if not transport.wait_until_ready(reset_timeout_s):
            raise TimeoutError("distributed collector did not receive a validated actor")
        transport.ensure_healthy()
        environment.start()
        baseline = (
            initial_baseline
            if initial_baseline is not None
            else environment.reset(perform_restart=False, timeout_s=reset_timeout_s)
        )
        writer.log(
            "run_start",
            step=environment_steps,
            metrics={
                "training_source": "continued_pure_rl_policy",
                "distributed_collection": True,
                "effective_actor_device": "cpu",
                "effective_learner_device": "cuda:0_rocm",
                "starting_environment_steps": starting_environment_steps,
                "starting_training_updates": start.training_updates,
                "collection_mode": (
                    "unbounded" if max_environment_steps is None else "bounded"
                ),
                "run_environment_step_budget": max_environment_steps,
                "max_episodes": max_episodes,
                "first_transition_id": environment_steps + 1,
                "chain_anchor_sha256": previous_transition_sha256,
                "manual_or_demonstration_data": False,
                "replay_action_semantics": replay_action_semantics,
                "collector_persistence_mode": getattr(
                    transport, "persistence_mode", "synchronous_v1",
                ),
                "metrics_background_persistence": writer.background,
            },
        )
        writer.log(
            "baseline",
            step=environment_steps,
            metrics={
                "status": "observed",
                "sequence": baseline.frame.sequence,
                "session_id": baseline.frame.session_id,
                "map_uid_fingerprint": baseline.frame.map_uid_fingerprint,
                "race_phase": baseline.frame.race_phase.name.lower(),
                "race_time_ms": baseline.frame.race_time_ms,
                "start_time_ms": baseline.frame.start_time_ms,
                "checkpoint_count": baseline.frame.checkpoint_count,
                "respawns": baseline.frame.respawns,
            },
        )
        writer.log(
            "reset",
            step=environment_steps,
            metrics={
                "episode": episodes_started + 1,
                "kind": "distributed_continue_initial",
                "status": "requested",
                "trigger_reason": "run_start",
            },
        )
        automatic_resets += 1
        reset = environment.reset(
            perform_restart=True,
            timeout_s=reset_timeout_s,
            restart_intent="distributed_start",
        )
        identity_change = _live_identity_change_reason(
            reset.frame,
            expected_session_id=baseline.frame.session_id,
            expected_map_uid_fingerprint=baseline.frame.map_uid_fingerprint,
        )
        if identity_change is not None:
            raise RuntimeError(
                "initial distributed restart changed live identity: " + identity_change
            )
        episodes_started += 1
        observation = reset.observation
        expected_session_id = reset.frame.session_id
        expected_map_uid_fingerprint = reset.frame.map_uid_fingerprint
        best_progress_m = max(best_progress_m, reset.projection.arc_length_m)
        writer.log(
            "reset",
            step=environment_steps,
            metrics={
                "episode": episodes_started,
                "kind": "distributed_continue_initial",
                "status": "confirmed",
                "sequence": reset.frame.sequence,
                "race_time_ms": reset.frame.race_time_ms,
                "start_time_ms": reset.frame.start_time_ms,
                "progress_m": reset.projection.arc_length_m,
                "trigger_reason": "run_start",
                "temporal_state_restored": False,
                "fresh_race_required_for_resume": True,
                **_reset_audit(environment),
            },
        )
        if on_initial_reset is not None:
            # This is the EXISTING owned/verified run_start restart, not an
            # additional reset. An opt-in current-identity gate must complete
            # before the first policy sample or authenticated transition.
            on_initial_reset(environment, reset)

        episode_reward = 0.0
        episode_steps = 0
        episode_max_progress = reset.projection.arc_length_m
        episode_components = {name: 0.0 for name in REWARD_COMPONENTS}
        episode_started_at = time.perf_counter()
        recent_episode_rewards: deque[float] = deque(maxlen=100)

        def accept_operator_stop() -> bool:
            nonlocal stopped_reason
            if stop_requested is None or not stop_requested():
                return False
            # Stop only at a collector decision boundary and neutralize before any metrics,
            # network drain, or learner checkpoint work.  This preserves the same
            # controller-first shutdown invariant as every other exit path.
            _environment_neutral(environment)
            stopped_reason = "operator_graceful_stop"
            writer.log(
                "stop_request",
                step=environment_steps,
                metrics={
                    "status": "accepted",
                    "reason": stopped_reason,
                    "run_environment_steps": accepted_steps,
                },
            )
            return True

        while max_environment_steps is None or accepted_steps < max_environment_steps:
            attempt_started_ns = time.perf_counter_ns()
            if accept_operator_stop():
                break
            transport.ensure_healthy()

            # The soft queue limit is a pause boundary, not a fatal deadline.
            # The background collector already reconnects/retries its durable spool.
            # Latched-control mode normally keeps the prior action held between decisions,
            # so any actual transport pause must explicitly neutralize before waiting. Once
            # transport recovers, restart the race because Trackmania may have advanced while
            # no RL transition was recorded.
            transport_metrics_before_wait = transport.metrics()
            backpressure_pause = bool(
                getattr(transport_metrics_before_wait, "soft_backpressure", False)
            )
            backpressure_pause_started_at = (
                time.perf_counter() if backpressure_pause else 0.0
            )
            if backpressure_pause:
                _environment_neutral(environment)

            while not transport.wait_until_below_soft_limit(
                backpressure_timeout_s,
                safety_poll=lambda: _environment_ensure_safe(environment),
            ):
                if not backpressure_pause:
                    _environment_neutral(environment)
                backpressure_pause = True
                if backpressure_pause_started_at <= 0.0:
                    backpressure_pause_started_at = time.perf_counter()
                if accept_operator_stop():
                    break
                transport.ensure_healthy()

            if stopped_reason == "operator_graceful_stop":
                break

            if backpressure_pause:
                pause_duration_s = max(
                    0.0,
                    time.perf_counter() - backpressure_pause_started_at,
                )

                _environment_ensure_safe(environment)

                writer.log(
                    "rebaseline",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started + 1,
                        "kind": "same_race_transport_rebaseline",
                        "status": "requested",
                        "trigger_reason": "soft_backpressure_pause",
                        "pause_duration_s": pause_duration_s,
                        "project_restart_sent": False,
                        "transport": _as_metrics(transport.metrics()),
                    },
                )

                reset = _environment_rebaseline_same_race(
                    environment,
                    timeout_s=reset_timeout_s,
                    source="transport_backpressure",
                    reason_code="soft_backpressure_pause",
                    clear_watchdog_timeout=False,
                )

                reset_identity_change = _live_identity_change_reason(
                    reset.frame,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if reset_identity_change is not None:
                    stopped_reason = f"unsafe_boundary:{reset_identity_change}"
                    raise RuntimeError(
                        "transport same-race rebaseline changed live identity: "
                        + reset_identity_change
                    )

                episodes_started += 1
                observation = reset.observation
                episode_reward = 0.0
                episode_steps = 0
                episode_max_progress = reset.projection.arc_length_m
                episode_components = {
                    name: 0.0 for name in episode_components
                }
                episode_started_at = time.perf_counter()

                writer.log(
                    "rebaseline",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started,
                        "kind": "same_race_transport_rebaseline",
                        "status": "confirmed",
                        "sequence": reset.frame.sequence,
                        "race_time_ms": reset.frame.race_time_ms,
                        "start_time_ms": reset.frame.start_time_ms,
                        "progress_m": reset.projection.arc_length_m,
                        "trigger_reason": "soft_backpressure_pause",
                        "pause_duration_s": pause_duration_s,
                        "project_restart_sent": False,
                        "transport": _as_metrics(transport.metrics()),
                        **_same_race_rebaseline_audit(environment),
                    },
                )

            sample: CollectorPolicySample | None = None
            attempt_phase = "foreground_check"
            phase_started_ns = time.perf_counter_ns()
            phase_timings = {
                "pre_action_housekeeping_ms": (
                    phase_started_ns - attempt_started_ns
                ) / 1_000_000.0,
            }
            try:
                _environment_ensure_safe(environment)
                now_ns = time.perf_counter_ns()
                phase_timings["foreground_check_ms"] = (now_ns - phase_started_ns) / 1_000_000.0
                capacity_check = getattr(transport, "ensure_submission_capacity", None)
                if capacity_check is not None:
                    capacity_check()
                attempt_phase = "policy_sample"
                phase_started_ns = now_ns
                sample = policy.sample(observation)
                now_ns = time.perf_counter_ns()
                phase_timings["policy_sample_ms"] = (now_ns - phase_started_ns) / 1_000_000.0
                attempt_phase = "environment_step"
                phase_started_ns = now_ns
                requested = Action(*sample.action)
                result = environment.step(requested)
                housekeeping_started_ns = time.perf_counter_ns()
            except TransientForegroundWindowError as exc:
                # A single NULL foreground HWND is not enough evidence to kill an unattended
                # run.  The actuator has already neutralized.  Observe the desktop/window for
                # several seconds, then require the exact same telemetry generation and race
                # before resuming; no transition exists for this ambiguous interval.
                writer.log(
                    "foreground_ambiguity",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started + 1,
                        "status": "neutralized_observing",
                        "transition_accepted": False,
                        "project_restart_sent": False,
                        "action_attempt": _action_attempt_diagnostics(
                            sample=sample, phase=attempt_phase,
                            attempt_started_ns=attempt_started_ns,
                            phase_started_ns=phase_started_ns,
                            phase_timings=phase_timings,
                            preceding_housekeeping=preceding_housekeeping,
                        ),
                        "initial_snapshot": dataclasses.asdict(exc.snapshot),
                    },
                )
                recover = getattr(environment, "recover_foreground_ambiguity", None)
                if not callable(recover):
                    raise RuntimeError(
                        "environment cannot perform bounded foreground recovery"
                    ) from exc
                evidence = recover(exc, observation_s=3.0)
                reset = _environment_rebaseline_same_race(
                    environment,
                    timeout_s=reset_timeout_s,
                    source="foreground_watchdog",
                    reason_code="transient_null_foreground",
                    clear_watchdog_timeout=False,
                )
                reset_identity_change = _live_identity_change_reason(
                    reset.frame,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if reset_identity_change is not None:
                    stopped_reason = f"unsafe_boundary:{reset_identity_change}"
                    raise RuntimeError(
                        "foreground recovery changed live identity: "
                        + reset_identity_change
                    ) from exc
                episodes_started += 1
                observation = reset.observation
                episode_reward = 0.0
                episode_steps = 0
                episode_max_progress = reset.projection.arc_length_m
                episode_components = {name: 0.0 for name in episode_components}
                episode_started_at = time.perf_counter()
                writer.log(
                    "foreground_ambiguity",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started,
                        "status": "same_race_foreground_recovered",
                        "sequence": reset.frame.sequence,
                        "race_time_ms": reset.frame.race_time_ms,
                        "start_time_ms": reset.frame.start_time_ms,
                        "progress_m": reset.projection.arc_length_m,
                        "transition_accepted": False,
                        "project_restart_sent": False,
                        "evidence": evidence,
                        **_same_race_rebaseline_audit(environment),
                    },
                )
                continue
            except RecoverableLatchedWatchdogTimeout as exc:
                # The deadman already neutralized the controller. End the unobserved replay
                # segment and resume from fresh telemetry in the same physical race. A brief
                # scheduling delay must never press Delete on an otherwise healthy lap.
                details = {
                    "timeout_s": exc.timeout_s,
                    "observed_s": exc.observed_s,
                }
                writer.log(
                    "rebaseline",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started + 1,
                        "kind": "same_race_control_rebaseline",
                        "status": "requested",
                        "trigger_reason": "latched_action_refresh_timeout",
                        "timeout_s": details.get("timeout_s", exc.timeout_s),
                        "observed_s": details.get("observed_s", exc.observed_s),
                        "transition_accepted": False,
                        "project_restart_sent": False,
                        "action_attempt": _action_attempt_diagnostics(
                            sample=sample, phase=attempt_phase,
                            attempt_started_ns=attempt_started_ns,
                            phase_started_ns=phase_started_ns,
                            phase_timings=phase_timings,
                            preceding_housekeeping=preceding_housekeeping,
                        ),
                    },
                )
                reset = _environment_rebaseline_same_race(
                    environment,
                    timeout_s=reset_timeout_s,
                    source="control_watchdog",
                    reason_code="latched_action_refresh_timeout",
                    clear_watchdog_timeout=True,
                )
                reset_identity_change = _live_identity_change_reason(
                    reset.frame,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if reset_identity_change is not None:
                    stopped_reason = f"unsafe_boundary:{reset_identity_change}"
                    raise RuntimeError(
                        "watchdog same-race rebaseline changed live identity: "
                        + reset_identity_change
                    ) from exc
                episodes_started += 1
                observation = reset.observation
                episode_reward = 0.0
                episode_steps = 0
                episode_max_progress = reset.projection.arc_length_m
                episode_components = {name: 0.0 for name in episode_components}
                episode_started_at = time.perf_counter()
                writer.log(
                    "rebaseline",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started,
                        "kind": "same_race_control_rebaseline",
                        "status": "confirmed",
                        "sequence": reset.frame.sequence,
                        "race_time_ms": reset.frame.race_time_ms,
                        "start_time_ms": reset.frame.start_time_ms,
                        "progress_m": reset.projection.arc_length_m,
                        "trigger_reason": "latched_action_refresh_timeout",
                        "timeout_s": details.get("timeout_s", exc.timeout_s),
                        "observed_s": details.get("observed_s", exc.observed_s),
                        "project_restart_sent": False,
                        **_same_race_rebaseline_audit(environment),
                    },
                )
                continue
            attempted_steps += 1
            boundary = result.terminated or result.truncated
            unsafe_reason = _unsafe_live_boundary_reason(
                result,
                expected_session_id=expected_session_id,
                expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            )
            if unsafe_reason is not None:
                stopped_reason = f"unsafe_boundary:{unsafe_reason}"
                writer.log(
                    "safety_abort",
                    step=environment_steps,
                    metrics={
                        "reason": unsafe_reason,
                        "reported_reason": result.reason,
                        "terminated": result.terminated,
                        "truncated": result.truncated,
                        "needs_reset": result.info.get("needs_reset"),
                        "transition_accepted": False,
                        "automatic_restart_requested": False,
                        "sequence": result.frame.sequence,
                        "session_id": result.frame.session_id,
                        "expected_session_id": expected_session_id,
                        "map_uid_fingerprint": result.frame.map_uid_fingerprint,
                        "expected_map_uid_fingerprint": expected_map_uid_fingerprint,
                    },
                )
                break

            episode_steps += 1
            episode_reward += result.reward
            episode_max_progress = max(episode_max_progress, result.projection.max_arc_length_m)
            best_progress_m = max(best_progress_m, result.projection.max_arc_length_m)
            for name, value in result.reward_components.items():
                episode_components[name] += value

            next_completed = episodes_completed + int(boundary)
            next_finishes = finishes + int(boundary and result.reason == "finish")
            next_best_time = best_finish_time_ms
            episode_finish_time_ms: int | None = None
            if boundary and result.reason == "finish":
                episode_finish_time_ms = _finish_time_ms(result.frame)
                if episode_finish_time_ms <= 0:
                    raise RuntimeError(
                        "finish boundary has no positive authenticated episode time"
                    )
                next_best_time = (
                    episode_finish_time_ms
                    if next_best_time is None
                    else min(next_best_time, episode_finish_time_ms)
                )
            transition_id = environment_steps + 1
            replay_action = replay_action_for_transition(
                replay_action_semantics,
                requested=requested,
                legacy_action=result.executed_action,
            )
            watermark = CollectorWatermark(
                environment_steps=transition_id,
                episodes_started=episodes_started,
                episodes_completed=next_completed,
                automatic_resets=automatic_resets,
                finishes=next_finishes,
                best_progress_m=best_progress_m,
                best_finish_time_ms=next_best_time,
            )
            transition = TransitionRecord.create(
                collector_session_id=collector_session_id,
                transition_id=transition_id,
                previous_transition_sha256=previous_transition_sha256,
                policy_revision=sample.applied_actor.actor_revision,
                policy_source_training_updates=(sample.applied_actor.source_training_updates),
                policy_source_transition_id=sample.applied_actor.source_transition_id,
                observation=tuple(float(value) for value in observation),
                # In v2, the action is the policy decision and rate limiting belongs to
                # environment dynamics. Legacy mode preserves prior run identities.
                replay_action=replay_action.as_tuple(),
                reward=result.reward,
                next_observation=tuple(float(value) for value in result.observation),
                terminated=result.terminated,
                truncated=result.truncated,
                terminal_reason=result.reason if boundary else None,
                episode_finish_time_ms=episode_finish_time_ms,
                reward_components=result.reward_components,
                collector=watermark,
                observation_dim=len(observation),
                action_dim=3,
                component_names=tuple(episode_components),
            )
            boundary_reset: ResetResult | None = None
            reached_step_limit = (
                max_environment_steps is not None
                and accepted_steps + 1 >= max_environment_steps
            )
            reached_episode_limit = (
                max_episodes is not None
                and next_completed - starting_episodes_completed >= max_episodes
            )
            if boundary and not reached_step_limit and not reached_episode_limit:
                # Keep the terminal transition staged until the environment has recovered.
                # Durable-spool fsync, learner/network waits, and dashboard/checkpoint work
                # must never delay Finish-results recovery while Trackmania awaits input.
                automatic_resets += 1
                boundary_reset = environment.reset(
                    perform_restart=True,
                    timeout_s=reset_timeout_s,
                    restart_intent=result.reason,
                )
                reset_identity_change = _live_identity_change_reason(
                    boundary_reset.frame,
                    expected_session_id=expected_session_id,
                    expected_map_uid_fingerprint=expected_map_uid_fingerprint,
                )
                if reset_identity_change is not None:
                    stopped_reason = f"unsafe_boundary:{reset_identity_change}"
                    raise RuntimeError(
                        "automatic distributed restart changed live identity: "
                        + reset_identity_change
                    )
            enqueue_started_ns = time.perf_counter_ns()
            enqueue_sampled = getattr(transport, "enqueue_sampled", None)
            enqueue_result = (
                enqueue_sampled(transition, sample) if callable(enqueue_sampled)
                else transport.enqueue(transition)
            )
            enqueue_finished_ns = time.perf_counter_ns()
            accepted_steps += 1
            environment_steps = transition_id
            observation = result.observation
            previous_transition_sha256 = transition.content_sha256
            episodes_completed = next_completed
            finishes = next_finishes
            best_finish_time_ms = next_best_time
            first_transition_id = (
                transition_id if first_transition_id is None else first_transition_id
            )
            last_transition_id = transition_id
            last_actor_revision = sample.applied_actor.actor_revision
            last_actor_source_updates = sample.applied_actor.source_training_updates
            transport.ensure_healthy()
            rolling_reward = (
                sum(recent_episode_rewards) / len(recent_episode_rewards)
                if recent_episode_rewards
                else None
            )
            history_started_ns = time.perf_counter_ns()
            writer.log_history(
                "environment_step",
                step=environment_steps,
                metrics=_environment_step_metrics(
                    result=result,
                    requested=requested,
                    sample=sample,
                    transition=transition,
                    episode=episodes_started,
                    episode_step=episode_steps,
                    episode_reward=episode_reward,
                    episode_components=dict(episode_components),
                    rolling_episode_reward=rolling_reward,
                    best_progress_m=best_progress_m,
                    finishes=finishes,
                    episodes_completed=episodes_completed,
                    transport_metrics=_as_metrics(transport.metrics()),
                    replay_action_semantics=replay_action_semantics,
                    submission_result=enqueue_result,
                ),
            )
            history_finished_ns = time.perf_counter_ns()
            preceding_housekeeping = {
                "clock": "perf_counter_ns",
                "transition_id": transition_id,
                "terminal_boundary": boundary,
                "started_perf_counter_ns": housekeeping_started_ns,
                "finished_perf_counter_ns": history_finished_ns,
                "timing_ms": {
                    "transition_bookkeeping_ms": (
                        enqueue_started_ns - housekeeping_started_ns
                    ) / 1_000_000.0,
                    "spool_enqueue_ms": (
                        enqueue_finished_ns - enqueue_started_ns
                    ) / 1_000_000.0,
                    "post_enqueue_bookkeeping_ms": (
                        history_started_ns - enqueue_finished_ns
                    ) / 1_000_000.0,
                    "metrics_history_ms": (
                        history_finished_ns - history_started_ns
                    ) / 1_000_000.0,
                    "total_ms": (
                        history_finished_ns - housekeeping_started_ns
                    ) / 1_000_000.0,
                },
            }
            enqueue_diagnostics = _enqueue_diagnostics_for_history(enqueue_result, transition_id)
            if enqueue_diagnostics is not None:
                preceding_housekeeping["enqueue_diagnostics"] = enqueue_diagnostics

            if not boundary:
                continue
            recent_episode_rewards.append(episode_reward)
            writer.log(
                "episode",
                step=environment_steps,
                metrics={
                    "episode": episodes_completed,
                    "steps": episode_steps,
                    "duration_s": time.perf_counter() - episode_started_at,
                    "reward": episode_reward,
                    "rolling_episode_reward_100": (
                        sum(recent_episode_rewards) / len(recent_episode_rewards)
                    ),
                    "reward_components": episode_components,
                    "end_progress_m": result.projection.arc_length_m,
                    "max_progress_m": episode_max_progress,
                    "best_progress_m": best_progress_m,
                    "checkpoint_count": result.frame.checkpoint_count,
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "reason": result.reason,
                    "finish_time_ms": episode_finish_time_ms,
                    "finish_rate": finishes / episodes_completed,
                    "distributed_collection": True,
                },
            )
            if (
                max_environment_steps is not None
                and accepted_steps >= max_environment_steps
            ):
                stopped_reason = "max_environment_steps"
                break
            if (
                max_episodes is not None
                and episodes_completed - starting_episodes_completed >= max_episodes
            ):
                stopped_reason = "max_episodes"
                break

            writer.log(
                "reset",
                step=environment_steps,
                metrics={
                    "episode": episodes_started + 1,
                    "kind": "automatic",
                    "status": "requested",
                    "trigger_reason": result.reason,
                    "recovery_completed_before_blocking_io": True,
                },
            )
            if boundary_reset is None:
                raise RuntimeError("terminal lifecycle recovery was not completed before logging")
            reset = boundary_reset
            episodes_started += 1
            observation = reset.observation
            episode_reward = 0.0
            episode_steps = 0
            episode_max_progress = reset.projection.arc_length_m
            episode_components = {name: 0.0 for name in episode_components}
            episode_started_at = time.perf_counter()
            writer.log(
                "reset",
                step=environment_steps,
                metrics={
                    "episode": episodes_started,
                    "kind": "automatic",
                    "status": "confirmed",
                    "sequence": reset.frame.sequence,
                    "race_time_ms": reset.frame.race_time_ms,
                    "start_time_ms": reset.frame.start_time_ms,
                    "progress_m": reset.projection.arc_length_m,
                    "trigger_reason": result.reason,
                    **_reset_audit(environment),
                },
            )

        if stopped_reason is None:
            if max_environment_steps is None:
                raise RuntimeError("unbounded collection exited without a terminal reason")
            stopped_reason = "max_environment_steps"
    except KeyboardInterrupt:
        interrupted = True
        stopped_reason = "keyboard_interrupt"
    except BaseException as exc:
        failure = exc
        failure_reset_audit = _reset_audit(environment, include_attempts=True)
        if stopped_reason is None:
            stopped_reason = f"error:{type(exc).__name__}"
    finally:
        # This is deliberately first. Network flushes, GPU checkpoints, and metrics I/O may
        # take arbitrarily long and must never leave an action latched in Trackmania.
        try:
            environment.close()
            environment_closed = True
        except BaseException as exc:
            if failure is None:
                failure = exc
                stopped_reason = "environment_close_error"
        environment_closed_monotonic_ns = time.monotonic_ns()
        # A failed prospective observation must remain a failed close/run. But if the
        # owned controller was actually neutralized AND its backend released, permit
        # the same post-release persistence budget so diagnostics cannot discard learning.
        # This is resource-release evidence, NOT an accepted-rich-input neutral proof.
        owned_controller_released = environment_closed
        if not owned_controller_released:
            with suppress(BaseException):
                owned_controller_released = (
                    getattr(environment, "owned_controller_released", False) is True
                )
        if environment_closed and on_environment_closed is not None:
            # Observe the released game controls BEFORE potentially long custody,
            # transport and checkpoint drains. This callback must never actuate.
            # A failed proof fails the run, but cannot skip the remaining cleanup.
            try:
                on_environment_closed(environment_closed_monotonic_ns)
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    stopped_reason = "post_close_observation_error"
        # Full custody verification and the final learner checkpoint may outlast
        # a race reset. Allow a separate drain budget only after controls have
        # been released; live reset/backpressure/watchdog deadlines stay unchanged.
        transport_stop_timeout_s = (
            shutdown_timeout_s
            if owned_controller_released and shutdown_timeout_s is not None
            else max(reset_timeout_s, backpressure_timeout_s, 5.0)
        )
        if failure is not None:
            # Failure diagnostics can fsync and atomically replace ``latest.json``. Emit them
            # only after the live environment has released its controller, while preserving
            # the primary exception if observability itself also fails.
            with suppress(BaseException):
                writer.log(
                    "run_failure",
                    step=environment_steps,
                    metrics={
                        "failure_type": type(failure).__name__,
                        "failure_message": str(failure),
                        "failure_chain": _exception_chain(failure),
                        "reset_audit": failure_reset_audit,
                    },
                )
        try:
            transport.stop(
                reason=stopped_reason or "collector_shutdown",
                timeout_s=transport_stop_timeout_s,
            )
            transport_stopped = True
        except BaseException as exc:
            if failure is None:
                failure = exc
                stopped_reason = "transport_stop_error"
        try:
            final_transport = _as_metrics(transport.metrics())
            writer.log(
                "run_end",
                step=environment_steps,
                metrics={
                    "stopped_reason": stopped_reason,
                    "interrupted": interrupted,
                    "environment_closed_before_transport_stop": environment_closed,
                    "owned_controller_released_before_transport_stop": owned_controller_released,
                    "controller_release_is_not_game_neutral_proof": True,
                    "environment_closed_monotonic_ns": environment_closed_monotonic_ns,
                    "transport_stopped": transport_stopped,
                    **(
                        {"transport_stop_timeout_s": transport_stop_timeout_s}
                        if shutdown_timeout_s is not None else {}
                    ),
                    "starting_environment_steps": starting_environment_steps,
                    "run_environment_steps": accepted_steps,
                    "environment_steps": environment_steps,
                    "attempted_environment_steps": attempted_steps,
                    "episodes_started": episodes_started,
                    "episodes_completed": episodes_completed,
                    "automatic_resets": automatic_resets,
                    "finishes": finishes,
                    "best_progress_m": best_progress_m,
                    "best_finish_time_ms": best_finish_time_ms,
                    "last_transition_id": last_transition_id,
                    "last_transition_sha256": previous_transition_sha256,
                    "last_actor_revision": last_actor_revision,
                    "last_actor_source_training_updates": last_actor_source_updates,
                    "transport": final_transport,
                    "manual_or_demonstration_data": False,
                    "failure_type": None if failure is None else type(failure).__name__,
                    "failure_message": None if failure is None else str(failure),
                    "failure_chain": (
                        None if failure is None else _exception_chain(failure)
                    ),
                    "failure_reset_audit": failure_reset_audit,
                },
            )
        except BaseException as exc:
            if failure is None:
                failure = exc
                stopped_reason = "metrics_finalize_error"
        finally:
            # Observability failure must not skip sealing/joining the background
            # writer, nor replace the primary control/transport failure.
            try:
                writer.close()
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    stopped_reason = "metrics_close_error"

    if failure is not None:
        raise failure
    assert stopped_reason is not None
    return DistributedCollectionSummary(
        starting_environment_steps=starting_environment_steps,
        run_environment_steps=accepted_steps,
        environment_steps=environment_steps,
        learner_training_updates_at_start=start.training_updates,
        episodes_started=episodes_started,
        episodes_completed=episodes_completed,
        automatic_resets=automatic_resets,
        finishes=finishes,
        best_progress_m=best_progress_m,
        best_finish_time_ms=best_finish_time_ms,
        attempted_environment_steps=attempted_steps,
        stopped_reason=stopped_reason,
        interrupted=interrupted,
        elapsed_s=time.perf_counter() - started_at,
        run_dir=str(writer.run_dir.resolve()),
        first_transition_id=first_transition_id,
        last_transition_id=last_transition_id,
        last_transition_sha256=previous_transition_sha256,
        last_actor_revision=last_actor_revision,
        last_actor_source_training_updates=last_actor_source_updates,
        transport=_as_metrics(transport.metrics()),
        environment_closed_monotonic_ns=environment_closed_monotonic_ns,
    )
