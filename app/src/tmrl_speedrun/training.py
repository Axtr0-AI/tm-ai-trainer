"""Pure-RL training loops for deterministic mocks and guarded local live research."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics
from tmrl_speedrun.checkpoint import CheckpointManager
from tmrl_speedrun.config import ProjectConfig, config_summary
from tmrl_speedrun.environment import (
    EnvironmentStep,
    MockResearchEnvironment,
    ResetResult,
)
from tmrl_speedrun.metrics import MetricsWriter
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame


@dataclass(frozen=True, slots=True)
class TrainingSummary:
    environment_steps: int
    training_updates: int
    episodes: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None
    replay_size: int
    replay_allocated_bytes: int
    elapsed_s: float
    last_losses: dict[str, float] | None
    actor_parameter_change_l1: float


class LiveTrainingEnvironment(Protocol):
    """The deliberately small automatic-reset surface consumed by the live runner."""

    @property
    def observation_dim(self) -> int: ...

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


TransitionHook = Callable[[int, EnvironmentStep], None]
UpdateHook = Callable[[int, SACMetrics], None]


def replay_action_for_transition(
    action_semantics: str,
    *,
    requested: Action,
    legacy_action: Action,
) -> Action:
    """Select the action whose consequences a critic is trained to predict.

    ``requested_command_v2`` treats steering/pedal limiting as part of the
    environment dynamics.  That keeps the Bellman action equal to the actor output;
    the previously executed actuator state is already represented in observations.
    ``legacy_path_v1`` deliberately delegates to each runner's historical choice so
    existing checkpoint/config identities continue with byte-for-byte semantics.
    """

    if action_semantics == "requested_command_v2":
        return requested
    if action_semantics == "legacy_path_v1":
        return legacy_action
    raise ValueError(f"unsupported replay action semantics: {action_semantics}")


SAFE_AUTOMATIC_RESTART_REASONS = frozenset(
    {"finish", "respawn", "episode_timeout", "stuck", "sustained_backward"}
)


def _boundary_restart_is_safe(result: EnvironmentStep) -> bool:
    """Accept only lifecycle shapes emitted by the known in-episode terminal detectors."""

    if not (result.terminated or result.truncated):
        return False
    if result.reason == "finish":
        return result.terminated and not result.truncated and result.frame.finished
    if result.info.get("needs_reset") is not True:
        return False
    if result.reason in {"respawn", "stuck", "sustained_backward"}:
        return result.terminated and not result.truncated
    if result.reason == "episode_timeout":
        return result.truncated and not result.terminated
    return False


def _unsafe_live_boundary_reason(
    result: EnvironmentStep,
    *,
    expected_session_id: int,
    expected_map_uid_fingerprint: int,
) -> str | None:
    """Return a fail-closed reason for identity drift or an unapproved lifecycle boundary."""

    identity_change = _live_identity_change_reason(
        result.frame,
        expected_session_id=expected_session_id,
        expected_map_uid_fingerprint=expected_map_uid_fingerprint,
    )
    if identity_change is not None:
        return identity_change
    if not (result.terminated or result.truncated):
        if result.frame.race_phase is not RacePhase.ACTIVE:
            return "unexpected_lifecycle"
        return None
    if _boundary_restart_is_safe(result):
        return None
    if result.reason in SAFE_AUTOMATIC_RESTART_REASONS:
        return f"invalid_{result.reason}_boundary"
    return result.reason or "unknown"


def _live_identity_change_reason(
    frame: TelemetryFrame,
    *,
    expected_session_id: int,
    expected_map_uid_fingerprint: int,
) -> str | None:
    if frame.session_id != expected_session_id:
        return "bridge_session_changed"
    if frame.map_uid_fingerprint != expected_map_uid_fingerprint:
        return "map_changed"
    return None


@dataclass(frozen=True, slots=True)
class LiveTrainingSummary:
    resumed: bool
    starting_environment_steps: int
    run_environment_steps: int
    environment_steps: int
    starting_training_updates: int
    run_training_updates: int
    training_updates: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None
    replay_size: int
    replay_allocated_bytes: int
    elapsed_s: float
    stopped_reason: str
    interrupted: bool
    run_dir: str
    checkpoint_dir: str
    initial_checkpoint: str
    final_checkpoint: str
    last_losses: dict[str, float] | None
    actor_parameter_change_l1: float
    actor_parameter_change_max_abs: float
    actor_parameters_changed: bool
    resume_checkpoint: str | None
    resume_checkpoint_sha256: str | None


@dataclass(frozen=True, slots=True)
class _ResumeState:
    source_path: Path
    source_sha256: str
    payload: dict[str, Any]
    environment_steps: int
    training_updates: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None


def _actor_parameter_change(
    initial: dict[str, Any], final: dict[str, Any]
) -> tuple[float, float]:
    """Return true tensor deltas, not a checksum whose changes can cancel out."""

    if initial.keys() != final.keys():
        raise RuntimeError("actor state schema changed during training")
    l1 = 0.0
    maximum = 0.0
    for name, before in initial.items():
        after = final[name]
        if before.shape != after.shape:
            raise RuntimeError(f"actor tensor shape changed during training: {name}")
        delta = (after - before).abs()
        l1 += float(delta.sum().item())
        if delta.numel() > 0:
            maximum = max(maximum, float(delta.max().item()))
    return l1, maximum


def _metrics_dict(metrics: SACMetrics | None) -> dict[str, float | bool] | None:
    if metrics is None:
        return None
    return {
        key: value if isinstance(value, bool) else float(value)
        for key, value in dataclasses.asdict(metrics).items()
        if value is not None
    }


def _finish_time_ms(frame: TelemetryFrame) -> int:
    """Prefer a positive official EndTime, falling back to the progressed race timer."""

    return frame.end_time_ms if frame.end_time_ms > 0 else frame.race_time_ms


def _exception_chain(exc: BaseException, *, limit: int = 8) -> list[dict[str, str]]:
    """Serialize the bounded causal chain without losing the primary exception."""

    chain: list[dict[str, str]] = []
    current: BaseException | None = exc
    relation = "primary"
    seen: set[int] = set()
    while current is not None and len(chain) < limit and id(current) not in seen:
        seen.add(id(current))
        chain.append(
            {
                "relation": relation,
                "type": type(current).__name__,
                "message": str(current),
            }
        )
        if current.__cause__ is not None:
            current = current.__cause__
            relation = "cause"
        elif current.__context__ is not None and not current.__suppress_context__:
            current = current.__context__
            relation = "context"
        else:
            current = None
    return chain


def _reset_audit(
    environment: LiveTrainingEnvironment, *, include_attempts: bool = False
) -> dict[str, Any]:
    """Capture rich restart evidence when the concrete environment exposes it."""

    audit: dict[str, Any] = {
        "evidence": list(getattr(environment, "last_reset_evidence", ())),
        "trace": list(getattr(environment, "last_reset_trace", ())),
    }
    reset_status = getattr(environment, "reset_status", None)
    if callable(reset_status):
        audit["reset_status"] = reset_status()
    watchdog_status = getattr(environment, "watchdog_status", None)
    if callable(watchdog_status):
        audit["watchdog_status"] = watchdog_status()
    attempts = list(getattr(environment, "last_reset_attempts", ()))
    fallback_attempt = next(
        (
            attempt
            for attempt in attempts
            if isinstance(attempt, dict)
            and attempt.get("request_kind") == "finish_results_improve_fallback"
        ),
        None,
    )
    # Ordinary successful resets retain the compact event shape. A rare physical
    # Finish-results fallback is always durable and self-auditing, including its
    # fixed key and the telemetry gate that authorized it.
    if include_attempts or fallback_attempt is not None:
        audit["attempts"] = attempts
    if fallback_attempt is not None:
        audit["finish_results_fallback"] = {
            "status": fallback_attempt.get("status"),
            "physical_key": fallback_attempt.get("physical_key"),
            "gate": fallback_attempt.get("gate"),
        }
    return audit


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_continuation_config(summary: dict[str, Any]) -> dict[str, Any]:
    """Remove run-label/destination fields that intentionally change across continuations."""

    normalized = json.loads(json.dumps(summary, allow_nan=False))
    if not isinstance(normalized, dict):
        raise ValueError("checkpoint configuration snapshot must be a mapping")
    normalized.pop("source_path", None)
    experiment = normalized.get("experiment")
    if not isinstance(experiment, dict):
        raise ValueError("checkpoint configuration has no experiment section")
    mode = experiment.pop("mode", None)
    if mode not in {"fresh", "continue"}:
        raise ValueError("checkpoint is not from the pure-RL fresh/continue mode family")
    experiment.pop("name", None)
    experiment.pop("run_root", None)
    checkpoint = normalized.get("checkpoint")
    metrics = normalized.get("metrics")
    if not isinstance(checkpoint, dict) or not isinstance(metrics, dict):
        raise ValueError("checkpoint configuration has no output sections")
    checkpoint.pop("root", None)
    metrics.pop("root", None)
    return normalized


def _continuation_identity(
    config: ProjectConfig, *, observation_dim: int
) -> dict[str, Any]:
    centerline_path = Path(config.progress.centerline_path)
    if not centerline_path.is_file():
        raise ValueError(f"continuation identity centerline does not exist: {centerline_path}")
    core = {
        "schema_version": 1,
        "config": _normalized_continuation_config(config_summary(config)),
        "centerline_sha256": _sha256_file(centerline_path),
        "observation_dim": observation_dim,
        "action_dim": 3,
        "learner_schema_version": 2 if config.algorithm.name == "hybrid_crossq_v1" else 1,
        "replay_schema_version": 2,
        "normalization": "fixed_config_v1",
    }
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**core, "sha256": hashlib.sha256(encoded.encode("utf-8")).hexdigest()}


def _checkpoint_counter(counters: dict[str, Any], name: str) -> int:
    value = counters.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"checkpoint counter {name} must be a non-negative integer")
    return value


def _load_resume_state(
    checkpoint: str | Path,
    *,
    expected_identity: dict[str, Any],
) -> _ResumeState:
    source = Path(checkpoint).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"continuation checkpoint does not exist: {source}")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load a continuation checkpoint") from exc
    try:
        payload = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"could not load continuation checkpoint {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("continuation checkpoint payload must be a mapping")
    if payload.get("schema_version") != 2:
        raise ValueError(
            "checkpoint schema is not resumable v2; legacy v1 checkpoints contain only "
            "replay metadata and cannot be migrated exactly"
        )
    if payload.get("training_source") not in {
        "fresh_random_sac_policy",
        "continued_pure_rl_policy",
    }:
        raise ValueError("checkpoint training source is not pure SAC reinforcement learning")
    if payload.get("effective_device") != "cpu":
        raise ValueError("CPU live continuation requires a CPU learner checkpoint")
    identity = payload.get("continuation_identity")
    if identity != expected_identity:
        raise ValueError("continuation checkpoint exact config/map/schema identity mismatch")
    checkpoint_config = payload.get("config")
    if not isinstance(checkpoint_config, dict):
        raise ValueError("continuation checkpoint has no configuration snapshot")
    if _normalized_continuation_config(checkpoint_config) != identity.get("config"):
        raise ValueError("continuation checkpoint configuration identity is internally invalid")
    if payload.get("normalization") != {
        "schema_version": 1,
        "kind": "fixed_config",
        "learned_state": None,
    }:
        raise ValueError("continuation checkpoint normalization state is incompatible")
    environment_state = payload.get("environment_state")
    if not isinstance(environment_state, dict) or environment_state.get("resumable") is not False:
        raise ValueError("continuation checkpoint environment-boundary metadata is invalid")

    counters = payload.get("counters")
    achievements = payload.get("achievements")
    if not isinstance(counters, dict) or not isinstance(achievements, dict):
        raise ValueError("continuation checkpoint counters or achievements are missing")
    environment_steps = _checkpoint_counter(counters, "environment_steps")
    training_updates = _checkpoint_counter(counters, "training_updates")
    episodes_started = _checkpoint_counter(counters, "episodes_started")
    episodes_completed = _checkpoint_counter(counters, "episodes_completed")
    automatic_resets = _checkpoint_counter(counters, "automatic_resets")
    finishes = _checkpoint_counter(counters, "finishes")
    if episodes_completed > episodes_started or finishes > episodes_completed:
        raise ValueError("continuation checkpoint episode counters are inconsistent")
    try:
        best_progress_m = float(achievements["best_progress_m"])
        raw_best_time = achievements["best_finish_time_ms"]
        best_finish_time_ms = None if raw_best_time is None else int(raw_best_time)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("continuation checkpoint achievements are invalid") from exc
    if not math.isfinite(best_progress_m) or best_progress_m < 0:
        raise ValueError("continuation checkpoint best progress is invalid")
    if best_finish_time_ms is not None and best_finish_time_ms <= 0:
        raise ValueError("continuation checkpoint best finish time is invalid")
    learner_state = payload.get("learner")
    replay_state = payload.get("replay")
    if not isinstance(learner_state, dict) or not isinstance(replay_state, dict):
        raise ValueError("continuation checkpoint learner or replay state is missing")
    if learner_state.get("updates") != training_updates:
        raise ValueError("learner update count does not match checkpoint counters")
    return _ResumeState(
        source_path=source,
        source_sha256=_sha256_file(source),
        payload=payload,
        environment_steps=environment_steps,
        training_updates=training_updates,
        episodes_started=episodes_started,
        episodes_completed=episodes_completed,
        automatic_resets=automatic_resets,
        finishes=finishes,
        best_progress_m=best_progress_m,
        best_finish_time_ms=best_finish_time_ms,
    )


def _checkpoint_payload(
    *,
    kind: str,
    config: ProjectConfig,
    learner: SACLearner,
    replay: ReplayBuffer,
    environment_steps: int,
    training_updates: int,
    episodes_started: int,
    episodes_completed: int,
    automatic_resets: int,
    stopped_reason: str | None,
    interrupted: bool,
    parameter_change_l1: float,
    parameter_change_max_abs: float,
    finishes: int,
    best_progress_m: float,
    best_finish_time_ms: int | None,
    training_source: str,
    continuation_identity: dict[str, Any],
    lineage: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "kind": kind,
        "training_source": training_source,
        "effective_device": "cpu",
        "config": config_summary(config),
        "continuation_identity": continuation_identity,
        "lineage": lineage,
        "learner": learner.state_dict(),
        "replay": replay.state_dict(include_data=config.replay.save_on_checkpoint),
        "normalization": {
            "schema_version": 1,
            "kind": "fixed_config",
            "learned_state": None,
        },
        # Live temporal state is intentionally never resumed.  A telemetry-confirmed restart
        # resets observation history, reward/progress/episode state, and the action limiter.
        "environment_state": {
            "resumable": False,
            "resume_boundary": "telemetry_confirmed_fresh_race",
            "discarded_state": [
                "observation_history",
                "previous_action",
                "reward_accumulator",
                "progress_tracker",
                "episode_timer",
                "action_limiter",
            ],
        },
        "counters": {
            "environment_steps": environment_steps,
            "training_updates": training_updates,
            "episodes_started": episodes_started,
            "episodes_completed": episodes_completed,
            "automatic_resets": automatic_resets,
            "finishes": finishes,
        },
        "achievements": {
            "best_progress_m": best_progress_m,
            "best_finish_time_ms": best_finish_time_ms,
        },
        "status": {
            "stopped_reason": stopped_reason,
            "interrupted": interrupted,
        },
        "parameter_change": {
            "l1": parameter_change_l1,
            "max_abs": parameter_change_max_abs,
            "changed": parameter_change_l1 > 0.0,
        },
    }


def run_mock_training(
    config: ProjectConfig,
    *,
    steps: int,
    warmup_steps: int | None = None,
    batch_size: int | None = None,
    replay_capacity: int | None = None,
) -> TrainingSummary:
    """Run end-to-end pure RL against the deterministic diagnostic game.

    This proves data flow and optimization, not Trackmania driving ability. From the first
    action onward, control comes from the randomly initialized stochastic policy; there are no
    demonstrations or scripted warm-up actions.
    """

    if config.observation.geometry_preview != "disabled":
        raise ValueError(
            "geometry-preview training requires an authenticated distributed migration; "
            "the local mock trainer does not admit the new split-prefix layout"
        )
    if steps <= 0:
        raise ValueError("steps must be positive")
    environment = MockResearchEnvironment(config)
    warmup = config.algorithm.warmup_steps if warmup_steps is None else warmup_steps
    batch = config.replay.batch_size if batch_size is None else batch_size
    capacity = config.replay.capacity if replay_capacity is None else replay_capacity
    if capacity < batch:
        raise ValueError("replay capacity must be >= batch size")
    replay = ReplayBuffer(
        capacity,
        environment.observation_dim,
        storage_dtype=config.replay.storage_dtype,
        seed=config.experiment.seed,
    )
    temperature_options: dict[str, Any] = {}
    if config.temperature_control is not None:
        temperature_options["temperature_control"] = config.temperature_control
    learner = SACLearner(
        environment.observation_dim,
        config.algorithm,
        seed=config.experiment.seed,
        policy_guard=config.policy_guard,
        **temperature_options,
    )
    initial_actor = learner.actor_state_cpu()
    reset = environment.reset()
    observation = reset.observation
    episodes = 1
    finishes = 0
    best_progress = reset.projection.arc_length_m
    best_time: int | None = None
    updates = 0
    last_metrics: SACMetrics | None = None
    started = time.perf_counter()

    for environment_step in range(1, steps + 1):
        action_values = learner.act(observation, deterministic=False)
        requested = Action(*(float(x) for x in action_values))
        result = environment.step(requested)
        replay_action = replay_action_for_transition(
            config.replay.action_semantics,
            requested=requested,
            legacy_action=result.executed_action,
        )
        replay.add(
            observation,
            replay_action.as_tuple(),
            result.reward,
            result.observation,
            result.terminated,
            result.truncated,
            result.reward_components,
        )
        observation = result.observation
        best_progress = max(best_progress, result.projection.max_arc_length_m)
        if result.reason == "finish":
            finishes += 1
            time_ms = _finish_time_ms(result.frame)
            if time_ms > 0:
                best_time = time_ms if best_time is None else min(best_time, time_ms)

        desired_updates = max(
            0,
            int((environment_step - warmup) * config.algorithm.updates_per_env_step),
        )
        while replay.size >= batch and updates < desired_updates:
            last_metrics = learner.update(replay.sample(batch))
            updates += 1

        if result.terminated or result.truncated:
            reset = environment.reset()
            observation = reset.observation
            episodes += 1

    elapsed = time.perf_counter() - started
    actor_change_l1, _ = _actor_parameter_change(
        initial_actor, learner.actor_state_cpu()
    )
    return TrainingSummary(
        environment_steps=steps,
        training_updates=updates,
        episodes=episodes,
        finishes=finishes,
        best_progress_m=best_progress,
        best_finish_time_ms=best_time,
        replay_size=replay.size,
        replay_allocated_bytes=replay.allocated_bytes,
        elapsed_s=elapsed,
        last_losses=(
            {key: float(value) for key, value in dataclasses.asdict(last_metrics).items()}
            if last_metrics is not None
            else None
        ),
        actor_parameter_change_l1=actor_change_l1,
    )


def run_live_sac_training(
    config: ProjectConfig,
    environment: LiveTrainingEnvironment,
    *,
    max_environment_steps: int,
    max_episodes: int | None = None,
    reset_timeout_s: float = 10.0,
    metrics_writer: MetricsWriter | None = None,
    checkpoint_manager: CheckpointManager | None = None,
    resume_checkpoint: str | Path | None = None,
    on_transition: TransitionHook | None = None,
    on_update: UpdateHook | None = None,
) -> LiveTrainingSummary:
    """Run bounded fresh or exact-state continued CPU SAC through a guarded environment.

    Continuation restores only learner/replay/counters.  It always discards process-bound
    environment history and confirms a new race before the restored policy can issue an action.
    The caller remains responsible for foreground/local-only actuator safety.
    """

    if config.observation.geometry_preview != "disabled":
        raise ValueError(
            "geometry-preview training requires an authenticated distributed migration; "
            "the local synchronous trainer does not admit the new split-prefix layout"
        )
    if config.experiment.mode not in {"fresh", "continue"}:
        raise ValueError("live-train requires experiment.mode='fresh' or 'continue'")
    if config.experiment.mode == "fresh" and resume_checkpoint is not None:
        raise ValueError("fresh live training must not load a continuation checkpoint")
    if config.experiment.mode == "continue" and resume_checkpoint is None:
        raise ValueError("continue live training requires an explicit resume checkpoint")
    if config.experiment.mode == "continue" and not config.replay.save_on_checkpoint:
        raise ValueError("continue live training requires replay.save_on_checkpoint=true")
    if max_environment_steps <= 0:
        raise ValueError("max_environment_steps must be positive")
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive when provided")
    if reset_timeout_s <= 0:
        raise ValueError("reset_timeout_s must be positive")

    effective_config = dataclasses.replace(
        config,
        algorithm=dataclasses.replace(config.algorithm, device="cpu"),
    )
    writer = metrics_writer
    checkpoints = checkpoint_manager
    learner: SACLearner | None = None
    replay: ReplayBuffer | None = None
    initial_actor: dict[str, Any] | None = None
    initial_checkpoint_path: Path | None = None
    final_checkpoint_path: Path | None = None
    continuation_identity: dict[str, Any] | None = None
    resume_state: _ResumeState | None = None
    lineage: dict[str, Any] | None = None
    training_source = "fresh_random_sac_policy"
    environment_steps = 0
    training_updates = 0
    episodes_started = 0
    episodes_completed = 0
    automatic_resets = 0
    finishes = 0
    best_progress_m = 0.0
    best_finish_time_ms: int | None = None
    starting_environment_steps = 0
    starting_training_updates = 0
    starting_episodes_completed = 0
    target_environment_steps = max_environment_steps
    last_metrics: SACMetrics | None = None
    interrupted = False
    stopped_reason: str | None = None
    failure: BaseException | None = None
    started = time.perf_counter()

    try:
        continuation_identity = _continuation_identity(
            effective_config, observation_dim=environment.observation_dim
        )
        temperature_options: dict[str, Any] = {}
        if effective_config.temperature_control is not None:
            temperature_options["temperature_control"] = effective_config.temperature_control
        learner = SACLearner(
            environment.observation_dim,
            effective_config.algorithm,
            seed=effective_config.experiment.seed,
            policy_guard=effective_config.policy_guard,
            **temperature_options,
        )
        replay = ReplayBuffer(
            effective_config.replay.capacity,
            environment.observation_dim,
            storage_dtype=effective_config.replay.storage_dtype,
            seed=effective_config.experiment.seed,
        )
        if resume_checkpoint is not None:
            resume_state = _load_resume_state(
                resume_checkpoint, expected_identity=continuation_identity
            )
            learner.load_state_dict(resume_state.payload["learner"])
            replay.load_state_dict(resume_state.payload["replay"])
            environment_steps = resume_state.environment_steps
            training_updates = resume_state.training_updates
            episodes_started = resume_state.episodes_started
            episodes_completed = resume_state.episodes_completed
            automatic_resets = resume_state.automatic_resets
            finishes = resume_state.finishes
            best_progress_m = resume_state.best_progress_m
            best_finish_time_ms = resume_state.best_finish_time_ms
            training_source = "continued_pure_rl_policy"
            parent_lineage = resume_state.payload.get("lineage")
            parent_generation = (
                int(parent_lineage.get("generation", 0))
                if isinstance(parent_lineage, dict)
                else 0
            )
            parent_config = resume_state.payload["config"]
            lineage = {
                "generation": parent_generation + 1,
                "root_checkpoint_sha256": (
                    parent_lineage.get("root_checkpoint_sha256")
                    if isinstance(parent_lineage, dict)
                    and parent_lineage.get("root_checkpoint_sha256")
                    else resume_state.source_sha256
                ),
                "parent_checkpoint": str(resume_state.source_path),
                "parent_checkpoint_sha256": resume_state.source_sha256,
                "parent_kind": resume_state.payload.get("kind"),
                "parent_training_source": resume_state.payload.get("training_source"),
                "parent_experiment_name": parent_config["experiment"]["name"],
                "parent_config_source_path": parent_config.get("source_path"),
                "parent_counters": dict(resume_state.payload["counters"]),
            }
        starting_environment_steps = environment_steps
        starting_training_updates = training_updates
        starting_episodes_completed = episodes_completed
        target_environment_steps = starting_environment_steps + max_environment_steps
        initial_actor = learner.actor_state_cpu()
        if writer is None:
            writer = MetricsWriter.create(effective_config)
        if checkpoints is None:
            checkpoints = CheckpointManager.for_torch(
                Path(effective_config.checkpoint.root) / writer.run_dir.name
            )
        if resume_state is not None:
            checkpoints.seed_champion_thresholds(
                best_progress_m=best_progress_m,
                best_time_ms=best_finish_time_ms,
            )

        initial_payload = _checkpoint_payload(
            kind="continue_initial" if resume_state is not None else "initial",
            config=effective_config,
            learner=learner,
            replay=replay,
            environment_steps=environment_steps,
            training_updates=training_updates,
            episodes_started=episodes_started,
            episodes_completed=episodes_completed,
            automatic_resets=automatic_resets,
            stopped_reason=None,
            interrupted=False,
            parameter_change_l1=0.0,
            parameter_change_max_abs=0.0,
            finishes=finishes,
            best_progress_m=best_progress_m,
            best_finish_time_ms=best_finish_time_ms,
            training_source=training_source,
            continuation_identity=continuation_identity,
            lineage=lineage,
        )
        initial_checkpoint_path = checkpoints.save_initial(
            initial_payload,
            environment_steps=environment_steps,
            training_updates=training_updates,
        )
        writer.log(
            "run_start",
            step=environment_steps,
            metrics={
                "training_source": training_source,
                "resumed": resume_state is not None,
                "resume_checkpoint": (
                    str(resume_state.source_path) if resume_state is not None else None
                ),
                "resume_checkpoint_sha256": (
                    resume_state.source_sha256 if resume_state is not None else None
                ),
                "effective_device": "cpu",
                "run_environment_step_budget": max_environment_steps,
                "starting_environment_steps": starting_environment_steps,
                "target_environment_steps": target_environment_steps,
                "starting_training_updates": starting_training_updates,
                "max_episodes": max_episodes,
                "observation_dim": environment.observation_dim,
                "initial_checkpoint": str(initial_checkpoint_path.resolve()),
                "safe_automatic_restart_reasons": sorted(
                    SAFE_AUTOMATIC_RESTART_REASONS
                ),
            },
        )

        environment.start()
        # Prime the rich telemetry pump without issuing controller input.  The concrete live
        # reset implementation needs a valid baseline before it can request and confirm a new
        # race incarnation; policy sampling remains below the confirmed restart.
        baseline = environment.reset(perform_restart=False, timeout_s=reset_timeout_s)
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
                "kind": "continue_initial" if resume_state is not None else "initial",
                "status": "requested",
                "trigger_reason": "run_start",
            },
        )
        automatic_resets += 1
        reset = environment.reset(
            perform_restart=True,
            timeout_s=reset_timeout_s,
            restart_intent="training_start",
        )
        initial_identity_change = _live_identity_change_reason(
            reset.frame,
            expected_session_id=baseline.frame.session_id,
            expected_map_uid_fingerprint=baseline.frame.map_uid_fingerprint,
        )
        if initial_identity_change is not None:
            raise RuntimeError(
                "initial telemetry-confirmed restart changed live identity: "
                f"{initial_identity_change}"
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
                "kind": "continue_initial" if resume_state is not None else "initial",
                "status": "confirmed",
                "sequence": reset.frame.sequence,
                "race_time_ms": reset.frame.race_time_ms,
                "start_time_ms": reset.frame.start_time_ms,
                "progress_m": reset.projection.arc_length_m,
                "trigger_reason": "run_start",
                "temporal_state_restored": False,
                "fresh_race_required_for_resume": resume_state is not None,
                **_reset_audit(environment),
            },
        )

        episode_reward = 0.0
        episode_steps = 0
        episode_max_progress = reset.projection.arc_length_m
        episode_components = {name: 0.0 for name in replay.component_names}
        episode_started_at = time.perf_counter()
        recent_episode_rewards: deque[float] = deque(maxlen=100)
        next_status_at = time.monotonic()

        while environment_steps < target_environment_steps:
            action_values = learner.act(observation, deterministic=False)
            requested = Action(*(float(value) for value in action_values))
            result = environment.step(requested)
            environment_steps += 1
            episode_steps += 1
            is_episode_boundary = result.terminated or result.truncated
            unsafe_boundary_reason = _unsafe_live_boundary_reason(
                result,
                expected_session_id=expected_session_id,
                expected_map_uid_fingerprint=expected_map_uid_fingerprint,
            )
            transition_accepted = unsafe_boundary_reason is None
            boundary_reset: ResetResult | None = None
            reset_identity_change: str | None = None

            if transition_accepted:
                episode_reward += result.reward
                episode_max_progress = max(
                    episode_max_progress, result.projection.max_arc_length_m
                )
                best_progress_m = max(
                    best_progress_m, result.projection.max_arc_length_m
                )
                for name, value in result.reward_components.items():
                    episode_components[name] += value

                reaches_environment_limit = environment_steps >= target_environment_steps
                reaches_episode_limit = (
                    max_episodes is not None
                    and is_episode_boundary
                    and episodes_completed + 1 - starting_episodes_completed >= max_episodes
                )
                if (
                    is_episode_boundary
                    and not reaches_environment_limit
                    and not reaches_episode_limit
                ):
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
                # Keep the terminal transition staged in memory until the controller is
                # neutral and the next-race lifecycle has completed.  A slow replay write,
                # callback, optimizer step, or checkpoint must never delay Finish-results
                # recovery while Trackmania is waiting for Improve Time.
                replay_action = replay_action_for_transition(
                    effective_config.replay.action_semantics,
                    requested=requested,
                    legacy_action=requested,
                )
                replay.add(
                    observation,
                    replay_action.as_tuple(),
                    result.reward,
                    result.observation,
                    result.terminated,
                    result.truncated,
                    result.reward_components,
                )
                observation = result.observation
                if on_transition is not None:
                    on_transition(environment_steps, result)
                desired_updates = max(
                    0,
                    int(
                        (environment_steps - effective_config.algorithm.warmup_steps)
                        * effective_config.algorithm.updates_per_env_step
                    ),
                )
                while (
                    replay.size >= effective_config.replay.batch_size
                    and training_updates < desired_updates
                ):
                    last_metrics = learner.update(
                        replay.sample(effective_config.replay.batch_size)
                    )
                    training_updates += 1
                    if on_update is not None:
                        on_update(training_updates, last_metrics)
                    writer.log(
                        "optimizer_update",
                        step=environment_steps,
                        metrics={
                            "training_updates": training_updates,
                            **dataclasses.asdict(last_metrics),
                        },
                    )

            trusted_episode_boundary = is_episode_boundary and transition_accepted
            completed_for_status = episodes_completed + int(trusted_episode_boundary)
            finishes_for_status = finishes + int(
                trusted_episode_boundary and result.reason == "finish"
            )
            rolling_reward = (
                sum(recent_episode_rewards) / len(recent_episode_rewards)
                if recent_episode_rewards
                else None
            )
            writer.log_history(
                "environment_step",
                step=environment_steps,
                metrics={
                    "environment_step": environment_steps,
                    "episode": episodes_started,
                    "episode_step": episode_steps,
                    "episode_reward": episode_reward,
                    "episode_reward_components": episode_components,
                    "rolling_episode_reward_100": rolling_reward,
                    "requested_action": {
                        "steering": requested.steering,
                        "throttle": requested.throttle,
                        "brake": requested.brake,
                    },
                    "replay_action": {
                        "steering": requested.steering,
                        "throttle": requested.throttle,
                        "brake": requested.brake,
                    },
                    "executed_action": {
                        "steering": result.executed_action.steering,
                        "throttle": result.executed_action.throttle,
                        "brake": result.executed_action.brake,
                    },
                    # Preserve the game-observed rich input channels separately from the
                    # requested/executed actuator values.  This makes a live artifact capable
                    # of proving that Trackmania saw the policy action rather than merely that
                    # Python requested it.
                    "rich_input": {
                        "input_steer": result.frame.input_steer,
                        "input_gas": result.frame.input_gas,
                        "input_brake": result.frame.input_brake,
                    },
                    # These are the raw telemetry/projection antecedents needed to audit every
                    # reward component without relying on opaque environment state.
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
                    "finishes": finishes_for_status,
                    "finish_rate": (
                        finishes_for_status / completed_for_status
                        if completed_for_status
                        else 0.0
                    ),
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "reason": result.reason,
                    "needs_reset": result.info.get("needs_reset"),
                    "transition_accepted": transition_accepted,
                    "automatic_restart_allowed": trusted_episode_boundary,
                    "safety_abort_reason": unsafe_boundary_reason,
                    "sequence": result.frame.sequence,
                    "session_id": result.frame.session_id,
                    "map_uid_fingerprint": result.frame.map_uid_fingerprint,
                    "race_phase": result.frame.race_phase.name.lower(),
                    "missed_deadlines": int(result.info.get("missed_deadlines", 0)),
                    "reset_status": result.info.get("reset_status"),
                    "watchdog_status": result.info.get("watchdog_status"),
                    "replay_size": replay.size,
                    "training_updates": training_updates,
                },
            )

            if unsafe_boundary_reason is not None:
                stopped_reason = f"unsafe_boundary:{unsafe_boundary_reason}"
                writer.log(
                    "safety_abort",
                    step=environment_steps,
                    metrics={
                        "reason": unsafe_boundary_reason,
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
                        "expected_map_uid_fingerprint": (
                            expected_map_uid_fingerprint
                        ),
                        "race_phase": result.frame.race_phase.name.lower(),
                        "race_time_ms": result.frame.race_time_ms,
                        "start_time_ms": result.frame.start_time_ms,
                        "safe_automatic_restart_reasons": sorted(
                            SAFE_AUTOMATIC_RESTART_REASONS
                        ),
                    },
                )
                break

            save_every = effective_config.checkpoint.save_every_env_steps
            if (
                save_every > 0
                and effective_config.checkpoint.keep_periodic > 0
                and environment_steps % save_every == 0
                and not is_episode_boundary
            ):
                change_l1, change_max = _actor_parameter_change(
                    initial_actor, learner.actor_state_cpu()
                )
                periodic_payload = _checkpoint_payload(
                    kind="periodic",
                    config=effective_config,
                    learner=learner,
                    replay=replay,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                    episodes_started=episodes_started,
                    episodes_completed=episodes_completed,
                    automatic_resets=automatic_resets,
                    stopped_reason=None,
                    interrupted=False,
                    parameter_change_l1=change_l1,
                    parameter_change_max_abs=change_max,
                    finishes=finishes,
                    best_progress_m=best_progress_m,
                    best_finish_time_ms=best_finish_time_ms,
                    training_source=training_source,
                    continuation_identity=continuation_identity,
                    lineage=lineage,
                )
                checkpoints.save_periodic(
                    periodic_payload,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                    keep=effective_config.checkpoint.keep_periodic,
                )

            status_now = time.monotonic()
            if (
                status_now >= next_status_at
                or is_episode_boundary
                or environment_steps >= target_environment_steps
            ):
                rewards_for_status = list(recent_episode_rewards)
                if is_episode_boundary:
                    rewards_for_status.append(episode_reward)
                rolling_for_status = (
                    sum(rewards_for_status[-100:]) / min(100, len(rewards_for_status))
                    if rewards_for_status
                    else None
                )
                writer.log(
                    "status",
                    step=environment_steps,
                    metrics={
                        "episode": episodes_started,
                        "episode_step": episode_steps,
                        "episode_duration_s": time.perf_counter() - episode_started_at,
                        "episode_reward": episode_reward,
                        "rolling_episode_reward_100": rolling_for_status,
                        "current_action": {
                            "steering": result.executed_action.steering,
                            "throttle": result.executed_action.throttle,
                            "brake": result.executed_action.brake,
                        },
                        "progress_m": result.projection.arc_length_m,
                        "episode_max_progress_m": episode_max_progress,
                        "best_progress_m": best_progress_m,
                        "checkpoint_count": result.frame.checkpoint_count,
                        "finished": result.frame.finished,
                        "finish_rate": (
                            finishes_for_status / completed_for_status
                            if completed_for_status
                            else 0.0
                        ),
                        "replay_size": replay.size,
                        "training_updates": training_updates,
                        "terminal_reason": result.reason if is_episode_boundary else None,
                    },
                )
                next_status_at = status_now + max(
                    0.0, effective_config.metrics.console_interval_s
                )

            if not is_episode_boundary:
                continue

            episodes_completed += 1
            if result.reason == "finish":
                finishes += 1
                finish_time_ms = _finish_time_ms(result.frame)
                if finish_time_ms > 0:
                    best_finish_time_ms = (
                        finish_time_ms
                        if best_finish_time_ms is None
                        else min(best_finish_time_ms, finish_time_ms)
                    )
            recent_episode_rewards.append(episode_reward)
            rolling_episode_reward = sum(recent_episode_rewards) / len(
                recent_episode_rewards
            )
            writer.log(
                "episode",
                step=environment_steps,
                metrics={
                    "episode": episodes_completed,
                    "steps": episode_steps,
                    "duration_s": time.perf_counter() - episode_started_at,
                    "reward": episode_reward,
                    "rolling_episode_reward_100": rolling_episode_reward,
                    "reward_components": episode_components,
                    "end_progress_m": result.projection.arc_length_m,
                    "max_progress_m": episode_max_progress,
                    "best_progress_m": best_progress_m,
                    "checkpoint_count": result.frame.checkpoint_count,
                    "terminated": result.terminated,
                    "truncated": result.truncated,
                    "reason": result.reason,
                    "finish_time_ms": (
                        _finish_time_ms(result.frame)
                        if result.reason == "finish"
                        else None
                    ),
                    "finish_rate": finishes / episodes_completed,
                },
            )

            change_l1, change_max = _actor_parameter_change(
                initial_actor, learner.actor_state_cpu()
            )
            champion_payload = _checkpoint_payload(
                kind="champion",
                config=effective_config,
                learner=learner,
                replay=replay,
                environment_steps=environment_steps,
                training_updates=training_updates,
                episodes_started=episodes_started,
                episodes_completed=episodes_completed,
                automatic_resets=automatic_resets,
                stopped_reason=None,
                interrupted=False,
                parameter_change_l1=change_l1,
                parameter_change_max_abs=change_max,
                finishes=finishes,
                best_progress_m=best_progress_m,
                best_finish_time_ms=best_finish_time_ms,
                training_source=training_source,
                continuation_identity=continuation_identity,
                lineage=lineage,
            )
            if effective_config.checkpoint.protect_best_progress:
                checkpoints.maybe_save_best_progress(
                    champion_payload,
                    progress_m=episode_max_progress,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                )
            if (
                effective_config.checkpoint.protect_best_time
                and result.reason == "finish"
            ):
                finish_time_ms = _finish_time_ms(result.frame)
                if finish_time_ms > 0:
                    checkpoints.maybe_save_best_time(
                        champion_payload,
                        finish_time_ms=finish_time_ms,
                        environment_steps=environment_steps,
                        training_updates=training_updates,
                    )

            # A terminal transition must be checkpointed only after its episode/finish counters
            # and champion thresholds have been committed.  Non-boundary periodic snapshots are
            # saved above so the common action loop remains low latency.
            if (
                save_every > 0
                and effective_config.checkpoint.keep_periodic > 0
                and environment_steps % save_every == 0
            ):
                change_l1, change_max = _actor_parameter_change(
                    initial_actor, learner.actor_state_cpu()
                )
                periodic_payload = _checkpoint_payload(
                    kind="periodic",
                    config=effective_config,
                    learner=learner,
                    replay=replay,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                    episodes_started=episodes_started,
                    episodes_completed=episodes_completed,
                    automatic_resets=automatic_resets,
                    stopped_reason=None,
                    interrupted=False,
                    parameter_change_l1=change_l1,
                    parameter_change_max_abs=change_max,
                    finishes=finishes,
                    best_progress_m=best_progress_m,
                    best_finish_time_ms=best_finish_time_ms,
                    training_source=training_source,
                    continuation_identity=continuation_identity,
                    lineage=lineage,
                )
                checkpoints.save_periodic(
                    periodic_payload,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                    keep=effective_config.checkpoint.keep_periodic,
                )

            if environment_steps >= target_environment_steps:
                stopped_reason = "max_environment_steps"
                break
            if (
                max_episodes is not None
                and episodes_completed - starting_episodes_completed >= max_episodes
            ):
                stopped_reason = "max_episodes"
                break

            next_episode = episodes_started + 1
            writer.log(
                "reset",
                step=environment_steps,
                metrics={
                    "episode": next_episode,
                    "kind": "automatic",
                    "status": "requested",
                    "trigger_reason": result.reason,
                    "recovery_completed_before_blocking_io": True,
                },
            )
            if reset_identity_change is not None:
                if boundary_reset is None:
                    raise RuntimeError(
                        "reset identity changed without a completed boundary reset"
                    )
                stopped_reason = f"unsafe_boundary:{reset_identity_change}"
                writer.log(
                    "safety_abort",
                    step=environment_steps,
                    metrics={
                        "reason": reset_identity_change,
                        "reported_reason": result.reason,
                        "transition_accepted": True,
                        "reset_identity_accepted": False,
                        "automatic_restart_requested": True,
                        "sequence": boundary_reset.frame.sequence,
                        "session_id": boundary_reset.frame.session_id,
                        "expected_session_id": expected_session_id,
                        "map_uid_fingerprint": (
                            boundary_reset.frame.map_uid_fingerprint
                        ),
                        "expected_map_uid_fingerprint": (
                            expected_map_uid_fingerprint
                        ),
                        "race_phase": boundary_reset.frame.race_phase.name.lower(),
                        "race_time_ms": boundary_reset.frame.race_time_ms,
                        "start_time_ms": boundary_reset.frame.start_time_ms,
                    },
                )
                break
            if boundary_reset is None:
                raise RuntimeError("terminal lifecycle recovery was not completed before logging")
            reset = boundary_reset
            episodes_started += 1
            observation = reset.observation
            expected_session_id = reset.frame.session_id
            expected_map_uid_fingerprint = reset.frame.map_uid_fingerprint
            episode_reward = 0.0
            episode_steps = 0
            episode_max_progress = reset.projection.arc_length_m
            episode_components = {name: 0.0 for name in replay.component_names}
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
            stopped_reason = "max_environment_steps"
    except KeyboardInterrupt:
        interrupted = True
        stopped_reason = "keyboard_interrupt"
    except BaseException as exc:
        failure = exc
        stopped_reason = "error"
    finally:
        # This is deliberately first: checkpoint or metrics I/O must never prolong a live action.
        try:
            environment.close()
        except BaseException as exc:
            if failure is None:
                failure = exc
                stopped_reason = "cleanup_error"

        if writer is not None and failure is not None:
            with suppress(BaseException):
                writer.log(
                    "error",
                    step=environment_steps,
                    metrics={
                        "type": type(failure).__name__,
                        "message": str(failure),
                        "exception_chain": _exception_chain(failure),
                        "neutralization_attempted": True,
                        **_reset_audit(environment, include_attempts=True),
                    },
                )

        if (
            learner is not None
            and replay is not None
            and initial_actor is not None
            and checkpoints is not None
            and continuation_identity is not None
        ):
            try:
                change_l1, change_max = _actor_parameter_change(
                    initial_actor, learner.actor_state_cpu()
                )
                final_payload = _checkpoint_payload(
                    kind="final",
                    config=effective_config,
                    learner=learner,
                    replay=replay,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                    episodes_started=episodes_started,
                    episodes_completed=episodes_completed,
                    automatic_resets=automatic_resets,
                    stopped_reason=stopped_reason,
                    interrupted=interrupted,
                    parameter_change_l1=change_l1,
                    parameter_change_max_abs=change_max,
                    finishes=finishes,
                    best_progress_m=best_progress_m,
                    best_finish_time_ms=best_finish_time_ms,
                    training_source=training_source,
                    continuation_identity=continuation_identity,
                    lineage=lineage,
                )
                final_checkpoint_path = checkpoints.save_final(
                    final_payload,
                    environment_steps=environment_steps,
                    training_updates=training_updates,
                )
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    stopped_reason = "final_checkpoint_error"

        if writer is not None:
            try:
                final_change_l1 = 0.0
                final_change_max = 0.0
                if learner is not None and initial_actor is not None:
                    final_change_l1, final_change_max = _actor_parameter_change(
                        initial_actor, learner.actor_state_cpu()
                    )
                writer.log(
                    "run_end",
                    step=environment_steps,
                    metrics={
                        "stopped_reason": stopped_reason,
                        "interrupted": interrupted,
                        "environment_steps": environment_steps,
                        "training_updates": training_updates,
                        "episodes_started": episodes_started,
                        "episodes_completed": episodes_completed,
                        "automatic_resets": automatic_resets,
                        "actor_parameter_change_l1": final_change_l1,
                        "actor_parameter_change_max_abs": final_change_max,
                        "actor_parameters_changed": final_change_l1 > 0.0,
                        "neutralization_attempted": True,
                        "final_checkpoint": (
                            str(final_checkpoint_path.resolve())
                            if final_checkpoint_path is not None
                            else None
                        ),
                    },
                )
            except BaseException as exc:
                if failure is None:
                    failure = exc
                    stopped_reason = "metrics_finalize_error"
            finally:
                try:
                    writer.close()
                except BaseException as exc:
                    if failure is None:
                        failure = exc
                        stopped_reason = "metrics_close_error"

    if failure is not None:
        raise failure
    assert writer is not None
    assert checkpoints is not None
    assert learner is not None
    assert replay is not None
    assert initial_actor is not None
    assert initial_checkpoint_path is not None
    assert final_checkpoint_path is not None
    assert stopped_reason is not None
    actor_change_l1, actor_change_max = _actor_parameter_change(
        initial_actor, learner.actor_state_cpu()
    )
    return LiveTrainingSummary(
        resumed=resume_state is not None,
        starting_environment_steps=starting_environment_steps,
        run_environment_steps=environment_steps - starting_environment_steps,
        environment_steps=environment_steps,
        starting_training_updates=starting_training_updates,
        run_training_updates=training_updates - starting_training_updates,
        training_updates=training_updates,
        episodes_started=episodes_started,
        episodes_completed=episodes_completed,
        automatic_resets=automatic_resets,
        finishes=finishes,
        best_progress_m=best_progress_m,
        best_finish_time_ms=best_finish_time_ms,
        replay_size=replay.size,
        replay_allocated_bytes=replay.allocated_bytes,
        elapsed_s=time.perf_counter() - started,
        stopped_reason=stopped_reason,
        interrupted=interrupted,
        run_dir=str(writer.run_dir.resolve()),
        checkpoint_dir=str(checkpoints.root.resolve()),
        initial_checkpoint=str(initial_checkpoint_path.resolve()),
        final_checkpoint=str(final_checkpoint_path.resolve()),
        last_losses=_metrics_dict(last_metrics),
        actor_parameter_change_l1=actor_change_l1,
        actor_parameter_change_max_abs=actor_change_max,
        actor_parameters_changed=actor_change_l1 > 0.0,
        resume_checkpoint=(
            str(resume_state.source_path) if resume_state is not None else None
        ),
        resume_checkpoint_sha256=(
            resume_state.source_sha256 if resume_state is not None else None
        ),
    )
