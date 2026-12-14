"""Strict TOML configuration loading.

The project intentionally keeps configuration in the standard library so diagnostics can run
before the training stack is installed. Unknown keys are rejected: a misspelled reward weight
must never silently change an experiment.
"""

from __future__ import annotations

import dataclasses
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, cast


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


LEGACY_ALGORITHM_DEFAULTS: dict[str, Any] = {
    "critic_type": "scalar",
    "num_quantiles": 1,
    "num_critics": 2,
    "drop_top_quantiles": 0,
    "quantile_huber_kappa": 1.0,
    "n_step": 1,
    "max_actor_step_kl": None,
    "actor_log_probability_semantics": "legacy_epsilon_v1",
    "hybrid_mode_distribution": "legacy_categorical_v1",
}
DEFAULT_PEDAL_MODES: Literal[4] = 4


def normalized_algorithm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Expand pre-QR learner metadata without changing its historical identity."""

    normalized = dict(config)
    for name, value in LEGACY_ALGORITHM_DEFAULTS.items():
        normalized.setdefault(name, value)
    # Every hybrid/QR-SAC checkpoint created before configurable pedal modes used the
    # original four-way categorical head. Supplying that historical value here lets
    # those checkpoints remain strictly loadable without changing their stored metadata.
    normalized.setdefault("pedal_modes", DEFAULT_PEDAL_MODES)
    if isinstance(normalized.get("hidden_sizes"), list):
        normalized["hidden_sizes"] = tuple(normalized["hidden_sizes"])
    return normalized


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str
    seed: int
    mode: Literal["fresh", "continue", "transfer", "evaluate"]
    run_root: str


@dataclass(frozen=True, slots=True)
class BridgeConfig:
    protocol: Literal["v1", "legacy_tmrl", "mock"]
    host: str
    port: int
    connect_timeout_s: float
    read_timeout_s: float
    reconnect_delay_s: float
    max_staleness_s: float


@dataclass(frozen=True, slots=True)
class ActionConfig:
    frequency_hz: float
    steering_rate_limit_per_s: float
    pedal_rate_limit_per_s: float
    mutually_exclusive_pedals: bool
    pedal_mode: Literal["analog", "binary"]
    pedal_activation_threshold: float
    require_trackmania_foreground: bool
    restart_key: str
    restart_hold_ms: int
    post_restart_wait_s: float
    # Legacy configs/checkpoints omit these fields and retain pulse-neutral-v1 semantics.
    # The latched mode explicitly changes the environment identity.
    control_semantics: Literal[
        "pulse_neutral_v1", "latched_watchdog_v2", "latched_recoverable_watchdog_v3"
    ] = "pulse_neutral_v1"
    hold_watchdog_timeout_s: float = 0.25
    # Explicit lineage boundary: old actors learned a net-pedal actuator, even when
    # the upstream limiter allowed both pedals. Never reinterpret their replay.
    controller_pedal_semantics: Literal[
        "legacy_net_pedals_v1", "independent_pedals_v2"
    ] = "legacy_net_pedals_v1"


@dataclass(frozen=True, slots=True)
class ProgressConfig:
    centerline_path: str
    expected_map_uid_fingerprint: int
    search_window_behind: int
    search_window_ahead: int
    max_forward_jump_m: float
    max_backward_jump_m: float
    max_lateral_distance_m: float
    checkpoint_regression_tolerance: int


@dataclass(frozen=True, slots=True)
class ObservationConfig:
    include_kinematics: bool
    include_orientation: bool
    include_dynamics: bool
    include_progress: bool
    include_race: bool
    include_previous_actions: bool
    lookahead_m: tuple[float, ...]
    history_length: int
    # Omitted historical profiles retain the exact receipt-time observation semantics.
    acceleration_timebase: Literal[
        "received_monotonic_v1", "race_time_v1"
    ] = "received_monotonic_v1"
    # Explicit CURRENT-only append layout, never an extension of historical lookahead_m.
    # v1 binds legacy106 + six120/180m features and split-prefix model execution.
    geometry_preview: Literal[
        "disabled", "zero_control_v1", "geometry_treatment_v1"
    ] = "disabled"
    # What the race inputs say: race_v1 counts over the whole race; lap_v1 says where the
    # car is in its lap, for maps of several laps (``lap_inputs.py``). The race clock is in
    # both, for moving obstacles. Omitted (race_v1) in a config's summary, so older runs
    # keep their identity.
    race_inputs: Literal["race_v1", "lap_v1"] = "race_v1"

    def __post_init__(self) -> None:
        if type(self.race_inputs) is not str or self.race_inputs not in {"race_v1", "lap_v1"}:
            raise ConfigError("observation.race_inputs must be race_v1 or lap_v1")
        if type(self.acceleration_timebase) is not str or self.acceleration_timebase not in {
            "received_monotonic_v1", "race_time_v1"
        }:
            raise ConfigError(
                "observation.acceleration_timebase must be received_monotonic_v1 "
                "or race_time_v1"
            )
        if type(self.geometry_preview) is not str or self.geometry_preview not in {
            "disabled", "zero_control_v1", "geometry_treatment_v1"
        }:
            raise ConfigError("observation.geometry_preview has an unsupported layout/arm version")


@dataclass(frozen=True, slots=True)
class RewardConfig:
    progress_per_m: float
    new_max_progress_per_m: float
    checkpoint: float
    finish: float
    time_per_s: float
    backward_per_m: float
    off_track_per_s: float
    stuck: float
    invalid_reset: float
    control_jerk: float
    max_progress_delta_m: float
    # At the finish, the rest of the line past where the car crossed is paid too, at this
    # share of the progress pay (headless runs; 0: not, as before). Without it a race that
    # finishes is paid up to its crossing point only, so on a wide finish the fastest laps
    # were ranked partly by where they crossed (map 3: 0.144 s; review of 2026-12-04,
    # item 7b). Omitted from a config's summary while 0, so older runs keep their identity.
    finish_rest_of_line: float = 0.0


@dataclass(frozen=True, slots=True)
class EpisodeConfig:
    timeout_s: float
    no_progress_timeout_s: float
    minimum_progress_speed_mps: float
    backward_timeout_s: float
    backward_speed_mps: float
    telemetry_timeout_s: float


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    capacity: int
    batch_size: int
    storage_dtype: Literal["float16", "float32"]
    save_on_checkpoint: bool
    # Legacy collectors historically stored the actuator-limited action while the
    # in-process live path stored the policy request. Keep that mixed behavior for
    # old experiment identities, but let new lineages opt into one coherent action
    # definition: the command selected by the policy before environment dynamics.
    action_semantics: Literal["legacy_path_v1", "requested_command_v2"] = "legacy_path_v1"


@dataclass(frozen=True, slots=True)
class ProtectedReplayConfig:
    capacity: int
    samples_per_batch: int
    # Omitted legacy profiles retain their exact historical ReplayBuffer/FIFO behavior.
    # The two isolated experiment arms opt into one common episode-aware archive.
    retention_policy: Literal[
        "legacy_fifo_success_v1",
        "fifo_success_v1",
        "elite_top_k_success_v1",
    ] = "legacy_fifo_success_v1"
    top_k_episodes: int = 8


@dataclass(frozen=True, slots=True)
class PolicyGuardConfig:
    kind: Literal["reference_kl_v1"]
    actor_freeze_updates: int
    actor_update_interval: int
    kl_coefficient: float
    max_reference_kl: float
    freeze_alpha_with_actor: bool


@dataclass(frozen=True, slots=True)
class TemperatureControlConfig:
    """Explicit fixed-temperature objective; omission retains historical automatic tuning."""

    mode: Literal["fixed_source_v1"]

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode != "fixed_source_v1":
            raise ConfigError("temperature_control.mode must be fixed_source_v1")


@dataclass(frozen=True, slots=True)
class AlgorithmConfig:
    name: Literal["sac", "hybrid_sac", "qrsac", "hybrid_crossq_v1"]
    device: str
    hidden_sizes: tuple[int, ...]
    gamma: float
    tau: float
    actor_lr: float
    critic_lr: float
    entropy_lr: float
    target_entropy: str | float
    warmup_steps: int
    updates_per_env_step: float
    policy_sync_interval_updates: int
    gradient_clip_norm: float
    # Legacy profiles omit these fields and retain their exact scalar, one-step SAC
    # semantics.  The QR-SAC profile spells out the distributional settings explicitly.
    critic_type: Literal["scalar", "quantile"] = "scalar"
    num_quantiles: int = 1
    num_critics: int = 2
    drop_top_quantiles: int = 0
    quantile_huber_kappa: float = 1.0
    n_step: Literal[1, 3, 5, 10] = 1
    max_actor_step_kl: float | None = None
    # Four preserves every existing actor/checkpoint. Three removes the simultaneous
    # gas+brake category while keeping the external (steering, throttle, brake) protocol.
    pedal_modes: Literal[3, 4] = DEFAULT_PEDAL_MODES
    # Version the learning objective without changing actor outputs or old identities.
    # The stable transform retains an entropy gradient even when float32 tanh saturates.
    actor_log_probability_semantics: Literal[
        "legacy_epsilon_v1", "stable_pretanh_v2"
    ] = "legacy_epsilon_v1"
    # Only this explicit opt-in adds an independent joint-pedal residual head. Historical
    # four-mode actors still interpret their existing fourth affine row as the joint mode.
    hybrid_mode_distribution: Literal[
        "legacy_categorical_v1", "joint_residual_v1"
    ] = "legacy_categorical_v1"


@dataclass(frozen=True, slots=True)
class CheckpointConfig:
    root: str
    save_every_env_steps: int
    keep_periodic: int
    save_initial_policy: bool
    protect_best_progress: bool
    protect_best_time: bool
    # Immutable observational snapshots; normal save_every_env_steps cadence is unchanged.
    evaluation_gate_relative_steps: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    root: str
    flush_interval_s: float
    tensorboard: bool
    console_interval_s: float


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    experiment: ExperimentConfig
    bridge: BridgeConfig
    action: ActionConfig
    progress: ProgressConfig
    observation: ObservationConfig
    reward: RewardConfig
    episode: EpisodeConfig
    replay: ReplayConfig
    protected_replay: ProtectedReplayConfig | None
    policy_guard: PolicyGuardConfig | None
    algorithm: AlgorithmConfig
    checkpoint: CheckpointConfig
    metrics: MetricsConfig
    source_path: Path
    temperature_control: TemperatureControlConfig | None = None


T = TypeVar("T")


def _section(data: dict[str, Any], name: str, cls: type[T]) -> T:
    raw = data.get(name)
    if not isinstance(raw, dict):
        raise ConfigError(f"missing or invalid [{name}] section")
    # Section dataclass classes are supplied dynamically to this strict loader.
    fields = tuple(dataclasses.fields(cast(Any, cls)))
    allowed = {field.name for field in fields}
    unknown = sorted(set(raw) - allowed)
    missing = sorted(
        field.name
        for field in fields
        if field.name not in raw
        and field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    )
    if unknown:
        raise ConfigError(f"unknown keys in [{name}]: {', '.join(unknown)}")
    if missing:
        raise ConfigError(f"missing keys in [{name}]: {', '.join(missing)}")

    converted = dict(raw)
    if cls is ObservationConfig:
        converted["lookahead_m"] = tuple(float(x) for x in converted["lookahead_m"])
    elif cls is CheckpointConfig:
        converted["evaluation_gate_relative_steps"] = tuple(
            int(x) for x in converted.get("evaluation_gate_relative_steps", ())
        )
    elif cls is AlgorithmConfig:
        converted["hidden_sizes"] = tuple(int(x) for x in converted["hidden_sizes"])
        if converted.get("name") == "qrsac":
            converted.setdefault("critic_type", "quantile")
            converted.setdefault("num_quantiles", 32)
            converted.setdefault("num_critics", 2)
            converted.setdefault("drop_top_quantiles", 0)
            converted.setdefault("quantile_huber_kappa", 1.0)
            converted.setdefault("n_step", 5)
            converted.setdefault("max_actor_step_kl", 0.02)
    try:
        return cls(**converted)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid [{name}] section: {exc}") from exc


def load_config(path: str | Path) -> ProjectConfig:
    source = Path(path).expanduser().resolve()
    try:
        with source.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"could not load {source}: {exc}") from exc

    expected = {
        "experiment",
        "bridge",
        "action",
        "progress",
        "observation",
        "reward",
        "episode",
        "replay",
        "protected_replay",
        "policy_guard",
        "temperature_control",
        "algorithm",
        "checkpoint",
        "metrics",
    }
    unknown_sections = sorted(set(data) - expected)
    if unknown_sections:
        raise ConfigError(f"unknown config sections: {', '.join(unknown_sections)}")

    config = ProjectConfig(
        experiment=_section(data, "experiment", ExperimentConfig),
        bridge=_section(data, "bridge", BridgeConfig),
        action=_section(data, "action", ActionConfig),
        progress=_section(data, "progress", ProgressConfig),
        observation=_section(data, "observation", ObservationConfig),
        reward=_section(data, "reward", RewardConfig),
        episode=_section(data, "episode", EpisodeConfig),
        replay=_section(data, "replay", ReplayConfig),
        protected_replay=(
            None
            if "protected_replay" not in data
            else _section(data, "protected_replay", ProtectedReplayConfig)
        ),
        policy_guard=(
            None
            if "policy_guard" not in data
            else _section(data, "policy_guard", PolicyGuardConfig)
        ),
        algorithm=_section(data, "algorithm", AlgorithmConfig),
        checkpoint=_section(data, "checkpoint", CheckpointConfig),
        metrics=_section(data, "metrics", MetricsConfig),
        source_path=source,
        temperature_control=(
            None
            if "temperature_control" not in data
            else _section(data, "temperature_control", TemperatureControlConfig)
        ),
    )
    validate_config(config)
    return config


def validate_config(config: ProjectConfig) -> None:
    errors: list[str] = []
    if config.temperature_control is not None:
        if type(config.temperature_control) is not TemperatureControlConfig:
            errors.append("temperature_control must be a TemperatureControlConfig")
        elif config.algorithm.name != "qrsac":
            errors.append("temperature_control requires QR-SAC")
    if not config.experiment.name.strip():
        errors.append("experiment.name must not be empty")
    if not 1 <= config.bridge.port <= 65535:
        errors.append("bridge.port must be in [1, 65535]")
    for name, value in (
        ("bridge.connect_timeout_s", config.bridge.connect_timeout_s),
        ("bridge.read_timeout_s", config.bridge.read_timeout_s),
        ("action.frequency_hz", config.action.frequency_hz),
        ("action.steering_rate_limit_per_s", config.action.steering_rate_limit_per_s),
        ("action.pedal_rate_limit_per_s", config.action.pedal_rate_limit_per_s),
        ("episode.timeout_s", config.episode.timeout_s),
        ("episode.telemetry_timeout_s", config.episode.telemetry_timeout_s),
    ):
        if value <= 0:
            errors.append(f"{name} must be > 0")
    if config.action.pedal_mode not in {"analog", "binary"}:
        errors.append("action.pedal_mode must be 'analog' or 'binary'")
    if config.action.controller_pedal_semantics not in {
        "legacy_net_pedals_v1", "independent_pedals_v2"
    }:
        errors.append("action.controller_pedal_semantics has an unsupported version")
    if (
        config.action.controller_pedal_semantics == "independent_pedals_v2"
        and config.replay.action_semantics != "requested_command_v2"
    ):
        errors.append(
            "independent_pedals_v2 requires replay.action_semantics=requested_command_v2; "
            "use a fresh compatible lineage, not legacy replay"
        )
    if (
        config.replay.action_semantics == "requested_command_v2"
        and not config.observation.include_previous_actions
    ):
        errors.append("requested-command replay requires observation.include_previous_actions")
    if config.action.control_semantics not in {
        "pulse_neutral_v1",
        "latched_watchdog_v2",
        "latched_recoverable_watchdog_v3",
    }:
        errors.append(
            "action.control_semantics must be pulse_neutral_v1, latched_watchdog_v2, "
            "or latched_recoverable_watchdog_v3"
        )
    if config.action.hold_watchdog_timeout_s <= 0:
        errors.append("action.hold_watchdog_timeout_s must be > 0")
    if (
        config.action.control_semantics
        in {"latched_watchdog_v2", "latched_recoverable_watchdog_v3"}
        and config.action.hold_watchdog_timeout_s < 2.0 / config.action.frequency_hz
    ):
        errors.append(
            "action.hold_watchdog_timeout_s must be at least two action periods in latched mode"
        )
    if not 0.0 <= config.action.pedal_activation_threshold <= 1.0:
        errors.append("action.pedal_activation_threshold must be in [0, 1]")
    if config.action.pedal_mode == "binary" and config.action.pedal_activation_threshold <= 0.0:
        errors.append("action.pedal_activation_threshold must be > 0 for binary pedals")
    if config.observation.history_length < 1:
        errors.append("observation.history_length must be >= 1")
    if not 0 <= config.progress.expected_map_uid_fingerprint <= 0xFFFFFF:
        errors.append("progress.expected_map_uid_fingerprint must be a 24-bit integer")
    if any(x <= 0 for x in config.observation.lookahead_m):
        errors.append("observation.lookahead_m values must be > 0")
    if tuple(sorted(config.observation.lookahead_m)) != config.observation.lookahead_m:
        errors.append("observation.lookahead_m must be sorted")
    if config.observation.geometry_preview != "disabled":
        if config.bridge.protocol != "v1" or config.observation.history_length != 2 or (
            config.observation.lookahead_m != (5.0, 15.0, 30.0, 60.0)
            or not all((config.observation.include_kinematics,
                        config.observation.include_orientation,
                        config.observation.include_dynamics,
                        config.observation.include_progress,
                        config.observation.include_race,
                        config.observation.include_previous_actions))
        ):
            errors.append("geometry_preview v1 requires the unchanged rich106 legacy prefix")
        if config.algorithm.name != "qrsac" or config.algorithm.critic_type != "quantile" or (
            config.algorithm.hidden_sizes != (64, 64)
            or config.algorithm.num_critics != 2 or config.algorithm.num_quantiles != 32
            or config.algorithm.pedal_modes != 4
            or config.algorithm.hybrid_mode_distribution != "joint_residual_v1"
            or config.algorithm.n_step != 5 or config.policy_guard is None
        ):
            errors.append("geometry_preview v1 requires guarded64x64 four-mode five-step QR-SAC")
    if config.replay.capacity < config.replay.batch_size:
        errors.append("replay.capacity must be >= replay.batch_size")
    if config.replay.capacity <= 0 or config.replay.batch_size <= 0:
        errors.append("replay capacity and batch_size must be > 0")
    if config.replay.action_semantics not in {
        "legacy_path_v1",
        "requested_command_v2",
    }:
        errors.append("replay.action_semantics must be legacy_path_v1 or requested_command_v2")
    if config.protected_replay is not None:
        if config.protected_replay.capacity <= 0:
            errors.append("protected_replay.capacity must be > 0")
        if config.protected_replay.samples_per_batch <= 0:
            errors.append("protected_replay.samples_per_batch must be > 0")
        if config.protected_replay.samples_per_batch >= config.replay.batch_size:
            errors.append(
                "protected_replay.samples_per_batch must be smaller than replay.batch_size"
            )
        if config.protected_replay.retention_policy not in {
            "legacy_fifo_success_v1",
            "fifo_success_v1",
            "elite_top_k_success_v1",
        }:
            errors.append("protected_replay.retention_policy is unsupported")
        if config.protected_replay.top_k_episodes <= 0:
            errors.append("protected_replay.top_k_episodes must be > 0")
    if config.policy_guard is not None:
        guard = config.policy_guard
        if guard.kind != "reference_kl_v1":
            errors.append("policy_guard.kind must be reference_kl_v1")
        if config.algorithm.name not in {"hybrid_sac", "qrsac", "hybrid_crossq_v1"}:
            errors.append("policy_guard requires a hybrid SAC or QR-SAC actor")
        if guard.actor_freeze_updates < 0:
            errors.append("policy_guard.actor_freeze_updates must be >= 0")
        if guard.actor_update_interval <= 0:
            errors.append("policy_guard.actor_update_interval must be > 0")
        if guard.kl_coefficient <= 0:
            errors.append("policy_guard.kl_coefficient must be > 0")
        if guard.max_reference_kl <= 0:
            errors.append("policy_guard.max_reference_kl must be > 0")
    if not 0 < config.algorithm.gamma <= 1:
        errors.append("algorithm.gamma must be in (0, 1]")
    if not 0 < config.algorithm.tau <= 1:
        errors.append("algorithm.tau must be in (0, 1]")
    if config.algorithm.name not in {"sac", "hybrid_sac", "qrsac", "hybrid_crossq_v1"}:
        errors.append("algorithm.name must be sac, hybrid_sac, qrsac, or hybrid_crossq_v1")
    if config.algorithm.actor_log_probability_semantics not in {
        "legacy_epsilon_v1", "stable_pretanh_v2"
    }:
        errors.append("algorithm.actor_log_probability_semantics has an unsupported version")
    if config.algorithm.hybrid_mode_distribution not in {
        "legacy_categorical_v1", "joint_residual_v1",
    }:
        errors.append("algorithm.hybrid_mode_distribution has an unsupported version")
    elif config.algorithm.hybrid_mode_distribution == "joint_residual_v1" and (
        config.algorithm.name not in {"hybrid_sac", "qrsac", "hybrid_crossq_v1"}
        or config.algorithm.pedal_modes != 4
        or config.action.controller_pedal_semantics != "independent_pedals_v2"
        or config.action.mutually_exclusive_pedals
    ):
        errors.append("joint_residual_v1 requires a four-mode hybrid actor and independent pedals")
    if (
        isinstance(config.algorithm.pedal_modes, bool)
        or not isinstance(config.algorithm.pedal_modes, int)
        or config.algorithm.pedal_modes not in {3, 4}
    ):
        errors.append("algorithm.pedal_modes must be 3 or 4")
    if config.algorithm.critic_type not in {"scalar", "quantile"}:
        errors.append("algorithm.critic_type must be scalar or quantile")
    if config.algorithm.num_critics != 2:
        errors.append("algorithm.num_critics must be 2")
    if config.algorithm.name == "qrsac":
        if config.algorithm.critic_type != "quantile":
            errors.append("algorithm.name='qrsac' requires critic_type='quantile'")
        if config.algorithm.num_quantiles < 2:
            errors.append("QR-SAC requires algorithm.num_quantiles >= 2")
        if not 0 <= config.algorithm.drop_top_quantiles < 2 * config.algorithm.num_quantiles:
            errors.append("algorithm.drop_top_quantiles must be in [0, 2 * num_quantiles)")
    else:
        if config.algorithm.critic_type != "scalar":
            errors.append("scalar SAC modes require critic_type='scalar'")
        if config.algorithm.num_quantiles != 1:
            errors.append("scalar SAC modes require num_quantiles=1")
        if config.algorithm.drop_top_quantiles != 0:
            errors.append("scalar SAC modes require drop_top_quantiles=0")
    if config.algorithm.quantile_huber_kappa <= 0:
        errors.append("algorithm.quantile_huber_kappa must be > 0")
    if config.algorithm.n_step not in {1, 3, 5, 10}:
        errors.append("algorithm.n_step must be one of 1, 3, 5, or 10")
    if config.algorithm.name == "hybrid_crossq_v1":
        from tmrl_speedrun.algorithms.crossq import validate_crossq_config

        try:
            validate_crossq_config(config.algorithm, config.policy_guard)
        except ValueError as exc:
            errors.append(str(exc))
        if config.replay.batch_size < 2:
            errors.append("hybrid_crossq_v1 requires replay.batch_size >= 2")
    if config.algorithm.max_actor_step_kl is not None and (
        not math.isfinite(config.algorithm.max_actor_step_kl)
        or config.algorithm.max_actor_step_kl <= 0
    ):
        errors.append("algorithm.max_actor_step_kl must be finite and > 0 when enabled")
    if not config.algorithm.hidden_sizes or any(x <= 0 for x in config.algorithm.hidden_sizes):
        errors.append("algorithm.hidden_sizes must contain positive sizes")
    if config.algorithm.warmup_steps < 0:
        errors.append("algorithm.warmup_steps must be >= 0")
    if config.algorithm.updates_per_env_step <= 0:
        errors.append("algorithm.updates_per_env_step must be > 0")
    if config.algorithm.policy_sync_interval_updates <= 0:
        errors.append("algorithm.policy_sync_interval_updates must be > 0")
    if config.algorithm.gradient_clip_norm <= 0:
        errors.append("algorithm.gradient_clip_norm must be > 0")
    for name, value in (
        ("algorithm.actor_lr", config.algorithm.actor_lr),
        ("algorithm.critic_lr", config.algorithm.critic_lr),
        ("algorithm.entropy_lr", config.algorithm.entropy_lr),
    ):
        if value <= 0:
            errors.append(f"{name} must be > 0")
    if config.checkpoint.save_every_env_steps < 0:
        errors.append("checkpoint.save_every_env_steps must be >= 0")
    if config.checkpoint.keep_periodic < 0:
        errors.append("checkpoint.keep_periodic must be >= 0")
    evaluation_gates = config.checkpoint.evaluation_gate_relative_steps
    if (
        any(isinstance(step, bool) or step < 0 for step in evaluation_gates)
        or tuple(sorted(set(evaluation_gates))) != evaluation_gates
    ):
        errors.append(
            "checkpoint.evaluation_gate_relative_steps must be sorted unique integers >= 0"
        )
    if config.metrics.flush_interval_s < 0:
        errors.append("metrics.flush_interval_s must be >= 0")
    if config.metrics.console_interval_s < 0:
        errors.append("metrics.console_interval_s must be >= 0")
    if config.reward.progress_per_m < 0 or config.reward.finish < 0:
        errors.append("forward progress and finish rewards must be non-negative")
    if config.reward.time_per_s > 0 or config.reward.backward_per_m > 0:
        errors.append("time and backward weights must be non-positive")
    if config.reward.max_progress_delta_m <= 0:
        errors.append("reward.max_progress_delta_m must be > 0")
    if not 0.0 <= config.reward.finish_rest_of_line <= 1.0:
        errors.append("reward.finish_rest_of_line must be from 0 to 1")
    if config.reward.finish_rest_of_line > 0 and (
        -config.reward.backward_per_m <= config.reward.progress_per_m
    ):
        # Else driving back and forth before the finish could earn pay.
        errors.append(
            "reward.finish_rest_of_line needs the backward charge per metre above the "
            "progress pay per metre"
        )
    if errors:
        raise ConfigError("; ".join(errors))


def config_summary(config: ProjectConfig) -> dict[str, Any]:
    """Return a JSON-safe summary suitable for experiment manifests."""

    result = dataclasses.asdict(config)
    if config.temperature_control is None:
        # Omission preserves every historical config/checkpoint/continuation identity.
        result.pop("temperature_control", None)
    if config.observation.geometry_preview == "disabled":
        # Omission preserves old configuration/continuation/evaluation identities exactly.
        result["observation"].pop("geometry_preview", None)
    if config.reward.finish_rest_of_line == 0.0:
        # Omission keeps every run made before the finish top-up existed as it was.
        result["reward"].pop("finish_rest_of_line", None)
    if config.observation.race_inputs == "race_v1":
        # Omission keeps every run made before lap-relative inputs existed as it was.
        result["observation"].pop("race_inputs", None)
    if config.observation.acceleration_timebase == "received_monotonic_v1":
        # Preserve every pre-timebase continuation identity without rewriting evidence.
        result["observation"].pop("acceleration_timebase", None)
    if config.action.controller_pedal_semantics == "legacy_net_pedals_v1":
        result["action"].pop("controller_pedal_semantics", None)
    if config.replay.action_semantics == "legacy_path_v1":
        # Existing configs and checkpoint identities predate an explicit replay-action
        # contract. Omitting the legacy default preserves their hashes byte-for-byte.
        result["replay"].pop("action_semantics", None)
    if config.action.control_semantics == "pulse_neutral_v1":
        # Preserve exact legacy continuation identities for checkpoints created before
        # the latched-control feature existed.
        result["action"].pop("control_semantics", None)
        result["action"].pop("hold_watchdog_timeout_s", None)
    if config.protected_replay is None:
        # Keep legacy continuation identities byte-for-byte stable when the optional
        # protected-success replay feature is not enabled.
        result.pop("protected_replay", None)
    elif config.protected_replay.retention_policy == "legacy_fifo_success_v1":
        # Preserve all validated baseline config/checkpoint hashes byte-for-byte.
        result["protected_replay"].pop("retention_policy", None)
        result["protected_replay"].pop("top_k_episodes", None)
    if config.policy_guard is None:
        # Preserve all pre-v4.3 continuation identities when no policy guard is enabled.
        result.pop("policy_guard", None)
    if not config.checkpoint.evaluation_gate_relative_steps:
        result["checkpoint"].pop("evaluation_gate_relative_steps", None)
    algorithm = result["algorithm"]
    if (
        algorithm.get("pedal_modes") == DEFAULT_PEDAL_MODES
        and algorithm.get("hybrid_mode_distribution") == "legacy_categorical_v1"
    ):
        # Default-four is the exact pre-field behavior for both hybrid SAC and QR-SAC.
        # Omitting it preserves all existing continuation/config identities byte-for-byte.
        algorithm.pop("pedal_modes", None)
    if all(algorithm.get(name) == value for name, value in LEGACY_ALGORITHM_DEFAULTS.items()):
        # Old SAC profiles/checkpoints predate configurable critic/return semantics. Keep
        # their continuation identity byte-for-byte stable when behavior is still identical.
        for name in LEGACY_ALGORITHM_DEFAULTS:
            algorithm.pop(name, None)
    if algorithm.get("actor_log_probability_semantics") == "legacy_epsilon_v1":
        # QR profiles retain their explicit critic settings, but this default must still
        # be absent from every historical continuation identity.
        algorithm.pop("actor_log_probability_semantics", None)
    if algorithm.get("hybrid_mode_distribution") == "legacy_categorical_v1":
        algorithm.pop("hybrid_mode_distribution", None)
    result["source_path"] = str(config.source_path)
    return result
