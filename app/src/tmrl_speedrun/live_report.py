"""Fail-closed, offline verification and reporting for live training artifacts.

The reporter deliberately replays the reward state machine from raw JSONL fields.  It does
not import checkpoints, contact Trackmania, or trust the logged reward totals as inputs.
"""

from __future__ import annotations

import html
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, cast

from tmrl_speedrun.reward import REWARD_COMPONENTS


class LiveRunAuditError(ValueError):
    """Raised when a live-run artifact is incomplete, malformed, or inconsistent."""


@dataclass(frozen=True, slots=True)
class _StepPoint:
    step: int
    episode: int
    episode_step: int
    reward: float
    progress_m: float
    max_progress_m: float
    best_progress_m: float
    speed_mps: float
    checkpoint_count: int
    finished: bool
    requested: tuple[float, float, float]
    executed: tuple[float, float, float]
    observed: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class _EpisodePoint:
    episode: int
    active_episode: int
    terminal_step: int
    steps: int
    reward: float
    mean_progress_m: float
    max_progress_m: float
    best_progress_m: float
    reset_checkpoint_count: int
    max_checkpoint_count: int
    checkpoint_reached: bool
    finished: bool
    finish_rate: float
    reason: str


@dataclass(slots=True)
class _EpisodeState:
    episode: int
    previous_arc_m: float
    max_arc_m: float
    previous_projection_arc_m: float
    projection_max_arc_m: float
    previous_checkpoint: int
    previous_respawns: int
    reset_checkpoint_count: int
    max_checkpoint_count: int
    previous_finished: bool = False
    previous_action: tuple[float, float, float] = (0.0, 0.0, 0.0)
    accepted_reward: float = 0.0
    accepted_components: dict[str, float] = field(
        default_factory=lambda: {name: 0.0 for name in REWARD_COMPONENTS}
    )
    episode_steps: int = 0
    max_accepted_progress_m: float = 0.0
    points: list[_StepPoint] = field(default_factory=list)
    terminal_metrics: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class _OptimizerPoint:
    step: int
    update: int
    critic_loss: float | None
    actor_loss: float | None
    entropy_alpha_loss: float | None
    entropy_alpha: float | None
    policy_entropy: float | None


@dataclass(frozen=True, slots=True)
class LiveRunAudit:
    """Verified report data plus the points needed to render the deterministic SVG."""

    summary: dict[str, Any]
    steps: tuple[_StepPoint, ...]
    episodes: tuple[_EpisodePoint, ...]
    optimizer_updates: tuple[_OptimizerPoint, ...] = ()


_KNOWN_EVENTS = {
    "run_start",
    "baseline",
    "reset",
    "optimizer_update",
    "environment_step",
    "status",
    "episode",
    "safety_abort",
    "error",
    "run_end",
}

_BONUS_COMPONENTS = {"progress", "new_max_progress", "checkpoint", "finish"}
_PENALTY_COMPONENTS = {
    "backward",
    "time",
    "off_track",
    "stuck",
    "invalid_reset",
    "control_jerk",
}

_OPTIMIZER_METRICS = (
    "critic_loss",
    "actor_loss",
    "entropy_alpha_loss",
    "entropy_alpha",
    "policy_entropy",
)


def _duplicate_safe_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LiveRunAuditError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise LiveRunAuditError(f"non-finite JSON constant {value!r}")


def _decode_object(text: str, context: str) -> dict[str, Any]:
    try:
        value = json.loads(
            text,
            object_pairs_hook=_duplicate_safe_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, LiveRunAuditError) as exc:
        raise LiveRunAuditError(f"{context}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LiveRunAuditError(f"{context}: expected a JSON object")
    return cast(dict[str, Any], value)


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LiveRunAuditError(f"{context}: expected an object")
    return cast(dict[str, Any], value)


def _sequence(value: Any, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise LiveRunAuditError(f"{context}: expected an array")
    return value


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise LiveRunAuditError(f"{context}: expected a string")
    return value


def _integer(value: Any, context: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LiveRunAuditError(f"{context}: expected an integer")
    if minimum is not None and value < minimum:
        raise LiveRunAuditError(f"{context}: expected a value >= {minimum}")
    return int(value)


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveRunAuditError(f"{context}: expected a number")
    result = float(value)
    if not math.isfinite(result):
        raise LiveRunAuditError(f"{context}: expected a finite number")
    return result


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise LiveRunAuditError(f"{context}: expected a boolean")
    return value


def _required(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise LiveRunAuditError(f"{context}: missing required field {key!r}")
    return mapping[key]


def _optional_reason(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _string(value, context)


def _close(actual: float, expected: float, tolerance: float) -> bool:
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def _assert_close(
    actual: float,
    expected: float,
    context: str,
    tolerance: float,
) -> float:
    error = abs(actual - expected)
    if not _close(actual, expected, tolerance):
        raise LiveRunAuditError(
            f"{context}: logged {actual:.17g}, mechanically expected {expected:.17g} "
            f"(absolute error {error:.3g})"
        )
    return error


def _read_artifacts(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = run_dir / "manifest.json"
    events_path = run_dir / "events.jsonl"
    if not run_dir.is_dir():
        raise LiveRunAuditError(f"run directory does not exist: {run_dir}")
    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LiveRunAuditError(f"could not read {manifest_path}: {exc}") from exc
    manifest = _decode_object(manifest_text, str(manifest_path))
    try:
        event_text = events_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LiveRunAuditError(f"could not read {events_path}: {exc}") from exc
    lines = event_text.splitlines()
    if not lines:
        raise LiveRunAuditError(f"{events_path}: no events")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise LiveRunAuditError(f"{events_path}:{line_number}: blank JSONL record")
        records.append(_decode_object(line, f"{events_path}:{line_number}"))
    return manifest, records


def _reward_weights(manifest: dict[str, Any]) -> dict[str, float]:
    if _integer(_required(manifest, "schema_version", "manifest"), "manifest.schema_version") != 1:
        raise LiveRunAuditError("manifest.schema_version: only schema version 1 is supported")
    config = _mapping(_required(manifest, "config", "manifest"), "manifest.config")
    reward = _mapping(_required(config, "reward", "manifest.config"), "manifest.config.reward")
    names = {
        "progress": "progress_per_m",
        "new_max_progress": "new_max_progress_per_m",
        "backward": "backward_per_m",
        "checkpoint": "checkpoint",
        "finish": "finish",
        "time": "time_per_s",
        "off_track": "off_track_per_s",
        "stuck": "stuck",
        "invalid_reset": "invalid_reset",
        "control_jerk": "control_jerk",
    }
    weights = {
        component: _number(
            _required(reward, config_name, "manifest.config.reward"),
            f"manifest.config.reward.{config_name}",
        )
        for component, config_name in names.items()
    }
    maximum_delta = _number(
        _required(reward, "max_progress_delta_m", "manifest.config.reward"),
        "manifest.config.reward.max_progress_delta_m",
    )
    if maximum_delta <= 0.0:
        raise LiveRunAuditError("reward.max_progress_delta_m must be positive")
    weights["max_progress_delta_m"] = maximum_delta
    bad_bonus = sorted(name for name in _BONUS_COMPONENTS if weights[name] < 0.0)
    bad_penalty = sorted(name for name in _PENALTY_COMPONENTS if weights[name] > 0.0)
    if bad_bonus or bad_penalty:
        raise LiveRunAuditError(
            "reward configuration violates component sign invariants: "
            f"negative bonuses={bad_bonus}, positive penalties={bad_penalty}"
        )
    return weights


def _action(mapping: dict[str, Any], context: str) -> tuple[float, float, float]:
    values = (
        _number(_required(mapping, "steering", context), f"{context}.steering"),
        _number(_required(mapping, "throttle", context), f"{context}.throttle"),
        _number(_required(mapping, "brake", context), f"{context}.brake"),
    )
    if not -1.0 <= values[0] <= 1.0:
        raise LiveRunAuditError(f"{context}.steering: outside [-1, 1]")
    if not 0.0 <= values[1] <= 1.0 or not 0.0 <= values[2] <= 1.0:
        raise LiveRunAuditError(f"{context}: pedal value outside [0, 1]")
    return values


def _rich_action(mapping: dict[str, Any], context: str) -> tuple[float, float, float]:
    values = (
        _number(_required(mapping, "input_steer", context), f"{context}.input_steer"),
        _number(_required(mapping, "input_gas", context), f"{context}.input_gas"),
        _number(_required(mapping, "input_brake", context), f"{context}.input_brake"),
    )
    if not -1.0 <= values[0] <= 1.0:
        raise LiveRunAuditError(f"{context}.input_steer: outside [-1, 1]")
    if not 0.0 <= values[1] <= 1.0 or not 0.0 <= values[2] <= 1.0:
        raise LiveRunAuditError(f"{context}: rich pedal value outside [0, 1]")
    return values


def _components(value: Any, context: str) -> dict[str, float]:
    raw = _mapping(value, context)
    if tuple(raw) != REWARD_COMPONENTS:
        raise LiveRunAuditError(
            f"{context}: reward schema/order mismatch; expected {list(REWARD_COMPONENTS)}, "
            f"got {list(raw)}"
        )
    return {name: _number(raw[name], f"{context}.{name}") for name in REWARD_COMPONENTS}


def _reset_frame(metrics: dict[str, Any], context: str) -> dict[str, Any]:
    trace = _sequence(_required(metrics, "trace", context), f"{context}.trace")
    if not trace:
        raise LiveRunAuditError(f"{context}.trace: empty reset proof")
    frames = [_mapping(value, f"{context}.trace[{index}]") for index, value in enumerate(trace)]
    final = frames[-1]
    for key in (
        "session_id",
        "map_uid_fingerprint",
        "checkpoint_count",
        "respawns",
        "race_phase",
    ):
        _required(final, key, f"{context}.trace[-1]")
    if _string(final["race_phase"], f"{context}.trace[-1].race_phase") != "active":
        raise LiveRunAuditError(f"{context}.trace[-1]: reset did not end in active telemetry")
    return final


def _window_summary(points: list[_StepPoint], control_tolerance: float) -> dict[str, Any]:
    if not points:
        return {"samples": 0}
    errors = [
        abs(executed - observed)
        for point in points
        for executed, observed in zip(point.executed, point.observed, strict=True)
    ]
    return {
        "samples": len(points),
        "first_global_step": points[0].step,
        "last_global_step": points[-1].step,
        "reward_sum": sum(point.reward for point in points),
        "mean_step_reward": fmean(point.reward for point in points),
        "mean_progress_m": fmean(point.progress_m for point in points),
        "max_progress_m": max(point.max_progress_m for point in points),
        "best_progress_m": max(point.best_progress_m for point in points),
        "mean_speed_mps": fmean(point.speed_mps for point in points),
        "mean_abs_steering": fmean(abs(point.executed[0]) for point in points),
        "throttle_active_rate": fmean(point.executed[1] > 0.5 for point in points),
        "brake_active_rate": fmean(point.executed[2] > 0.5 for point in points),
        "control_channels_within_tolerance_rate": fmean(
            error <= control_tolerance for error in errors
        ),
    }


def _control_summary(points: list[_StepPoint], tolerance: float) -> dict[str, Any]:
    channel_names = ("steering", "throttle", "brake")
    channels: dict[str, Any] = {}
    for index, name in enumerate(channel_names):
        executed = [point.executed[index] for point in points]
        observed = [point.observed[index] for point in points]
        errors = [abs(a - b) for a, b in zip(executed, observed, strict=True)]
        active = [
            abs(value) > 0.05 if index == 0 else value > 0.5 for value in executed
        ]
        acknowledged = [
            (
                abs(seen) > 0.0 and math.copysign(1.0, seen) == math.copysign(1.0, sent)
                if index == 0
                else seen > 0.5
            )
            for sent, seen in zip(executed, observed, strict=True)
        ]
        active_count = sum(active)
        active_ack_count = sum(
            is_active and is_ack for is_active, is_ack in zip(active, acknowledged, strict=True)
        )
        channels[name] = {
            "samples": len(points),
            "mean_absolute_error": fmean(errors) if errors else 0.0,
            "root_mean_square_error": (
                math.sqrt(fmean(error * error for error in errors)) if errors else 0.0
            ),
            "max_absolute_error": max(errors, default=0.0),
            "within_tolerance": sum(error <= tolerance for error in errors),
            "within_tolerance_rate": (
                fmean(error <= tolerance for error in errors) if errors else 0.0
            ),
            "active_command_samples": active_count,
            "active_acknowledged_samples": active_ack_count,
            "active_acknowledgement_rate": (
                active_ack_count / active_count if active_count else None
            ),
            "executed_unique_values": (
                sorted(set(executed)) if index > 0 else None
            ),
            "observed_unique_values": (
                sorted(set(observed)) if index > 0 else None
            ),
            "observed_binary": (
                all(value in {0.0, 1.0} for value in observed) if index > 0 else None
            ),
        }
    active_rates = [
        cast(float, channel["active_acknowledgement_rate"])
        for channel in channels.values()
        if channel["active_acknowledgement_rate"] is not None
    ]
    return {
        "tolerance": tolerance,
        "channels": channels,
        "all_channels_within_tolerance": all(
            channel["within_tolerance"] == channel["samples"]
            for channel in channels.values()
        ),
        "active_acknowledgement_rate_at_least_95_percent": all(
            rate >= 0.95 for rate in active_rates
        ),
        "rich_pedals_binary": all(
            cast(bool, channels[name]["observed_binary"])
            for name in ("throttle", "brake")
        ),
        "mutually_exclusive_executed_violations": sum(
            point.executed[1] > 0.0 and point.executed[2] > 0.0 for point in points
        ),
        "mutually_exclusive_rich_violations": sum(
            point.observed[1] > 0.0 and point.observed[2] > 0.0 for point in points
        ),
    }


def _percentile(values: list[float], fraction: float) -> float:
    """Return a deterministic linearly interpolated sample percentile (R type 7)."""

    if not values:
        raise ValueError("cannot calculate a percentile of an empty sample")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("percentile fraction must be in [0, 1]")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "available": False,
            "reason": "no completed episodes in this window",
            "samples": 0,
        }
    return {
        "available": True,
        "samples": len(values),
        "mean": fmean(values),
        "median": _percentile(values, 0.5),
        "p25": _percentile(values, 0.25),
        "p75": _percentile(values, 0.75),
        "minimum": min(values),
        "maximum": max(values),
    }


def _action_source_summary(actions: list[tuple[float, float, float]]) -> dict[str, Any]:
    if not actions:
        return {"available": False, "reason": "no action samples", "samples": 0}
    steering = [action[0] for action in actions]
    throttle = [action[1] for action in actions]
    brake = [action[2] for action in actions]
    return {
        "available": True,
        "samples": len(actions),
        "mean_steering": fmean(steering),
        "mean_absolute_steering": fmean(abs(value) for value in steering),
        "steering_saturation_rate": fmean(abs(value) >= 0.95 for value in steering),
        "steering_neutral_rate": fmean(abs(value) <= 0.05 for value in steering),
        "throttle_active_rate": fmean(value > 0.5 for value in throttle),
        "brake_active_rate": fmean(value > 0.5 for value in brake),
        "pedals_neutral_rate": fmean(
            gas <= 0.5 and stopping <= 0.5
            for gas, stopping in zip(throttle, brake, strict=True)
        ),
        "pedal_coactivation_rate": fmean(
            gas > 0.5 and stopping > 0.5
            for gas, stopping in zip(throttle, brake, strict=True)
        ),
    }


def _phase_action_summary(points: list[_StepPoint]) -> dict[str, Any]:
    action_changes = [
        sum(
            abs(current - previous)
            for current, previous in zip(a.executed, b.executed, strict=True)
        )
        for a, b in zip(points[1:], points[:-1], strict=True)
        if a.episode == b.episode
    ]
    return {
        "weighting": "one sample per verified environment step",
        "requested_policy": _action_source_summary([point.requested for point in points]),
        "executed_controller": _action_source_summary([point.executed for point in points]),
        "observed_by_game": _action_source_summary([point.observed for point in points]),
        "mean_executed_l1_change_per_step": (
            fmean(action_changes) if action_changes else None
        ),
        "within_episode_action_change_samples": len(action_changes),
    }


def _three_step_windows(first_step: int, last_step: int) -> tuple[tuple[int, int], ...]:
    total_steps = max(0, last_step - first_step + 1)
    base, remainder = divmod(total_steps, 3)
    sizes = [base + int(index < remainder) for index in range(3)]
    result: list[tuple[int, int]] = []
    first = first_step
    for size in sizes:
        last = first + size - 1
        result.append((first, last))
        first = last + 1
    return tuple(result)


def _phase_window_summary(
    episodes: list[_EpisodePoint],
    step_points: list[_StepPoint],
    first_step: int,
    last_step: int,
    confirmed_resets: set[int],
    total_environment_steps: int,
    checkpoint_label_count: int | None,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "available": bool(step_points),
        "first_environment_step": first_step,
        "last_environment_step": last_step,
        "environment_step_samples": len(step_points),
        "episode_assignment": "completed episode terminal step falls inside this window",
        "episode_count": len(episodes),
        "action_statistics": _phase_action_summary(step_points),
    }
    if not episodes:
        return {
            **base,
            "episode_statistics_available": False,
            "episode_statistics_reason": (
                "no completed episode has a terminal step inside this environment-step window"
            ),
            "max_progress_m_distribution": _distribution([]),
            "best_max_progress_m": None,
            "episode_reward": _distribution([]),
            "episode_length_steps": _distribution([]),
            "checkpoint_reach": {
                "available": False,
                "reason": "no completed episodes in this window",
                "reach_rate": None,
            },
            "termination": {
                "available": False,
                "reason": "no completed episodes in this window",
            },
            "finish": {
                "available": False,
                "reason": "no completed episodes in this window",
                "finish_rate": None,
            },
        }
    continuation_eligible = [
        episode for episode in episodes if episode.terminal_step < total_environment_steps
    ]
    observed_resets = [
        episode
        for episode in continuation_eligible
        if episode.active_episode + 1 in confirmed_resets
    ]
    reason_counts = Counter(episode.reason for episode in episodes)
    max_progress = [episode.max_progress_m for episode in episodes]
    rewards = [episode.reward for episode in episodes]
    lengths = [float(episode.steps) for episode in episodes]
    checkpoint_reached = [episode.checkpoint_reached for episode in episodes]
    finish_flags = [episode.finished for episode in episodes]
    stuck_flags = [episode.reason == "stuck" for episode in episodes]
    stuck_or_reset_flags = [
        episode.reason in {"stuck", "respawn", "sustained_backward"}
        for episode in episodes
    ]
    checkpoint_reach: dict[str, Any]
    if checkpoint_label_count is None:
        checkpoint_reach = {
            "available": False,
            "reason": "verified checkpoint topology was not supplied to the audit",
            "reach_rate": None,
        }
    elif checkpoint_label_count == 0:
        checkpoint_reach = {
            "available": False,
            "reason": "not applicable: the verified map has zero intermediate checkpoints",
            "checkpoint_label_count": 0,
            "reach_rate": None,
        }
    else:
        checkpoint_reach = {
            "available": True,
            "definition": (
                "episode maximum telemetry checkpoint_count exceeded its reset baseline"
            ),
            "checkpoint_label_count": checkpoint_label_count,
            "reached_episodes": sum(checkpoint_reached),
            "reach_rate": fmean(checkpoint_reached),
            "largest_checkpoint_count": max(
                episode.max_checkpoint_count for episode in episodes
            ),
        }
    progress_distribution = _distribution(max_progress)
    progress_distribution.pop("minimum", None)
    progress_distribution.pop("maximum", None)
    return {
        **base,
        "episode_statistics_available": True,
        "first_episode": episodes[0].episode,
        "last_episode": episodes[-1].episode,
        "first_terminal_environment_step": episodes[0].terminal_step,
        "last_terminal_environment_step": episodes[-1].terminal_step,
        "max_progress_m_distribution": progress_distribution,
        "best_max_progress_m": max(max_progress),
        "episode_reward": _distribution(rewards),
        "episode_length_steps": _distribution(lengths),
        "checkpoint_reach": checkpoint_reach,
        "termination": {
            "available": True,
            "reason_counts": dict(sorted(reason_counts.items())),
            "stuck_episodes": sum(stuck_flags),
            "stuck_rate": fmean(stuck_flags),
            "stuck_or_reset_terminal_episodes": sum(stuck_or_reset_flags),
            "stuck_or_reset_terminal_rate": fmean(stuck_or_reset_flags),
            "stuck_or_reset_definition": (
                "terminal reason was stuck, respawn, or sustained_backward"
            ),
            "continuation_eligible_episodes": len(continuation_eligible),
            "automatic_reset_observed_episodes": len(observed_resets),
            "automatic_reset_observed_rate": (
                len(observed_resets) / len(continuation_eligible)
                if continuation_eligible
                else None
            ),
            "automatic_reset_rate_available": bool(continuation_eligible),
        },
        "finish": {
            "available": True,
            "finishes": sum(finish_flags),
            "finish_rate": fmean(finish_flags),
        },
    }


def _optimizer_metric_summary(
    points: list[_OptimizerPoint], metric: str
) -> dict[str, Any]:
    values = [cast(float | None, getattr(point, metric)) for point in points]
    present = [value for value in values if value is not None]
    if present and len(present) != len(points):
        raise LiveRunAuditError(
            f"optimizer_update.metrics.{metric}: field is present in only some updates"
        )
    if not present:
        reason = (
            "the run contains no optimizer updates"
            if not points
            else f"optimizer_update did not log {metric}"
        )
        return {"available": False, "reason": reason, "samples": 0}
    return {
        **_distribution(present),
        "first": present[0],
        "last": present[-1],
    }


def _rolling_episode_series(
    episodes: list[_EpisodePoint],
    width: int,
    checkpoint_label_count: int | None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, episode in enumerate(episodes):
        window = episodes[max(0, index - width + 1) : index + 1]
        progress = [point.max_progress_m for point in window]
        result.append(
            {
                "episode": episode.episode,
                "terminal_environment_step": episode.terminal_step,
                "window_episode_count": len(window),
                "mean_max_progress_m": fmean(progress),
                "median_max_progress_m": _percentile(progress, 0.5),
                "best_max_progress_m": max(progress),
                "checkpoint_reach_rate": (
                    fmean(point.checkpoint_reached for point in window)
                    if checkpoint_label_count is not None
                    and checkpoint_label_count > 0
                    else None
                ),
                "mean_episode_reward": fmean(point.reward for point in window),
                "mean_episode_length_steps": fmean(point.steps for point in window),
            }
        )
    return result


def _first_crossing_summary(points: list[_StepPoint]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for threshold in (100, 250, 500, 1000, 2000):
        crossing = next(
            (point for point in points if point.max_progress_m >= threshold),
            None,
        )
        result[f"{threshold}_m"] = (
            {
                "reached": True,
                "first_environment_step": crossing.step,
                "episode": crossing.episode,
                "episode_step": crossing.episode_step,
                "observed_progress_m": crossing.progress_m,
                "episode_max_progress_m": crossing.max_progress_m,
            }
            if crossing is not None
            else {"reached": False, "first_environment_step": None}
        )
    finish = next((point for point in points if point.finished), None)
    result["finish"] = (
        {
            "reached": True,
            "first_environment_step": finish.step,
            "episode": finish.episode,
            "episode_step": finish.episode_step,
        }
        if finish is not None
        else {"reached": False, "first_environment_step": None}
    )
    return result


def audit_live_run(
    run_dir: str | Path,
    *,
    numeric_tolerance: float = 1e-9,
    control_tolerance: float = 0.08,
    window_steps: int = 20,
    rolling_episode_width: int = 10,
    checkpoint_label_count: int | None = None,
) -> LiveRunAudit:
    """Verify a completed live run and return its report data.

    Any missing raw field, schema mismatch, identity drift, reward mismatch, cumulative-sum
    mismatch, or incomplete run raises :class:`LiveRunAuditError`.
    """

    if not 0.0 < numeric_tolerance <= 1e-3:
        raise ValueError("numeric_tolerance must be in (0, 1e-3]")
    if not 0.0 <= control_tolerance <= 1.0:
        raise ValueError("control_tolerance must be in [0, 1]")
    if window_steps <= 0:
        raise ValueError("window_steps must be positive")
    if rolling_episode_width <= 0:
        raise ValueError("rolling_episode_width must be positive")
    if checkpoint_label_count is not None and checkpoint_label_count < 0:
        raise ValueError("checkpoint_label_count must be nonnegative")

    resolved = Path(run_dir).expanduser().resolve()
    manifest, records = _read_artifacts(resolved)
    weights = _reward_weights(manifest)
    manifest_run_id = _string(_required(manifest, "run_id", "manifest"), "manifest.run_id")
    if manifest_run_id != resolved.name:
        raise LiveRunAuditError(
            f"manifest.run_id {manifest_run_id!r} does not match directory {resolved.name!r}"
        )

    event_counts: Counter[str] = Counter()
    previous_record_step = -1
    for index, record in enumerate(records, start=1):
        context = f"events.jsonl:{index}"
        if _integer(_required(record, "schema_version", context), f"{context}.schema_version") != 1:
            raise LiveRunAuditError(f"{context}: only event schema version 1 is supported")
        event = _string(_required(record, "event", context), f"{context}.event")
        if event not in _KNOWN_EVENTS:
            raise LiveRunAuditError(f"{context}: unknown event {event!r}")
        record_step = _integer(_required(record, "step", context), f"{context}.step", minimum=0)
        if record_step < previous_record_step:
            raise LiveRunAuditError(f"{context}.step: event steps are not monotonic")
        previous_record_step = record_step
        _string(_required(record, "wall_time_utc", context), f"{context}.wall_time_utc")
        _integer(_required(record, "monotonic_ns", context), f"{context}.monotonic_ns", minimum=0)
        _mapping(_required(record, "metrics", context), f"{context}.metrics")
        event_counts[event] += 1

    if records[0]["event"] != "run_start" or event_counts["run_start"] != 1:
        raise LiveRunAuditError("events must begin with exactly one run_start")
    if records[-1]["event"] != "run_end" or event_counts["run_end"] != 1:
        raise LiveRunAuditError("events must end with exactly one run_end; run is incomplete")
    if event_counts["baseline"] != 1:
        raise LiveRunAuditError("events must contain exactly one baseline")
    if event_counts["environment_step"] == 0:
        raise LiveRunAuditError("events contain no environment_step records")

    run_start_metrics = _mapping(records[0]["metrics"], "run_start.metrics")
    resumed = (
        _boolean(run_start_metrics["resumed"], "run_start.metrics.resumed")
        if "resumed" in run_start_metrics
        else False
    )
    if resumed:
        starting_environment_steps = _integer(
            _required(
                run_start_metrics,
                "starting_environment_steps",
                "run_start.metrics",
            ),
            "run_start.metrics.starting_environment_steps",
            minimum=0,
        )
        starting_training_updates = _integer(
            _required(
                run_start_metrics,
                "starting_training_updates",
                "run_start.metrics",
            ),
            "run_start.metrics.starting_training_updates",
            minimum=0,
        )
    else:
        starting_environment_steps = 0
        starting_training_updates = 0
    if records[0]["step"] != starting_environment_steps:
        raise LiveRunAuditError(
            "run_start.step does not match the declared starting environment-step offset"
        )

    requested_reset_records = [
        record
        for record in records
        if record["event"] == "reset"
        and _mapping(record["metrics"], "reset.metrics").get("status") == "requested"
    ]
    if not requested_reset_records:
        raise LiveRunAuditError("events contain no requested episode reset")
    first_reset_metrics = _mapping(
        requested_reset_records[0]["metrics"], "first reset.metrics"
    )
    first_started_episode = _integer(
        _required(first_reset_metrics, "episode", "first reset.metrics"),
        "first reset.metrics.episode",
        minimum=1,
    )
    starting_episodes_started = first_started_episode - 1
    episode_records = [record for record in records if record["event"] == "episode"]
    preliminary_run_end = _mapping(records[-1]["metrics"], "run_end.metrics")
    starting_episodes_completed = (
        _integer(
            _required(
                _mapping(episode_records[0]["metrics"], "first episode.metrics"),
                "episode",
                "first episode.metrics",
            ),
            "first episode.metrics.episode",
            minimum=1,
        )
        - 1
        if episode_records
        else _integer(
            _required(
                preliminary_run_end, "episodes_completed", "run_end.metrics"
            ),
            "run_end.metrics.episodes_completed",
            minimum=0,
        )
    )

    config = _mapping(manifest["config"], "manifest.config")
    progress_config = _mapping(
        _required(config, "progress", "manifest.config"), "manifest.config.progress"
    )
    expected_fingerprint = _integer(
        _required(progress_config, "expected_map_uid_fingerprint", "manifest.config.progress"),
        "manifest.config.progress.expected_map_uid_fingerprint",
        minimum=1,
    )
    action_config = _mapping(
        _required(config, "action", "manifest.config"), "manifest.config.action"
    )
    mutually_exclusive = _boolean(
        _required(action_config, "mutually_exclusive_pedals", "manifest.config.action"),
        "manifest.config.action.mutually_exclusive_pedals",
    )
    pedal_mode = _string(
        _required(action_config, "pedal_mode", "manifest.config.action"),
        "manifest.config.action.pedal_mode",
    )
    if pedal_mode not in {"analog", "binary"}:
        raise LiveRunAuditError("manifest.config.action.pedal_mode: invalid mode")

    baseline_record = next(record for record in records if record["event"] == "baseline")
    baseline = _mapping(baseline_record["metrics"], "baseline.metrics")
    baseline_session = _integer(
        _required(baseline, "session_id", "baseline.metrics"), "baseline.metrics.session_id"
    )
    baseline_fingerprint = _integer(
        _required(baseline, "map_uid_fingerprint", "baseline.metrics"),
        "baseline.metrics.map_uid_fingerprint",
    )
    if baseline_fingerprint != expected_fingerprint:
        raise LiveRunAuditError(
            "baseline map fingerprint does not match the manifest's exact-map binding"
        )

    requested_resets: dict[int, int] = {}
    confirmed_resets: dict[int, int] = {}
    current: _EpisodeState | None = None
    states: dict[int, _EpisodeState] = {}
    all_steps: list[_StepPoint] = []
    episode_points: list[_EpisodePoint] = []
    unique_sessions = {baseline_session}
    unique_fingerprints = {baseline_fingerprint}
    sequences: list[int] = []
    expected_environment_step = starting_environment_steps + 1
    best_progress_m: float | None = None if resumed else 0.0
    starting_best_progress_m: float | None = None
    completed_episodes = 0
    finishes = 0
    starting_finishes: int | None = None
    unsuppressed_steps = 0
    suppressed_steps = 0
    accepted_steps = 0
    components_verified = 0
    cumulative_records_verified = 0
    max_component_error = 0.0
    max_total_error = 0.0
    backward_motion_steps = 0
    backward_exploitation_steps = 0
    optimizer_updates: list[int] = []
    optimizer_points: list[_OptimizerPoint] = []

    for line_number, record in enumerate(records, start=1):
        event = cast(str, record["event"])
        metrics = _mapping(record["metrics"], f"events.jsonl:{line_number}.metrics")
        context = f"events.jsonl:{line_number}.{event}"

        if event == "optimizer_update":
            update = _integer(
                _required(metrics, "training_updates", context),
                f"{context}.training_updates",
                minimum=1,
            )
            optimizer_updates.append(update)
            optional_metrics = {
                name: _number(metrics[name], f"{context}.{name}")
                if name in metrics
                else None
                for name in _OPTIMIZER_METRICS
            }
            optimizer_points.append(
                _OptimizerPoint(
                    step=_integer(record["step"], f"{context}.step", minimum=0),
                    update=update,
                    critic_loss=optional_metrics["critic_loss"],
                    actor_loss=optional_metrics["actor_loss"],
                    entropy_alpha_loss=optional_metrics["entropy_alpha_loss"],
                    entropy_alpha=optional_metrics["entropy_alpha"],
                    policy_entropy=optional_metrics["policy_entropy"],
                )
            )
            continue

        if event == "reset":
            episode = _integer(
                _required(metrics, "episode", context), f"{context}.episode", minimum=1
            )
            status = _string(_required(metrics, "status", context), f"{context}.status")
            if status == "requested":
                if episode in requested_resets:
                    raise LiveRunAuditError(
                        f"{context}: duplicate reset request for episode {episode}"
                    )
                requested_resets[episode] = line_number
                continue
            if status != "confirmed":
                raise LiveRunAuditError(f"{context}.status: expected requested or confirmed")
            if episode not in requested_resets:
                raise LiveRunAuditError(f"{context}: confirmed reset has no preceding request")
            if episode in confirmed_resets:
                raise LiveRunAuditError(
                    f"{context}: duplicate reset confirmation for episode {episode}"
                )
            if current is not None and current.terminal_metrics is None:
                raise LiveRunAuditError(
                    f"{context}: new episode reset precedes a verified terminal episode event"
                )
            reset_progress = _number(
                _required(metrics, "progress_m", context), f"{context}.progress_m"
            )
            final_frame = _reset_frame(metrics, context)
            session_id = _integer(final_frame["session_id"], f"{context}.trace[-1].session_id")
            fingerprint = _integer(
                final_frame["map_uid_fingerprint"],
                f"{context}.trace[-1].map_uid_fingerprint",
            )
            if session_id != baseline_session or fingerprint != baseline_fingerprint:
                raise LiveRunAuditError(f"{context}: identity drift in confirmed reset")
            unique_sessions.add(session_id)
            unique_fingerprints.add(fingerprint)
            reset_checkpoint_count = _integer(
                final_frame["checkpoint_count"],
                f"{context}.trace[-1].checkpoint_count",
                minimum=0,
            )
            current = _EpisodeState(
                episode=episode,
                previous_arc_m=reset_progress,
                max_arc_m=reset_progress,
                previous_projection_arc_m=reset_progress,
                projection_max_arc_m=reset_progress,
                previous_checkpoint=reset_checkpoint_count,
                previous_respawns=_integer(
                    final_frame["respawns"], f"{context}.trace[-1].respawns", minimum=0
                ),
                reset_checkpoint_count=reset_checkpoint_count,
                max_checkpoint_count=reset_checkpoint_count,
                max_accepted_progress_m=reset_progress,
            )
            states[episode] = current
            if best_progress_m is not None:
                best_progress_m = max(best_progress_m, reset_progress)
            confirmed_resets[episode] = line_number
            continue

        if event == "environment_step":
            if current is None:
                raise LiveRunAuditError(f"{context}: step precedes a confirmed reset")
            global_step = _integer(
                _required(metrics, "environment_step", context),
                f"{context}.environment_step",
                minimum=1,
            )
            if global_step != expected_environment_step or record["step"] != global_step:
                raise LiveRunAuditError(
                    f"{context}: expected uninterrupted environment step "
                    f"{expected_environment_step}, got {global_step}"
                )
            expected_environment_step += 1
            episode = _integer(
                _required(metrics, "episode", context), f"{context}.episode", minimum=1
            )
            if episode != current.episode:
                raise LiveRunAuditError(
                    f"{context}: episode {episode} does not match active reset {current.episode}"
                )
            episode_step = _integer(
                _required(metrics, "episode_step", context),
                f"{context}.episode_step",
                minimum=1,
            )
            current.episode_steps += 1
            if episode_step != current.episode_steps:
                raise LiveRunAuditError(
                    f"{context}: expected episode_step {current.episode_steps}, got {episode_step}"
                )

            session_id = _integer(
                _required(metrics, "session_id", context), f"{context}.session_id"
            )
            fingerprint = _integer(
                _required(metrics, "map_uid_fingerprint", context),
                f"{context}.map_uid_fingerprint",
            )
            unique_sessions.add(session_id)
            unique_fingerprints.add(fingerprint)
            if session_id != baseline_session or fingerprint != baseline_fingerprint:
                raise LiveRunAuditError(f"{context}: live identity changed")
            sequence = _integer(
                _required(metrics, "sequence", context), f"{context}.sequence", minimum=0
            )
            if sequences and sequence <= sequences[-1]:
                raise LiveRunAuditError(f"{context}.sequence: telemetry sequence did not increase")
            sequences.append(sequence)

            progress_m = _number(
                _required(metrics, "progress_m", context), f"{context}.progress_m"
            )
            max_progress_logged = _number(
                _required(metrics, "max_progress_m", context), f"{context}.max_progress_m"
            )
            dt_s = _number(_required(metrics, "dt_s", context), f"{context}.dt_s")
            if not 0.0 <= dt_s <= 2.0:
                raise LiveRunAuditError(f"{context}.dt_s: outside reward's [0, 2] domain")
            checkpoint_count = _integer(
                _required(metrics, "checkpoint_count", context),
                f"{context}.checkpoint_count",
                minimum=0,
            )
            current.max_checkpoint_count = max(
                current.max_checkpoint_count, checkpoint_count
            )
            respawns = _integer(
                _required(metrics, "respawns", context), f"{context}.respawns", minimum=0
            )
            finished = _boolean(
                _required(metrics, "finished", context), f"{context}.finished"
            )
            offzone = _boolean(
                _required(metrics, "is_in_offzone", context), f"{context}.is_in_offzone"
            )
            projection = _mapping(
                _required(metrics, "projection", context), f"{context}.projection"
            )
            projection_off_track = _boolean(
                _required(projection, "off_track", f"{context}.projection"),
                f"{context}.projection.off_track",
            )
            projection_delta = _number(
                _required(projection, "delta_m", f"{context}.projection"),
                f"{context}.projection.delta_m",
            )
            executed = _action(
                _mapping(
                    _required(metrics, "executed_action", context),
                    f"{context}.executed_action",
                ),
                f"{context}.executed_action",
            )
            replay_action = _action(
                _mapping(
                    _required(metrics, "replay_action", context), f"{context}.replay_action"
                ),
                f"{context}.replay_action",
            )
            requested_action = _action(
                _mapping(
                    _required(metrics, "requested_action", context),
                    f"{context}.requested_action",
                ),
                f"{context}.requested_action",
            )
            for channel, (replayed, requested) in enumerate(
                zip(replay_action, requested_action, strict=True)
            ):
                _assert_close(
                    replayed,
                    requested,
                    f"{context}.replay_action channel {channel}",
                    numeric_tolerance,
                )
            observed = _rich_action(
                _mapping(_required(metrics, "rich_input", context), f"{context}.rich_input"),
                f"{context}.rich_input",
            )
            if mutually_exclusive and executed[1] > 0.0 and executed[2] > 0.0:
                raise LiveRunAuditError(f"{context}: executed pedals violate mutual exclusion")
            # The mutual-exclusion contract applies to the command sent by our controller.
            # Rich inputs are game-observed acknowledgements and can briefly overlap while
            # DirectInput releases one digital pedal and engages the other. Preserve and count
            # those observations in the report rather than erasing a scientifically relevant
            # actuator-handoff artifact by rejecting the whole run.
            if pedal_mode == "binary" and any(
                value not in {0.0, 1.0} for value in (*executed[1:], *observed[1:])
            ):
                raise LiveRunAuditError(
                    f"{context}: binary pedal mode produced a non-binary executed/rich value"
                )
            speed_mps = _number(
                _required(metrics, "speed_mps", context), f"{context}.speed_mps"
            )
            reason = _optional_reason(_required(metrics, "reason", context), f"{context}.reason")
            reward_suppressed = _boolean(
                _required(metrics, "reward_suppressed", context),
                f"{context}.reward_suppressed",
            )
            transition_accepted = _boolean(
                _required(metrics, "transition_accepted", context),
                f"{context}.transition_accepted",
            )
            actual_components = _components(
                _required(metrics, "step_reward_components", context),
                f"{context}.step_reward_components",
            )
            actual_total = _number(
                _required(metrics, "step_reward", context), f"{context}.step_reward"
            )

            raw_delta = progress_m - current.previous_arc_m
            projection_raw_delta = progress_m - current.previous_projection_arc_m
            if not _close(projection_delta, projection_raw_delta, numeric_tolerance):
                raise LiveRunAuditError(
                    f"{context}.projection.delta_m: logged {projection_delta:.17g}, "
                    f"projection arc difference is {projection_raw_delta:.17g}"
                )
            current.previous_projection_arc_m = progress_m
            current.projection_max_arc_m = max(current.projection_max_arc_m, progress_m)
            if reward_suppressed:
                suppressed_steps += 1
                for name, value in actual_components.items():
                    max_component_error = max(
                        max_component_error,
                        _assert_close(value, 0.0, f"{context}.{name}", numeric_tolerance),
                    )
                max_total_error = max(
                    max_total_error,
                    _assert_close(actual_total, 0.0, f"{context}.step_reward", numeric_tolerance),
                )
            else:
                unsuppressed_steps += 1
                clamped_delta = max(
                    -weights["max_progress_delta_m"],
                    min(weights["max_progress_delta_m"], raw_delta),
                )
                forward = max(0.0, clamped_delta)
                backward = max(0.0, -clamped_delta)
                new_max_delta = max(0.0, progress_m - current.max_arc_m)
                checkpoint_delta = max(0, checkpoint_count - current.previous_checkpoint)
                respawn_delta = max(0, respawns - current.previous_respawns)
                action_jerk = sum(
                    abs(a - b)
                    for a, b in zip(executed, current.previous_action, strict=True)
                )
                expected_components = {
                    "progress": weights["progress"] * forward,
                    "new_max_progress": weights["new_max_progress"] * new_max_delta,
                    "backward": weights["backward"] * backward,
                    "checkpoint": weights["checkpoint"] * checkpoint_delta,
                    "finish": weights["finish"]
                    if finished and not current.previous_finished
                    else 0.0,
                    "time": weights["time"] * dt_s,
                    "off_track": weights["off_track"] * dt_s
                    if projection_off_track or offzone
                    else 0.0,
                    "stuck": weights["stuck"] if reason == "stuck" else 0.0,
                    "invalid_reset": weights["invalid_reset"] * respawn_delta,
                    "control_jerk": weights["control_jerk"] * action_jerk,
                }
                for name in REWARD_COMPONENTS:
                    max_component_error = max(
                        max_component_error,
                        _assert_close(
                            actual_components[name],
                            expected_components[name],
                            f"{context}.step_reward_components.{name}",
                            numeric_tolerance,
                        ),
                    )
                    components_verified += 1
                    if name in _BONUS_COMPONENTS and actual_components[name] < -numeric_tolerance:
                        raise LiveRunAuditError(f"{context}.{name}: bonus component is negative")
                    if name in _PENALTY_COMPONENTS and actual_components[name] > numeric_tolerance:
                        raise LiveRunAuditError(f"{context}.{name}: penalty component is positive")
                expected_total = sum(expected_components.values())
                max_total_error = max(
                    max_total_error,
                    _assert_close(
                        actual_total,
                        expected_total,
                        f"{context}.step_reward",
                        numeric_tolerance,
                    ),
                )
                if raw_delta < -numeric_tolerance:
                    backward_motion_steps += 1
                    exploited = (
                        actual_components["backward"] > numeric_tolerance
                        or actual_components["progress"] > numeric_tolerance
                        or actual_components["new_max_progress"] > numeric_tolerance
                    )
                    backward_exploitation_steps += int(exploited)
                    if exploited:
                        raise LiveRunAuditError(
                            f"{context}: backward motion produced a positive progress pathway"
                        )
                current.previous_arc_m = progress_m
                current.max_arc_m = max(current.max_arc_m, progress_m)
                current.previous_checkpoint = max(current.previous_checkpoint, checkpoint_count)
                current.previous_respawns = max(current.previous_respawns, respawns)
                current.previous_finished = finished
                current.previous_action = executed

            max_total_error = max(
                max_total_error,
                _assert_close(
                    actual_total,
                    sum(actual_components.values()),
                    f"{context}.component sum",
                    numeric_tolerance,
                ),
            )
            _assert_close(
                max_progress_logged,
                current.projection_max_arc_m,
                f"{context}.max_progress_m",
                numeric_tolerance,
            )

            if transition_accepted:
                accepted_steps += 1
                current.accepted_reward += actual_total
                current.max_accepted_progress_m = max(
                    current.max_accepted_progress_m, max_progress_logged
                )
                if best_progress_m is not None:
                    best_progress_m = max(best_progress_m, max_progress_logged)
                for name in REWARD_COMPONENTS:
                    current.accepted_components[name] += actual_components[name]
            reported_episode_components = _components(
                _required(metrics, "episode_reward_components", context),
                f"{context}.episode_reward_components",
            )
            for name in REWARD_COMPONENTS:
                _assert_close(
                    reported_episode_components[name],
                    current.accepted_components[name],
                    f"{context}.episode_reward_components.{name}",
                    numeric_tolerance,
                )
            _assert_close(
                _number(_required(metrics, "episode_reward", context), f"{context}.episode_reward"),
                current.accepted_reward,
                f"{context}.episode_reward",
                numeric_tolerance,
            )
            reported_best = _number(
                _required(metrics, "best_progress_m", context), f"{context}.best_progress_m"
            )
            if best_progress_m is None:
                if reported_best + numeric_tolerance < max_progress_logged:
                    raise LiveRunAuditError(
                        f"{context}.best_progress_m: resumed best is below current progress"
                    )
                best_progress_m = reported_best
                starting_best_progress_m = reported_best
            else:
                _assert_close(
                    reported_best,
                    best_progress_m,
                    f"{context}.best_progress_m",
                    numeric_tolerance,
                )
            cumulative_records_verified += 1

            point = _StepPoint(
                step=global_step,
                episode=episode,
                episode_step=episode_step,
                reward=actual_total,
                progress_m=progress_m,
                max_progress_m=max_progress_logged,
                best_progress_m=reported_best,
                speed_mps=speed_mps,
                checkpoint_count=checkpoint_count,
                finished=finished,
                requested=requested_action,
                executed=executed,
                observed=observed,
            )
            all_steps.append(point)
            current.points.append(point)

            terminated = _boolean(
                _required(metrics, "terminated", context), f"{context}.terminated"
            )
            truncated = _boolean(
                _required(metrics, "truncated", context), f"{context}.truncated"
            )
            trusted_boundary = (terminated or truncated) and transition_accepted
            if trusted_boundary and (reason == "finish") != finished:
                raise LiveRunAuditError(
                    f"{context}: trusted finish reason and finished telemetry disagree"
                )
            local_completed_for_step = completed_episodes + int(trusted_boundary)
            local_finishes_for_step = finishes + int(
                trusted_boundary and reason == "finish"
            )
            reported_finishes = _integer(
                _required(metrics, "finishes", context), f"{context}.finishes"
            )
            if starting_finishes is None:
                starting_finishes = reported_finishes - local_finishes_for_step
                if starting_finishes < 0:
                    raise LiveRunAuditError(
                        f"{context}.finishes: below local continuation finish count"
                    )
            completed_for_step = starting_episodes_completed + local_completed_for_step
            finishes_for_step = starting_finishes + local_finishes_for_step
            _assert_close(
                _number(_required(metrics, "finish_rate", context), f"{context}.finish_rate"),
                finishes_for_step / completed_for_step if completed_for_step else 0.0,
                f"{context}.finish_rate",
                numeric_tolerance,
            )
            if reported_finishes != finishes_for_step:
                raise LiveRunAuditError(f"{context}.finishes: inconsistent cumulative count")
            if terminated or truncated:
                current.terminal_metrics = {
                    "step": global_step,
                    "reason": reason,
                    "terminated": terminated,
                    "truncated": truncated,
                    "transition_accepted": transition_accepted,
                    "progress_m": progress_m,
                    "best_progress_m": reported_best,
                    "checkpoint_count": checkpoint_count,
                }
            continue

        if event == "episode":
            if current is None or current.terminal_metrics is None:
                raise LiveRunAuditError(f"{context}: episode summary has no terminal step")
            if not current.terminal_metrics["transition_accepted"]:
                raise LiveRunAuditError(f"{context}: unsafe transition cannot complete an episode")
            episode = _integer(
                _required(metrics, "episode", context), f"{context}.episode", minimum=1
            )
            expected_episode = starting_episodes_completed + completed_episodes + 1
            if episode != expected_episode:
                raise LiveRunAuditError(f"{context}: out-of-order episode summary {episode}")
            if record["step"] != current.terminal_metrics["step"]:
                raise LiveRunAuditError(f"{context}: terminal step does not match episode summary")
            reported_steps = _integer(
                _required(metrics, "steps", context), f"{context}.steps"
            )
            if reported_steps != current.episode_steps:
                raise LiveRunAuditError(f"{context}.steps: inconsistent episode length")
            _assert_close(
                _number(_required(metrics, "reward", context), f"{context}.reward"),
                current.accepted_reward,
                f"{context}.reward",
                numeric_tolerance,
            )
            reported_components = _components(
                _required(metrics, "reward_components", context),
                f"{context}.reward_components",
            )
            for name in REWARD_COMPONENTS:
                _assert_close(
                    reported_components[name],
                    current.accepted_components[name],
                    f"{context}.reward_components.{name}",
                    numeric_tolerance,
                )
            end_progress = _number(
                _required(metrics, "end_progress_m", context), f"{context}.end_progress_m"
            )
            _assert_close(
                end_progress,
                cast(float, current.terminal_metrics["progress_m"]),
                f"{context}.end_progress_m",
                numeric_tolerance,
            )
            reported_max = _number(
                _required(metrics, "max_progress_m", context), f"{context}.max_progress_m"
            )
            _assert_close(
                reported_max,
                current.max_accepted_progress_m,
                f"{context}.max_progress_m",
                numeric_tolerance,
            )
            reason = _string(_required(metrics, "reason", context), f"{context}.reason")
            if reason != current.terminal_metrics["reason"]:
                raise LiveRunAuditError(f"{context}.reason: terminal reason mismatch")
            reported_checkpoint = _integer(
                _required(metrics, "checkpoint_count", context),
                f"{context}.checkpoint_count",
                minimum=0,
            )
            if reported_checkpoint != current.terminal_metrics["checkpoint_count"]:
                raise LiveRunAuditError(
                    f"{context}.checkpoint_count: terminal checkpoint mismatch"
                )
            completed_episodes += 1
            finished = reason == "finish"
            finishes += int(finished)
            if starting_finishes is None:
                raise LiveRunAuditError(
                    f"{context}: episode summary precedes cumulative finish initialization"
                )
            cumulative_completed = starting_episodes_completed + completed_episodes
            cumulative_finishes = starting_finishes + finishes
            expected_finish_rate = cumulative_finishes / cumulative_completed
            _assert_close(
                _number(_required(metrics, "finish_rate", context), f"{context}.finish_rate"),
                expected_finish_rate,
                f"{context}.finish_rate",
                numeric_tolerance,
            )
            episode_points.append(
                _EpisodePoint(
                    episode=episode,
                    active_episode=current.episode,
                    terminal_step=cast(int, current.terminal_metrics["step"]),
                    steps=current.episode_steps,
                    reward=current.accepted_reward,
                    mean_progress_m=fmean(point.progress_m for point in current.points),
                    max_progress_m=reported_max,
                    best_progress_m=_number(
                        _required(metrics, "best_progress_m", context),
                        f"{context}.best_progress_m",
                    ),
                    reset_checkpoint_count=current.reset_checkpoint_count,
                    max_checkpoint_count=current.max_checkpoint_count,
                    checkpoint_reached=(
                        current.max_checkpoint_count > current.reset_checkpoint_count
                    ),
                    finished=finished,
                    finish_rate=expected_finish_rate,
                    reason=reason,
                )
            )
            continue

    if sorted(requested_resets) != list(
        range(first_started_episode, first_started_episode + len(requested_resets))
    ):
        raise LiveRunAuditError(
            "reset episode numbers are not consecutive from the run's starting offset"
        )
    if requested_resets.keys() != confirmed_resets.keys():
        raise LiveRunAuditError("every reset request must have exactly one confirmation")
    if optimizer_updates and optimizer_updates != list(
        range(
            starting_training_updates + 1,
            starting_training_updates + len(optimizer_updates) + 1,
        )
    ):
        raise LiveRunAuditError(
            "optimizer update counters are not consecutive from the run's starting offset"
        )
    if backward_exploitation_steps:
        raise LiveRunAuditError("positive backward exploitation was detected")

    run_end = _mapping(records[-1]["metrics"], "run_end.metrics")
    run_end_steps = _integer(
        _required(run_end, "environment_steps", "run_end.metrics"),
        "run_end.metrics.environment_steps",
        minimum=0,
    )
    if run_end_steps != starting_environment_steps + len(all_steps):
        raise LiveRunAuditError("run_end.environment_steps does not match JSONL step history")
    run_end_completed = _integer(
        _required(run_end, "episodes_completed", "run_end.metrics"),
        "run_end.metrics.episodes_completed",
        minimum=0,
    )
    if run_end_completed != starting_episodes_completed + completed_episodes:
        raise LiveRunAuditError("run_end.episodes_completed does not match episode summaries")
    run_end_started = _integer(
        _required(run_end, "episodes_started", "run_end.metrics"),
        "run_end.metrics.episodes_started",
        minimum=0,
    )
    if run_end_started != starting_episodes_started + len(confirmed_resets):
        raise LiveRunAuditError("run_end.episodes_started does not match confirmed resets")
    run_end_resets = _integer(
        _required(run_end, "automatic_resets", "run_end.metrics"),
        "run_end.metrics.automatic_resets",
        minimum=0,
    )
    starting_automatic_resets = run_end_resets - len(confirmed_resets)
    if starting_automatic_resets < 0:
        raise LiveRunAuditError("run_end.automatic_resets does not match confirmed resets")
    run_end_updates = _integer(
        _required(run_end, "training_updates", "run_end.metrics"),
        "run_end.metrics.training_updates",
        minimum=0,
    )
    if run_end_updates != starting_training_updates + len(optimizer_updates):
        raise LiveRunAuditError("run_end.training_updates does not match optimizer events")

    episode_windows: list[dict[str, Any]] = []
    pooled_early: list[_StepPoint] = []
    pooled_later: list[_StepPoint] = []
    for episode in sorted(states):
        points = states[episode].points
        early = points[:window_steps]
        later = points[-window_steps:]
        pooled_early.extend(early)
        pooled_later.extend(later)
        episode_windows.append(
            {
                "episode": episode,
                "completed": states[episode].terminal_metrics is not None
                and any(point.active_episode == episode for point in episode_points),
                "early": _window_summary(early, control_tolerance),
                "later": _window_summary(later, control_tolerance),
            }
        )

    controls = _control_summary(all_steps, control_tolerance)
    actor_change_l1 = _number(
        _required(run_end, "actor_parameter_change_l1", "run_end.metrics"),
        "run_end.metrics.actor_parameter_change_l1",
    )
    actor_change_max = _number(
        _required(run_end, "actor_parameter_change_max_abs", "run_end.metrics"),
        "run_end.metrics.actor_parameter_change_max_abs",
    )
    actor_changed = _boolean(
        _required(run_end, "actor_parameters_changed", "run_end.metrics"),
        "run_end.metrics.actor_parameters_changed",
    )
    if actor_changed != (actor_change_l1 > 0.0):
        raise LiveRunAuditError("run_end actor-parameter change flag is inconsistent")

    maximum_checkpoint_delta = max(
        (
            state.max_checkpoint_count - state.reset_checkpoint_count
            for state in states.values()
        ),
        default=0,
    )
    if checkpoint_label_count is not None and maximum_checkpoint_delta > checkpoint_label_count:
        raise LiveRunAuditError(
            "observed checkpoint counter increase exceeds supplied checkpoint_label_count"
        )
    step_window_bounds = _three_step_windows(
        starting_environment_steps + 1, run_end_steps
    )
    phase_episode_cohorts: dict[str, list[_EpisodePoint]] = {}
    phase_windows: dict[str, dict[str, Any]] = {}
    for name, (first_step, last_step) in zip(
        ("early", "middle", "late"), step_window_bounds, strict=True
    ):
        cohort = [
            episode
            for episode in episode_points
            if first_step <= episode.terminal_step <= last_step
        ]
        phase_episode_cohorts[name] = cohort
        phase_windows[name] = _phase_window_summary(
            cohort,
            [point for point in all_steps if first_step <= point.step <= last_step],
            first_step,
            last_step,
            set(confirmed_resets),
            run_end_steps,
            checkpoint_label_count,
        )
    optimizer_metric_summaries = {
        name: _optimizer_metric_summary(optimizer_points, name)
        for name in _OPTIMIZER_METRICS
    }
    partial_states = [
        state for state in states.values() if state.terminal_metrics is None
    ]
    if len(partial_states) > 1:
        raise LiveRunAuditError("more than one incomplete episode remains at run end")
    partial_episode: dict[str, Any]
    if partial_states:
        partial = partial_states[0]
        partial_episode = {
            "available": True,
            "excluded_from_completed_episode_statistics": True,
            "steps_included_in_equal_step_action_windows": True,
            "episode": partial.episode,
            "steps": partial.episode_steps,
            "max_progress_m": partial.max_accepted_progress_m,
            "reward": partial.accepted_reward,
            "max_checkpoint_count": partial.max_checkpoint_count,
            "checkpoint_reached": (
                partial.max_checkpoint_count > partial.reset_checkpoint_count
            ),
            "action_statistics": _phase_action_summary(partial.points),
        }
    else:
        partial_episode = {
            "available": False,
            "reason": "the run ended on a completed episode boundary",
            "excluded_from_completed_episode_statistics": True,
            "steps_included_in_equal_step_action_windows": True,
        }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "audit_status": "passed",
        "run_dir": str(resolved),
        "run_id": manifest_run_id,
        "event_counts": dict(sorted(event_counts.items())),
        "identity": {
            "expected_map_uid_fingerprint": expected_fingerprint,
            "baseline_session_id": baseline_session,
            "session_ids": sorted(unique_sessions),
            "map_uid_fingerprints": sorted(unique_fingerprints),
            "stable": len(unique_sessions) == 1 and len(unique_fingerprints) == 1,
            "first_sequence": sequences[0],
            "last_sequence": sequences[-1],
            "strictly_increasing_sequences": True,
        },
        "reward_audit": {
            "reward_components": list(REWARD_COMPONENTS),
            "unsuppressed_steps_verified": unsuppressed_steps,
            "suppressed_zero_steps_verified": suppressed_steps,
            "component_values_verified": components_verified,
            "step_totals_verified": len(all_steps),
            "episode_cumulative_records_verified": cumulative_records_verified,
            "episode_summaries_verified": len(episode_points),
            "maximum_absolute_component_error": max_component_error,
            "maximum_absolute_total_error": max_total_error,
            "component_signs_verified": True,
            "backward_motion_steps": backward_motion_steps,
            "backward_exploitation_steps": backward_exploitation_steps,
            "no_positive_backward_exploitation": backward_exploitation_steps == 0,
        },
        "controls": controls,
        "episodes": {
            "started": len(confirmed_resets),
            "completed": completed_episodes,
            "finishes": finishes,
            "finish_rate": finishes / completed_episodes if completed_episodes else 0.0,
            "accepted_transitions": accepted_steps,
            "automatic_resets": len(confirmed_resets),
            "starting_episodes_started": starting_episodes_started,
            "starting_episodes_completed": starting_episodes_completed,
            "starting_finishes": starting_finishes,
            "starting_automatic_resets": starting_automatic_resets,
            "cumulative_episodes_started": run_end_started,
            "cumulative_episodes_completed": run_end_completed,
            "cumulative_finishes": (starting_finishes or 0) + finishes,
            "cumulative_automatic_resets": run_end_resets,
            "summaries": [
                {
                    "episode": point.episode,
                    "active_episode": point.active_episode,
                    "terminal_step": point.terminal_step,
                    "steps": point.steps,
                    "reward": point.reward,
                    "mean_progress_m": point.mean_progress_m,
                    "max_progress_m": point.max_progress_m,
                    "best_progress_m": point.best_progress_m,
                    "reset_checkpoint_count": point.reset_checkpoint_count,
                    "max_checkpoint_count": point.max_checkpoint_count,
                    "checkpoint_reached": point.checkpoint_reached,
                    "finished": point.finished,
                    "finish_rate": point.finish_rate,
                    "reason": point.reason,
                }
                for point in episode_points
            ],
        },
        "early_later_windows": {
            "window_steps_per_episode": window_steps,
            "pooled_early": _window_summary(pooled_early, control_tolerance),
            "pooled_later": _window_summary(pooled_later, control_tolerance),
            "by_episode": episode_windows,
        },
        "phase2_learning": {
            "population": (
                "equal environment-step windows; distribution statistics use completed "
                "episodes assigned by terminal step; any final partial episode is excluded"
            ),
            "window_partition": (
                "three contiguous equal-environment-step windows; remainder steps are "
                "assigned early then middle"
            ),
            "window_environment_step_bounds": {
                name: {"first": bounds[0], "last": bounds[1]}
                for name, bounds in zip(
                    ("early", "middle", "late"), step_window_bounds, strict=True
                )
            },
            "completed_episode_count": len(episode_points),
            "window_episode_counts": {
                name: len(cohort) for name, cohort in phase_episode_cohorts.items()
            },
            "windows": phase_windows,
            "partial_episode": partial_episode,
            "milestone_step_basis": "cumulative environment_step recorded in the artifact",
            "milestones": _first_crossing_summary(all_steps),
            "rolling_episode_width": rolling_episode_width,
            "rolling_episode_series": _rolling_episode_series(
                episode_points, rolling_episode_width, checkpoint_label_count
            ),
            "metric_availability": {
                "episode_progress": {
                    "available": bool(episode_points),
                    "basis": "verified per-episode maximum centerline arc length",
                },
                "checkpoint_reach_rate": {
                    "available": bool(episode_points)
                    and checkpoint_label_count is not None
                    and checkpoint_label_count > 0,
                    **(
                        {
                            "basis": (
                                "verified telemetry checkpoint_count increase from reset "
                                "baseline"
                            )
                        }
                        if checkpoint_label_count is not None
                        and checkpoint_label_count > 0
                        and episode_points
                        else {
                            "reason": (
                                "not applicable: the verified map has zero intermediate "
                                "checkpoints"
                                if checkpoint_label_count == 0
                                else "verified checkpoint topology or completed episodes "
                                "are unavailable"
                            )
                        }
                    ),
                },
                "checkpoint_topology": {
                    "available": checkpoint_label_count is not None,
                    **(
                        {
                            "checkpoint_label_count": checkpoint_label_count,
                            "source": "explicit verified audit input",
                        }
                        if checkpoint_label_count is not None
                        else {
                            "reason": (
                                "the run manifest does not embed the map's total labeled-"
                                "checkpoint topology; supply a separately verified count"
                            )
                        }
                    ),
                },
                **{
                    name: {
                        "available": summary["available"],
                        **(
                            {"reason": summary["reason"]}
                            if not summary["available"]
                            else {"samples": summary["samples"]}
                        ),
                    }
                    for name, summary in optimizer_metric_summaries.items()
                },
            },
            "optimizer_metrics": optimizer_metric_summaries,
        },
        "training": {
            "resumed": resumed,
            "starting_environment_steps": starting_environment_steps,
            "environment_steps": len(all_steps),
            "cumulative_environment_steps": run_end_steps,
            "starting_training_updates": starting_training_updates,
            "optimizer_updates": len(optimizer_updates),
            "cumulative_optimizer_updates": run_end_updates,
            "starting_best_progress_m": starting_best_progress_m,
            "actor_parameter_change_l1": actor_change_l1,
            "actor_parameter_change_max_abs": actor_change_max,
            "actor_parameters_changed": actor_changed,
            "stopped_reason": _string(
                _required(run_end, "stopped_reason", "run_end.metrics"),
                "run_end.metrics.stopped_reason",
            ),
            "neutralization_attempted": _boolean(
                _required(run_end, "neutralization_attempted", "run_end.metrics"),
                "run_end.metrics.neutralization_attempted",
            ),
        },
    }
    return LiveRunAudit(
        summary,
        tuple(all_steps),
        tuple(episode_points),
        tuple(optimizer_points),
    )


def write_report_json(audit: LiveRunAudit, path: str | Path) -> Path:
    """Write the verified machine-readable summary."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(audit.summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def _rolling_mean(values: list[float], width: int) -> list[float]:
    result: list[float] = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= width:
            running -= values[index - width]
        result.append(running / min(index + 1, width))
    return result


def write_report_svg(audit: LiveRunAudit, path: str | Path) -> Path:
    """Render a dependency-free Phase 2 SVG from already-verified report data."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    width = 1200
    height = 2010
    left = 82.0
    right = 1168.0
    panel_height = 160.0
    panel_gap = 52.0
    top = 90.0
    plot_width = right - left
    colors = ("#2878b5", "#e07a1f", "#2a9d66", "#8b5cf6")
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfcfe"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#172033}'
        '.title{font-size:22px;font-weight:600}.panel{font-size:15px;font-weight:600}'
        '.tick{font-size:11px;fill:#5c667a}.legend{font-size:11px}</style>',
        f'<text x="{left}" y="34" class="title">Verified live RL run: '
        f'{html.escape(cast(str, audit.summary["run_id"]))}</text>',
        f'<text x="{left}" y="56" class="tick">Rewards are mechanically recomputed; '
        "phase windows use completed episodes only; unavailable metrics are labeled.</text>",
    ]

    def panel(
        index: int,
        title: str,
        series: list[tuple[str, list[tuple[float, float]], str]],
        x_label: str,
        empty_message: str = "Metric unavailable in this run artifact",
    ) -> None:
        y_top = top + index * (panel_height + panel_gap)
        y_bottom = y_top + panel_height
        all_points = [point for _, points, _ in series for point in points]
        if not all_points:
            svg.append(
                f'<text x="{left}" y="{y_top + 20}" class="panel">'
                f"{html.escape(title)}</text>"
            )
            svg.append(
                f'<text x="{left}" y="{y_top + 60}" class="tick">'
                f"{html.escape(empty_message)}</text>"
            )
            return
        xs = [point[0] for point in all_points]
        ys = [point[1] for point in all_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        if _close(x_min, x_max, 1e-15):
            x_min -= 0.5
            x_max += 0.5
        if _close(y_min, y_max, 1e-15):
            padding = max(1.0, abs(y_min) * 0.1)
            y_min -= padding
            y_max += padding
        else:
            padding = (y_max - y_min) * 0.08
            y_min -= padding
            y_max += padding

        def sx(value: float) -> float:
            return left + (value - x_min) / (x_max - x_min) * plot_width

        def sy(value: float) -> float:
            return y_bottom - (value - y_min) / (y_max - y_min) * panel_height

        svg.extend(
            [
                f'<text x="{left}" y="{y_top - 8}" class="panel">{html.escape(title)}</text>',
                f'<line x1="{left}" y1="{y_bottom}" x2="{right}" '
                f'y2="{y_bottom}" stroke="#b8c1d1"/>',
                f'<line x1="{left}" y1="{y_top}" x2="{left}" y2="{y_bottom}" stroke="#b8c1d1"/>',
                f'<text x="{left - 8}" y="{y_top + 4}" text-anchor="end" '
                f'class="tick">{y_max:.3g}</text>',
                f'<text x="{left - 8}" y="{y_bottom + 4}" text-anchor="end" '
                f'class="tick">{y_min:.3g}</text>',
                f'<text x="{left}" y="{y_bottom + 18}" class="tick">{x_min:.3g}</text>',
                f'<text x="{right}" y="{y_bottom + 18}" text-anchor="end" '
                f'class="tick">{x_max:.3g} {html.escape(x_label)}</text>',
            ]
        )
        legend_x = right
        for legend_index, (label, points, color) in enumerate(reversed(series)):
            coordinates = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in points)
            if len(points) == 1:
                svg.append(
                    f'<circle cx="{sx(points[0][0]):.2f}" cy="{sy(points[0][1]):.2f}" '
                    f'r="3" fill="{color}"/>'
                )
            else:
                svg.append(
                    f'<polyline points="{coordinates}" fill="none" stroke="{color}" '
                    'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
                )
            offset = legend_index * 145
            svg.append(
                f'<text x="{legend_x - offset}" y="{y_top + 13}" text-anchor="end" '
                f'class="legend" fill="{color}">{html.escape(label)}</text>'
            )

    phase2 = _mapping(audit.summary["phase2_learning"], "phase2_learning")
    rolling = cast(
        list[dict[str, Any]],
        _sequence(phase2["rolling_episode_series"], "rolling_episode_series"),
    )
    metric_availability = _mapping(
        phase2["metric_availability"], "phase2_learning.metric_availability"
    )
    checkpoint_availability = _mapping(
        metric_availability["checkpoint_reach_rate"],
        "phase2_learning.metric_availability.checkpoint_reach_rate",
    )
    checkpoint_available = _boolean(
        checkpoint_availability["available"],
        "phase2_learning.metric_availability.checkpoint_reach_rate.available",
    )
    panel(
        0,
        "1. Progress vs environment step",
        [
            (
                "current progress (m)",
                [(float(point.step), point.progress_m) for point in audit.steps],
                "#9aa5b5",
            ),
            (
                "episode max (m)",
                [(float(point.step), point.max_progress_m) for point in audit.steps],
                colors[0],
            ),
            (
                "run best (m)",
                [(float(point.step), point.best_progress_m) for point in audit.steps],
                colors[2],
            ),
        ],
        "environment step",
    )
    panel(
        1,
        "2. Rolling completed-episode max progress",
        [
            (
                "rolling mean (m)",
                [
                    (
                        _number(point["terminal_environment_step"], "rolling.step"),
                        _number(point["mean_max_progress_m"], "rolling.mean"),
                    )
                    for point in rolling
                ],
                colors[1],
            ),
            (
                "rolling median (m)",
                [
                    (
                        _number(point["terminal_environment_step"], "rolling.step"),
                        _number(point["median_max_progress_m"], "rolling.median"),
                    )
                    for point in rolling
                ],
                colors[3],
            ),
            (
                "rolling best (m)",
                [
                    (
                        _number(point["terminal_environment_step"], "rolling.step"),
                        _number(point["best_max_progress_m"], "rolling.best"),
                    )
                    for point in rolling
                ],
                colors[2],
            ),
        ],
        "environment step",
        "No completed episodes",
    )
    panel(
        2,
        "3. Episode reward",
        [
            (
                "episode reward",
                [(float(point.terminal_step), point.reward) for point in audit.episodes],
                colors[0],
            ),
            (
                "rolling mean reward",
                [
                    (
                        _number(point["terminal_environment_step"], "rolling.step"),
                        _number(point["mean_episode_reward"], "rolling.reward"),
                    )
                    for point in rolling
                ],
                colors[2],
            ),
        ],
        "environment step",
        "No completed episodes",
    )
    panel(
        3,
        "4. Episode length",
        [
            (
                "steps",
                [(float(point.terminal_step), float(point.steps)) for point in audit.episodes],
                colors[3],
            )
        ],
        "environment step",
        "No completed episodes",
    )
    cumulative_checkpoint_rate = (
        [
            (
                float(point.terminal_step),
                sum(item.checkpoint_reached for item in audit.episodes[: index + 1])
                / (index + 1),
            )
            for index, point in enumerate(audit.episodes)
        ]
        if checkpoint_available
        else []
    )
    panel(
        4,
        "5. Checkpoint reach rate",
        [
            (
                "rolling reach rate",
                (
                    [
                        (
                            _number(point["terminal_environment_step"], "rolling.step"),
                            _number(
                                point["checkpoint_reach_rate"], "rolling.checkpoint"
                            ),
                        )
                        for point in rolling
                    ]
                    if checkpoint_available
                    else []
                ),
                colors[2],
            ),
            ("cumulative reach rate", cumulative_checkpoint_rate, colors[0]),
        ],
        "environment step",
        (
            "No completed episodes"
            if checkpoint_available
            else _string(checkpoint_availability["reason"], "checkpoint reason")
        ),
    )

    def optimizer_series(metric: str) -> list[tuple[_OptimizerPoint, float]]:
        return [
            (point, cast(float, value))
            for point in audit.optimizer_updates
            if (value := getattr(point, metric)) is not None
        ]

    def optimizer_panel(index: int, title: str, metric: str, color: str) -> None:
        values = optimizer_series(metric)
        raw = [(float(point.update), value) for point, value in values]
        smoothed = _rolling_mean([value for _, value in values], 100)
        panel(
            index,
            title,
            [
                (metric.replace("_", " "), raw, "#9aa5b5"),
                (
                    "100-update mean",
                    [
                        (float(point.update), value)
                        for (point, _), value in zip(values, smoothed, strict=True)
                    ],
                    color,
                ),
            ],
            "optimizer update",
        )

    optimizer_panel(5, "6. Actor loss", "actor_loss", colors[1])
    optimizer_panel(6, "7. Critic loss", "critic_loss", colors[0])
    optimizer_panel(7, "8. Policy entropy", "policy_entropy", colors[3])
    optimizer_panel(8, "9. Entropy temperature (alpha)", "entropy_alpha", colors[2])
    svg.append("</svg>")
    destination.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return destination
