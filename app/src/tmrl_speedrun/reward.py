"""Stationary, component-logged reward based on legal ordered progress and real time."""

from __future__ import annotations

from dataclasses import dataclass

from tmrl_speedrun.config import RewardConfig
from tmrl_speedrun.progress import Projection
from tmrl_speedrun.types import Action, TelemetryFrame

REWARD_COMPONENTS = (
    "progress",
    "new_max_progress",
    "backward",
    "checkpoint",
    "finish",
    "time",
    "off_track",
    "stuck",
    "invalid_reset",
    "control_jerk",
)


@dataclass(frozen=True, slots=True)
class RewardResult:
    total: float
    components: dict[str, float]


class RewardCalculator:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self.reset()

    def reset(
        self,
        *,
        initial_arc_m: float = 0.0,
        checkpoint_count: int = 0,
        respawns: int = 0,
    ) -> None:
        self.previous_arc_m = initial_arc_m
        self.max_arc_m = initial_arc_m
        self.previous_checkpoint = checkpoint_count
        self.previous_respawns = respawns
        self.previous_finished = False
        self.previous_action = Action.neutral()

    def step(
        self,
        frame: TelemetryFrame,
        projection: Projection,
        action: Action,
        dt_s: float,
        *,
        stuck: bool = False,
    ) -> RewardResult:
        if dt_s < 0 or dt_s > 2.0:
            raise ValueError(f"invalid reward dt {dt_s}")
        raw_delta = projection.arc_length_m - self.previous_arc_m
        delta = max(
            -self.config.max_progress_delta_m,
            min(self.config.max_progress_delta_m, raw_delta),
        )
        forward = max(0.0, delta)
        backward = max(0.0, -delta)
        new_max_delta = max(0.0, projection.arc_length_m - self.max_arc_m)
        checkpoint_delta = max(0, frame.checkpoint_count - self.previous_checkpoint)
        respawn_delta = max(0, frame.respawns - self.previous_respawns)
        action_jerk = sum(
            abs(a - b)
            for a, b in zip(action.as_tuple(), self.previous_action.as_tuple(), strict=True)
        )

        components = {
            "progress": self.config.progress_per_m * forward,
            "new_max_progress": self.config.new_max_progress_per_m * new_max_delta,
            "backward": self.config.backward_per_m * backward,
            "checkpoint": self.config.checkpoint * checkpoint_delta,
            "finish": self.config.finish
            if frame.finished and not self.previous_finished
            else 0.0,
            "time": self.config.time_per_s * dt_s,
            "off_track": self.config.off_track_per_s * dt_s
            if projection.off_track or frame.is_in_offzone
            else 0.0,
            "stuck": self.config.stuck if stuck else 0.0,
            "invalid_reset": self.config.invalid_reset * respawn_delta,
            "control_jerk": self.config.control_jerk * action_jerk,
        }
        if tuple(components) != REWARD_COMPONENTS:
            raise AssertionError("reward component schema changed")

        self.previous_arc_m = projection.arc_length_m
        self.max_arc_m = max(self.max_arc_m, projection.arc_length_m)
        self.previous_checkpoint = max(self.previous_checkpoint, frame.checkpoint_count)
        self.previous_respawns = max(self.previous_respawns, frame.respawns)
        self.previous_finished = frame.finished
        self.previous_action = action
        return RewardResult(total=sum(components.values()), components=components)

