from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from tmrl_speedrun.types import Action

LEGACY_NET_PEDALS_V1 = "legacy_net_pedals_v1"
INDEPENDENT_PEDALS_V2 = "independent_pedals_v2"
CONTROLLER_PEDAL_SEMANTICS = frozenset({LEGACY_NET_PEDALS_V1, INDEPENDENT_PEDALS_V2})


def validate_controller_pedal_semantics(pedal_semantics: str) -> None:
    if pedal_semantics not in CONTROLLER_PEDAL_SEMANTICS:
        raise ValueError(f"unsupported controller pedal semantics {pedal_semantics!r}")


def clip_controller_action(action: Action, pedal_semantics: str) -> Action:
    """Apply the versioned physical-controller contract, not another policy projection.

    Historical controllers subtracted the smaller pedal from the larger one. Retain that
    explicit legacy contract for old lineages, while new independent-pedal lineages preserve
    the action already projected/rate-limited by the environment (including gas plus brake).
    """

    validate_controller_pedal_semantics(pedal_semantics)
    return action.clipped(mutually_exclusive_pedals=pedal_semantics == LEGACY_NET_PEDALS_V1)


class Controller(ABC):
    @abstractmethod
    def apply(self, action: Action) -> None:
        raise NotImplementedError

    @abstractmethod
    def neutral(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.neutral()

    def __enter__(self) -> Controller:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(slots=True)
class RecordingController(Controller):
    last_action: Action = field(default_factory=Action.neutral)
    actions: list[Action] = field(default_factory=list)
    pedal_semantics: str = LEGACY_NET_PEDALS_V1

    def __post_init__(self) -> None:
        validate_controller_pedal_semantics(self.pedal_semantics)

    def apply(self, action: Action) -> None:
        self.last_action = clip_controller_action(action, self.pedal_semantics)
        self.actions.append(self.last_action)

    def neutral(self) -> None:
        self.apply(Action.neutral())


class ActionRateLimiter:
    def __init__(
        self,
        steering_rate_per_s: float,
        pedal_rate_per_s: float,
        *,
        mutually_exclusive_pedals: bool = True,
        pedal_mode: str = "analog",
        pedal_activation_threshold: float = 0.0,
    ) -> None:
        if steering_rate_per_s <= 0 or pedal_rate_per_s <= 0:
            raise ValueError("action rate limits must be positive")
        self.steering_rate_per_s = steering_rate_per_s
        self.pedal_rate_per_s = pedal_rate_per_s
        self.mutually_exclusive_pedals = mutually_exclusive_pedals
        if pedal_mode not in {"analog", "binary"}:
            raise ValueError("pedal_mode must be 'analog' or 'binary'")
        if not 0.0 <= pedal_activation_threshold <= 1.0:
            raise ValueError("pedal_activation_threshold must be in [0, 1]")
        if pedal_mode == "binary" and pedal_activation_threshold <= 0.0:
            raise ValueError("binary pedals require a positive activation threshold")
        self.pedal_mode = pedal_mode
        self.pedal_activation_threshold = pedal_activation_threshold
        self.previous = Action.neutral()

    def reset(self) -> None:
        self.previous = Action.neutral()

    @staticmethod
    def _move(current: float, target: float, maximum_delta: float) -> float:
        return current + max(-maximum_delta, min(maximum_delta, target - current))

    def apply(self, requested: Action, dt_s: float) -> Action:
        if dt_s < 0 or dt_s > 1:
            raise ValueError(f"invalid action dt {dt_s}")
        target = requested.clipped(self.mutually_exclusive_pedals)
        if self.pedal_mode == "binary":
            target = Action(
                target.steering,
                float(target.throttle >= self.pedal_activation_threshold),
                float(target.brake >= self.pedal_activation_threshold),
            )
        result = Action(
            self._move(
                self.previous.steering,
                target.steering,
                self.steering_rate_per_s * dt_s,
            ),
            self._move(
                self.previous.throttle,
                target.throttle,
                self.pedal_rate_per_s * dt_s,
            ),
            self._move(
                self.previous.brake,
                target.brake,
                self.pedal_rate_per_s * dt_s,
            ),
        ).clipped(self.mutually_exclusive_pedals)
        self.previous = result
        return result
