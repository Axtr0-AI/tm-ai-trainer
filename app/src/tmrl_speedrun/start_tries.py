"""Training laps that begin another way: random pedals for a lap's first moments.

A league's driver is kept nearly free of randomness so that it can be refined, and then it
never again tries anything else where it is sure of itself. A lap's first decisions are
such a place, and one every lap passes. On Fall 2026 - 01 (2026-11-20) two separate
leagues held brake and gas together for their first two decisions with 100.0 % certainty,
on every kind of start, at 0.13 s a lap. Taking the brake off for one or two decisions
gained nothing, because the driver braked on the next one instead; only four decisions in
a row without it were faster, and the driver never drove those, so the learner never saw
what they are worth.

So in a share of a car's training laps the pedals of the first decisions are held at one
choice picked at random (coast, gas, brake or both) for a random number of decisions. The
steering stays the driver's. What is driven is what is recorded, so the learner sees what
each beginning leads to and decides for itself. Test laps are never touched, no choice is
preferred, and nothing here knows any map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tmrl_speedrun.types import Action

# (throttle, brake): coast, full throttle, brake, and both.
PEDAL_CHOICES = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
# The longest a beginning is held: 8 decisions are 0.4 s at 20 decisions a second.
MAX_DECISIONS = 8
# The share of a car's training laps that begin this way unless the league says otherwise.
DEFAULT_SHARE = 0.2


@dataclass(frozen=True, slots=True)
class StartTry:
    """One lap's beginning: the pedals held, and for how many decisions."""

    throttle: float
    brake: float
    decisions: int

    def apply(self, action: Action, decision: int) -> Action:
        """The action to drive at this decision of the lap (0 is the first)."""

        if decision >= self.decisions:
            return action
        return Action(action.steering, self.throttle, self.brake)

    def record(self) -> list[float]:
        return [self.throttle, self.brake, float(self.decisions)]


class StartTries:
    """Picks, lap by lap, whether a training lap begins with other pedals and which."""

    def __init__(self, seed: int, share: float, max_decisions: int = MAX_DECISIONS) -> None:
        if not 0.0 < share <= 1.0:
            raise ValueError("the share of laps that begin another way is above 0, up to 1")
        if isinstance(max_decisions, bool) or max_decisions < 1:
            raise ValueError("a beginning is held for at least one decision")
        self.share = float(share)
        self.max_decisions = int(max_decisions)
        self._random = np.random.default_rng(seed)
        self.laps = 0

    def new_lap(self) -> StartTry | None:
        """This lap's beginning, or ``None`` for a lap the driver begins itself."""

        if float(self._random.random()) >= self.share:
            return None
        throttle, brake = PEDAL_CHOICES[int(self._random.integers(len(PEDAL_CHOICES)))]
        decisions = int(self._random.integers(1, self.max_decisions + 1))
        self.laps += 1
        return StartTry(throttle, brake, decisions)
