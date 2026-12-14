"""Joining two TAS laps by following the faster one's path a few ticks early (Auto TAS's
fourth step, tools/auto_tas.py).

Lap A is ahead somewhere early (the driven beam's lap: the AI's network found a better
launch and a shorter corner). Lap B is the best TAS, with a finish found by TICK's brute
force. Copying B's inputs onto A does not work: a shortcut like Jingle's drift into the finish
gate is a knife edge (2026-12-07: one tick of steering moved by 1/127 at 12.0 s and B never
finds it again), and A's car is never exactly where B's was.

So A follows B's path instead. From where A is ahead while on B's line (``lead_profile``,
``plan_follows``), every ``step_ticks`` TICK's optimizer (``MatchVehicleState``) changes the
inputs since the step before so that ``lead`` ticks early the car is where B is: B's position,
rotation and velocity. B's own inputs follow each step, moved ``lead`` ticks earlier
(``splice``). The steps' laps that finish are close to B's path with a lead; TICK's finish
search repairs their touchy end (tools/auto_tas.py). On Jingle this made 15.652 s (lead 3 from
12.9 s) and then 15.645 s (lead 4 from 10.75 s) out of the 15.658 s TAS.

Only TAS: what it makes is kept apart from the AI and never trained on.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .brute_force import TICK_MS, BruteForceError, LapInputs, TickDriver, input_text

# ---------------------------------------------------------------- where A is ahead


@dataclass(frozen=True, slots=True)
class LeadPoint:
    """At B's tick ``tick``: how many ticks sooner A gets to B's place (``lead``, to a
    fraction of a tick), and how far from it A passes (``off_m``)."""

    tick: int
    lead: float
    off_m: float


def lead_profile(
    a_positions: Sequence[Sequence[float]],
    b_positions: Sequence[Sequence[float]],
    *,
    every: int = 5,
    reach: int = 15,
) -> list[LeadPoint]:
    """A's lead on B along B's lap, every ``every`` of B's ticks, from where each car is
    after each tick from the race start. A lead of more than ``reach`` ticks either way is
    not looked for (such a point is left out)."""

    a = np.asarray(a_positions, dtype=float)
    b = np.asarray(b_positions, dtype=float)
    found: list[LeadPoint] = []
    if len(a) < 2 or not len(b):
        return found
    for tick in range(0, min(len(b), len(a)) - 1, max(1, every)):
        low, high = max(0, tick - reach), min(len(a) - 2, tick + reach)
        gaps = np.linalg.norm(a[low : high + 1] - b[tick], axis=1)
        at = low + int(np.argmin(gaps))
        if (at == low and low > 0) or (at == high and high < len(a) - 2):
            continue  # the nearest is at the edge of the reach: the lead is bigger than that
        step = a[at + 1] - a[at]
        size = float(np.dot(step, step))
        part = 0.0 if size < 1e-9 else float(np.dot(b[tick] - a[at], step) / size)
        found.append(LeadPoint(tick, tick - at - max(-1.0, min(1.0, part)), float(gaps.min())))
    return found


@dataclass(frozen=True, slots=True)
class FollowPlan:
    """Follow B from its tick ``start`` on, ``lead`` ticks early."""

    start: int
    lead: int


def plan_follows(
    profile: Sequence[LeadPoint],
    finish_tick: int,
    *,
    on_line_m: float = 1.0,
    room_ticks: int = 150,
) -> list[FollowPlan]:
    """The follows worth trying, the likeliest first.

    Only points where A passes within ``on_line_m`` of B's place, at least ``room_ticks``
    before B's finish. Where A is furthest ahead it follows one tick less early than its lead
    there (Jingle: lead 5.2 at 10.75 s, followed 4 early: 15.645 s; 5 early crashed); from the
    last such point it follows its lead there, rounded (Jingle: 2.8 at 12.9 s, followed 3
    early: 15.652 s); then two ticks less from the furthest point. None at all when A is never
    two ticks ahead on B's line."""

    usable = [
        point
        for point in profile
        if point.off_m <= on_line_m and point.tick <= finish_tick - room_ticks
    ]
    if not usable:
        return []
    furthest = max(usable, key=lambda point: (point.lead, -point.tick))
    last = max(usable, key=lambda point: point.tick)
    if furthest.lead < 2.0:
        return []
    plans = [
        FollowPlan(furthest.tick, int(np.floor(furthest.lead)) - 1),
        FollowPlan(last.tick, round(last.lead)),
        FollowPlan(furthest.tick, int(np.floor(furthest.lead)) - 2),
    ]
    kept: list[FollowPlan] = []
    for plan in plans:
        if plan.lead >= 1 and plan not in kept:
            kept.append(plan)
    return kept


def splice(lap: LapInputs, b: LapInputs, tick: int, lead: int) -> LapInputs:
    """``lap``'s inputs through ``tick``, then B's own inputs ``lead`` ticks early (B's last
    inputs held on past its end)."""

    ticks = max(tick + 1, b.ticks - lead)
    own = np.minimum(np.arange(tick + 1), lap.ticks - 1)
    theirs = np.clip(np.arange(tick + 1, ticks) + lead, 0, b.ticks - 1)
    return LapInputs(
        lap.seed,
        np.concatenate([lap.steer[own], b.steer[theirs]]).astype(lap.steer.dtype),
        np.concatenate([lap.accel[own], b.accel[theirs]]).astype(bool),
        np.concatenate([lap.brake[own], b.brake[theirs]]).astype(bool),
    )


# ---------------------------------------------------------------- following


@dataclass(frozen=True, slots=True)
class FollowSettings:
    step_ticks: int = 40  # a step every 0.4 s of B's lap
    step_s: float = 130.0  # TICK's time for each step
    back_ticks: int = 225  # the first step changes the inputs from this long before it
    redo_ticks: int = 20  # each later step also changes this much before the step before
    end_ticks: int = 30  # the last step at least this long before B's finish
    position_weight: float = 1.0  # per metre
    rotation_weight: float = 1.0  # per degree
    velocity_weight: float = 1.0  # per m/s
    match_slack_ticks: int = 1  # the car may be in B's state this many ticks either side
    workers: int | None = None  # TICK's searching threads (None: one per core)
    steer_changes: int = 3
    steer_shift_ticks: int = 10
    steer_percent: float = 10.0
    pedal_changes: int = 2
    pedal_shift_ticks: int = 10
    poll_s: float = 1.0


@dataclass(frozen=True, slots=True)
class Match:
    """What one step made: the lap (inputs through the step matter) and how far from B's
    state the car was ``lead`` ticks early (None: TICK said nothing)."""

    lap: LapInputs
    distance_m: float | None = None
    rotation_deg: float | None = None
    velocity_mps: float | None = None
    attempts: int = 0


@dataclass(frozen=True, slots=True)
class StepLap:
    """A step's lap with B's inputs on after it, and where it finished (None: it did not)."""

    b_tick: int
    lap: LapInputs
    finish_ms: int | None
    match: Match


class Matcher(Protocol):
    def __call__(
        self, source: LapInputs, b_tick: int, match_tick: int, low: int, seed: int
    ) -> Match: ...


class Finisher(Protocol):
    def drive(self, lap: LapInputs, start: Any, last_tick: int) -> int | None: ...


def step_ticks(plan: FollowPlan, finish_tick: int, settings: FollowSettings) -> list[int]:
    """B's ticks the follow steps to: from the plan's start, every ``step_ticks``, up to
    ``end_ticks`` before B's finish."""

    return list(range(plan.start, finish_tick - settings.end_ticks + 1, settings.step_ticks))


class PathFollow:
    """Follows lap B's path from lap A, plan by plan (see the module's words)."""

    def __init__(
        self,
        a: LapInputs,
        b: LapInputs,
        b_finish_ms: int,
        match: Matcher,
        driver: Finisher,
        settings: FollowSettings | None = None,
        *,
        should_stop: Callable[[], bool] = lambda: False,
        on_step: Callable[[StepLap], None] = lambda step: None,
    ) -> None:
        self.a = a
        self.b = b
        self.finish_tick = b_finish_ms // TICK_MS
        self.match = match
        self.driver = driver
        self.settings = settings or FollowSettings()
        self.should_stop = should_stop
        self.on_step = on_step

    def run(self, plan: FollowPlan, seed: int) -> list[StepLap]:
        """Every step of one follow; its laps that finish, the fastest first."""

        settings = self.settings
        ticks = step_ticks(plan, self.finish_tick, settings)
        finished: list[StepLap] = []
        if not ticks:
            return finished
        lap = splice(self.a, self.b, ticks[0] - plan.lead, plan.lead)
        low = max(0, ticks[0] - plan.lead - settings.back_ticks)
        for b_tick in ticks:
            if self.should_stop():
                break
            at = b_tick - plan.lead
            made = self.match(lap, b_tick, at, low, seed)
            lap = splice(made.lap, self.b, at, plan.lead)
            finish = self.driver.drive(lap, None, lap.ticks - 1)
            step = StepLap(b_tick, lap, finish, made)
            self.on_step(step)
            if finish is not None:
                finished.append(step)
            low = max(0, at - settings.redo_ticks)
        finished.sort(key=lambda step: step.finish_ms or 0)
        return finished


class TickMatcher:
    """A step done by TICK's optimizer on one gym of the map: ``MatchVehicleState`` on B's
    state at its tick, changing the inputs between ``low`` and the match tick."""

    def __init__(
        self,
        gym: Any,
        b: LapInputs,
        settings: FollowSettings,
        *,
        should_stop: Callable[[], bool] = lambda: False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.gym = gym
        self.driver = TickDriver(gym)
        self.b = b
        self.settings = settings
        self.should_stop = should_stop
        self.sleep = sleep
        self._poses: dict[int, Any] = {}

    def pose(self, tick: int) -> Any:
        """B's car after tick ``tick``: its position, rotation and velocity."""

        from tickgym import optimization as opt

        if tick not in self._poses:
            self.gym.reset(seed=self.b.seed)
            vehicle = self.gym.step(tick + 1, self.driver._actions(self.b, 0, tick)).vehicle
            x, y, z = (float(v) for v in vehicle.position)
            qx, qy, qz, qw = (float(v) for v in vehicle.rotation)
            vx, vy, vz = (float(v) for v in vehicle.linear_velocity)
            self._poses[tick] = opt.Pose((x, y, z), (qx, qy, qz, qw), (vx, vy, vz))
        return self._poses[tick]

    def __call__(
        self, source: LapInputs, b_tick: int, match_tick: int, low: int, seed: int
    ) -> Match:
        import tickgym
        from tickgym import optimization as opt

        from .brute_force import lap_from_actions

        settings = self.settings
        actions = tuple(tickgym.InputText.parse(input_text(source, source.ticks - 1)))
        counts: dict[str, int] = {}
        for action in actions:
            name = str(getattr(action.kind, "name", action.kind)).upper()
            if low <= int(action.tick) <= match_tick:
                counts[name] = counts.get(name, 0) + 1
        passes: list[Any] = []
        if counts.get("STEER", 0) >= 1:
            passes.append(
                opt.SteeringPass(
                    low, match_tick, max_changes=settings.steer_changes,
                    shift_ticks=settings.steer_shift_ticks, steer_percent=settings.steer_percent,
                )
            )  # fmt: skip
        if counts.get("ACCELERATE", 0) >= 1:
            passes.append(
                opt.AccelerationPass(
                    low, match_tick, max_changes=settings.pedal_changes,
                    shift_ticks=settings.pedal_shift_ticks,
                )
            )  # fmt: skip
        if counts.get("BRAKE", 0) >= 1:
            passes.append(
                opt.BrakePass(
                    low, match_tick, max_changes=settings.pedal_changes,
                    shift_ticks=settings.pedal_shift_ticks,
                )
            )  # fmt: skip
        if not passes:
            return Match(source)  # nothing to change there: B's inputs as they are
        slack = settings.match_slack_ticks
        target = opt.MatchVehicleState(
            self.pose(b_tick), match_tick - slack, match_tick + slack,
            position_weight=settings.position_weight, rotation_weight=settings.rotation_weight,
            velocity_weight=settings.velocity_weight,
        )  # fmt: skip
        run = self.gym.optimize(
            target, passes, workers=settings.workers,
            stop=opt.StopLimits(seconds=max(1, int(settings.step_s))), source=actions, seed=seed,
        )  # fmt: skip
        state = run.poll()
        try:
            while state.running:
                if self.should_stop():
                    state = run.stop()
                    break
                self.sleep(settings.poll_s)
                state = run.poll()
        finally:
            if state.running:
                state = run.stop()
        if state.failure:
            raise BruteForceError(f"TICK's optimizer failed: {state.failure}")
        best = state.best
        metrics = getattr(best, "metrics", None)
        if best is None or metrics is None or not best.actions:
            return Match(source, attempts=int(state.attempts))
        return Match(
            lap_from_actions(best.actions),
            distance_m=float(metrics.distance_m),
            rotation_deg=float(metrics.rotation_deg),
            velocity_mps=float(metrics.velocity_error_mps),
            attempts=int(state.attempts),
        )
