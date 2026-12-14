"""Brute force: a faster lap on a map, by searching one lap's inputs in the simulator.

This is not the AI. The AI learns to drive from what it sees; the brute force takes one
finished lap as TICK input text (the fastest lap the AI drove on the map, or the last brute
force's best) and tries small changes to its inputs in TICK's headless simulator: a little
more or less steering for a few ticks, the steering set to a value, an input pressed or let
go a tick or two earlier or later, a short tap of gas or brake. A change is kept only when
the lap then finishes sooner. The simulator runs 100 ticks a second, five to each of the
AI's decisions, so the search can set inputs the AI never could.

It works through the lap a short stretch (a window) at a time. The race is saved just before
the stretch, and every try puts the race back there. A try is judged in one of two ways:

- Look-ahead (when the map has a route line, the line the AI's reward follows): a second
  after the stretch, how many ticks ahead of the best lap the car is on the best lap's own
  path (its place after every tick), plus a little for its speed. A car that is off that
  path (off the road, fallen) or has missed a checkpoint the best lap had taken there
  counts as nowhere. The search works on a copy of the best lap (the working lap): a try
  that leaves the car further on is kept in it, even when the finish is not faster yet (but
  not when the lap then finishes more than a little later than the best: such a change is
  undone), and the stretches after it are tuned to its new path as the pass goes on; a
  stretch's tries grow with what it keeps, up to a limit; a car that is ahead also gets
  tries with every later input moved a tick or two earlier (or later). Small gains add up
  this way, where a finish in whole milliseconds would not show them, and a better line
  early in the lap is not thrown away because the old inputs after it were made for the
  old path. Near the
  finish the judging point is just before the line, which breaks ties between tries that
  finish in the same millisecond. After each change the working lap is driven on to the
  finish; the best lap is replaced only when that is really faster.
- Finish only (no route line): a try drives on until it finishes, or until it is clear that
  it is not faster, and is kept only when it finishes sooner.

A faster lap is driven once more from the race start before it is kept: what is kept is
always a lap that plays from the start. Each pass starts from the best lap. When a whole
round of passes finds no faster lap, every stretch gets twice the tries, and when a round
at the most tries finds nothing, the search ends: as far as it can tell, that is the best.

The result is a list of inputs (a TAS), kept apart from the AI as the map's brute-force time
(the owner, 2026-12-02). It never goes into the AI's training.
"""

from __future__ import annotations

import contextlib
import math
import queue
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Protocol

import numpy as np

TICK_MS = 10
STEER_LIMIT = 127
# Inputs are kept this far past the finish: room for a try that finishes a little later.
TAIL_TICKS = 300
KINDS = ("steer", "accel", "brake")


class BruteForceError(RuntimeError):
    """Why the brute force cannot start or go on, in words for the owner."""


@dataclass(slots=True)
class LapInputs:
    """A lap's inputs, one value per 10 ms tick from the race start."""

    seed: int
    steer: np.ndarray  # int16, -127 (full left) to 127 (full right)
    accel: np.ndarray  # bool
    brake: np.ndarray  # bool

    @property
    def ticks(self) -> int:
        return len(self.steer)

    def copy(self) -> LapInputs:
        return LapInputs(self.seed, self.steer.copy(), self.accel.copy(), self.brake.copy())

    def same_as(self, other: LapInputs) -> bool:
        return (
            self.seed == other.seed
            and np.array_equal(self.steer, other.steer)
            and np.array_equal(self.accel, other.accel)
            and np.array_equal(self.brake, other.brake)
        )

    def array(self, kind: str) -> np.ndarray:
        return {"steer": self.steer, "accel": self.accel, "brake": self.brake}[kind]

    def changes(self, first: int, last: int) -> list[tuple[int, str, int]]:
        """The inputs from tick ``first`` through ``last`` as (tick, kind, value): all three
        at ``first`` (so nothing depends on what was held before), then each change."""

        last = min(last, self.ticks - 1)
        first = max(0, min(first, last))
        found = [(first, kind, int(self.array(kind)[first])) for kind in KINDS]
        for kind in KINDS:
            part = self.array(kind)[first : last + 1]
            at = np.flatnonzero(part[1:] != part[:-1]) + first + 1
            found.extend((int(tick), kind, int(self.array(kind)[tick])) for tick in at)
        found.sort(key=lambda change: change[0])
        return found


def lap_from_changes(changes: Iterable[tuple[int, str, int]], seed: int, ticks: int) -> LapInputs:
    """A lap from input changes as (tick, kind, value); a value holds until the next change
    of its kind, as in the game. An input before the race start counts from its first tick."""

    steer = np.zeros(ticks, dtype=np.int16)
    accel = np.zeros(ticks, dtype=bool)
    brake = np.zeros(ticks, dtype=bool)
    arrays = {"steer": steer, "accel": accel, "brake": brake}
    for tick, kind, value in sorted(changes, key=lambda change: change[0]):
        if kind not in arrays:
            raise BruteForceError(f"the lap has an input the brute force cannot change ({kind})")
        start = max(0, int(tick))
        if start >= ticks:
            continue
        if kind == "steer":
            steer[start:] = max(-STEER_LIMIT, min(STEER_LIMIT, int(value)))
        else:
            arrays[kind][start:] = bool(value)
    return LapInputs(int(seed), steer, accel, brake)


# tickgym's names for the inputs (InputActionKind), and the seed's.
ACTION_KINDS = {"STEER": "steer", "ACCELERATE": "accel", "BRAKE": "brake"}


def lap_from_actions(actions: Sequence[Any], extra_ticks: int = TAIL_TICKS) -> LapInputs:
    """A lap from tickgym actions (``InputText.read``): its seed record and its inputs.
    A respawn or any other kind of input is refused: the search only knows these three."""

    seed = 1
    changes: list[tuple[int, str, int]] = []
    for action in actions:
        name = str(getattr(action.kind, "name", action.kind)).upper()
        if name == "SEED":
            seed = int(action.value)
        elif name in ACTION_KINDS:
            changes.append((int(action.tick), ACTION_KINDS[name], int(action.value)))
        else:
            raise BruteForceError(
                f"the lap has a {name.lower()} input; the brute force only changes steering, "
                "gas and brake"
            )
    if not changes:
        raise BruteForceError("the lap's file holds no inputs")
    last = max(tick for tick, _kind, _value in changes)
    return lap_from_changes(changes, seed, max(0, last) + 1 + extra_ticks)


def fit_to_finish(lap: LapInputs, finish_ms: int, extra_ticks: int = TAIL_TICKS) -> LapInputs:
    """The lap with room for ``extra_ticks`` past its finish: the last inputs held on, and
    nothing kept from long after the finish."""

    wanted = finish_ms // TICK_MS + 1 + extra_ticks
    if wanted <= lap.ticks:
        return LapInputs(lap.seed, lap.steer[:wanted].copy(), lap.accel[:wanted].copy(),
                         lap.brake[:wanted].copy())  # fmt: skip
    more = wanted - lap.ticks
    return LapInputs(
        lap.seed,
        np.concatenate([lap.steer, np.full(more, lap.steer[-1], dtype=lap.steer.dtype)]),
        np.concatenate([lap.accel, np.full(more, lap.accel[-1], dtype=bool)]),
        np.concatenate([lap.brake, np.full(more, lap.brake[-1], dtype=bool)]),
    )


def input_text(lap: LapInputs, last_tick: int) -> str:
    """The lap as TICK input text, up to ``last_tick``: the seed first, then the inputs in
    milliseconds, as TICK's editor loads them (and as the AI's laps are kept)."""

    lines = [f"0 seed {lap.seed}"]
    for tick, kind, value in lap.changes(0, last_tick):
        lines.append(f"{tick * TICK_MS} {kind} {value}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- the changes it tries


def _sign(rng: np.random.Generator) -> int:
    return 1 if rng.random() < 0.5 else -1


def _span(rng: np.random.Generator, room: int) -> int:
    """How many ticks a change covers: mostly a few, now and then up to a second."""

    return int(max(1, min(room, rng.geometric(0.2))))


def _move_a_change(lap: LapInputs, low: int, high: int, rng: np.random.Generator) -> bool:
    """Press or let go of an input (or turn the wheel) a few ticks earlier or later."""

    kind = KINDS[int(rng.choice(3, p=(0.6, 0.2, 0.2)))]
    values = lap.array(kind)
    part = values[max(low, 1) - 1 : high + 1]
    at = np.flatnonzero(part[1:] != part[:-1]) + max(low, 1)
    if len(at) == 0:
        return False
    tick = int(at[int(rng.integers(len(at)))])
    shift = int(rng.integers(1, 4)) * _sign(rng)
    if shift < 0:  # the new value starts earlier
        start = max(low, tick + shift)
        values[start:tick] = values[tick]
    else:  # the old value holds longer
        end = min(high + 1, tick + shift)
        values[tick:end] = values[tick - 1]
    return True


# The share of changes that hold an input from a tick to the stretch's end.
HOLD_SHARE = 0.12


def mutate(
    lap: LapInputs, low: int, high: int, rng: np.random.Generator, *, steer_step: int
) -> LapInputs:
    """A copy of ``lap`` with one to three small changes, all between ticks ``low`` and
    ``high``. ``steer_step`` is the most a steering nudge moves the wheel."""

    new = lap.copy()
    high = min(high, lap.ticks - 1)
    low = max(0, min(low, high))
    changes = 1 + int(rng.random() < 0.35) + int(rng.random() < 0.15)
    for _ in range(changes):
        tick = int(rng.integers(low, high + 1))
        span = _span(rng, high - tick + 1)
        if rng.random() < HOLD_SHARE:
            # Held to the stretch's end: what short changes almost never make (on Mania the
            # best lap brakes from the bonk to the line, 1.1 s; a 5-tick flip cannot undo it).
            what = rng.random()
            if what < 0.4:  # both pedals: gas, brake, neither or both
                gas, stop = (bool(rng.random() < 0.5), bool(rng.random() < 0.5))
                new.accel[tick : high + 1] = gas
                new.brake[tick : high + 1] = stop
            elif what < 0.7:  # one pedal
                pedal = new.accel if rng.random() < 0.5 else new.brake
                pedal[tick : high + 1] = not bool(pedal[tick])
            else:  # the wheel at one value
                new.steer[tick : high + 1] = int(rng.integers(-STEER_LIMIT, STEER_LIMIT + 1))
            continue
        pick = rng.random()
        if pick < 0.25 and _move_a_change(new, low, high, rng):
            continue
        if pick < 0.7:  # a little more or less steering for a while
            shift = int(rng.integers(1, max(1, steer_step) + 1)) * _sign(rng)
            part = new.steer[tick : tick + span].astype(np.int32) + shift
            new.steer[tick : tick + span] = np.clip(part, -STEER_LIMIT, STEER_LIMIT)
        elif pick < 0.85:  # the steering set to a value: full lock, straight or any
            value = (
                int(rng.choice((-STEER_LIMIT, 0, STEER_LIMIT)))
                if rng.random() < 0.4
                else int(rng.integers(-STEER_LIMIT, STEER_LIMIT + 1))
            )
            new.steer[tick : tick + span] = value
        else:  # gas let go, or the brake tapped, for a moment (or the other way round)
            pedal = new.accel if rng.random() < 0.5 else new.brake
            pedal[tick : tick + span] = not bool(pedal[tick])
    return new


def shift_from(lap: LapInputs, tick: int, by: int) -> LapInputs:
    """A copy of ``lap`` with every input from ``tick`` on moved ``by`` ticks: earlier
    (``by`` < 0, the ticks at ``tick`` left out) or later (``by`` > 0, the input before
    ``tick`` held longer). The lap keeps its length; its last input fills the end."""

    new = lap.copy()
    tick = max(0, min(tick, lap.ticks - 1))
    for kind in KINDS:
        old, values = lap.array(kind), new.array(kind)
        if by < 0:
            k = min(-by, lap.ticks - tick)
            values[tick : lap.ticks - k] = old[tick + k :]
            values[lap.ticks - k :] = old[-1]
        elif by > 0:
            k = min(by, lap.ticks - tick)
            values[tick + k :] = old[tick : lap.ticks - k]
            values[tick : tick + k] = old[tick - 1] if tick > 0 else old[0]
    return new


# ---------------------------------------------------------------- the simulator


@dataclass(frozen=True, slots=True)
class SavePoint:
    """A race saved in the simulator after tick ``tick``; a window from it starts at
    ``tick + 1``."""

    handle: Any
    tick: int


@dataclass(frozen=True, eq=False, slots=True)
class Tail:
    """The inputs after a stretch, through ``last``: the same in every try of the stretch,
    so they are made once for it and not once per try (most of a try's work in Python)."""

    after: int  # the stretch's last tick; the tail starts at after + 1
    last: int
    changes: tuple[tuple[int, str, int], ...]


@dataclass(frozen=True, slots=True)
class CarState:
    """Where a drive left the car: its finish time when it finished in the drive."""

    finish_ms: int | None
    position: tuple[float, float, float]
    speed: float  # m/s
    taken: int  # checkpoints taken so far
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)  # m/s


# How far from the best lap's path a car may be and still count as on it, and how many
# ticks either side of the judging tick its place on the path is looked for.
GHOST_OFF_M = 6.0
GHOST_REACH_TICKS = 150
# How far a car's heading may be from the best lap's there: the part of its velocity across
# the best lap's, at most this share of the best lap's speed (0.1: about 6 degrees), and
# never less than GHOST_ACROSS_MIN m/s. A car launched another way is not on the path.
GHOST_ACROSS_SHARE = 0.1
GHOST_ACROSS_MIN = 3.0


class Ghost:
    """The best lap's path: where its car was after every tick, and how it moved. A try is
    judged by where on this path its car is, in ticks of the best lap: so a car that went
    off the road, fell, missed a checkpoint, or is heading off another way is never counted
    as further on (as it was against the route line, 12-02)."""

    def __init__(self, states: Sequence[CarState]) -> None:
        if len(states) < 2:
            raise BruteForceError("the best lap's path needs two or more ticks")
        self.positions = np.array([state.position for state in states], dtype=np.float64)
        self.speeds = np.array([max(float(state.speed), 1e-3) for state in states])
        self.velocities = np.array([state.velocity for state in states], dtype=np.float64)
        self.taken = np.array([int(state.taken) for state in states], dtype=np.int64)
        self.segments = np.diff(self.positions, axis=0)
        self.lengths_sq = np.maximum(np.einsum("ij,ij->i", self.segments, self.segments), 1e-12)

    @property
    def ticks(self) -> int:
        return len(self.positions)

    def place(
        self,
        tick: int,
        position: tuple[float, float, float],
        taken: int,
        *,
        off_m: float = GHOST_OFF_M,
        reach: int = GHOST_REACH_TICKS,
    ) -> float | None:
        """Where on the path a car is, in ticks of the best lap (fractions between ticks),
        looking near ``tick``. ``None`` when it is more than ``off_m`` from the path there,
        or has taken fewer checkpoints than the best lap had at that place."""

        if not np.isfinite(np.asarray(position, dtype=np.float64)).all():
            return None  # the simulator lost the car (seen 12-02): nowhere
        count = len(self.segments)
        low = max(0, min(tick - reach, count - 1))
        high = max(low + 1, min(count, tick + reach + 1))
        place = np.asarray(position, dtype=np.float64) - self.positions[low:high]
        segments = self.segments[low:high]
        share = np.clip(
            np.einsum("ij,ij->i", place, segments) / self.lengths_sq[low:high], 0.0, 1.0
        )
        off = place - share[:, None] * segments
        distance_sq = np.einsum("ij,ij->i", off, off)
        nearest = int(np.argmin(distance_sq))
        if distance_sq[nearest] > off_m * off_m:
            return None
        at = low + nearest + float(share[nearest])
        # A checkpoint counts on the tick after the car reaches it: two ticks of slack.
        if taken < self.taken[max(0, int(at) - 2)]:
            return None
        return at

    def speed_at(self, at: float) -> float:
        return float(self.speeds[min(self.ticks - 1, max(0, int(round(at))))])

    def mark(self, tick: int, state: CarState, speed_weight_s: float) -> float | None:
        """How good a car's place after ``tick`` is: ticks ahead of the best lap on its path,
        plus ``speed_weight_s`` seconds of driving at the speed it has above the best lap's
        there (along the best lap's way), less as much for speed across it. ``None``: off
        the path, short of a checkpoint, or heading another way."""

        at = self.place(tick, state.position, state.taken)
        if at is None or not np.isfinite(np.asarray(state.velocity, dtype=np.float64)).all():
            return None
        index = min(self.ticks - 1, max(0, int(round(at))))
        speed = float(self.speeds[index])
        ghost = self.velocities[index]
        ghost_norm = float(np.linalg.norm(ghost))
        if ghost_norm < 1e-3:  # no heading known: the speed alone
            along, across = float(state.speed), 0.0
        else:
            way = ghost / ghost_norm
            velocity = np.asarray(state.velocity, dtype=np.float64)
            along = float(velocity @ way)
            across = float(np.linalg.norm(velocity - along * way))
            if across > max(GHOST_ACROSS_MIN, GHOST_ACROSS_SHARE * speed):
                return None
        return (at - tick) + 100.0 * speed_weight_s * (along - speed - across) / speed


# Where along the route a car can be, around where it is expected (metres behind, ahead).
NEAR_BEHIND_M = 60.0
NEAR_AHEAD_M = 150.0


class RouteLine:
    """A map's route line (the one the AI's reward follows), each point labelled with how
    many checkpoints come before it: how far along it a car is."""

    def __init__(self, points: Any, labels: Any) -> None:
        points = np.asarray(points, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise BruteForceError("a route line needs two or more points")
        if labels.shape != (len(points),):
            raise BruteForceError("a route line needs a checkpoint label for every point")
        self.starts = points[:-1]
        self.segments = np.diff(points, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.lengths_sq = np.maximum(self.lengths**2, 1e-12)
        self.cumulative = np.concatenate(([0.0], np.cumsum(self.lengths)))
        self.labels = labels[:-1]  # a stretch of line has its first point's label

    @classmethod
    def from_csv(cls, path: Any) -> RouteLine:
        from tmrl_speedrun.progress import Centerline, CenterlineError

        try:
            line = Centerline.from_csv(path)
        except CenterlineError as exc:
            raise BruteForceError(f"the route line could not be read: {exc}") from exc
        return cls(line.points, line.checkpoints)

    @property
    def length_m(self) -> float:
        return float(self.cumulative[-1])

    def along(
        self, position: tuple[float, float, float], taken: int, near: float | None = None
    ) -> float:
        """Metres along the line where it passes closest to ``position``. Only the line's
        stretches whose labels fit ``taken`` (the checkpoints the car has taken) count, and,
        when ``near`` (metres along) is given, those around it: where the route crosses or
        passes over itself, a car is not put on the wrong part of it."""

        fit = (self.labels >= taken - 1) & (self.labels <= taken + 2)
        if near is not None:
            ends = self.cumulative
            close = (ends[1:] >= near - NEAR_BEHIND_M) & (ends[:-1] <= near + NEAR_AHEAD_M)
            if (fit & close).any():
                fit &= close
            elif close.any():
                fit = close
        index = np.flatnonzero(fit) if fit.any() else np.arange(len(self.lengths))
        place = np.asarray(position, dtype=np.float64) - self.starts[index]
        segments = self.segments[index]
        share = np.einsum("ij,ij->i", place, segments) / self.lengths_sq[index]
        share = np.clip(share, 0.0, 1.0)
        off = place - share[:, None] * segments
        nearest = int(np.argmin(np.einsum("ij,ij->i", off, off)))
        at = int(index[nearest])
        return float(self.cumulative[at] + share[nearest] * self.lengths[at])


class Driver(Protocol):
    """One simulator gym on the map."""

    def drive(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> int | None:
        """Drive ``lap`` from ``start`` (``None``: the race start) up to ``last_tick`` at
        most; the race time in ms when it finished, else ``None``. ``tail``, when given,
        holds the lap's inputs after its stretch (the lap is the same as it there)."""
        ...

    def look(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> CarState:
        """As ``drive``, and where the car is at the end (or its time, if it finished)."""
        ...

    def trace(self, lap: LapInputs, last_tick: int) -> list[CarState]:
        """Drive ``lap`` from the race start, tick by tick: where the car is after each tick
        from 0, up to ``last_tick`` or the tick it finishes in."""
        ...

    def save(self, lap: LapInputs, start: SavePoint | None, tick: int) -> SavePoint:
        """Drive ``lap`` from ``start`` through ``tick`` and save the race there."""
        ...

    def drop(self, point: SavePoint) -> None:
        """Let the simulator forget a save point."""
        ...


class TickDriver:
    """A Driver on a tickgym gym (telemetry: the race group, and the vehicle group for
    ``look``)."""

    def __init__(self, gym: Any) -> None:
        import tickgym

        self.gym = gym
        action = tickgym.Action
        self._make: dict[str, Callable[[int, int], Any]] = {
            "steer": action.steer,
            "accel": lambda tick, value: action.accelerate(tick, bool(value)),
            "brake": lambda tick, value: action.brake(tick, bool(value)),
        }

        self._tail: Tail | None = None
        self._tail_actions: list[Any] = []

    def _actions(
        self, lap: LapInputs, first: int, last: int, tail: Tail | None = None
    ) -> list[Any]:
        make = self._make
        if tail is None or tail.last != last or not first <= tail.after < last:
            return [make[kind](tick, value) for tick, kind, value in lap.changes(first, last)]
        if self._tail is not tail:
            self._tail = tail
            self._tail_actions = [make[kind](tick, value) for tick, kind, value in tail.changes]
        head = [make[kind](tick, value) for tick, kind, value in lap.changes(first, tail.after)]
        return head + self._tail_actions

    def _from(self, lap: LapInputs, start: SavePoint | None) -> tuple[int, Any]:
        if start is None:
            self.gym.reset(seed=lap.seed)
            return 0, None
        return start.tick + 1, start.handle

    def _step(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None
    ) -> Any | None:
        first, restore = self._from(lap, start)
        last_tick = min(last_tick, lap.ticks - 1)
        if last_tick < first:
            return None
        return self.gym.step(
            last_tick - first + 1, self._actions(lap, first, last_tick, tail), restore=restore
        )

    def drive(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> int | None:
        sample = self._step(lap, start, last_tick, tail)
        return int(sample.race.race_time_ms) if sample is not None and sample.finished else None

    def look(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> CarState:
        return self._state(self._step(lap, start, last_tick, tail))

    @staticmethod
    def _state(sample: Any) -> CarState:
        vehicle = None if sample is None else getattr(sample, "vehicle", None)
        if vehicle is None:
            raise BruteForceError("TICK sent no car position (the gym has no vehicle telemetry)")
        x, y, z = (float(value) for value in vehicle.position)
        vx, vy, vz = (float(value) for value in vehicle.linear_velocity)
        return CarState(
            int(sample.race.race_time_ms) if sample.finished else None,
            (x, y, z),
            float(vehicle.speed),
            int(sample.race.checkpoints_taken),
            (vx, vy, vz),
        )

    def trace(self, lap: LapInputs, last_tick: int) -> list[CarState]:
        self.gym.reset(seed=lap.seed)
        states: list[CarState] = []
        for tick in range(min(last_tick, lap.ticks - 1) + 1):
            state = self._state(self.gym.step(1, self._actions(lap, tick, tick)))
            states.append(state)
            if state.finish_ms is not None:
                break
        return states

    def save(self, lap: LapInputs, start: SavePoint | None, tick: int) -> SavePoint:
        first, restore = self._from(lap, start)
        if tick >= first:
            sample = self.gym.step(
                tick - first + 1, self._actions(lap, first, tick), restore=restore
            )
            if sample.finished:
                raise BruteForceError(
                    f"the lap finished before tick {tick}, where it was to be saved"
                )
        elif restore is not None:
            self.gym.restore(restore)
        return SavePoint(self.gym.snapshot(), tick)

    def drop(self, point: SavePoint) -> None:
        with contextlib.suppress(Exception):  # a point the session lost is gone anyway
            self.gym.discard(point.handle)


# ---------------------------------------------------------------- the search


@dataclass(frozen=True, slots=True)
class SearchSettings:
    # One pass over the lap for each (most a steering nudge moves the wheel, ticks in a
    # stretch), in turn; stretches overlap by half.
    passes: tuple[tuple[int, int], ...] = ((8, 50), (32, 50), (127, 50), (8, 100), (32, 25))
    tries_per_window: int = 600  # at first; more after each find in the stretch
    # When a whole round of passes finds nothing, each stretch gets twice the tries; when a
    # round at this many finds nothing, the search ends.
    most_tries_per_window: int = 20_000
    tries_per_driver: int = 4  # a batch is this many tries for each gym
    # Look-ahead: how far after a stretch a try is judged, and how much more speed than the
    # best lap had at that place counts: as many seconds of driving at the extra speed.
    look_ahead_ticks: int = 100
    # 2 s: on Mania a car 0.4 % slower but 2 ticks ahead lost about a tick a second after
    # (12-02); 0.3 s kept such tries.
    speed_weight_s: float = 2.0
    # Look-ahead: the stretches in this many ticks before the finish are judged by the finish
    # itself, with this many times the tries: where small changes go far (Mania's boost pad
    # and ceiling bonk) a place on the best lap's path did not tell which finished sooner.
    # 12: what took Mania from 12.957 to 12.933 s on 2026-12-02 (with 600 tries per stretch).
    finish_judged_ticks: int = 350
    finish_tries_factor: int = 12
    # Stretches start at this tick (0: the race start): a search of the lap's end only.
    from_tick: int = 0
    # Look-ahead: tries with every input from a tick in the stretch on moved by these many
    # ticks, at the stretch's start and middle (first batch of each stretch).
    shifts: tuple[int, ...] = (-2, -1, 1, 2)
    # Look-ahead: a change kept in the working lap is undone when the working lap then
    # finishes more than this much later than the best, or not at all. On another player's Hilly lap
    # (12-02) 23,088 kept changes, each a little further on a second or two later, took the
    # working lap from 18.06 to 18.60 s while the stretch never ended.
    work_loss_ms: int = 30
    # Look-ahead: a stretch's tries grow with each change it keeps, up to this many times
    # the tries it started with (finish-judged stretches included).
    most_window_growth: int = 8


@dataclass(slots=True)
class Progress:
    """Where the search stands, for the status file and the panel."""

    start_ms: int
    best_ms: int
    tries: int = 0
    finds: int = 0
    passes: int = 0  # passes over the lap completed
    window: tuple[int, int] = (0, 0)  # the stretch being searched, in ticks
    steer_step: int = 0
    tries_per_window: int = 0
    mismatches: int = 0  # faster tries that did not play the same from the race start
    mode: str = "finish"  # "look-ahead" or "finish"
    work_ms: int | None = None  # the working lap's finish (look-ahead), None: no finish
    kept: int = 0  # changes kept in the working lap (look-ahead)
    undone: int = 0  # kept changes undone: the working lap then finished too late (look-ahead)
    started: float = field(default_factory=time.monotonic)
    stage: str = ""  # what TICK's own brute force is doing, in words (tick_optimizer.py)

    def tries_per_second(self) -> float:
        return self.tries / max(1e-6, time.monotonic() - self.started)


@dataclass(frozen=True, slots=True)
class Find:
    """A faster lap the search kept."""

    lap: LapInputs
    finish_ms: int
    window: tuple[int, int]
    tries: int  # tries so far, all told
    # TICK's exact finish in ms, to fractions of one (TICK's own brute force,
    # tick_optimizer.py); None from this search, which times whole milliseconds.
    score_ms: float | None = None


class BruteForce:
    """The search. ``drivers`` are gyms on the map's simulator (one session, so that every
    gym can restore a point any of them saved); a batch of tries is shared out among them."""

    def __init__(
        self,
        drivers: Sequence[Driver],
        lap: LapInputs,
        settings: SearchSettings | None = None,
        *,
        rng: np.random.Generator | None = None,
        should_stop: Callable[[], bool] = lambda: False,
        on_find: Callable[[Find], None] = lambda find: None,
        on_progress: Callable[[Progress], None] = lambda progress: None,
        on_note: Callable[[str], None] = lambda note: None,
        route: RouteLine | None = None,
    ) -> None:
        if not drivers:
            raise BruteForceError("no simulator gym to drive in")
        self.drivers = list(drivers)
        self.settings = settings or SearchSettings()
        self.rng = rng or np.random.default_rng()
        self.should_stop = should_stop
        self.on_find = on_find
        self.on_progress = on_progress
        self.on_note = on_note
        self.best = lap.copy()
        # Look-ahead judging when there is a route line, else the finish only.
        self.route = route
        self.work = self.best  # the lap the search changes; the best itself in "finish"
        self.work_ms: int | None = None
        self.ghost: Ghost | None = None  # the best lap's path at the pass's start (look-ahead)
        self._free: queue.Queue[Driver] = queue.Queue()
        for driver in self.drivers:
            self._free.put(driver)
        self._pool = ThreadPoolExecutor(len(self.drivers), thread_name_prefix="brute")
        self.progress = Progress(start_ms=0, best_ms=0)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _with_driver(self, work: Callable[[Driver], Any]) -> Any:
        driver = self._free.get()
        try:
            return work(driver)
        finally:
            self._free.put(driver)

    def _drive(
        self, lap: LapInputs, *, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> int | None:
        """Drive ``lap`` on whichever gym is free."""

        driver = self._free.get()
        try:
            return driver.drive(lap, start, last_tick, tail)
        finally:
            self._free.put(driver)

    def _look(
        self, lap: LapInputs, *, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> CarState:
        """Drive ``lap`` on whichever gym is free; where the car ends up."""

        driver = self._free.get()
        try:
            return driver.look(lap, start, last_tick, tail)
        finally:
            self._free.put(driver)

    def limit_tick(self) -> int:
        """Past this tick a try cannot be faster than the best."""

        return self.progress.best_ms // TICK_MS + 2

    def finish_tick(self) -> int:
        return self.progress.best_ms // TICK_MS

    def check_start(self) -> int:
        """Drive the lap from the race start: its time, which the search must beat."""

        finish = self._with_driver(
            lambda driver: driver.drive(self.best, None, self.best.ticks - 1)
        )
        if finish is None:
            raise BruteForceError(
                "the lap does not finish when it is played in the simulator (is it of this "
                "map, and driven with this seed?)"
            )
        self.best = fit_to_finish(self.best, finish)
        self.work, self.work_ms = self.best, finish
        mode = "finish" if self.route is None else "look-ahead"
        self.progress = Progress(start_ms=finish, best_ms=finish, mode=mode, work_ms=finish)
        if self.route is not None:  # the car's place is there to be judged
            best = self.best
            self._with_driver(lambda driver: driver.look(best, None, min(50, finish // TICK_MS)))
        return finish

    def run(self) -> str:
        """Search until stopped or until passes of every size find nothing: "stopped" or
        "done"."""

        if not self.progress.best_ms:
            self.check_start()
        settings = self.settings
        budget = settings.tries_per_window
        dry = 0
        while not self.should_stop():
            steer_step, window_ticks = settings.passes[self.progress.passes % len(settings.passes)]
            self.progress.tries_per_window = budget
            found = self._pass(steer_step, window_ticks, budget)
            if self.should_stop():
                break
            self.progress.passes += 1
            dry = 0 if found else dry + 1
            if dry >= len(settings.passes):  # a whole round found nothing
                if budget >= settings.most_tries_per_window:
                    return "done"
                budget = min(settings.most_tries_per_window, budget * 2)
                dry = 0
        return "stopped"

    def _pass(self, steer_step: int, window_ticks: int, budget: int) -> bool:
        # Every pass starts from the best lap.
        self.work = self.best if self.route is None else self.best.copy()
        self.work_ms = self.progress.work_ms = self.progress.best_ms
        if self.route is not None:
            best = self.best
            self.ghost = Ghost(
                self._with_driver(lambda driver: driver.trace(best, best.ticks - 1))
            )
        window = self._window if self.route is None else self._window_ahead
        found = False
        point: SavePoint | None = None
        low = max(0, self.settings.from_tick)
        step = max(1, window_ticks // 2)
        try:
            while low <= self._end_tick() and not self.should_stop():
                high = min(low + window_ticks - 1, self._end_tick())
                point = self._point_before(point, low)
                found |= window(point, low, high, steer_step, budget)
                low += step
        finally:
            if point is not None:
                self._with_driver(lambda driver: driver.drop(point))
        return found

    def _end_tick(self) -> int:
        """The last tick a stretch can start at: the working lap's finish (the best's while
        the working lap does not finish)."""

        finish = self.work_ms if self.work_ms is not None else self.progress.best_ms
        return finish // TICK_MS

    def _point_before(self, point: SavePoint | None, low: int) -> SavePoint | None:
        """The race saved just before tick ``low`` under the working lap, moved on from
        ``point`` (an earlier one, still good: every change since was later than it)."""

        tick = low - 1
        if tick < 0:
            return None
        if point is not None and point.tick == tick:
            return point
        lap = self.work
        new = self._with_driver(lambda driver: driver.save(lap, point, tick))
        if point is not None:
            old = point
            self._with_driver(lambda driver: driver.drop(old))
        return new

    def _window(
        self, point: SavePoint | None, low: int, high: int, steer_step: int, budget: int
    ) -> bool:
        progress = self.progress
        progress.window = (low, high)
        progress.steer_step = steer_step
        batch_size = len(self.drivers) * max(1, self.settings.tries_per_driver)
        more = budget
        tries = 0
        found = False
        tail: Tail | None = None
        while tries < budget and not self.should_stop():
            limit = self.limit_tick()
            last = min(limit, self.best.ticks - 1)  # where a drive ends, as in TickDriver
            if tail is None or tail.last != last:
                tail = Tail(high, last, tuple(self.best.changes(high + 1, last)))
            batch = [mutate(self.best, low, high, self.rng, steer_step=steer_step)
                     for _ in range(batch_size)]  # fmt: skip
            times = list(
                self._pool.map(partial(self._drive, start=point, last_tick=limit, tail=tail), batch)
            )
            tries += len(batch)
            progress.tries += len(batch)
            faster = [
                (finish, lap)
                for finish, lap in zip(times, batch, strict=True)
                if finish is not None and finish < progress.best_ms
            ]
            if faster:
                finish, lap = min(faster, key=lambda pair: pair[0])
                again = self._drive(lap, start=None, last_tick=limit)
                if again == finish:
                    self.best = self.work = lap
                    progress.best_ms = self.work_ms = progress.work_ms = finish
                    progress.finds += 1
                    found = True
                    budget = tries + more  # more where it found time
                    self.on_find(Find(lap.copy(), finish, (low, high), progress.tries))
                else:
                    progress.mismatches += 1
                    self.on_note(
                        f"a faster try ({finish / 1000:.3f} s) drove {again_words(again)} from "
                        "the race start; not kept"
                    )
            self.on_progress(progress)
        return found

    # ------------------------------------------------------------ look-ahead judging

    def _judge_tick(self, high: int) -> int:
        """Where tries of the stretch ending at ``high`` are judged: a short way after it;
        when that is at or past the working lap's finish, past the finish: near the line a
        try is judged by its finish time (a car's place on the best lap's path there did not
        tell which finished sooner, 12-02)."""

        end = high + self.settings.look_ahead_ticks
        finish_ms = self.work_ms if self.work_ms is not None else self.progress.best_ms
        if self._finish_judged(high):
            end = max(finish_ms, self.progress.best_ms) // TICK_MS + 2
        return max(high, min(end, self.work.ticks - 1))

    def _finish_judged(self, high: int) -> bool:
        """Whether tries of the stretch ending at ``high`` are judged by the finish: it is
        near the working lap's finish (the best's when the working lap does not finish)."""

        finish_ms = self.work_ms if self.work_ms is not None else self.progress.best_ms
        finish_tick = finish_ms // TICK_MS
        return (
            high + self.settings.look_ahead_ticks >= finish_tick - 1
            or high >= finish_tick - self.settings.finish_judged_ticks
        )

    def _judge(self, state: CarState, tick: int) -> tuple[int, float]:
        """A try's mark, looked at after ``tick`` (higher is better): a finish beats any
        place, a sooner finish a later one; else how many ticks ahead of the best lap the
        car is on its path, plus a little for more speed than the best lap had there; a car
        off that path, or short of a checkpoint, is nowhere."""

        if state.finish_ms is not None:
            return (1, -float(state.finish_ms))
        assert self.ghost is not None
        mark = self.ghost.mark(tick, state, self.settings.speed_weight_s)
        return (0, -math.inf if mark is None else mark)

    def _window_ahead(
        self, point: SavePoint | None, low: int, high: int, steer_step: int, budget: int
    ) -> bool:
        """Search one stretch of the working lap, judging tries a short way after it; keep
        what leaves the car further on, and keep the working lap as the best when it
        finishes sooner."""

        progress = self.progress
        progress.window = (low, high)
        progress.steer_step = steer_step
        batch_size = len(self.drivers) * max(1, self.settings.tries_per_driver)
        if self._finish_judged(high):
            budget *= max(1, self.settings.finish_tries_factor)
        more = budget
        most = budget * max(1, self.settings.most_window_growth)
        tries = 0
        found = False
        end: int | None = None
        tail: Tail | None = None
        base_mark: tuple[int, float] = (0, -math.inf)
        shifts_left = True
        while tries < budget and not self.should_stop():
            if end is None:  # where to judge, and the working lap's own mark there
                end = self._judge_tick(high)
                last = min(end, self.work.ticks - 1)
                tail = Tail(high, last, tuple(self.work.changes(high + 1, last)))
                base = self._look(self.work, start=point, last_tick=end, tail=tail)
                base_mark = self._judge(base, end)
            batch = [mutate(self.work, low, high, self.rng, steer_step=steer_step)
                     for _ in range(batch_size)]  # fmt: skip
            states = list(
                self._pool.map(partial(self._look, start=point, last_tick=end, tail=tail), batch)
            )
            if shifts_left and self.settings.shifts:
                # Every later input a tick or two earlier (or later): what a car that is now
                # ahead (or behind) needs. Their inputs after the stretch differ: no tail.
                shifted = [shift_from(self.work, tick, by)
                           for tick in sorted({low, (low + high) // 2})
                           for by in self.settings.shifts]  # fmt: skip
                states += list(
                    self._pool.map(partial(self._look, start=point, last_tick=end), shifted)
                )
                batch += shifted
                shifts_left = False
            tries += len(batch)
            progress.tries += len(batch)
            marks = [self._judge(state, end) for state in states]
            better = sorted(
                (index for index in range(len(batch)) if marks[index] > base_mark),
                key=lambda index: marks[index], reverse=True,
            )[:3]  # fmt: skip
            top = self._lasting(point, end, [batch[index] for index in better])
            if top is not None:
                top = better[top]
                before, before_ms = self.work, self.work_ms
                self.work = batch[top]
                ahead = 0.0
                if marks[top][0] == 0 and self.ghost is not None:
                    state = states[top]
                    at = self.ghost.place(end, state.position, state.taken)
                    ahead = 0.0 if at is None else at - end
                settled, moved = self._settle_work(point, (low, high), ahead=ahead)
                found |= settled
                if not settled and self._work_lost():
                    # Further on for a while, but the lap then finishes too late (or not
                    # at all): not a change to build on. Judged as before it.
                    self.work, self.work_ms = before, before_ms
                    progress.work_ms = before_ms
                    progress.undone += 1
                    self.on_progress(progress)
                    continue
                progress.kept += 1
                budget = min(most, tries + more)  # more where it found something
                if moved:  # the inputs after the stretch moved: judge everything anew
                    end = None
                elif self._judge_tick(high) == end:
                    base_mark = marks[top]
                    tail = Tail(high, tail.last, tuple(self.work.changes(high + 1, tail.last)))
                else:  # the working lap's finish moved: judge at the new place
                    end = None
                shifts_left = True  # the car's place moved: try shifts again
            self.on_progress(progress)
        return found

    def _work_lost(self) -> bool:
        """Whether the working lap finishes more than ``work_loss_ms`` later than the best,
        or not at all."""

        if self.work_ms is None:
            return True
        return self.work_ms > self.progress.best_ms + self.settings.work_loss_ms

    def _lasting(self, point: SavePoint | None, end: int, laps: list[LapInputs]) -> int | None:
        """The first of ``laps`` (tries that did better than the working lap at ``end``)
        that still does as well a while later: on the best lap's path, and at least as good
        as the working lap there. A car can look ahead for a moment on its way off the road
        (launched the wrong way over a jump, 12-02). ``None``: none of them."""

        if not laps:
            return None
        later = end + self.settings.look_ahead_ticks
        if self.work_ms is not None:
            later = min(later, self.work_ms // TICK_MS - 1)
        later = min(later, self.work.ticks - 1)
        if later <= end:
            return 0
        base = self._judge(self._look(self.work, start=point, last_tick=later), later)
        for index, lap in enumerate(laps):
            mark = self._judge(self._look(lap, start=point, last_tick=later), later)
            if mark > (0, -math.inf) and mark >= base:
                return index
        return None

    def _settle_work(
        self, point: SavePoint | None, window: tuple[int, int], *, ahead: float = 0.0
    ) -> tuple[bool, bool]:
        """Drive the working lap on to its finish; when that is sooner than the best, drive
        it once more from the race start and keep it as the best. A car ``ahead`` ticks of
        the best lap gets the best lap's later inputs too late: the lap is also driven with
        every input after the stretch moved that many ticks earlier (rounded down and up),
        and the soonest finish of them all is kept as the working lap. Says whether it
        found a faster lap, and whether the working lap's later inputs moved."""

        progress = self.progress
        laps = [self.work]
        for by in sorted({math.floor(ahead), math.ceil(ahead)} - {0}):
            if abs(by) <= 8:
                laps.append(shift_from(self.work, window[1] + 1, -int(by)))
        finishes = list(
            self._pool.map(
                lambda lap: self._drive(lap, start=point, last_tick=lap.ticks - 1), laps
            )
        )
        pick = min(
            range(len(laps)),
            key=lambda index: (finishes[index] is None, finishes[index] or 0, index),
        )
        work, finish = laps[pick], finishes[pick]
        self.work = work
        self.work_ms = progress.work_ms = finish
        moved = pick > 0
        if finish is None or finish >= progress.best_ms:
            return False, moved
        again = self._drive(work, start=None, last_tick=work.ticks - 1)
        if again != finish:
            progress.mismatches += 1
            self.on_note(
                f"a faster lap ({finish / 1000:.3f} s) drove {again_words(again)} from the race "
                "start; not kept"
            )
            return False, moved
        self.best = work.copy()
        progress.best_ms = finish
        progress.finds += 1
        self.on_find(Find(work.copy(), finish, window, progress.tries))
        return True, moved


def again_words(finish: int | None) -> str:
    return "no finish" if finish is None else f"{finish / 1000:.3f} s"
