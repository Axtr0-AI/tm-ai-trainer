"""Cars that keep trying other ways round: detours, and practice from saved points.

Once a league's driver finishes every lap it is kept nearly free of randomness, so that it
can be refined. That also means it only ever improves the line it already has: a faster way
that lies tens of metres from it is never tried. A scouting car drives the same driver but
takes one detour in each race.

A detour takes the wheel. Measured on a trained driver (2026-11-13): a push added to its
steering while it still steers is cancelled at once, because the driver sees itself leave
its line and steers back as hard as it was pushed; 99 % of such laps stayed within 8 m of
the usual line. Holding the steering at one value for a second, whatever the driver wants,
moved the car up to 60 m to the side. So most detours hold the steering; a few still push,
for small changes. Outside the detour the driver is left alone, so the race can be
finished.

What a scout drives is recorded as it was driven, so the learner learns from it like from
any other lap. Nothing here knows any map.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import math
import os
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmrl_speedrun.types import Action

# A detour that holds the steering: for how long. The value held is anywhere from full
# left to full right.
HOLD_LENGTH_S = (0.4, 1.6)
# One detour in this many pushes the steering instead: how strong the push is, as a share
# of full lock, and how long it takes to wander.
PUSH_SHARE = 0.25
PUSH_SIZES = (0.15, 0.3, 0.5)
PUSH_WANDER_S = (0.5, 1.5)
PUSH_LENGTH_S = (1.5, 5.0)
# During a detour, how often the pedals are held another way, and for how long. Seldom: a
# detour that also brakes arrives wherever it goes too slowly to tell whether it is faster.
PEDAL_CHANGES_PER_S = 0.2
PEDAL_HOLD_S = (0.2, 0.8)
# (throttle, brake): coast, full throttle, brake, and both.
PEDAL_CHOICES = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
DEFAULT_LAP_S = 20.0
# In a race taken up at a saved point the detour comes within this long of the start: the
# point was picked to try something from, and most of what follows it is known ground.
SOON_S = 1.0


@dataclass(frozen=True, slots=True)
class DetourPlan:
    """One race's detour: when, and either the steering value held (``hold``) or the size
    of a wandering push and how slowly it wanders."""

    start_s: float
    end_s: float
    hold: float | None = None
    push: float = 0.0
    wander_s: float = 1.0


class Detour:
    """Gives a scouting car its detour. ``new_lap`` before each race, ``apply`` per decision."""

    def __init__(self, seed: int, period_s: float) -> None:
        if not period_s > 0:
            raise ValueError("the decision period must be positive")
        self.period_s = period_s
        self._rng = np.random.default_rng(seed)
        self.plan = DetourPlan(0.0, 0.0)
        self._push = 0.0
        self._pedals: tuple[float, float] | None = None
        self._pedals_until_s = 0.0
        self.changed_decisions = 0

    def new_lap(
        self, lap_time_s: float | None = None, from_s: float = 0.0, *, soon: bool = False
    ) -> DetourPlan:
        """Draw the next race's detour. ``lap_time_s`` is about how long a lap takes, so
        the detour can fall anywhere in it; ``from_s`` is the race time the driving starts
        at, and ``soon`` puts the detour right after it (a race taken up at a saved point)."""

        lap = DEFAULT_LAP_S if lap_time_s is None or not lap_time_s > 0 else float(lap_time_s)
        pushing = self._rng.random() < PUSH_SHARE
        length = float(self._rng.uniform(*(PUSH_LENGTH_S if pushing else HOLD_LENGTH_S)))
        latest = from_s + SOON_S if soon else max(lap - length, from_s)
        start = float(self._rng.uniform(from_s, latest))
        if pushing:
            self.plan = DetourPlan(
                start,
                start + length,
                push=float(self._rng.choice(PUSH_SIZES)),
                wander_s=float(self._rng.choice(PUSH_WANDER_S)),
            )
        else:
            self.plan = DetourPlan(start, start + length, hold=float(self._rng.uniform(-1.0, 1.0)))
        self._push = 0.0
        self._pedals = None
        self._pedals_until_s = 0.0
        return self.plan

    def rest(self) -> DetourPlan:
        """No detour in the next race: the driver is left alone throughout."""

        self.plan = DetourPlan(0.0, 0.0)
        self._push = 0.0
        self._pedals = None
        return self.plan

    def apply(self, action: Action, race_time_s: float) -> Action:
        """The action to drive at this moment of the race: the driver's own outside the
        detour; inside it the steering held or pushed."""

        plan = self.plan
        if not plan.start_s <= race_time_s < plan.end_s:
            self._push = 0.0
            self._pedals = None
            return action
        if plan.hold is not None:
            steering = plan.hold
        else:
            # A wandering push whose size settles at ``plan.push`` (an Ornstein-Uhlenbeck
            # step).
            keep = math.exp(-self.period_s / plan.wander_s)
            self._push = keep * self._push + plan.push * math.sqrt(1.0 - keep * keep) * float(
                self._rng.normal()
            )
            steering = min(1.0, max(-1.0, action.steering + self._push))
        if self._pedals is not None and race_time_s >= self._pedals_until_s:
            self._pedals = None
        if self._pedals is None and self._rng.random() < PEDAL_CHANGES_PER_S * self.period_s:
            self._pedals = PEDAL_CHOICES[int(self._rng.integers(len(PEDAL_CHOICES)))]
            self._pedals_until_s = race_time_s + float(self._rng.uniform(*PEDAL_HOLD_S))
        throttle, brake = (action.throttle, action.brake) if self._pedals is None else self._pedals
        self.changed_decisions += 1
        return Action(steering, throttle, brake)


# --------------------------------------------------------------------------------------
# Practice from saved points
# --------------------------------------------------------------------------------------

# A detour takes a car somewhere new once and the race goes on. Whether that somewhere is
# better only shows if the rest of the lap is driven well from there, and a driver that has
# never been there drives it badly: it arrives at a speed or on a side of the road it does
# not know. So a scouting car also saves moments of its races in the simulator and takes
# races up again from them, many times, the way a driver practises one corner. The places
# least practised are picked most, which is how a place reached once by a detour gets driven
# from until it is known. Everything practised is the car's own driving from a state it
# reached itself; what a league's champion is timed on stays whole laps from the start.

SAVE_EVERY_DECISIONS = 10
PRACTICE_SHARE = 0.7
PLACE_LENGTH_M = 40.0
PLACE_WIDTH_M = 15.0
# Of two moments at one place the faster is kept: speed is what a car takes with it from
# there, whereas the time it took to get there is spent. (Measured 2026-11-13: the first
# races to take a boost the driver never took arrived seconds late, after a clumsy detour,
# and were 60 km/h faster from there to the finish. Kept by time, they were thrown away.)
# A faster moment must be this much faster to replace the one held.
FASTER_BY_MPS = 0.5
# How much more a place is practised for each tenth its moment is faster than is usual at
# that distance round the lap, beyond a first 8 %: the difference between two lines through
# a bend is a few per cent, a boost the driver never took is 15 % or more. Unlike newness
# this does not wear off with practice: it lasts until the driver itself is that fast there.
FASTER_WEIGHT = 5.0
FASTER_FROM = 1.08
# A place few races pass through is a place the driver does not know, and is practised
# from more: by one over the square root of how often it was passed. The driver's own line
# is passed thousands of times; a place only a detour reaches, a handful.
NEWNESS_WEIGHT = 0.2
# Not saved: the last stretch (too little left to practise) and the first moments.
LATEST_SAVE_PROGRESS = 0.95
EARLIEST_SAVE_S = 1.0

# Promising points. A detour that reaches something fast (a boost the driver never took)
# does so clumsily, and what follows is driven at a speed the driver has never had there.
# (Measured 2026-11-14 over 23 minutes of five scouts: 127 races took such a boost; one in
# five of them then crashed before the finish, against almost none of the usual laps, and
# with the finish worth a hundred seconds of driving the learner rightly rated the boost a
# bad deal. Only one practice race in fifty began at boost speed, so that never changed.)
# So a moment that is clearly faster than this car's whole laps are at that point of the
# lap is kept apart as promising, and so are the moments of the same race that led up to
# it. Most practice is from those, with no detour: the driver must learn to finish from
# them by its own driving.
FAST_FROM = 1.06  # times the usual speed there ...
FAST_BY_MPS = 3.0  # ... and at least this much faster
FAST_NEEDS_LAPS = 12  # whole laps timed before anything is called fast
# What is usual at a point of the lap is the speed three quarters of the car's whole
# laps stay under there. A scout's whole laps each hold a detour and many are slow
# after it, so the middle lap is slower than the driver's own driving. (Measured
# 2026-11-14: against the middle of the first five laps, 67 whole laps in two minutes
# were called fast with no boost taken.)
USUAL_SPEED_PERCENTILE = 75.0
FAST_DECISIONS = 10  # a race is fast once it was for this many decisions in a row
LEAD_UP_S = 6.0  # moments this long before a race became fast led up to it
PROMISING_SHARE = 0.6  # of practice races, while there are promising points
PROMISING_CAPACITY = 36
# How likely a promising point is picked: most where the driver succeeds from it about
# half the time (that is where there is most to learn), least where it always or never
# does; never less than this floor.
PROMISING_FLOOR = 0.1
# From a promising point the driver is mostly left alone, to learn to finish from there by
# its own driving. Where it does not get to the fast stretch by itself (a moment before a
# boost that it steers away from), the race takes a detour instead, the more often the
# less the driver succeeds, up to this share: only something other than what the driver
# does can show that staying is better. Such a race does not count as a try.
EXPLORE_MOST = 0.7
# A promising point tried this often by the driver alone without one success is dropped.
DUD_TRIES = 12

# Sharing. A save lives in one car's simulator and is gone when that car stops, and the
# first time a detour reaches something fast is the rare part: a league of five scouts went
# four minutes without one. So a car also writes each promising point down as the actions
# driven from the start of the race to that moment, in a folder of the league. The
# simulator repeats exactly, so another car, or the same car after a restart, drives those
# actions once and has the same moment to save for itself. They are the league's own
# driving and nothing else.
SHARED_FOLDER = "promising-points"
SHARED_CHECK_EVERY_S = 5.0
SHARED_LOADS_PER_CHECK = 2
SHARED_FILES_KEPT = 400
# A rebuilt moment must be the one written down: the same race time and this near in speed.
SAME_SPEED_MPS = 0.2


@dataclass(slots=True)
class PracticePoint:
    """A saved moment: the environment's own save, and where and when it was."""

    point: object
    place: tuple[int, int]
    time_s: float
    speed_mps: float
    progress: float
    practised: int = 0
    promising: bool = False
    tries: int = 0  # races taken up from here since it was found promising
    wins: int = 0  # of those, the ones that were fast and reached the finish
    # Every action driven from the start of the race to this moment (steering, throttle,
    # brake per decision), and the file this car wrote them to for the others.
    actions: tuple[tuple[float, float, float], ...] = ()
    file: Path | None = None

    def better_than(self, other: PracticePoint) -> bool:
        """Faster at the same place; at the same speed, the earlier."""

        if abs(self.speed_mps - other.speed_mps) > FASTER_BY_MPS:
            return self.speed_mps > other.speed_mps
        return self.time_s < other.time_s - 0.05

    @property
    def chance(self) -> float:
        """How likely a race from here is fast and finishes, as far as is known."""

        return (self.wins + 1) / (self.tries + 2)


class PracticeBook:
    """The moments a scouting car has saved, and which to practise from next.

    The environment must offer ``save_point``, ``restore_point`` and ``discard_point`` (the
    tickgym environment does). ``capacity`` is how many saves the simulator lets one car
    hold, less a few spare. ``shared`` is the folder cars of one league write their
    promising points to and read each other's from, ``name`` this car's name in it.
    """

    def __init__(
        self,
        seed: int,
        *,
        capacity: int = 56,
        share: float = PRACTICE_SHARE,
        shared: Path | None = None,
        name: str = "car",
    ) -> None:
        if capacity < 1 or not 0.0 <= share <= 1.0:
            raise ValueError("a practice book needs room for a point and a share from 0 to 1")
        self.capacity = capacity
        self.share = share
        self.shared = shared
        self.name = name
        self.loaded = 0  # promising points rebuilt from what other cars wrote down
        self._written = 0
        self._seen: set[str] = set()
        self._next_check_s: float | None = None
        self._rng = np.random.default_rng(seed)
        self.points: dict[tuple[int, int], PracticePoint] = {}
        self.promising: dict[tuple[int, int], PracticePoint] = {}
        self.passed: dict[tuple[int, int], int] = {}  # how often races came through a place
        self._race: list[PracticePoint] = []  # saved in the race being driven
        # Whether the race just chosen takes a detour (always, except from a promising
        # point the driver is to finish from by itself).
        self.exploring = True
        self.saved = 0
        self.practised = 0
        self.promoted = 0

    def choose(self) -> PracticePoint | None:
        """The point to take the next race up from; ``None`` for a whole lap from the
        start. Promising points come first; of the others, places practised least are the
        likeliest, and so are places where the saved moment is faster than is usual that
        far round the lap."""

        self._race = []
        self.exploring = True
        if not (self.points or self.promising) or self._rng.random() >= self.share:
            return None
        if self.promising and (not self.points or self._rng.random() < PROMISING_SHARE):
            entries = list(self.promising.values())
            weights = np.array(
                [entry.chance * (1.0 - entry.chance) + PROMISING_FLOOR for entry in entries]
            )
        else:
            entries = list(self.points.values())
            weights = self.weights(entries)
        chosen = entries[int(self._rng.choice(len(entries), p=weights / weights.sum()))]
        chosen.practised += 1
        self.practised += 1
        if chosen.promising:
            self.exploring = bool(self._rng.random() < min(EXPLORE_MOST, 1.0 - chosen.chance))
        return chosen

    def weights(self, entries: list[PracticePoint]) -> np.ndarray:
        """How likely each ordinary point is to be practised next (not yet summing to one)."""

        by_distance: dict[int, list[float]] = {}
        for entry in entries:
            by_distance.setdefault(entry.place[0], []).append(entry.speed_mps)
        usual = {distance: float(np.median(speeds)) for distance, speeds in by_distance.items()}
        return np.array(
            [
                1.0 / math.sqrt(1.0 + self.passed.get(entry.place, 0))
                + NEWNESS_WEIGHT / (1.0 + entry.practised)
                + FASTER_WEIGHT
                * 10.0
                * max(0.0, entry.speed_mps / max(usual[entry.place[0]], 1.0) - FASTER_FROM)
                for entry in entries
            ]
        )

    def offer(
        self,
        environment: object,
        result: object,
        decisions: int,
        *,
        fast: bool = False,
        actions: Sequence[tuple[float, float, float]] = (),
    ) -> bool:
        """Maybe save the moment a step just reached. ``fast`` says the car is clearly
        faster here than its whole laps are: such a moment is promising at once.
        ``actions`` is every action driven from the start of the race to this moment (it is
        what lets another car rebuild the moment). Returns whether it was saved."""

        if decisions % SAVE_EVERY_DECISIONS:
            return False
        if result.terminated or result.truncated:  # type: ignore[attr-defined]
            return False
        frame, projection = result.frame, result.projection  # type: ignore[attr-defined]
        time_s = int(frame.race_time_ms) / 1000
        progress = float(projection.progress_fraction)
        if time_s < EARLIEST_SAVE_S or progress > LATEST_SAVE_PROGRESS:
            return False
        place = (
            int(float(projection.arc_length_m) // PLACE_LENGTH_M),
            round(float(projection.signed_lateral_m) / PLACE_WIDTH_M),
        )
        self.passed[place] = self.passed.get(place, 0) + 1
        candidate = PracticePoint(None, place, time_s, float(frame.speed_mps), progress)
        if fast:
            if not self._room_among_promising(environment, candidate):
                return False
            candidate.promising = True
            candidate.actions = tuple(actions)
            candidate.point = environment.save_point(result)  # type: ignore[attr-defined]
            self.promising[place] = candidate
            self._fit(environment)
            self.saved += 1
            self.promoted += 1
            self._write_down(candidate)
            return True
        held = self.points.get(place)
        if held is not None and not candidate.better_than(held):
            return False
        if held is not None:
            self._drop(environment, held)
        candidate.actions = tuple(actions)
        candidate.point = environment.save_point(result)  # type: ignore[attr-defined]
        self.points[place] = candidate
        self._race.append(candidate)
        self._fit(environment)
        self.saved += 1
        return True

    def end_race(
        self,
        environment: object,
        started: PracticePoint | None,
        *,
        fast_from_s: float | None,
        finished: bool,
    ) -> None:
        """The race is over. ``started`` is the point it was taken up from, ``fast_from_s``
        the race time it became clearly faster than the car's whole laps (``None``: never),
        ``finished`` whether it reached the finish. A race from a promising point counts as
        a try of it only if the driver was left alone (``exploring`` was not set)."""

        if started is not None and started.promising and not self.exploring:
            started.tries += 1
            started.wins += fast_from_s is not None and finished
            # A point the driver never gets anywhere fast from only takes practice away
            # from finding something new. (Measured 2026-11-14: five such points, found in
            # a league's first two minutes, took 60 % of its scouts' practice for the next
            # twenty.)
            dud = started.tries >= DUD_TRIES and started.wins == 0 and fast_from_s is None
            if dud and self.promising.get(started.place) is started:
                self._drop(environment, started)
        if fast_from_s is not None:
            # What led up to the fast stretch is worth learning to drive from as well.
            led_up = ([] if started is None else [started]) + self._race
            for entry in led_up:
                if entry.promising or self.points.get(entry.place) is not entry:
                    continue
                if entry.time_s < fast_from_s - LEAD_UP_S:
                    continue
                if not self._room_among_promising(environment, entry):
                    continue
                del self.points[entry.place]
                entry.promising = True
                self.promising[entry.place] = entry
                self.promoted += 1
                self._write_down(entry)
        self._race = []

    def take_shared(self, environment: object, now_s: float | None = None) -> int:
        """Rebuild promising points other cars wrote down (or this car, before a restart)
        at places this car has none. Only between races: the simulator is left in the
        middle of a race, so the caller must start a new one if the number returned (the
        races driven again here) is not zero. ``now_s`` is a clock for the tests."""

        if self.shared is None:
            return 0
        now = time.monotonic() if now_s is None else now_s
        first = self._next_check_s is None
        if not first and now < self._next_check_s:  # type: ignore[operator]
            return 0
        self._next_check_s = now + SHARED_CHECK_EVERY_S
        try:
            files = sorted(
                self.shared.glob("*.json"), key=lambda file: file.stat().st_mtime, reverse=True
            )
        except OSError:
            return 0
        if first:
            # Old sessions leave their files behind: the newest are kept.
            for stale in files[SHARED_FILES_KEPT:]:
                stale.unlink(missing_ok=True)
            files = files[:SHARED_FILES_KEPT]
        driven = 0
        for file in files:
            if file.name in self._seen:
                continue
            self._seen.add(file.name)
            try:
                record = json.loads(file.read_text(encoding="utf-8"))
                place = (int(record["place"][0]), int(record["place"][1]))
                time_s, speed = float(record["time_s"]), float(record["speed_mps"])
                actions = tuple(
                    (float(steering), float(throttle), float(brake))
                    for steering, throttle, brake in record["actions"]
                )
            except (OSError, ValueError, TypeError, KeyError, IndexError):
                continue
            held = self.promising.get(place)
            if held is not None and not (held.tries >= DUD_TRIES and held.wins == 0):
                continue  # this car has a point there that has not failed
            if held is None and len(self.promising) >= min(PROMISING_CAPACITY, self.capacity):
                continue  # full: what this car found itself stays
            if not actions:
                continue
            driven += 1
            result = environment.reset()  # type: ignore[attr-defined]
            for steering, throttle, brake in actions:
                result = environment.step(Action(steering, throttle, brake))  # type: ignore[attr-defined]
                if result.terminated or result.truncated:
                    break
            else:
                frame, projection = result.frame, result.projection
                same = (
                    abs(int(frame.race_time_ms) / 1000 - time_s) < 0.001
                    and abs(float(frame.speed_mps) - speed) <= SAME_SPEED_MPS
                )
                if same:
                    if held is not None:
                        self._drop(environment, held)
                    entry = PracticePoint(
                        environment.save_point(result),  # type: ignore[attr-defined]
                        place,
                        time_s,
                        float(frame.speed_mps),
                        float(projection.progress_fraction),
                        promising=True,
                        actions=actions,
                    )
                    self.promising[place] = entry
                    self._fit(environment)
                    self.loaded += 1
            if driven >= SHARED_LOADS_PER_CHECK:
                break
        return driven

    def _write_down(self, entry: PracticePoint) -> None:
        """Write a promising point to the league's folder for the other cars."""

        if self.shared is None or not entry.actions:
            return
        self._written += 1
        name = f"{self.name}-{time.time_ns() // 1_000_000}-{self._written}.json"
        record = {
            "schema_version": 1,
            "car": self.name,
            "place": list(entry.place),
            "time_s": entry.time_s,
            "speed_mps": entry.speed_mps,
            "progress": entry.progress,
            "actions": [list(action) for action in entry.actions],
        }
        try:
            self.shared.mkdir(parents=True, exist_ok=True)
            temporary = self.shared / (name + ".tmp")
            temporary.write_text(json.dumps(record), encoding="utf-8")
            os.replace(temporary, self.shared / name)
        except OSError:
            return
        entry.file = self.shared / name
        self._seen.add(name)

    def _room_among_promising(self, environment: object, candidate: PracticePoint) -> bool:
        """Make room for ``candidate`` among the promising points; ``False`` when the one
        held at its place is to stay."""

        held = self.promising.get(candidate.place)
        if held is not None:
            dud = held.tries >= DUD_TRIES and held.wins == 0
            if not dud and not candidate.better_than(held):
                return False
            self._drop(environment, held)
        elif len(self.promising) >= min(PROMISING_CAPACITY, self.capacity):
            # Room is made by the point there is least left to learn from: tried often,
            # and nearly always or nearly never a success.
            settled = max(
                self.promising.values(),
                key=lambda entry: entry.tries * abs(entry.chance - 0.5),
            )
            self._drop(environment, settled)
        return True

    def _fit(self, environment: object) -> None:
        """Keep to the simulator's limit: ordinary points give way, the place races pass
        through most first (it is the best known)."""

        while self.points and len(self.points) + len(self.promising) > self.capacity:
            most = max(self.points.values(), key=lambda entry: self.passed.get(entry.place, 0))
            self._drop(environment, most)

    def _drop(self, environment: object, entry: PracticePoint) -> None:
        held = self.promising if entry.promising else self.points
        if held.get(entry.place) is entry:
            del held[entry.place]
        environment.discard_point(entry.point)  # type: ignore[attr-defined]
        if entry.file is not None:
            with contextlib.suppress(OSError):
                entry.file.unlink(missing_ok=True)
            entry.file = None


# --------------------------------------------------------------------------------------
# What a practice race is worth, and what is fast
# --------------------------------------------------------------------------------------

# A race taken up at a saved point reaches the finish at the saved moment's time plus what
# was driven since. The saved moment may have been reached slowly (a detour is clumsy), so
# that sum says little about what was driven since. The fair measure is the time the lap
# would have had with the usual way to the saved point: the time this car's own whole laps
# take to get that far, plus what the practice race took from there. (Measured 2026-11-13:
# practice races that carried a boost the driver never took finished at 15.9 to 17 s by the
# clock, against whole laps of 15.5 s.)

SPLIT_MARKS = np.linspace(0.0, 1.0, 51)  # every 2 % of the way round
SPLIT_LAPS_KEPT = 30


class SplitTimes:
    """How long this car's whole laps take to each point of the lap, and how fast they
    are there."""

    def __init__(self) -> None:
        self._laps: list[np.ndarray] = []
        self._lap_speeds: list[np.ndarray] = []
        self._times = np.full(len(SPLIT_MARKS), np.nan)
        self._speeds = np.full(len(SPLIT_MARKS), np.nan)
        self._last: tuple[float, float] | None = None
        self._next = 0
        # Worked out when a lap is added, not when asked: a car asks at every decision.
        # (Measured 2026-11-14: working the usual speeds out at each decision made scouts
        # drive 2.5 times fewer races.)
        self._best: tuple[np.ndarray, np.ndarray] | None = None  # marks, fastest times
        self._usual: tuple[list[float], list[float]] | None = None  # marks, usual speeds

    def start(self) -> None:
        """A whole lap begins."""

        self._times = np.full(len(SPLIT_MARKS), np.nan)
        self._speeds = np.full(len(SPLIT_MARKS), np.nan)
        self._last = None
        self._next = 0

    def see(self, progress: float, time_s: float, speed_mps: float = float("nan")) -> None:
        """The lap has got ``progress`` of the way round at race time ``time_s``."""

        if self._last is None:
            self._last = (min(progress, 0.0), min(time_s, 0.0))
        before, before_s = self._last
        while self._next < len(SPLIT_MARKS) and progress >= SPLIT_MARKS[self._next]:
            mark = float(SPLIT_MARKS[self._next])
            share = 1.0 if progress <= before else (mark - before) / (progress - before)
            self._times[self._next] = before_s + min(1.0, max(0.0, share)) * (time_s - before_s)
            self._speeds[self._next] = speed_mps
            self._next += 1
        if progress > before:
            self._last = (progress, time_s)

    def finish(self) -> None:
        """The lap being seen reached the finish: it counts."""

        self._laps.append(self._times)
        self._lap_speeds.append(self._speeds)
        del self._laps[:-SPLIT_LAPS_KEPT]
        del self._lap_speeds[:-SPLIT_LAPS_KEPT]
        self._times = np.full(len(SPLIT_MARKS), np.nan)
        self._speeds = np.full(len(SPLIT_MARKS), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            best = np.nanmin(np.stack(self._laps), axis=0)
            usual = np.nanpercentile(np.stack(self._lap_speeds), USUAL_SPEED_PERCENTILE, axis=0)
        known = ~np.isnan(best)
        self._best = (SPLIT_MARKS[known], best[known]) if known.any() else None
        known = ~np.isnan(usual)
        self._usual = None
        if len(self._lap_speeds) >= FAST_NEEDS_LAPS and known.any():
            self._usual = (SPLIT_MARKS[known].tolist(), usual[known].tolist())

    def usual_s(self, progress: float) -> float | None:
        """The fastest time, over the laps kept, to get ``progress`` of the way round;
        ``None`` while no whole lap has been timed that far."""

        if self._best is None:
            return None
        marks, best = self._best
        if progress > float(marks[-1]) or progress < 0.0:
            return None
        return float(np.interp(progress, marks, best))

    def lap_worth_ms(self, start_progress: float, start_s: float, finish_s: float) -> int | None:
        """What a race taken up at a saved point is worth as a lap time."""

        usual = self.usual_s(start_progress)
        return None if usual is None else round((usual + finish_s - start_s) * 1000)

    def usual_speed_mps(self, progress: float) -> float | None:
        """The usual speed, over the laps kept, about ``progress`` of the way round;
        ``None`` until enough whole laps were timed. It is the larger of the speeds at the
        two marks either side, so that a car gathering speed between two marks, or just
        past a boost pad its laps take as well, is not taken for faster than usual."""

        if self._usual is None:
            return None
        marks, speeds = self._usual
        if not 0.0 <= progress <= marks[-1]:
            return None
        upper = min(bisect.bisect_left(marks, progress), len(marks) - 1)
        return max(speeds[max(upper - 1, 0)], speeds[upper])

    def is_fast(self, progress: float, speed_mps: float) -> bool:
        """Whether ``speed_mps`` is clearly more than this car's whole laps have there."""

        usual = self.usual_speed_mps(progress)
        return usual is not None and speed_mps >= max(FAST_FROM * usual, usual + FAST_BY_MPS)
