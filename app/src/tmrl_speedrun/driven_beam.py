"""A beam search in which the AI's own network drives every try (closed loop): the owner's
pick of 2026-12-07 ("I guess we can try 1") after the input beam (beam_search.py) stalled on
Jingle at 15.658 s. A TAS tool: what it finds is a list of inputs kept apart from the AI,
never trained on.

Why. The input beam drives on after a change with the start lap's old inputs at the same
place on its path. A car that has gained a little is somewhere slightly different, and the
old inputs, made for the old car, stop fitting: on Jingle every early gain died in the
banked climb and the S-bend after it. Here the network drives on after every change, seeing
where the car really is, so it steers the new car as it would in a race.

How it works. The race is driven a stretch (``chunk`` decisions, 0.1 s) at a time, keeping the
``width`` best runs, each saved in the simulator. From each run the stretch is driven in a
dozen or so ways: as the network chooses, the network's wheel a little more or less (for the
whole stretch, or its first decision), a lift, a brake, the network's own random choices
(its training noise), and random mixes. After the stretch the network drives every try on
for ``judge`` decisions (1 s), and the try is judged by its place on the start lap's path and
its speed (as the input beam judges), or by its finish once the finish is in reach. The start
lap itself (the anchor: the network's own lap, or a lap an earlier search found) is always
kept, so the result is never slower. A try that finishes is a whole lap; a faster one is
played again from the race start as the simulator got its inputs (no network), and counts
only when it finishes in the same time there.

All the cars step together, with one network call for all of them: Python, not the
simulator, is the limit (12-07: 2,150 decisions a second with 16 gyms, 1,100 one at a time).
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from tmrl_speedrun.brute_force import (
    GHOST_ACROSS_MIN,
    TICK_MS,
    BruteForceError,
    CarState,
    Ghost,
    LapInputs,
)

# A run that finished ranks above any that has not, and a sooner finish above a later one.
FINISH_MARK = 1_000_000.0

# What the simulator got for one decision: (ticks, steering level, gas, brake).
Inputs = tuple[int, int, bool, bool]

# The network: observations (n, d) and whether to drive deterministically -> actions (n, 3),
# each (steering -1..1, gas 0..1, brake 0..1).
Policy = Callable[[np.ndarray, bool], np.ndarray]


@dataclass(frozen=True, slots=True)
class CarStep:
    """One decision driven: what the network sees next, where the car is, whether the race
    is over (finished, or ended by the environment), and what the simulator got."""

    observation: np.ndarray
    state: CarState
    ended: bool
    sent: Inputs


class Car(Protocol):
    """A car in a simulator gym that steps one decision at a time. A point one car saves
    can be driven on from by any car of the search (one simulator session)."""

    def reset(self) -> np.ndarray: ...

    def restore(self, point: Any) -> np.ndarray: ...

    def step(self, action: np.ndarray) -> CarStep: ...

    def save(self) -> Any: ...

    def drop(self, point: Any) -> None: ...

    def replay(self, inputs: Sequence[Inputs]) -> int | None:
        """The finish time of these inputs from the race start, played as they are."""
        ...

    def trace(self, inputs: Sequence[Inputs]) -> list[CarState]:
        """Where the car is after every tick of these inputs from the race start."""
        ...


@dataclass(frozen=True, slots=True)
class DrivenSettings:
    width: int = 30  # runs kept after each stretch
    chunk: int = 2  # decisions in a stretch (0.1 s at 20 a second)
    judge: int = 20  # decisions the network drives on before a try is judged (1 s)
    speed_weight_s: float = 0.3  # as BeamSettings.speed_weight_s
    per_parent: int = 4  # most runs kept from one run's tries
    steer_offsets: tuple[float, ...] = (0.05, 0.15, 0.35)  # the wheel more and less, stretch
    first_offsets: tuple[float, ...] = (0.15,)  # ... the stretch's first decision only
    lift: bool = True  # a try with the gas off for the stretch's first decision
    brake: bool = True  # ... and one with the brake on
    samples: int = 2  # tries with the network's own random choices in the stretch
    random_tries: int = 2  # random wheel turns, now and then a lift or brake
    random_steer: float = 0.2
    lead_slots: int = 5  # runs kept for being furthest ahead on the path, whatever their mark
    off_m: float = 12.0  # as BeamSettings.off_m (a car re-planned by the network may differ)
    across_share: float = 0.25
    late_ticks: int = 60  # past the start lap's finish a run is too slow to go on
    from_decision: int = 0  # the search starts here (the anchor's lap before)
    seed: int = 1
    # Tries whose stretch starts this close to the start lap's finish (seconds) are driven to
    # the finish and judged by it (0: only once a try's judging would reach the finish). On
    # Jingle the 15.658 s TAS lap leaves the network's line 1.5 s out, slower, for a shorter
    # way into the finish (12-07): judged by place on the network's path it would lose.
    finish_s: float = 0.0
    # In those tries, also the wheel this much more and less held to the finish, so that the
    # network does not take the car back to its own line straight after the stretch.
    held_offsets: tuple[float, ...] = (0.05, 0.15, 0.35)


@dataclass(eq=False, slots=True)
class Run:
    """A run kept in the beam: ``decisions`` driven from the race start, saved there."""

    decisions: int
    point: Any | None
    parent: Run | None
    actions: np.ndarray  # (k, 3): what was asked for in its own stretch
    sent: list[Inputs]  # what the simulator got in its own stretch
    pure: bool  # the anchor's own run
    mark: float = 0.0
    lead: float | None = None


@dataclass(eq=False, slots=True)
class Try:
    """One way to drive a run's next stretch, then the network (or, for the anchor's own
    try, the anchor's lap) on until it is judged."""

    run: Run
    label: str
    stretch: int  # decisions in its stretch
    total: int  # decisions it drives at most
    by_finish: bool
    change: Callable[[int, np.ndarray], np.ndarray] | None = None
    sample: bool = False  # the stretch's actions are the network's random choices
    follow: bool = False  # the anchor's own actions throughout (the anchor's run)
    actions: list[np.ndarray] = field(default_factory=list)
    sent: list[Inputs] = field(default_factory=list)
    state: CarState | None = None
    ended_at: int | None = None  # the decision (of this try) the race ended at
    mark: float | None = None
    lead: float | None = None

    @property
    def pure(self) -> bool:
        return self.follow and self.run.pure


@dataclass(frozen=True, slots=True)
class DrivenFind:
    lap: LapInputs  # the whole lap's inputs, tick by tick
    actions: np.ndarray  # (n, 3) what was asked for, decision by decision
    finish_ms: int
    window: tuple[int, int]  # the ticks of the stretch where it parted from its parent
    tries: int


@dataclass(slots=True)
class DrivenProgress:
    start_ms: int
    best_ms: int
    round: int = 0
    tick: int = 0  # where the beam is (the race tick its runs reached)
    width: int = 0
    tries: int = 0
    decisions: int = 0
    finds: int = 0
    mismatches: int = 0
    lead_ticks: float | None = None  # the best run's mark (ticks ahead, speed counted)
    ahead_ticks: float | None = None  # the run furthest ahead on the path
    pure_mark: float | None = None  # the anchor's own run's mark (about 0)
    finished: int = 0  # tries that finished, this round
    started: float = field(default_factory=time.monotonic)

    def tries_per_second(self) -> float:
        return self.tries / max(1e-6, time.monotonic() - self.started)

    def decisions_per_second(self) -> float:
        return self.decisions / max(1e-6, time.monotonic() - self.started)


def lap_inputs(sent: Sequence[Inputs], seed: int, extra_ticks: int = 0) -> LapInputs:
    """Decisions' inputs as a lap, tick by tick; the last held on ``extra_ticks`` more."""

    if not sent:
        raise BruteForceError("no inputs")
    steer = np.concatenate([np.full(n, level, dtype=np.int16) for n, level, _g, _b in sent])
    accel = np.concatenate([np.full(n, gas, dtype=bool) for n, _l, gas, _b in sent])
    brake = np.concatenate([np.full(n, stop, dtype=bool) for n, _l, _g, stop in sent])
    if extra_ticks > 0:
        steer = np.concatenate((steer, np.repeat(steer[-1:], extra_ticks)))
        accel = np.concatenate((accel, np.repeat(accel[-1:], extra_ticks)))
        brake = np.concatenate((brake, np.repeat(brake[-1:], extra_ticks)))
    return LapInputs(int(seed), steer, accel, brake)


class DrivenBeam:
    """The search. ``cars`` are gyms on one simulator session; ``policy`` is the network."""

    def __init__(
        self,
        cars: Sequence[Car],
        policy: Policy,
        settings: DrivenSettings | None = None,
        *,
        seed: int = 1,  # the race's seed (the simulator's), kept in the laps found
        ticks_per_decision: int = 5,
        anchor: np.ndarray | None = None,  # (n, 3) actions of a lap to start from
        should_stop: Callable[[], bool] = lambda: False,
        on_find: Callable[[DrivenFind], None] = lambda find: None,
        on_progress: Callable[[DrivenProgress], None] = lambda progress: None,
        on_note: Callable[[str], None] = lambda note: None,
    ) -> None:
        if not cars:
            raise BruteForceError("no simulator gym to drive in")
        self.cars = list(cars)
        self.policy = policy
        self.settings = settings or DrivenSettings()
        if self.settings.width < 1 or self.settings.chunk < 1 or self.settings.judge < 1:
            raise BruteForceError("the search needs a width, a stretch and a judging time")
        self.seed = seed
        self.tps = ticks_per_decision
        self.rng = np.random.default_rng(self.settings.seed)
        self.should_stop = should_stop
        self.on_find = on_find
        self.on_progress = on_progress
        self.on_note = on_note
        self.anchor = None if anchor is None else np.asarray(anchor, dtype=np.float64)
        self.anchor_sent: list[Inputs] = []
        self.best_actions: np.ndarray | None = None  # the fastest lap found, for the next round
        self._pool = ThreadPoolExecutor(len(self.cars), thread_name_prefix="driven")
        self.progress = DrivenProgress(start_ms=0, best_ms=0)
        self._held: list[Run] = []

    def close(self) -> None:
        self._release(self._held)
        self._held = []
        self._pool.shutdown(wait=True)

    # ------------------------------------------------------------ the anchor lap

    def check_start(self) -> int:
        """Drive the anchor from the race start (the network's own lap when none was given)
        and take its path; refused when it does not finish."""

        car = self.cars[0]
        observation = np.asarray(car.reset(), dtype=np.float32)
        actions: list[np.ndarray] = []
        sent: list[Inputs] = []
        finish: int | None = None
        anchor = self.anchor
        limit = 100_000 // (self.tps * TICK_MS) if anchor is None else len(anchor)
        for index in range(limit):
            if anchor is not None:
                action = anchor[index]
            else:
                action = np.asarray(self.policy(observation[None, :], True)[0], dtype=np.float64)
            step = car.step(action)
            actions.append(action)
            sent.append(step.sent)
            observation = np.asarray(step.observation, dtype=np.float32)
            if step.ended:
                finish = step.state.finish_ms
                break
        if finish is None:
            raise BruteForceError("the start lap does not finish in the simulator")
        self.anchor = np.asarray(actions, dtype=np.float64)
        self.anchor_sent = sent
        again = car.replay(sent)
        if again != finish:
            raise BruteForceError(
                f"the start lap finished in {finish / 1000:.3f} s driven and in "
                f"{'no time' if again is None else f'{again / 1000:.3f} s'} played back"
            )
        states = car.trace(sent)
        if not states or states[-1].finish_ms is None:
            raise BruteForceError("the start lap's path does not reach the finish")
        self.ghost = Ghost(states)
        self.finish_tick = len(states) - 1
        if self.progress.start_ms == 0:
            self.progress = DrivenProgress(start_ms=finish, best_ms=finish)
        return finish

    # ------------------------------------------------------------ the search

    def run(self, rounds: int = 1) -> str:
        """Rounds over the whole lap; each after one that found a faster lap starts from
        it (the anchor). Ends "stopped", "dry" (a round found nothing) or "done"."""

        if self.progress.start_ms == 0:
            self.check_start()
        for number in range(1, max(1, rounds) + 1):
            self.progress.round = number
            before = self.progress.best_ms
            if number > 1:
                self.anchor = self.best_actions
                self.check_start()
            result = self._round()
            if result == "stopped":
                return "stopped"
            if self.progress.best_ms >= before:
                return "dry"
        return "done"

    def _round(self) -> str:
        settings = self.settings
        progress = self.progress
        progress.finished = 0
        anchor = self.anchor
        assert anchor is not None
        first = max(0, min(settings.from_decision, len(anchor) - 2))
        root = self._root(first)
        beam = [root]
        self._held = [root]
        limit = (self.finish_tick + settings.late_ticks + 1) // self.tps
        try:
            while beam:
                if self.should_stop():
                    return "stopped"
                at = beam[0].decisions
                if at >= limit:
                    break
                tries = [made for run in beam for made in self._tries(run)]
                self._drive_all(tries)
                progress.tries += len(tries)
                for made in tries:
                    self._judge(made)
                self._finishes(tries)
                kept = self._select(tries)
                new = [run for run in self._keep_all(kept) if run is not None]
                self._release(beam)
                beam = new
                self._held = beam
                progress.tick = beam[0].decisions * self.tps - 1 if beam else progress.tick
                progress.width = len(beam)
                marks = [run.mark for run in beam if not run.pure]
                progress.lead_ticks = max(marks) if marks else None
                leads = [run.lead for run in beam if run.lead is not None and not run.pure]
                progress.ahead_ticks = max(leads) if leads else None
                pure = next((run for run in beam if run.pure), None)
                progress.pure_mark = None if pure is None else pure.mark
                self.on_progress(progress)
        finally:
            self._release(self._held)
            self._held = []
        return "done"

    def _root(self, decisions: int) -> Run:
        """The anchor driven to ``decisions`` and saved there."""

        anchor = self.anchor
        assert anchor is not None
        car = self.cars[0]
        car.reset()
        for index in range(decisions):
            car.step(anchor[index])
        point = car.save()
        return Run(
            decisions, point, None, anchor[:decisions].copy(), list(self.anchor_sent[:decisions]),
            True,
        )  # fmt: skip

    def _release(self, runs: Sequence[Run]) -> None:
        for run in runs:
            point, run.point = run.point, None
            if point is not None:
                self.cars[0].drop(point)

    # ------------------------------------------------------------ one stretch

    def _judging(self, run: Run) -> tuple[int, int, bool]:
        """A try from ``run``: its stretch, the decisions it drives at most, and whether it
        is judged by its finish."""

        settings = self.settings
        stretch = settings.chunk
        total = stretch + settings.judge
        judge_tick = (run.decisions + total) * self.tps - 1
        near = round(settings.finish_s * 1000 / TICK_MS)
        early = near > 0 and run.decisions * self.tps >= self.finish_tick - near
        if judge_tick < self.finish_tick - 2 and not early:
            return stretch, total, False
        last = (self.finish_tick + settings.late_ticks + 1) // self.tps
        return stretch, max(stretch, last - run.decisions), True

    def _tries(self, run: Run) -> list[Try]:
        settings = self.settings
        stretch, total, by_finish = self._judging(run)
        made: list[Try] = []

        def add(
            label: str,
            change: Callable[[int, np.ndarray], np.ndarray] | None = None,
            *,
            sample: bool = False,
            follow: bool = False,
        ) -> None:
            made.append(
                Try(run, label, stretch, total, by_finish, change, sample=sample, follow=follow)
            )

        def wheel(amount: float, decisions: int) -> Callable[[int, np.ndarray], np.ndarray]:
            def change(index: int, action: np.ndarray) -> np.ndarray:
                if index >= decisions:
                    return action
                new = action.copy()
                new[0] = min(1.0, max(-1.0, new[0] + amount))
                return new

            return change

        def pedal(slot: int, value: float) -> Callable[[int, np.ndarray], np.ndarray]:
            def change(index: int, action: np.ndarray) -> np.ndarray:
                if index > 0:
                    return action
                new = action.copy()
                new[slot] = value
                return new

            return change

        if run.pure:
            add("anchor", follow=True)
        add("net")
        for amount in settings.steer_offsets:
            for sign in (1.0, -1.0):
                add(f"wheel {sign * amount:+.2f}", wheel(sign * amount, stretch))
        for amount in settings.first_offsets:
            for sign in (1.0, -1.0):
                add(f"wheel {sign * amount:+.2f} first", wheel(sign * amount, 1))
        if settings.lift:
            add("lift", pedal(1, 0.0))
        if settings.brake:
            add("brake", pedal(2, 1.0))
        for _ in range(settings.samples):
            add("sample", sample=True)
        for _ in range(settings.random_tries):
            add("random", self._random_change(stretch))
        if by_finish:
            for amount in settings.held_offsets:
                for sign in (1.0, -1.0):
                    add(f"wheel {sign * amount:+.2f} held", wheel(sign * amount, total))
        return made

    def _random_change(self, stretch: int) -> Callable[[int, np.ndarray], np.ndarray]:
        rng = self.rng
        turns = rng.normal(0.0, self.settings.random_steer, stretch)
        lift = int(rng.integers(0, stretch)) if rng.random() < 0.25 else -1
        brake = int(rng.integers(0, stretch)) if rng.random() < 0.15 else -1

        def change(index: int, action: np.ndarray) -> np.ndarray:
            if index >= stretch:
                return action
            new = action.copy()
            new[0] = min(1.0, max(-1.0, new[0] + turns[index]))
            if index == lift:
                new[1] = 0.0
            if index == brake:
                new[2] = 1.0
            return new

        return change

    def _drive_all(self, tries: Sequence[Try]) -> None:
        """Drive every try, all cars stepping together: each decision, one network call for
        every car, then every car steps at once. A car whose try is over takes the next."""

        cars = self.cars
        anchor = self.anchor
        assert anchor is not None
        pending = deque(tries)
        active: dict[int, list[Any]] = {}  # car index -> [try, observation]
        pool = self._pool
        while pending or active:
            starts = [(index, pending.popleft()) for index in range(len(cars))
                      if index not in active and pending]  # fmt: skip
            if starts:
                seen = pool.map(lambda job: cars[job[0]].restore(job[1].run.point), starts)
                for (index, made), observation in zip(starts, seen, strict=True):
                    active[index] = [made, np.asarray(observation, dtype=np.float32)]
            order = list(active)
            observations = np.stack([active[index][1] for index in order])
            chosen = np.asarray(self.policy(observations, True), dtype=np.float64)
            wanted = [row for row, index in enumerate(order) if self._sampling(active[index][0])]
            if wanted:
                chosen[wanted] = np.asarray(self.policy(observations[wanted], False))
            actions: list[np.ndarray] = []
            for row, index in enumerate(order):
                made = active[index][0]
                step = len(made.actions)
                at = made.run.decisions + step
                if made.follow and at < len(anchor):
                    action = anchor[at].copy()
                else:
                    action = chosen[row].copy()
                    if made.change is not None:  # each change keeps to its own decisions
                        action = made.change(step, action)
                actions.append(action)
            done = pool.map(lambda job: cars[job[0]].step(job[1]), zip(order, actions, strict=True))
            self.progress.decisions += len(order)
            for index, action, result in zip(order, actions, done, strict=True):
                made = active[index][0]
                made.actions.append(action)
                made.sent.append(result.sent)
                active[index][1] = np.asarray(result.observation, dtype=np.float32)
                if result.ended or len(made.actions) >= made.total:
                    made.state = result.state
                    if result.ended:
                        made.ended_at = len(made.actions)
                    del active[index]

    @staticmethod
    def _sampling(made: Try) -> bool:
        """In its stretch, with the network's own random choices."""

        return made.sample and len(made.actions) < made.stretch

    def _judge(self, made: Try) -> None:
        state = made.state
        if state is None:
            return
        if state.finish_ms is not None:
            made.mark = FINISH_MARK + (self.progress.start_ms - state.finish_ms) / TICK_MS
            return
        if made.ended_at is not None or made.by_finish:
            return  # ended by the environment, or did not finish in time
        tick = (made.run.decisions + len(made.actions)) * self.tps - 1
        made.mark, made.lead = self._mark(tick, state)

    def _mark(self, tick: int, state: CarState) -> tuple[float | None, float | None]:
        """As the input beam's: the mark, and the ticks ahead of the start lap on its path
        (None, None: off the path or heading another way)."""

        settings = self.settings
        ghost = self.ghost
        at = ghost.place(tick, state.position, state.taken, off_m=settings.off_m)
        if at is None or not np.isfinite(np.asarray(state.velocity, dtype=np.float64)).all():
            return None, None
        index = min(ghost.ticks - 1, max(0, round(at)))
        speed = float(ghost.speeds[index])
        way = ghost.velocities[index]
        norm = float(np.linalg.norm(way))
        if norm < 1e-3:
            along, across = float(state.speed), 0.0
        else:
            velocity = np.asarray(state.velocity, dtype=np.float64)
            along = float(velocity @ (way / norm))
            across = float(np.linalg.norm(velocity - along * way / norm))
            if across > max(GHOST_ACROSS_MIN, settings.across_share * speed):
                return None, None
        lead = at - tick
        weight = settings.speed_weight_s
        return lead + 100.0 * weight * (along - speed - across) / speed, lead

    def _whole(self, made: Try) -> tuple[list[np.ndarray], list[Inputs]]:
        parts: list[Run] = []
        run: Run | None = made.run
        while run is not None:
            parts.append(run)
            run = run.parent
        actions: list[np.ndarray] = []
        sent: list[Inputs] = []
        for part in reversed(parts):
            actions.extend(part.actions)
            sent.extend(part.sent)
        actions.extend(made.actions)
        sent.extend(made.sent)
        return actions, sent

    def _finishes(self, tries: Sequence[Try]) -> None:
        """Tries that finished sooner than the best: played again from the race start."""

        progress = self.progress
        done = [
            (made.state.finish_ms, made)
            for made in tries
            if made.state is not None and made.state.finish_ms is not None
        ]
        progress.finished += len(done)
        done.sort(key=lambda pair: pair[0])
        for finish, made in done:
            if finish >= progress.best_ms:
                break
            actions, sent = self._whole(made)
            again = self.cars[0].replay(sent)
            if again != finish:
                progress.mismatches += 1
                self.on_note(
                    f"a {finish / 1000:.3f} s lap finished in "
                    f"{'no time' if again is None else f'{again / 1000:.3f} s'} from the start"
                )
                continue
            progress.best_ms = finish
            progress.finds += 1
            self.best_actions = np.asarray(actions, dtype=np.float64)
            low = made.run.decisions * self.tps
            window = (low, low + made.stretch * self.tps - 1)
            lap = lap_inputs(sent, self.seed)
            self.on_find(DrivenFind(lap, self.best_actions, finish, window, progress.tries))
            break  # the fastest that plays the same from the start

    def _select(self, tries: Sequence[Try]) -> list[Try]:
        """The best tries to keep on with: at most ``per_parent`` from one run, none the same
        as one kept (the same place and speed), the anchor's own always."""

        settings = self.settings
        ranked = sorted(
            (made for made in tries if made.mark is not None and not self._ended(made)),
            key=lambda made: -float(made.mark),  # type: ignore[arg-type]
        )
        kept: list[Try] = []
        seen: set[tuple[float, ...]] = set()
        per_run: dict[int, int] = {}

        def take(made: Try) -> None:
            if per_run.get(id(made.run), 0) >= settings.per_parent:
                return
            state = made.state
            assert state is not None
            key = (*(round(value, 3) for value in state.position), round(state.speed, 3))
            if key in seen:
                return
            seen.add(key)
            per_run[id(made.run)] = per_run.get(id(made.run), 0) + 1
            kept.append(made)

        pure = next((made for made in tries if made.pure), None)
        if pure is not None and not self._ended(pure) and pure.state is not None:
            take(pure)  # first, so that a same place found by another try is not kept twice
        slots = min(settings.lead_slots, settings.width)
        ahead = sorted(
            (made for made in ranked if made.lead is not None),
            key=lambda made: -float(made.lead),  # type: ignore[arg-type]
        )
        for made in ahead:
            if len(kept) >= slots + (pure is not None):
                break
            if made not in kept:
                take(made)
        for made in ranked:
            if len(kept) >= settings.width:
                break
            if made not in kept:
                take(made)
        return kept

    @staticmethod
    def _ended(made: Try) -> bool:
        """The race ended inside its own stretch: nothing to drive on from."""

        return made.ended_at is not None and made.ended_at <= made.stretch

    def _keep_all(self, kept: Sequence[Try]) -> list[Run | None]:
        """Drive each kept try's stretch again (its own actions, no network), and save it."""

        cars = self.cars

        def keep(job: tuple[Car, Try]) -> Run | str:
            car, made = job
            car.restore(made.run.point)
            sent: list[Inputs] = []
            for action in made.actions[: made.stretch]:
                step = car.step(action)
                sent.append(step.sent)
                if step.ended:
                    return "ended"
            if sent != made.sent[: made.stretch]:
                return "differs"
            return Run(
                made.run.decisions + made.stretch, car.save(), made.run,
                np.asarray(made.actions[: made.stretch], dtype=np.float64), sent,
                made.pure, float(made.mark or 0.0), made.lead,
            )  # fmt: skip

        runs: list[Run | None] = []
        for low in range(0, len(kept), len(cars)):
            batch = list(zip(cars, kept[low : low + len(cars)], strict=False))
            for result in self._pool.map(keep, batch):
                if isinstance(result, str):
                    self.progress.mismatches += 1
                    self.on_note(f"a kept stretch drove differently the second time ({result})")
                    runs.append(None)
                else:
                    runs.append(result)
        return runs
