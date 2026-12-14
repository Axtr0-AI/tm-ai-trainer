"""A whole-lap beam search over a lap's inputs: the owner's ask of 2026-12-07 ("see if you
can come up with a way to brute force it all from the ai route"). A TAS tool: what it
finds is a list of inputs kept apart from the AI, never trained on.

How it works. The lap is driven from the race start in stretches of ``chunk_ticks``. After
each stretch the search keeps the ``width`` best runs so far, each saved in the simulator.
Every kept run is driven on in a couple of dozen ways, all made from the start lap's own
inputs (the AI's lap, or the map's brute-force best): what the start lap pressed at the
same place on its path (a run ahead of it takes its inputs from as many ticks later), those
moved a few ticks sooner or later, the wheel turned a little more or less, a short lift or
brake tap, and a few random mixes. Each way is judged ``judge_ticks`` after its stretch,
driving on with the start lap's inputs, by where the car is on the start lap's path and how
fast (``Ghost.mark``, as the look-ahead brute force judges), or by its finish once the
finish is in reach. The start lap's own run is always kept, so the result is never slower.
A run that finishes is a whole lap; a faster one is driven again from the race start, and
counts only when it finishes in the same time there.

This uses the start lap's inputs, not the AI's network: "AI-guided" in that it searches
around what the AI did at each place on its path.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tmrl_speedrun.brute_force import (
    GHOST_ACROSS_MIN,
    GHOST_ACROSS_SHARE,
    GHOST_OFF_M,
    STEER_LIMIT,
    TICK_MS,
    BruteForceError,
    CarState,
    Driver,
    Find,
    Ghost,
    LapInputs,
    SavePoint,
)

# A run that finished ranks above any that has not, and a sooner finish above a later one.
FINISH_MARK = 1_000_000.0


@dataclass(frozen=True, slots=True)
class BeamSettings:
    width: int = 100  # runs kept after each stretch
    chunk_ticks: int = 10  # a stretch: 0.1 s
    judge_ticks: int = 100  # a try is judged this long after its stretch (1 s)
    # How much more speed than the start lap had at that place counts: as many seconds of
    # driving at the extra speed (the look-ahead brute force's 2 s).
    speed_weight_s: float = 2.0
    per_parent: int = 4  # most runs kept from one run's tries: room for others
    shifts: tuple[int, ...] = (-3, -2, -1, 1, 2, 3)  # the start lap's inputs this much later
    nudges: tuple[int, ...] = (5, 12, 25)  # the wheel this much more and less, whole stretch
    half_nudges: tuple[int, ...] = (12,)  # ... in the stretch's first half only
    lift_ticks: int = 3  # gas off for the stretch's first ticks (0: no such try)
    brake_ticks: int = 3  # brake for the stretch's first ticks (0: no such try)
    random_tries: int = 4  # random mixes of a shift and a wheel turn per half stretch
    random_steer: float = 15.0
    random_shift: int = 2
    from_tick: int = 0  # the search starts after this tick (the start lap's inputs before)
    late_ticks: int = 60  # past the start lap's finish a run is too slow to go on
    seed: int = 1  # for the random mixes
    # How far from the start lap's path a car may be and still count (metres), and how much
    # of its speed may go across the path's way there. A faster lap often takes a slightly
    # different line: on Jingle (12-07) cars 2+ ticks ahead were mostly dropped at 6.2-7.7 m
    # off, or 1-2 times the 0.1 limit, not because they crashed.
    off_m: float = GHOST_OFF_M
    across_share: float = GHOST_ACROSS_SHARE
    # Runs kept for being furthest ahead on the path (speed not counted), whatever their
    # mark, so that a group that gained time is not pushed out by brief speed. Each of them
    # also gets ``lead_tries`` more random tries with bigger changes, to get through the
    # spots where the start lap's inputs no longer fit a car that is ahead.
    lead_slots: int = 0
    lead_tries: int = 0
    lead_steer: float = 40.0
    lead_shift: int = 3
    # Only stretches ending this close to the start lap's finish are judged by their finish
    # (0: every try whose judging tick reaches the finish). Earlier ones are judged by their
    # place on the path, at the latest just before the finish: the start lap's own last
    # inputs, tuned to its own car, did not fit a car ahead (Jingle 12-07), so a run that
    # had kept 2 ticks through the climb lost them to tries judged by the finish 3 s out.
    finish_judged_ticks: int = 0


@dataclass(eq=False, slots=True)
class Run:
    """A run kept in the beam: driven through ``tick`` and saved there (``point``)."""

    tick: int
    point: SavePoint | None
    parent: Run | None
    steer: np.ndarray  # its own stretch's inputs: ticks parent.tick + 1 .. tick
    accel: np.ndarray
    brake: np.ndarray
    offset: int  # the start lap's inputs from this many ticks later fit here
    pure: bool  # the start lap's own run
    mark: float = 0.0
    lead: float | None = None  # ticks ahead of the start lap on its path, when judged
    leader: bool = False  # one of the runs furthest ahead: more tries


@dataclass(eq=False, slots=True)
class Try:
    """One way to drive a run's next stretch, judged at ``judge``."""

    run: Run
    window: LapInputs  # the lap from run.tick + 1 on (earlier ticks unused)
    end: int  # the stretch's last tick
    judge: int
    offset: int
    pure: bool
    label: str
    mark: float | None = None
    lead: float | None = None
    state: CarState | None = None


@dataclass(slots=True)
class BeamProgress:
    start_ms: int
    best_ms: int
    round: int = 0
    tick: int = 0  # where the beam is
    width: int = 0  # runs in the beam
    tries: int = 0
    finds: int = 0
    mismatches: int = 0  # faster laps that did not finish in the same time from the start
    lead_ticks: float | None = None  # the best run's mark (ticks ahead, speed counted)
    ahead_ticks: float | None = None  # the run furthest ahead on the path (speed not counted)
    pure_mark: float | None = None  # the start lap's own run's mark (about 0)
    finished: int = 0  # tries that finished, this round
    started: float = field(default_factory=time.monotonic)

    def tries_per_second(self) -> float:
        return self.tries / max(1e-6, time.monotonic() - self.started)


class BeamSearch:
    """The search. ``drivers`` are gyms on one session (any gym can drive on from a point
    another saved); a stretch's tries are shared out among them."""

    def __init__(
        self,
        drivers: Sequence[Driver],
        lap: LapInputs,
        settings: BeamSettings | None = None,
        *,
        should_stop: Callable[[], bool] = lambda: False,
        on_find: Callable[[Find], None] = lambda find: None,
        on_progress: Callable[[BeamProgress], None] = lambda progress: None,
        on_note: Callable[[str], None] = lambda note: None,
    ) -> None:
        if not drivers:
            raise BruteForceError("no simulator gym to drive in")
        self.drivers = list(drivers)
        self.settings = settings or BeamSettings()
        if self.settings.width < 1 or self.settings.chunk_ticks < 1:
            raise BruteForceError("the beam needs a width and a stretch of 1 or more")
        self.rng = np.random.default_rng(self.settings.seed)
        self.should_stop = should_stop
        self.on_find = on_find
        self.on_progress = on_progress
        self.on_note = on_note
        self.best = lap.copy()
        self._free: queue.Queue[Driver] = queue.Queue()
        for driver in self.drivers:
            self._free.put(driver)
        self._pool = ThreadPoolExecutor(len(self.drivers), thread_name_prefix="beam")
        self.progress = BeamProgress(start_ms=0, best_ms=0)
        self._held: list[Run] = []  # runs whose save points are still in the simulator

    def close(self) -> None:
        self._release(self._held)
        self._pool.shutdown(wait=True)

    def _with_driver(self, work: Callable[[Driver], Any]) -> Any:
        driver = self._free.get()
        try:
            return work(driver)
        finally:
            self._free.put(driver)

    def _map(self, work: Callable[[Driver, Any], Any], items: Sequence[Any]) -> list[Any]:
        return list(self._pool.map(lambda item: self._with_driver(lambda d: work(d, item)), items))

    # ------------------------------------------------------------ the start lap

    def check_start(self) -> int:
        """The start lap's finish, from the race start; refused when it does not finish."""

        finish = self._with_driver(lambda d: d.drive(self.best, None, self.best.ticks - 1))
        if finish is None:
            raise BruteForceError("the start lap does not finish in the simulator")
        self.progress = BeamProgress(start_ms=finish, best_ms=finish)
        return finish

    def _prepare(self) -> None:
        """The start lap's path, and its inputs long enough for every try's judging."""

        best = self.best
        states = self._with_driver(lambda d: d.trace(best, best.ticks - 1))
        if not states or states[-1].finish_ms is None:
            raise BruteForceError("the start lap does not finish in the simulator")
        self.ghost = Ghost(states)
        self.finish_tick = len(states) - 1
        settings = self.settings
        need = self.finish_tick + settings.late_ticks + settings.judge_ticks + 2
        need += settings.chunk_ticks + max((abs(s) for s in settings.shifts), default=0)
        if best.ticks < need:  # the last inputs held on
            extra = need - best.ticks
            best = LapInputs(
                best.seed,
                np.concatenate((best.steer, np.repeat(best.steer[-1:], extra))),
                np.concatenate((best.accel, np.repeat(best.accel[-1:], extra))),
                np.concatenate((best.brake, np.repeat(best.brake[-1:], extra))),
            )
        self.lap = best
        self.ticks = best.ticks

    # ------------------------------------------------------------ the search

    def run(self, rounds: int = 1) -> str:
        """Rounds of the search over the whole lap; each round after one that found a faster
        lap starts from it. Ends "stopped", "dry" (a round found nothing) or "done"."""

        if self.progress.start_ms == 0:
            self.check_start()
        for number in range(1, max(1, rounds) + 1):
            self.progress.round = number
            before = self.progress.best_ms
            result = self._round()
            if result == "stopped":
                return "stopped"
            if self.progress.best_ms >= before:
                return "dry"
        return "done"

    def _round(self) -> str:
        self._prepare()
        settings = self.settings
        progress = self.progress
        progress.finished = 0
        first = max(0, min(settings.from_tick, self.finish_tick - 1))
        lap = self.lap
        point = self._with_driver(lambda d: d.save(lap, None, first))
        root = Run(
            first, point, None, lap.steer[: first + 1].copy(), lap.accel[: first + 1].copy(),
            lap.brake[: first + 1].copy(), 0, True,
        )  # fmt: skip
        beam = [root]
        self._held = [root]
        limit = self.finish_tick + settings.late_ticks
        try:
            while beam:
                if self.should_stop():
                    return "stopped"
                tick = beam[0].tick
                if tick >= limit:
                    break
                self._mark_leaders(beam)
                tries = [made for run in beam for made in self._tries(run)]
                self._map(self._judge, tries)
                progress.tries += len(tries)
                self._finishes(tries)
                kept = self._select(tries)
                new = [run for run in self._map(self._keep, kept) if run is not None]
                self._release(beam)
                beam = new
                self._held = beam
                progress.tick = beam[0].tick if beam else tick
                progress.width = len(beam)
                marks = [run.mark for run in beam if not run.pure]
                progress.lead_ticks = max(marks) if marks else None
                leads = [run.lead for run in beam if run.lead is not None]
                progress.ahead_ticks = max(leads) if leads else None
                pure = next((run for run in beam if run.pure), None)
                progress.pure_mark = None if pure is None else pure.mark
                self.on_progress(progress)
        finally:
            self._release(self._held)
            self._held = []
        return "done"

    def _release(self, runs: Sequence[Run]) -> None:
        for run in runs:
            point, run.point = run.point, None
            if point is not None:
                self._with_driver(lambda d, point=point: d.drop(point))

    # ------------------------------------------------------------ one stretch

    def _aligned(self, first: int, offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = np.clip(np.arange(first, self.ticks) + offset, 0, self.ticks - 1)
        lap = self.lap
        return lap.steer[at], lap.accel[at], lap.brake[at]

    def _judge_tick(self, end: int) -> tuple[int, bool]:
        """When a try whose stretch ends at ``end`` is judged, and whether by its finish."""

        settings = self.settings
        judge = end + settings.judge_ticks
        last_place = self.finish_tick - 3  # the last tick a place on the path is judged at
        if settings.finish_judged_ticks > 0:
            if end + settings.finish_judged_ticks < self.finish_tick and end < last_place:
                return min(judge, last_place), False
        elif judge < self.finish_tick - 2:
            return judge, False
        return min(self.ticks - 1, self.finish_tick + settings.late_ticks), True

    def _tries(self, run: Run) -> list[Try]:
        settings = self.settings
        first = run.tick + 1
        end = min(run.tick + settings.chunk_ticks, self.ticks - 1)
        judge, _ = self._judge_tick(end)
        size = end - first + 1
        half = max(1, size // 2)
        made: list[Try] = []

        def add(label: str, offset: int, change: Callable[..., None] | None = None) -> None:
            steer, accel, brake = self._aligned(first, offset)
            window = LapInputs(
                self.lap.seed,
                np.zeros(self.ticks, dtype=np.int16),
                np.zeros(self.ticks, dtype=bool),
                np.zeros(self.ticks, dtype=bool),
            )
            window.steer[first:] = steer
            window.accel[first:] = accel
            window.brake[first:] = brake
            if change is not None:
                change(window, first, end)
            pure = run.pure and label == "base"
            made.append(Try(run, window, end, judge, offset, pure, label))

        def wheel(amounts: Sequence[tuple[int, int, float]]) -> Callable[..., None]:
            def change(window: LapInputs, first: int, end: int) -> None:
                values = window.steer[first : end + 1].astype(np.int32)
                for low, high, amount in amounts:
                    values[low:high] += round(amount)
                window.steer[first : end + 1] = np.clip(values, -STEER_LIMIT, STEER_LIMIT)

            return change

        def hold(kind: str, ticks: int, value: bool) -> Callable[..., None]:
            def change(window: LapInputs, first: int, end: int) -> None:
                window.array(kind)[first : min(end, first + ticks - 1) + 1] = value

            return change

        offset = run.offset
        add("base", offset)
        for shift in settings.shifts:
            add(f"shift {shift:+d}", offset + shift)
        for amount in settings.nudges:
            for sign in (1, -1):
                add(f"wheel {sign * amount:+d}", offset, wheel([(0, size, sign * amount)]))
        for amount in settings.half_nudges:
            for sign in (1, -1):
                add(f"wheel {sign * amount:+d} half", offset, wheel([(0, half, sign * amount)]))
        base = made[0].window
        lift = settings.lift_ticks
        if lift > 0 and base.accel[first : first + lift].any():
            add("lift", offset, hold("accel", lift, False))
        tap = settings.brake_ticks
        if tap > 0 and not base.brake[first : first + tap].all():
            add("brake", offset, hold("brake", tap, True))
        for _ in range(settings.random_tries):
            shift = int(self.rng.integers(-settings.random_shift, settings.random_shift + 1))
            one, two = self.rng.normal(0.0, settings.random_steer, 2)
            add("random", offset + shift, wheel([(0, half, one), (half, size, two)]))
        if run.leader:
            for _ in range(settings.lead_tries):
                add("leader", *self._bigger(offset, size, half, wheel))
        return made

    def _bigger(
        self, offset: int, size: int, half: int, wheel: Callable[..., Callable[..., None]]
    ) -> tuple[int, Callable[..., None]]:
        """A leader's random try: a bigger shift and wheel turn, at times a lift or a brake
        for a few ticks somewhere in the stretch."""

        settings = self.settings
        rng = self.rng
        shift = int(rng.integers(-settings.lead_shift, settings.lead_shift + 1))
        one, two = rng.normal(0.0, settings.lead_steer, 2)
        turn = wheel([(0, half, one), (half, size, two)])
        held: list[tuple[str, int, int]] = []
        if rng.random() < 0.3:
            low = int(rng.integers(0, size))
            held.append(("accel", low, low + int(rng.integers(1, 6))))
        if rng.random() < 0.2:
            low = int(rng.integers(0, size))
            held.append(("brake", low, low + int(rng.integers(1, 5))))

        def change(window: LapInputs, first: int, end: int) -> None:
            turn(window, first, end)
            for kind, low, high in held:
                part = window.array(kind)[first : end + 1]
                part[low:high] = kind == "brake"

        return offset + shift, change

    def _mark_leaders(self, beam: Sequence[Run]) -> None:
        """The runs furthest ahead on the path get more tries."""

        settings = self.settings
        ahead = sorted(
            (run for run in beam if not run.pure and run.lead is not None),
            key=lambda run: -float(run.lead),  # type: ignore[arg-type]
        )
        chosen = {id(run) for run in ahead[: settings.lead_slots]} if settings.lead_tries else set()
        for run in beam:
            run.leader = id(run) in chosen

    def _judge(self, driver: Driver, made: Try) -> None:
        state = driver.look(made.window, made.run.point, made.judge)
        made.state = state
        if state.finish_ms is not None:
            made.mark = FINISH_MARK + (self.progress.start_ms - state.finish_ms) / TICK_MS
            return
        _, by_finish = self._judge_tick(made.end)
        if not by_finish:
            made.mark, made.lead = self._mark(made.judge, state)

    def _mark(self, tick: int, state: CarState) -> tuple[float | None, float | None]:
        """As ``Ghost.mark``, with this search's limits: the try's mark, and how many ticks
        ahead of the start lap on its path it is (None, None: off the path or heading
        another way)."""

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

    def _finishes(self, tries: Sequence[Try]) -> None:
        """Tries that finished sooner than the best: driven again from the race start."""

        progress = self.progress
        done = [made for made in tries if made.state and made.state.finish_ms is not None]
        progress.finished += len(done)
        done.sort(key=lambda made: made.state.finish_ms)  # type: ignore[union-attr]
        for made in done:
            finish = made.state.finish_ms  # type: ignore[union-attr]
            if finish >= progress.best_ms:
                break
            lap = self._whole(made)
            again = self._with_driver(lambda d, lap=lap: d.drive(lap, None, lap.ticks - 1))
            if again != finish:
                progress.mismatches += 1
                self.on_note(
                    f"a {finish / 1000:.3f} s lap finished in "
                    f"{'no time' if again is None else f'{again / 1000:.3f} s'} from the start"
                )
                continue
            self.best = lap
            progress.best_ms = finish
            progress.finds += 1
            self.on_find(Find(lap, finish, (made.run.tick + 1, made.end), progress.tries))
            break  # the fastest that plays the same from the start

    def _whole(self, made: Try) -> LapInputs:
        """The whole lap of a try: its run's inputs, then the try's."""

        parts: list[Run] = []
        run: Run | None = made.run
        while run is not None:
            parts.append(run)
            run = run.parent
        lap = made.window.copy()
        at = 0
        for part in reversed(parts):
            size = len(part.steer)
            lap.steer[at : at + size] = part.steer
            lap.accel[at : at + size] = part.accel
            lap.brake[at : at + size] = part.brake
            at += size
        return lap

    def _select(self, tries: Sequence[Try]) -> list[Try]:
        """The best tries to keep on with: at most ``per_parent`` from one run, none the same
        as one kept (the same place and speed), the start lap's own always."""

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

        # First the runs furthest ahead on the path, whatever their mark; then by mark.
        slots = min(settings.lead_slots, settings.width)
        ahead = sorted(
            (made for made in ranked if made.lead is not None),
            key=lambda made: -float(made.lead),  # type: ignore[arg-type]
        )
        for made in ahead:
            if len(kept) >= slots:
                break
            take(made)
        for made in ranked:
            if len(kept) >= settings.width:
                break
            if made not in kept:
                take(made)
        pure = next((made for made in tries if made.pure), None)
        if pure is not None and not self._ended(pure) and pure not in kept:
            if len(kept) >= settings.width:
                kept.pop()
            kept.append(pure)
        return kept

    @staticmethod
    def _ended(made: Try) -> bool:
        """Finished inside its own stretch: a whole lap, nothing to drive on from."""

        state = made.state
        return (
            state is not None
            and state.finish_ms is not None
            and state.finish_ms < (made.end + 1) * TICK_MS
        )

    def _keep(self, driver: Driver, made: Try) -> Run | None:
        """Drive a kept try's stretch again, save it, and see where on the path it is."""

        first = made.run.tick + 1
        state = driver.look(made.window, made.run.point, made.end)
        if state.finish_ms is not None:
            return None
        point = driver.save(made.window, made.run.point, made.end)
        offset = made.offset
        if not made.pure:
            place = self.ghost.place(
                made.end, state.position, state.taken, off_m=self.settings.off_m
            )
            if place is not None:
                offset = round(place - made.end)
        window = made.window
        return Run(
            made.end, point, made.run, window.steer[first : made.end + 1].copy(),
            window.accel[first : made.end + 1].copy(), window.brake[first : made.end + 1].copy(),
            offset, made.pure, float(made.mark or 0.0), made.lead,
        )  # fmt: skip
