"""The brute force (src/tmrl_speedrun/brute_force.py, tools/brute_force.py): a lap's inputs
tick by tick, the changes it tries (only inside the stretch searched), the search on a
made-up simulator (it finds time, keeps only laps that play from the start, stops when
told), and what the tool keeps as the map's brute-force time."""

from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun.brute_force import (
    TICK_MS,
    BruteForce,
    BruteForceError,
    CarState,
    Find,
    Ghost,
    LapInputs,
    RouteLine,
    SavePoint,
    SearchSettings,
    Tail,
    TickDriver,
    fit_to_finish,
    input_text,
    lap_from_actions,
    lap_from_changes,
    mutate,
    shift_from,
)

ROOT = Path(__file__).resolve().parents[1]
found = importlib.util.spec_from_file_location(
    "brute_force_tool", ROOT / "tools" / "brute_force.py"
)
assert found is not None and found.loader is not None
tool = importlib.util.module_from_spec(found)
sys.modules[found.name] = tool
found.loader.exec_module(tool)


# ---------------------------------------------------------------- a made-up simulator

GOAL = 2000.0


def target_steer(tick: int) -> int:
    """The made-up track has one bend: steering 60 from tick 100 to 159 keeps the speed."""

    return 60 if 100 <= tick < 160 else 0


class FakeSession:
    def __init__(self) -> None:
        self.points: dict[int, tuple[float, float]] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()


class FakeDriver:
    """A car on a straight line: gas speeds it up, the brake slows it, and steering away
    from the bend's line costs speed. Exact, like the real simulator. ``cheat_ms`` makes
    a drive from a save point report a time that much too good (a broken save point)."""

    def __init__(self, session: FakeSession, cheat_ms: int = 0) -> None:
        self.session = session
        self.cheat_ms = cheat_ms

    @staticmethod
    def _tick(lap: LapInputs, tick: int, x: float, v: float) -> tuple[float, float, int | None]:
        accel, brake = bool(lap.accel[tick]), bool(lap.brake[tick])
        v += (0.05 if accel and not brake else 0.0) - (0.2 if brake else 0.0)
        v *= 1.0 - 0.004 * abs(int(lap.steer[tick]) - target_steer(tick)) / 127
        v = max(v, 0.0)
        if x + v >= GOAL:
            share = (GOAL - x) / v
            return x, v, int((tick + share) * TICK_MS)
        return x + v, v, None

    def _simulate(self, lap: LapInputs, start: SavePoint | None, last: int):
        if start is None:
            x, v, first = 0.0, 0.0, 0
        else:
            x, v = self.session.points[start.handle]
            first = start.tick + 1
        for tick in range(first, min(last, lap.ticks - 1) + 1):
            x, v, finish = self._tick(lap, tick, x, v)
            if finish is not None:
                return x, v, finish
        return x, v, None

    def trace(self, lap: LapInputs, last_tick: int) -> list[CarState]:
        x = v = 0.0
        states = []
        for tick in range(min(last_tick, lap.ticks - 1) + 1):
            x, v, finish = self._tick(lap, tick, x, v)
            states.append(CarState(finish, (x, 0.0, 0.0), v, 0, (v, 0.0, 0.0)))
            if finish is not None:
                break
        return states

    def drive(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> int | None:
        _x, _v, finish = self._simulate(lap, start, last_tick)
        if finish is not None and start is not None:
            finish -= self.cheat_ms
        return finish

    def look(
        self, lap: LapInputs, start: SavePoint | None, last_tick: int, tail: Tail | None = None
    ) -> CarState:
        x, v, finish = self._simulate(lap, start, last_tick)
        if finish is not None and start is not None:
            finish -= self.cheat_ms
        return CarState(finish, (x, 0.0, 0.0), v, 0, (v, 0.0, 0.0))

    def save(self, lap: LapInputs, start: SavePoint | None, tick: int) -> SavePoint:
        x, v, finish = self._simulate(lap, start, tick)
        assert finish is None
        with self.session.lock:
            handle = next(self.session.ids)
            self.session.points[handle] = (x, v)
        return SavePoint(handle, tick)

    def drop(self, point: SavePoint) -> None:
        with self.session.lock:
            self.session.points.pop(point.handle, None)


class TrapDriver(FakeDriver):
    """The made-up car with a trap: steering past 100 in the bend's first 40 ticks speeds it
    up at once, but from tick 200 on a lap that did so loses 3 % of its speed every tick
    (like a better line into a turn that ends against a wall two seconds later)."""

    @staticmethod
    def _tick(lap: LapInputs, tick: int, x: float, v: float) -> tuple[float, float, int | None]:
        if 100 <= tick < 140 and int(lap.steer[tick]) > 100:
            v += 0.02
        if tick >= 200 and (lap.steer[100:140] > 100).any():
            v *= 0.97
        return FakeDriver._tick(lap, tick, x, v)


def straight_lap(ticks: int = 600) -> LapInputs:
    """Full gas, wheel straight: it loses speed in the bend."""

    return lap_from_changes([(0, "accel", 1), (0, "steer", 0), (0, "brake", 0)], 1, ticks)


SMALL = SearchSettings(
    passes=((8, 40), (32, 40), (127, 40)),
    tries_per_window=40,
    most_tries_per_window=40,
    tries_per_driver=2,
    finish_judged_ticks=60,  # the made-up lap is about 300 ticks
)


def stop_after(search_box: list[BruteForce], tries: int):
    return lambda: bool(search_box) and search_box[0].progress.tries >= tries


# The made-up track's route: the straight line the car drives along, a point every 10 m.
FAKE_ROUTE = RouteLine(
    [(x, 0.0, 0.0) for x in np.arange(0.0, GOAL * 1.5, 10.0)],
    np.zeros(len(np.arange(0.0, GOAL * 1.5, 10.0)), dtype=int),
)


# ---------------------------------------------------------------- the lap's inputs


def test_changes_hold_until_the_next_and_go_back_to_the_same_lap() -> None:
    lap = lap_from_changes(
        [(0, "accel", 1), (0, "steer", 0), (5, "steer", -40), (12, "brake", 1), (14, "brake", 0)],
        seed=3, ticks=20,
    )  # fmt: skip
    assert lap.steer[4] == 0 and lap.steer[5] == -40 and lap.steer[19] == -40
    assert lap.brake[12] and lap.brake[13] and not lap.brake[14]
    again = lap_from_changes(lap.changes(0, 19), seed=3, ticks=20)
    assert again.same_as(lap)
    # A window from tick 6 names all three inputs at its start, then only the changes.
    assert lap.changes(6, 19)[:3] == [(6, "steer", -40), (6, "accel", 1), (6, "brake", 0)]
    assert (12, "brake", 1) in lap.changes(6, 19) and (14, "brake", 0) in lap.changes(6, 19)


def test_input_text_is_what_tick_reads() -> None:
    lap = lap_from_changes([(0, "accel", 1), (3, "steer", 127)], seed=1, ticks=10)
    text = input_text(lap, 9)
    assert text.splitlines()[:5] == [
        "0 seed 1",
        "0 steer 0",
        "0 accel 1",
        "0 brake 0",
        "30 steer 127",
    ]
    tickgym = pytest.importorskip("tickgym")
    back = lap_from_actions(tickgym.InputText.parse(text), extra_ticks=0)
    assert back.seed == 1 and back.steer[3] == 127 and back.accel.all()


def test_a_lap_with_a_respawn_is_refused() -> None:
    tickgym = pytest.importorskip("tickgym")
    actions = tickgym.InputText.parse("0 seed 1\n0 accel 1\n500 respawn\n")
    with pytest.raises(BruteForceError, match="respawn"):
        lap_from_actions(actions)


def test_fit_to_finish_keeps_room_past_the_finish() -> None:
    lap = straight_lap(50)
    longer = fit_to_finish(lap, 1000, extra_ticks=10)
    assert longer.ticks == 111 and longer.accel[-1]
    shorter = fit_to_finish(straight_lap(500), 1000, extra_ticks=10)
    assert shorter.ticks == 111


def test_changes_stay_inside_the_stretch() -> None:
    rng = np.random.default_rng(5)
    lap = lap_from_changes(
        [(0, "accel", 1), *((tick, "steer", (tick * 7) % 50 - 25) for tick in range(0, 300, 5))],
        seed=1, ticks=300,
    )  # fmt: skip
    changed_any = 0
    for _ in range(500):
        low = int(rng.integers(0, 250))
        high = low + int(rng.integers(0, 49))
        new = mutate(lap, low, high, rng, steer_step=32)
        for kind in ("steer", "accel", "brake"):
            moved = np.flatnonzero(new.array(kind) != lap.array(kind))
            assert len(moved) == 0 or (moved.min() >= low and moved.max() <= high)
        changed_any += not new.same_as(lap)
        assert np.abs(new.steer).max() <= 127
    assert changed_any > 450  # almost every try is a real change
    assert lap.same_as(lap_from_changes(lap.changes(0, 299), 1, 300))  # the original is untouched


# ---------------------------------------------------------------- the search


def test_the_search_finds_time_and_keeps_laps_that_play_from_the_start() -> None:
    session = FakeSession()
    drivers = [FakeDriver(session) for _ in range(3)]
    finds: list[Find] = []
    box: list[BruteForce] = []
    search = BruteForce(
        drivers, straight_lap(), SMALL, rng=np.random.default_rng(1),
        should_stop=stop_after(box, 6000), on_find=finds.append,
    )  # fmt: skip
    box.append(search)
    start = search.check_start()
    result = search.run()
    search.close()
    assert result == "stopped"
    best = search.progress.best_ms
    assert best < start - 20, (start, best)
    assert [find.finish_ms for find in finds] == sorted(
        {find.finish_ms for find in finds}, reverse=True
    )
    assert finds[-1].finish_ms == best
    # The best lap plays from the race start in a fresh gym to the same time.
    assert FakeDriver(FakeSession()).drive(search.best, None, search.best.ticks - 1) == best
    # It found the bend: the wheel turned toward its line there.
    assert search.best.steer[100:160].mean() > 10
    assert search.progress.mismatches == 0
    assert not session.points  # every save point was let go


def test_a_faster_try_that_does_not_play_the_same_from_the_start_is_not_kept() -> None:
    session = FakeSession()
    drivers = [FakeDriver(session, cheat_ms=30) for _ in range(2)]
    notes: list[str] = []
    box: list[BruteForce] = []
    search = BruteForce(
        drivers, straight_lap(), SMALL, rng=np.random.default_rng(2),
        should_stop=stop_after(box, 400), on_note=notes.append,
    )  # fmt: skip
    box.append(search)
    start = search.check_start()
    search.run()
    search.close()
    assert search.progress.mismatches > 0 and notes
    # Whatever it kept is truly faster from the start; the made-up 30 ms are never in it.
    true = FakeDriver(FakeSession()).drive(search.best, None, search.best.ticks - 1)
    assert true == search.progress.best_ms <= start


def test_a_lap_that_does_not_finish_is_refused() -> None:
    lap = lap_from_changes([(0, "accel", 0)], 1, 300)  # never presses the gas
    search = BruteForce([FakeDriver(FakeSession())], lap, SMALL)
    with pytest.raises(BruteForceError, match="does not finish"):
        search.check_start()
    search.close()


def test_it_doubles_the_tries_after_a_dry_round_and_ends_after_one_at_the_most() -> None:
    # Already the best there is on the made-up track: the wheel on the bend's line.
    changes = [(0, "accel", 1), (0, "steer", 0), (100, "steer", 60), (160, "steer", 0)]
    lap = lap_from_changes(changes, 1, 600)
    settings = SearchSettings(passes=((8, 100), (127, 100)), tries_per_window=8,
                              most_tries_per_window=16, tries_per_driver=2)  # fmt: skip
    search = BruteForce(
        [FakeDriver(FakeSession())] * 2, lap, settings, rng=np.random.default_rng(3)
    )
    search.check_start()
    assert search.run() == "done"
    # A round of 8 tries a stretch, then a round of 16: two passes each.
    assert search.progress.passes == 4 and search.progress.finds == 0
    assert search.progress.tries_per_window == 16
    search.close()


# ---------------------------------------------------------------- look-ahead judging


def test_the_route_line_puts_a_car_on_its_own_part_of_the_route() -> None:
    # Out along x and back 5 m beside the way out: the two halves pass close to each other.
    # As on Mania's line, a point's label is one more than the checkpoints taken there.
    out = [(float(x), 0.0, 0.0) for x in range(0, 301, 10)]
    back = [(float(x), 0.0, 5.0) for x in range(300, -1, -10)]
    line = RouteLine(out + back, [1] * len(out) + [5] * len(back))
    assert line.length_m == pytest.approx(605.0)
    car = (30.0, 0.0, 2.6)  # nearer the way back
    assert line.along(car, taken=0) == pytest.approx(30.0)  # no checkpoint taken: way out
    assert line.along(car, taken=4) == pytest.approx(575.0)  # after them: the way back
    # Where it was a moment ago settles it when the labels do not.
    flat = RouteLine(out + back, [0] * (len(out) + len(back)))
    assert flat.along(car, taken=0, near=25.0) == pytest.approx(30.0)
    assert flat.along(car, taken=0, near=570.0) == pytest.approx(575.0)


def test_look_ahead_finds_time_and_keeps_laps_that_play_from_the_start() -> None:
    session = FakeSession()
    drivers = [FakeDriver(session) for _ in range(3)]
    finds: list[Find] = []
    box: list[BruteForce] = []
    search = BruteForce(
        drivers, straight_lap(), SMALL, rng=np.random.default_rng(1),
        should_stop=stop_after(box, 6000), on_find=finds.append, route=FAKE_ROUTE,
    )  # fmt: skip
    box.append(search)
    start = search.check_start()
    result = search.run()
    search.close()
    assert result == "stopped"
    progress = search.progress
    assert progress.mode == "look-ahead" and progress.kept > 0
    best = progress.best_ms
    assert best < start - 20, (start, best)
    assert [find.finish_ms for find in finds] == sorted(
        {find.finish_ms for find in finds}, reverse=True
    )
    assert finds[-1].finish_ms == best
    # The best lap plays from the race start in a fresh gym to the same time.
    assert FakeDriver(FakeSession()).drive(search.best, None, search.best.ticks - 1) == best
    assert search.best.steer[100:160].mean() > 10  # the wheel toward the bend's line
    assert progress.mismatches == 0
    assert not session.points  # every save point was let go


def test_look_ahead_keeps_a_lap_as_the_best_only_when_it_is_faster_from_the_start() -> None:
    session = FakeSession()
    drivers = [FakeDriver(session, cheat_ms=30) for _ in range(2)]
    notes: list[str] = []
    box: list[BruteForce] = []
    search = BruteForce(
        drivers, straight_lap(), SMALL, rng=np.random.default_rng(2),
        should_stop=stop_after(box, 800), on_note=notes.append, route=FAKE_ROUTE,
    )  # fmt: skip
    box.append(search)
    start = search.check_start()
    search.run()
    search.close()
    assert search.progress.mismatches > 0 and notes
    true = FakeDriver(FakeSession()).drive(search.best, None, search.best.ticks - 1)
    assert true == search.progress.best_ms <= start


def test_look_ahead_undoes_a_change_that_pays_for_a_while_and_then_costs_the_finish() -> None:
    # another player's Hilly lap, 12-02: kept changes that were further on a second or two later took
    # the working lap 0.55 s slower, and the stretch never ended.
    session = FakeSession()
    drivers = [TrapDriver(session) for _ in range(3)]
    settings = dataclasses.replace(SMALL, look_ahead_ticks=20)
    box: list[BruteForce] = []
    search = BruteForce(
        drivers, straight_lap(), settings, rng=np.random.default_rng(4),
        should_stop=stop_after(box, 3000), route=FAKE_ROUTE,
    )  # fmt: skip
    box.append(search)
    start = search.check_start()
    search.run()
    search.close()
    progress = search.progress
    assert progress.undone > 0
    assert progress.work_ms is not None
    assert progress.work_ms <= progress.best_ms + settings.work_loss_ms
    assert progress.best_ms <= start
    assert not (search.best.steer[100:140] > 100).any()  # the trap is not in the best lap
    assert not session.points


def test_a_stretch_that_keeps_finding_a_little_more_still_ends() -> None:
    marks = itertools.count()
    box: list[BruteForce] = []
    search = BruteForce(
        [FakeDriver(FakeSession())], straight_lap(), SMALL, route=FAKE_ROUTE,
        should_stop=lambda: bool(box) and box[0].progress.tries > 100_000,
    )  # fmt: skip
    box.append(search)
    search.check_start()
    # Every try a little better than the last, lasting, and never costing the finish.
    search._judge = lambda state, tick: (0, float(next(marks)))  # type: ignore[method-assign]
    search._lasting = lambda point, end, laps: 0  # type: ignore[method-assign]
    search._settle_work = lambda point, window, ahead=0.0: (False, False)  # type: ignore[method-assign]
    search._window_ahead(None, 0, 39, 8, 40)
    search.close()
    batch = SMALL.tries_per_driver + 2 * len(SMALL.shifts)  # one gym, shifts after each keep
    assert search.progress.kept > 0
    assert search.progress.tries <= 40 * SMALL.most_window_growth + batch


def test_tries_are_judged_a_second_on_and_near_the_line_by_the_finish() -> None:
    search = BruteForce([FakeDriver(FakeSession())], straight_lap(), SMALL, route=FAKE_ROUTE)
    search.check_start()
    assert search.work_ms is not None
    finish_tick = search.work_ms // TICK_MS
    assert search._judge_tick(10) == 10 + SMALL.look_ahead_ticks
    # A second on would be past the line: judged by the finish, a little after it.
    assert search._judge_tick(finish_tick - 20) == finish_tick + 2
    assert search._judge_tick(finish_tick) == finish_tick + 2
    search.close()


def car(x: float, speed: float = 1000.0, taken: int = 1, y: float = 0.0, up: float = 0.0):
    """A car at ``x`` (``y`` beside the path) going along x at ``speed``, ``up`` m/s up."""

    return CarState(None, (x, y, 0.0), float(np.hypot(speed, up)), taken, (speed, up, 0.0))


def straight_ghost() -> Ghost:
    """A best lap 10 m a tick along x, at 1000 m/s, taking a checkpoint at 500 m."""

    return Ghost(
        [CarState(None, (10.0 * tick, 0.0, 0.0), 1000.0, int(10 * tick >= 500), (1000.0, 0.0, 0.0))
         for tick in range(200)]
    )  # fmt: skip


def test_a_try_that_finishes_beats_any_place_and_a_sooner_finish_a_later_one() -> None:
    search = BruteForce([FakeDriver(FakeSession())], straight_lap(), SMALL, route=FAKE_ROUTE)
    search.ghost = straight_ghost()
    level = search._judge(car(900.0), 90)
    ahead = search._judge(car(905.0), 90)
    behind = search._judge(car(899.0), 90)
    faster_there = search._judge(car(899.0, speed=1005.0), 90)
    assert level[1] == pytest.approx(0.0) and ahead[1] == pytest.approx(0.5)
    assert ahead > level > behind and faster_there > behind  # 0.5 % faster beats 0.1 tick
    soon = search._judge(CarState(9000, (0.0, 0.0, 0.0), 0.0, 0), 90)
    late = search._judge(CarState(9010, (0.0, 0.0, 0.0), 0.0, 0), 90)
    assert soon > late > ahead
    search.close()


def test_a_car_off_the_best_laps_path_or_short_of_its_checkpoint_is_nowhere() -> None:
    search = BruteForce([FakeDriver(FakeSession())], straight_lap(), SMALL, route=FAKE_ROUTE)
    search.ghost = straight_ghost()
    nowhere = (0, -math.inf)
    on_it = search._judge(car(900.0, y=4.0), 90)
    assert on_it > nowhere  # a few metres beside the path is another line, not off it
    assert search._judge(car(900.0, y=-16.0), 90) == nowhere
    assert search._judge(car(900.0, taken=0), 90) == nowhere
    # Far along the path is out of reach of where the car was looked at.
    assert search._judge(car(1900.0), 20) == nowhere
    # Heading off another way (launched up over a jump) is not on the path; a little is.
    assert search._judge(car(905.0, up=150.0), 90) == nowhere
    assert search._judge(car(float("nan")), 90) == nowhere  # a lost car
    slightly = search._judge(car(905.0, up=50.0), 90)
    assert nowhere < slightly < search._judge(car(905.0), 90)
    search.close()


def test_shifting_moves_every_later_input_and_keeps_the_lap_length() -> None:
    lap = lap_from_changes(
        [(0, "accel", 1), (0, "steer", 0), (0, "brake", 0), (10, "steer", 50), (20, "steer", -20)],
        1, 40,
    )  # fmt: skip
    earlier = shift_from(lap, 5, -2)
    assert earlier.ticks == lap.ticks
    assert int(np.argmax(earlier.steer != 0)) == 8 and earlier.steer[18] == -20
    assert np.array_equal(earlier.steer[:5], lap.steer[:5])
    later = shift_from(lap, 5, 3)
    assert int(np.argmax(later.steer != 0)) == 13 and later.steer[23] == -20
    assert later.steer[-1] == -20 and earlier.steer[-1] == -20


class RecordingGym:
    """Stands in for a tickgym gym: keeps the actions of each step."""

    def __init__(self) -> None:
        self.steps: list[list[Any]] = []

    def reset(self, seed: int) -> None:
        pass

    def step(self, ticks: int, actions: list[Any], *, restore: Any = None) -> Any:
        self.steps.append(list(actions))
        return SimpleNamespace(finished=False, race=SimpleNamespace(race_time_ms=0))


def held_inputs(actions: list[Any], first: int, last: int) -> list[tuple[int, int, int]]:
    """What the car holds on each tick from ``first`` to ``last``, from a step's actions."""

    held: dict[str, int] = {}
    by_tick: dict[int, list[Any]] = {}
    for action in actions:
        by_tick.setdefault(action.tick, []).append(action)
    out = []
    for tick in range(first, last + 1):
        for action in by_tick.get(tick, []):
            held[action.kind.name] = int(action.value)
        out.append((held["STEER"], held["ACCELERATE"], held["BRAKE"]))
    return out


def test_the_tail_made_once_gives_the_same_inputs_as_making_them_all() -> None:
    pytest.importorskip("tickgym")
    rng = np.random.default_rng(7)
    best = lap_from_changes(
        [(0, "accel", 1), (0, "steer", 0), (90, "steer", -40), (130, "brake", 1),
         (135, "brake", 0), (200, "steer", 127), (260, "steer", 0)], 1, 400)  # fmt: skip
    low, high, last = 100, 149, 330
    tail = Tail(high, last, tuple(best.changes(high + 1, last)))
    whole, cached = TickDriver(RecordingGym()), TickDriver(RecordingGym())
    point = SavePoint(handle=5, tick=low - 1)
    for _ in range(30):
        lap = mutate(best, low, high, rng, steer_step=127)
        whole.drive(lap, point, last)
        cached.drive(lap, point, last, tail)
        expected = [(int(lap.steer[t]), int(lap.accel[t]), int(lap.brake[t]))
                    for t in range(low, last + 1)]  # fmt: skip
        assert held_inputs(whole.gym.steps[-1], low, last) == expected
        assert held_inputs(cached.gym.steps[-1], low, last) == expected
    assert len(cached._tail_actions) > 0  # the cached way was used
    # The cached way says the held inputs again where the tail begins: up to three more.
    pairs = zip(cached.gym.steps, whole.gym.steps, strict=True)
    assert all(0 <= len(c) - len(w) <= 3 for c, w in pairs)


# ---------------------------------------------------------------- the tool's records


def recorder(root: Path) -> object:
    return tool.Recorder(
        root, map_uid="UID", map_name="Map", run_name="run", start_words="the AI's lap"
    )


def test_a_find_is_the_maps_brute_force_time_only_when_faster(tmp_path: Path) -> None:
    root = tmp_path / "runs" / "brute" / "UID"
    keeper = recorder(root)
    lap = straight_lap(400)
    keeper.find(Find(lap, 15_600, (10, 59), 100))
    best = json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))
    assert best["finish_ms"] == 15_600 and best["map_uid"] == "UID"
    assert (root / tool.BEST_INPUTS).read_text(encoding="utf-8").startswith("0 seed 1\n")
    # A later search (from a slower file) finds 15.650 s: logged, but the map keeps 15.600.
    later = recorder(root)
    later.find(Find(lap, 15_650, (10, 59), 50))
    assert json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))["finish_ms"] == 15_600
    lines = (root / tool.FINDS_LOG).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["finish_ms"] for line in lines] == [15_600, 15_650]


def test_the_start_is_the_faster_of_the_brute_best_and_the_ai_lap(tmp_path, monkeypatch) -> None:
    root = tmp_path / "runs" / "brute" / "UID"
    root.mkdir(parents=True)
    (root / tool.BEST_INPUTS).write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")
    (root / tool.BEST_RECORD).write_text(json.dumps({"finish_ms": 15_500}), encoding="utf-8")
    ai = (tmp_path / "ai.txt", 15.631, "the AI's fastest lap")
    monkeypatch.setattr(tool, "ai_fastest_lap", lambda project, uid: ai)
    _path, seconds, words = tool.starting_lap(tmp_path, "UID", None)
    assert seconds == 15.5 and words == "this map's brute-force best"
    monkeypatch.setattr(tool, "ai_fastest_lap", lambda project, uid: (ai[0], 15.4, ai[2]))
    assert tool.starting_lap(tmp_path, "UID", None)[1] == 15.4
    given = tmp_path / "friend.Replay.Gbx"
    assert tool.starting_lap(tmp_path, "UID", given)[0] == given


def test_nothing_to_start_from(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tool, "ai_fastest_lap", lambda project, uid: None)
    assert tool.starting_lap(tmp_path, "UID", None) is None


def test_the_route_line_is_the_runs_tracks_else_the_first_that_can_be_read(
    tmp_path, monkeypatch
) -> None:
    import tmrl_speedrun.tracks as tracks

    def line_file(name: str, length: int) -> str:
        path = tmp_path / "tracks" / name / "centerline.csv"
        path.parent.mkdir(parents=True)
        rows = [f"{x},0,0,1" for x in range(0, length + 1, 10)]
        path.write_text("# x,y,z,checkpoint\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return f"tracks/{name}/centerline.csv"

    found = [
        SimpleNamespace(id="map-a", map_uid="UID", centerline=line_file("map-a", 100)),
        SimpleNamespace(id="map-b", map_uid="UID", centerline=line_file("map-b", 200)),
        SimpleNamespace(id="other", map_uid="OTHER", centerline=line_file("other", 300)),
    ]
    monkeypatch.setattr(tracks, "list_tracks", lambda root: list(found))
    run_file = tmp_path / "runs" / "forever" / "run-b" / "run.json"
    run_file.parent.mkdir(parents=True)
    run_file.write_text(json.dumps({"track": "map-b"}), encoding="utf-8")
    monkeypatch.setattr(
        tracks, "read_run_track", lambda path: "map-b" if path == run_file else None
    )
    assert tool.route_line(tmp_path, "UID").length_m == pytest.approx(100.0)
    assert tool.route_line(tmp_path, "UID", "run-b").length_m == pytest.approx(200.0)
    (tmp_path / found[0].centerline).unlink()  # a line that cannot be read is passed over
    assert tool.route_line(tmp_path, "UID").length_m == pytest.approx(200.0)
    assert tool.route_line(tmp_path, "NONE") is None
