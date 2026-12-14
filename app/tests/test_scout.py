"""Scouting cars: one detour per race from the driver's line, and practice from saved points."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

from tmrl_speedrun import scout
from tmrl_speedrun.scout import Detour
from tmrl_speedrun.types import Action

PERIOD_S = 0.05
OWN = Action(0.1, 1.0, 0.0)


def _lap(detour: Detour, seconds: float = 20.0) -> list[Action]:
    return [detour.apply(OWN, step * PERIOD_S) for step in range(round(seconds / PERIOD_S))]


def _plan(detour: Detour, *, hold: bool, lap_s: float = 20.0) -> scout.DetourPlan:
    """The next plan of the wanted kind."""

    while True:
        plan = detour.new_lap(lap_s)
        if (plan.hold is not None) == hold:
            return plan


def test_a_detour_takes_the_wheel_for_a_moment_and_leaves_the_rest() -> None:
    detour = Detour(seed=3, period_s=PERIOD_S)
    plan = _plan(detour, hold=True)
    assert plan.start_s >= 0.0 and plan.end_s <= 20.0
    assert scout.HOLD_LENGTH_S[0] <= plan.end_s - plan.start_s <= scout.HOLD_LENGTH_S[1]
    assert plan.hold is not None and -1.0 <= plan.hold <= 1.0
    driven = _lap(detour)
    inside = [a for step, a in enumerate(driven) if plan.start_s <= step * PERIOD_S < plan.end_s]
    outside = [
        a for step, a in enumerate(driven) if not plan.start_s <= step * PERIOD_S < plan.end_s
    ]
    # Outside the detour the driver's own action goes through untouched.
    assert outside and all(action == OWN for action in outside)
    assert len(inside) == detour.changed_decisions >= 8
    # Inside it the steering is the held value whatever the driver asks for: a driver
    # that steers against the detour cannot cancel it.
    assert all(action.steering == plan.hold for action in inside)
    against = Action(-1.0 if plan.hold > 0 else 1.0, 1.0, 0.0)
    assert detour.apply(against, plan.start_s).steering == plan.hold
    assert all((action.throttle, action.brake) in scout.PEDAL_CHOICES for action in inside)


def test_most_detours_hold_the_steering_and_the_held_values_cover_both_sides() -> None:
    detour = Detour(seed=8, period_s=PERIOD_S)
    plans = [detour.new_lap(16.0) for _ in range(800)]
    holds = [plan.hold for plan in plans if plan.hold is not None]
    assert 0.65 < len(holds) / len(plans) < 0.85
    assert min(holds) < -0.9 and max(holds) > 0.9 and abs(float(np.mean(holds))) < 0.1
    pushes = [plan for plan in plans if plan.hold is None]
    assert all(plan.push in scout.PUSH_SIZES for plan in pushes)
    assert all(
        scout.PUSH_LENGTH_S[0] <= plan.end_s - plan.start_s <= scout.PUSH_LENGTH_S[1]
        for plan in pushes
    )


def test_a_push_wanders_slowly_around_the_drivers_own_steering() -> None:
    # Over many pushing detours: the push from one decision to the next is nearly the
    # same, its size is about the plan's, and it has no favourite side.
    detour = Detour(seed=11, period_s=PERIOD_S)
    pushes: list[float] = []
    steps: list[float] = []
    sizes: list[float] = []
    for _ in range(300):
        plan = _plan(detour, hold=False)
        lap = [action.steering for action in _lap(detour) if action != OWN]
        own = np.array(lap) - 0.1
        own = own[np.abs(np.array(lap)) < 1.0]  # leave out pushes cut off at full lock
        pushes += own.tolist()
        steps += np.abs(np.diff(own)).tolist()
        sizes.append(plan.push)
    assert abs(float(np.mean(pushes))) < 0.03
    assert 0.5 * float(np.mean(sizes)) < float(np.std(pushes)) < 1.3 * float(np.mean(sizes))
    assert float(np.mean(steps)) < 0.5 * float(np.std(pushes))


def test_detours_fall_all_over_the_lap_and_differ_between_cars() -> None:
    first, second = Detour(seed=1, period_s=PERIOD_S), Detour(seed=2, period_s=PERIOD_S)
    plans = [first.new_lap(16.0) for _ in range(400)]
    starts = [plan.start_s for plan in plans]
    assert min(starts) < 1.5 and max(starts) > 12.0  # early ones and late ones
    assert all(plan.end_s <= 16.0 + 1e-9 for plan in plans)
    assert [second.new_lap(16.0) for _ in range(5)] != [first.new_lap(16.0) for _ in range(5)]
    # With no idea of the lap time yet, a default length is assumed.
    assert first.new_lap(None).end_s <= scout.DEFAULT_LAP_S
    assert first.new_lap(0.2).start_s == 0.0  # a lap shorter than a detour: start at once
    with pytest.raises(ValueError, match="positive"):
        Detour(seed=1, period_s=0.0)


def test_a_detour_in_a_race_taken_up_later_falls_after_its_start() -> None:
    detour = Detour(seed=4, period_s=PERIOD_S)
    starts = [detour.new_lap(16.0, from_s=9.0).start_s for _ in range(200)]
    assert min(starts) >= 9.0 and max(starts) <= 16.0
    assert detour.new_lap(16.0, from_s=15.9).start_s == 15.9  # no room left: at once
    # Taken up at a saved point, the detour comes right after the start.
    soon = [detour.new_lap(16.0, from_s=6.0, soon=True).start_s for _ in range(200)]
    assert min(soon) >= 6.0 and max(soon) <= 6.0 + scout.SOON_S


class _PracticeEnvironment:
    """Counts saves the way the simulator does: a limited number, freed by discarding."""

    def __init__(self) -> None:
        self.held: set[int] = set()
        self.next = 0

    def save_point(self, result: object) -> int:
        self.next += 1
        self.held.add(self.next)
        return self.next

    def discard_point(self, point: int) -> None:
        self.held.remove(point)


def _moment(arc: float, side: float, time_s: float, speed: float = 80.0, **more: bool) -> object:
    return SimpleNamespace(
        terminated=more.get("terminated", False),
        truncated=more.get("truncated", False),
        frame=SimpleNamespace(race_time_ms=round(time_s * 1000), speed_mps=speed),
        projection=SimpleNamespace(
            arc_length_m=arc, signed_lateral_m=side, progress_fraction=arc / 1000.0
        ),
    )


def test_a_scout_saves_one_moment_per_place_and_keeps_the_better_one() -> None:
    environment = _PracticeEnvironment()
    book = scout.PracticeBook(seed=1, capacity=3)
    every = scout.SAVE_EVERY_DECISIONS
    assert book.choose() is None  # nothing saved yet: a whole lap
    assert not book.offer(environment, _moment(100, 0, 3.0), every + 1)  # not a saving step
    assert not book.offer(environment, _moment(100, 0, 0.5), every)  # the first moments
    assert not book.offer(environment, _moment(990, 0, 14.0), every)  # too near the finish
    assert not book.offer(environment, _moment(100, 0, 3.0, terminated=True), every)
    assert book.offer(environment, _moment(100, 0, 3.0), every)
    # The same place later: only an earlier or faster arrival replaces what is held.
    assert not book.offer(environment, _moment(110, 2, 3.2), 2 * every)
    assert book.offer(environment, _moment(105, -3, 2.8), 3 * every)
    assert book.offer(environment, _moment(105, -3, 2.85, speed=95.0), 4 * every)
    # Speed is what counts: a moment that comes seconds later but faster replaces the one
    # held, and an earlier, slower one does not.
    assert not book.offer(environment, _moment(105, -3, 1.9, speed=90.0), 5 * every)
    assert book.offer(environment, _moment(105, -3, 6.0, speed=110.0), 6 * every)
    assert book.points[(2, 0)].time_s == 6.0
    assert len(book.points) == 1 and len(environment.held) == 1  # the old ones were freed
    # Another place: further on, or the same distance but well to one side.
    assert book.offer(environment, _moment(300, 0, 7.0), every)
    assert book.offer(environment, _moment(300, 31, 7.4), every)
    assert len(book.points) == 3 and len(environment.held) == 3
    # Full: a new place takes the room of the place races pass through most.
    book.passed[(7, 0)] = 90
    assert book.offer(environment, _moment(500, 0, 10.0), every)
    assert (7, 0) not in book.points and len(environment.held) == 3
    assert book.saved == 7


def test_the_places_few_races_pass_through_are_practised_next() -> None:
    environment = _PracticeEnvironment()
    book = scout.PracticeBook(seed=5, capacity=10, share=1.0)
    for index in range(4):
        moment = _moment(100 + 100 * index, 0, 3.0 + index)
        book.offer(environment, moment, scout.SAVE_EVERY_DECISIONS)
    assert book.passed == {(2, 0): 1, (5, 0): 1, (7, 0): 1, (10, 0): 1}
    # The driver's own line is passed again and again; a place only a detour reached is not.
    for _ in range(900):
        book.offer(environment, _moment(110, 0, 3.5), scout.SAVE_EVERY_DECISIONS)
    assert book.passed[(2, 0)] == 901 and len(book.points) == 4
    picks = [book.choose() for _ in range(300)]
    assert all(pick is not None for pick in picks)
    counts = {place: sum(1 for pick in picks if pick.place == place) for place in book.points}
    assert counts[(2, 0)] < 15 < min(count for place, count in counts.items() if place != (2, 0))
    assert book.practised == 300
    # When the book is full, the place passed most makes room for a new one.
    small = scout.PracticeBook(seed=5, capacity=2, share=1.0)
    for arc in (100, 100, 100, 300):
        small.offer(environment, _moment(arc, 0, 3.0), scout.SAVE_EVERY_DECISIONS)
    assert small.offer(environment, _moment(500, 0, 9.0), scout.SAVE_EVERY_DECISIONS)
    assert sorted(small.points) == [(7, 0), (12, 0)]
    # A place where the car is faster than is usual that far round is practised more, and
    # stays so however often it has been practised.
    fast = scout.PracticeBook(seed=6, capacity=10, share=1.0)
    for side, speed in ((-30, 80.0), (-15, 82.0), (0, 100.0)):
        fast.offer(environment, _moment(410, side, 9.0, speed=speed), scout.SAVE_EVERY_DECISIONS)
    for entry in fast.points.values():
        entry.practised = 500
        fast.passed[entry.place] = 400
    picked = [fast.choose().place for _ in range(300)]
    assert picked.count((10, 0)) > 280
    # A few per cent faster, as one line through a bend is than another, does not count.
    fast.points[(10, 0)].speed_mps = 86.0
    picked = [fast.choose().place for _ in range(300)]
    assert 50 < picked.count((10, 0)) < 150
    # With a share below one, some races are whole laps from the start.
    mixed = scout.PracticeBook(seed=5, capacity=10, share=0.5)
    mixed.offer(environment, _moment(100, 0, 3.0), scout.SAVE_EVERY_DECISIONS)
    whole = sum(1 for _ in range(400) if mixed.choose() is None)
    assert 140 < whole < 260
    with pytest.raises(ValueError, match="share"):
        scout.PracticeBook(seed=1, share=1.5)


def test_a_practice_race_is_worth_the_lap_it_would_be_with_the_usual_start() -> None:
    splits = scout.SplitTimes()
    assert splits.usual_s(0.4) is None and splits.lap_worth_ms(0.4, 9.0, 16.0) is None

    def lap(pace_s: float, reached: float = 0.97) -> None:
        """A whole lap at an even pace: ``pace_s`` seconds for the full distance."""

        splits.start()
        for step in range(1, 400):
            progress = step * 0.0031
            if progress > reached:
                break
            splits.see(progress, progress * pace_s)

    lap(18.0)
    assert splits.usual_s(0.4) is None  # that lap has not finished: it does not count
    splits.finish()
    assert splits.usual_s(0.4) == pytest.approx(7.2, abs=0.01)
    lap(16.0)
    splits.finish()
    lap(17.0)
    splits.finish()
    lap(12.0)  # never finished: left out
    # The fastest whole lap sets what is usual, to every point it reached.
    assert splits.usual_s(0.4) == pytest.approx(6.4, abs=0.01)
    assert splits.usual_s(0.25) == pytest.approx(4.0, abs=0.01)
    assert splits.usual_s(0.99) is None  # no whole lap was timed that far round
    # A race taken up 40 % of the way round at 9.0 s (a slow way there) that finishes at
    # 15.9 s took 6.9 s from there: with the middle lap's 6.8 s to that point (laps of 16,
    # 17 and 18 s), a 13.7 s lap. Not the fastest lap's 6.4 s: stitched from the best of
    # every lap, that made practice look faster than any lap driven.
    assert splits.middle_s(0.4) == pytest.approx(6.8, abs=0.01)
    assert splits.lap_worth_ms(0.4, 9.0, 15.9) == pytest.approx(13_700, abs=15)
    assert splits.lap_worth_ms(0.4, 6.4, 16.0) == pytest.approx(16_400, abs=15)
    # Only the last laps are kept, so an old fast lap stops counting.
    for _ in range(scout.SPLIT_LAPS_KEPT):
        lap(20.0)
        splits.finish()
    assert splits.usual_s(0.4) == pytest.approx(8.0, abs=0.01)


def test_a_fast_moment_and_what_led_up_to_it_become_promising() -> None:
    environment = _PracticeEnvironment()
    book = scout.PracticeBook(seed=3, capacity=8, share=1.0)
    every = scout.SAVE_EVERY_DECISIONS
    # A whole lap: ordinary moments, then one clearly faster than the car's laps are there.
    assert book.choose() is None
    for arc, time_s in ((100, 2.0), (300, 5.0), (500, 8.0)):
        assert book.offer(environment, _moment(arc, 0, time_s), every)
    assert book.offer(environment, _moment(620, -30, 9.5, speed=100.0), every, fast=True)
    assert book.promising[(15, -2)].promising and len(book.points) == 3
    # The race was fast from 9.0 s on: the moments of the six seconds before led up to it.
    book.end_race(environment, None, fast_from_s=9.0, finished=False)
    assert sorted(book.promising) == [(7, 0), (12, 0), (15, -2)]
    assert sorted(book.points) == [(2, 0)] and len(environment.held) == 4
    assert book.promoted == 3
    # Most practice is from the promising points.
    picks = [book.choose() for _ in range(400)]
    assert 200 < sum(1 for pick in picks if pick.promising) < 280
    # A race from a promising point counts as a try; fast and finished, as a success.
    lane = book.promising[(12, 0)]
    book.exploring = False
    for won in (True, True, False, True):
        book.end_race(environment, lane, fast_from_s=8.5 if won else None, finished=True)
    book.end_race(environment, lane, fast_from_s=8.5, finished=False)  # fast, but crashed
    assert (lane.tries, lane.wins) == (5, 3) and lane.chance == pytest.approx(4 / 7)
    # The point the driver succeeds from half the time is practised most; one it always or
    # never succeeds from, least.
    dud, mastered = book.promising[(7, 0)], book.promising[(15, -2)]
    dud.tries, dud.wins = 40, 0
    mastered.tries, mastered.wins = 40, 40
    lane.tries, lane.wins = 40, 20
    places = [pick.place for pick in (book.choose() for _ in range(900)) if pick.promising]
    assert places.count((12, 0)) > 2 * max(places.count((7, 0)), places.count((15, -2)))
    assert min(places.count((7, 0)), places.count((15, -2))) > 20
    # From a point the driver never succeeds from, most races take a detour (something
    # else has to be tried there); from one it always succeeds from, hardly any. A race
    # with a detour is not a try of the driver's own.
    explored = {(7, 0): [], (15, -2): []}
    for _ in range(1500):
        pick = book.choose()
        if pick.promising and pick.place in explored:
            explored[pick.place].append(book.exploring)
        elif not pick.promising:
            assert book.exploring
    assert 0.6 < sum(explored[(7, 0)]) / len(explored[(7, 0)]) < 0.8
    assert sum(explored[(15, -2)]) / len(explored[(15, -2)]) < 0.08
    book.exploring = True
    book.end_race(environment, lane, fast_from_s=8.5, finished=True)
    assert (lane.tries, lane.wins) == (40, 20)
    book.exploring = False
    # A newer fast moment replaces a promising point only if it is better, or the one held
    # never led to a success.
    assert not book.offer(environment, _moment(500, 0, 9.0), every, fast=True)
    assert book.offer(environment, _moment(300, 0, 6.0, speed=70.0), every, fast=True)
    assert book.promising[(7, 0)].tries == 0 and book.promising[(7, 0)].speed_mps == 70.0
    # An ordinary point a race was taken up from led to the fast stretch too.
    start = book.points[(2, 0)]
    book.end_race(environment, start, fast_from_s=4.0, finished=True)
    assert start.promising and (2, 0) in book.promising and not book.points
    assert (start.tries, start.wins) == (0, 0)
    # A moment long before the fast stretch did not lead up to it.
    assert book.offer(environment, _moment(100, 20, 1.5), every)
    book.end_race(environment, None, fast_from_s=9.0, finished=True)
    assert sorted(book.points) == [(2, 1)]
    assert len(environment.held) == len(book.points) + len(book.promising) == 5


def test_a_promising_point_the_driver_never_succeeds_from_is_dropped() -> None:
    environment = _PracticeEnvironment()
    every = scout.SAVE_EVERY_DECISIONS
    book = scout.PracticeBook(seed=4, capacity=8, share=1.0)
    assert book.offer(environment, _moment(300, 0, 5.0), every, fast=True)
    assert book.offer(environment, _moment(500, 0, 8.0), every, fast=True)
    dud, good = book.promising[(7, 0)], book.promising[(12, 0)]
    book.exploring = False
    for _ in range(scout.DUD_TRIES - 1):
        book.end_race(environment, dud, fast_from_s=None, finished=True)
        book.end_race(environment, good, fast_from_s=8.0, finished=False)  # fast, crashed
    assert sorted(book.promising) == [(7, 0), (12, 0)]
    # Races with a detour are not the driver's own tries.
    book.exploring = True
    book.end_race(environment, dud, fast_from_s=None, finished=True)
    assert (7, 0) in book.promising
    book.exploring = False
    book.end_race(environment, dud, fast_from_s=None, finished=True)
    book.end_race(environment, good, fast_from_s=8.0, finished=False)
    # The one that never got anywhere fast is gone; the one that is fast but crashes stays
    # to be learned from.
    assert sorted(book.promising) == [(12, 0)] and len(environment.held) == 1
    assert (good.tries, good.wins) == (scout.DUD_TRIES, 0)


def test_promising_points_keep_to_the_room_there_is() -> None:
    environment = _PracticeEnvironment()
    every = scout.SAVE_EVERY_DECISIONS
    book = scout.PracticeBook(seed=4, capacity=4, share=1.0)
    assert book.offer(environment, _moment(900, 0, 12.0), every)
    for arc in (100, 300, 500):
        assert book.offer(environment, _moment(arc, 0, arc / 100), every, fast=True)
    assert len(book.promising) == 3 and len(book.points) == 1
    # A fourth promising point: the ordinary one gives way.
    assert book.offer(environment, _moment(620, 0, 7.0), every, fast=True)
    assert len(book.promising) == 4 and not book.points and len(environment.held) == 4
    # A fifth: the promising point there is least left to learn from gives way.
    book.promising[(7, 0)].tries, book.promising[(7, 0)].wins = 50, 50
    book.promising[(2, 0)].tries, book.promising[(2, 0)].wins = 50, 24
    assert book.offer(environment, _moment(700, 0, 8.0), every, fast=True)
    assert sorted(book.promising) == [(2, 0), (12, 0), (15, 0), (17, 0)]
    assert len(environment.held) == 4
    # With nothing but promising points, practice is from them.
    assert all(book.choose().promising for _ in range(20))


def test_what_is_fast_is_judged_against_the_cars_own_whole_laps() -> None:
    def lap(splits: scout.SplitTimes, speed: float) -> None:
        splits.start()
        for step in range(1, 330):
            progress = step * 0.0031
            splits.see(progress, progress * 16.0, speed + 20.0 * progress)
        splits.finish()

    splits = scout.SplitTimes()
    for _ in range(scout.FAST_NEEDS_LAPS - 1):
        lap(splits, 80.0)
    assert splits.usual_speed_mps(0.5) is None and not splits.is_fast(0.5, 200.0)
    lap(splits, 80.0)
    assert splits.usual_speed_mps(0.5) == pytest.approx(90.0, abs=0.2)
    # Between two marks: the larger of the two, so gathering speed is not being fast.
    assert splits.usual_speed_mps(0.25) == pytest.approx(85.25, abs=0.1)
    assert not splits.is_fast(0.01, 85.0) and splits.is_fast(0.01, 86.0)
    assert not splits.is_fast(0.5, 94.0)  # a few per cent: one line or another through a bend
    assert splits.is_fast(0.5, 96.5)
    # A lap with a boost among them does not change what is usual, nor do laps made
    # slow by their detours.
    lap(splits, 110.0)
    for _ in range(6):
        lap(splits, 60.0)
    assert splits.usual_speed_mps(0.5) == pytest.approx(90.0, abs=0.2)
    assert splits.usual_s(0.5) == pytest.approx(8.0, abs=0.01)  # the times are kept as before
    # At low speed a few per cent is nothing: it must also be faster by a fixed amount.
    slow = scout.SplitTimes()
    for _ in range(scout.FAST_NEEDS_LAPS):
        lap(slow, 20.0)
    assert not slow.is_fast(0.5, 32.5) and slow.is_fast(0.5, 33.5)
    # A detour can be told to rest: the driver's own action throughout.
    detour = Detour(seed=2, period_s=0.05)
    detour.new_lap(16.0)
    detour.rest()
    action = Action(0.3, 1.0, 0.0)
    assert all(detour.apply(action, 0.05 * step) == action for step in range(400))


class _ToySimulator(_PracticeEnvironment):
    """A race that repeats exactly: the same actions give the same moments."""

    def __init__(self) -> None:
        super().__init__()
        self.resets = 0
        self.state = (0.0, 0.0, 0.0)

    def reset(self) -> object:
        self.resets += 1
        self.state = (0.0, 0.0, 0.0)
        return self._result()

    def step(self, action: Action) -> object:
        arc, side, time_s = self.state
        self.state = (
            arc + 4.0 + 2.0 * action.throttle,
            side + 3.0 * action.steering,
            time_s + 0.05,
        )
        return self._result()

    def _result(self) -> object:
        arc, side, time_s = self.state
        return _moment(arc, side, time_s, speed=60.0 + arc / 20.0, terminated=arc >= 940.0)


def _drive(environment: _ToySimulator, actions: list[tuple[float, float, float]]) -> object:
    result = environment.reset()
    for action in actions:
        result = environment.step(Action(*action))
    return result


def test_a_promising_point_is_written_down_and_rebuilt_by_another_car(tmp_path) -> None:
    folder = tmp_path / scout.SHARED_FOLDER
    every = scout.SAVE_EVERY_DECISIONS
    first, second = _ToySimulator(), _ToySimulator()
    finder = scout.PracticeBook(seed=1, shared=folder, name="m06")
    other = scout.PracticeBook(seed=2, shared=folder, name="m07")
    assert other.take_shared(second, now_s=0.0) == 0  # nothing written yet
    # The finder reaches a fast moment 60 decisions into a race and writes it down.
    actions = [(0.5, 1.0, 0.0)] * 30 + [(-0.2, 0.0, 0.0)] * 30
    moment = _drive(first, actions)
    assert finder.offer(first, moment, 6 * every, fast=True, actions=actions)
    (entry,) = finder.promising.values()
    assert (
        entry.file is not None and entry.file.parent == folder and entry.actions == tuple(actions)
    )
    assert [file.name for file in folder.glob("*.json")] == [entry.file.name]
    assert finder.take_shared(first, now_s=0.0) == 0  # its own file is not read back
    # Not before the next look is due.
    assert other.take_shared(second, now_s=1.0) == 0
    # The other car drives the same actions and has the same moment to save.
    assert other.take_shared(second, now_s=6.0) == 1
    (rebuilt,) = other.promising.values()
    assert (rebuilt.place, rebuilt.time_s, rebuilt.speed_mps) == (
        entry.place,
        entry.time_s,
        entry.speed_mps,
    )
    assert rebuilt.promising and rebuilt.file is None and rebuilt.actions == entry.actions
    assert other.loaded == 1 and second.resets == 1 and len(second.held) == 1
    assert other.take_shared(second, now_s=12.0) == 0  # seen already
    # A race taken up from the rebuilt point goes on from its actions.
    assert other.choose() is rebuilt or other.choose() is None
    # When the finder drops the point, its file goes too.
    finder._drop(first, entry)
    assert not list(folder.glob("*.json")) and not first.held


def test_what_was_written_down_is_only_kept_if_it_is_the_same_moment(tmp_path) -> None:
    import json

    folder = tmp_path / scout.SHARED_FOLDER
    every = scout.SAVE_EVERY_DECISIONS
    first, second = _ToySimulator(), _ToySimulator()
    finder = scout.PracticeBook(seed=1, shared=folder, name="m06")
    places = []
    for index, length in enumerate((40, 80, 120)):
        actions = [(0.0, 1.0, 0.0)] * length
        assert finder.offer(first, _drive(first, actions), every, fast=True, actions=actions)
        places.append(max(finder.promising, key=lambda place: place[0]))
        os.utime(finder.promising[places[-1]].file, (1000 + index, 1000 + index))
    files = sorted(folder.glob("*.json"), key=lambda file: file.stat().st_mtime)
    # One file claims a speed the actions do not give (another map, another simulator),
    # one is not readable, and one would end the race before its moment.
    record = json.loads(files[0].read_text(encoding="utf-8"))
    record["speed_mps"] += 5.0
    files[0].write_text(json.dumps(record), encoding="utf-8")
    os.utime(files[0], (1000, 1000))
    (folder / "broken.json").write_text("{not json", encoding="utf-8")
    ended = dict(record, place=[30, 0], actions=[[0.0, 1.0, 0.0]] * 400)
    (folder / "ended.json").write_text(json.dumps(ended), encoding="utf-8")
    os.utime(folder / "ended.json", (900, 900))
    os.utime(folder / "broken.json", (950, 950))
    other = scout.PracticeBook(seed=2, shared=folder, name="m07")
    # A place this car already holds a promising point at is left alone, without driving.
    held = _drive(second, [(0.0, 1.0, 0.0)] * 120)
    assert other.offer(second, held, every, fast=True)
    resets = second.resets
    # Newest first, two at a time: the newest is held already, the next is rebuilt, the
    # one after claims the wrong speed.
    assert other.take_shared(second, now_s=0.0) == 2
    assert second.resets == resets + 2 and other.loaded == 1
    assert sorted(other.promising) == sorted(places[1:])
    # Next look: the unreadable file is skipped, the one that ends the race is not kept.
    assert other.take_shared(second, now_s=10.0) == 1
    assert other.loaded == 1 and len(other.promising) == 2
    assert len(second.held) == 2
    assert other.take_shared(second, now_s=20.0) == 0


def test_old_files_are_cleared_at_the_first_look(tmp_path, monkeypatch) -> None:
    folder = tmp_path / scout.SHARED_FOLDER
    folder.mkdir()
    for index in range(6):
        file = folder / f"old-{index}.json"
        file.write_text("{}", encoding="utf-8")
        os.utime(file, (1000 + index, 1000 + index))
    monkeypatch.setattr(scout, "SHARED_FILES_KEPT", 4)
    book = scout.PracticeBook(seed=1, shared=folder, name="m06")
    assert book.take_shared(_ToySimulator(), now_s=0.0) == 0
    assert sorted(file.name for file in folder.glob("*.json")) == [
        f"old-{index}.json" for index in (2, 3, 4, 5)
    ]
    # A book with no folder shares nothing.
    alone = scout.PracticeBook(seed=1)
    simulator = _ToySimulator()
    assert alone.offer(simulator, _drive(simulator, [(0.0, 1.0, 0.0)] * 40), 10, fast=True)
    assert alone.take_shared(simulator) == 0 and next(iter(alone.promising.values())).file is None


def test_a_long_race_is_timed_every_20_metres() -> None:
    assert scout.split_marks_for(None) == 51
    assert scout.split_marks_for(825.8) == 51  # Vacanza: 2 % is 16.5 m
    assert scout.split_marks_for(27_811.6) == 1392  # Sanded Scree: every 20 m
    assert scout.split_marks_for(1e9) == scout.SPLIT_MOST_MARKS


def test_practice_goes_where_the_laps_lose_time() -> None:
    splits = scout.SplitTimes(101)

    def lap(slow_from: float, slow_by_s: float) -> None:
        """A 20 s lap that loses ``slow_by_s`` between ``slow_from`` and 10 % later."""

        splits.start()
        for step in range(1, 1001):
            progress = step / 1000
            lost = slow_by_s * min(1.0, max(0.0, (progress - slow_from) / 0.1))
            splits.see(progress, progress * 20.0 + lost)
        splits.finish()

    for slow in (0.0, 2.0, 2.0, 0.0, 2.0):
        lap(0.6, slow)
    # The laps lose 2 s, now and then, between 60 % and 70 % of the way round: three laps
    # of five, 1.2 s on average.
    assert splits.loss_ahead_s(0.55, 0.2) == pytest.approx(1.2, abs=0.05)
    assert splits.loss_ahead_s(0.1, 0.2) == pytest.approx(0.0, abs=0.01)

    book = scout.PracticeBook(seed=1, share=1.0, loss_ahead=lambda p: splits.loss_ahead_s(p, 0.2))
    near = scout.PracticePoint(None, (30, 0), 11.0, 30.0, 0.55)
    far = scout.PracticePoint(None, (5, 0), 2.0, 30.0, 0.1)
    weights = book.weights([near, far])
    assert weights[0] > 2.5 * weights[1]


def test_a_mistake_made_in_a_few_laps_is_where_the_points_are_kept() -> None:
    splits = scout.SplitTimes(101)

    def lap(slow_by_s: float) -> None:
        """A 20 s lap that loses ``slow_by_s`` between 60 % and 70 % of the way round."""

        splits.start()
        for step in range(1, 1001):
            progress = step / 1000
            lost = slow_by_s * min(1.0, max(0.0, (progress - 0.6) / 0.1))
            splits.see(progress, progress * 20.0 + lost)
        splits.finish()

    # A turn missed in one lap of three costs 4.5 s there: the middle lap is clean, so it
    # is the average lap that shows the 1.5 s to be won.
    for slow in (0.0, 0.0, 4.5):
        lap(slow)
    assert splits.loss_ahead_s(0.55, 0.2) == pytest.approx(1.5, abs=0.05)
    assert splits.loss_ahead_s(0.2, 0.2) == pytest.approx(0.0, abs=0.01)

    # A car saves its way round with room for three: the points with the least time lost
    # after them make room, so the three kept are the ones just before the mistake (not the
    # last three saved, as when the place passed most gave way).
    environment = _PracticeEnvironment()
    every = scout.SAVE_EVERY_DECISIONS
    book = scout.PracticeBook(
        seed=1, capacity=3, share=1.0, loss_ahead=lambda p: splits.loss_ahead_s(p, 0.2)
    )
    for arc in range(100, 960, 40):
        book.offer(environment, _moment(arc, 0, arc / 50), every)
    assert sorted(book.points) == [(12, 0), (13, 0), (14, 0)]  # 50, 54 and 58 % round
    assert len(environment.held) == 3

    # What a point loses is asked again once a race is over, when a lap may have been
    # timed: three clean laps more make it one lap of six, 0.75 s.
    for _ in range(3):
        lap(0.0)
    held = book.points[(12, 0)]
    assert book._lost_ahead(held) == pytest.approx(1.5, abs=0.05)
    book.end_race(environment, None, fast_from_s=None, finished=True)
    assert book._lost_ahead(held) == pytest.approx(0.75, abs=0.05)

    # Before any lap is timed nothing is lost anywhere, and the place passed most gives way.
    untimed = scout.SplitTimes(101)
    early_environment = _PracticeEnvironment()
    early = scout.PracticeBook(
        seed=1, capacity=2, share=1.0, loss_ahead=lambda p: untimed.loss_ahead_s(p, 0.2)
    )
    for arc in (100, 100, 100, 300):
        early.offer(early_environment, _moment(arc, 0, 3.0), every)
    assert early.offer(early_environment, _moment(500, 0, 9.0), every)
    assert sorted(early.points) == [(7, 0), (12, 0)]
    assert len(early_environment.held) == 2


class _WallSimulator(_ToySimulator):
    """The toy race with a wall at 800 m: a car that does not steer round it stops there."""

    def step(self, action: Action) -> object:
        arc, side, time_s = self.state
        ahead = arc + 4.0 + 2.0 * action.throttle
        if arc < 800.0 <= ahead and action.steering < 0.5:
            ahead = arc  # against the wall
        self.state = (ahead, side + 3.0 * action.steering, time_s + 0.05)
        return self._result()


def _race_into_the_wall(book: scout.PracticeBook, environment: _ToySimulator) -> None:
    """A whole race straight on until it has stood at the wall for 5 s, and its end."""

    book.choose()
    environment.reset()
    actions: list[tuple[float, float, float]] = []
    for steps in range(1, 234):
        actions.append((0.0, 1.0, 0.0))
        result = environment.step(Action(*actions[-1]))
        book.offer(environment, result, steps, actions=actions)
    book.end_race(environment, None, fast_from_s=None, finished=False, stuck=True)


def test_the_moment_before_a_race_got_stuck_is_driven_again_and_kept() -> None:
    environment = _WallSimulator()
    book = scout.PracticeBook(seed=3, capacity=3, share=0.0)  # whole races only, here
    _race_into_the_wall(book, environment)
    # It reached 798 m at 6.65 s and stood there. The moment kept is the last saving step
    # 4 s before that: 50 decisions in, 2.5 s, 300 m along.
    resets = environment.resets
    assert book.take_stuck(environment) == 1  # it drove the simulator: a new race is due
    assert environment.resets == resets + 1
    assert list(book.stuck) == [(7, 0)]
    held = book.stuck[(7, 0)]
    assert held.time_s == pytest.approx(2.5) and held.stuck_at_m == pytest.approx(798.0)
    assert len(held.actions) == 50 and book.stuck_kept == 1 and book.stuck_missed == 0
    # It shares the simulator's room with the other saves: an ordinary one gave way.
    assert len(book.points) == 2 and len(environment.held) == 3
    assert book.take_stuck(environment) == 0  # nothing more waiting
    # The same place again is not kept twice.
    _race_into_the_wall(book, environment)
    assert book.take_stuck(environment) == 0 and book.stuck_kept == 1

    # Driven again in a race that does not repeat (a faster car), nothing is kept.
    other = scout.PracticeBook(seed=3, capacity=3, share=0.0)
    _race_into_the_wall(other, environment)

    class _Faster(_WallSimulator):
        def step(self, action: Action) -> object:
            arc, side, time_s = self.state
            self.state = (arc + 5.0 + 2.0 * action.throttle, side, time_s + 0.05)
            return self._result()

    assert other.take_stuck(_Faster()) == 1
    assert not other.stuck and other.stuck_missed == 1


def test_where_races_got_stuck_is_practised_until_the_driver_gets_past() -> None:
    environment = _WallSimulator()
    book = scout.PracticeBook(seed=4, capacity=10, share=1.0)
    _race_into_the_wall(book, environment)
    book.take_stuck(environment)
    held = book.stuck[(7, 0)]
    # Half the practice races, while there is such a moment, and the driver is left alone.
    picks = []
    for _ in range(400):
        pick = book.choose()
        picks.append(pick is held)
        if pick is held:
            assert not book.exploring
    assert 150 < sum(picks) < 250
    held.tries = 0

    def from_the_moment(got_to_m: float) -> None:
        book.choose()
        book.offer(environment, _moment(300.0, 0, 2.55), 1)
        book.offer(environment, _moment(got_to_m, 0, 9.0), 2)
        book.end_race(environment, held, fast_from_s=None, finished=got_to_m > 900.0)

    # Getting past is getting 50 m beyond where it stood; three times in a row lets it go.
    from_the_moment(870.0)
    from_the_moment(798.0)  # stuck again: the count starts over
    assert held.tries == 2 and held.wins == 1 and held.streak == 0
    from_the_moment(870.0)
    from_the_moment(900.0)
    assert (7, 0) in book.stuck
    from_the_moment(930.0)
    assert (7, 0) not in book.stuck and book.stuck_cleared == 1
    assert held.point not in environment.held  # its save is freed

    # A moment the driver never gets past from is let go too, after enough tries.
    _race_into_the_wall(book, environment)
    book.take_stuck(environment)
    held = book.stuck[(7, 0)]
    for _ in range(scout.STUCK_MOST_TRIES):
        from_the_moment(798.0)
    assert not book.stuck and book.stuck_cleared == 1


def test_a_race_stuck_at_its_start_or_ended_otherwise_keeps_nothing() -> None:
    environment = _WallSimulator()
    book = scout.PracticeBook(seed=5, capacity=10, share=0.0)
    # Stuck within moments of the start: there is no moment 4 s before.
    book.choose()
    for steps in range(1, 30):
        book.offer(
            environment, _moment(30.0, 0, 0.05 * steps), steps, actions=[(0.0, 1.0, 0.0)] * steps
        )
    book.end_race(environment, None, fast_from_s=None, finished=False, stuck=True)
    assert book.take_stuck(environment) == 0
    # A race that ended any other way (finished, or out of time) keeps nothing either.
    book.choose()
    environment.reset()
    actions: list[tuple[float, float, float]] = []
    for steps in range(1, 200):
        actions.append((0.0, 1.0, 0.0))
        book.offer(environment, environment.step(Action(*actions[-1])), steps, actions=actions)
    book.end_race(environment, None, fast_from_s=None, finished=False)
    assert book.take_stuck(environment) == 0 and not book.stuck
