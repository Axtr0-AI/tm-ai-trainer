"""Path following (src/tmrl_speedrun/path_follow.py), without TICK: where one lap is ahead of
another on its line, which follows are tried, how inputs are joined, and a follow's steps on a
made-up matcher and finish."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tmrl_speedrun.brute_force import LapInputs
from tmrl_speedrun.path_follow import (
    FollowPlan,
    FollowSettings,
    LeadPoint,
    Match,
    PathFollow,
    StepLap,
    lead_profile,
    plan_follows,
    splice,
    step_ticks,
)


def lap(steer: list[int], seed: int = 7) -> LapInputs:
    count = len(steer)
    return LapInputs(
        seed,
        np.asarray(steer, dtype=np.int16),
        np.ones(count, dtype=bool),
        np.zeros(count, dtype=bool),
    )


def line(ticks: int, ahead: float = 0.0, side_m: float = 0.0) -> list[tuple[float, float, float]]:
    """A car on a straight at 1 m a tick, ``ahead`` ticks early, ``side_m`` off the line."""

    return [(t + ahead, side_m, 0.0) for t in range(ticks)]


def test_the_lead_is_found_to_a_fraction_of_a_tick() -> None:
    profile = lead_profile(line(300, ahead=3.4, side_m=0.5), line(300), every=10)
    middle = [point for point in profile if 30 <= point.tick <= 250]
    assert middle and all(point.lead == pytest.approx(3.4) for point in middle)
    assert all(point.off_m == pytest.approx(np.hypot(0.4, 0.5)) for point in middle)
    assert [point.tick for point in middle] == list(range(30, 251, 10))
    # Behind: a negative lead.
    behind = lead_profile(line(300, ahead=-2.0), line(300), every=50)
    assert [point.lead for point in behind if 50 <= point.tick <= 250] == pytest.approx([-2.0] * 5)


def test_a_lead_past_the_reach_is_left_out() -> None:
    profile = lead_profile(line(300, ahead=20.0), line(300), reach=15)
    assert not [point for point in profile if 30 <= point.tick <= 250]
    assert lead_profile([], line(10)) == [] and lead_profile(line(10), []) == []


# Like Jingle (2026-12-07): ahead 5.2 ticks at 10.75 s, 2.8 at 12.9 s, finish 15.65 s.
JINGLE = [
    LeadPoint(1000, 4.0, 0.2),
    LeadPoint(1075, 5.2, 0.3),
    LeadPoint(1150, 6.5, 2.5),  # further ahead but off the line: not followed
    LeadPoint(1200, 3.5, 0.4),
    LeadPoint(1290, 2.8, 0.5),
    LeadPoint(1450, 2.0, 0.1),  # too near the finish to follow from
]


def test_the_follows_tried_and_their_order() -> None:
    assert plan_follows(JINGLE, 1565) == [
        FollowPlan(1075, 4),  # one tick less than the lead where it is furthest ahead
        FollowPlan(1290, 3),  # the lead, rounded, at the last point on the line
        FollowPlan(1075, 3),  # two less where furthest ahead
    ]
    assert plan_follows(JINGLE, 1565, on_line_m=3.0)[0] == FollowPlan(1150, 5)


def test_no_follow_without_a_lead_of_two_ticks() -> None:
    assert plan_follows([LeadPoint(500, 1.9, 0.1), LeadPoint(600, 1.2, 0.1)], 1500) == []
    assert plan_follows([LeadPoint(500, 3.0, 5.0)], 1500) == []  # off the line
    assert plan_follows([], 1500) == []
    # A lead under three: a follow under one tick early is not tried.
    assert plan_follows([LeadPoint(500, 2.2, 0.1)], 1500) == [
        FollowPlan(500, 1),
        FollowPlan(500, 2),
    ]


def test_splice_joins_the_inputs_with_the_lead() -> None:
    a = lap(list(range(1, 11)), seed=3)  # 10 ticks: 1..10
    b = lap(list(range(100, 112)), seed=9)  # 12 ticks: 100..111
    joined = splice(a, b, 4, 2)
    assert joined.seed == 3
    assert joined.steer.tolist() == [1, 2, 3, 4, 5, 107, 108, 109, 110, 111]
    assert joined.steer.dtype == np.int16
    assert joined.accel.dtype == bool and joined.brake.dtype == bool
    # A lap shorter than the join holds its last input; B's last input is held on past its end.
    short = splice(lap([1, 2, 3]), b, 5, 0)
    assert short.steer.tolist() == [1, 2, 3, 3, 3, 3, 106, 107, 108, 109, 110, 111]
    assert splice(a, b, 11, 3).steer.tolist() == [*range(1, 11), 10, 10]


def test_the_steps_of_a_follow() -> None:
    settings = FollowSettings(step_ticks=40, end_ticks=30)
    assert step_ticks(FollowPlan(1000, 3), 1200, settings) == [1000, 1040, 1080, 1120, 1160]
    assert step_ticks(FollowPlan(1190, 3), 1200, settings) == []


class FakeMatcher:
    """Each step's lap: the inputs it was given with steering 50 at the match tick."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int]] = []

    def __call__(
        self, source: LapInputs, b_tick: int, match_tick: int, low: int, seed: int
    ) -> Match:
        self.calls.append((b_tick, match_tick, low, seed))
        made = source.copy()
        made.steer[match_tick] = 50
        return Match(made, distance_m=0.1, rotation_deg=0.5, velocity_mps=0.2, attempts=10)


class FakeFinish:
    """Finishes only some steps' laps, each in its own time."""

    def __init__(self, times: dict[int, int]) -> None:
        self.times = times
        self.laps: list[LapInputs] = []

    def drive(self, lap: LapInputs, start: Any, last_tick: int) -> int | None:
        assert start is None and last_tick == lap.ticks - 1
        self.laps.append(lap)
        return self.times.get(len(self.laps))


def test_a_follow_steps_along_and_keeps_the_laps_that_finish() -> None:
    a = lap([0] * 1300)
    b = lap([10] * 1300)
    finish = FakeFinish({2: 12_700, 4: 12_640})
    matcher = FakeMatcher()
    seen: list[StepLap] = []
    settings = FollowSettings(step_ticks=40, end_ticks=30, back_ticks=225, redo_ticks=20)
    # B finishes at tick 1200.
    follow = PathFollow(a, b, 12_000, matcher, finish, settings, on_step=seen.append)
    laps = follow.run(FollowPlan(1000, 3), seed=5)
    assert [call[0] for call in matcher.calls] == [1000, 1040, 1080, 1120, 1160]
    assert [call[1] for call in matcher.calls] == [997, 1037, 1077, 1117, 1157]
    assert [call[2] for call in matcher.calls] == [997 - 225, 977, 1017, 1057, 1097]
    assert {call[3] for call in matcher.calls} == {5}
    assert len(seen) == 5 and [step.b_tick for step in seen] == [1000, 1040, 1080, 1120, 1160]
    # The fastest finishing lap first.
    assert [(step.b_tick, step.finish_ms) for step in laps] == [(1120, 12_640), (1040, 12_700)]
    # Each lap: A's inputs to the step (changed by the matcher), then B's.
    last = finish.laps[-1]
    assert last.steer[1157] == 50 and last.steer[997] == 50 and last.steer[500] == 0
    assert set(last.steer[1158:].tolist()) == {10}
    assert last.ticks == b.ticks - 3


def test_a_follow_stops_when_told() -> None:
    matcher = FakeMatcher()
    follow = PathFollow(
        lap([0] * 1300), lap([10] * 1300), 12_000, matcher, FakeFinish({1: 12_500}),
        should_stop=lambda: len(matcher.calls) >= 2,
    )  # fmt: skip
    laps = follow.run(FollowPlan(1000, 3), seed=1)
    assert len(matcher.calls) == 2
    assert [step.finish_ms for step in laps] == [12_500]
