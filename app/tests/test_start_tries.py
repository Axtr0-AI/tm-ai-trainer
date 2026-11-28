"""Training laps that begin with pedals picked at random (no simulator needed)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import train_forever as trainer_tool

from tmrl_speedrun.forever_league import SharedLearnerSpec
from tmrl_speedrun.start_tries import MAX_DECISIONS, PEDAL_CHOICES, StartTries, StartTry
from tmrl_speedrun.types import Action


def test_a_beginning_holds_the_pedals_and_leaves_the_steering() -> None:
    plan = StartTry(throttle=1.0, brake=0.0, decisions=3)
    wanted = Action(-0.4, 1.0, 1.0)
    for decision in range(3):
        driven = plan.apply(wanted, decision)
        assert (driven.steering, driven.throttle, driven.brake) == (-0.4, 1.0, 0.0)
    # From then on the driver's own action is driven, untouched.
    assert plan.apply(wanted, 3) is wanted and plan.apply(wanted, 400) is wanted
    assert plan.record() == [1.0, 0.0, 3.0]


def test_the_share_of_laps_and_every_choice_come_out_as_asked() -> None:
    tries = StartTries(seed=7, share=0.2)
    plans = [tries.new_lap() for _ in range(20_000)]
    held = [plan for plan in plans if plan is not None]
    assert tries.laps == len(held) and 0.18 < len(held) / len(plans) < 0.22
    # No pedal choice is preferred, and neither is any length.
    pedals = Counter((plan.throttle, plan.brake) for plan in held)
    assert set(pedals) == set(PEDAL_CHOICES)
    assert max(pedals.values()) < 1.15 * min(pedals.values())
    lengths = Counter(plan.decisions for plan in held)
    assert set(lengths) == set(range(1, MAX_DECISIONS + 1))
    assert max(lengths.values()) < 1.3 * min(lengths.values())
    # The same car draws the same beginnings again; another car draws others.
    again = StartTries(seed=7, share=0.2)
    assert [again.new_lap() for _ in range(200)] == plans[:200]
    other = StartTries(seed=8, share=0.2)
    assert [other.new_lap() for _ in range(200)] != plans[:200]
    assert all(StartTries(seed=1, share=1.0).new_lap() is not None for _ in range(50))


def test_the_settings_are_checked() -> None:
    for share in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            StartTries(seed=1, share=share)
    with pytest.raises(ValueError):
        StartTries(seed=1, share=0.2, max_decisions=0)


def test_a_league_keeps_the_share_in_its_record() -> None:
    plain = SharedLearnerSpec()
    assert plain.start_tries == 0.0 and "start_tries" not in plain.to_json()
    spec = SharedLearnerSpec(start_tries=0.2)
    assert spec.to_json()["start_tries"] == 0.2
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    # A record from before the setting existed, or with something odd in it, means none.
    assert SharedLearnerSpec.from_json({"device": "cuda"}).start_tries == 0.0  # type: ignore[union-attr]
    assert SharedLearnerSpec.from_json({"start_tries": True}).start_tries == 0.0  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        SharedLearnerSpec(start_tries=1.5)
    # A league can also ask for a smaller replay, for learning beside other leagues.
    small = SharedLearnerSpec(replay_rows=1_000_000)
    assert small.to_json()["replay_rows"] == 1_000_000 and "replay_rows" not in plain.to_json()
    assert SharedLearnerSpec.from_json(small.to_json()) == small
    with pytest.raises(ValueError):
        SharedLearnerSpec(replay_rows=10)


def test_the_trainer_takes_the_share_for_a_league_and_for_a_car() -> None:
    parser = trainer_tool.build_parser()
    league = parser.parse_args(["train", "--run-name", "lg", "--learner-start-tries", "0.2"])
    assert league.learner_start_tries == 0.2 and league.start_tries == 0.0
    car = parser.parse_args(["train", "--run-name", "lg-m03", "--start-tries", "0.2"])
    assert car.start_tries == 0.2
    assert parser.parse_args(["train", "--run-name", "lg"]).learner_start_tries == 0.0
