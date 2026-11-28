"""Checkpoints in the road's order (order.json), and the waived off-line charge."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_forever_training import _pipeline  # the shared pipeline on the test line

import tmrl_speedrun.forever_training as forever
from tmrl_speedrun import trail
from tmrl_speedrun.bridge.mock import MockTrackmania
from tmrl_speedrun.types import Action


def _box(x: float) -> tuple[Any, Any]:
    return np.array([[x, 0.0, 0.0]]), np.array([[x + 4.0, 6.0, 20.0]])


def _targets(order: tuple[int, ...] | None = None) -> trail.Targets:
    return trail.Targets(
        checkpoints=(_box(100.0), _box(200.0), _box(300.0)), finish=_box(400.0), order=order
    )


def test_without_an_order_the_nearest_checkpoint_counts_as_before() -> None:
    compass = trail.Compass(_targets())
    assert compass.look((90.0, 1.0, 5.0), 0) == pytest.approx(10.0)
    compass.look((301.0, 1.0, 5.0), 1)
    assert compass.sequence == [2] and not compass.out_of_order


def test_a_checkpoint_out_of_the_roads_order_is_noticed() -> None:
    compass = trail.Compass(_targets(order=(0, 1, 2)))
    assert compass.look((0.0, 1.0, 5.0), 0) == pytest.approx(100.0)
    compass.look((301.0, 1.0, 5.0), 1)  # the car is at the third one
    assert compass.out_of_order and compass.sequence == [2]
    compass.reset()
    assert not compass.out_of_order and compass.sequence == []


def test_in_order_the_gap_and_the_aim_are_to_the_next_in_the_roads_order() -> None:
    compass = trail.Compass(_targets(order=(2, 0, 1)))  # the far one comes first on the road
    assert compass.look((90.0, 1.0, 5.0), 0) == pytest.approx(210.0)  # not the near one, 10 m
    assert compass.aim((90.0, 1.0, 5.0))[0] >= 300.0
    assert compass.look((301.0, 1.0, 5.0), 1) == pytest.approx(197.0)  # now back to the first
    assert not compass.out_of_order and compass.sequence == [2]
    compass.look((101.0, 1.0, 5.0), 2)
    compass.look((201.0, 1.0, 5.0), 3)
    assert compass.sequence == [2, 0, 1] and not compass.out_of_order
    assert compass.look((390.0, 1.0, 5.0), 3) == pytest.approx(10.0)  # the finish


def test_the_order_is_read_from_points_and_a_bad_file_is_ignored(tmp_path: Path) -> None:
    base = _targets()
    file = tmp_path / trail.ORDER_FILE
    file.write_text(json.dumps({"checkpoints": [[302, 1, 5], [102, 1, 5], [202, 1, 5]]}))
    assert trail.read_order(tmp_path, base).order == (2, 0, 1)
    file.write_text(json.dumps({"checkpoints": [[302, 1, 5], [302, 1, 5], [202, 1, 5]]}))
    assert trail.read_order(tmp_path, base).order is None  # one group named twice
    file.write_text(json.dumps({"checkpoints": [[302, 1, 5]]}))
    assert trail.read_order(tmp_path, base).order is None  # not every group
    file.write_text("not json")
    assert trail.read_order(tmp_path, base).order is None
    assert trail.read_order(tmp_path / "nowhere", base).order is None
    assert trail.read_order(tmp_path, None) is None


def test_a_waived_off_line_charge_stays_waived_by_the_race_clock(project_config: Any) -> None:
    pipeline = _pipeline(project_config)
    game = MockTrackmania()
    first = dataclasses.replace(game.reset(), race_time_ms=1_000)
    pipeline.reset(first)
    frame = dataclasses.replace(
        game.step(Action(0.0, 1.0, 0.0)),
        race_time_ms=1_060,
        is_in_offzone=True,
        received_monotonic_ns=first.received_monotonic_ns + 47_000_000,
    )
    result = pipeline.transition(frame, Action(0.0, 1.0, 0.0))
    # What the no-lap environment does past its trail's end: no charge, and it says so.
    components = {**result.reward_components, "off_track": 0.0}
    waived = dataclasses.replace(
        result,
        reward=float(sum(components.values())),
        reward_components=components,
        info={**result.info, "off_track_waived": True},
    )
    charged = forever.race_time_charged(waived, first, project_config.reward)
    assert charged.reward_components["off_track"] == 0.0
    # The time charge is still set right by the race clock.
    assert charged.reward_components["time"] == pytest.approx(
        project_config.reward.time_per_s * 0.06
    )


def test_the_simulators_word_on_which_checkpoint_was_taken_beats_the_nearest_guess() -> None:
    base = _targets(order=(0, 1, 2))
    targets = trail.Targets(
        checkpoints=base.checkpoints, finish=base.finish, order=base.order,
        ids=((11,), (22, 23), (33,)),
    )  # fmt: skip
    compass = trail.Compass(targets)
    # The car is nearest to the third checkpoint, but the simulator says it passed the first.
    compass.look((290.0, 1.0, 5.0), 1, taken_ids={11})
    assert compass.sequence == [0] and not compass.out_of_order
    # Either trigger of a linked checkpoint counts for its group.
    compass.look((290.0, 1.0, 5.0), 2, taken_ids={11, 23})
    assert compass.sequence == [0, 1] and not compass.out_of_order
    # Ids that name nothing waiting fall back to the nearest.
    compass.look((301.0, 1.0, 5.0), 3, taken_ids={11, 23, 99})
    assert compass.sequence == [0, 1, 2]


def test_reading_the_order_keeps_the_triggers_ids(tmp_path: Path) -> None:
    base = _targets()
    with_ids = trail.Targets(
        checkpoints=base.checkpoints, finish=base.finish, ids=((1,), (2,), (3,))
    )
    (tmp_path / trail.ORDER_FILE).write_text(
        json.dumps({"checkpoints": [[302, 1, 5], [102, 1, 5], [202, 1, 5]]})
    )
    read = trail.read_order(tmp_path, with_ids)
    assert read.order == (2, 0, 1) and read.ids == ((1,), (2,), (3,))
