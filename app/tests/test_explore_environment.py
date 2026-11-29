from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import tmrl_speedrun.tickgym_environment as gym_env
from tmrl_speedrun import trail
from tmrl_speedrun.config import load_config
from tmrl_speedrun.explore_environment import ExploreEnvironment
from tmrl_speedrun.map_geometry import TMRL_TRAIN_UID
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.types import Action

ROOT = Path(__file__).resolve().parents[1]
GYM_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-v1.toml"
SPEED_MPS = 40.0
START = (0.0, 10.0, 0.0)
GAS = Action(steering=0.0, throttle=1.0, brake=0.0)


class StraightGym:
    """A car that drives straight ahead (+z) from the start on a map with one checkpoint
    and a finish, in tickgym's sample layout. It can hit a wall or drive off a ledge."""

    def __init__(
        self,
        *,
        checkpoint_at: float = 300.0,
        finish_at: float = 700.0,
        wall_at: float | None = None,
        ledge_at: float | None = None,
        speed: float = SPEED_MPS,
    ) -> None:
        self.checkpoint_at, self.finish_at = checkpoint_at, finish_at
        self.wall_at, self.ledge_at, self.speed = wall_at, ledge_at, speed
        self.id = 7
        self.map = SimpleNamespace(map_uid=TMRL_TRAIN_UID)
        self.info = SimpleNamespace(server_version="fake")
        self.tick, self.z, self.moving = -1, 0.0, True
        self.finish_ms: int | None = None

    def reset(self, seed: int = 0) -> Any:
        del seed
        self.tick, self.z, self.moving, self.finish_ms = -1, 0.0, True, None
        return self._sample()

    def step(self, ticks: int, *, steer: int, accelerate: bool, brake: bool) -> Any:
        del steer, accelerate, brake
        assert self.finish_ms is None, "stepped a finished race"
        for _ in range(ticks):
            self.tick += 1
            if self.wall_at is not None and self.z >= self.wall_at:
                self.moving = False
            if self.moving:
                self.z += self.speed * 0.01
            if self.z >= self.finish_at:
                self.finish_ms = self.tick * 10 + 4
                break
        return self._sample()

    def close(self) -> None:
        pass

    def _sample(self) -> Any:
        finished = self.finish_ms is not None
        speed = self.speed if self.moving and self.tick >= 0 else 0.0
        fallen = self.ledge_at is not None and self.z >= self.ledge_at
        return SimpleNamespace(
            race_tick=self.tick,
            finished=finished,
            race=SimpleNamespace(
                race_time_ms=self.finish_ms if finished else self.tick * 10,
                lap_time_ms=max(0, self.tick * 10),
                lap=0,
                checkpoints_taken=int(self.z >= self.checkpoint_at),
            ),
            vehicle=SimpleNamespace(
                position=(START[0], START[1] - (40.0 if fallen else 0.0), self.z),
                rotation=(0.0, 0.0, 0.0, 1.0),
                linear_velocity=(0.0, 0.0, speed),
                speed=speed,
                in_water=False,
            ),
            drivetrain=SimpleNamespace(gear=2, steer=0, held=1),
            wheels=SimpleNamespace(contact=(True,) * 4, slipping=(False,) * 4),
        )


def _config(tmp_path: Path, track_id: str = "x-test") -> Any:
    """The recipe on a new explore track in ``tmp_path``."""

    map_file = tmp_path / "track.Map.Gbx"
    if not map_file.exists():
        map_file.write_bytes(b"map")
    track = trail.add_explore_track(
        tracks_root=tmp_path / "tracks",
        project_root=tmp_path,
        map_path=map_file,
        map_uid=TMRL_TRAIN_UID,
        map_sha256="ab" * 32,
        start=START,
        forward=(0.0, 0.0, 1.0),
        track_id=track_id,
    )
    config = load_config(GYM_CONFIG)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress, centerline_path=str(tmp_path / track.centerline)
        ),
    )


def _car(config: Any, tmp_path: Path, gym: StraightGym, name: str = "car-1", **kwargs: Any) -> Any:
    pytest.importorskip("tickgym")
    client = SimpleNamespace(
        open_map=lambda path: SimpleNamespace(id=3, connect=lambda groups: gym, close=lambda: None)
    )
    kwargs.setdefault("early_share", 0.0)  # every race on the whole trail, unless asked
    kwargs.setdefault("ways", False)  # the designs before the fourth, unless asked
    environment = ExploreEnvironment(
        config,
        gym_env.TickGymSettings(map_path=tmp_path / "track.Map.Gbx", seed=5),
        car=name,
        client=client,
        log=lambda _message: None,
        **kwargs,
    )
    environment.start()
    return environment


def _race(environment: Any) -> list[Any]:
    environment.reset()
    steps = []
    while True:
        steps.append(environment.step(GAS))
        if steps[-1].terminated or steps[-1].truncated:
            return steps


def test_a_car_past_the_stub_is_paid_for_new_ground_and_its_race_becomes_the_trail(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym())
    folder = car.trail_dir
    step_m = SPEED_MPS * car.period_s
    stub_steps = round(trail.SEED_LENGTH_M / step_m)
    steps = _race(car)
    last = steps[-1]
    # The race ends a fixed time after the car passed the end of the line, the way a
    # time limit ends it: not a failure.
    assert len(steps) == stub_steps + car.frontier_limit_steps - 1
    assert last.truncated and not last.terminated and last.reason == "episode_timeout"
    assert last.info["needs_reset"] and last.info["frontier_time_up"]
    with pytest.raises(RuntimeError):
        car.step(GAS)
    # On the stub the line pays; past it every metre of new ground pays what a new metre
    # of line would.
    per_m = config.reward.progress_per_m + config.reward.new_max_progress_per_m
    on_stub, beyond = steps[stub_steps - 3], steps[stub_steps + 10]
    assert "frontier_m" not in on_stub.info
    assert beyond.info["frontier_m"] == pytest.approx(step_m)
    assert beyond.reward_components["new_max_progress"] == pytest.approx(per_m * step_m)
    assert beyond.reward == pytest.approx(sum(beyond.reward_components.values()))
    # Far from the end of the line is not "off the track": there is no track there yet.
    assert last.projection.off_track and last.reward_components["off_track"] == 0.0
    # The race is now the trail: where the car got to, less the last second.
    state = trail.read_state(folder)
    assert state is not None and state.version == 1 and state.by == "car-1"
    driven = len(steps) * step_m
    assert state.key == trail.TrailKey(False, 0, pytest.approx(driven - SPEED_MPS, abs=3.0))
    assert car.adopted == 1


def test_the_trail_grows_race_by_race_to_a_finished_lap(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym())
    folder = car.trail_dir
    worth = []
    lengths = []
    for _ in range(4):
        steps = _race(car)
        state = trail.read_state(folder)
        assert state is not None
        worth.append(state.key)
        lengths.append(car.pipeline.centerline.total_length_m)
    # Each race is measured on the trail the race before it left, and gets further.
    assert lengths[0] == pytest.approx(trail.SEED_LENGTH_M)
    assert lengths[1] > 200 and lengths[2] > lengths[1] + 150 and lengths[3] > lengths[2] + 150
    assert [key.checkpoints for key in worth[:3]] == [0, 1, 1]
    assert worth[2].tail_m > worth[1].tail_m + 150
    # The fourth race reaches the finish: the trail is a whole lap, as a track's line is.
    assert steps[-1].terminated and steps[-1].reason == "finish"
    assert worth[3].finished and worth[3].finish_ms == steps[-1].frame.race_time_ms
    # On a finished trail a car is never "past the end": the line runs on through the finish.
    again = _race(car)
    assert again[-1].reason == "finish"
    assert not any("frontier_m" in step.info for step in again)
    # The same lap again is not better.
    state = trail.read_state(folder)
    assert state is not None and state.version == 4 and car.adopted == 4


def test_a_faster_lap_replaces_a_finished_trail_and_an_unfinished_race_never_does(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    slow = _car(config, tmp_path, StraightGym())
    for _ in range(4):
        _race(slow)
    folder = slow.trail_dir
    finished = trail.read_state(folder)
    assert finished is not None and finished.key.finished
    crasher = _car(config, tmp_path, StraightGym(wall_at=500.0), name="car-2")
    assert crasher.pipeline.centerline.total_length_m > 700  # it starts on the trail
    assert _race(crasher)[-1].reason == "stuck"
    assert trail.read_state(folder) == finished
    quick = _car(config, tmp_path, StraightGym(speed=44.0), name="car-3")
    assert _race(quick)[-1].reason == "finish"
    faster = trail.read_state(folder)
    assert faster is not None and faster.version == finished.version + 1
    assert faster.by == "car-3" and faster.key.finish_ms < finished.key.finish_ms


def test_a_tail_stops_short_of_the_wall_the_car_hit(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym(wall_at=150.0))
    steps = _race(car)
    # Standing at the wall is the shared stuck rule's business, here as anywhere.
    assert steps[-1].terminated and steps[-1].reason == "stuck"
    assert steps[-1].reward_components["stuck"] < 0
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 1
    assert state.key.tail_m == pytest.approx(150.0 - SPEED_MPS, abs=4.0)


def test_every_car_of_the_league_takes_up_the_trail_before_its_next_race(tmp_path: Path) -> None:
    config = _config(tmp_path)
    first = _car(config, tmp_path, StraightGym())
    second = _car(config, tmp_path, StraightGym(), name="car-2")
    _race(first)
    assert second.pipeline.centerline.total_length_m == pytest.approx(trail.SEED_LENGTH_M)
    second.reset()
    assert second.pipeline.centerline.total_length_m > 200
    assert second.centerline is second.pipeline.centerline
    # The second car's race starts where the first one's trail ends, and adds to it.
    steps = []
    while not steps or not (steps[-1].terminated or steps[-1].truncated):
        steps.append(second.step(GAS))
    state = trail.read_state(first.trail_dir)
    assert state is not None and state.version == 2 and state.by == "car-2"
    assert state.key.checkpoints == 1


def test_falling_off_the_trail_ends_the_race_but_a_drop_beyond_its_end_does_not(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    layer = _car(config, tmp_path, StraightGym())
    _race(layer)  # a trail of some 200 m
    faller = _car(config, tmp_path, StraightGym(ledge_at=100.0), name="car-2", fall_below_m=15.0)
    steps = _race(faller)
    assert steps[-1].terminated and steps[-1].reason == "stuck"
    assert steps[-1].info["fell_below_route"]
    assert steps[-1].frame.position[2] < 110.0
    # Past the end of the trail the road may go down: that is not a fall.
    length = faller.pipeline.centerline.total_length_m
    diver = _car(
        config, tmp_path, StraightGym(ledge_at=length + 20.0), name="car-3", fall_below_m=15.0
    )
    steps = _race(diver)
    assert steps[-1].reason == "episode_timeout" and steps[-1].info["frontier_time_up"]
    assert steps[-1].frame.position[1] < 0.0


def test_a_race_taken_up_from_a_saved_point_is_never_weighed(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym())
    car._from_saved_point = True
    car.reset()
    car._from_saved_point = True  # as after restore_point
    while True:
        step = car.step(GAS)
        if step.terminated or step.truncated:
            break
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 0


def test_a_race_from_a_later_start_never_becomes_the_trail(tmp_path: Path) -> None:
    # A test lap from a start variant: its first ticks are driven with the controls let
    # go, which no driver chose, so it must not shape what the other cars follow.
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym())
    car.reset()
    car.delay_start(3)
    steps = _drive_on(car)
    assert steps[-1].truncated and steps[-1].info["frontier_time_up"]
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 0 and car.adopted == 0
    # The next race from the real start is weighed as ever.
    _race(car)
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 1 and car.adopted == 1


# --------------------------------------------------------------------------------------
# The second design: toward the map's own checkpoints, and only over ground
# --------------------------------------------------------------------------------------


class LeapGym(StraightGym):
    """As ``StraightGym``, with no wheel on the ground from ``air_from`` to ``lands_at``
    (for good if that is None), and, with ``plate_x``, a map that says where its
    checkpoint and its finish are: plates across the road at ``plate_x`` to the side."""

    def __init__(
        self,
        *,
        air_from: float | None = None,
        lands_at: float | None = None,
        plate_x: float | None = None,
        plate_z: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.air_from, self.lands_at = air_from, lands_at
        if plate_x is not None:
            tickgym = pytest.importorskip("tickgym")

            def plate(x: float, z: float, kind: Any, group: int) -> Any:
                corners = [(x - 16, 6.0, z), (x + 16, 6.0, z), (x + 16, 14.0, z), (x - 16, 14.0, z)]
                return SimpleNamespace(
                    kind=kind, group_id=group, id=group, vertices=corners,
                    triangles=[(0, 1, 2), (0, 2, 3)],
                )  # fmt: skip

            self.map = SimpleNamespace(
                map_uid=TMRL_TRAIN_UID,
                lap_count=1,
                waypoints=[
                    plate(
                        plate_x,
                        self.checkpoint_at if plate_z is None else plate_z,
                        tickgym.WaypointKind.CHECKPOINT,
                        0,
                    ),
                    plate(0.0, self.finish_at, tickgym.WaypointKind.FINISH, 1),
                ],
            )

    def _sample(self) -> Any:
        sample = super()._sample()
        in_air = (
            self.air_from is not None
            and self.z >= self.air_from - 1e-6
            and (self.lands_at is None or self.z < self.lands_at - 1e-6)
        )
        sample.wheels = SimpleNamespace(contact=(not in_air,) * 4, slipping=(False,) * 4)
        return sample


def test_a_car_that_leaves_the_ground_past_the_trail_and_does_not_land_has_fallen(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, LeapGym(air_from=100.0))
    step_m = SPEED_MPS * car.period_s
    steps = _race(car)
    last = steps[-1]
    # Not the time limit: a failure, with a stuck car's penalty.
    assert last.terminated and not last.truncated and last.reason == "stuck"
    assert last.info["fell_past_trail"] and last.reward_components["stuck"] < 0
    assert last.reward_components["new_max_progress"] == 0.0
    fell_for_m = last.frame.position[2] - 100.0
    assert fell_for_m == pytest.approx(SPEED_MPS * trail.AIR_FALL_S, abs=2 * step_m)
    # On the ground past the stub every metre was paid; in the air none.
    ground = [step for step in steps if 40.0 < step.frame.position[2] < 100.0 - step_m]
    air = [step for step in steps if step.frame.position[2] > 100.0 + step_m]
    assert ground and all("frontier_m" in step.info for step in ground)
    assert air and not any("frontier_m" in step.info for step in air)
    # The trail ends a second before the edge, and has nothing of the air in it.
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 1
    assert state.key.tail_m == pytest.approx(100.0 - SPEED_MPS, abs=2 * step_m + 2.0)
    # The next car is paid on that trail, then for the ground to the edge, and falls too:
    # its race changes nothing.
    again = _race(_car(config, tmp_path, LeapGym(air_from=100.0), name="car-2"))
    assert again[-1].info["fell_past_trail"]
    assert trail.read_state(car.trail_dir) == state


def test_a_leap_is_paid_when_it_lands_by_the_ground_it_covered(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, LeapGym(air_from=100.0, lands_at=160.0))
    step_m = SPEED_MPS * car.period_s
    per_m = config.reward.progress_per_m + config.reward.new_max_progress_per_m
    steps = _race(car)
    leap = [step for step in steps if 100.0 + step_m < step.frame.position[2] < 160.0 - step_m]
    assert leap and not any("frontier_m" in step.info for step in leap)
    after = [step for step in steps if step.frame.position[2] > 150.0 and "frontier_m" in step.info]
    landing = after[0]
    assert landing.info["frontier_m"] == pytest.approx(60.0 + step_m, abs=2 * step_m)
    assert landing.reward_components["new_max_progress"] == pytest.approx(
        per_m * landing.info["frontier_m"]
    )
    assert after[1].info["frontier_m"] == pytest.approx(step_m)
    # It came down, so the race ends by time, and the trail runs on over the leap.
    assert steps[-1].truncated and steps[-1].info["frontier_time_up"]
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.key.tail_m > 170.0


def test_the_trail_ends_nearest_to_the_checkpoint_the_map_shows(tmp_path: Path) -> None:
    config = _config(tmp_path)

    # The map's checkpoint lies 60 m to the side of this car's straight road, 120 m on;
    # the car never takes it.
    def gym() -> LeapGym:
        return LeapGym(plate_x=60.0, plate_z=120.0, checkpoint_at=1e9, finish_at=1e9)

    car = _car(config, tmp_path, gym())
    step_m = SPEED_MPS * car.period_s
    per_m = config.reward.progress_per_m + config.reward.new_max_progress_per_m
    steps = _race(car)
    assert steps[-1].info["frontier_time_up"] and steps[-1].frame.position[2] > 250.0
    # Coming nearer was paid on top of the new ground; going on past it only the ground.
    nearing = [step for step in steps if 40.0 < step.frame.position[2] < 110.0]
    leaving = [step for step in steps if step.frame.position[2] > 130.0]
    assert all(step.info.get("nearer_m", 0.0) > 0.0 for step in nearing)
    assert not any("nearer_m" in step.info for step in leaving)
    assert all("frontier_m" in step.info for step in leaving)
    # (And, since the third design, reaching further along the pointer to it.)
    one = nearing[5]
    # (The pointer aims 6 m inside the plate's near side: 50 m to the side, 96 m on.)
    assert one.projection.delta_m == pytest.approx(step_m * 96.0 / math.hypot(50.0, 96.0), abs=0.01)
    assert one.reward_components["new_max_progress"] == pytest.approx(
        per_m * (one.info["frontier_m"] + one.info["nearer_m"])
        + config.reward.new_max_progress_per_m * one.projection.delta_m
    )
    # The trail is the road to where the checkpoint was nearest, not the 260 m driven.
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 1
    assert state.key.gap_m == pytest.approx(44.0, abs=1.0)
    assert state.key.tail_m == pytest.approx(120.0, abs=2 * step_m + 2.0)
    # A second race drives 240 m past that end and comes no nearer: the trail stands.
    second = _car(config, tmp_path, gym(), name="car-2")
    steps = _race(second)
    assert steps[-1].frame.position[2] > 330.0
    assert trail.read_state(car.trail_dir) == state


def test_with_the_maps_targets_the_trail_still_grows_to_a_finished_lap(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, LeapGym(plate_x=0.0))
    worth = []
    for _ in range(4):
        steps = _race(car)
        state = trail.read_state(car.trail_dir)
        assert state is not None
        worth.append(state.key)
    assert [key.checkpoints for key in worth[:3]] == [0, 1, 1]
    # Toward the checkpoint first, then, with it taken, toward the finish.
    assert worth[0].gap_m < 100.0 and worth[1].gap_m > worth[0].gap_m
    assert worth[2].gap_m < worth[1].gap_m - 150.0
    assert steps[-1].terminated and steps[-1].reason == "finish"
    assert worth[3].finished and worth[3].finish_ms == steps[-1].frame.race_time_ms


def test_a_trail_that_has_stood_still_gives_its_cars_longer_races(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, StraightGym())
    car.reset()
    assert car.frontier_limit_steps == round(trail.FRONTIER_S / car.period_s)
    record = car.trail_dir / trail.TRAIL_FILE
    old = record.stat().st_mtime - 95.0
    os.utime(record, (old, old))
    car._terminal_sealed = True
    car.reset()
    assert car.frontier_limit_steps == round(
        (trail.FRONTIER_S + 3 * trail.FRONTIER_MORE_S) / car.period_s
    )


# --------------------------------------------------------------------------------------
# The pointer past the trail's end, and the record of races (third design)
# --------------------------------------------------------------------------------------


def test_past_its_end_a_car_measures_on_a_pointer_to_the_next_checkpoint(tmp_path: Path) -> None:
    config = _config(tmp_path)
    # The checkpoint is straight ahead at 300 m, the finish at 700 m.
    car = _car(config, tmp_path, LeapGym(plate_x=0.0))
    step_m = SPEED_MPS * car.period_s
    reward = config.reward
    # The trail is the 24 m stub; the line the car measures on runs on into the plate.
    assert car._trail_length_m == pytest.approx(trail.SEED_LENGTH_M)
    line = car.pipeline.centerline
    assert line.total_length_m == pytest.approx(300.0 - 0.1 + trail.POINTER_INTO_M, abs=0.3)
    assert line.points[-1] == pytest.approx((0.0, 10.0, line.total_length_m), abs=0.01)
    steps = _race(car)
    # Past the stub the pointer pays as line does, on top of the new ground and of
    # coming nearer; and the race still ends by its time past the trail's end.
    beyond = steps[round(trail.SEED_LENGTH_M / step_m) + 10]
    assert beyond.projection.arc_length_m > trail.SEED_LENGTH_M + 10.0
    assert beyond.reward_components["progress"] == pytest.approx(reward.progress_per_m * step_m)
    per_m = reward.progress_per_m + reward.new_max_progress_per_m
    assert beyond.reward_components["new_max_progress"] == pytest.approx(
        reward.new_max_progress_per_m * step_m
        + per_m * (beyond.info["frontier_m"] + beyond.info["nearer_m"])
    )
    assert beyond.reward_components["off_track"] == 0.0
    assert beyond.reward == pytest.approx(sum(beyond.reward_components.values()))
    assert steps[-1].info["frontier_time_up"]
    assert len(steps) == round(trail.SEED_LENGTH_M / step_m) + car.frontier_limit_steps - 1
    # The race became the trail, and the next race measures on the new trail and on a
    # new pointer from its end.
    state = trail.read_state(car.trail_dir)
    assert state is not None and state.version == 1 and state.key.checkpoints == 0
    car.reset()
    assert car._trail_length_m == pytest.approx(state.length_m, abs=0.5)
    assert car.pipeline.centerline.total_length_m == pytest.approx(line.total_length_m, abs=0.5)


def test_a_pointer_to_the_side_costs_nothing_for_driving_on(tmp_path: Path) -> None:
    config = _config(tmp_path)
    # The checkpoint lies 60 m to the side, 120 m on; the road goes straight past it.
    car = _car(
        config, tmp_path, LeapGym(plate_x=60.0, plate_z=120.0, checkpoint_at=1e9, finish_at=1e9)
    )
    line = car.pipeline.centerline
    assert line.points[-1][0] > 44.0 and line.total_length_m > trail.SEED_LENGTH_M + 100.0
    steps = _race(car)
    past = [step for step in steps if step.frame.position[2] > 200.0]
    assert past and steps[-1].info["frontier_time_up"]
    for step in past:
        # No further along the pointer: no line pay, no penalty, only the new ground.
        assert step.reward_components["progress"] == 0.0
        assert step.reward_components["backward"] == 0.0
        assert step.reward_components["off_track"] == 0.0
        assert "frontier_m" in step.info and "nearer_m" not in step.info


def test_some_of_a_cars_races_are_kept_for_the_record(tmp_path: Path) -> None:
    config = _config(tmp_path)
    car = _car(config, tmp_path, LeapGym(plate_x=0.0, wall_at=150.0))
    for _ in range(11):
        _race(car)
    lines = (car.trail_dir / trail.RACES_FOLDER / "car-1.jsonl").read_text("utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    # The race that became the trail, and every tenth one.
    assert [record["race"] for record in records] == [1, 10]
    first, tenth = records
    assert first["grew"] and len(first["path"]) > 5
    assert first["end"][2] == pytest.approx(150.0, abs=3.0)
    assert not tenth["grew"] and tenth["reason"] in ("stuck", "episode_timeout")
    assert tenth["gap_least"] == pytest.approx(150.0, abs=3.0) and tenth["cps"] == 0
    assert tenth["trail_m"] < tenth["line_m"] and tenth["past_end_steps"] > 0


def test_some_races_leave_the_trail_early_and_measure_on_a_pointer_from_there(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    # The checkpoint is straight ahead at 300 m. The first race lays a trail of 220 m or so.
    first = _car(config, tmp_path, LeapGym(plate_x=0.0))
    _race(first)
    state = trail.read_state(first.trail_dir)
    assert state is not None and state.length_m > 200.0
    # A car whose every race leaves early: each time somewhere else on the trail, never
    # at its end, and from there straight to the plate.
    car = _car(
        config, tmp_path, LeapGym(plate_x=0.0, wall_at=260.0), name="car-2", early_share=1.0
    )
    kept = []
    for _ in range(12):
        car.reset()
        assert car._early
        assert car._trail_line.total_length_m == pytest.approx(state.length_m, abs=0.5)
        assert 3.5 <= car._trail_length_m < state.length_m - 1.0
        assert car.pipeline.centerline.total_length_m == pytest.approx(308.0, abs=0.5)
        kept.append(round(car._trail_length_m))
        steps = []
        while not steps or not (steps[-1].terminated or steps[-1].truncated):
            steps.append(car.step(GAS))
        # Past the part it kept, the race is paid as past a trail's end.
        after = [
            step
            for step in steps
            if car._trail_length_m + 6.0 < step.frame.position[2] < 250.0  # short of the wall
        ]
        assert after and all("frontier_m" in step.info for step in after)
    assert len(set(kept)) > 6
    # The same car with no early races measures on the whole trail again.
    car.early_share = 0.0
    car.reset()
    assert not car._early and car._trail_length_m == pytest.approx(state.length_m, abs=0.5)
    whole = car.pipeline
    car._terminal_sealed = True
    car.reset()
    assert car.pipeline is whole
    with pytest.raises(ValueError):
        _car(config, tmp_path, LeapGym(), name="car-3", early_share=1.5)


# --------------------------------------------------------------------------------------
# The fourth design: many ways kept at once
# --------------------------------------------------------------------------------------


def _drive_on(car: Any) -> list[Any]:
    steps: list[Any] = []
    while not steps or not (steps[-1].terminated or steps[-1].truncated):
        steps.append(car.step(GAS))
    return steps


def test_with_the_ways_on_a_race_leaves_ways_and_the_next_ones_drive_to_them(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    gym = StraightGym(checkpoint_at=1e9, finish_at=1e9)
    car = _car(config, tmp_path, gym, ways=True, way_share=0.0, pointer_share=0.0)
    folder = car.trail_dir
    step_m = SPEED_MPS * car.period_s
    per_m = config.reward.progress_per_m + config.reward.new_max_progress_per_m
    steps = _race(car)
    assert steps[-1].truncated and steps[-1].info["frontier_time_up"]
    # The trail is still the stub: without a checkpoint no race replaces it.
    state = trail.read_state(folder)
    assert state is not None and state.version == 0 and car.adopted == 0
    # But the ground the race reached has ways now: every 12 m patch from the first a line
    # can lead to, up to a second before the race ended.
    ways = trail.read_ways(folder)
    assert ways is not None and ways.level == 0 and 15 <= len(ways.cells) <= 18
    assert max(trail.cell_from(name)[2] for name in ways.cells) == 18
    # Past the stub every patch no car had reached paid once, on top of its metres.
    fresh = [step for step in steps if "new_cell" in step.info]
    assert 19 <= len(fresh) <= 22
    assert len({step.info["new_cell"] for step in fresh}) == len(fresh)
    both = [step for step in fresh if "frontier_m" in step.info][3]
    assert both.reward_components["new_max_progress"] == pytest.approx(
        per_m * (step_m + trail.NEW_CELL_M)
    )
    # A car whose every race drives to one of the ways: its line is that way, with no
    # pointer, and it explores from the end of that way.
    car.way_share = 1.0
    seen = set()
    for race in range(6):
        ways = trail.read_ways(folder)
        assert ways is not None
        car.reset()
        assert car._way in ways.cells and not car._pointing
        file, keep, _steps = ways.cells[car._way]
        way = trail.load_way(folder, file)[:keep]
        assert trail.cell_name(trail.cell_of(way[-1, :3] + (0.0, 0.0, 0.5))) == car._way
        assert car._trail_length_m == pytest.approx(way[-1, 2], abs=0.5)
        assert car.pipeline.centerline.total_length_m == car._trail_length_m
        assert car._trail_line.total_length_m == pytest.approx(trail.SEED_LENGTH_M)
        seen.add(car._way)
        steps = _drive_on(car)
        # Only ground beyond what the ways held is paid as new.
        paid = [step.info["new_cell"] for step in steps if "new_cell" in step.info]
        assert all(name not in ways.cells for name in paid)
        beyond = [step for step in steps if step.frame.position[2] > car._trail_length_m + 6.0]
        assert beyond and all("frontier_m" in step.info for step in beyond)
        assert sum(car._chosen.values()) == race + 1
    assert len(seen) >= 3
    grown = trail.read_ways(folder)
    assert grown is not None and len(grown.cells) > 18
    assert trail.read_state(folder) == state


def test_with_the_ways_on_a_race_from_a_later_start_leaves_no_ways(tmp_path: Path) -> None:
    config = _config(tmp_path)
    gym = StraightGym(checkpoint_at=1e9, finish_at=1e9)
    car = _car(config, tmp_path, gym, ways=True, way_share=0.0, pointer_share=0.0)
    folder = car.trail_dir
    # A test lap from a start variant (the controls let go for its first ticks): no ways.
    car.reset()
    car.delay_start(3)
    assert _drive_on(car)[-1].info["frontier_time_up"]
    ways = trail.read_ways(folder)
    assert ways is None or not ways.cells
    state = trail.read_state(folder)
    assert state is not None and state.version == 0 and car.adopted == 0
    # The same race from the real start leaves them, as ever.
    _race(car)
    ways = trail.read_ways(folder)
    assert ways is not None and ways.level == 0 and len(ways.cells) >= 15


def test_a_lap_from_a_later_start_is_never_kept_as_the_fastest_lap(tmp_path: Path) -> None:
    config = _config(tmp_path)
    best = tmp_path / "car"
    gym = StraightGym(checkpoint_at=1e9, finish_at=200.0)
    car = _car(config, tmp_path, gym, best_lap_dir=best)
    exported: list[Path] = []

    def export(path: Path) -> int:
        exported.append(Path(path))
        Path(path).write_text("inputs\n", encoding="utf-8")
        return 5_004

    car.export_lap = export
    # A champion's test lap from a start variant: its first ticks with the controls let go,
    # and that wait in its time. It finishes, but it is no lap a driver drove: not kept.
    car.reset()
    car.delay_start(3)
    assert _drive_on(car)[-1].reason == "finish"
    assert exported == [] and not best.exists()
    # The same lap from the real start is kept: the inputs and the path each written whole
    # under a name of their own first, and the record last.
    last = _race(car)[-1]
    assert last.reason == "finish"
    record = json.loads((best / gym_env.BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
    assert record["finish_ms"] == last.frame.race_time_ms and record["exported_finish_ms"] == 5_004
    assert (best / gym_env.BEST_LAP_INPUTS_FILE).read_text(encoding="utf-8") == "inputs\n"
    assert (best / gym_env.BEST_LAP_PATH_FILE).read_text(encoding="utf-8").startswith("# x,y,z")
    assert len(exported) == 1 and exported[0].name != gym_env.BEST_LAP_INPUTS_FILE
    assert sorted(path.name for path in best.iterdir()) == sorted(
        (gym_env.BEST_LAP_RECORD_FILE, gym_env.BEST_LAP_INPUTS_FILE, gym_env.BEST_LAP_PATH_FILE)
    )  # nothing half-written is left


# --------------------------------------------------------------------------------------
# The furthest run: kept while no car has finished yet
# --------------------------------------------------------------------------------------


class SavingGym(StraightGym):
    """A StraightGym that can save a moment of its race and go back to it."""

    def snapshot(self) -> Any:
        return (self.tick, self.z, self.moving, self.finish_ms)

    def restore(self, saved: Any) -> None:
        self.tick, self.z, self.moving, self.finish_ms = saved

    def discard(self, saved: Any) -> None:
        del saved


FURTHEST_FILES = (
    gym_env.FURTHEST_RUN_RECORD_FILE,
    gym_env.FURTHEST_RUN_INPUTS_FILE,
    gym_env.FURTHEST_RUN_PATH_FILE,
)


def _exporting(car: Any) -> list[str]:
    """Make ``car`` export each race's inputs as a line naming the race; the names of the
    files it exported to are listed in the list returned."""

    exported: list[str] = []

    def export(path: Path) -> None:
        exported.append(Path(path).name)
        Path(path).write_text(f"inputs of race {car._episode}\n", encoding="utf-8")

    car.export_lap = export
    return exported


def _lap_car(config: Any, tmp_path: Path, gym: StraightGym, best: Path) -> Any:
    """A car on a track's fixed line, as a track made from a driven lap has: 1000 m straight
    ahead from the start, its checkpoint at 300 m."""

    pytest.importorskip("tickgym")
    stub = Centerline.from_csv(config.progress.centerline_path)
    z = np.arange(0.0, 1001.0, 10.0)
    points = np.column_stack((np.full_like(z, START[0]), np.full_like(z, START[1]), z))
    line = Centerline(points, (z >= 300.0).astype(np.int64), identity=stub.identity)
    client = SimpleNamespace(
        open_map=lambda path: SimpleNamespace(id=3, connect=lambda groups: gym, close=lambda: None)
    )
    car = gym_env.TickGymEnvironment(
        config,
        gym_env.TickGymSettings(map_path=tmp_path / "track.Map.Gbx", seed=5),
        centerline=line,
        client=client,
        best_lap_dir=best,
        log=lambda _message: None,
    )
    car.start()
    return car


def _furthest(best: Path) -> dict[str, Any]:
    return json.loads((best / gym_env.FURTHEST_RUN_RECORD_FILE).read_text(encoding="utf-8"))


def test_a_race_that_gets_further_than_the_cars_furthest_is_kept_with_its_inputs(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    best = tmp_path / "car"
    gym = SavingGym(wall_at=200.0)
    car = _lap_car(config, tmp_path, gym, best)
    exported = _exporting(car)
    last = _race(car)[-1]
    assert last.reason == "stuck"
    # Kept as the fastest lap is: the inputs and the path each written whole under a name
    # of their own first, and the record last, saying how far the race got and on what.
    record = _furthest(best)
    assert record["compare"] == gym_env.COMPARE_SHARE
    assert record["share"] == pytest.approx(0.2, abs=0.01)
    assert record["line_m"] == pytest.approx(200.0, abs=10.0)
    assert record["checkpoints"] == 0 and record["race_ms"] == last.frame.race_time_ms
    assert record["reason"] == "stuck" and record["ended_by"] == "stuck"
    assert record["line"] == {"kind": "the track's line", "length_m": 1000.0}
    assert record["inputs"] == gym_env.FURTHEST_RUN_INPUTS_FILE and record["seed"] == 5
    inputs = best / gym_env.FURTHEST_RUN_INPUTS_FILE
    assert inputs.read_text(encoding="utf-8") == "inputs of race 1\n"
    path = (best / gym_env.FURTHEST_RUN_PATH_FILE).read_text(encoding="utf-8").splitlines()
    assert path[0] == "# x,y,z" and float(path[-1].split(",")[2]) == pytest.approx(200, abs=3)
    assert len(exported) == 1 and exported[0] != gym_env.FURTHEST_RUN_INPUTS_FILE
    assert sorted(file.name for file in best.iterdir()) == sorted(FURTHEST_FILES)
    # A race that does not get as far is not kept, and nothing is written for it.
    gym.wall_at = 100.0
    assert _race(car)[-1].reason == "stuck"
    assert _furthest(best)["share"] == record["share"] and len(exported) == 1
    # One that gets further is, past the checkpoint.
    gym.wall_at = 450.0
    _race(car)
    further = _furthest(best)
    assert further["share"] == pytest.approx(0.45, abs=0.01) and further["checkpoints"] == 1
    assert inputs.read_text(encoding="utf-8") == "inputs of race 3\n"
    # A car started again on the same folder knows how far the run it kept got.
    again = _lap_car(config, tmp_path, gym, best)
    exported_again = _exporting(again)
    gym.wall_at = 300.0
    _race(again)
    assert exported_again == [] and _furthest(best) == further
    # Once the car has finished a lap, its fastest lap is what counts: a race further than
    # the furthest is no longer kept.
    gym.wall_at = None
    assert _race(car)[-1].reason == "finish"
    assert (best / gym_env.BEST_LAP_RECORD_FILE).is_file()
    gym.wall_at = 650.0
    assert _race(car)[-1].reason == "stuck"
    assert _furthest(best) == further and len(exported) == 3


def test_races_from_a_later_start_or_a_saved_point_are_never_kept_as_the_furthest(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    best = tmp_path / "car"
    gym = SavingGym(wall_at=200.0)
    car = _lap_car(config, tmp_path, gym, best)
    exported = _exporting(car)
    # A test lap from a start variant: its first ticks with the controls let go.
    car.reset()
    car.delay_start(3)
    assert _drive_on(car)[-1].reason == "stuck"
    assert exported == [] and not best.exists()
    # A race from the real start, saved on the way: kept.
    car.reset()
    steps = [car.step(GAS) for _ in range(5)]
    point = car.save_point(steps[-1])
    assert _drive_on(car)[-1].reason == "stuck"
    assert _furthest(best)["share"] == pytest.approx(0.2, abs=0.01) and len(exported) == 1
    # Practice from the saved point gets further, but was not driven from the start.
    gym.wall_at = 500.0
    car.restore_point(point)
    assert _drive_on(car)[-1].reason == "stuck"
    assert _furthest(best)["share"] == pytest.approx(0.2, abs=0.01) and len(exported) == 1
    car.discard_point(point)
    # The same distance from the real start is kept.
    _race(car)
    assert _furthest(best)["share"] == pytest.approx(0.5, abs=0.01) and len(exported) == 2


def test_on_a_no_lap_map_the_furthest_run_is_weighed_by_checkpoints_then_metres(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    best = tmp_path / "car"
    car = _car(config, tmp_path, StraightGym(), best_lap_dir=best)
    _exporting(car)
    kept = []
    for _ in range(3):
        _race(car)
        kept.append(_furthest(best))
    # Each race is measured on the trail the race before it left, and got further: the
    # second past the checkpoint, the third as far in checkpoints but more metres along.
    assert [record["compare"] for record in kept] == [gym_env.COMPARE_CHECKPOINTS] * 3
    assert [record["checkpoints"] for record in kept] == [0, 1, 1]
    assert [record["line"]["trail_version"] for record in kept] == [0, 1, 2]
    assert {record["line"]["kind"] for record in kept} == {"the trail"}
    assert kept[2]["line_m"] > kept[1]["line_m"] + 150
    assert kept[0]["ended_by"] == "its time past the trail's end"
    # The fourth reaches the finish: kept as the fastest lap, and the furthest stays.
    assert _race(car)[-1].reason == "finish"
    assert (best / gym_env.BEST_LAP_RECORD_FILE).is_file() and _furthest(best) == kept[2]


def test_with_the_ways_on_a_checkpoint_moves_the_trail_and_the_ways_begin_anew(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    gym = StraightGym(finish_at=1e9)  # its checkpoint is at 300 m
    car = _car(config, tmp_path, gym, ways=True, way_share=1.0, pointer_share=0.0)
    folder = car.trail_dir
    _race(car)  # on the stub: leaves ways up to 216 m
    # The next race drives to the patch at 180 m, and from its end on through the
    # checkpoint: the trail now leads to the checkpoint and ends a second after it.
    car._take_up_ways()
    assert "0_1_15" in car._way_names
    car._way_names, car._way_weights = ["0_1_15"], np.ones(1)
    _race(car)
    assert car._way == "0_1_15"
    state = trail.read_state(folder)
    assert state is not None
    assert state.key.checkpoints == 1 and state.version == 1 and car.adopted == 1
    assert state.key.tail_m == pytest.approx(SPEED_MPS * trail.TRAIL_TAIL_S, abs=5.0)
    assert state.length_m == pytest.approx(300.0 + SPEED_MPS, abs=6.0)
    # The ways of before are gone; the ground that race reached past the checkpoint is
    # the first of the new ones.
    ways = trail.read_ways(folder)
    assert ways is not None and ways.level == 1 and len(ways.cells) >= 3
    assert all(trail.cell_from(name)[2] >= 25 for name in ways.cells)
    car.reset()
    assert car._way in ways.cells and len(car._gates) == 1
    assert car._gates[0] == pytest.approx(300.0, abs=4.5)
    _drive_on(car)
    # A car that drives past the checkpoint its line took, without taking it, has its
    # race ended there as a failure, and nothing it reached counts.
    held = trail.read_ways(folder)
    assert held is not None
    gym.checkpoint_at = 1e9
    steps = _race(car)
    last = steps[-1]
    assert last.terminated and last.reason == "stuck" and last.info["missed_checkpoint"]
    assert last.reward_components["stuck"] < 0
    # (so far past it, or half a second past the end of a line that ends sooner)
    assert 300.0 + 15.0 < last.frame.position[2] < 300.0 + trail.MISSED_M + 25.0
    assert trail.read_state(folder) == state
    assert trail.read_ways(folder) == held
    # The races of the designs before the fourth have the rule too.
    old = _car(config, tmp_path, gym, name="car-2")
    assert _race(old)[-1].info["missed_checkpoint"]


def test_with_the_ways_on_only_races_with_the_pointer_are_paid_for_coming_nearer(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)

    # The checkpoint of the map lies 60 m to the side of this straight road, 120 m on.
    def gym() -> LeapGym:
        return LeapGym(plate_x=60.0, plate_z=120.0, checkpoint_at=1e9, finish_at=1e9)

    shown = _car(config, tmp_path, gym(), ways=True, way_share=0.0, pointer_share=1.0)
    shown.reset()
    assert shown._pointing
    assert shown.pipeline.centerline.total_length_m > shown._trail_length_m + 50.0
    assert any(step.info.get("nearer_m", 0.0) > 0.0 for step in _drive_on(shown))
    plain = _car(
        config, tmp_path, gym(), name="car-2", ways=True, way_share=0.0, pointer_share=0.0
    )
    plain.reset()
    assert not plain._pointing
    assert plain.pipeline.centerline.total_length_m == plain._trail_length_m
    steps = _drive_on(plain)
    assert not any("nearer_m" in step.info for step in steps)
    assert any("frontier_m" in step.info for step in steps)
    with pytest.raises(ValueError):
        _car(config, tmp_path, gym(), name="car-3", ways=True, way_share=1.5)
