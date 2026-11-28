from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import trail
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.tracks import TrackError, read_track

UID = "TrailTestMapUid0000000000000"
PERIOD_S = 0.05


def _drive(
    positions: np.ndarray,
    *,
    speeds: np.ndarray | float = 40.0,
    checkpoints: np.ndarray | None = None,
    finish_ms: int | None = None,
) -> trail.Drive:
    count = len(positions)
    return trail.Drive(
        positions=np.asarray(positions, dtype=np.float64),
        checkpoints=(
            np.zeros(count, dtype=np.int64) if checkpoints is None else np.asarray(checkpoints)
        ),
        speeds=np.full(count, float(speeds)) if np.isscalar(speeds) else np.asarray(speeds),
        period_s=PERIOD_S,
        finish_ms=finish_ms,
    )


def _straight(metres: float, step_m: float = 2.0) -> np.ndarray:
    z = np.arange(0.0, metres + 1e-9, step_m)
    return np.column_stack((np.zeros_like(z), np.full_like(z, 10.0), z))


def _new_track(tmp_path: Path, track_id: str = "x-test") -> Path:
    map_file = tmp_path / "some.Map.Gbx"
    map_file.write_bytes(b"map")
    trail.add_explore_track(
        tracks_root=tmp_path / "tracks",
        project_root=tmp_path,
        map_path=map_file,
        map_uid=UID,
        map_sha256="ab" * 32,
        start=(0.0, 10.0, 0.0),
        forward=(0.0, 0.0, 2.0),
        track_id=track_id,
    )
    return tmp_path / "tracks" / track_id


def test_what_beats_what() -> None:
    stub = trail.TrailKey()
    a_bit = trail.TrailKey(False, 0, 60.0)
    further = trail.TrailKey(False, 0, 75.0)
    gate = trail.TrailKey(False, 1, 0.0)
    lap = trail.TrailKey(True, 3, 0.0, 20_000)
    assert a_bit.beats(stub) and not stub.beats(a_bit)
    assert further.beats(a_bit)
    # A few metres more are not worth moving the line under every car.
    assert not trail.TrailKey(False, 0, 65.0).beats(a_bit)
    # The map's word (a checkpoint) outranks any length of road.
    assert gate.beats(further) and not further.beats(gate)
    assert lap.beats(gate) and not gate.beats(lap)
    assert trail.TrailKey(True, 3, 0.0, 19_700).beats(lap)
    assert not trail.TrailKey(True, 3, 0.0, 19_900).beats(lap)  # under 1 % faster
    assert not lap.beats(lap)
    with pytest.raises(ValueError):
        trail.TrailKey(True, 3, 0.0, None)


def test_a_worth_round_trips() -> None:
    for key in (trail.TrailKey(), trail.TrailKey(False, 2, 143.25), trail.TrailKey(True, 3, 0, 1)):
        assert trail.TrailKey.from_json(json.loads(json.dumps(key.to_json()))) == key
    assert "2 checkpoints" in trail.TrailKey(False, 2, 143.0).describe()
    assert "18.500 s" in trail.TrailKey(True, 3, 0.0, 18_500).describe()


def test_an_explore_track_starts_as_a_stub_ahead_of_the_start(tmp_path: Path) -> None:
    folder = _new_track(tmp_path)
    line = Centerline.from_csv(folder / "centerline.csv")
    assert line.total_length_m == pytest.approx(trail.SEED_LENGTH_M)
    assert line.points[0].tolist() == [0.0, 10.0, 0.0]
    assert line.points[-1].tolist() == pytest.approx([0.0, 10.0, trail.SEED_LENGTH_M])
    assert line.identity is not None and line.identity.map_uid == UID
    state = trail.read_state(folder)
    assert state is not None and state.version == 0 and state.key == trail.TrailKey()
    track = read_track(tmp_path / "tracks", "x-test")
    assert trail.is_explore(track) and not trail.is_explore(None)
    assert track.fall_below_m == trail.EXPLORE_FALL_BELOW_M
    assert dict(track.reward)["checkpoint"] > 0 and dict(track.reward)["finish"] > 0
    with pytest.raises(TrackError):
        _new_track(tmp_path)  # never replaced


def test_ground_is_new_until_the_car_comes_back_onto_its_own_path() -> None:
    # A circle of 30 m radius at 20 m/s: one lap takes 9.4 s.
    radius, speed = 30.0, 20.0
    angles = np.arange(0, 400) * speed * PERIOD_S / radius
    circle = np.column_stack(
        (radius * np.cos(angles), np.full_like(angles, 10.0), radius * np.sin(angles))
    )
    speeds = np.full(len(circle), speed)
    lap_steps = round(2 * math.pi * radius / speed / PERIOD_S)
    assert trail.new_ground(circle, speeds, 5, period_s=PERIOD_S)
    assert trail.new_ground(circle, speeds, lap_steps - 40, period_s=PERIOD_S)
    assert not trail.new_ground(circle, speeds, lap_steps + 5, period_s=PERIOD_S)
    # Standing at the start is not driving through it: a car that waits and then goes
    # is on new ground from its first metre.
    waited = np.concatenate((np.repeat(circle[:1], 120, axis=0), circle[:60]))
    waited_speeds = np.concatenate((np.zeros(120), np.full(60, speed)))
    assert trail.new_ground(waited, waited_speeds, 125, period_s=PERIOD_S)
    # A hairpin whose lanes are 20 m apart is new ground all the way.
    out = _straight(200.0)
    back = out[::-1] + np.array([20.0, 0.0, 0.0])
    hairpin = np.concatenate((out, back))
    hairpin_speeds = np.full(len(hairpin), 40.0)
    assert all(
        trail.new_ground(hairpin, hairpin_speeds, index, period_s=PERIOD_S)
        for index in range(len(hairpin))
    )


def test_an_unfinished_race_makes_a_line_that_stops_before_its_end() -> None:
    # 300 m at 40 m/s, then a wall: the car stands for two seconds.
    path = np.concatenate((_straight(300.0), np.repeat(_straight(300.0)[-1:], 40, axis=0)))
    speeds = np.concatenate((np.full(151, 40.0), np.zeros(40)))
    candidate = trail.build_candidate(_drive(path, speeds=speeds))
    assert candidate is not None
    assert candidate.key == trail.TrailKey(False, 0, pytest.approx(260.0, abs=1.0))
    assert candidate.points[-1][2] == pytest.approx(260.0, abs=1.0)  # one second short
    assert (candidate.labels == 0).all()
    # The tail is measured from the last checkpoint the race took.
    gates = (path[:, 2] >= 100.0).astype(np.int64)
    with_gate = trail.build_candidate(_drive(path, speeds=speeds, checkpoints=gates))
    assert with_gate is not None
    assert with_gate.key.checkpoints == 1
    assert with_gate.key.tail_m == pytest.approx(160.0, abs=5.0)
    assert with_gate.labels[0] == 0 and with_gate.labels[-1] == 1


def test_a_race_that_went_nowhere_makes_no_line() -> None:
    assert trail.build_candidate(_drive(_straight(300.0), speeds=3.0)) is None  # never got going
    assert trail.build_candidate(_drive(_straight(40.0))) is None  # too short once trimmed
    assert trail.build_candidate(_drive(_straight(0.0))) is None


def test_a_tail_ends_where_the_car_comes_back_onto_its_own_path() -> None:
    radius, speed = 30.0, 20.0
    angles = np.arange(0, 600) * speed * PERIOD_S / radius  # more than three laps
    circle = np.column_stack(
        (radius * np.cos(angles), np.full_like(angles, 10.0), radius * np.sin(angles))
    )
    candidate = trail.build_candidate(_drive(circle, speeds=speed))
    assert candidate is not None
    # Under one lap of the circle, however long the car went round.
    assert candidate.key.tail_m < 2 * math.pi * radius
    assert candidate.key.tail_m > 0.7 * 2 * math.pi * radius


def test_a_finished_race_makes_a_whole_line_with_a_run_out() -> None:
    path = _straight(400.0)
    gates = (path[:, 2] >= 150.0).astype(np.int64) + (path[:, 2] >= 300.0)
    candidate = trail.build_candidate(_drive(path, checkpoints=gates, finish_ms=10_040))
    assert candidate is not None
    assert candidate.key == trail.TrailKey(True, 2, 0.0, 10_040)
    assert candidate.points[-1][2] > 400.0  # runs on past the finish
    assert candidate.labels[-1] == 2


def test_adopting_replaces_the_line_only_for_something_better(tmp_path: Path) -> None:
    folder = _new_track(tmp_path)
    first = trail.build_candidate(_drive(_straight(200.0)))
    assert first is not None
    state = trail.adopt(folder, first, map_uid=UID, map_sha256="ab" * 32, by="car-1")
    assert state is not None and state.version == 1 and state.by == "car-1"
    assert trail.read_state(folder) == state
    line = Centerline.from_csv(folder / "centerline.csv")
    assert line.total_length_m == pytest.approx(first.key.tail_m, abs=0.5)
    assert line.identity is not None and line.identity.map_uid == UID
    # The same again is not better, and neither is a little more.
    assert trail.adopt(folder, first, map_uid=UID, map_sha256="ab" * 32, by="car-2") is None
    little = trail.build_candidate(_drive(_straight(206.0)))
    assert little is not None
    assert trail.adopt(folder, little, map_uid=UID, map_sha256="ab" * 32, by="car-2") is None
    assert trail.read_state(folder) == state
    more = trail.build_candidate(_drive(_straight(400.0)))
    assert more is not None
    second = trail.adopt(folder, more, map_uid=UID, map_sha256="ab" * 32, by="car-2")
    assert second is not None and second.version == 2
    log = (folder / trail.TRAIL_LOG_FILE).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["version"] for line in log] == [1, 2]
    assert not (folder / trail.TRAIL_LOCK_FILE).exists()
    assert not list(folder.glob("*.tmp"))


def test_the_trail_changes_its_stamp_when_it_changes(tmp_path: Path) -> None:
    folder = _new_track(tmp_path)
    before = trail.stamp(folder)
    assert before is not None and trail.stamp(tmp_path / "nowhere") is None
    time.sleep(0.02)
    candidate = trail.build_candidate(_drive(_straight(200.0)))
    assert candidate is not None
    assert trail.adopt(folder, candidate, map_uid=UID, map_sha256="ab" * 32, by="car") is not None
    assert trail.stamp(folder) != before


def test_one_adopter_at_a_time_and_a_dead_ones_lock_is_broken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _new_track(tmp_path)
    candidate = trail.build_candidate(_drive(_straight(200.0)))
    assert candidate is not None
    lock = folder / trail.TRAIL_LOCK_FILE
    lock.write_text("", encoding="utf-8")
    real = trail._Lock

    def quick(path: Path) -> trail._Lock:
        return real(path, wait_s=0.1)

    monkeypatch.setattr(trail, "_Lock", quick)
    # Another car is adopting right now: this race is not weighed, and nothing changes.
    assert trail.adopt(folder, candidate, map_uid=UID, map_sha256="ab" * 32, by="car") is None
    state = trail.read_state(folder)
    assert state is not None and state.version == 0
    # A lock left behind by a car that died is no lock.
    old = time.time() - 60
    os.utime(lock, (old, old))
    adopted = trail.adopt(folder, candidate, map_uid=UID, map_sha256="ab" * 32, by="car")
    assert adopted is not None and adopted.version == 1
    assert not lock.exists()


# --------------------------------------------------------------------------------------
# The second design: toward the map's own checkpoints, and only over ground
# --------------------------------------------------------------------------------------


def _targets(*checkpoints: tuple[float, float, float], finish: Any = None) -> trail.Targets:
    def plate(centre: Any) -> tuple[np.ndarray, np.ndarray]:
        middle = np.asarray(centre, dtype=np.float64)
        half = np.array([8.0, 4.0, 0.1])
        return (middle - half)[None, :], (middle + half)[None, :]

    return trail.Targets(
        tuple(plate(centre) for centre in checkpoints),
        None if finish is None else plate(finish),
    )


def test_the_compass_points_at_the_nearest_checkpoint_not_yet_taken() -> None:
    targets = _targets((0.0, 10.0, 100.0), (0.0, 10.0, 300.0), finish=(0.0, 10.0, 500.0))
    compass = trail.Compass(targets)
    assert compass.look((0.0, 10.0, 0.0), 0) == pytest.approx(99.9)
    assert compass.look((30.0, 10.0, 100.0), 0) == pytest.approx(22.0)  # beside its plate
    # The count rose at the first plate: the second is the target now.
    assert compass.look((0.0, 10.0, 100.0), 1) == pytest.approx(199.9)
    # Both taken: the finish.
    assert compass.look((0.0, 10.0, 300.0), 2) == pytest.approx(199.9)
    # Their order is the race's own business: the second one first, then the first.
    compass.reset()
    assert compass.look((0.0, 10.0, 290.0), 0) == pytest.approx(9.9)
    assert compass.look((0.0, 10.0, 300.0), 1) == pytest.approx(199.9)
    assert compass.taken == [False, True]
    # A map with a finish only.
    assert trail.Compass(_targets(finish=(0.0, 10.0, 50.0))).look((0.0, 10.0, 0.0), 0) == (
        pytest.approx(49.9)
    )
    assert math.isinf(trail.Compass(_targets((0.0, 10.0, 5.0))).look((0.0, 10.0, 5.0), 1))


def test_nearer_beats_further_and_longer_alone_does_not() -> None:
    near = trail.TrailKey(False, 0, 80.0, None, 40.0)
    assert trail.TrailKey(False, 0, 60.0, None, 30.0).beats(near)  # shorter, 10 m nearer
    assert not trail.TrailKey(False, 0, 500.0, None, 35.0).beats(near)  # only 5 m nearer
    assert not trail.TrailKey(False, 0, 500.0, None, 90.0).beats(near)  # long, the wrong way
    assert trail.TrailKey(False, 1, 0.0, None, 250.0).beats(near)  # a checkpoint beats a gap
    # The stub knows no gap: the first trail is taken by the road driven.
    assert trail.TrailKey(False, 0, 12.0, None, 95.0).beats(trail.TrailKey())
    assert not trail.TrailKey(False, 0, 5.0, None, 95.0).beats(trail.TrailKey())
    assert trail.TrailKey.from_json(near.to_json()) == near
    assert "40 m from the next" in near.describe()
    assert trail.TrailKey.from_json(trail.TrailKey(False, 2, 9.0).to_json()).gap_m == math.inf


def test_a_trail_ends_where_the_car_was_nearest_to_its_next_checkpoint() -> None:
    # The car drives past a checkpoint that lies off to its side, and on for 200 m.
    positions = _straight(300.0)
    compass = trail.Compass(_targets((30.0, 10.0, 100.0)))
    gaps = np.array([compass.look(point, 0) for point in positions])
    candidate = trail.build_candidate(dataclasses.replace(_drive(positions), gaps=gaps))
    assert candidate is not None
    assert candidate.key.gap_m == pytest.approx(22.0, abs=0.5)
    assert candidate.key.tail_m == pytest.approx(100.0, abs=4.0)
    assert candidate.points[-1][2] == pytest.approx(100.0, abs=4.0)
    # A car that only ever drove away from it makes no line at all.
    away = np.array([compass.look(point, 0) for point in positions[50:]])
    assert trail.build_candidate(dataclasses.replace(_drive(positions[50:]), gaps=away)) is None


def test_a_fall_is_not_road() -> None:
    # 200 m of road, then no wheel on the ground: the car falls, faster and faster.
    road = _straight(200.0)
    drop = 0.5 * np.arange(1, 61) ** 2
    fall = np.column_stack((np.zeros(60), 10.0 - drop, np.full(60, 202.0)))
    positions = np.vstack((road, fall))
    grounded = np.concatenate((np.ones(len(road), dtype=bool), np.zeros(60, dtype=bool)))
    drive = dataclasses.replace(_drive(positions), grounded=grounded)
    candidate = trail.build_candidate(drive)
    assert candidate is not None
    assert candidate.points[:, 1].min() == pytest.approx(10.0)  # nothing of the fall
    assert candidate.key.tail_m == pytest.approx(200.0 - 40.0, abs=4.0)  # a second early
    # Taken for road, the fall would be most of the line (the first design's mistake).
    blind = trail.build_candidate(_drive(positions))
    assert blind is not None and blind.key.tail_m > 900.0


def test_a_line_does_not_end_in_the_air() -> None:
    # A leap of 60 m that lands, and the car stops soon after: a second before it last
    # went well it was in the air, so the line ends where it left the ground.
    positions = _straight(190.0)
    grounded = np.ones(len(positions), dtype=bool)
    grounded[51:80] = False  # z from 102 m to 158 m
    drive = dataclasses.replace(_drive(positions), grounded=grounded)
    candidate = trail.build_candidate(drive)
    assert candidate is not None
    assert candidate.key.tail_m == pytest.approx(100.0, abs=4.0)


def test_a_trail_that_stands_still_gets_longer_races() -> None:
    assert trail.frontier_seconds(0.0) == trail.FRONTIER_S
    assert trail.frontier_seconds(29.0) == trail.FRONTIER_S
    assert trail.frontier_seconds(65.0) == trail.FRONTIER_S + 2 * trail.FRONTIER_MORE_S
    assert trail.frontier_seconds(1e6) == trail.FRONTIER_MAX_S


# --------------------------------------------------------------------------------------
# The pointer past a trail's end (third design)
# --------------------------------------------------------------------------------------


def test_a_pointer_runs_straight_from_the_trails_end_into_its_next_target() -> None:
    targets = _targets((0.0, 10.0, 100.0), (60.0, 30.0, 300.0), finish=(0.0, 10.0, 500.0))
    points = _straight(40.0, step_m=4.0)
    labels = np.zeros(len(points), dtype=np.int64)
    pointer = trail.pointer_toward(points, labels, targets)
    assert pointer is not None
    # Straight on from the trail's end (not that point again), no step longer than a
    # line's, to a little inside the first plate.
    assert pointer[0] == pytest.approx((0.0, 10.0, 44.0))
    steps = np.linalg.norm(np.diff(np.vstack((points[-1:], pointer)), axis=0), axis=1)
    assert steps.min() > 0.4 and steps.max() <= trail.LINE_SPACING_M + 1e-9
    assert pointer[-1] == pytest.approx((0.0, 10.0, 99.9 + trail.POINTER_INTO_M), abs=0.2)
    Centerline(np.vstack((points, pointer)), np.zeros(len(points) + len(pointer), dtype=np.int64))
    # A trail that has taken the first plate points at the second, up and to the side.
    points = _straight(120.0, step_m=4.0)
    labels = (points[:, 2] >= 100.0).astype(np.int64)
    pointer = trail.pointer_toward(points, labels, targets)
    assert pointer is not None
    heading = pointer[-1] - points[-1]
    assert heading[0] > 30.0 and heading[1] > 10.0 and heading[2] > 150.0
    # It aims inside the plate (16 m wide, 8 m high), not at its nearest corner.
    inside = np.array([58.0, 29.2, 299.98])
    assert np.linalg.norm(heading) == pytest.approx(
        np.linalg.norm(inside - points[-1]) + trail.POINTER_INTO_M, abs=0.1
    )
    assert np.cross(heading, inside - points[-1]) == pytest.approx(np.zeros(3), abs=1e-6)
    # With every checkpoint taken: at the finish.
    targets = _targets((0.0, 10.0, 100.0), finish=(0.0, 10.0, 500.0))
    pointer = trail.pointer_toward(points, labels, targets)
    assert pointer is not None and pointer[-1][2] == pytest.approx(499.9 + 8.0, abs=0.2)
    # A trail that ends at its target has none, and neither has a map with nothing left.
    short = _straight(99.0, step_m=3.0)
    assert trail.pointer_toward(short, np.zeros(len(short), np.int64), targets) is None
    assert trail.pointer_toward(points, labels, _targets((0.0, 10.0, 100.0))) is None


def test_every_adopted_line_is_kept_for_the_record(tmp_path: Path) -> None:
    folder = _new_track(tmp_path)
    for metres in (200.0, 400.0):
        candidate = trail.build_candidate(_drive(_straight(metres)))
        assert candidate is not None
        assert trail.adopt(folder, candidate, map_uid=UID, map_sha256="ab" * 32, by="car-1")
    kept = sorted(path.name for path in (folder / trail.LINES_FOLDER).iterdir())
    assert kept == ["v001.csv", "v002.csv"]
    first = Centerline.from_csv(folder / trail.LINES_FOLDER / "v001.csv")
    assert first.total_length_m < Centerline.from_csv(folder / "centerline.csv").total_length_m


# --------------------------------------------------------------------------------------
# The ways beyond the trail (the fourth design)
# --------------------------------------------------------------------------------------


def test_a_patch_of_ground_has_a_name() -> None:
    assert trail.cell_of((0.0, 10.0, 0.0)) == (0, 1, 0)
    assert trail.cell_of((-0.1, 5.9, 23.9)) == (-1, 0, 1)
    assert trail.cell_from(trail.cell_name((-3, 12, 80))) == (-3, 12, 80)


def test_with_the_ways_on_only_a_checkpoint_or_a_finish_replaces_the_trail() -> None:
    near = trail.TrailKey(False, 1, 50.0, None, 20.0)
    far = trail.TrailKey(False, 1, 10.0, None, 200.0)
    lap = trail.TrailKey(True, 3, 0.0, 20_000)
    assert near.beats(far) and not near.beats(far, by_gap=False)
    assert trail.TrailKey(False, 2, 0.0).beats(near, by_gap=False)
    assert lap.beats(near, by_gap=False)
    assert trail.level_of(near) == 1 and trail.level_of(lap) == -1


def test_with_the_ways_on_a_trail_ends_a_moment_after_its_last_checkpoint() -> None:
    positions = _straight(300.0)
    checkpoints = (positions[:, 2] >= 100.0).astype(np.int64)
    candidate = trail.build_candidate(_drive(positions, checkpoints=checkpoints), tail_s=1.0)
    assert candidate is not None and candidate.key.checkpoints == 1
    # One second at 40 m/s past the checkpoint at 100 m, not the 260 m the car drove well.
    assert candidate.points[-1, 2] == pytest.approx(140.0, abs=0.5)
    assert candidate.key.tail_m == pytest.approx(40.0, abs=4.5)


def test_a_race_adds_ways_to_the_ground_it_reached_and_a_clearly_quicker_one_replaces_them(
    tmp_path: Path,
) -> None:
    folder = _new_track(tmp_path)
    assert trail.read_ways(folder) == trail.Ways(0, {})
    before = trail.ways_stamp(folder)
    # 200 m straight on, 2 m a decision. The last second before the end is left out, as
    # on a trail, so the ground counts up to 160 m: patches 2 to 13 of 12 m each (the
    # first two are too near the start for a line).
    found = trail.find_ways(_drive(_straight(200.0)), {})
    assert found is not None
    line, cells = found
    assert sorted(cells, key=lambda name: trail.cell_from(name)[2]) == [
        f"0_1_{patch}" for patch in range(2, 14)
    ]
    for name, (keep, steps) in cells.items():
        patch = trail.cell_from(name)[2]
        assert line[keep - 1, 2] == pytest.approx(12.0 * patch, abs=0.5)  # the way ends there
        assert steps == 6 * patch
        Centerline(line[:keep, :3], line[:keep, 3].astype(np.int64))
    assert trail.file_ways(folder, level=0, line=line, found=cells, by="car-1", tag="car-1-1") == 12
    ways = trail.read_ways(folder)
    assert ways is not None and ways.level == 0 and len(ways.cells) == 12
    assert trail.ways_stamp(folder) != before
    file, keep, steps = ways.cells["0_1_5"]
    assert (file, steps) == ("L0/car-1-1.npy", 30)
    assert trail.load_way(folder, file)[keep - 1, 2] == pytest.approx(60.0, abs=0.5)
    # The same race again adds nothing, and one a little quicker replaces nothing.
    assert trail.find_ways(_drive(_straight(200.0)), ways.cells) is None
    little = trail.find_ways(_drive(_straight(198.0, step_m=2.25), speeds=45.0), ways.cells)
    assert little is None or not set(little[1]) & set(ways.cells)
    # One that gets there in four fifths of the decisions or fewer replaces what it reached
    # (and adds the patch its longer strides made a line to).
    quick = trail.find_ways(_drive(_straight(201.0, step_m=3.0), speeds=60.0), ways.cells)
    assert quick is not None
    line, cells = quick
    assert set(cells) == {f"0_1_{patch}" for patch in range(1, 12)}
    assert trail.file_ways(folder, level=0, line=line, found=cells, by="car-2", tag="car-2-1") == 11
    ways = trail.read_ways(folder)
    assert ways is not None and len(ways.cells) == 13
    assert ways.cells["0_1_5"][0] == "L0/car-2-1.npy" and ways.cells["0_1_5"][2] == 20
    assert ways.cells["0_1_13"][0] == "L0/car-1-1.npy"
    log = [json.loads(row) for row in (folder / trail.WAYS_LOG_FILE).read_text().splitlines()]
    assert [(row["new"], row["quicker"], row["cells"]) for row in log] == [(12, 0, 12), (1, 10, 13)]
    # Ways of another level than the trail's are not taken.
    assert trail.file_ways(folder, level=1, line=line, found=cells, by="car-2", tag="x") == 0
    # A finished race adds none.
    assert trail.find_ways(_drive(_straight(200.0), finish_ms=20_000), {}) is None


def test_a_new_trail_starts_the_ways_anew(tmp_path: Path) -> None:
    folder = _new_track(tmp_path)
    found = trail.find_ways(_drive(_straight(200.0)), {})
    assert found is not None
    line, cells = found
    assert trail.file_ways(folder, level=0, line=line, found=cells, by="car-1", tag="a") == 12
    positions = _straight(300.0)
    checkpoints = (positions[:, 2] >= 100.0).astype(np.int64)
    drive = _drive(positions, checkpoints=checkpoints)
    candidate = trail.build_candidate(drive, tail_s=1.0)
    assert candidate is not None
    state = trail.adopt(
        folder, candidate, map_uid=UID, map_sha256="ab" * 32, by="car-2", ways=True
    )
    assert state is not None and state.version == 1 and state.key.checkpoints == 1
    assert trail.read_ways(folder) == trail.Ways(1, {})
    # The ground that race reached beyond its checkpoint is the first of the new ways.
    found = trail.find_ways(drive, {})
    assert found is not None
    line, cells = found
    assert len(cells) >= 10 and all(trail.cell_from(name)[2] >= 8 for name in cells)
    assert all(line[keep - 1, 3] == 1.0 for keep, _steps in cells.values())
    assert trail.file_ways(folder, level=0, line=line, found=cells, by="car-2", tag="b") == 0
    filed = trail.file_ways(folder, level=1, line=line, found=cells, by="car-2", tag="b")
    assert filed == len(cells)
    # With the same checkpoint no race replaces that trail, however near it got.
    again = trail.build_candidate(drive, tail_s=3.0)
    assert again is not None
    assert (
        trail.adopt(folder, again, map_uid=UID, map_sha256="ab" * 32, by="car-3", ways=True)
        is None
    )
    after = trail.read_ways(folder)
    assert after is not None and len(after.cells) == len(cells)


def test_a_patch_with_unknown_ground_around_it_is_driven_to_more_often() -> None:
    way = ("L0/a.npy", 9, 40)
    road = {trail.cell_name((0, 1, z)): way for z in range(5)}
    weights = dict(zip(*trail.way_weights(road), strict=True))
    assert weights["0_1_0"] == 8.0 and weights["0_1_2"] == 7.0  # the end of a road, its middle
    square = {trail.cell_name((x, 1, z)): way for x in range(3) for z in range(3)}
    weights = dict(zip(*trail.way_weights(square), strict=True))
    assert weights["1_1_1"] == 1.0 and weights["0_1_0"] == 6.0  # its middle, a corner
    # A patch above or below another is known ground beside it, not a hole.
    bridge = dict(road) | {trail.cell_name((1, 4, z)): way for z in range(5)}
    weights = dict(zip(*trail.way_weights(bridge), strict=True))
    assert weights["0_1_2"] == 4.0
    names, none = trail.way_weights({})
    assert names == [] and len(none) == 0
