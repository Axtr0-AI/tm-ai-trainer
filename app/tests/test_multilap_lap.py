"""Setting up a multi-lap map from one lap (the owner, 2026-12-03, on the ten-lap map
G - Sanded Scree: "i dont really want to drive the entire thing"): the recording ends a little
into lap 2, once the car is back on lap 1's road, and the line repeats that loop for every
lap with checkpoint numbers that go on from lap to lap, the lap line counting as one. No
simulator: a made-up circuit (a circle of 150 m, the lap line where it crosses z = 0, three
checkpoints, and a start block on a side road that joins the circle)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import track_builder
from tmrl_speedrun.config import load_config
from tmrl_speedrun.lap_recorder import (
    REJOIN_GIVE_UP_MS,
    CheckpointBoxes,
    FinishZone,
    LapRecorder,
)
from tmrl_speedrun.protocol import map_uid_fingerprint
from tmrl_speedrun.tracks import TrackError

ROOT = Path(__file__).resolve().parents[1]
UID = "LoopUid_10laps"
FINGERPRINT = map_uid_fingerprint(UID)
RADIUS = 150.0
MERGE = 0.5  # where the start's side road joins the circle (radians)
CHECK_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"


def on_circle(angle: float) -> tuple[float, float, float]:
    return (RADIUS * math.cos(angle), 5.0, RADIUS * math.sin(angle))


def circle(start: float, end: float) -> list[tuple[float, float, float]]:
    """Counter-clockwise along the circle, a point every metre."""

    steps = max(1, round((end - start) * RADIUS))
    return [on_circle(start + (end - start) * n / steps) for n in range(1, steps + 1)]


def side_road() -> list[tuple[float, float, float]]:
    """From the start block at (200, 5, 60) straight onto the circle at ``MERGE``."""

    a, b = np.array([200.0, 5.0, 60.0]), np.array(on_circle(MERGE))
    steps = round(float(np.linalg.norm(b - a)))
    return [tuple((a + (b - a) * n / steps).tolist()) for n in range(steps)]


def lap_line(laps: int) -> FinishZone:
    """The lap line: a wall 20 m wide and 6 m high across the road where the circle crosses
    z = 0 (x = 150); the race ends at its ``laps``-th crossing."""

    vertices = np.array([[140, 0, 0], [160, 0, 0], [160, 6, 0], [140, 6, 0]], dtype=np.float64)
    return FinishZone(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64), crossings=laps)


def checkpoint_boxes() -> list[CheckpointBoxes]:
    """Three checkpoints, a quarter, a half and three quarters round the circle."""

    boxes = []
    for angle in (math.pi / 2, math.pi, 3 * math.pi / 2):
        x, _, z = on_circle(angle)
        boxes.append(
            CheckpointBoxes(
                np.array([[x - 12.0, 0.0, z - 12.0]]), np.array([[x + 12.0, 10.0, z + 12.0]])
            )
        )
    return boxes


def frame(time_ms: int, position: tuple[float, float, float], **changes: Any) -> Any:
    values: dict[str, Any] = {
        "valid": True,
        "map_uid_fingerprint": FINGERPRINT,
        "race_time_ms": time_ms,
        "session_id": 5,
        "start_time_ms": 1000,
        "respawns": 0,
        "position": position,
        "finished": False,
        "end_time_ms": -1,
    }
    return SimpleNamespace(**{**values, **changes})


def drive(recorder: LapRecorder, points: list[tuple[float, float, float]]) -> Any:
    """One frame per point, 10 m/s; returns the lap when the recorder gives one."""

    for index, point in enumerate(points):
        lap = recorder.add(frame(100 * index, point))
        if lap is not None:
            return lap
    return None


def off_the_line_lap() -> list[tuple[float, float, float]]:
    """Lap 1 from the start block on the side road, round to the lap line, then lap 2."""

    return side_road() + circle(MERGE, 2 * math.pi) + circle(0.0, 2 * math.pi)


# ------------------------------------------------------------------------------ recording


def test_a_multi_lap_recording_ends_back_on_lap_ones_road() -> None:
    recorder = LapRecorder(FINGERPRINT, lap_line(3))
    assert recorder.race_laps == 3
    points = off_the_line_lap()
    lap = drive(recorder, points)
    assert lap is not None and lap.race_laps == 3 and recorder.status == "lap recorded"
    # Lap 1 ends at the lap line ...
    assert lap.positions[lap.lap_end][0] == pytest.approx(150.0, abs=0.1)
    assert abs(lap.positions[lap.lap_end][2]) < 3.0
    assert lap.time_ms == 100 * lap.lap_end  # timed at the line, not where recording ended
    # ... and the recording went on into lap 2 until the car met lap 1's road where the side
    # road joins the circle, which is where the loop joins lap 1.
    joined = lap.positions[lap.rejoin]
    assert math.dist(joined, on_circle(MERGE)) < 4.0
    assert math.dist(lap.positions[-1], joined) <= 3.0
    driven_past = len(lap.positions) - 1 - lap.lap_end
    assert MERGE * RADIUS - 5 < driven_past < MERGE * RADIUS + 5


def test_the_recorder_says_to_drive_on_into_lap_two() -> None:
    recorder = LapRecorder(FINGERPRINT, lap_line(10))
    points = off_the_line_lap()
    statuses = []
    for index, point in enumerate(points):
        if recorder.add(frame(100 * index, point)) is not None:
            break
        statuses.append(recorder.status)
    assert any(status.startswith("lap 1 recorded: keep driving into lap 2") for status in statuses)


def test_a_start_on_the_lap_line_rejoins_at_once() -> None:
    points = [on_circle(0.0), *circle(0.0, 2 * math.pi), *circle(0.0, 1.0)]
    lap = drive(LapRecorder(FINGERPRINT, lap_line(5)), points)
    assert lap is not None and lap.race_laps == 5
    assert lap.rejoin <= 8  # lap 1's first metres
    assert len(lap.positions) - 1 - lap.lap_end <= 8


def test_a_car_that_never_comes_back_ends_the_recording_after_a_minute() -> None:
    away = [(160.0 + n, 5.0, -1.5) for n in range(1, 2_000)]  # off the map, at 10 m/s
    points = [on_circle(0.0), *circle(0.0, 2 * math.pi - 0.01), on_circle(0.0), *away]
    recorder = LapRecorder(FINGERPRINT, lap_line(3))
    lap = drive(recorder, points)
    assert lap is not None and lap.race_laps == 3
    past_ms = 100 * (len(lap.positions) - 1 - lap.lap_end)
    assert REJOIN_GIVE_UP_MS <= past_ms <= REJOIN_GIVE_UP_MS + 200
    assert 0 <= lap.rejoin <= lap.lap_end // 2  # where lap 1 came nearest, in its first half


def test_a_respawn_or_restart_in_lap_two_spoils_or_restarts_the_recording() -> None:
    recorder = LapRecorder(FINGERPRINT, lap_line(3))
    lap1 = side_road() + circle(MERGE, 2 * math.pi)
    into_lap_two = circle(0.0, 0.1)
    assert drive(recorder, lap1 + into_lap_two) is None
    assert recorder.status.startswith("lap 1 recorded")
    after = 100 * (len(lap1) + len(into_lap_two))
    assert recorder.add(frame(after, on_circle(0.11), respawns=1)) is None
    assert "respawned" in recorder.status
    # A restart starts over from lap 1.
    assert drive(recorder, off_the_line_lap()) is not None


def test_a_single_lap_map_and_a_race_that_says_finished_are_as_before() -> None:
    one = drive(LapRecorder(FINGERPRINT, lap_line(1)), off_the_line_lap())
    assert one is not None and one.race_laps == 1 and one.lap_end is None
    assert one.positions[-1][0] == pytest.approx(150.0, abs=0.1)
    # With no lap line known, the game's own finish ends the whole race, as before.
    recorder = LapRecorder(FINGERPRINT)
    points = off_the_line_lap()
    frames = [frame(100 * i, p) for i, p in enumerate(points)]
    frames.append(frame(100 * len(points), points[-1], finished=True, end_time_ms=99_000))
    lap = None
    for item in frames:
        lap = recorder.add(item)
    assert lap is not None and lap.race_laps == 1 and lap.time_ms == 99_000


# ------------------------------------------------------------------------------ the race


def recorded_three_laps() -> Any:
    lap = drive(LapRecorder(FINGERPRINT, lap_line(3)), off_the_line_lap())
    assert lap is not None
    return lap


def test_the_whole_race_repeats_the_loop_and_counts_on() -> None:
    lap = recorded_three_laps()
    path, counts = track_builder.whole_race_from_one_lap(
        lap.positions, lap_end=lap.lap_end, rejoin=lap.rejoin, laps=3,
        checkpoints=checkpoint_boxes(),
    )  # fmt: skip
    first = lap.lap_end + 1
    loop = len(lap.positions) - first + (first - lap.rejoin)
    assert len(path) == len(counts) == first + 2 * loop
    # Lap 1: 0 to 3; the lap line is one more; lap 2: 4 to 7; lap 3: 8 to 11.
    assert counts[0] == 0 and counts[first - 1] == 3
    assert counts[first] == 4 and counts[first + loop - 1] == 7
    assert counts[first + loop] == 8 and counts[-1] == 11
    assert (np.diff(counts) >= 0).all()
    # Every lap after the first leaves the lap line along the circle, not the side road.
    for start in (first, first + loop):
        assert all(
            math.dist(point, (0.0, 5.0, 0.0)) == pytest.approx(RADIUS, abs=1.0)
            for point in path[start : start + 60]
        )
    # The race ends at the lap line.
    assert path[-1][0] == pytest.approx(150.0, abs=0.1) and abs(path[-1][2]) < 3.0


def test_a_lap_that_misses_a_checkpoint_gives_no_marks() -> None:
    lap = recorded_three_laps()
    far = CheckpointBoxes(np.array([[900.0, 0.0, 900.0]]), np.array([[910.0, 10.0, 910.0]]))
    _path, counts = track_builder.whole_race_from_one_lap(
        lap.positions, lap_end=lap.lap_end, rejoin=lap.rejoin, laps=3,
        checkpoints=[*checkpoint_boxes(), far],
    )  # fmt: skip
    assert not counts.any()
    _path, unmarked = track_builder.whole_race_from_one_lap(
        lap.positions, lap_end=lap.lap_end, rejoin=lap.rejoin, laps=3
    )
    assert not unmarked.any()


def test_impossible_laps_are_refused() -> None:
    lap = recorded_three_laps()
    for bad in (
        {"lap_end": 0, "rejoin": 0, "laps": 3},
        {"lap_end": len(lap.positions), "rejoin": 0, "laps": 3},
        {"lap_end": lap.lap_end, "rejoin": lap.lap_end + 1, "laps": 3},
        {"lap_end": lap.lap_end, "rejoin": lap.rejoin, "laps": 1},
    ):
        with pytest.raises(TrackError):
            track_builder.whole_race_from_one_lap(lap.positions, **bad)


def test_a_track_is_made_for_the_whole_race_and_follows_its_laps(tmp_path: Path) -> None:
    lap = recorded_three_laps()
    path, counts = track_builder.whole_race_from_one_lap(
        lap.positions, lap_end=lap.lap_end, rejoin=lap.rejoin, laps=3,
        checkpoints=checkpoint_boxes(),
    )  # fmt: skip
    map_file = tmp_path / "Loop.Map.Gbx"
    map_file.write_bytes(b"map bytes")
    lines: list[str] = []
    track = track_builder.add_track_from_trace(
        track_builder.LapTrace(UID, path, counts, lap.time_ms * 3),
        tracks_root=tmp_path / "project" / "tracks", project_root=tmp_path / "project",
        map_path=map_file, progress=load_config(CHECK_CONFIG).progress, track_id="loop",
        finish_zone=lap_line(3), strict_checkpoints=True, log=lines.append,
    )  # fmt: skip
    one_lap = 2 * math.pi * RADIUS
    assert track.length_m == pytest.approx(3 * one_lap, rel=0.03)
    assert track.reference_time_s == pytest.approx(lap.time_ms * 3 / 1000)
    assert any("reaches 100.0% of the way" in line or "reaches 99." in line for line in lines)
    assert track.checkpoint_regression_tolerance == track_builder.MARKED_LINE_CHECKPOINT_TOLERANCE


# ------------------------------------------------------------------------------ the panel


def load_panel() -> Any:
    pytest.importorskip("tkinter")
    spec = importlib.util.spec_from_file_location(
        "forever_control_panel_multilap_test", ROOT / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_panel_makes_the_race_from_one_lap(tmp_path: Path) -> None:
    panel = load_panel()
    lap = recorded_three_laps()
    said: list[str] = []
    positions, counts = panel.recorded_race(
        tmp_path / "Loop.Map.Gbx", lap, said.append, read=lambda path: checkpoint_boxes()
    )
    assert len(positions) > len(lap.positions) and counts[-1] == 11
    assert any("This map has 3 laps" in line for line in said)
    assert any("marks each one on every lap" in line for line in said)
    # TICK not there: the race still, with no marks.
    said.clear()

    def no_tick(path: Path) -> Any:
        raise OSError("TICK is not running")

    _positions, counts = panel.recorded_race(tmp_path / "Loop.Map.Gbx", lap, said.append, no_tick)
    assert not counts.any() and any("could not be read" in line for line in said)
    # A one-lap map's lap is the race itself.
    one = drive(LapRecorder(FINGERPRINT, lap_line(1)), off_the_line_lap())
    positions, counts = panel.recorded_race(
        tmp_path / "Loop.Map.Gbx", one, said.append, read=lambda path: checkpoint_boxes()
    )
    assert len(positions) == len(one.positions) and counts[-1] == 3
