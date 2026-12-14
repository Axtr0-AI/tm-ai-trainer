"""The rule that puts a kill block on a lap's own approach to its slowest corner."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from tmrl_speedrun import detour
from tmrl_speedrun.kill_blocks import KillBlock
from tmrl_speedrun.tracks import MAX_TRACK_ID_LENGTH, read_track, valid_track_id

ROOT = Path(__file__).resolve().parents[1]
STEP = detour.PATH_STEP_S


def lap_path(heading_deg: float = 270.0) -> np.ndarray:
    """A lap with a hard corner (40 down to 20 m/s, from 3.0 s) and a light one (40 down
    to 30 m/s, from 8.5 s), one row a twentieth of a second."""

    speeds: list[float] = []
    turns: list[float] = []

    def stretch(seconds: float, first: float, last: float, turn: float = 0.0) -> None:
        rows = round(seconds / STEP)
        for row in range(rows):
            speeds.append(first + (last - first) * (row + 1) / rows)
            turns.append(turn / rows)

    stretch(3.0, 40, 40)
    stretch(1.0, 40, 20)
    stretch(0.5, 20, 20, 90.0)
    stretch(1.0, 20, 40)
    stretch(3.0, 40, 40)
    stretch(0.5, 40, 30)
    stretch(0.3, 30, 30, -30.0)
    stretch(0.5, 30, 40)
    stretch(3.0, 40, 40)
    heading, x, z = math.radians(heading_deg), 500.0, 500.0
    rows = [(x, 50.0, z)]
    for speed, turn in zip(speeds, turns, strict=True):
        heading += math.radians(turn)
        x += speed * STEP * math.sin(heading)
        z += speed * STEP * math.cos(heading)
        rows.append((x, 50.0, z))
    return np.asarray(rows)


def test_the_costliest_dip_in_speed_is_the_first_corner() -> None:
    corners = detour.lap_corners(lap_path())
    assert len(corners) == 2
    hard, light = corners
    assert hard.lost_s > light.lost_s > 0
    # It starts to slow at 3.0 s and is slowest between 4.0 and 4.5 s.
    assert 56 <= hard.start <= 64 and 78 <= hard.slowest <= 92
    assert 166 <= light.start <= 174
    assert hard.describe() == (
        f"slows from {hard.start * STEP:.2f} s, slowest at {hard.slowest * STEP:.2f} s, "
        f"costs {hard.lost_s:.2f} s"
    )
    # 1 s from 40 down to 20, half a second at 20 and 1 s back up, against 40 all the way.
    assert hard.lost_s == pytest.approx(0.75, abs=0.1)


def test_a_lap_at_one_speed_has_no_corner_and_the_standing_start_is_not_one() -> None:
    steady = np.asarray([(2.0 * row, 50.0, 0.0) for row in range(200)])
    assert detour.lap_corners(steady) == []
    # From standstill up to speed, then steady: the slow first second is not a corner.
    x, rows = 0.0, []
    for row in range(200):
        x += min(40.0, 4.0 * row) * STEP
        rows.append((x, 50.0, 0.0))
    assert detour.lap_corners(np.asarray(rows)) == []


@pytest.mark.parametrize("heading", [270.0, 225.0, 180.0, 0.0, 90.0, 359.0])
def test_the_box_lies_on_the_approach_and_its_direction_is_from_0_to_360(heading: float) -> None:
    points = lap_path(heading)
    corner = detour.lap_corners(points)[0]
    block = detour.block_on_approach(points, corner, name="Detour 1")
    assert 0.0 <= block.heading_deg < 360.0
    turned = abs(block.heading_deg - heading) % 360.0
    assert min(turned, 360.0 - turned) < 0.5
    assert (block.width_m, block.height_m) == (16.0, 24.0)
    # From where the car starts to slow to half way (in time) to its slowest point.
    stop = corner.start + round((corner.slowest - corner.start) * 0.5)
    along = float(np.linalg.norm((points[stop] - points[corner.start])[[0, 2]]))
    assert block.length_m == pytest.approx(along, abs=0.01)
    middle = (points[corner.start] + points[stop]) / 2
    assert block.center == pytest.approx(tuple(middle), abs=0.01)
    # The lap itself is ended by it; the same lap 20 m to the side, or a level up, is not.
    assert detour.path_enters(block, points)
    side = math.radians(heading + 90.0)
    aside = points + np.asarray([20.0 * math.sin(side), 0.0, 20.0 * math.cos(side)])
    assert not detour.path_enters(block, aside)
    assert not detour.path_enters(block, points + np.asarray([0.0, 13.0, 0.0]))
    assert KillBlock.from_json(block.to_json()) == block


def test_a_smaller_share_is_a_shorter_box_and_a_bad_share_is_refused() -> None:
    points = lap_path()
    corner = detour.lap_corners(points)[0]
    half = detour.block_on_approach(points, corner, name="a", share=0.5)
    whole = detour.block_on_approach(points, corner, name="a", share=1.0)
    assert whole.length_m > half.length_m > detour.MIN_BOX_LENGTH_M
    with pytest.raises(detour.DetourError):
        detour.block_on_approach(points, corner, name="a", share=0.0)


def test_a_path_file_is_read_as_a_league_writes_it(tmp_path: Path) -> None:
    points = lap_path()
    file = tmp_path / "best-lap-path.csv"
    file.write_text(
        "# x,y,z\n" + "".join(f"{x:.2f},{y:.2f},{z:.2f}\n" for x, y, z in points), encoding="utf-8"
    )
    read = detour.read_path(file)
    assert read.shape == points.shape and np.allclose(read, points, atol=0.006)
    # Rounded to the centimetre, the rule finds the same corners.
    assert [c.slowest for c in detour.lap_corners(read)] == pytest.approx(
        [c.slowest for c in detour.lap_corners(points)], abs=2
    )
    file.write_text("# x,y,z\n1,2,3\n", encoding="utf-8")
    with pytest.raises(detour.DetourError):
        detour.read_path(file)
    file.write_text("# x,y,z\n" + "a,b,c\n" * 50, encoding="utf-8")
    with pytest.raises(detour.DetourError):
        detour.read_path(file)


def _track_with_two_blocks(tracks: Path, track_id: str) -> None:
    """The trainer's own track, as a map with two kill blocks and a fall rule of its own."""

    shutil.copytree(ROOT / "tracks" / "tmrl-train", tracks / track_id)
    file = tracks / track_id / "track.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    record["id"] = track_id
    record["centerline"] = f"tracks/{track_id}/centerline.csv"
    record["fall_below_m"] = 2.0
    record["kill_blocks"] = [
        KillBlock("Block 1", (500.0, 10.0, 700.0), 10.0, 10.0, 8.0).to_json(),
        KillBlock("Block 2", (560.0, 10.0, 700.0), 10.0, 10.0, 8.0).to_json(),
    ]
    file.write_text(json.dumps(record, indent=2), encoding="utf-8")


def test_the_track_copy_has_one_more_block_and_loads_like_any_track(tmp_path: Path) -> None:
    tracks = tmp_path / "tracks"
    _track_with_two_blocks(tracks, "2-vacanza-s")
    before = json.loads((tracks / "2-vacanza-s" / "track.json").read_text(encoding="utf-8"))
    points = lap_path()
    block = detour.block_on_approach(points, detour.lap_corners(points)[0], name="Detour 1")
    record = detour.detour_track(tracks, "2-vacanza-s", "2-vacanza-s-d1", block, note="a test")
    # The map's own blocks are kept and the new one comes last; the base is untouched.
    assert record["kill_blocks"] == [*before["kill_blocks"], block.to_json()]
    assert len(before["kill_blocks"]) == 2
    assert json.loads((tracks / "2-vacanza-s" / "track.json").read_text("utf-8")) == before
    assert record["id"] == "2-vacanza-s-d1" and record["name"].endswith("(a test)")
    assert record["map_uid"] == before["map_uid"]
    line = Path(before["centerline"]).name
    assert (tracks / "2-vacanza-s-d1" / line).read_bytes() == (
        tracks / "2-vacanza-s" / line
    ).read_bytes()
    track = read_track(tracks, "2-vacanza-s-d1")
    assert [b.name for b in track.kill_blocks][-1] == "Detour 1"
    assert track.kill_blocks[-1] == block and track.fall_below_m == before["fall_below_m"]
    # Nothing is written over, and a name is not used twice on one track.
    with pytest.raises(detour.DetourError, match="there already"):
        detour.detour_track(tracks, "2-vacanza-s", "2-vacanza-s-d1", block, note="again")
    with pytest.raises(detour.DetourError, match="named 'Detour 1' already"):
        detour.detour_track(tracks, "2-vacanza-s-d1", "2-vacanza-s-d2", block, note="again")
    assert not (tracks / "2-vacanza-s-d2").exists()
    with pytest.raises(detour.DetourError, match="cannot read track"):
        detour.detour_track(tracks, "no-such-track", "x-d1", block, note="x")
    # An id a league would refuse is refused here, before a league is started on it.
    with pytest.raises(detour.DetourError, match="is not a track id"):
        detour.detour_track(tracks, "2-vacanza-s", "x" * 33, block, note="x")
    assert not (tracks / ("x" * 33)).exists()


def test_a_trials_track_id_is_always_one_a_league_takes() -> None:
    assert detour.trial_track_id("1-city", "dt", "city", 1) == "1-city-dt-city-d1"
    # The id that stopped queue dtcity1 on 2026-11-24 had 39 letters; a track id has 32.
    made = detour.trial_track_id("1-city-hopping", "dtcity1", "between-spare", 1)
    assert made == "1-city-dtcity1-between-spare-d1" and valid_track_id(made)
    queues = ("dt", "a-very-long-queue-name-indeed", "Queue_With Odd.Letters")
    entries = ("a", "between-spare", "an-entry-with-a-very-long-name-of-its-own")
    for base in ("1-city-hopping", "5-bathroom-plunge", "x"):
        ids = {
            detour.trial_track_id(base, queue, entry, number)
            for queue in queues
            for entry in entries
            for number in (1, 2, 12)
        }
        # Every one is a track id, and no two trials share one.
        assert len(ids) == 27 and all(valid_track_id(made) for made in ids), ids
        assert max(len(made) for made in ids) <= MAX_TRACK_ID_LENGTH


def test_points_of_the_reward_line_in_the_box_are_counted() -> None:
    points = lap_path()
    block = detour.block_on_approach(points, detour.lap_corners(points)[0], name="Detour 1")
    assert detour.line_points_inside(block, points) > 0
    away = points + np.asarray([0.0, 0.0, 40.0])
    assert detour.line_points_inside(block, away) == 0
    on_it = detour.box_and_line(block, points)
    assert on_it["points_inside"] > 0 and on_it["centre_to_line_m"] < 1.5
    assert detour.box_and_line(block, away) == {"points_inside": 0, "centre_to_line_m": 40.0}
    assert detour.box_and_line(block, None) == {}


def beside(points: np.ndarray, heading_deg: float, metres: float) -> np.ndarray:
    """The same path, moved sideways from a car that drives it at this heading."""

    side = math.radians(heading_deg + 90.0)
    return points + np.asarray([metres * math.sin(side), 0.0, metres * math.cos(side)])


def line_off_the_hard_corner_only() -> np.ndarray:
    """A reward line that is the lap itself, but up to the end of the hard corner, where
    it runs 20 m to the side of the lap's approach."""

    points = lap_path()
    line = points.copy()
    line[:100] = beside(points[:100], 270.0, 20.0)
    return line


def test_a_box_that_must_spare_the_line_is_the_largest_that_does() -> None:
    points = lap_path()
    corner = detour.lap_corners(points)[0]
    asked = detour.block_on_approach(points, corner, name="Detour 1")
    # The line far to the side: the box as asked for spares it.
    assert detour.sparing_block(points, corner, beside(points, 270.0, 20.0), name="Detour 1") == (
        asked
    )
    # The line 8 m to the side: a car on it is ended by a box 16 m wide (half of it and the
    # car's reach), and not by the next size down, which is as long.
    near = beside(points, 270.0, 8.0)
    assert detour.path_enters(asked, near)
    small = detour.sparing_block(points, corner, near, name="Detour 1")
    assert small is not None and small.width_m == pytest.approx(11.2)
    assert small.length_m == asked.length_m and small.center == asked.center
    assert detour.path_enters(small, points) and not detour.path_enters(small, near)
    # The line on the lap itself: no size spares it.
    assert detour.sparing_block(points, corner, points, name="Detour 1") is None


def test_the_line_rule_orders_the_corners_that_are_tried() -> None:
    points = lap_path()
    hard, light = detour.lap_corners(points)
    line = line_off_the_hard_corner_only()

    def order(rule: str, against: np.ndarray | None = line) -> list[tuple[int, bool | None]]:
        tries = detour.boxes_to_try(points, against, name="Detour 1", line_rule=rule)
        assert all(detour.path_enters(t.block, points) for t in tries)
        return [(t.corner.slowest, t.spares_line) for t in tries]

    # As first built: by cost alone; whether the line is spared is only reported.
    assert order("ignore") == [(hard.slowest, True), (light.slowest, False)]
    # A line that is on the hard corner and off the light one turns the order round.
    turned = points.copy()
    turned[140:] = points[140:] + np.asarray([20.0, 0.0, 0.0])
    assert order("ignore", turned) == [(hard.slowest, False), (light.slowest, True)]
    assert order("first", turned) == [(light.slowest, True), (hard.slowest, False)]
    assert order("only", turned) == [(light.slowest, True)]
    assert order("only", points) == [] and order("only") == [(hard.slowest, True)]
    # No line to judge by: by cost, nothing reported; "only" has nothing to go on.
    assert order("first", None) == [(hard.slowest, None), (light.slowest, None)]
    with pytest.raises(detour.DetourError, match="no reward line"):
        order("only", None)
    with pytest.raises(detour.DetourError, match="line rule"):
        order("sometimes")
    # A spared box is never bigger than the one asked for.
    (spared,) = detour.boxes_to_try(points, turned, name="Detour 1", line_rule="only")
    asked = detour.block_on_approach(points, light, name="Detour 1")
    assert spared.block.width_m <= asked.width_m and spared.block.length_m <= asked.length_m


def test_a_tracks_line_is_read_and_a_missing_one_is_none(tmp_path: Path) -> None:
    tracks = tmp_path / "tracks"
    shutil.copytree(ROOT / "tracks" / "tmrl-train", tracks / "tmrl-train")
    line = detour.track_line(tracks, "tmrl-train")
    assert line is not None and line.shape[1] == 3 and len(line) > 100
    assert detour.track_line(tracks, "no-such-track") is None


def detour_lap(out_m: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """A line straight along +z, 400 m, and a 20 s lap at 20 m/s that follows it but swings
    ``out_m`` to the side from 6 s to 9 s (a cut of its own), on flat ground."""

    line = np.array([(0.0, 10.0, float(z)) for z in range(0, 401, 4)])
    rows = []
    for row in range(int(20 / detour.PATH_STEP_S) + 1):
        t = row * detour.PATH_STEP_S
        side = out_m * max(0.0, min(1.0, (t - 5.5) / 0.5, (9.5 - t) / 0.5))
        rows.append((side, 10.0, 20.0 * t))
    return np.asarray(rows), line


def test_a_lap_away_from_the_line_gets_a_large_box_clear_of_the_line() -> None:
    points, line = detour_lap()
    (away,) = detour.line_departures(points, line)
    assert away.worst_m == pytest.approx(30.0)
    assert 5.5 < away.start * detour.PATH_STEP_S < 6.5 and 8.5 < away.end * detour.PATH_STEP_S < 9.5
    block = away.block
    assert block is not None
    assert detour.path_enters(block, points)  # it ends the lap's own way ...
    assert not detour.path_enters(block, line)  # ... and spares the line
    # As large as fits: 30 m out the largest box (40 m wide) still ends 10 m from the line;
    # 20 m out it would cover the line, and a narrower one is taken.
    assert (block.length_m, block.width_m) == (15.0, 40.0)
    nearer, _line = detour_lap(out_m=20.0)
    (closer,) = detour.line_departures(nearer, line)
    assert closer.block is not None and closer.block.width_m < 40.0
    assert not detour.path_enters(closer.block, line)
    assert block.heading_deg == pytest.approx(0.0, abs=0.5) or block.heading_deg == pytest.approx(
        360.0, abs=0.5
    )


def test_a_lap_on_the_line_has_no_detour_and_a_short_swing_is_not_one() -> None:
    points, line = detour_lap(out_m=8.0)
    assert detour.line_departures(points, line) == []
    with pytest.raises(detour.DetourError):
        detour.line_departures(points, None)


def test_no_box_is_placed_in_the_air() -> None:
    points, line = detour_lap()
    # The whole swing is a jump: heights fall as a thrown car's do.
    flying = points.copy()
    for row in range(len(flying)):
        t = row * detour.PATH_STEP_S
        if 5.0 <= t <= 10.0:
            flying[row, 1] = 10.0 + 12.0 * (t - 5.0) - 0.5 * 9.81 * (t - 5.0) ** 2 + 10.0
    assert detour.airborne(flying, int(7.5 / detour.PATH_STEP_S))
    assert not detour.airborne(points, int(7.5 / detour.PATH_STEP_S))
    (away,) = detour.line_departures(flying, line)
    assert away.block is None
