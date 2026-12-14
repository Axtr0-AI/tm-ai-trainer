"""The control panel's map view, progress line, Maps page and Tests page: what they read
and work out, without a window."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from tmrl_speedrun.forever_monitor import RunMonitor
from tmrl_speedrun.forever_training import EVENTS_FILE, RUN_FILE, STATUS_FILE
from tmrl_speedrun.panel_lap import (
    SPEED_RAMP,
    coloured_stretches,
    lap_picture,
    ramp_colour,
    read_lap,
)
from tmrl_speedrun.panel_queues import planned_minutes, read_queue, scan_queues, short_note
from tmrl_speedrun.panel_records import (
    ChampionStep,
    StepTracker,
    ago_words,
    champion_steps,
    champion_trend,
    map_records,
    run_folders,
    scan_runs,
)
from tmrl_speedrun.tracks import Track

# --------------------------------------------------------------------------------------
# The lap from above
# --------------------------------------------------------------------------------------


def _lap_with_one_corner() -> list[tuple[float, float, float]]:
    """4 s at 180 km/h, down to 90 km/h over a second, back up, and 3 s more."""

    speeds = [50.0] * 80
    speeds += [50.0 - 25.0 * step / 20 for step in range(1, 21)]
    speeds += [25.0 + 25.0 * step / 20 for step in range(1, 21)]
    speeds += [50.0] * 60
    points = [(0.0, 10.0, 0.0)]
    for speed in speeds:
        points.append((points[-1][0] + speed * 0.05, 10.0, 0.0))
    return points


def test_a_laps_speed_comes_from_how_far_apart_its_rows_are() -> None:
    lap = lap_picture(_lap_with_one_corner())
    assert lap is not None
    assert abs(lap.seconds - 9.0) < 1e-9
    assert abs(lap.top_kmh - 180.0) < 0.5
    assert 90.0 <= lap.slowest_kmh < 96.0  # smoothing rounds the bottom of the dip a little
    assert abs(lap.length_m - (lap.points[-1][0] - lap.points[0][0])) < 1e-6
    trace = lap.speed_trace()
    assert trace[0][0] == 0.0 and abs(trace[-1][0] - 9.0) < 1e-9
    assert lap_picture([(0.0, 0.0, 0.0)]) is None


def test_the_finish_is_no_drop_in_speed() -> None:
    points = [(float(index) * 5.0, 0.0, 0.0) for index in range(60)]  # 360 km/h throughout
    # The finish crossed 0.4 of the way through the last step, or written once more.
    for end in ((points[-1][0] + 2.0, 0.0, 0.0), points[-1]):
        lap = lap_picture([*points, end])
        assert lap is not None
        assert min(lap.speeds_kmh[-5:]) == pytest.approx(360.0)
    # Only the last step: a car that stops for good still shows its stop.
    stopped = lap_picture([*points, *[points[-1]] * 6])
    assert stopped is not None and stopped.speeds_kmh[-1] == pytest.approx(0.0)


def test_the_slow_point_is_the_bottom_of_the_corner_and_the_start_is_not_one() -> None:
    lap = lap_picture(_lap_with_one_corner())
    assert lap is not None
    slow = lap.slow_points()
    assert len(slow) == 1
    assert abs(slow[0].time_s - 5.0) <= 0.1
    assert slow[0].drop_kmh > 80.0
    # A standing start is slow, yet no corner: a lap that only speeds up has no slow point.
    points = [(0.0, 0.0, 0.0)]
    for step in range(1, 120):
        points.append((points[-1][0] + min(step, 60) * 0.05, 0.0, 0.0))
    faster = lap_picture(points)
    assert faster is not None and faster.slow_points() == []


def test_the_coloured_line_has_no_gaps_and_the_scale_runs_slow_to_fast() -> None:
    lap = lap_picture(_lap_with_one_corner())
    assert lap is not None
    stretches = coloured_stretches(lap.speeds_kmh, lap.slowest_kmh, lap.top_kmh)
    assert stretches[0][0] == 0 and stretches[-1][1] == len(lap.points) - 1
    for (_first, last, step), (first, _last, other) in pairwise(stretches):
        assert last == first and step != other  # each begins on the point the last ended on
    assert min(step for _a, _b, step in stretches) == 0
    assert ramp_colour(0.0) == SPEED_RAMP[0] and ramp_colour(1.0) == SPEED_RAMP[-1]
    assert ramp_colour(-3.0) == SPEED_RAMP[0] and ramp_colour(7.0) == SPEED_RAMP[-1]
    # Lighter with speed, so a dark stretch is a slow one.
    light = [sum(int(ramp_colour(at / 10)[i : i + 2], 16) for i in (1, 3, 5)) for at in range(11)]
    assert light == sorted(light)


def test_a_lap_is_read_from_a_runs_path_file(tmp_path: Path) -> None:
    path = tmp_path / "best-lap-path.csv"
    path.write_text("# x,y,z\n0,5,0\n2.5,5,0\n5,5,0\n", encoding="utf-8")
    lap = read_lap(path)
    assert lap is not None and len(lap.points) == 3
    assert abs(lap.top_kmh - 180.0) < 1e-6
    assert read_lap(tmp_path / "missing.csv") is None


# --------------------------------------------------------------------------------------
# How the champion is moving
# --------------------------------------------------------------------------------------


def test_a_step_is_a_champion_faster_than_every_one_before() -> None:
    tests = [(100.0, None), (200.0, 20.0), (300.0, 20.0), (400.0, 19.5), (500.0, 19.8),
             (600.0, 19.4), (None, 19.0)]  # fmt: skip
    steps = champion_steps(tests)
    assert [(step.at_s, step.seconds) for step in steps] == [(400.0, 19.5), (600.0, 19.4)]
    assert abs(steps[0].gain_s - 0.5) < 1e-9 and abs(steps[1].gain_s - 0.1) < 1e-9
    # Read a few at a time, the answer is the same, and each test is read once.
    tracker = StepTracker()
    for end in (2, 5, len(tests)):
        tracker.take(tests[:end])
    assert tracker.steps == steps and tracker.count == len(tests)
    # A list that got shorter was replaced: it is read from its start again.
    assert tracker.take(tests[:4]) == steps[:1]
    # A test can be any object, read through a function.
    assert StepTracker().take(
        [{"at": at, "s": s} for at, s in tests], lambda test: (test["at"], test["s"])
    ) == steps  # fmt: skip


def test_the_progress_line_says_how_long_since_a_faster_champion() -> None:
    now = 1_000_000.0
    recent = [ChampionStep(now - 3000, 20.0, 0.2), ChampionStep(now - 300, 19.9, 0.1)]
    line = champion_trend(recent, now, running=True, has_champion=True)
    assert line.state == "improving"
    assert "5 min ago" in line.text and "0.300 s gained in the last hour" in line.text
    slow = champion_trend(recent[:1], now, running=True, has_champion=True)
    assert slow.state == "slowing" and "50 min" in slow.text
    old = [ChampionStep(now - 5400, 20.0, 0.2)]
    stuck = champion_trend(old, now, running=True, has_champion=True, stall_minutes=120)
    assert stuck.state == "stuck" and "1 h 30 min" in stuck.text
    assert "fine-tuning takes over at 2 h" in stuck.text
    # A race of minutes (G - Sanded Scree's 7) is never fine-tuned: no hand-over is promised.
    long = [ChampionStep(now - 5400, 438.4, 2.0)]
    stuck_long = champion_trend(long, now, running=True, has_champion=True, stall_minutes=120)
    assert stuck_long.state == "stuck" and "takes over" not in stuck_long.text
    assert "races this long are not fine-tuned" in stuck_long.text
    stopped = champion_trend(old, now, running=False, has_champion=True)
    assert stopped.state == "idle" and stopped.text.startswith("Last faster champion")
    assert champion_trend(old, now, running=True, has_champion=False).text == ""
    assert champion_trend([], now, running=False, has_champion=True).text == ""
    assert [ago_words(s) for s in (20, 720, 3600, 6000, 90000, 180000)] == [
        "0 min", "12 min", "1 h", "1 h 40 min", "1 d 1 h", "2 d 2 h",
    ]  # fmt: skip


def test_the_monitor_keeps_when_each_test_ended(tmp_path: Path) -> None:
    event = {
        "event": "evaluation", "at_utc": "2026-11-18T16:11:55+00:00", "training_episode": 10,
        "decision": "promote", "candidate_mean_ms": 15000.0, "champion_mean_ms": 15100.0,
        "candidate_ms": [15000], "champion_ms": [15100],
    }  # fmt: skip
    undated = {key: value for key, value in event.items() if key != "at_utc"}
    (tmp_path / EVENTS_FILE).write_text(
        json.dumps(event) + "\n" + json.dumps(undated) + "\n", encoding="utf-8"
    )
    monitor = RunMonitor(tmp_path)
    assert monitor.poll()
    assert monitor.tests[0].at_s == datetime.fromisoformat(event["at_utc"]).timestamp()
    assert monitor.tests[1].at_s is None


# --------------------------------------------------------------------------------------
# Every run's best
# --------------------------------------------------------------------------------------


def _run(
    root: Path, name: str, *, champion_ms: float | None, best_ms: int | None = None,
    map_file: str | None = "abc.Map.Gbx", track: str | None = None,
) -> Path:  # fmt: skip
    folder = root / "runs" / "forever" / name
    folder.mkdir(parents=True)
    status = {
        "champion_mean_ms": champion_ms,
        "counters": {"best_training_finish_ms": best_ms, "training_episodes": 12},
        "updated_at_utc": "2026-11-18T16:12:19+00:00",
    }
    (folder / STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    record: dict[str, object] = {}
    if map_file is not None:
        record["backend"] = {"kind": "tickgym", "map_path": f"C:\\maps\\{map_file}"}
    if track is not None:
        record["track"] = track
    (folder / RUN_FILE).write_text(json.dumps(record), encoding="utf-8")
    return folder


def _track(track_id: str, name: str, map_file: str, uid: str, pb: float | None = None) -> Track:
    return Track(
        id=track_id, name=name, map_path=Path("C:/maps") / map_file, map_uid=uid,
        centerline=f"tracks/{track_id}/centerline.csv", pb_seconds=pb,
    )  # fmt: skip


def test_a_maps_best_is_the_fastest_of_all_its_runs_and_test_leagues(tmp_path: Path) -> None:
    _run(tmp_path, "city-1", champion_ms=18500.0, best_ms=18400)
    for car in ("city-1-m01", "city-1-m02"):  # a league's cars: the league stands for them
        _run(tmp_path, car, champion_ms=17000.0, best_ms=17000)
    _run(tmp_path, "zz-try", champion_ms=16000.0)  # a throwaway run
    _run(tmp_path, "city-dnf", champion_ms=120000.0, best_ms=None)  # never finished a test
    _run(tmp_path, "other-1", champion_ms=30000.0, map_file="xyz.Map.Gbx")
    copy = tmp_path / "runs" / "dev-x"
    # A test league of a code copy, on a track the project itself does not have.
    _run(copy, "q-test-b", champion_ms=17800.0, best_ms=17750, track="city-block-d1")
    (tmp_path / "runs" / "forever" / "not-a-run").mkdir()
    polish = tmp_path / "runs" / "polish" / "auto" / "city-1"
    (polish / "driver-a").mkdir(parents=True)
    (polish / "latest.json").write_text(json.dumps({"folder": "driver-a"}), encoding="utf-8")
    (polish / "driver-a" / "status.json").write_text(
        json.dumps({"state": "done", "current_ms": 18350.5}), encoding="utf-8"
    )

    names = [folder.name for folder in run_folders(tmp_path / "runs" / "forever")]
    assert names == ["city-1", "city-dnf", "not-a-run", "other-1"]
    runs = scan_runs(tmp_path)
    assert sorted(run.run for run in runs) == ["city-1", "city-dnf", "other-1", "q-test-b"]
    tracks = [
        _track("city", "City", "abc.Map.Gbx", "uid-city", pb=17.9),
        _track("city-ai", "City (AI line)", "ABC.Map.Gbx", "uid-city"),  # the same map
        _track("other", "Other", "xyz.Map.Gbx", "uid-other"),
        _track("empty", "Empty", "none.Map.Gbx", "uid-empty", pb=10.0),
    ]
    city, empty, other = map_records(tracks, runs)
    assert (city.name, city.track_ids) == ("City", ("city", "city-ai"))
    assert (city.pb_s, city.runs) == (17.9, 3)
    assert city.champion is not None and city.champion.run == "q-test-b"
    assert city.champion.label == "q-test-b  (test, dev-x)" and city.champion.champion_s == 17.8
    assert city.best_lap is not None and city.best_lap.best_lap_s == 17.75
    assert city.tuned is not None and (city.tuned.run, city.tuned.tuned_s) == ("city-1", 18.3505)
    assert (empty.champion, empty.best_lap, empty.runs) == (None, None, 0)
    assert other.champion is not None and other.champion.champion_s == 30.0


def test_a_long_maps_lap_times_count_up_to_its_own_nonfinish_score(tmp_path: Path) -> None:
    from tmrl_speedrun.panel_records import BEST_LAP_INPUTS, BEST_LAP_RECORD, lap_files

    # A map whose races may last 300 s: its laps of 150 s are lap times, not a test with a
    # lap that did not finish (that scores 300 s there).
    long = _run(tmp_path, "long-1", champion_ms=150_000.0, best_ms=140_000)
    status = json.loads((long / STATUS_FILE).read_text(encoding="utf-8"))
    (long / STATUS_FILE).write_text(json.dumps(status | {"nonfinish_score_ms": 300_000}), "utf-8")
    (long / BEST_LAP_RECORD).write_text(json.dumps({"finish_ms": 140_000}), "utf-8")
    (long / BEST_LAP_INPUTS).write_text("0 press up\n", encoding="utf-8")
    # A run from before the score was written: 120 s, so 150 s is no lap time there.
    _run(tmp_path, "old-1", champion_ms=150_000.0, best_ms=110_000)
    records = {record.run: record for record in scan_runs(tmp_path)}
    assert records["long-1"].nonfinish_ms == 300_000
    assert (records["long-1"].champion_s, records["long-1"].best_lap_s) == (150.0, 140.0)
    assert [lap.seconds for lap in lap_files(tmp_path, records["long-1"])] == [140.0]
    assert records["old-1"].nonfinish_ms == 120_000
    assert (records["old-1"].champion_s, records["old-1"].best_lap_s) == (None, 110.0)
    # Its test averages at or above its own score hold a lap that did not finish.
    long_dnf = _run(tmp_path, "long-dnf", champion_ms=300_000.0)
    status = json.loads((long_dnf / STATUS_FILE).read_text(encoding="utf-8"))
    (long_dnf / STATUS_FILE).write_text(
        json.dumps(status | {"nonfinish_score_ms": 300_000}), "utf-8"
    )
    assert {r.run: r for r in scan_runs(tmp_path)}["long-dnf"].champion_s is None


def test_a_maps_fastest_lap_with_kept_inputs_is_named_for_copying(tmp_path: Path) -> None:
    from tmrl_speedrun.panel_records import BEST_LAP_INPUTS, BEST_LAP_RECORD, lap_files

    def keep_lap(folder: Path, finish_ms: int) -> None:
        (folder / BEST_LAP_RECORD).write_text(json.dumps({"finish_ms": finish_ms}), "utf-8")
        (folder / BEST_LAP_INPUTS).write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")

    keep_lap(_run(tmp_path, "city-1", champion_ms=18500.0, best_ms=18400), 18400)
    _run(tmp_path, "city-2", champion_ms=18000.0, best_ms=17900)  # no inputs kept
    copy = tmp_path / "runs" / "dev-x"
    keep_lap(_run(copy, "q-test-b", champion_ms=17800.0, best_ms=17750), 17750)
    tracks = [_track("city", "City", "abc.Map.Gbx", "uid-city")]
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    lap = record.fastest_inputs
    assert lap is not None and (lap.seconds, lap.run, lap.source) == (
        17.75, "q-test-b", "fastest lap from the start"
    )  # fmt: skip
    assert lap.path == copy / "runs" / "forever" / "q-test-b" / BEST_LAP_INPUTS
    # A fine-tuned champion's lap from the start counts too, when it is faster.
    tuned = tmp_path / "runs" / "polish" / "auto" / "city-1" / "driver-a" / "lap"
    tuned.mkdir(parents=True)
    (tuned / "lap-17.612s.txt").write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")
    (tuned / "notes.txt").write_text("not a lap", encoding="utf-8")
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert record.fastest_inputs is not None
    assert (record.fastest_inputs.seconds, record.fastest_inputs.source) == (
        17.612, "fine-tuned champion"
    )  # fmt: skip
    city_2 = next(run for run in scan_runs(tmp_path) if run.run == "city-2")
    assert lap_files(tmp_path, city_2) == []
    # Without the project's folder (as before) nothing is looked up.
    assert map_records(tracks, scan_runs(tmp_path))[0].fastest_inputs is None


def test_a_champions_own_lap_from_the_start_is_shown_when_it_is_the_fastest(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.forever_training import CHAMPION_LAP_INPUTS, CHAMPION_LAP_RECORD
    from tmrl_speedrun.panel_link import maps_message
    from tmrl_speedrun.panel_records import (
        BEST_LAP_INPUTS,
        BEST_LAP_RECORD,
        CHAMPION_LAP_LABEL,
        LEAGUE_BEST_RECORD,
        fastest_single_lap_s,
    )

    def keep(folder: Path, name: str, inputs: str, record: dict[str, object]) -> None:
        (folder / name).write_text(json.dumps(record), encoding="utf-8")
        target = BEST_LAP_INPUTS if name == BEST_LAP_RECORD else CHAMPION_LAP_INPUTS
        (folder / target).write_text(inputs, encoding="utf-8")

    # A single run: its fastest training lap 18.4 s, its champion's own lap 18.2 s.
    single = _run(tmp_path, "city-1", champion_ms=18_300.0, best_ms=18_400)
    status = json.loads((single / STATUS_FILE).read_text(encoding="utf-8"))
    promoted = "2026-11-28T10:00:00+00:00"
    (single / STATUS_FILE).write_text(
        json.dumps(status | {"champion": {"promoted_at_utc": promoted}}), encoding="utf-8"
    )
    keep(single, BEST_LAP_RECORD, "training\n", {"finish_ms": 18_400})
    keep(single, CHAMPION_LAP_RECORD, "champion\n",
         {"finish_ms": 18_200, "champion": {"promoted_at_utc": promoted}})  # fmt: skip
    # A fine-tuned champion's lap of 18.25 s: slower than the champion's own.
    tuned = tmp_path / "runs" / "polish" / "auto" / "city-1" / "driver-a" / "lap"
    tuned.mkdir(parents=True)
    (tuned / "lap-18.250s.txt").write_text("tuned\n", encoding="utf-8")
    tracks = [_track("city", "City", "abc.Map.Gbx", "uid-city")]
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    lap = record.fastest_inputs
    assert lap is not None and (lap.seconds, lap.run, lap.source) == (
        18.2, "city-1", CHAMPION_LAP_LABEL
    )  # fmt: skip
    assert lap.source == "champion's lap from the start"
    assert lap.path.read_text(encoding="utf-8") == "champion\n"
    assert record.champion_lap == lap and fastest_single_lap_s(record) == 18.2
    # The website's Maps table gives the same fastest single lap.
    row = maps_message([record])["rows"][0]
    assert row[2] == "18.200 s"
    # A lap of an earlier champion (promoted at another time) is never shown as this one's.
    (single / STATUS_FILE).write_text(
        json.dumps(status | {"champion": {"promoted_at_utc": "2026-11-28T11:00:00+00:00"}}),
        encoding="utf-8",
    )
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert record.champion_lap is None and record.fastest_inputs is not None
    assert (record.fastest_inputs.seconds, record.fastest_inputs.source) == (
        18.25, "fine-tuned champion"
    )  # fmt: skip
    # A fine-tuned driver's lap counts as a single lap too (18.25 s against the 18.4 s
    # training lap).
    assert fastest_single_lap_s(record) == 18.25
    # A league's lap names the board's sequence: shown while that champion stands.
    league = _run(tmp_path, "city-lg", champion_ms=18_100.0)
    (league / LEAGUE_BEST_RECORD).write_text(json.dumps({"sequence": 7}), encoding="utf-8")
    keep(league, CHAMPION_LAP_RECORD, "league\n",
         {"finish_ms": 18_050, "champion": {"sequence": 7, "member": "city-lg-m01"}})  # fmt: skip
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert record.fastest_inputs is not None
    assert (record.fastest_inputs.run, record.fastest_inputs.seconds) == ("city-lg", 18.05)
    (league / LEAGUE_BEST_RECORD).write_text(json.dumps({"sequence": 8}), encoding="utf-8")
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert record.champion_lap is None


def test_before_any_finish_the_furthest_run_is_shown_and_offered_for_copying(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.panel_records import (
        BEST_LAP_INPUTS,
        BEST_LAP_RECORD,
        FURTHEST_RUN_INPUTS,
        FURTHEST_RUN_LABEL,
        FURTHEST_RUN_RECORD,
        furthest_tile,
        furthest_words,
        read_furthest_record,
    )
    from tmrl_speedrun.tickgym_environment import (
        FURTHEST_RUN_INPUTS_FILE,
        FURTHEST_RUN_RECORD_FILE,
    )

    # The panel reads the files under the names the cars write them.
    assert (FURTHEST_RUN_RECORD, FURTHEST_RUN_INPUTS) == (
        FURTHEST_RUN_RECORD_FILE, FURTHEST_RUN_INPUTS_FILE
    )  # fmt: skip
    on_the_line = {"compare": "share_of_line", "share": 0.634, "line_m": 950.0, "checkpoints": 5,
                   "race_ms": 31_250}  # fmt: skip
    # The Training page's tile: how far, and the last 20 laps' average under it.
    assert furthest_tile(on_the_line, 0.41) == (
        "63%", "of the lap, checkpoint 5, the furthest yet  ·  last 20 average 41%"
    )  # fmt: skip
    assert furthest_tile(on_the_line, None) == ("63%", "of the lap, checkpoint 5, the furthest yet")
    assert furthest_words(on_the_line | {"checkpoints": 0}) == ("63%", "of the lap")
    # A no-lap map's: its checkpoints, then the metres along the trail it was measured on.
    trail = {"compare": "checkpoints_then_metres", "share": 0.9, "line_m": 1234.0,
             "checkpoints": 3, "line": {"kind": "the trail", "trail_version": 7}}  # fmt: skip
    assert furthest_words(trail) == ("checkpoint 3", "1,234 m along the trail (version 7)")
    assert furthest_words(trail | {"checkpoints": 0}) == ("1,234 m", "along the trail (version 7)")
    for odd in ({}, None, {"share": "far"}, on_the_line | {"checkpoints": True}):
        assert furthest_tile(odd, 0.5) is None

    # The Maps page: a map where nothing finished offers its furthest run, under its label.
    tracks = [_track("city", "City", "abc.Map.Gbx", "uid-city")]
    near = _run(tmp_path, "city-1", champion_ms=None)
    far = _run(tmp_path, "city-2", champion_ms=None)
    for folder, share in ((near, 0.41), (far, 0.634)):
        kept = on_the_line | {"share": share}
        (folder / FURTHEST_RUN_RECORD).write_text(json.dumps(kept), encoding="utf-8")
        (folder / FURTHEST_RUN_INPUTS).write_text(f"0 accel 1 # {share}\n", encoding="utf-8")
    assert read_furthest_record(far)["share"] == 0.634 and read_furthest_record(tmp_path) == {}
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    run = record.furthest_run
    assert record.fastest_inputs is None and run is not None
    assert (run.run, run.source, run.seconds) == ("city-2", FURTHEST_RUN_LABEL, 31.25)
    assert run.source == "furthest run (did not finish)"
    assert run.progress == "63% of the lap, checkpoint 5"
    assert run.path == far / FURTHEST_RUN_INPUTS
    # Once a run of the map has a finished lap kept, the fastest lap is what is offered.
    (near / BEST_LAP_RECORD).write_text(json.dumps({"finish_ms": 52_000}), "utf-8")
    (near / BEST_LAP_INPUTS).write_text("0 accel 1\n", encoding="utf-8")
    (record,) = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert record.furthest_run is None and record.fastest_inputs is not None
    assert record.fastest_inputs.source == "fastest lap from the start"


def test_a_live_game_run_belongs_to_the_map_of_its_track(tmp_path: Path) -> None:
    _run(tmp_path, "main", champion_ms=50000.0, map_file=None, track="city")
    record = map_records([_track("city", "City", "abc.Map.Gbx", "uid")], scan_runs(tmp_path))[0]
    assert record.champion is not None and record.champion.run == "main"


def test_two_maps_whose_files_share_a_name_keep_their_own_runs_and_laps(tmp_path: Path) -> None:
    from tmrl_speedrun.panel_records import BEST_LAP_INPUTS, BEST_LAP_RECORD

    for track_id, uid in (("forest", "uid-forest"), ("desert", "uid-desert")):
        folder = tmp_path / "tracks" / track_id
        folder.mkdir(parents=True)
        (folder / "track.json").write_text(json.dumps({"map_uid": uid}), encoding="utf-8")

    def keep_lap(folder: Path, finish_ms: int) -> None:
        (folder / BEST_LAP_RECORD).write_text(json.dumps({"finish_ms": finish_ms}), "utf-8")
        (folder / BEST_LAP_INPUTS).write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")

    # Both maps' files are called Track.Map.Gbx; the runs know their maps by their tracks.
    forest = _run(tmp_path, "forest-1", champion_ms=20000.0, map_file="Track.Map.Gbx",
                  track="forest")  # fmt: skip
    keep_lap(forest, 19_900)
    desert = _run(tmp_path, "desert-1", champion_ms=30000.0, map_file="Track.Map.Gbx",
                  track="desert")  # fmt: skip
    keep_lap(desert, 29_900)
    # One whose map is not known: its file's name is both maps', so it is neither's.
    keep_lap(_run(tmp_path, "nameless", champion_ms=10000.0, map_file="Track.Map.Gbx"), 9_900)
    tracks = [
        _track("forest", "Forest", "Track.Map.Gbx", "uid-forest"),
        _track("desert", "Desert", "track.map.gbx", "uid-desert"),
    ]
    runs = scan_runs(tmp_path)
    assert {run.run: run.map_uid for run in runs} == {
        "forest-1": "uid-forest", "desert-1": "uid-desert", "nameless": "",
    }  # fmt: skip
    desert_map, forest_map = map_records(tracks, runs, tmp_path)
    assert forest_map.runs == 1 and forest_map.champion is not None
    assert (forest_map.champion.run, forest_map.champion.champion_s) == ("forest-1", 20.0)
    assert desert_map.runs == 1 and desert_map.champion is not None
    assert desert_map.champion.run == "desert-1"
    # The lap to copy is the map's own, not the other map's (nor the unknown run's).
    assert forest_map.fastest_inputs is not None and forest_map.fastest_inputs.run == "forest-1"
    assert desert_map.fastest_inputs is not None and desert_map.fastest_inputs.run == "desert-1"
    # A run whose map is not known still goes by its file's name where one map has it.
    _run(tmp_path, "unique", champion_ms=15000.0, map_file="Only.Map.Gbx")
    only = map_records([_track("only", "Only", "Only.Map.Gbx", "uid-only")], scan_runs(tmp_path))
    assert only[0].champion is not None and only[0].champion.run == "unique"


# --------------------------------------------------------------------------------------
# The test queues
# --------------------------------------------------------------------------------------

NOW = datetime(2026, 11, 24, 21, 0, 0)


def _plan(root: Path, file_name: str, **plan: object) -> Path:
    folder = root / "runs" / "queue" / "plans"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{file_name}.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def _log(root: Path, name: str, *lines: str) -> Path:
    folder = root / "runs" / "queue" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "queue.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def test_a_running_test_says_what_is_done_what_runs_and_what_waits(tmp_path: Path) -> None:
    plan = _plan(
        tmp_path, "t1", name="t1", track="city", first_minutes=180, second_minutes=30,
        note="2026-11-24 18:30. Does it stay? The entry carries on. " + "More words. " * 40,
        entries=[
            {"name": "a", "carry_on": {"run": "q-x-b", "minutes": 105}},
            {"name": "b", "carry_on": {"run": "q-x-b", "minutes": 105}},
            {"name": "c", "track": "other"},
        ],
    )  # fmt: skip
    assert planned_minutes(json.loads(plan.read_text(encoding="utf-8"))) == 105 + 105 + 210
    folder = _log(
        tmp_path, "t1",
        "2026-11-24 20:15:36  league 'q-t1-a-t1' for 30 minutes",
        "2026-11-24 20:46:11  'a': trial 1: faster by 0.517 s on the same starts: kept",
        "2026-11-24 20:46:11  'a': trial 2: the lap has only 0 corners to try; no more trials",
        "2026-11-24 20:50:00  league 'q-t1-b-t1' for 30 minutes",
    )  # fmt: skip
    (folder / "results.json").write_text(
        json.dumps({"a": {"board_s": 17.779, "champion": {"finished": 100, "starts": 100,
                                                         "mean_s": 17.796}}}),
        encoding="utf-8",
    )  # fmt: skip
    view = read_queue(tmp_path, plan, NOW)
    assert view is not None and view.state == "running"
    assert (view.track, view.league, view.league_minutes) == ("city, other", "q-t1-b-t1", 30.0)
    assert view.started == datetime(2026, 11, 24, 20, 15, 36) and view.ended is None
    assert view.league_ends() == datetime(2026, 11, 24, 21, 20, 0)
    assert view.ends_about() == view.started + timedelta(minutes=420)
    # The note: without its date, whole sentences, as many as fit.
    assert view.note.startswith("Does it stay? The entry carries on. More words.")
    assert len(view.note) <= 230 and view.note.endswith("More words.")
    a, b, c = view.entries
    assert (a.state, a.usual_s, a.finished, a.board_s) == ("done", 17.796, "100/100", 17.779)
    assert a.note == "trial 1 kept"
    assert (b.state, c.state) == ("running", "waiting")
    # Long past what its last line announced, with no word since: it ended without saying so.
    late = read_queue(tmp_path, plan, NOW + timedelta(hours=3))
    assert late is not None and late.state == "ended early" and late.league == ""
    assert [entry.state for entry in late.entries] == ["done", "no result", "no result"]


def test_finished_waiting_and_withdrawn_tests(tmp_path: Path) -> None:
    done = _plan(tmp_path, "done", name="done", track="city", entries=[{"name": "a"}])
    _log(tmp_path, "done", "2026-11-23 10:00:00  league 'q-done-a-a' for 5 minutes",
         "2026-11-23 10:09:00  queue finished")  # fmt: skip
    stopped = _plan(tmp_path, "halt", name="halt", track="city", entries=[{"name": "a"}])
    _log(tmp_path, "halt", "2026-11-24 09:00:00  league 'q-halt-a-a' for 50 minutes",
         "2026-11-24 09:10:00  stopped")  # fmt: skip
    fresh = _plan(tmp_path, "next", name="next", track="city", entries=[{"name": "a"}])
    withdrawn = _plan(tmp_path, "gone", name="gone", track="city", entries=[{"name": "a"}])
    (tmp_path / "runs" / "queue" / "gone").mkdir()  # a folder and no log: it never ran
    empty = _plan(tmp_path, "empty", name="empty", track="city", entries=[])
    now = datetime.now()
    assert read_queue(tmp_path, done, now).state == "finished"  # type: ignore[union-attr]
    assert read_queue(tmp_path, stopped, now).state == "stopped"  # type: ignore[union-attr]
    waiting = read_queue(tmp_path, fresh, now)
    assert waiting is not None and waiting.state == "waiting" and waiting.started is None
    # A plan nobody started for days is a draft, not a test that waits.
    assert read_queue(tmp_path, fresh, now + timedelta(days=5)) is None
    assert read_queue(tmp_path, withdrawn, now) is None
    assert read_queue(tmp_path, empty, now) is None
    # Reading a plan makes no folder: a folder would stop the queue from ever starting.
    assert not (tmp_path / "runs" / "queue" / "next").exists()
    assert [view.name for view in scan_queues(tmp_path, now)] == ["next", "halt", "done"]


def test_two_plan_files_with_one_name_show_once_as_the_one_that_ran(tmp_path: Path) -> None:
    _plan(tmp_path, "draft", name="same", track="city", entries=[{"name": "idea"}])
    _plan(tmp_path, "same", name="same", track="city", entries=[{"name": "block"}])
    _log(
        tmp_path, "same",
        "2026-11-24 09:00:00  league 'q-same-block-a' for 5 minutes",
        "2026-11-24 09:10:00  'block': timing its champion",
        "2026-11-24 09:11:00  stopped",
    )  # fmt: skip
    copy = tmp_path / "runs" / "dev-y"
    _plan(copy, "same", name="same", track="city", entries=[{"name": "elsewhere"}])
    views = scan_queues(tmp_path, datetime.now())
    assert [(view.tree, view.entries[0].name) for view in views] == [
        ("dev-y", "elsewhere"),  # waiting, so first
        ("", "block"),
    ]


def test_a_note_is_cut_at_a_sentence() -> None:
    assert short_note("2026-11-24. One. Two.") == "One. Two."
    question = "Is it really so, after all of that?"
    assert short_note(f"2026-11-24 18:30. {question} " + "x" * 300, 60) == question
    assert short_note("word " * 100, 40).endswith(" ...")


def test_lap_searches_and_code_copies_fine_tunes_are_on_the_maps_page(tmp_path: Path) -> None:
    from tmrl_speedrun.panel_records import fastest_single_lap_s, search_laps

    def lap_search(folder: Path, seconds: float, **record: object) -> None:
        folder.mkdir(parents=True)
        name = f"lap-{seconds:.3f}s.txt"
        (folder / name).write_text(f"{seconds}\n", encoding="utf-8")
        data = {"finish_ms": round(seconds * 1000), "inputs": name, **record}
        (folder / "lap.json").write_text(json.dumps(data), encoding="utf-8")

    _run(tmp_path, "vac-1", champion_ms=15_620.0, best_ms=15_605)
    polish = tmp_path / "runs" / "polish"
    # A lap search that names its run (since 2026-11-29), best of 2,000 copies.
    lap_search(polish / "big-lap", 15.490, run="vac-1", copies=2000, driver="x/best-actor.pt")
    # An older one that names only its driver's file, in the run's folder.
    lap_search(polish / "old" / "lap-best", 15.50, driver="runs/forever/vac-1/league-best.pt")
    # One whose run is not known: left out.
    lap_search(polish / "lost", 15.0, driver="runs/polish/lost/best-actor.pt")
    # The automatic fine-tune's own folder is read as before, not as a lap search.
    lap_search(polish / "auto" / "vac-1" / "x", 15.40, run="vac-1")
    found = search_laps(tmp_path)
    assert sorted(lap.seconds for lap in found["vac-1"]) == [15.49, 15.5]
    assert "lost" not in str(found)
    # A code copy's test league with a finished automatic fine-tune and its lap.
    copy = tmp_path / "runs" / "dev-y"
    _run(copy, "q-nif-b", champion_ms=16_664.0, best_ms=16_647, map_file="nif.Map.Gbx")
    auto = copy / "runs" / "polish" / "auto" / "q-nif-b"
    (auto / "champion-30" / "lap").mkdir(parents=True)
    (auto / "champion-30" / "lap" / "lap-16.605s.txt").write_text("nif\n", encoding="utf-8")
    (auto / "latest.json").write_text(json.dumps({"folder": "champion-30"}), encoding="utf-8")
    (auto / "champion-30" / "status.json").write_text(
        json.dumps({"state": "done", "current_ms": 16_615.0}), encoding="utf-8"
    )
    tracks = [_track("vac", "Vacanza", "abc.Map.Gbx", "uid-v"),
              _track("nif", "Niflheim", "nif.Map.Gbx", "uid-n")]  # fmt: skip
    nif, vac = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert vac.fastest_inputs is not None
    assert (vac.fastest_inputs.seconds, vac.fastest_inputs.source) == (
        15.49, "fine-tuned driver, best of 2000 copies"
    )  # fmt: skip
    assert fastest_single_lap_s(vac) == 15.49
    assert nif.fastest_inputs is not None and nif.fastest_inputs.seconds == 16.605
    assert nif.tuned is not None and nif.tuned.tuned_s == 16.615  # the copy's fine-tune
    # A fine-tune timed on delayed test starts flatters the lap: it is not counted.
    (auto / "champion-30" / "status.json").write_text(
        json.dumps({"state": "done", "current_ms": 16_528.0, "start_kind": "delayed"}),
        encoding="utf-8",
    )
    nif, _vac = map_records(tracks, scan_runs(tmp_path), tmp_path)
    assert nif.tuned is None


def test_the_maps_page_takes_the_players_pb_from_their_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun import replay_file
    from tmrl_speedrun.panel_records import map_records

    # The game's PB replays: two of one map (the newest counts), one of another, one that is
    # not a PB replay by its name, and one whose header gives no time.
    saves = tmp_path / "Autosaves"
    saves.mkdir()
    heads = {
        "me_a_PersonalBest_TimeAttack.Replay.Gbx": ("uid-v", 16_000),
        "me_b_PersonalBest_TimeAttack.Replay.Gbx": ("uid-v", 15_786),
        "me_c_PersonalBest_TimeAttack.Replay.Gbx": ("uid-n", 16_638),
        "me_d_Other.Replay.Gbx": ("uid-x", 1_000),
        "me_e_PersonalBest_TimeAttack.Replay.Gbx": ("uid-y", None),
    }
    for index, name in enumerate(heads):
        (saves / name).write_bytes(b"x")
        os.utime(saves / name, (1_000 + index, 1_000 + index))
    monkeypatch.setattr(
        replay_file, "read_header",
        lambda path: replay_file.ReplayHeader(heads[path.name][0], "map", heads[path.name][1]),
    )  # fmt: skip
    pbs = replay_file.pb_times(saves)
    assert pbs == {"uid-v": 15.786, "uid-n": 16.638}
    assert replay_file.pb_times(tmp_path / "missing") == {}
    # The Maps page: a replay's PB where there is one, else the line's lap, said so.
    tracks = [_track("vac", "Vacanza", "abc.Map.Gbx", "uid-v", pb=16.19),
              _track("fall", "Fall", "f.Map.Gbx", "uid-f", pb=20.48),
              _track("new", "New", "n.Map.Gbx", "uid-z")]  # fmt: skip
    fall, new, vac = map_records(tracks, [], None, pbs=pbs)
    assert (vac.pb_s, vac.pb_source) == (15.786, "replay")
    assert (fall.pb_s, fall.pb_source) == (20.48, "line")
    assert (new.pb_s, new.pb_source) == (None, "")
    (vac_only,) = map_records(tracks[:1], [])  # no replays read: the line's lap, as before
    assert (vac_only.pb_s, vac_only.pb_source) == (16.19, "line")


def test_the_fastest_lap_from_the_start_counts_test_laps_and_the_champions_own(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.panel_records import fastest_lap_from_start_s

    root = tmp_path / "hilly-1"
    root.mkdir()
    assert fastest_lap_from_start_s(root) is None
    (root / "status.json").write_text(
        json.dumps({"counters": {"best_training_finish_ms": 18041}}), encoding="utf-8"
    )
    # A champion test's lap from the start, kept with its inputs: faster than any training lap.
    (root / "best-lap.json").write_text(json.dumps({"finish_ms": 18011}), encoding="utf-8")
    assert fastest_lap_from_start_s(root) == 18.011
    # The standing champion's own lap counts where it is faster ...
    (root / "league-best.json").write_text(json.dumps({"sequence": 32}), encoding="utf-8")
    (root / "champion-lap-inputs.txt").write_text("0 accel 1\n", encoding="utf-8")
    lap = {"finish_ms": 18002, "champion": {"sequence": 32}}
    (root / "champion-lap.json").write_text(json.dumps(lap), encoding="utf-8")
    assert fastest_lap_from_start_s(root) == 18.002
    # ... but not an earlier champion's.
    (root / "league-best.json").write_text(json.dumps({"sequence": 33}), encoding="utf-8")
    assert fastest_lap_from_start_s(root) == 18.011


def test_the_fastest_lap_from_the_start_counts_a_fine_tuned_champions_lap(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.panel_records import (
        SET_ASIDE_FOLDER_NAME,
        fastest_lap_from_start_s,
        fine_tuned_laps_s,
    )
    from tmrl_speedrun.shared_learner import SET_ASIDE_FOLDER

    assert SET_ASIDE_FOLDER_NAME == SET_ASIDE_FOLDER
    root = tmp_path / "runs" / "forever" / "hilly-1"
    root.mkdir(parents=True)
    (root / "best-lap.json").write_text(json.dumps({"finish_ms": 17909}), encoding="utf-8")
    lap = tmp_path / "runs" / "polish" / "auto" / "hilly-1" / "champion-23" / "lap"
    lap.mkdir(parents=True)
    record = {"finish_ms": 17895, "inputs": "lap-17.895s.txt"}
    (lap / "lap.json").write_text(json.dumps(record), encoding="utf-8")
    # Without its inputs it is not a lap that is kept.
    assert fastest_lap_from_start_s(root) == 17.909
    (lap / "lap-17.895s.txt").write_text("0 accel 1\n", encoding="utf-8")
    assert fine_tuned_laps_s(root) == [17.895]
    assert fastest_lap_from_start_s(root) == 17.895
    # Records set aside for new kill blocks after it was made: it goes with them.
    later = root / SET_ASIDE_FOLDER_NAME / "2026-11-30-120000"
    later.mkdir(parents=True)
    made = (lap / "lap.json").stat().st_mtime
    os.utime(later, (made + 60, made + 60))
    assert fine_tuned_laps_s(root) == []
    assert fastest_lap_from_start_s(root) == 17.909
    # A fine-tune made after that counts again.
    os.utime(lap / "lap.json", (made + 120, made + 120))
    assert fastest_lap_from_start_s(root) == 17.895


def test_a_lap_that_leaves_the_maps_line_is_found_where_and_how_far() -> None:
    from tmrl_speedrun.panel_lap import line_departures, line_distances

    # The line runs straight along z; the lap follows it, swings 30 m out for 1 s, comes back.
    line = [(0.0, 0.0, float(z)) for z in range(0, 201, 4)]
    points = []
    for row in range(101):
        z = 2.0 * row
        out = 30.0 if 40 <= row <= 59 else 5.0
        points.append((out, 0.0, z))
    lap = lap_picture(points, 0.05)
    assert lap is not None
    assert line_distances(points, line)[0] == pytest.approx(5.0)
    (away,) = line_departures(lap, line)
    assert (away.start, away.end, away.worst_m) == (40, 59, pytest.approx(30.0))
    # A shorter swing than half a second is a wide line, not a way of its own.
    short = [(30.0 if 40 <= row <= 45 else 5.0, 0.0, 2.0 * row) for row in range(101)]
    assert line_departures(lap_picture(short, 0.05), line) == []  # type: ignore[arg-type]
