"""Fixes from the code check of 2026-11-27 to making tracks, no-lap trails and the map scan:
items 5 (no-lap race limit), 6 (fall rule), 7 (finish of a replayed lap), 22 (checkpoint
tolerance on numbered lines), 23 (map scan order with many checkpoints) and 24 (the no-lap
order rule after the trail breaks it). No simulator: made-up gyms and ground."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import tmrl_speedrun.tickgym_environment as gym_env
from tmrl_speedrun import track_builder, tracks, trail
from tmrl_speedrun.config import load_config
from tmrl_speedrun.explore_environment import ExploreEnvironment
from tmrl_speedrun.lap_recorder import FinishZone
from tmrl_speedrun.map_geometry import TMRL_TRAIN_UID
from tmrl_speedrun.progress import Centerline, OrderedProgressTracker
from tmrl_speedrun.tracks import Track, TrackError
from tmrl_speedrun.types import Action

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import map_line as ml  # noqa: E402
from test_explore_environment import START, StraightGym  # noqa: E402
from test_map_line import box, world  # noqa: E402

GYM_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-v1.toml"
CHECK_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
GAS = Action(steering=0.0, throttle=1.0, brake=0.0)
SHA = "ab" * 32


def _explore_track(tmp_path: Path, track_id: str = "x-test") -> Track:
    map_file = tmp_path / "track.Map.Gbx"
    if not map_file.exists():
        map_file.write_bytes(b"map")
    return trail.add_explore_track(
        tracks_root=tmp_path / "tracks",
        project_root=tmp_path,
        map_path=map_file,
        map_uid=TMRL_TRAIN_UID,
        map_sha256=SHA,
        start=START,
        forward=(0.0, 0.0, 1.0),
        track_id=track_id,
    )


def _on_track(tmp_path: Path, track: Track, **progress: Any) -> Any:
    """The test recipe as a run on ``track`` gets it, with the line found from here."""

    config = tracks.apply_track(load_config(GYM_CONFIG), track)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress, centerline_path=str(tmp_path / track.centerline), **progress
        ),
    )


def _car(config: Any, tmp_path: Path, gym: Any, name: str = "car-1", **kwargs: Any) -> Any:
    pytest.importorskip("tickgym")
    client = SimpleNamespace(
        open_map=lambda path: SimpleNamespace(id=3, connect=lambda groups: gym, close=lambda: None)
    )
    kwargs.setdefault("early_share", 0.0)
    kwargs.setdefault("ways", False)
    environment = ExploreEnvironment(
        config,
        gym_env.TickGymSettings(map_path=tmp_path / "track.Map.Gbx", seed=5),
        car=name,
        client=client,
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


def _straight_trail(
    folder: Path, length_m: float, gate_at: float | None = None, race_s: float | None = None
) -> None:
    """Make a straight trail ahead of the start the league's trail, as a race would; with
    ``gate_at``, one that took a checkpoint there; with ``race_s``, one whose race took that
    long to its end."""

    marks = np.arange(0.0, length_m + 1e-9, 4.0)
    points = np.column_stack(
        (np.full_like(marks, START[0]), np.full_like(marks, START[1]), START[2] + marks)
    )
    labels = np.zeros(len(marks), dtype=np.int64)
    taken = 0
    if gate_at is not None:
        labels[marks >= gate_at] = 1
        taken = 1
    key = trail.TrailKey(False, taken, 10.0 + length_m, None)
    state = trail.adopt(
        folder,
        trail.Candidate(key, points, labels, race_s),
        map_uid=TMRL_TRAIN_UID,
        map_sha256=SHA,
        by="earlier-car",
    )
    assert state is not None and state.race_s == race_s


# --------------------------------------------------------------------------------------
# Item 5: a new no-lap track is not held to 60 s races for good
# --------------------------------------------------------------------------------------


def test_a_new_no_lap_track_allows_long_races_and_an_old_one_keeps_its_limit(
    tmp_path: Path,
) -> None:
    track = _explore_track(tmp_path)
    # The gym's limit is far above any race on a short map: the cars end their races
    # themselves, at 120 s there (``trail.race_limit_s``), later as the trail grows.
    assert track.episode_timeout_s == trail.EXPLORE_CAP_S == 600.0
    assert tracks.read_track(tmp_path / "tracks", track.id).episode_timeout_s == 600.0
    assert tracks.apply_track(load_config(GYM_CONFIG), track).episode.timeout_s == 600.0
    # A no-lap track made by an earlier download keeps the 60 s it was made with: the
    # limit is part of its runs' configs, and a run whose config changed will not resume.
    record = json.loads((tmp_path / "tracks" / track.id / tracks.TRACK_FILE).read_text("utf-8"))
    record["episode_timeout_s"] = 60.0
    del record["checkpoint_regression_tolerance"]
    old_dir = tmp_path / "old" / track.id
    old_dir.mkdir(parents=True)
    (old_dir / tracks.TRACK_FILE).write_text(json.dumps(record), encoding="utf-8")
    old = tracks.read_track(tmp_path / "old", track.id)
    applied = tracks.apply_track(load_config(GYM_CONFIG), old)
    assert old.episode_timeout_s == 60.0 and applied.episode.timeout_s == 60.0
    assert applied.progress.checkpoint_regression_tolerance == 0  # the recipe's, as before


def test_a_finished_lap_within_the_no_lap_limit_always_beats_an_unfinished_one() -> None:
    # A test lap that does not finish is scored as NONFINISH_SCORE_MS. A finished lap must
    # never score worse, or a league whose laps all take longer can never promote its first
    # champion (and may roll back to a driver that cannot finish).
    forever_training = pytest.importorskip("tmrl_speedrun.forever_training")
    assert trail.EXPLORE_TIMEOUT_S >= 2 * 60.0  # at least twice the old limit
    # The slowest lap a race can finish, as the trainer scores it, against no finish, under
    # each limit a no-lap track has had: a run scores a lap that does not finish as its
    # race limit, at least 120 s.
    for limit_s in (60.0, trail.EXPLORE_TIMEOUT_S, trail.EXPLORE_CAP_S):
        score = forever_training.nonfinish_score_ms(limit_s)
        slowest = forever_training.LapResult(
            "candidate", "finish", 1, round(limit_s * 1000) - 1, score
        )
        unfinished = forever_training.LapResult("champion", "episode_timeout", 1, None, score)
        assert slowest.score_ms < unfinished.score_ms, limit_s
    # The cars' own limit never goes past the gym's (that one then ends the race).
    assert trail.race_limit_s(10_000.0, 30.0, trail.EXPLORE_CAP_S) is None


def test_a_lap_on_a_long_trail_is_no_longer_cut_off_at_a_minute(tmp_path: Path) -> None:
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    # A trail of 2.9 km, and a finish at 2.8 km: at 40 m/s a lap of 70 s.
    _straight_trail(folder, 2_900.0)
    gym = StraightGym(checkpoint_at=1e9, finish_at=2_800.0)
    car = _car(_on_track(tmp_path, track), tmp_path, gym, log=lambda _text: None)
    steps = _race(car)
    assert steps[-1].terminated and steps[-1].reason == "finish"
    assert steps[-1].frame.race_time_ms == pytest.approx(70_000, abs=100)
    # Under the old limit the same race was ended at a minute, short of the finish.
    old_config = dataclasses.replace(
        _on_track(tmp_path, track),
        episode=dataclasses.replace(car.config.episode, timeout_s=60.0),
    )
    old = _car(old_config, tmp_path, StraightGym(checkpoint_at=1e9, finish_at=2_800.0),
               name="car-2", log=lambda _text: None)  # fmt: skip
    cut = _race(old)
    assert cut[-1].truncated and cut[-1].reason == "episode_timeout"
    assert not cut[-1].info.get("frontier_time_up")
    assert cut[-1].frame.position[2] < 2_500.0


def test_a_no_lap_race_limit_is_120_s_on_a_short_map_and_grows_with_the_trail() -> None:
    cap = trail.EXPLORE_CAP_S
    # A track made before keeps the gym's own limit (60 or 120 s): the cars set none.
    assert trail.race_limit_s(20.0, 6.0, 120.0) is None
    assert trail.race_limit_s(500.0, 6.0, 60.0) is None
    # A short map's line: 120 s, as before.
    assert trail.race_limit_s(0.0, 6.0, cap) == trail.EXPLORE_TIMEOUT_S
    assert trail.race_limit_s(40.0, 6.0, cap) == trail.EXPLORE_TIMEOUT_S
    # A long one: one and a half times the line, the time past its end, and 30 s more.
    assert trail.race_limit_s(200.0, 6.0, cap) == pytest.approx(336.0)
    assert trail.race_limit_s(400.0, 6.0, cap) is None  # past the gym's: that one ends it
    # How long the trail took: as recorded, else its length at 10 m/s (the stub: 2.4 s).
    timed = trail.TrailState(1, trail.TrailKey(), 900.0, "car", "", race_s=40.0)
    assert trail.trail_seconds(timed, 900.0) == 40.0
    assert trail.trail_seconds(dataclasses.replace(timed, race_s=None), 900.0) == 90.0
    assert trail.trail_seconds(None, trail.SEED_LENGTH_M) == pytest.approx(2.4)
    # The time is kept in trail.json, and a record without one (or with an odd one) has none.
    assert trail.TrailState.from_json(timed.to_json()) == timed
    for odd in (None, -1.0, True, "40", float("nan")):
        record = timed.to_json() | {"race_s": odd}
        assert trail.TrailState.from_json(record).race_s is None, odd
    assert "race_s" not in dataclasses.replace(timed, race_s=None).to_json()


def test_a_race_that_becomes_the_trail_records_how_long_it_took(tmp_path: Path) -> None:
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    car = _car(_on_track(tmp_path, track), tmp_path, StraightGym(), log=lambda _text: None)
    steps = _race(car)  # from the stub, on until its time past the end is up
    state = trail.read_state(folder)
    assert state is not None and state.version == 1 and state.race_s is not None
    # Its line ends a moment before the car last went well: before the race's own end.
    assert 0.0 < state.race_s < steps[-1].frame.race_time_ms / 1000
    assert state.race_s == pytest.approx(state.length_m / 40.0, abs=0.5)


def test_a_no_lap_league_on_a_long_map_races_on_to_its_finish(tmp_path: Path) -> None:
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    said: list[str] = []
    # A trail of 7.1 km whose race took 180 s, and a finish at 7 km: at 40 m/s a lap of
    # 175 s, which a race of at most 120 s could never reach.
    _straight_trail(folder, 7_100.0, race_s=180.0)
    gym = StraightGym(checkpoint_at=1e9, finish_at=7_000.0)
    car = _car(_on_track(tmp_path, track), tmp_path, gym, log=said.append)
    steps = _race(car)
    assert steps[-1].terminated and steps[-1].reason == "finish"
    assert steps[-1].frame.race_time_ms == pytest.approx(175_000, abs=100)
    frontier_s = car.frontier_limit_steps * car.period_s
    assert car.race_limit_ms == round((1.5 * 180.0 + frontier_s + 30.0) * 1000)
    assert any("Races on this line last up to about" in line for line in said)
    # The same trail recorded as taking 40 s: the race is ended at 120 s, as on a short
    # map, by the car itself (the gym's own limit is 600 s).
    other = _explore_track(tmp_path, "x-quick")
    _straight_trail(tmp_path / "tracks" / other.id, 7_100.0, race_s=40.0)
    quick = _car(
        _on_track(tmp_path, other), tmp_path, StraightGym(checkpoint_at=1e9, finish_at=7_000.0),
        name="car-2", log=lambda _text: None,
    )  # fmt: skip
    cut = _race(quick)
    assert quick.race_limit_ms == 120_000
    assert cut[-1].truncated and cut[-1].reason == "episode_timeout"
    assert cut[-1].info["race_time_up"] and cut[-1].info["needs_reset"]
    assert cut[-1].frame.race_time_ms == pytest.approx(120_000, abs=100)


# --------------------------------------------------------------------------------------
# Item 6: the fall rule of a new lap-made track
# --------------------------------------------------------------------------------------


def _flat_lap(length: int = 300) -> track_builder.LapTrace:
    positions = np.array([(float(x), 5.0, 0.0) for x in range(0, length + 1)], dtype=np.float64)
    return track_builder.LapTrace(
        "HillUid_1", positions, np.zeros(len(positions), dtype=np.int64), 31_500
    )


def _plunge_lap() -> track_builder.LapTrace:
    """200 m on a deck 45 m up, a sheer fall onto the road below, 200 m more."""

    top = [(float(x), 50.0, 0.0) for x in range(0, 201)]
    fall = [(200.0, 50.0 - float(y), 0.0) for y in range(1, 41)]
    low = [(float(x), 10.0, 0.0) for x in range(201, 401)]
    positions = np.asarray(top + fall + low, dtype=np.float64)
    return track_builder.LapTrace(
        "HillUid_1", positions, np.zeros(len(positions), dtype=np.int64), 30_000
    )


def _add(tmp_path: Path, trace: track_builder.LapTrace, track_id: str, **kwargs: Any) -> Any:
    lines: list[str] = []
    map_file = tmp_path / "Hill Climb.Map.Gbx"
    map_file.write_bytes(b"map bytes")
    track = track_builder.add_track_from_trace(
        trace, tracks_root=tmp_path / "project" / "tracks", project_root=tmp_path / "project",
        map_path=map_file, progress=load_config(CHECK_CONFIG).progress, track_id=track_id,
        log=lines.append, **kwargs,
    )  # fmt: skip
    return track, lines


def test_a_lines_own_drop_is_measured_across_the_ground() -> None:
    flat = np.column_stack((np.arange(0.0, 400.0, 4.0), np.full(100, 5.0), np.zeros(100)))
    assert track_builder.line_drop_m(flat) == 0.0
    assert track_builder.fall_below_for(flat) == (25.0, 0.0)
    # A long gentle slope is no drop: 1 m down in every 10 m along.
    slope = flat.copy()
    slope[:, 1] = 100.0 - slope[:, 0] * 0.1
    assert track_builder.line_drop_m(slope) == pytest.approx(2.4, abs=0.01)
    assert track_builder.fall_below_for(slope)[0] == 25.0
    # A sheer fall counts in full, and the rule is that plus two car lengths ...
    step = flat.copy()
    step[50:, 1] -= 21.5
    assert track_builder.line_drop_m(step) == pytest.approx(21.5)
    assert track_builder.fall_below_for(step) == (28.0, pytest.approx(21.5))
    # ... but never more than 30 m, the most that was near anything tried in a league.
    sheer = flat.copy()
    sheer[50:, 1] -= 40.0
    assert track_builder.line_drop_m(sheer) == pytest.approx(40.0)
    assert track_builder.fall_below_for(sheer) == (30.0, pytest.approx(40.0))
    assert track_builder.FALL_BELOW_MOST_M == 30.0
    # A climb is never a drop.
    assert track_builder.line_drop_m(sheer[::-1]) == 0.0
    assert track_builder.line_drop_m(np.zeros((1, 3))) == 0.0


def test_a_new_lap_made_track_gets_a_fall_rule_from_its_line_never_6_m(tmp_path: Path) -> None:
    track, lines = _add(tmp_path, _flat_lap(), "flat")
    assert track.fall_below_m == 25.0
    assert tracks.read_track(tmp_path / "project" / "tracks", "flat").fall_below_m == 25.0
    # The first two lines are as before; the rule is said after them.
    assert "300 m of road" in lines[0] and "100.0% of the way" in lines[1]
    assert any("more than 25 m under the line" in line for line in lines)
    plunge, said = _add(tmp_path, _plunge_lap(), "plunge")
    assert plunge.fall_below_m == 30.0  # the line drops 40 m: the most a track gets
    assert any("drops up to 40 m within 24 m" in line for line in said)
    assert any("more than 30 m under the line" in line and "from 25 to 30 m" in line
               for line in said)  # fmt: skip
    # A value given is kept, and None still means no rule.
    given, _ = _add(tmp_path, _flat_lap(), "given", fall_below_m=12.0)
    assert given.fall_below_m == 12.0
    none, told = _add(tmp_path, _flat_lap(), "none", fall_below_m=None)
    assert none.fall_below_m is None and any("no fall rule" in line for line in told)
    with pytest.raises(TrackError, match="fall_below_m"):
        _add(tmp_path, _flat_lap(), "bad", fall_below_m="six")
    assert not (tmp_path / "project" / "tracks" / "bad").exists()


def test_the_map_scan_sets_its_fall_rule_from_the_line_unless_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(ml, "command_scan", lambda args: seen.append(args) or 0)
    assert ml.main(["scan", "--map", "x.Map.Gbx", "--name", "n"]) == 0
    assert seen[-1].fall_below is None  # set from the line (at least 25 m)
    ml.main(["scan", "--map", "x.Map.Gbx", "--name", "n", "--fall-below", "30"])
    assert seen[-1].fall_below == 30.0


# --------------------------------------------------------------------------------------
# Item 7: a lap given as a replay or input file ends inside the finish, as a captured one
# --------------------------------------------------------------------------------------


def _disc(centre: tuple[float, float, float], axis: int, radius: float = 13.0) -> Any:
    """A finish trigger: a flat disc facing along ``axis``, as a fan of triangles."""

    ring = []
    for step in range(12):
        angle = 2 * np.pi * step / 12
        offset = [0.0, 0.0, 0.0]
        offset[(axis + 1) % 3] = radius * float(np.cos(angle))
        offset[(axis + 2) % 3] = radius * float(np.sin(angle))
        ring.append([centre[i] + offset[i] for i in range(3)])
    vertices = np.array([list(centre), *ring], dtype=np.float64)
    triangles = np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)], dtype=np.int64)
    return vertices, triangles


def test_replaying_a_lap_reads_the_maps_finish_while_the_map_is_open(tmp_path: Path) -> None:
    tickgym = pytest.importorskip("tickgym")
    map_file = tmp_path / "x.Map.Gbx"
    map_file.write_bytes(b"map")
    vertices, triangles = _disc((8.0, 1.0, 2.0), axis=0)

    class Sample:
        def __init__(self, tick: int) -> None:
            self.finished = tick >= 6
            self.vehicle = SimpleNamespace(position=(float(max(tick, 0)), 1.0, 2.0))
            self.race = SimpleNamespace(checkpoints_taken=0, race_time_ms=tick * 10)

    class Gym:
        def __init__(self, waypoints: list[Any]) -> None:
            self.map = SimpleNamespace(map_uid="Uid_1", lap_count=2, waypoints=waypoints)
            self.tick = -1

        @property
        def next_tick(self) -> int:
            return self.tick + 1

        def reset(self, seed: int = 0) -> Sample:
            return Sample(self.tick)

        def step(self, ticks: int, actions: Any) -> Sample:
            self.tick += 1
            return Sample(self.tick)

        def close(self) -> None:
            pass

    def client(gym: Gym) -> Any:
        session = SimpleNamespace(connect=lambda groups: gym, close=lambda: None)
        return SimpleNamespace(open_map=lambda path: session)

    finish = SimpleNamespace(
        kind=tickgym.WaypointKind.FINISH, vertices=vertices.tolist(), triangles=triangles.tolist()
    )
    checkpoint = SimpleNamespace(
        kind=tickgym.WaypointKind.CHECKPOINT, vertices=[[0.0, 0.0, 0.0]] * 3,
        triangles=[[0, 1, 2]],
    )  # fmt: skip
    lap = (tickgym.Action.accelerate(0),)
    trace = track_builder.replay_lap(map_file, lap, client=client(Gym([checkpoint, finish])))
    assert trace.finish_ms == 60 and trace.finish_zone is not None
    assert np.allclose(trace.finish_zone.vertices, vertices)
    assert trace.finish_zone.triangles.tolist() == triangles.tolist()
    assert trace.finish_zone.crossings == 2  # a two-lap map
    # A map that shows no finish (or a gym that says nothing of its map) gives none.
    assert track_builder.replay_lap(map_file, lap, client=client(Gym([]))).finish_zone is None
    plain = Gym([])
    del plain.map.waypoints
    assert track_builder.replay_lap(map_file, lap, client=client(plain)).finish_zone is None


def _add_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trace: track_builder.LapTrace, track_id: str
) -> tuple[Track, list[str], Centerline]:
    """Add a track as ``track-add --lap <replay>`` does, with the replay's lap ``trace``."""

    monkeypatch.setattr(track_builder, "replay_lap", lambda *args, **kwargs: trace)
    map_file = tmp_path / "Hill Climb.Map.Gbx"
    map_file.write_bytes(b"map bytes")
    lap_file = tmp_path / "My PB.Replay.Gbx"
    lap_file.write_bytes(b"replay")
    lines: list[str] = []
    track = track_builder.add_track(
        tracks_root=tmp_path / "project" / "tracks", project_root=tmp_path / "project",
        map_path=map_file, lap_inputs_path=lap_file, progress=load_config(CHECK_CONFIG).progress,
        track_id=track_id, actions=("the lap",), log=lines.append,
    )  # fmt: skip
    return track, lines, Centerline.from_csv(tmp_path / "project" / track.centerline)


def test_a_track_added_from_a_replay_ends_in_the_middle_of_the_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A finish across the road that the lap crosses 1 m inside its edge, 12 m to the side
    # of its middle.
    vertices, triangles = _disc((0.0, 5.0, 10.0), axis=0)
    x = np.linspace(400.0, 0.0, 401)
    positions = np.column_stack((x, np.full_like(x, 5.0), np.full_like(x, -2.0)))
    labels = np.zeros(len(x), dtype=np.int64)
    trace = track_builder.LapTrace(
        "HillUid_1", positions, labels, 20_000, finish_zone=FinishZone(vertices, triangles)
    )
    _track, lines, line = _add_replay(tmp_path, monkeypatch, trace, "replayed")
    assert any("ends in the middle of the finish it reached" in text for text in lines)
    run_out = round(track_builder.FINISH_RUNOUT_M / track_builder.LINE_SPACING_M)
    assert line.points[-1 - run_out].tolist() == pytest.approx([0.0, 5.0, 10.0])
    assert line.points[-1].tolist() == pytest.approx([-30.0, 5.0, 10.0])
    # Without the finish (as a replay made its line before) it ended where the lap did.
    same = dataclasses.replace(trace, finish_zone=None)
    _track, said, plain = _add_replay(tmp_path, monkeypatch, same, "as-before")
    assert not any("finish it reached" in text for text in said)
    assert plain.points[-1 - run_out].tolist() == pytest.approx([0.0, 5.0, -2.0])


def test_a_replayed_lap_that_a_line_into_the_finish_does_not_follow_still_makes_a_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A finish beside the end of a short straight, facing sideways, that the lap clips at
    # its edge, 12 m short of its middle: led there, the line runs on 12 m further than the
    # lap went (96 % of it). The lap still makes the line it made before the finish was read.
    vertices, triangles = _disc((0.0, 5.0, 12.0), axis=2)
    x = np.linspace(300.0, 12.0, 289)
    z = np.where(x < 60.0, (60.0 - x) * 0.18, 0.0)
    positions = np.column_stack((x, np.full_like(x, 5.0), z))
    trace = track_builder.LapTrace(
        "HillUid_1", positions, np.zeros(len(x), dtype=np.int64), 20_000,
        finish_zone=FinishZone(vertices, triangles),
    )  # fmt: skip
    track, lines, line = _add_replay(tmp_path, monkeypatch, trace, "clipped")
    assert any("did not follow the lap closely enough" in text for text in lines)
    plain, _ = track_builder.build_reward_line(positions, trace.checkpoints)
    assert np.allclose(line.points, plain, atol=1e-5)
    assert tracks.read_track(tmp_path / "project" / "tracks", "clipped") == track
    # A lap captured in the game, and a map scan, always had the finish: the same lap from
    # them is still refused (the panel then offers to record again), and leaves nothing.
    for source in (track_builder.LIVE_SOURCE_KIND, "map_scan_v1"):
        with pytest.raises(TrackError, match="does not follow its own lap"):
            track_builder.add_track_from_trace(
                trace, tracks_root=tmp_path / "project" / "tracks",
                project_root=tmp_path / "project", map_path=tmp_path / "Hill Climb.Map.Gbx",
                progress=load_config(CHECK_CONFIG).progress, track_id="captured",
                source_kind=source, finish_zone=trace.finish_zone, log=lambda _text: None,
            )  # fmt: skip
        assert not (tmp_path / "project" / "tracks" / "captured").exists()


# --------------------------------------------------------------------------------------
# Item 22: lines with checkpoint numbers follow a car that takes a checkpoint early
# --------------------------------------------------------------------------------------


def test_a_track_can_carry_its_own_checkpoint_tolerance(tmp_path: Path) -> None:
    base = Track(
        id="hill-climb", name="Hill Climb", map_path=tmp_path / "Hill Climb.Map.Gbx",
        map_uid="HillUid_1", centerline="tracks/hill-climb/centerline.csv",
    )  # fmt: skip
    assert "checkpoint_regression_tolerance" not in base.to_json()  # old records unchanged
    assert Track.from_json(base.to_json()).checkpoint_regression_tolerance is None
    config = load_config(GYM_CONFIG)
    assert tracks.apply_track(config, base).progress.checkpoint_regression_tolerance == 0
    numbered = dataclasses.replace(base, checkpoint_regression_tolerance=1)
    assert numbered.to_json()["checkpoint_regression_tolerance"] == 1
    assert Track.from_json(numbered.to_json()) == numbered
    applied = tracks.apply_track(config, numbered)
    assert applied.progress.checkpoint_regression_tolerance == 1
    assert (
        dataclasses.replace(applied.progress, checkpoint_regression_tolerance=0)
        == tracks.apply_track(config, base).progress
    )  # nothing else changes
    record = numbered.to_json() | {"checkpoint_regression_tolerance": 2.0}
    assert Track.from_json(record).checkpoint_regression_tolerance == 2
    for bad in (-1, 4, 1.5, True, "1"):
        with pytest.raises(TrackError, match=r"checkpoint_regression_tolerance|number"):
            Track.from_json(numbered.to_json() | {"checkpoint_regression_tolerance": bad})


def test_new_tracks_with_numbered_lines_get_the_tolerance_and_others_do_not(
    tmp_path: Path,
) -> None:
    numbered = _flat_lap()
    labels = (numbered.positions[:, 0] >= 150.0).astype(np.int64)
    numbered = dataclasses.replace(numbered, checkpoints=labels)
    track, lines = _add(tmp_path, numbered, "numbered")
    assert track.checkpoint_regression_tolerance == 1
    assert any("carries checkpoint numbers" in line for line in lines)
    run = tracks.apply_track(load_config(CHECK_CONFIG), track)
    assert run.progress.checkpoint_regression_tolerance == 1
    # A lap captured in the game carries no checkpoint numbers: as before.
    plain, said = _add(tmp_path, _flat_lap(), "plain")
    assert plain.checkpoint_regression_tolerance is None
    assert not any("checkpoint numbers" in line for line in said)
    # A no-lap trail carries them as soon as it takes a checkpoint.
    assert _explore_track(tmp_path).checkpoint_regression_tolerance == 1


def test_with_the_tolerance_a_checkpoint_taken_early_no_longer_freezes_progress() -> None:
    # A line 400 m along x whose lap took its checkpoint at 200 m; this car takes it 40 m
    # sooner (a shorter way through, as a faster route often is).
    marks = np.arange(0.0, 401.0, 4.0)
    points = np.column_stack((marks, np.full_like(marks, 5.0), np.zeros_like(marks)))
    line = Centerline(points, (marks >= 200.0).astype(np.int64))
    progress = load_config(CHECK_CONFIG).progress
    assert progress.checkpoint_regression_tolerance == 0

    def drive(tolerance: int) -> tuple[float, int]:
        tracker = OrderedProgressTracker(
            line, dataclasses.replace(progress, checkpoint_regression_tolerance=tolerance)
        )
        arc, rejected = 0.0, 0
        for x in np.arange(0.0, 300.0, 2.0):
            seen = tracker.update((float(x), 5.0, 0.0), int(x >= 160.0))
            arc, rejected = float(seen.arc_length_m), rejected + bool(seen.jump_rejected)
        return arc, rejected

    frozen_at, refused = drive(0)
    assert frozen_at < 165.0 and refused > 50  # the rest of the race earns nothing
    followed_to, none = drive(1)
    assert followed_to == pytest.approx(298.0, abs=1.0) and none == 0


# --------------------------------------------------------------------------------------
# Item 23: the map scan with more than 7 checkpoints
# --------------------------------------------------------------------------------------


def _brute_force(between: np.ndarray) -> float:
    count = between.shape[1] - 2
    best = math.inf
    for order in itertools.permutations(range(count)):
        at, total = 0, 0.0
        for index in order:
            total += between[at, index + 1]
            at = index + 1
        best = min(best, total + between[at, count + 1])
    return best


def test_the_cheapest_order_is_exact() -> None:
    rng = np.random.default_rng(7)
    for count in range(0, 9):
        between = rng.uniform(1.0, 100.0, size=(count + 1, count + 2))
        order, total = ml.cheapest_order(between)
        assert order is not None and sorted(order) == list(range(count))
        assert total == pytest.approx(_brute_force(between))
        at, again = 0, 0.0
        for index in order:
            again, at = again + between[at, index + 1], index + 1
        assert again + between[at, count + 1] == pytest.approx(total)
    # 15 checkpoints along a road, listed out of order; going back costs twice as much.
    places = rng.permutation(np.arange(1.0, 16.0) * 20.0)
    stops = np.concatenate(([0.0], places, [400.0]))
    gap = stops[None, :] - stops[:-1, None]
    between = np.where(gap >= 0, gap, -2.0 * gap)
    order, total = ml.cheapest_order(between)
    assert order is not None and [places[index] for index in order] == sorted(places)
    assert total == pytest.approx(400.0)
    assert ml.nearest_first_order(between)[0] == order  # (here the guess is right too)
    # No way through: none.
    blocked = between.copy()
    blocked[:, -1] = np.inf
    assert ml.cheapest_order(blocked) == (None, math.inf)


def _many_checkpoints(count: int) -> tuple[list[Any], list[Any]]:
    """A straight road with ``count`` checkpoints along it, listed by the map in a jumbled
    order (as a map's listing need not follow the road), and a finish at its end."""

    slabs = [(0, 400, 0, 24, 10.0, 1)]
    spacing = 300.0 / count
    places = [30.0 + spacing * index for index in range(count)]
    jumbled = list(np.random.default_rng(3).permutation(places))
    targets = [box(x, x + 2, 0, 24, "checkpoint") for x in jumbled]
    return slabs, [*targets, box(370, 374, 0, 24, "finish")]


def test_a_map_with_more_than_7_checkpoints_is_planned_in_the_roads_order() -> None:
    slabs, targets = _many_checkpoints(9)
    surface = ml.scan(world(slabs), (10.0, 10.5, 12.0), (-50.0, 400.0, -50.0, 400.0),
                      lambda _text: None)  # fmt: skip
    ml.place_targets(surface, targets)
    said: list[str] = []
    path, labels = ml.plan(surface, targets, 0, said.append)
    positions, counts = ml.to_positions(surface, path, labels)
    length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    assert length < 400.0  # straight down the road, never back
    taken = [point[0] for point in ml.checkpoint_order(positions, counts)]
    assert len(taken) == 9 and taken == sorted(taken)
    assert ml.order_is_searched(targets)


@pytest.mark.parametrize(("count", "written"), [(9, True), (16, False)])
def test_an_order_is_saved_only_when_every_order_was_weighed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, written: bool
) -> None:
    slabs, targets = _many_checkpoints(count)

    def scan_map(map_path: Path, log: Any) -> Any:
        surface = ml.scan(world(slabs), (10.0, 10.5, 12.0), (-50.0, 400.0, -50.0, 400.0), log)
        ml.place_targets(surface, targets)
        return "Uid_1", surface, targets

    monkeypatch.setattr(ml, "scan_map", scan_map)
    said: list[str] = []
    assert ml.write_order_for(tmp_path / "x.Map.Gbx", tmp_path, said.append) is written
    order_file = tmp_path / "order.json"
    assert order_file.exists() is written
    if written:
        points = json.loads(order_file.read_text(encoding="utf-8"))["checkpoints"]
        assert len(points) == count and [p[0] for p in points] == sorted(p[0] for p in points)
    else:
        assert any("more than 15 checkpoints" in line for line in said)


# --------------------------------------------------------------------------------------
# Item 24: the no-lap order rule stays given up once the trail shows the order wrong, and
# comes back on for a trail that only skipped ahead (a possible dead end)
# --------------------------------------------------------------------------------------


class GatesGym(StraightGym):
    """A straight road (+z) with two checkpoints across it, group 0 at 100 m and group 1
    at 200 m, and a finish at 700 m; the map says where they are."""

    def __init__(self) -> None:
        super().__init__(checkpoint_at=100.0)
        tickgym = pytest.importorskip("tickgym")

        def plate(z: float, kind: Any, group: int) -> Any:
            corners = [(-16.0, 6.0, z), (16.0, 6.0, z), (16.0, 14.0, z), (-16.0, 14.0, z)]
            return SimpleNamespace(
                kind=kind, group_id=group, id=10 + group, vertices=corners,
                triangles=[(0, 1, 2), (0, 2, 3)],
            )  # fmt: skip

        checkpoint = tickgym.WaypointKind.CHECKPOINT
        self.map = SimpleNamespace(
            map_uid=TMRL_TRAIN_UID,
            lap_count=1,
            waypoints=[
                plate(100.0, checkpoint, 0),
                plate(200.0, checkpoint, 1),
                plate(700.0, tickgym.WaypointKind.FINISH, 2),
            ],
        )

    def _sample(self) -> Any:
        sample = super()._sample()
        sample.race.checkpoints_taken = int(self.z >= 100.0) + int(self.z >= 200.0)
        return sample


def _gate(x: float) -> Any:
    return np.array([[x, 0.0, 0.0]]), np.array([[x + 4.0, 6.0, 20.0]])


def test_only_a_trail_that_gets_back_to_a_skipped_checkpoint_shows_the_order_wrong() -> None:
    # Skipping ahead disproves nothing: it is what a correct order is there to stop (on
    # Vacanza cars fell onto the LAST checkpoint and could reach no other from there).
    assert not trail.order_disproven([0, 1, 2], (0, 1, 2))
    assert not trail.order_disproven([2], (0, 1, 2))  # a fall onto the last one
    assert not trail.order_disproven([0, 2, 3], (0, 1, 2, 3))  # and on from there
    assert trail.order_disproven([0, 2, 3, 1], (0, 1, 2, 3))  # back to the skipped one
    assert trail.order_disproven([1, 0], (0, 1, 2))
    assert not trail.order_disproven([1, 0], None)

    def targets(order: tuple[int, ...] | None) -> trail.Targets:
        return trail.Targets(checkpoints=(_gate(100.0), _gate(200.0), _gate(300.0)), order=order)

    x = np.arange(0.0, 351.0, 4.0)
    points = np.column_stack((x, np.ones_like(x), np.full_like(x, 5.0)))
    labels = (x >= 102.0).astype(np.int64) + (x >= 202.0) + (x >= 302.0)
    assert trail.line_sequence(points, labels, targets(None)) == [0, 1, 2]
    assert not trail.trail_disproves_order(points, labels, targets((0, 1, 2)))
    assert trail.trail_disproves_order(points, labels, targets((1, 0, 2)))
    assert not trail.trail_disproves_order(points, labels, targets(None))
    assert not trail.trail_disproves_order(points, labels, None)
    # A trail that has taken one checkpoint so far may have fallen onto it: no proof.
    first = x < 150.0
    assert not trail.trail_disproves_order(points[first], labels[first], targets((2, 0, 1)))
    assert not trail.trail_disproves_order(points[:0], labels[:0], targets((2, 0, 1)))


def test_where_two_checkpoints_lie_close_together_a_doubt_is_decided_for_the_order() -> None:
    # Two checkpoints 2 m apart, and a smoothed line whose count rises only once it is in
    # the second of them: the nearest guess says it took that one first.
    close = (_gate(100.0), _gate(106.0), _gate(300.0))
    x = np.arange(0.0, 351.0, 4.0)
    points = np.column_stack((x, np.ones_like(x), np.full_like(x, 5.0)))
    labels = (x >= 108.0).astype(np.int64) + (x >= 112.0) + (x >= 302.0)
    assert trail.line_sequence(points, labels, trail.Targets(checkpoints=close)) == [1, 0, 2]
    for order in ((0, 1, 2), (1, 0, 2)):
        known = trail.Targets(checkpoints=close, order=order)
        assert trail.line_sequence(points, labels, known) == list(order)
        assert not trail.trail_disproves_order(points, labels, known)
    # What the race itself recorded (with the simulator's word) is believed over the line,
    # where it fits the line; a record that does not is set aside.
    known = trail.Targets(checkpoints=close, order=(0, 1, 2))
    assert trail.trail_disproves_order(points, labels, known, sequence=(1, 0, 2))
    assert not trail.trail_disproves_order(points, labels, known, sequence=(0, 1, 2))
    for unfit in ((1, 0), (1, 1, 2), (1, 0, 7)):
        assert not trail.trail_disproves_order(points, labels, known, sequence=unfit)


def test_a_trail_records_the_checkpoints_its_race_took() -> None:
    key = trail.TrailKey(False, 2, 10.0, None)
    state = trail.TrailState(3, key, 120.0, "car-1", "2026-11-27T00:00:00+00:00", (1, 0))
    assert state.to_json()["sequence"] == [1, 0]
    assert trail.TrailState.from_json(state.to_json()) == state
    # A trail recorded before this has none, and its record is written as before.
    older = dataclasses.replace(state, sequence=None)
    assert "sequence" not in older.to_json()
    assert trail.TrailState.from_json(older.to_json()) == older
    # A record that cannot be read as groups is set aside; the trail itself still reads.
    for bad in ("1,0", [1, "0"], [1, -1], [True], {"0": 1}):
        assert trail.TrailState.from_json(state.to_json() | {"sequence": bad}).sequence is None


def _order_file(folder: Path, *zs: float) -> None:
    (folder / trail.ORDER_FILE).write_text(
        json.dumps({"checkpoints": [[0.0, 10.0, z] for z in zs]}), encoding="utf-8"
    )


def _let_order_go(car: Any) -> None:
    """As if the league's trail had stood still for longer than the order is kept to."""

    record = car.trail_dir / trail.TRAIL_FILE
    old = record.stat().st_mtime - trail.ORDER_PATIENCE_S - 5.0
    os.utime(record, (old, old))
    car._born_s -= trail.ORDER_PATIENCE_S + 5.0


def _wall_race(car: Any, wall_at: float) -> list[Any]:
    """A race whose car stops at a wall ``wall_at`` metres along the road."""

    gym = car._require_gym()
    gym.wall_at = wall_at
    try:
        return _race(car)
    finally:
        gym.wall_at = None


def test_a_trail_that_only_skipped_ahead_gets_the_orders_protection_back(
    tmp_path: Path,
) -> None:
    # order.json says the road takes the checkpoint at 200 m first. Whether that is right
    # (and the one at 100 m is a dead end, as the fall onto Vacanza's last checkpoint was)
    # or wrong, nothing can tell until a trail gets back to the one it skipped.
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    _order_file(folder, 200.0, 100.0)
    said: list[str] = []
    car = _car(_on_track(tmp_path, track), tmp_path, GatesGym(), log=said.append)
    assert car._compass.targets.order == (1, 0)
    steps = _race(car)
    assert steps[-1].info.get("wrong_checkpoint") and steps[-1].frame.position[2] < 110.0
    # The league stands still, the order is let go, and a race that takes the checkpoint
    # at 100 m and gets no further (it stops at a wall at 150 m) becomes the trail.
    _let_order_go(car)
    stopped = _wall_race(car, 150.0)
    assert not any(step.info.get("wrong_checkpoint") for step in stopped)
    state = trail.read_state(folder)
    assert state is not None and state.key.checkpoints == 1 and state.by == "car-1"
    assert state.sequence == (0,)  # as the race took them, kept with the trail
    # The trail has moved: the order is kept to again (as up to download 0.5), and a race
    # that follows the trail to that checkpoint is ended there, pushed off it.
    steps = _race(car)
    assert not car._order_disproven and car._keep_order
    assert steps[-1].info.get("wrong_checkpoint") and steps[-1].frame.position[2] < 110.0
    assert not any("order file has the road's order wrong" in line for line in said)
    # So also for a car started afresh on that trail.
    again = _car(_on_track(tmp_path, track), tmp_path, GatesGym(), name="car-2",
                 log=lambda _text: None)  # fmt: skip
    assert _race(again)[-1].info.get("wrong_checkpoint")


def test_a_trail_that_shows_the_order_wrong_keeps_the_order_rule_off(tmp_path: Path) -> None:
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    _order_file(folder, 200.0, 100.0)  # wrong: the road takes the one at 100 m first
    said: list[str] = []
    car = _car(_on_track(tmp_path, track), tmp_path, GatesGym(), log=said.append)
    # While the league stands still a race gets through both checkpoints (it stops at a
    # wall at 250 m) and becomes the trail: it got to the checkpoint at 200 m after the
    # one at 100 m, so the one at 100 m was no dead end.
    _let_order_go(car)
    stopped = _wall_race(car, 250.0)
    assert int(stopped[-1].frame.checkpoint_count) == 2
    state = trail.read_state(folder)
    assert state is not None and state.key.checkpoints == 2 and state.sequence == (0, 1)
    # The trail has just moved, and still the order is not kept to: every car follows that
    # trail through those checkpoints, and none is ended for it.
    steps = _race(car)
    assert car._order_disproven and not car._keep_order
    assert not any(step.info.get("wrong_checkpoint") for step in steps)
    assert int(steps[-1].frame.checkpoint_count) == 2
    assert any("order file has the road's order wrong" in line for line in said)
    # Nor after a restart: a new car on that trail lets the order go from its first race.
    again = _car(_on_track(tmp_path, track), tmp_path, GatesGym(), name="car-2",
                 log=lambda _text: None)  # fmt: skip
    assert again._order_disproven
    assert not any(step.info.get("wrong_checkpoint") for step in _race(again))


def test_a_trail_that_keeps_the_order_keeps_its_protection(tmp_path: Path) -> None:
    track = _explore_track(tmp_path)
    folder = tmp_path / "tracks" / track.id
    _order_file(folder, 100.0, 200.0)  # right
    car = _car(_on_track(tmp_path, track), tmp_path, GatesGym(), log=lambda _text: None)
    _straight_trail(folder, 140.0, gate_at=100.0)
    car.reset()
    assert not car._order_disproven and car._keep_order
    # The order is still let go after the league has stood still, as before.
    _let_order_go(car)
    car._terminal_sealed = True
    car.reset()
    assert not car._order_disproven and not car._keep_order


# --------------------------------------------------------------------------------------
# 2026-11-30: a line from the player's lap marks every checkpoint (5 - Mania Plastic Park,
# where cars went round 2 of 4 checkpoints, were paid to the end and never finished)
# --------------------------------------------------------------------------------------


def _gates(*xs: float, z: float = 0.0) -> list[Any]:
    """Checkpoints across a road along x: one trigger box 2 m deep at each x."""

    from tmrl_speedrun.lap_recorder import CheckpointBoxes

    return [
        CheckpointBoxes(np.array([[x - 1.0, 0.0, z - 8.0]]), np.array([[x + 1.0, 10.0, z + 8.0]]))
        for x in xs
    ]


def test_a_recorded_lap_counts_each_checkpoint_it_goes_through() -> None:
    positions = np.array([(float(x), 5.0, 0.0) for x in range(0, 301, 3)])
    counts = track_builder.checkpoint_counts(positions, _gates(100.5, 200.0))
    assert counts is not None
    x = positions[:, 0]
    assert counts[x < 98.0].max() == 0
    assert set(counts[(x > 103.0) & (x < 197.0)].tolist()) == {1}
    assert counts[-1] == 2
    # The order is the lap's, whatever order the map lists its checkpoints in.
    assert np.array_equal(track_builder.checkpoint_counts(positions, _gates(200.0, 100.5)), counts)
    # A move between two packets that passes through a box counts, though neither is in it.
    sparse = np.array([(0.0, 5.0, 0.0), (98.0, 5.0, 0.0), (103.0, 5.0, 0.0), (300.0, 5.0, 0.0)])
    passed = track_builder.checkpoint_counts(sparse, _gates(100.5), margin_m=0.0)
    assert passed is not None and passed.tolist() == [0, 0, 1, 1]
    # A checkpoint the lap did not go through: no counts at all, so the line gets no marks.
    beside = _gates(150.0, z=25.0)
    assert track_builder.checkpoint_counts(positions, _gates(100.5) + beside) is None


def test_a_line_from_the_players_lap_pays_nothing_past_a_checkpoint_gone_round(
    tmp_path: Path,
) -> None:
    lap = _flat_lap()
    counts = track_builder.checkpoint_counts(lap.positions, _gates(100.0, 200.0))
    marked = dataclasses.replace(lap, checkpoints=counts)
    track, lines = _add(tmp_path, marked, "strict", strict_checkpoints=True)
    assert track.checkpoint_regression_tolerance == 0
    assert any("goes round a checkpoint" in line for line in lines)
    line = Centerline.from_csv(tmp_path / "project" / track.centerline)
    x = line.points[:, 0]
    assert set(line.checkpoints[x < 95.0].tolist()) == {1}
    assert set(line.checkpoints[(x > 112.0) & (x < 195.0)].tolist()) == {2}
    assert set(line.checkpoints[(x > 212.0) & (x < 295.0)].tolist()) == {3}

    def drive(track: Track, taken: Any) -> float:
        run = tracks.apply_track(load_config(CHECK_CONFIG), track)
        centerline = Centerline.from_csv(tmp_path / "project" / track.centerline)
        tracker = OrderedProgressTracker(centerline, run.progress)
        arc = 0.0
        for at in np.arange(0.0, 300.0, 2.0):
            arc = float(tracker.update((float(at), 5.0, 0.0), taken(at)).arc_length_m)
        return arc

    assert drive(track, lambda at: int(at >= 100) + int(at >= 200)) == pytest.approx(298, abs=2)
    # Round the first checkpoint, or the second: paid no further than just past the second.
    assert drive(track, lambda at: int(at >= 200)) <= 216.0
    assert drive(track, lambda at: int(at >= 100)) <= 216.0
    # The first taken 40 m early (a shorter way through it): still followed to the end.
    assert drive(track, lambda at: int(at >= 60) + int(at >= 200)) == pytest.approx(298, abs=2)
    # The same lap's line as other numbered lines are made: round the first, paid to the end.
    lenient, _ = _add(tmp_path, marked, "lenient")
    assert lenient.checkpoint_regression_tolerance == 1
    assert drive(lenient, lambda at: int(at >= 200)) == pytest.approx(298, abs=2)
