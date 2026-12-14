"""Tracks: one map per run, and reward lines made from one driven lap."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun import track_builder, tracks
from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_training import RUN_FILE, write_run_config
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.protocol import map_uid_fingerprint
from tmrl_speedrun.tickgym_environment import (
    DEFAULT_STEERING,
    TickGymSettings,
    read_run_backend,
)
from tmrl_speedrun.tracks import Track, TrackError

ROOT = Path(__file__).resolve().parents[1]
CALM_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
MAP_UID = "TestMapUid_0123456789abcdef"


def _load_tool(name: str, alias: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _track(tmp_path: Path, track_id: str = "hill-climb", **changes: Any) -> Track:
    map_file = tmp_path / "maps" / "Hill Climb.Map.Gbx"
    map_file.parent.mkdir(parents=True, exist_ok=True)
    map_file.write_bytes(b"map")
    values: dict[str, Any] = {
        "id": track_id,
        "name": "Hill Climb",
        "map_path": map_file,
        "map_uid": MAP_UID,
        "centerline": f"tracks/{track_id}/centerline.csv",
        "length_m": 1234.5,
        "pb_seconds": 61.25,
        "episode_timeout_s": 150.0,
        "reference_time_s": 75.0,
        "source": "tick_input_replay",
    }
    return Track(**{**values, **changes})


# ------------------------------------------------------------------------------- records


def test_track_ids_come_from_map_names() -> None:
    assert tracks.track_id_from_name("Hill Climb 2.Map.Gbx") == "hill-climb-2"
    assert tracks.track_id_from_name("  Été_Fall--2024  ") == "t-fall-2024"
    assert tracks.valid_track_id("a-1") and tracks.valid_track_id("tmrl-train")
    for bad in ("", "Hill", "a_b", "-a", "a-", "a--b", "x" * 33):
        assert not tracks.valid_track_id(bad)
    with pytest.raises(TrackError, match="cannot make a track id"):
        tracks.track_id_from_name("???.Map.Gbx")
    assert len(tracks.track_id_from_name("m" * 80)) == tracks.MAX_TRACK_ID_LENGTH


def test_a_track_is_saved_and_read_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr(tracks.Path, "home", lambda: home)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    track = _track(home)
    root = tmp_path / "tracks"
    path = tracks.write_track(root, track)
    saved = json.loads(path.read_text(encoding="utf-8"))
    # No user name in the file: a path under the home folder is stored with ~.
    assert saved["map_path"] == "~/maps/Hill Climb.Map.Gbx"
    assert saved["map_uid_fingerprint"] == map_uid_fingerprint(MAP_UID)
    assert tracks.read_track(root, "hill-climb") == track
    assert [item.id for item in tracks.list_tracks(root)] == ["hill-climb"]

    with pytest.raises(TrackError, match="there is no track 'other'"):
        tracks.read_track(root, "other")
    with pytest.raises(TrackError, match="is not a track id"):
        tracks.read_track(root, "../hill-climb")
    # A record that names another track, or whose fingerprint was edited, is refused.
    (root / "copy").mkdir()
    (root / "copy" / tracks.TRACK_FILE).write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(TrackError, match="describes track 'hill-climb'"):
        tracks.read_track(root, "copy")
    saved["map_uid_fingerprint"] += 1
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(TrackError, match="does not match its map_uid"):
        tracks.read_track(root, "hill-climb")
    assert tracks.list_tracks(root) == []  # broken records are skipped in a listing
    assert tracks.list_tracks(tmp_path / "nothing") == []
    with pytest.raises(TrackError, match="positive number"):
        _track(tmp_path, pb_seconds=0)
    with pytest.raises(TrackError, match="lowercase"):
        _track(tmp_path, "Hill Climb")


def test_a_track_puts_its_map_into_a_recipe(tmp_path: Path) -> None:
    config = load_config(CALM_CONFIG)
    applied = tracks.apply_track(config, _track(tmp_path))
    assert applied.progress.centerline_path == "tracks/hill-climb/centerline.csv"
    assert applied.progress.expected_map_uid_fingerprint == map_uid_fingerprint(MAP_UID)
    assert applied.episode.timeout_s == 150.0
    # Nothing else moves, and a track without a limit keeps the recipe's.
    assert dataclasses.replace(applied, progress=config.progress, episode=config.episode) == config
    unlimited = tracks.apply_track(config, _track(tmp_path, episode_timeout_s=None))
    assert unlimited.episode == config.episode


def test_a_track_can_change_reward_values_of_the_recipe(tmp_path: Path) -> None:
    """A map with a hard start pays more for new ground; the recipe itself stays map-free."""

    config = load_config(CALM_CONFIG)
    track = _track(tmp_path, reward=(("new_max_progress_per_m", 0.1),))
    applied = tracks.apply_track(config, track)
    assert applied.reward.new_max_progress_per_m == 0.1
    assert dataclasses.replace(applied.reward, new_max_progress_per_m=0.01) == config.reward
    assert config.reward.new_max_progress_per_m == 0.01  # the recipe is not touched
    # It is kept in the record, and a track without one writes nothing about reward.
    root = tmp_path / "tracks"
    saved = json.loads(tracks.write_track(root, track).read_text(encoding="utf-8"))
    assert saved["reward"] == {"new_max_progress_per_m": 0.1}
    assert tracks.read_track(root, track.id).reward == track.reward
    assert "reward" not in _track(tmp_path).to_json()
    # Only the recipe's reward settings can be named, and each needs a number.
    with pytest.raises(TrackError, match="are not reward settings"):
        _track(tmp_path, reward=(("speed_bonus", 1.0),))
    for bad in ({"finish": "100"}, {"finish": None}, {"finish": True}, ["finish"]):
        with pytest.raises(TrackError):
            Track.from_json({**saved, "reward": bad})


def test_the_tmrl_train_track_matches_what_the_recipes_carry() -> None:
    """Runs from before tracks load the recipe as it is; the track must say the same."""

    track = tracks.read_track(ROOT / "tracks", tracks.DEFAULT_TRACK_ID)
    assert (ROOT / track.centerline).is_file()
    assert Centerline.from_csv(ROOT / track.centerline).identity is not None
    for name in ("big-a", "big-calm1", "big-calm2", "big-calm3", "v2-fast"):
        config = load_config(ROOT / "configs" / f"tmrl-train-qrsac-forever-tickgym-{name}.toml")
        assert tracks.apply_track(config, track) == config, name


def test_a_run_records_its_track(tmp_path: Path) -> None:
    run_file = tmp_path / "run" / RUN_FILE
    assert tracks.read_run_track(run_file) is None
    assert tracks.run_track_id(run_file) == tracks.DEFAULT_TRACK_ID
    with pytest.raises(TrackError, match="cannot read"):
        tracks.record_run_track(run_file, "hill-climb")
    write_run_config(tmp_path / "run", "configs/x.toml")
    tracks.record_run_track(run_file, "hill-climb")
    assert tracks.read_run_track(run_file) == "hill-climb"
    assert json.loads(run_file.read_text(encoding="utf-8"))["config"] == "configs/x.toml"
    with pytest.raises(TrackError, match="is not a track id"):
        tracks.record_run_track(run_file, "Hill Climb")


# ------------------------------------------------------------------------------- builder


def _corner_lap() -> track_builder.LapTrace:
    """Standing start, 120 m east, then 80 m north; the checkpoint is at the corner."""

    east = [(float(x), 5.0, 0.0) for x in range(0, 121)]
    north = [(120.0, 5.0, float(z)) for z in range(1, 81)]
    positions = [east[0]] * 10 + east + north
    checkpoints = [0] * (10 + len(east)) + [1] * len(north)
    return track_builder.LapTrace(
        map_uid=MAP_UID,
        positions=np.asarray(positions, dtype=np.float64),
        checkpoints=np.asarray(checkpoints, dtype=np.int64),
        finish_ms=20_090,
    )


def test_a_reward_line_is_evenly_spaced_and_lightly_smoothed() -> None:
    lap = _corner_lap()
    points, labels = track_builder.build_reward_line(lap.positions, lap.checkpoints, runout_m=0.0)
    assert points[0].tolist() == [0.0, 5.0, 0.0] and points[-1].tolist() == [120.0, 5.0, 80.0]
    assert len(points) == 51  # 200 m at 4 m
    # By default the line runs straight on for 30 m past where the lap ended.
    longer, longer_labels = track_builder.build_reward_line(lap.positions, lap.checkpoints)
    assert np.array_equal(longer[:51], points) and len(longer) == 59
    assert np.allclose(longer[-1], [120.0, 5.0, 110.0]) and np.allclose(longer[51][2], 84.0)
    assert longer_labels[51:].tolist() == [1] * 8
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert lengths.min() > 2.5 and lengths.max() < 4.01
    # Straights are untouched; the corner is cut by about a metre, not flattened.
    assert np.allclose(points[5], [20.0, 5.0, 0.0])
    corner = np.linalg.norm(points - np.array([120.0, 5.0, 0.0]), axis=1).min()
    assert 0.5 < corner < 2.5
    assert labels.tolist() == sorted(labels.tolist()) and set(labels.tolist()) == {0, 1}
    assert labels[29] == 0 and labels[31] == 1  # 116 m and 124 m along the road

    plain, _ = track_builder.build_reward_line(
        lap.positions, lap.checkpoints, smoothing_m=0.0, runout_m=0.0
    )
    assert np.linalg.norm(plain - np.array([120.0, 5.0, 0.0]), axis=1).min() < 1e-9
    with pytest.raises(TrackError, match="too short"):
        track_builder.build_reward_line(lap.positions[:20], lap.checkpoints[:20])
    with pytest.raises(TrackError, match="one xyz position"):
        track_builder.build_reward_line(lap.positions, lap.checkpoints[:-1])


def test_a_track_is_added_from_one_lap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    root = project / "tracks"
    map_file = tmp_path / "Hill Climb.Map.Gbx"
    map_file.write_bytes(b"map bytes")
    lap_file = tmp_path / "lap.txt"
    lap_file.write_text("0 accel 1\n", encoding="utf-8")
    progress = load_config(CALM_CONFIG).progress
    replayed: list[tuple[Path, Any]] = []

    def replay(path: Path, actions: Any, *, client: Any = None) -> track_builder.LapTrace:
        replayed.append((path, actions))
        return _corner_lap()

    monkeypatch.setattr(track_builder, "replay_lap", replay)
    lines: list[str] = []
    track = track_builder.add_track(
        tracks_root=root, project_root=project, map_path=map_file, lap_inputs_path=lap_file,
        progress=progress, actions=("the lap",), log=lines.append,
    )  # fmt: skip
    assert replayed == [(map_file.resolve(), ("the lap",))]
    assert (track.id, track.name) == ("hill-climb", "Hill Climb")
    assert track.centerline == "tracks/hill-climb/centerline.csv"
    assert track.length_m is not None and 195.0 < track.length_m < 200.5
    # Without a PB the lap's own time stands in; episodes get twice the lap, 60 s at least.
    assert (track.reference_time_s, track.pb_seconds, track.episode_timeout_s) == (
        20.09, 20.09, 60.0,
    )  # fmt: skip
    assert track_builder.episode_timeout_for(75.0) == 150.0
    assert track_builder.episode_timeout_for(81.0) == 170.0
    assert tracks.read_track(root, "hill-climb") == track
    assert "198 m of road, 1 checkpoint, reference lap" in lines[1] and "100.0%" in lines[2]

    line_file = project / track.centerline
    header = line_file.read_text(encoding="utf-8").splitlines()[:9]
    assert "# source_kind=tick_input_replay" in header
    assert "# contains_speed_or_inputs=false" in header
    assert f"# map_sha256={track_builder.sha256_of(map_file)}" in header
    line = Centerline.from_csv(line_file)
    assert line.identity is not None
    assert line.identity.map_uid_fingerprint == track.map_uid_fingerprint
    check = track_builder.check_reward_line(line, _corner_lap(), progress)
    assert check.ok and check.final_progress > 0.999 and check.furthest_from_line_m < 2.5
    # The run built for this track drives its map, its line and its time limit.
    applied = tracks.apply_track(load_config(CALM_CONFIG), track)
    assert applied.progress.centerline_path == track.centerline

    # A track's runs depend on its line, so an id is never reused.
    with pytest.raises(TrackError, match="already exists"):
        track_builder.add_track(
            tracks_root=root, project_root=project, map_path=map_file,
            lap_inputs_path=lap_file, progress=progress, actions=(), log=lines.append,
        )  # fmt: skip
    # A lap that does not finish defines no route and leaves nothing behind.
    monkeypatch.setattr(
        track_builder,
        "replay_lap",
        lambda *args, **kwargs: dataclasses.replace(_corner_lap(), finish_ms=None),
    )
    with pytest.raises(TrackError, match="does not reach the finish"):
        track_builder.add_track(
            tracks_root=root, project_root=project, map_path=map_file,
            lap_inputs_path=lap_file, progress=progress, track_id="second", actions=(),
            log=lines.append,
        )  # fmt: skip
    assert not (root / "second").exists()
    with pytest.raises(TrackError, match="must be lowercase"):
        track_builder.add_track(
            tracks_root=root, project_root=project, map_path=map_file,
            lap_inputs_path=lap_file, progress=progress, track_id="Second", actions=(),
        )  # fmt: skip


def test_a_lap_is_replayed_tick_by_tick(tmp_path: Path) -> None:
    tickgym = pytest.importorskip("tickgym")
    map_file = tmp_path / "x.Map.Gbx"
    map_file.write_bytes(b"map")
    received: list[tuple[int, list[tuple[int, int]]]] = []

    class Sample:
        def __init__(self, tick: int) -> None:
            self.finished = tick >= 6
            self.vehicle = type("V", (), {"position": (float(max(tick, 0)), 1.0, 2.0)})()
            self.race = type(
                "R", (), {"checkpoints_taken": int(tick >= 3), "race_time_ms": tick * 10}
            )()

    class Gym:
        map = type("M", (), {"map_uid": MAP_UID})()

        def __init__(self) -> None:
            self.tick = -1
            self.closed = False

        @property
        def next_tick(self) -> int:
            return self.tick + 1

        def reset(self, seed: int = 0) -> Sample:
            received.append((-1, [(seed, -1)]))
            return Sample(self.tick)

        def step(self, ticks: int, actions: Any) -> Sample:
            assert ticks == 1 and all(action.tick == self.next_tick for action in actions)
            received.append((self.next_tick, [(int(a.kind), a.value) for a in actions]))
            self.tick += 1
            return Sample(self.tick)

        def close(self) -> None:
            self.closed = True

    class Session:
        def __init__(self) -> None:
            self.gym, self.closed = Gym(), False

        def connect(self, groups: Any) -> Gym:
            return self.gym

        def close(self) -> None:
            self.closed = True

    session = Session()
    client = type("C", (), {"open_map": lambda self, path: session})()
    action = tickgym.Action
    lap = (action.seed(0, 7), action.accelerate(0), action.steer(0, -40), action.steer(4, 12))
    trace = track_builder.replay_lap(map_file, lap, client=client)
    assert received[0] == (-1, [(7, -1)])  # the file's seed starts the race
    assert [tick for tick, _ in received[1:]] == [0, 1, 2, 3, 4, 5, 6]
    assert len(received[1][1]) == 2 and received[5][1] == [(int(lap[3].kind), 12)]
    assert trace.finish_ms == 60 and trace.map_uid == MAP_UID
    assert trace.positions[:, 0].tolist() == [0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert trace.checkpoints.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert session.closed and session.gym.closed
    with pytest.raises(TrackError, match="holds no inputs"):
        track_builder.replay_lap(map_file, (action.seed(0, 1),), client=client)
    with pytest.raises(TrackError, match="map file not found"):
        track_builder.replay_lap(tmp_path / "missing.Map.Gbx", lap, client=client)


# ------------------------------------------------------------------------------- trainer


def test_a_new_run_chooses_its_map_and_keeps_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_tool("train_forever", "train_forever_tracks")
    runs, tracks_root = tmp_path / "runs", tmp_path / "tracks"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    monkeypatch.setattr(tool, "TRACKS_ROOT", tracks_root)
    track = _track(tmp_path)
    tracks.write_track(tracks_root, track)
    parser = tool.build_parser()

    args = parser.parse_args(["train", "--run-name", "hill-1", "--track", "hill-climb"])
    assert tool.resolve_track(runs / "hill-1", args) == track
    # A run on a track drives a headless gym on the track's map unless told otherwise, with
    # full-lock steering (a record written before it said nothing keeps the old mapping).
    assert tool.resolve_backend(runs / "hill-1", args, track) == TickGymSettings(
        map_path=track.map_path, steering=DEFAULT_STEERING
    )
    live = parser.parse_args(["train", "--track", "hill-climb", "--backend", "live"])
    assert tool.resolve_backend(runs / "hill-1", live, track) is None
    plain = parser.parse_args(["train", "--run-name", "old"])
    assert tool.resolve_track(runs / "old", plain) is None
    assert tool.resolve_backend(runs / "old", plain, None) is None
    with pytest.raises(SystemExit, match="there is no track 'nowhere'"):
        tool.resolve_track(runs / "x", parser.parse_args(["train", "--track", "nowhere"]))
    config = tool.load_run_config(CALM_CONFIG, track)
    assert config.progress.centerline_path == track.centerline
    assert tool.load_run_config(CALM_CONFIG, None) == load_config(CALM_CONFIG)

    # Once saved, the run stays on its map: another --track is refused, none is needed.
    write_run_config(runs / "hill-1", "configs/x.toml")
    tracks.record_run_track(runs / "hill-1" / RUN_FILE, "hill-climb")
    assert tool.resolve_track(runs / "hill-1", plain) == track
    assert tool.resolve_track(runs / "hill-1", args) == track
    other = parser.parse_args(["train", "--track", "tmrl-train"])
    with pytest.raises(SystemExit, match="belongs to map 'hill-climb'"):
        tool.resolve_track(runs / "hill-1", other)
    write_run_config(runs / "old", "configs/x.toml")
    assert tool.resolve_track(runs / "old", plain) is None  # a run from before tracks
    with pytest.raises(SystemExit, match="belongs to map 'tmrl-train'"):
        tool.resolve_track(runs / "old", args)
    assert tool.runs_on_track("hill-climb") == ["hill-1"]
    assert tool.runs_on_track("tmrl-train") == ["old"]

    # A league on a track: every car gets the track's map and line.
    league_args = parser.parse_args(
        [
            "train", "--run-name", "hill-lg", "--track", "hill-climb", "--league-members", "4",
            "--league-recipe", "calm", "--fresh", "--no-rollback",
        ]
    )  # fmt: skip
    spec = tool.create_league(runs / "hill-lg", league_args)
    assert len(spec.members) == 4 and spec.fresh
    assert tracks.read_run_track(runs / "hill-lg" / RUN_FILE) == "hill-climb"
    assert read_run_backend(runs / "hill-lg" / RUN_FILE) == TickGymSettings(
        map_path=track.map_path, steering=DEFAULT_STEERING
    )
    configs = tool.load_league_configs(spec, track)
    assert {config.progress.centerline_path for config in configs.values()} == {track.centerline}
    assert {config.episode.timeout_s for config in configs.values()} == {150.0}


# ------------------------------------------------------------------------------- panel


def test_the_panel_keeps_each_maps_runs_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tkinter")
    from tmrl_speedrun.forever_training import STATE_FILE

    panel = _load_tool("forever_control_panel", "forever_control_panel_tracks")
    tool = _load_tool("train_forever", "train_forever_tracks_panel")
    runs, tracks_root = tmp_path / "runs", tmp_path / "tracks"
    runs.mkdir()
    monkeypatch.setattr(panel, "RUNS_ROOT", runs)
    monkeypatch.setattr(panel, "TRACKS_ROOT", tracks_root)
    # With no records at all, TMRL-TRAIN is still offered.
    assert panel.track_labels() == {"tmrl-train": "TMRL-TRAIN"}
    track = _track(tmp_path)
    tracks.write_track(tracks_root, track)
    assert panel.track_labels() == {"hill-climb": "Hill Climb", "tmrl-train": "TMRL-TRAIN"}
    assert panel.find_track("hill-climb") == track and panel.find_track("x") is None

    for name, track_id in (("old", None), ("hill-1", "hill-climb"), ("hill-2", "hill-climb")):
        write_run_config(runs / name, "configs/tmrl-train-qrsac-forever-tickgym-big-a.toml")
        (runs / name / STATE_FILE).write_bytes(b"")
        if track_id:
            tracks.record_run_track(runs / name / RUN_FILE, track_id)
    assert panel.run_track("old") == "tmrl-train" and panel.run_track("hill-1") == "hill-climb"
    assert panel.selectable_runs("old") == ["hill-1", "hill-2", "old"]
    assert panel.selectable_runs("old", "tmrl-train") == ["old"]
    # A saved run of another map is not offered; a name not used yet is.
    assert panel.selectable_runs("old", "hill-climb") == ["hill-1", "hill-2"]
    assert panel.selectable_runs("hill-3", "hill-climb") == ["hill-1", "hill-2", "hill-3"]
    assert panel.first_run_name("hill-climb") == "hill-climb-1"
    (runs / "hill-climb-1").mkdir()
    assert panel.first_run_name("hill-climb") == "hill-climb-2"

    # The saved run decides the map when the two disagree.
    settings = panel.PanelSettings.from_json({"run_name": "hill-1", "track": "tmrl-train"})
    assert settings.track == "hill-climb"
    assert panel.PanelSettings.from_json({"run_name": "new", "track": "gone"}).track == (
        "tmrl-train"
    )
    assert panel.PanelSettings.from_json({"pb_seconds": 12.5}).pb_seconds == 12.5

    scratch = panel.PanelSettings(
        track="hill-climb", new_run_backend="league", new_run_fresh=True, league_cars=6
    )
    arguments = panel.new_run_arguments(scratch, "ignored.toml")
    assert arguments == [
        "--track", "hill-climb", "--fresh", "--no-rollback", "--league-members", "6",
        "--league-recipe", "calm", "--adopt-margin-ms", "1000",
    ]  # fmt: skip
    assert panel.describe_new_run(scratch) == (
        "driving a headless league of 6 cars on Hill Climb, starting from an untrained driver"
    )
    parsed = tool.build_parser().parse_args(["train", "--run-name", "n", *arguments])
    assert (parsed.track, parsed.fresh, parsed.league_recipe) == ("hill-climb", True, "calm")

    # Continuing from a big-driver champion takes the all-calm league.
    (runs / "hill-1" / panel.LEAGUE_BEST_FILE).write_text("{}", encoding="utf-8")
    onward = panel.PanelSettings(
        track="hill-climb", new_run_backend="league", new_run_source="hill-1", league_cars=4
    )
    assert panel.new_run_arguments(onward, "ignored.toml") == [
        "--track", "hill-climb", "--league-members", "4", "--league-recipe", "calm-only",
        "--no-rollback", "--adopt-margin-ms", "300", "--source-run", "hill-1",
    ]  # fmt: skip
    live = panel.PanelSettings(track="hill-climb")
    config = "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    assert panel.new_run_arguments(live, config)[2:] == [
        "--track", "hill-climb", "--backend", "live",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="no reward line yet"):
        panel.new_run_arguments(panel.PanelSettings(track="unknown-map"), config)
    track.map_path.unlink()
    with pytest.raises(ValueError, match="map file is missing"):
        panel.new_run_arguments(scratch, config)


def test_a_track_remembers_that_its_map_was_downloaded() -> None:
    track = Track(
        id="two-taps",
        name="Two Taps",
        map_path=Path("runs/maps/ydHaoKk4.Map.Gbx"),
        map_uid="ydHaoKk4",
        centerline="tracks/two-taps/centerline.csv",
        downloaded=True,
    )
    assert track.to_json()["downloaded"] is True
    assert Track.from_json(track.to_json()).downloaded is True
    own = dataclasses.replace(track, downloaded=False)
    assert "downloaded" not in own.to_json()  # tracks made before this are unchanged
    assert Track.from_json(own.to_json()).downloaded is False


def test_a_track_can_end_the_race_of_a_car_that_falls_under_its_line() -> None:
    track = Track(
        id="two-taps",
        name="Two Taps",
        map_path=Path("runs/maps/ydHaoKk4.Map.Gbx"),
        map_uid="ydHaoKk4",
        centerline="tracks/two-taps/centerline.csv",
        fall_below_m=6.0,
    )
    assert track.to_json()["fall_below_m"] == 6.0
    assert Track.from_json(track.to_json()).fall_below_m == 6.0
    without = dataclasses.replace(track, fall_below_m=None)
    assert "fall_below_m" not in without.to_json()  # tracks made before this are unchanged
    assert Track.from_json(without.to_json()).fall_below_m is None
    with pytest.raises(TrackError, match="fall_below_m"):
        dataclasses.replace(track, fall_below_m=0.0)
    # A line made from a driven lap gets the rule (at least 25 m since the code check of
    # 2026-11-27; 6 m blocked many maps); TMRL-TRAIN, whose runs began without it, does not.
    assert track_builder.DRIVEN_LAP_FALL_BELOW_M == 25.0
    assert tracks.read_track(ROOT / "tracks", "tmrl-train").fall_below_m is None
    # This map's finish hangs beside the road and is 26 m tall, so its limit is wider.
    # (It is the owner's own track: a copy made for other people does not carry it.)
    if (ROOT / "tracks" / "4-two-taps-four-luck").is_dir():
        assert tracks.read_track(ROOT / "tracks", "4-two-taps-four-luck").fall_below_m == 12.0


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


def test_the_line_ends_in_the_middle_of_the_finish_the_lap_reached() -> None:
    from tmrl_speedrun.lap_recorder import FinishZone, finish_gates

    # Two finishes: one beside the end of a straight, facing sideways, and one far away.
    near_v, near_t = _disc((0.0, 5.0, 12.0), axis=2)
    far_v, far_t = _disc((-300.0, 5.0, 0.0), axis=0)
    zone = FinishZone(
        np.concatenate((near_v, far_v)), np.concatenate((near_t, far_t + len(near_v)))
    )
    gates = finish_gates(zone)
    assert len(gates) == 2
    assert sorted(round(float(gate.centre[0])) for gate in gates) == [-300, 0]
    assert all(gate.radius_m == pytest.approx(13.0) for gate in gates)
    # The lap runs along -x and only drifts towards the near finish at the very end,
    # clipping it at its edge: it ends 12 m from the trigger's middle.
    x = np.linspace(300.0, 12.0, 289)
    z = np.where(x < 60.0, (60.0 - x) * 0.18, 0.0)
    lap = np.column_stack((x, np.full_like(x, 5.0), z))
    gate = track_builder.finish_gate_reached(zone, lap[-1])
    assert gate is not None and gate.centre.tolist() == pytest.approx([0.0, 5.0, 12.0])
    assert abs(float(gate.normal[2])) == pytest.approx(1.0)

    labels = np.zeros(len(lap), dtype=np.int64)
    plain, _ = track_builder.build_reward_line(lap, labels)
    points, line_labels = track_builder.build_reward_line(lap, labels, finish_gate=gate)
    assert len(points) == len(plain) == len(line_labels)
    run_out = round(track_builder.FINISH_RUNOUT_M / track_builder.LINE_SPACING_M)
    # As driven, the line stops short of the trigger's middle and runs on past its edge.
    assert float(np.linalg.norm(plain[-1 - run_out] - gate.centre)) > 10.0
    assert float(plain[-1][2]) < 12.0 + 4.0 and float(plain[-1][0]) < -13.0
    # Steered, it ends exactly in the middle and goes on through the trigger.
    assert points[-1 - run_out].tolist() == pytest.approx([0.0, 5.0, 12.0])
    assert points[-1].tolist() == pytest.approx([0.0, 5.0, 12.0 + track_builder.FINISH_RUNOUT_M])
    # Only the approach was moved, and by less the further back.
    moved = np.linalg.norm(points - plain, axis=1)[:-run_out]
    assert float(moved[:40].max()) == 0.0 and float(moved[-1]) > 10.0
    assert np.all(np.diff(moved[moved > 0]) >= -1e-9)
    # A lap that ran straight through the middle of its finish is left as it was.
    head_on_v, head_on_t = _disc((0.0, 5.0, 0.0), axis=0)
    straight = np.column_stack((np.linspace(300.0, 0.0, 301), np.full(301, 5.0), np.zeros(301)))
    head_on = track_builder.finish_gate_reached(FinishZone(head_on_v, head_on_t), straight[-1])
    assert head_on is not None
    same, _ = track_builder.build_reward_line(
        straight, np.zeros(301, dtype=np.int64), finish_gate=head_on
    )
    kept, _ = track_builder.build_reward_line(straight, np.zeros(301, dtype=np.int64))
    assert np.allclose(same, kept)


def test_a_lap_well_inside_a_wide_finish_keeps_its_own_crossing() -> None:
    from tmrl_speedrun.lap_recorder import FinishZone

    # A finish 80 m wide, standing across the z axis (Fall 2026 - 01's is 96 m).
    vertices = np.array([[-40.0, 0.0, 0.0], [40.0, 0.0, 0.0], [40.0, 8.0, 0.0], [-40.0, 8.0, 0.0]])
    zone = FinishZone(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64))
    # The lap arrives at an angle and crosses 25 m to one side of the finish's middle.
    z = np.linspace(300.0, 0.5, 300)
    lap = np.column_stack((-25.0 - 0.3 * z, np.full_like(z, 1.0), z))
    gate = track_builder.finish_gate_reached(zone, lap[-1])
    assert gate is not None and gate.centre.tolist() == pytest.approx([0.0, 4.0, 0.0])
    assert track_builder.well_inside_finish(zone, gate, lap[-1])
    labels = np.zeros(len(lap), dtype=np.int64)
    run_out = round(track_builder.FINISH_RUNOUT_M / track_builder.LINE_SPACING_M)
    plain, _ = track_builder.build_reward_line(lap, labels)
    middle, _ = track_builder.build_reward_line(lap, labels, finish_gate=gate)
    kept, _ = track_builder.build_reward_line(lap, labels, finish_gate=gate, finish_target=lap[-1])
    # Led to the middle the line ends 25 m from where the lap crossed: a longer way round.
    assert float(np.linalg.norm(middle[-1 - run_out] - lap[-1])) > 24.0
    # Kept, it is the driven line to its end, and still runs on through the finish.
    assert np.allclose(kept[:-run_out], plain[:-run_out])
    assert kept[-1 - run_out].tolist() == pytest.approx(lap[-1].tolist())
    assert kept[-1].tolist() == pytest.approx(
        [lap[-1][0], 1.0, lap[-1][2] - track_builder.FINISH_RUNOUT_M]
    )
    # A lap that clipped the finish near either end is not well inside it.
    assert not track_builder.well_inside_finish(zone, gate, (-38.0, 1.0, 0.5))
    assert not track_builder.well_inside_finish(zone, gate, (38.5, 1.0, 0.5))
    assert track_builder.well_inside_finish(zone, gate, (-34.0, 1.0, 0.5))


def test_training_takes_kill_blocks_moved_in_the_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import time

    from tmrl_speedrun import kill_blocks
    from tmrl_speedrun.kill_blocks import KillBlock

    tool = _load_tool("train_forever", "train_forever_kill_blocks")
    runs, tracks_root, storage = tmp_path / "runs", tmp_path / "tracks", tmp_path / "storage"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    monkeypatch.setattr(tool, "TRACKS_ROOT", tracks_root)
    monkeypatch.setattr(tool, "game_file", lambda uid: kill_blocks.game_file(uid, storage))
    track = _track(tmp_path)
    tracks.write_track(tracks_root, track)
    parser = tool.build_parser()
    args = parser.parse_args(["train", "--run-name", "hill-1", "--track", "hill-climb"])
    # Nothing placed in the game: the record is used as it is, and nothing is written.
    assert tool.resolve_track(runs / "hill-1", args) == track
    assert not storage.exists()
    # The player places a block in the game; the next session takes it into the record.
    block = KillBlock("Block 1", (10.0, 5.0, 20.0), 30.0, 20.0, 10.0, heading_deg=45.0)
    file = kill_blocks.game_file(track.map_uid, storage)
    kill_blocks.write_game_blocks(file, track.map_uid, [block])
    later = time.time() + 60
    os.utime(file, (later, later))
    assert tool.resolve_track(runs / "hill-1", args).kill_blocks == (block,)
    assert tracks.read_track(tracks_root, "hill-climb").kill_blocks == (block,)
    # A league's car uses the record its league left and does not look at the game.
    kill_blocks.write_game_blocks(file, track.map_uid, [])
    later += 60
    os.utime(file, (later, later))
    car = parser.parse_args(
        ["train", "--run-name", "hill-1-m01", "--track", "hill-climb", "--league", "hill-1"]
    )
    assert tool.resolve_track(runs / "hill-1-m01", car).kill_blocks == (block,)
    # The league's own next start does: the player removed the block in the game.
    assert tool.resolve_track(runs / "hill-1", args).kill_blocks == ()


def test_without_openplanet_the_game_file_is_only_read(tmp_path: Path) -> None:
    from tmrl_speedrun import kill_blocks
    from tmrl_speedrun.kill_blocks import KillBlock

    uid = "abcdefghijklmnopqrstuvwxyz1"
    file = kill_blocks.game_file(uid, tmp_path / "storage")
    mine = (KillBlock("Block 1", (10.0, 5.0, 20.0), 30.0, 20.0, 10.0),)
    # Read only: blocks of the track are not written for a game that has no Openplanet.
    assert kill_blocks.sync_with_game(mine, 100.0, file, uid, write=False) == ("same", mine)
    assert not (tmp_path / "storage").exists()
    # A file that is there is still read (it came from the game).
    kill_blocks.write_game_blocks(file, uid, mine)
    assert kill_blocks.sync_with_game((), 0.0, file, uid, write=False) == ("from_game", mine)
    assert kill_blocks.openplanet_home().name == "OpenplanetNext"


def test_play_asks_whether_the_game_plugin_answers_before_showing_a_lap() -> None:
    import socket

    tool = _load_tool("train_forever", "train_forever_bridge_check")
    listening = socket.socket()
    listening.bind(("127.0.0.1", 0))
    listening.listen(1)
    port = listening.getsockname()[1]
    try:
        assert tool.bridge_answers("127.0.0.1", port)
    finally:
        listening.close()
    # Nothing listening on that port any more: no plugin, so no wait for the game.
    assert not tool.bridge_answers("127.0.0.1", port, timeout_s=0.5)