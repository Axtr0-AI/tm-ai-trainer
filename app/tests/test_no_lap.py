"""Adding a map with no lap: the trainer's command, the cars it gives such a track, and the
control panel's question."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import explore_environment, tracks, trail

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, file: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("torch")
    tool = _load("train_forever_no_lap", "train_forever.py")
    monkeypatch.setattr(tool, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tool, "TRACKS_ROOT", tmp_path / "tracks")
    # What a gym on the map would say: its UID, where the car starts, the way it faces.
    monkeypatch.setattr(
        explore_environment,
        "read_start",
        lambda _map: ("ydHaoKk4H0nZNMRD8nHa8OqubVe", (688.0, 98.0, 880.0), (0.0, 0.0, -1.0)),
    )
    return tool


def _run(tool: Any, *words: str) -> int:
    args = tool.build_parser().parse_args(list(words))
    return int(args.function(args))


def test_a_map_is_added_with_nothing_but_its_file(
    tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    map_file = tmp_path / "My Great Map.Map.Gbx"
    map_file.write_bytes(b"map")
    assert _run(tool, "track-add", "--map", str(map_file), "--no-lap") == 0
    said = capsys.readouterr().out
    assert "with no lap" in said and "--track my-great-map" in said

    folder = tmp_path / "tracks" / "my-great-map"
    record = json.loads((folder / "track.json").read_text(encoding="utf-8"))
    assert record["source"] == trail.EXPLORE_SOURCE and record["length_m"] == 24.0
    assert record["centerline"] == "tracks/my-great-map/centerline.csv"
    assert record["fall_below_m"] == trail.EXPLORE_FALL_BELOW_M
    assert record["reward"] == dict(trail.EXPLORE_REWARD)
    assert record.get("pb_seconds") is None and record.get("reference_time_s") is None
    # The line is a stub straight ahead of the start; nobody's lap is anywhere in it.
    line = (folder / "centerline.csv").read_text(encoding="utf-8")
    assert "source_kind=explore_v1" in line and "688.000000,98.000000,880.000000" in line
    state = trail.read_state(folder)
    assert state is not None and state.version == 0 and not state.key.finished
    assert (folder / trail.WAYS_FILE).is_file()
    # It reads back as a track like any other (the checks on a track's fields pass), and
    # the trainer knows it for what it is.
    track = tracks.read_track(tmp_path / "tracks", "my-great-map")
    assert trail.is_explore(track) and track.map_uid == "ydHaoKk4H0nZNMRD8nHa8OqubVe"
    assert [item.id for item in tracks.list_tracks(tmp_path / "tracks")] == ["my-great-map"]

    # The same under its own name, with a chosen id; an id in use is refused in words.
    assert _run(tool, "track-explore", "--map", str(map_file), "--id", "second-try") == 0
    assert (tmp_path / "tracks" / "second-try" / "trail.json").is_file()
    capsys.readouterr()
    assert _run(tool, "track-add", "--map", str(map_file), "--no-lap", "--id", "second-try") == 1
    assert "already exists" in capsys.readouterr().err


def test_a_lap_or_no_lap_has_to_be_said(
    tool: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    map_file = tmp_path / "Map.Map.Gbx"
    map_file.write_bytes(b"map")
    lap = tmp_path / "lap.txt"
    lap.write_text("0 accel 1\n", encoding="utf-8")
    assert _run(tool, "track-add", "--map", str(map_file)) == 1
    said = capsys.readouterr().err
    assert "--lap" in said and "--no-lap" in said and "slower route" in said
    assert _run(tool, "track-add", "--map", str(map_file), "--lap", str(lap), "--no-lap") == 1
    assert "one of --lap, --my-pb and --no-lap" in capsys.readouterr().err
    assert _run(tool, "track-add", "--map", str(tmp_path / "gone.Map.Gbx"), "--no-lap") == 1
    assert "map file not found" in capsys.readouterr().err
    assert not (tmp_path / "tracks").exists()


def test_cars_on_a_no_lap_track_drive_the_environment_that_grows_the_line(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[tuple[str, dict[str, Any]]] = []

    class Fake:
        kind = "plain"

        def __init__(self, _config: Any, _backend: Any, **options: Any) -> None:
            made.append((self.kind, options))
            self.trail_dir = tmp_path
            self.close = lambda: None

    class FakeExplore(Fake):
        kind = "explore"

    monkeypatch.setattr(tool, "TickGymEnvironment", Fake)
    monkeypatch.setattr(tool, "ExploreEnvironment", FakeExplore)
    plain = tracks.Track(
        id="driven", name="Driven", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/driven/centerline.csv", fall_below_m=6.0,
    )  # fmt: skip
    no_lap = tracks.Track(
        id="no-lap", name="No lap", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip
    lines: list[str] = []
    root = tmp_path / "league-m03"
    for track in (None, plain, no_lap):
        tool.open_gym_session(object(), object(), root, lines.append, track)
    assert [kind for kind, _options in made] == ["plain", "plain", "explore"]
    # A car on a no-lap track is told its own name (its races are filed under it) and the
    # track's own fall rule.
    assert made[2][1]["car"] == "league-m03" and made[2][1]["fall_below_m"] == 15.0
    assert "car" not in made[1][1] and made[1][1]["fall_below_m"] == 6.0
    assert sum("No-lap track" in line for line in lines) == 1
    assert "the stub at the start" in next(line for line in lines if "No-lap track" in line)


def test_a_new_run_on_a_no_lap_map_gets_lidar_unless_told_not_to(tool: Any) -> None:
    import argparse

    plain = tracks.Track(
        id="driven", name="Driven", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/driven/centerline.csv", fall_below_m=6.0,
    )  # fmt: skip
    no_lap = tracks.Track(
        id="no-lap", name="No lap", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip
    nothing = argparse.Namespace(gym_sight=None, gym_no_sight=False)
    assert tool.new_run_sight(nothing, no_lap) == "rays-v1"
    assert tool.new_run_sight(nothing, plain) is None
    assert tool.new_run_sight(nothing, None) is None
    # A league's cars are told "none" in so many words, so they never pick their own.
    without = argparse.Namespace(gym_sight=None, gym_no_sight=True)
    assert tool.new_run_sight(without, no_lap) is None
    asked = argparse.Namespace(gym_sight="rays-v1", gym_no_sight=False)
    assert tool.new_run_sight(asked, plain) == "rays-v1"
    # A command from before this option has no such field at all.
    assert tool.new_run_sight(argparse.Namespace(), no_lap) == "rays-v1"


def test_a_new_league_on_a_no_lap_map_gets_the_short_recipe_unless_told_otherwise(
    tool: Any,
) -> None:
    import argparse

    plain = tracks.Track(
        id="driven", name="Driven", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/driven/centerline.csv", fall_below_m=6.0,
    )  # fmt: skip
    no_lap = tracks.Track(
        id="no-lap", name="No lap", map_path=Path("maps/a.Map.Gbx"), map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip
    nothing = argparse.Namespace(league_config=None, learner_batch=None)
    assert tool.new_league_recipe(nothing, no_lap) == (
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml",
        1024,
    )
    assert tool.new_league_recipe(nothing, plain) == (tool.SHARED_LEARNER_CONFIG, 4096)
    assert tool.new_league_recipe(nothing, None) == (tool.SHARED_LEARNER_CONFIG, 4096)
    # The recipe file is there, and it is the standard one but for its look-ahead.
    assert (ROOT / tool.NO_LAP_LEAGUE_CONFIG).is_file()
    # What the command asks for is kept, on any map.
    config = tool.PROJECT_ROOT / "configs" / "mine.toml"
    asked = argparse.Namespace(league_config=str(config), learner_batch=2048)
    assert tool.new_league_recipe(asked, no_lap) == ("configs/mine.toml", 2048)
    only_batch = argparse.Namespace(league_config=None, learner_batch=512)
    assert tool.new_league_recipe(only_batch, plain) == (tool.SHARED_LEARNER_CONFIG, 512)
    # The trainer's own option says nothing unless given, so the map can decide.
    args = tool.build_parser().parse_args(["train", "--run-name", "x"])
    assert args.learner_batch is None


def test_the_panel_asks_whether_there_is_a_lap_and_says_what_no_lap_costs() -> None:
    pytest.importorskip("tkinter")
    panel = _load("forever_control_panel_no_lap", "forever_control_panel.py")
    with_lap = panel.track_add_command("C:/maps/a.Map.Gbx", "C:/laps/a.txt")
    assert with_lap[-5:] == ["track-add", "--map", "C:/maps/a.Map.Gbx", "--lap", "C:/laps/a.txt"]
    without = panel.track_add_command("C:/maps/a.Map.Gbx", None)
    assert without[-4:] == ["track-add", "--map", "C:/maps/a.Map.Gbx", "--no-lap"]
    assert "--lap" not in without
    question = panel.NO_LAP_QUESTION
    assert "No: no lap is needed" in question and "slower route" in question
    assert "never your speed or inputs" in question
