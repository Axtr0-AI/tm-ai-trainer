from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun.forever_training import SessionLimits

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panel = _load("forever_control_panel")
trainer_tool = _load("train_forever")


def test_settings_load_valid_values_and_reject_bad_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A folder with no runs yet: with runs, settings saved without a test rule take the rule
    # those runs were made with (PanelSettings.from_json).
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    settings = panel.PanelSettings.from_json(
        {
            "stop_mode": "laps",
            "stop_laps": 250,
            "eval_every": 1,  # below the minimum of 2
            "laps_per_side": "three",  # wrong type
            "pb_seconds": 49.0,
            "toggle_key": "F13",  # not a function key we offer
            "stop_key": "F8",
            "run_name": "../escape",
            "sounds": False,
        }
    )
    defaults = panel.PanelSettings()
    assert settings.stop_mode == "laps" and settings.stop_laps == 250
    assert settings.eval_every == defaults.eval_every
    assert settings.laps_per_side == defaults.laps_per_side
    assert settings.pb_seconds == 49.0
    assert settings.toggle_key == defaults.toggle_key and settings.stop_key == "F8"
    assert settings.run_name == "main"
    assert settings.sounds is False
    assert panel.PanelSettings.from_json("garbage") == defaults


def test_settings_translate_to_session_limits() -> None:
    # A league's champion is fine-tuned after two hours without a faster one, unless
    # that is switched off.
    assert panel.PanelSettings().limits() == SessionLimits(polish_after_stall_minutes=120.0)
    assert panel.PanelSettings(polish_when_stalled=False).limits() == SessionLimits()
    laps = panel.PanelSettings(
        stop_mode="laps", stop_laps=40, stop_at_pb=True, pb_seconds=49.314,
        polish_when_stalled=False,
    )  # fmt: skip
    assert laps.limits() == SessionLimits(max_training_laps=40, stop_below_ms=49_313)
    minutes = panel.PanelSettings(stop_mode="minutes", stop_minutes=90, polish_stall_minutes=45)
    assert minutes.limits() == SessionLimits(max_minutes=90.0, polish_after_stall_minutes=45.0)
    saved = panel.PanelSettings.from_json({"polish_when_stalled": False, "polish_stall_minutes": 5})
    assert saved.polish_when_stalled is False and saved.polish_stall_minutes == 120  # 5 is too few
    assert minutes.hotkey_names() == ("Ctrl+Alt+F9", "Ctrl+Alt+F10")


@pytest.mark.parametrize(
    ("name", "valid"),
    [("main", True), ("try-gamma_0.99", True), ("", False), ("..", False), ("a/b", False)],
)
def test_run_names(name: str, valid: bool) -> None:
    assert panel.valid_run_name(name) is valid


def test_every_option_the_panel_sends_is_accepted_by_the_trainer() -> None:
    args = trainer_tool.build_parser().parse_args(
        [
            "train",
            "--run-name",
            "main",
            "--eval-every",
            "25",
            "--laps-per-side",
            "2",
            "--promote-margin-ms",
            "150",
            "--rollback-after",
            "4",
            "--max-laps",
            "40",
            "--max-minutes",
            "90",
            "--stop-below-seconds",
            "49.313",
        ]
    )
    assert (args.eval_every, args.laps_per_side, args.max_laps) == (25, 2, 40)
    assert args.max_minutes == 90.0 and args.stop_below_seconds == pytest.approx(49.313)
    play = trainer_tool.build_parser().parse_args(["play", "--run-name", "main", "--laps", "5"])
    assert play.laps == 5


def test_duration_and_seconds_formatting() -> None:
    assert panel.duration(None) == "-"
    assert panel.duration(59) == "0 min"
    assert panel.duration(4_320) == "1 h 12 m"
    # Lap times as Trackmania writes them.
    assert panel.seconds(53.1254, 3) == "0:53.125"
    assert panel.seconds(494.0126, 3) == "8:14.013"
    assert panel.seconds(513.054) == "8:33.05"
    assert panel.seconds(59.9996, 3) == "1:00.000"
    assert panel.seconds(3723.4567, 3) == "1:02:03.457"
    assert panel.seconds(None) == "-"


def test_v2_config_changes_only_gamma_and_the_tether() -> None:
    import dataclasses

    from tmrl_speedrun.config import load_config

    v1 = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml")
    v2 = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-v2.toml")
    assert v2.algorithm.gamma == 0.999 and v2.policy_guard is not None
    assert v2.policy_guard.kl_coefficient == 0.5
    assert dataclasses.replace(v2.algorithm, gamma=v1.algorithm.gamma) == v1.algorithm
    assert dataclasses.replace(v2.policy_guard, kl_coefficient=0.1) == v1.policy_guard
    for section in ("reward", "episode", "observation", "action", "replay", "progress"):
        assert getattr(v2, section) == getattr(v1, section)
    assert v2.temperature_control == v1.temperature_control


def test_runs_remember_their_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tmrl_speedrun.forever_training import read_run_config, write_run_config

    run = tmp_path / "v2"
    assert read_run_config(run) is None
    v2 = ROOT / "configs" / "tmrl-train-qrsac-forever-v2.toml"
    # A new run uses the requested config (or the default when none is given).
    assert trainer_tool.resolve_config(run, str(v2)) == v2.resolve()
    assert trainer_tool.resolve_config(run, None) == trainer_tool.DEFAULT_CONFIG
    write_run_config(run, trainer_tool.project_relative(v2))
    assert read_run_config(run) == "configs/tmrl-train-qrsac-forever-v2.toml"
    # An existing run always uses its recorded config and refuses a different one.
    assert trainer_tool.resolve_config(run, None) == v2.resolve()
    with pytest.raises(SystemExit, match="was created with"):
        trainer_tool.resolve_config(run, str(ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml"))


def test_panel_config_picker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tmrl_speedrun.forever_training import STATE_FILE, write_run_config

    configs = panel.forever_configs()
    assert "tmrl-train-qrsac-forever-v1.toml" in configs
    assert "tmrl-train-qrsac-forever-v2.toml" in configs
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / STATE_FILE).write_bytes(b"")
    write_run_config(tmp_path / "v2", "configs/tmrl-train-qrsac-forever-v2.toml")
    chosen = "tmrl-train-qrsac-forever-v2.toml"
    assert panel.run_config("old", chosen) == ("tmrl-train-qrsac-forever-v1.toml", "assumed")
    assert panel.run_config("v2", chosen) == ("tmrl-train-qrsac-forever-v2.toml", "recorded")
    assert panel.run_config("brand-new", chosen) == (chosen, "new")
    setup = dict(panel.learning_setup("tmrl-train-qrsac-forever-v2.toml"))
    assert setup["Discount (gamma)"] == "0.999" and setup["Tether to champion"] == "KL x 0.5"


def test_new_defaults_test_every_10_laps_and_create_v2_runs() -> None:
    defaults = panel.PanelSettings()
    assert defaults.eval_every == 10
    assert defaults.new_run_config == "tmrl-train-qrsac-forever-v2.toml"
    bad = panel.PanelSettings.from_json({"new_run_config": "../../evil.toml"})
    assert bad.new_run_config == "tmrl-train-qrsac-forever-v2.toml"
    assert trainer_tool.build_parser().parse_args(["train"]).eval_every == 10


def test_new_run_choices_are_validated_and_default_to_the_live_game() -> None:
    defaults = panel.PanelSettings()
    assert (defaults.new_run_backend, defaults.new_run_source) == ("live", "")
    kept = panel.PanelSettings.from_json({"new_run_backend": "tickgym", "new_run_source": "v3"})
    assert (kept.new_run_backend, kept.new_run_source) == ("tickgym", "v3")
    bad = panel.PanelSettings.from_json({"new_run_backend": "cloud", "new_run_source": "../x"})
    assert (bad.new_run_backend, bad.new_run_source) == ("live", "")


def test_panel_recognises_headless_runs_and_builds_new_run_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from tmrl_speedrun.forever_training import RUN_FILE, STATE_FILE, write_run_config
    from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(panel.Path, "home", lambda: tmp_path / "nobody")
    # No game folders either: Windows is asked where Documents is, whatever the home.
    monkeypatch.setattr(panel, "game_folders", lambda: types.SimpleNamespace(maps=None))
    config = "tmrl-train-qrsac-forever-tickgym-v1.toml"
    live = panel.PanelSettings()
    assert panel.new_run_arguments(live, config) == ["--config", str(panel.CONFIGS_DIR / config)]
    assert panel.describe_new_run(live) == (
        "driving the live game, starting from the source397b driver"
    )

    headless = panel.PanelSettings(new_run_backend="tickgym", new_run_source="gym")
    with pytest.raises(ValueError, match=r"could not find tmrl-train\.Map\.Gbx"):
        panel.new_run_arguments(headless, config)

    # An earlier headless run supplies the map file, and its champion can seed a new run.
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    write_run_config(tmp_path / "gym", f"configs/{config}")
    record_run_backend(tmp_path / "gym" / RUN_FILE, TickGymSettings(map_path=map_file))
    write_run_config(tmp_path / "live", "configs/tmrl-train-qrsac-forever-v2.toml")
    assert panel.run_backend("gym") == TickGymSettings(map_path=map_file)
    assert panel.run_backend("live") is None and panel.run_backend("missing") is None
    (tmp_path / "gym" / STATE_FILE).write_bytes(b"")
    assert panel.default_gym_map() == map_file
    assert panel.champion_runs() == ["gym"]
    ghost = panel.PanelSettings(new_run_backend="tickgym", new_run_source="ghost")
    with pytest.raises(ValueError, match="no saved champion"):
        panel.new_run_arguments(ghost, config)
    arguments = panel.new_run_arguments(headless, config)
    assert arguments[2:] == ["--backend", "tickgym", "--map", str(map_file), "--source-run", "gym"]
    assert panel.describe_new_run(headless) == (
        "driving a headless tickgym gym, starting from the champion of 'gym'"
    )
    # Everything the panel sends for a new run is an option the trainer accepts.
    parsed = trainer_tool.build_parser().parse_args(["train", "--run-name", "next", *arguments])
    assert (parsed.backend, parsed.source_run, parsed.map) == ("tickgym", "gym", str(map_file))


def test_learning_setup_says_how_often_the_learner_steps() -> None:
    assert panel.learning_cadence(1.0) == "every decision"
    assert panel.learning_cadence(0.125) == "every 8 decisions"
    assert panel.learning_cadence(2.0) == "2 per decision"
    slow = dict(panel.learning_setup("tmrl-train-qrsac-forever-tickgym-v1.toml"))
    fast = dict(panel.learning_setup("tmrl-train-qrsac-forever-tickgym-v2-fast.toml"))
    assert slow["Learning steps"] == "every decision" and "batch 32" in slow["Replay"]
    assert fast["Learning steps"] == "every 8 decisions" and "batch 256" in fast["Replay"]


def test_panel_treats_a_league_as_one_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tmrl_speedrun.forever_league import (
        BOARD_RECORD_FILE,
        LeagueSpec,
        MemberRecord,
        default_members,
        record_league_spec,
        record_member,
    )
    from tmrl_speedrun.forever_training import RUN_FILE, STATE_FILE, STATUS_FILE, write_run_config
    from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    write_run_config(tmp_path / "lg", "configs/tmrl-train-qrsac-forever-tickgym-v2-fast.toml")
    record_run_backend(tmp_path / "lg" / RUN_FILE, TickGymSettings(map_path=map_file))
    record_league_spec(tmp_path / "lg" / RUN_FILE, LeagueSpec(members=default_members("lg", 3)))
    (tmp_path / "lg" / STATUS_FILE).write_text("{}", encoding="utf-8")
    assert panel.league_size("lg") == 3 and panel.league_size("nothing") == 0
    assert panel.run_backend("lg") is not None

    # A league's cars are runs too, but only the league is offered as a starting point.
    write_run_config(tmp_path / "lg-m01", "configs/x.toml")
    record_member(tmp_path / "lg-m01" / RUN_FILE, MemberRecord(league="lg", seed_offset=1))
    (tmp_path / "lg-m01" / STATE_FILE).write_bytes(b"")
    (tmp_path / "solo").mkdir()
    (tmp_path / "solo" / STATE_FILE).write_bytes(b"")
    assert panel.is_league_member("lg-m01") and not panel.is_league_member("solo")
    # Under "Use run" the cars are hidden: the league is the thing to pick.
    assert panel.existing_runs() == ["lg", "lg-m01", "solo"]
    assert panel.selectable_runs("lg") == ["lg", "solo"]
    assert panel.selectable_runs("lg-m01") == ["lg", "lg-m01", "solo"]  # one already chosen
    assert panel.champion_runs() == ["solo"]  # the league has no champion yet
    (tmp_path / "lg" / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    assert panel.champion_runs() == ["lg", "solo"]

    settings = panel.PanelSettings(new_run_backend="league", league_cars=6)
    with pytest.raises(ValueError, match="needs an existing run's champion"):
        panel.new_run_arguments(settings, "tmrl-train-qrsac-forever-v2.toml")
    settings.new_run_source = "lg"
    arguments = panel.new_run_arguments(settings, "tmrl-train-qrsac-forever-v2.toml")
    assert arguments == [
        "--backend", "tickgym", "--map", str(map_file),
        "--league-members", "6", "--source-run", "lg",
    ]  # fmt: skip
    assert panel.describe_new_run(settings) == (
        "driving a headless league of 6 cars, starting from the champion of 'lg'"
    )
    parsed = trainer_tool.build_parser().parse_args(["train", "--run-name", "next", *arguments])
    assert (parsed.league_members, parsed.source_run, parsed.config) == (6, "lg", None)
    assert panel.PanelSettings.from_json({"league_cars": 40}).league_cars == 10
    assert panel.PanelSettings.from_json({"league_cars": 4}).league_cars == 4


def test_panel_creates_a_league_with_one_gpu_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.forever_league import BOARD_RECORD_FILE
    from tmrl_speedrun.forever_training import RUN_FILE, STATE_FILE, write_run_config
    from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    for name, config in (
        ("big", "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"),
        ("small", "tmrl-train-qrsac-forever-tickgym-v2-fast.toml"),
    ):
        write_run_config(tmp_path / name, f"configs/{config}")
        record_run_backend(tmp_path / name / RUN_FILE, TickGymSettings(map_path=map_file))
        (tmp_path / name / STATE_FILE).write_bytes(b"")
        (tmp_path / name / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    assert "league_gpu" in panel.BACKEND_LABELS

    scratch = panel.PanelSettings(new_run_backend="league_gpu", new_run_fresh=True, league_cars=8)
    arguments = panel.new_run_arguments(scratch, "ignored.toml")
    assert arguments == [
        "--backend", "tickgym", "--map", str(map_file),
        "--league-members", "8", "--shared-learner", "cuda", "--learner-lean",
        "--learner-replay-on-card", "--learner-fast", "--fresh",
    ]  # fmt: skip
    assert panel.describe_new_run(scratch) == (
        "driving a headless league of 8 cars with one GPU learner, starting from an "
        "untrained driver"
    )
    parsed = trainer_tool.build_parser().parse_args(["train", "--run-name", "n", *arguments])
    assert (parsed.shared_learner, parsed.league_members, parsed.fresh) == ("cuda", 8, True)

    onward = panel.PanelSettings(new_run_backend="league_gpu", new_run_source="big")
    assert panel.new_run_arguments(onward, "ignored.toml")[-8:] == [
        "10", "--shared-learner", "cuda", "--learner-lean", "--learner-replay-on-card",
        "--learner-fast", "--source-run", "big",
    ]  # fmt: skip
    # Only a champion of the larger driver fits the learner's networks.
    with pytest.raises(ValueError, match="continues the larger driver only"):
        panel.new_run_arguments(
            panel.PanelSettings(new_run_backend="league_gpu", new_run_source="small"), "x.toml"
        )
    with pytest.raises(ValueError, match="needs an existing run's champion"):
        panel.new_run_arguments(panel.PanelSettings(new_run_backend="league_gpu"), "x.toml")
    with pytest.raises(ValueError, match="no saved champion"):
        panel.new_run_arguments(
            panel.PanelSettings(new_run_backend="league_gpu", new_run_source="ghost"), "x.toml"
        )
    assert panel.PanelSettings.from_json({"new_run_backend": "league_gpu"}).new_run_backend == (
        "league_gpu"
    )

    # A GPU league's one recipe comes with the reward chosen, not from the config menu.
    assert panel.new_run_config_name(scratch) == "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    short = dataclasses.replace(scratch, new_run_reward="short")
    short_config = "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
    assert panel.new_run_config_name(short) == short_config
    assert (panel.CONFIGS_DIR / short_config).is_file()
    arguments = panel.new_run_arguments(short, "ignored.toml")
    assert arguments[-9:] == [
        "8", "--shared-learner", "cuda", "--learner-lean", "--learner-replay-on-card",
        "--learner-fast", "--league-config", str(panel.CONFIGS_DIR / short_config), "--fresh",
    ]  # fmt: skip
    parsed = trainer_tool.build_parser().parse_args(["train", "--run-name", "n", *arguments])
    assert trainer_tool.project_relative(Path(parsed.league_config)) == f"configs/{short_config}"
    assert panel.describe_new_run(short) == (
        "driving a headless league of 8 cars with one GPU learner and the short look-ahead "
        "reward, starting from an untrained driver"
    )
    # Any other kind of run keeps the config from the menu.
    live = panel.PanelSettings(new_run_config="x.toml", new_run_reward="short")
    assert panel.new_run_config_name(live) == "x.toml"
    assert "--league-config" not in panel.new_run_arguments(live, "x.toml")
    assert panel.PanelSettings.from_json({"new_run_reward": "short"}).new_run_reward == "short"
    assert panel.PanelSettings.from_json({"new_run_reward": "nope"}).new_run_reward == "standard"


def test_charts_cost_the_same_however_long_a_run_is() -> None:
    # A plot draws about a point per pixel, fewer for dots, whatever the run's length.
    assert panel.drawn_points_limit("line", 816) == 816
    assert panel.drawn_points_limit("dots", 816) == 408
    assert panel.drawn_points_limit("line+dots", 816) == 408
    assert panel.drawn_points_limit("line", 50) == 200
    points = [(float(index), float(index % 7)) for index in range(80_000)]
    thinned = panel._thin(points, panel.drawn_points_limit("dots", 816))
    assert len(thinned) == 408 and thinned[0] == points[0] and thinned[-1] == points[-1]

    class Counting(list):  # type: ignore[type-arg]
        read = 0

        def __getitem__(self, key: Any) -> Any:
            if isinstance(key, slice):
                Counting.read += len(range(*key.indices(len(self))))
            return super().__getitem__(key)

    # A series that only grew is not read again for its lowest and highest values.
    series = Counting(points)
    bounds = panel.SeriesBounds()
    assert bounds.update(series) == (0.0, 79_999.0, 0.0, 6.0)
    assert Counting.read == 80_000
    series.append((80_000.0, -3.0))
    series.append((80_001.0, 9.5))
    assert bounds.update(series) == (0.0, 80_001.0, -3.0, 9.5)
    assert Counting.read == 80_002
    assert bounds.update(series) == (0.0, 80_001.0, -3.0, 9.5) and Counting.read == 80_002
    # Another list is read in full; an empty one has no bounds.
    assert bounds.update([(5.0, 1.0), (6.0, 2.0)]) == (5.0, 6.0, 1.0, 2.0)
    assert panel.SeriesBounds().update([]) is None
    # A slow drawing makes the charts wait longer, so they take a small share of the
    # window's time however busy the PC is.
    assert panel.chart_pause_s(0.01) == 1.0
    assert panel.chart_pause_s(0.1) == pytest.approx(2.5)
    assert panel.chart_pause_s(2.0) == 10.0


def test_the_panels_log_is_kept_in_a_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "runs" / "control-panel.log"
    first = "2026-11-13 19:38:53  New map: Two Taps."
    second = "2026-11-13 19:39:10  Recording for the new map: recording your lap."
    panel.keep_panel_log_line(first, path)
    panel.keep_panel_log_line(second, path)
    assert path.read_text(encoding="utf-8").splitlines() == [first, second]
    # A file grown too long loses its older half, on a line boundary.
    monkeypatch.setattr(panel, "PANEL_LOG_MAX_BYTES", 400)
    for number in range(40):
        panel.keep_panel_log_line(f"line {number:03d} " + "x" * 20, path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("line 039") and 5 < len(lines) < 40
    assert all(line.startswith("line ") and line.endswith("x" * 20) for line in lines)


def test_an_unfinished_champion_is_described_not_timed() -> None:
    assert panel.no_champion_note(None) == "no champion test yet"
    assert panel.no_champion_note((0, 0)) == "no champion test yet"
    assert (
        panel.no_champion_note((0, 8)) == "no time yet: the best driver finishes 0 of 8 test laps"
    )
    assert (
        panel.no_champion_note((3, 8)) == "no time yet: the best driver finishes 3 of 8 test laps"
    )


def _long_map_league(root: Path, *, car_score_ms: int | None) -> Path:
    """A league on a long map: its status.json leaves out the non-finish score, its car's
    says 990 s (or nothing), and its one test promoted a champion of 7:23.739."""

    league = root / "long-1"
    car = root / "long-1-m01"
    league.mkdir()
    car.mkdir()
    status = {"champion_mean_ms": 443739.0, "league": {"members": [{"name": car.name}]}}
    (league / "status.json").write_text(json.dumps(status), encoding="utf-8")
    car_status = {} if car_score_ms is None else {"nonfinish_score_ms": car_score_ms}
    (car / "status.json").write_text(json.dumps(car_status), encoding="utf-8")
    test = {
        "at_utc": "2026-12-04T06:27:27+00:00",
        "event": "evaluation",
        "decision": "promote",
        "training_episode": 2597,
        "candidate_ms": [441172, 446331, 440238, 444354, 440579, 437049, 444354, 455773],
        "candidate_mean_ms": 443739.0,
        "champion_ms": [None] * 8,
        "champion_mean_ms": 990000.0,
    }
    (league / "events.jsonl").write_text(json.dumps(test) + "\n", encoding="utf-8")
    return league


def test_a_long_maps_champion_is_timed_with_its_cars_nonfinish_score(tmp_path: Path) -> None:
    # 2026-12-04: on a ten-lap map the panel took the usual 120 s for a lap that does not
    # finish, so a 7:23.739 champion read as unfinished ("no champion test yet").
    monitor = panel.read_run_monitor(_long_map_league(tmp_path, car_score_ms=990000))
    assert monitor.status["nonfinish_score_ms"] == 990000
    assert monitor.latest_champion_mean_s() == pytest.approx(443.739)
    assert monitor.latest_champion_finishes() == (8, 8)


def test_a_long_maps_finished_lap_is_a_lap_on_the_maps_page(tmp_path: Path) -> None:
    # 2026-12-04: the Maps page read the league's status alone, took 120 s for a lap that
    # does not finish, and showed G - Sanded Scree's furthest run "(did not finish)" over a
    # league's 6:59.567 finish.
    from tmrl_speedrun import panel_records

    runs = tmp_path / "runs" / "forever"
    runs.mkdir(parents=True)
    league = _long_map_league(runs, car_score_ms=990000)
    (league / "best-lap.json").write_text(json.dumps({"finish_ms": 459853}), encoding="utf-8")
    (league / "best-lap-inputs.txt").write_text("0 accel 1\n", encoding="utf-8")

    record = panel_records.read_run_record(league)
    assert record is not None and record.nonfinish_ms == 990000
    assert record.champion_s == pytest.approx(443.739)
    assert record.best_lap_s is None  # the status counts no training finish here
    laps = panel_records.lap_files(tmp_path, record)
    assert [(lap.seconds, lap.source) for lap in laps] == [
        (pytest.approx(459.853), panel_records.TRAINING_LAP_LABEL)
    ]
    assert panel_records.fastest_lap_from_start_s(league) == pytest.approx(459.853)
    # A league whose own status says the score is read as it says.
    status = json.loads((league / "status.json").read_text(encoding="utf-8"))
    (league / "status.json").write_text(
        json.dumps({**status, "nonfinish_score_ms": 120000}), encoding="utf-8"
    )
    assert panel_records.read_run_record(league).nonfinish_ms == 120000  # type: ignore[union-attr]


def test_a_league_whose_cars_give_no_nonfinish_score_keeps_the_usual_one(
    tmp_path: Path,
) -> None:
    monitor = panel.read_run_monitor(_long_map_league(tmp_path, car_score_ms=None))
    assert "nonfinish_score_ms" not in monitor.status
    assert monitor.latest_champion_mean_s() is None  # as before: 120 s, no time to show


def test_the_panel_knows_when_a_league_is_fine_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(panel, "AUTO_POLISH_ROOT", tmp_path)
    league_stopped = datetime(2026, 11, 19, 3, 0, tzinfo=UTC)
    assert panel.fine_tuning_state("lg", league_stopped) is None  # never fine-tuned
    folder = tmp_path / "lg" / "champion-7"
    folder.mkdir(parents=True)
    (tmp_path / "lg" / "latest.json").write_text(
        json.dumps({"folder": "champion-7"}), encoding="utf-8"
    )
    assert panel.fine_tuning_state("lg", league_stopped) is None  # no status written yet

    def write(state: str, at: datetime) -> None:
        (folder / "status.json").write_text(
            json.dumps(
                {"state": state, "step": "step 1 of 2: x", "updated_at_utc": at.isoformat()}
            ),
            encoding="utf-8",
        )

    # Fine-tuning that began after the league stopped is this session's.
    write("polishing", league_stopped + timedelta(minutes=5))
    state = panel.fine_tuning_state("lg", league_stopped)
    assert state is not None and state["state"] in panel.FINE_TUNING_STATES
    assert panel.fine_tuning_state("lg", None) is not None
    # Once the league has run again, an older fine-tuning is no longer what is going on.
    assert panel.fine_tuning_state("lg", league_stopped + timedelta(hours=1)) is None
    write("done", league_stopped + timedelta(hours=2))
    finished = panel.fine_tuning_state("lg", league_stopped)
    assert finished is not None and finished["state"] not in panel.FINE_TUNING_STATES
    (folder / "status.json").write_text("not json", encoding="utf-8")
    assert panel.fine_tuning_state("lg", league_stopped) is None


def test_a_long_series_is_drawn_as_a_band_and_its_middle() -> None:
    # 1,000 laps over x 0 to 999: every lap 16.0 s but one in ten at 17.0 s.
    points = [(float(index), 17.0 if index % 10 == 0 else 16.0) for index in range(1_000)]
    marks = panel.spread_columns(points, 0.0, 1000.0, columns=10)
    assert len(marks) == 10
    assert [round(x) for x, _low, _middle, _high in marks] == [50 + 100 * i for i in range(10)]
    # The one slow lap in ten does not move the middle and stays outside the band's bounds.
    assert all((low, middle) == (16.0, 16.0) and high <= 17.0 for _x, low, middle, high in marks)
    # Columns without points are left out, and a single point is its own band.
    assert panel.spread_columns([(5.0, 16.2)], 0.0, 100.0, columns=10) == [(5.0, 16.2, 16.2, 16.2)]
    assert panel.spread_columns([], 0.0, 100.0, columns=10) == []


def test_the_scale_zooms_in_on_where_the_times_now_are() -> None:
    # A run that starts at 60 s and is at 16 s for nine tenths of its length.
    falling = [(float(x), 60.0 - 4.4 * x) for x in range(10)]
    level = [(float(x), 16.0) for x in range(10, 100)]
    marks = [(x, y, y, y) for x, y in (*falling, *level)]
    low, high = panel.focus_range([marks])
    assert low == 16.0 and high < 30.0  # the first slow laps no longer set the scale
    # What every series ends on is always in view, and so is the lowest value.
    champion = [(0.0, 20.0, 20.0, 20.0), (50.0, 15.6, 15.6, 15.6), (99.0, 15.6, 15.6, 15.6)]
    rising = [(float(x), 16.0, 16.0, 16.0) for x in range(99)] + [(99.0, 18.0, 18.0, 18.5)]
    low, high = panel.focus_range([champion, rising])
    assert low == 15.6 and high >= 18.5
    # Cutting off only a little is not worth it: the whole range is kept.
    gentle = [(float(x), 16.5 - 0.005 * x, 16.5 - 0.005 * x, 16.5 - 0.005 * x) for x in range(100)]
    assert panel.focus_range([gentle]) == (pytest.approx(16.005), 16.5)
    assert panel.focus_range([]) == (0.0, 1.0)


def test_a_run_started_outside_the_panel_is_shown_while_it_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from tmrl_speedrun.forever_training import write_run_config

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(panel, "run_track", lambda run: "other-map")
    monkeypatch.setattr(panel, "find_track", lambda track_id: None)
    monkeypatch.setattr(panel, "track_labels", lambda: {"other-map": "Other map"})
    write_run_config(tmp_path / "queued", "configs/x.toml")
    write_run_config(tmp_path / "mine", "configs/x.toml")

    # Only a training session that exists and is not the run on screen is shown.
    assert panel.outside_run_to_show([], "mine") is None
    assert panel.outside_run_to_show([(1, "play", "queued")], "mine") is None
    assert panel.outside_run_to_show([(1, "train", "not-made-yet")], "mine") is None
    assert panel.outside_run_to_show([(1, "train", "queued")], "mine") == "queued"
    assert panel.outside_run_to_show([(1, "train", "queued"), (2, "train", "mine")], "mine") is None

    said: list[str] = []
    view = types.SimpleNamespace(
        child=None,
        external=[(1, "train", "queued")],
        run_name="mine",
        settings=panel.PanelSettings(run_name="mine", track="my-map", pb_seconds=20.0),
        _outside=None,
        _outside_seen=0.0,
        _refresh_footer=lambda: None,
        _refresh_tiles=lambda: None,
        _append_log=lambda text, **_: said.append(text),
    )
    view._switch_run = lambda run: setattr(view, "run_name", run)
    view._leave_outside_run = lambda why: panel.ControlPanel._leave_outside_run(view, why)
    follow = panel.ControlPanel._follow_outside_run

    follow(view, 100.0)
    assert view.run_name == "queued" and view._outside == ("other-map", 20.0)
    assert panel.ControlPanel._shown_track(view) == "other-map"
    # The settings still name the run chosen in the panel: Start and the kill blocks use it.
    assert (view.settings.run_name, view.settings.track) == ("mine", "my-map")
    assert "started outside this panel" in said[-1] and "'mine'" in said[-1]

    follow(view, 200.0)  # still training: nothing new is said
    assert len(said) == 1 and view._outside_seen == 200.0
    view.external = []  # a queue's pause between two leagues
    follow(view, 200.0 + panel.OUTSIDE_GRACE_S - 1)
    assert view.run_name == "queued"
    follow(view, 200.0 + panel.OUTSIDE_GRACE_S + 1)
    assert view.run_name == "mine" and view._outside is None
    assert panel.ControlPanel._shown_track(view) == "my-map"
    assert said[-1].startswith("Back on run 'mine'")

    # A session started from the panel itself is never replaced on screen.
    view.external = [(1, "train", "queued")]
    view.child = types.SimpleNamespace(poll=lambda: None)
    follow(view, 2000.0)
    assert view.run_name == "mine"


def test_a_new_leagues_replay_is_sized_to_this_pcs_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun import replay_budget as budget
    from tmrl_speedrun.forever_league import SharedLearnerSpec
    from tmrl_speedrun.shared_learner import observation_dim_for
    from tmrl_speedrun.this_pc import LEARNER_HERE, LEARNER_WSL, ThisPC

    config = trainer_tool.load_config(
        ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
    )
    config = dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress, centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv")
        ),
    )
    row = budget.replay_row_bytes(observation_dim_for(config, "rays-v1"))
    said: list[str] = []

    def rows(shared: Any, ram: int) -> int:
        return trainer_tool.league_replay_rows(
            shared, config, "rays-v1", 8, said.append, total_bytes=ram * budget.GB
        )

    monkeypatch.setattr(trainer_tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    gpu = SharedLearnerSpec("cuda", 4096, 2)
    # 16 GB, 8 cars and lidar: what fits is recorded, and said.
    assert rows(gpu, 16) == budget.replay_rows_for(16 * budget.GB, row, cars=8) == 1_952_951
    assert "The league's replay holds 1,952,951 rows" in said[-1]
    said.clear()
    # A PC with memory to spare records nothing: its learner keeps the 3,000,000 of before.
    assert rows(gpu, 64) == 0 and said == []
    monkeypatch.setattr(trainer_tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_WSL))
    monkeypatch.setattr(budget, "wsl_memory_bytes", lambda host, wslconfig=None: host // 2)
    assert rows(gpu, 64) == 0 and said == []  # in WSL: half of the 64 GB, plenty
    # A size the person set is kept, with a word when it looks too big for this PC.
    asked = SharedLearnerSpec("cuda", 4096, 2, replay_rows=1_000_000)
    assert rows(asked, 16) == 1_000_000
    big = SharedLearnerSpec("cuda", 4096, 2, replay_rows=20_000_000)
    assert rows(big, 16) == 20_000_000 and said[-1].startswith("Careful:")


def test_a_learner_the_system_ended_is_said_to_have_run_out_of_memory(tmp_path: Path) -> None:
    from tmrl_speedrun.forever_league import SESSION_FAILED, write_session_end

    assert panel.out_of_memory_words(tmp_path, None) is None  # nothing recorded
    write_session_end(tmp_path, SESSION_FAILED, "error: every car stopped by itself", 10.0)
    assert panel.out_of_memory_words(tmp_path, None) is None
    write_session_end(
        tmp_path,
        SESSION_FAILED,
        "error: the shared learner stopped (exit code -9): the system ended it, most likely "
        "because the PC ran out of memory. Its replay is sized to fit this PC's memory from its "
        "next start; start the league again",
        10.0,
    )
    words = panel.out_of_memory_words(tmp_path, None)
    assert words is not None and "ran out of memory" in words and "sized to fit" in words
    assert panel.out_of_memory_words(tmp_path, 1e12) is None  # an older record says nothing
    # The league says it in those words for a learner ended by SIGKILL (-9, or 137 from WSL).
    source = (ROOT / "tools" / "train_forever.py").read_text(encoding="utf-8")
    assert "learner.returncode in KILLED_EXIT_CODES" in source and "OUT_OF_MEMORY_WORDS" in source


def test_the_maps_page_names_a_furthest_run_for_what_it_is(tmp_path: Path) -> None:
    import types

    from tmrl_speedrun.panel_records import FURTHEST_RUN_LABEL, LapFile

    inputs = tmp_path / "furthest-run-inputs.txt"
    inputs.write_text("# TICK inputs\n0 press up\n2.5 rel up\n", encoding="utf-8")
    furthest = LapFile(inputs, 31.25, "city-2", FURTHEST_RUN_LABEL, "63% of the lap, checkpoint 5")
    lap = LapFile(inputs, 17.75, "city-1", "fastest lap from the start")
    # Shown by how far it got, not by when it ended; a finished lap by its time.
    assert panel.lap_shown(furthest) == "63% of the lap, checkpoint 5"
    assert panel.lap_shown(lap) == "0:17.750"
    # Copying it says what was copied.
    copied: list[str] = []
    note = types.SimpleNamespace(text="", configure=lambda **kw: setattr(note, "text", kw["text"]))
    view = types.SimpleNamespace(
        root=types.SimpleNamespace(
            clipboard_clear=copied.clear, clipboard_append=copied.append,
            update_idletasks=lambda: None,
        ),
        lap_copy_note=note,
    )  # fmt: skip
    panel.ControlPanel.copy_lap_inputs(view, furthest, "City")
    assert copied == [inputs.read_text(encoding="utf-8")]
    assert note.text.startswith("Copied the furthest run (did not finish) on City (2 lines).")
    panel.ControlPanel.copy_lap_inputs(view, lap, "City")
    assert note.text.startswith("Copied the 0:17.750 lap on City (2 lines).")


# ---------------------------------------------------------------- the website link button


def test_the_website_link_is_told_by_its_script() -> None:
    helper = r"C:\Projects\Trackmania-RL\tools\panel_link.py"
    assert panel.is_link_helper(
        "python.exe", [r"C:\x\.venv\Scripts\python.exe", helper, "--site", "s"]
    )
    assert panel.is_link_helper("pythonw.exe", ["pythonw", helper])
    assert panel.is_link_helper("python3", ["python3", "/home/a/trainer/tools/panel_link.py"])
    assert not panel.is_link_helper("cmd.exe", ["cmd.exe", "/c", helper])
    assert not panel.is_link_helper("python.exe", ["python", "tools/train_forever.py", "train"])
    assert not panel.is_link_helper(
        "python.exe", ["python", "-m", "pytest", "tests/test_panel_link.py"]
    )


def test_turning_the_website_link_on_opens_panel_link_in_a_console(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(panel.subprocess, "Popen", lambda argv, **kw: started.append((argv, kw)))
    monkeypatch.setattr(panel.os, "name", "nt")
    problem = panel.start_link_helper(tmp_path)
    assert problem is not None and "PANEL_LINK.cmd" in problem and started == []
    (tmp_path / "PANEL_LINK.cmd").write_text("@echo off\n", encoding="utf-8")
    assert panel.start_link_helper(tmp_path) is None
    [(argv, options)] = started
    assert argv[0].lower().endswith("cmd.exe") and argv[1:] == ["/d", "/c", r".\PANEL_LINK.cmd"]
    assert options == {"cwd": tmp_path, "creationflags": panel.CREATE_NEW_CONSOLE}


def _link_view(pids: list[int] | None) -> Any:
    import types

    logged: list[tuple[str, bool]] = []
    button = types.SimpleNamespace(options={})
    button.configure = lambda **kw: button.options.update(kw)
    view = types.SimpleNamespace(
        root=None, _link_pids=pids, _link_generation=0, _next_link_look=0.0, _link_shown="",
        link_button=button, logged=logged,
        _append_log=lambda text, error=False: logged.append((text, error)),
    )  # fmt: skip
    return view


def test_the_link_button_turns_the_link_on_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(panel, "find_link_helpers", lambda: [])
    opened: list[bool] = []
    monkeypatch.setattr(panel, "start_link_helper", lambda: opened.append(True))
    view = _link_view([])
    panel.ControlPanel._show_link_state(view)
    assert view.link_button.options["text"] == panel.LINK_OFF_TEXT
    panel.ControlPanel.toggle_website_link(view)
    assert opened == [True] and view._link_pids is None and view._link_generation == 1
    assert view.logged[-1][0].startswith("Website link turned on") and not view.logged[-1][1]
    panel.ControlPanel._show_link_state(view)
    assert view.link_button.options["text"] == panel.LINK_STARTING_TEXT
    view._link_pids = [7, 8]  # the next look found it
    panel.ControlPanel._show_link_state(view)
    assert view.link_button.options == {"text": panel.LINK_ON_TEXT, "fg": panel.GOOD}


def test_the_link_button_says_why_the_link_did_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(panel, "find_link_helpers", lambda: [])
    monkeypatch.setattr(panel, "start_link_helper", lambda: "no terminal program was found")
    view = _link_view(None)
    panel.ControlPanel.toggle_website_link(view)
    assert view._link_pids == [] and view.logged == [
        ("The website link could not be turned on: no terminal program was found", True)
    ]


@pytest.mark.parametrize("answer", [True, False])
def test_the_link_button_turns_the_link_off_only_when_told(
    monkeypatch: pytest.MonkeyPatch, answer: bool
) -> None:
    monkeypatch.setattr(panel, "find_link_helpers", lambda: [11, 12])
    monkeypatch.setattr(panel.messagebox, "askyesno", lambda *a, **k: answer)
    ended: list[list[int]] = []
    monkeypatch.setattr(panel, "end_link_helpers", lambda pids: ended.append(list(pids)))
    monkeypatch.setattr(panel, "start_link_helper", lambda: pytest.fail("must not start one"))
    view = _link_view([11, 12])
    panel.ControlPanel.toggle_website_link(view)
    if answer:
        assert ended == [[11, 12]] and view._link_pids == []
        assert view.logged[-1][0].startswith("Website link turned off")
    else:
        assert ended == [] and view._link_pids == [11, 12] and view.logged == []


def test_a_recorded_lap_gets_its_checkpoints_from_the_maps_triggers(tmp_path: Path) -> None:
    import numpy as np

    from tmrl_speedrun.lap_recorder import CheckpointBoxes
    from tmrl_speedrun.tracks import TrackError

    positions = np.array([(float(x), 5.0, 0.0) for x in range(0, 301)])
    map_file = tmp_path / "Hill.Map.Gbx"
    said: list[str] = []
    across = [CheckpointBoxes(np.array([[99.0, 0.0, -8.0]]), np.array([[101.0, 10.0, 8.0]]))]
    counts = panel.recorded_lap_checkpoints(map_file, positions, said.append, lambda _m: across)
    assert counts[0] == 0 and counts[-1] == 1 and "1 checkpoint" in said[-1]
    # Not on the lap's path, unreadable, or none on the map: no marks (the line as before).
    beside = [CheckpointBoxes(np.array([[99.0, 0.0, 20.0]]), np.array([[101.0, 10.0, 30.0]]))]
    unmarked = panel.recorded_lap_checkpoints(map_file, positions, said.append, lambda _m: beside)
    assert not unmarked.any() and "no checkpoint marks" in said[-1]

    def unreadable(_map: Path) -> Any:
        raise TrackError("TICK could not open the map")

    unread = panel.recorded_lap_checkpoints(map_file, positions, said.append, unreadable)
    assert not unread.any() and "could not be read" in said[-1]
    before = len(said)
    assert not panel.recorded_lap_checkpoints(map_file, positions, said.append, lambda _m: []).any()
    assert len(said) == before


def _tick_view(up: bool | None) -> Any:
    import types

    logged: list[tuple[str, bool]] = []
    button = types.SimpleNamespace(options={})
    button.configure = lambda **kw: button.options.update(kw)
    view = types.SimpleNamespace(
        _tick_up=up, _tick_opened_at=None, _tick_shown="", _next_tick_look=0.0,
        tick_button=button, logged=logged,
        _append_log=lambda text, error=False: logged.append((text, error)),
        _running=lambda: (True, "train", "big"), _headless=lambda: True,
    )  # fmt: skip
    view._show_tick_state = lambda: panel.ControlPanel._show_tick_state(view)
    view._take_tick_state = lambda state: panel.ControlPanel._take_tick_state(view, state)
    return view


def test_the_tick_button_shows_whether_tick_answers_and_opens_it_when_it_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    opened: list[bool] = []
    monkeypatch.setattr(
        panel, "start_tick", lambda: opened.append(True) or tmp_path / "TICK TAS Tool.lnk"
    )
    view = _tick_view(True)
    view._take_tick_state(True)
    assert view.tick_button.options == {"text": panel.TICK_ON_TEXT, "fg": panel.GOOD}
    panel.ControlPanel.open_tick(view)
    assert opened == []  # it is running: nothing is opened

    view._take_tick_state(False)  # TICK went away while a league ran
    assert view.tick_button.options["text"] == panel.TICK_OFF_TEXT
    assert view.logged[-1][1] and "waits for it" in view.logged[-1][0]
    panel.ControlPanel.open_tick(view)
    assert opened == [True]
    assert view.tick_button.options["text"] == panel.TICK_STARTING_TEXT
    view._take_tick_state(True)
    assert view.tick_button.options["text"] == panel.TICK_ON_TEXT
    assert view.logged[-1] == ("TICK answers again.", False)


def test_a_headless_start_waits_while_tick_does_not_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = _tick_view(None)
    monkeypatch.setattr(panel, "tick_answers", lambda: False)
    assert panel.ControlPanel._tick_missing(view, "this run")
    assert view.logged[-1][1] and view.logged[-1][0].startswith("Not started: TICK is not running")
    monkeypatch.setattr(panel, "tick_answers", lambda: True)
    assert not panel.ControlPanel._tick_missing(view, "this run")
