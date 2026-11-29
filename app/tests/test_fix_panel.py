"""The control panel's fixes of the 2026-11-27 code check: the champion test rule of new
settings (item 17), sessions of another copy of the trainer (18), the sight and network a
continued run really gets (19), the recipe of a one-car headless run from scratch (20), the
"fits new critics" claim (9) and the first read of a run on a worker thread (26)."""

from __future__ import annotations

import importlib.util
import json
import queue
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun.forever_league import (
    BOARD_RECORD_FILE,
    LeagueSpec,
    SharedLearnerSpec,
    default_members,
    record_league_spec,
)
from tmrl_speedrun.forever_training import (
    EVENTS_FILE,
    RUN_FILE,
    STATE_FILE,
    STOP_FILE,
    write_run_config,
)
from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend
from tmrl_speedrun.trail import EXPLORE_SOURCE

ROOT = Path(__file__).resolve().parents[1]
BIG = "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
SHORT = "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
SMALL = "tmrl-train-qrsac-forever-tickgym-v2-fast.toml"
V2 = "tmrl-train-qrsac-forever-v2.toml"


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panel = _load("forever_control_panel")
trainer_tool = _load("train_forever")


def _parsed(arguments: list[str]) -> Any:
    """What the trainer makes of the options: every one must be one it accepts."""

    return trainer_tool.build_parser().parse_args(["train", "--run-name", "next", *arguments])


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Runs with a champion: plain ones, one with lidar ("seeing", as a no-lap league has),
    one of the SimBa network, a live-game one, and an IQN league with lidar; two maps, one
    added from a lap ("lapmap") and one with no lap ("nolap"). Returns the map file."""

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    tracks = {
        "lapmap": types.SimpleNamespace(source="lap", kill_blocks=()),
        "nolap": types.SimpleNamespace(source=EXPLORE_SOURCE, kill_blocks=()),
    }
    monkeypatch.setattr(panel, "find_track", lambda track_id: tracks.get(track_id))
    monkeypatch.setattr(panel, "track_labels", lambda: {"lapmap": "Lap Map", "nolap": "Wild"})
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    for name, config, backend in (
        ("big", BIG, TickGymSettings(map_path=map_file)),
        ("seeing", BIG, TickGymSettings(map_path=map_file, sight="rays-v1")),
        ("simba", BIG, TickGymSettings(map_path=map_file, network="simba-v1")),
        ("live", V2, None),
    ):
        write_run_config(tmp_path / name, f"configs/{config}")
        if backend is not None:
            record_run_backend(tmp_path / name / RUN_FILE, backend)
        (tmp_path / name / STATE_FILE).write_bytes(b"")
        (tmp_path / name / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    # An IQN league that sees with lidar (made on a no-lap map).
    root = tmp_path / "iqnlg"
    write_run_config(root, "configs/iqn/cars-short.toml")
    record_run_backend(root / RUN_FILE, TickGymSettings(map_path=map_file, sight="rays-v1"))
    shared = SharedLearnerSpec(
        batch_size=512, method="iqn", iqn_config="configs/iqn/linesight-v2.toml"
    )
    members = default_members("iqnlg", 4, recipe=(("configs/iqn/cars-short.toml", 1.0),))
    record_league_spec(root / RUN_FILE, LeagueSpec(members=members, shared_learner=shared))
    (root / STATE_FILE).write_bytes(b"")
    (root / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return map_file


# --------------------------------------------------------------------------------------
# Item 17: the champion test rule of new settings
# --------------------------------------------------------------------------------------


def test_new_settings_test_with_8_laps_a_side_and_a_10_ms_margin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)  # a PC with no runs yet
    defaults = panel.PanelSettings()
    assert (defaults.laps_per_side, defaults.promote_margin_ms) == (8, 10)
    for raw in (None, {}, {"run_name": "main"}):
        loaded = panel.PanelSettings.from_json(raw)
        assert (loaded.laps_per_side, loaded.promote_margin_ms) == (8, 10), raw
    # Settings saved by the user keep their values, whatever they are.
    saved = panel.PanelSettings.from_json({"laps_per_side": 3, "promote_margin_ms": 100})
    assert (saved.laps_per_side, saved.promote_margin_ms) == (3, 100)
    # ... also on a PC with runs.
    write_run_config(tmp_path / "old", f"configs/{V2}")
    saved = panel.PanelSettings.from_json({"laps_per_side": 5, "promote_margin_ms": 20})
    assert (saved.laps_per_side, saved.promote_margin_ms) == (5, 20)


def test_runs_made_before_keep_the_rule_they_were_made_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A champion timed under another rule is replaced whatever its time, so a PC that has
    runs but no rule saved keeps the old one; a rule saved on one side keeps that side."""

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    (tmp_path / "sources").mkdir()  # packaged champions: not a run
    assert not panel.runs_made_here()
    write_run_config(tmp_path / "old", f"configs/{V2}")
    assert panel.runs_made_here()
    for raw in (None, {}, {"run_name": "old", "stop_laps": 40}):
        loaded = panel.PanelSettings.from_json(raw)
        assert (loaded.laps_per_side, loaded.promote_margin_ms) == (3, 100), raw
    half = panel.PanelSettings.from_json({"laps_per_side": 8})
    assert (half.laps_per_side, half.promote_margin_ms) == (8, 100)


@pytest.fixture
def settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A PC with no runs yet, its saved panel file next to its runs, as in the download."""

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    file = tmp_path / "control-panel.json"
    monkeypatch.setattr(panel, "SETTINGS_FILE", file)
    return file


def test_the_rule_is_written_into_the_saved_settings_once(settings_file: Path) -> None:
    file, runs = settings_file, settings_file.parent
    # Nothing saved yet: only the rule is written, and it is then the saved rule.
    panel.keep_test_rule(panel.PanelSettings.from_json(None))
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "settings": {"laps_per_side": 8, "promote_margin_ms": 10}
    }
    write_run_config(runs / "made-now", f"configs/{V2}")
    loaded = panel.PanelSettings.from_json(panel.load_panel_file().get("settings"))
    assert (loaded.laps_per_side, loaded.promote_margin_ms) == (8, 10)  # not the old rule
    (runs / "made-now" / RUN_FILE).unlink()  # no runs again
    # Saved settings with one name missing: that name only, the rest kept as it is.
    other = {"geometry": "10x10", "settings": {"run_name": "x", "laps_per_side": 2}}
    file.write_text(json.dumps(other), encoding="utf-8")
    panel.keep_test_rule(panel.PanelSettings(laps_per_side=2, promote_margin_ms=100))
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "geometry": "10x10",
        "settings": {"run_name": "x", "laps_per_side": 2, "promote_margin_ms": 100},
    }
    # A rule that is saved is never touched.
    before = file.read_text(encoding="utf-8")
    panel.keep_test_rule(panel.PanelSettings(laps_per_side=9, promote_margin_ms=1))
    assert file.read_text(encoding="utf-8") == before


def test_the_rule_is_added_to_the_file_as_it_is_now_and_never_over_what_cannot_be_read(
    settings_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = settings_file
    # The settings were read a while ago; PANEL_LINK has saved since. Nothing it saved is lost.
    read_before = panel.PanelSettings.from_json(None)
    saved_since = {"settings": {"run_name": "site-run", "stop_laps": 40}, "last_runs": {"a": "b"}}
    file.write_text(json.dumps(saved_since), encoding="utf-8")
    panel.keep_test_rule(read_before)
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "settings": {
            "run_name": "site-run", "stop_laps": 40, "laps_per_side": 8, "promote_margin_ms": 10,
        },
        "last_runs": {"a": "b"},
    }  # fmt: skip
    # A file that is there but cannot be read or understood now is left exactly as it is.
    for damaged in (b"{not json", b"\xff\xfe\x00broken", b"[1, 2]", b'{"settings": [1]}'):
        file.write_bytes(damaged)
        panel.keep_test_rule(read_before)
        assert file.read_bytes() == damaged
    file.unlink()
    file.mkdir()  # cannot be read as a file, on Windows and on Linux alike
    panel.keep_test_rule(read_before)
    assert file.is_dir() and not any(file.iterdir())
    file.rmdir()
    # Runs exist: reading the settings gives the old rule every time, so nothing is written.
    write_run_config(tmp_path / "old", f"configs/{V2}")
    panel.keep_test_rule(read_before)
    assert not file.exists()
    # A settings file kept apart from the runs (a test that moved one of them) is not written.
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path / "elsewhere")
    panel.keep_test_rule(read_before)
    assert not file.exists()


def _site(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[list[str]]]:
    """PANEL_LINK's start, as the website asks for it, with this panel; what it would start."""

    link = _load("panel_link")
    monkeypatch.setattr(panel, "find_driver_processes", lambda: [])
    monkeypatch.setattr(panel, "find_trainer_processes", lambda: [])
    source = link.PanelSource(panel, say=lambda *_words: None)
    started: list[list[str]] = []

    def spawn(kind: str, run: str, arguments: list[str]) -> tuple[bool, str]:
        started.append(arguments)
        return True, f"Started {kind} of '{run}'."

    source._spawn = spawn
    return source, started


@pytest.mark.parametrize(("backend", "rule"), [("tickgym", (8, 10.0)), ("live", (3, 100.0))])
def test_a_run_first_made_from_the_website_keeps_its_rule_at_every_later_start(
    settings_file: Path, monkeypatch: pytest.MonkeyPatch, backend: str, rule: tuple[int, float]
) -> None:
    """The panel was never opened: the person pressed Start on the website. The rule the run
    was made with is saved then, so it is tested the same way when it starts again."""

    runs = settings_file.parent
    map_file = runs / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    monkeypatch.setattr(panel, "default_gym_map", lambda: map_file)
    choices = {"run_name": "first", "new_run_backend": backend, "new_run_fresh": True}
    settings_file.write_text(json.dumps({"settings": choices}), encoding="utf-8")
    source, started = _site(monkeypatch)
    assert source.start_training()[0]
    assert json.loads(settings_file.read_text(encoding="utf-8"))["settings"] == {
        **choices, "laps_per_side": 8, "promote_margin_ms": 10,
    }  # fmt: skip
    # The trainer made the run; the website starts it again, and then once more.
    write_run_config(runs / "first", f"configs/{BIG if backend == 'tickgym' else V2}")
    if backend == "tickgym":
        record_run_backend(runs / "first" / RUN_FILE, TickGymSettings(map_path=map_file))
    assert source.start_training()[0] and source.start_training()[0]
    tested = [(args.laps_per_side, args.promote_margin_ms) for args in map(_parsed, started)]
    assert tested == [rule, rule, rule]
    loaded = panel.PanelSettings.from_json(panel.load_panel_file().get("settings"))
    assert (loaded.laps_per_side, loaded.promote_margin_ms) == (8, 10)  # what the panel shows


def test_the_panels_own_start_saves_the_rule_before_it_makes_a_run(
    settings_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawned: list[list[str]] = []
    view = types.SimpleNamespace(
        settings=panel.PanelSettings.from_json(None), run_name="first",
        _act_on_the_chosen_run=lambda: None, _sync_kill_blocks=lambda force=False: None,
        _append_log=lambda text, error=False: pytest.fail(text),
        _spawn=lambda kind, arguments: spawned.append(arguments),
    )  # fmt: skip
    view.settings.new_run_backend, view.settings.new_run_fresh = "live", True
    panel.ControlPanel.start_training(view)
    assert spawned and json.loads(settings_file.read_text(encoding="utf-8")) == {
        "settings": {"laps_per_side": 8, "promote_margin_ms": 10}
    }
    # A run that is refused is not made, and the rule is then not saved for it.
    settings_file.unlink()
    view.settings.new_run_backend, view.settings.new_run_fresh = "league_gpu", False
    view._append_log = lambda text, error=False: spawned.append([text])
    panel.ControlPanel.start_training(view)
    assert spawned[-1][0].startswith("Not started:") and not settings_file.exists()


def test_a_run_in_the_live_game_is_tested_by_the_old_rule_at_the_headless_default(
    runs: Path,
) -> None:
    (runs.parent / "legacy").mkdir()  # a run from before runs were recorded drove the game
    (runs.parent / "legacy" / STATE_FILE).write_bytes(b"")
    default = panel.PanelSettings()
    for run in ("live", "legacy"):
        assert panel.live_game_run(default, run), run
        assert panel.champion_test_rule(default, run) == (3, 100)
    for run in ("big", "seeing", "iqnlg"):  # a headless run and a league
        assert not panel.live_game_run(default, run), run
        assert panel.champion_test_rule(default, run) == (8, 10)
    # A run not made yet: what it would drive.
    assert panel.champion_test_rule(default, "brand-new") == (3, 100)  # live by default
    headless = panel.PanelSettings(new_run_backend="league_gpu")
    assert panel.champion_test_rule(headless, "brand-new") == (8, 10)
    assert panel.champion_test_rule(headless, "live") == (3, 100)  # it exists: the game
    # The trainer is handed the old rule after the tab's, and takes the last one.
    tab = ["--laps-per-side", "8", "--promote-margin-ms", "10"]
    parsed = _parsed([*tab, *panel.session_arguments(default, "live")])
    assert (parsed.laps_per_side, parsed.promote_margin_ms) == (3, 100.0)
    assert panel.session_arguments(default, "big") == []
    # Any other rule on the tab is the person's own, for every run.
    for laps, margin in ((5, 10), (8, 20), (3, 100), (10, 0)):
        chosen = panel.PanelSettings(laps_per_side=laps, promote_margin_ms=margin)
        for run in ("live", "big", "brand-new"):
            assert panel.champion_test_rule(chosen, run) == (laps, margin)
            assert panel.session_arguments(chosen, run) == []
    # Learner threads still follow for a single run.
    threads = panel.PanelSettings(torch_threads=2)
    assert panel.session_arguments(threads, "live") == [
        "--laps-per-side", "3", "--promote-margin-ms", "100", "--torch-threads", "2",
    ]  # fmt: skip
    # The tab says so where the rule is shown.
    values = {"eval_every": "10", "laps_per_side": "8", "promote_margin_ms": "10"}
    state = panel.settings_fold_state
    assert state("tests", values) == "Every 10 laps, 8 laps per driver (3 in the live game)"
    assert state("tests", values | {"laps_per_side": "5"}) == "Every 10 laps, 5 laps per driver"


def test_reset_to_defaults_keeps_the_rule_the_runs_here_are_tested_by(
    settings_file: Path,
) -> None:
    shown: list[Any] = []
    view = types.SimpleNamespace(
        settings=panel.PanelSettings(run_name="old", laps_per_side=3, promote_margin_ms=100,
                                     stop_laps=7),
        _load_settings_form=shown.append,
        settings_message=types.SimpleNamespace(configure=lambda **options: shown.append(options)),
    )  # fmt: skip
    # No runs yet: the defaults, the new rule among them.
    panel.ControlPanel.reset_settings(view)
    form, message = shown[-2:]
    assert (form.laps_per_side, form.promote_margin_ms, form.stop_laps) == (8, 10, 100)
    assert message["text"].startswith("Defaults loaded (map, run, PB and new-run choices kept)")
    # Runs here: every other default, but the rule they are tested by stays.
    write_run_config(settings_file.parent / "old", f"configs/{V2}")
    panel.ControlPanel.reset_settings(view)
    form, message = shown[-2:]
    assert (form.laps_per_side, form.promote_margin_ms, form.stop_laps) == (3, 100, 100)
    assert form.run_name == "old"
    assert "new-run choices and test rule kept" in message["text"]


# --------------------------------------------------------------------------------------
# Item 20: a one-car headless run from scratch
# --------------------------------------------------------------------------------------


def test_a_fresh_single_headless_run_learns_with_big_calm2_not_the_live_recipe(
    runs: Path,
) -> None:
    fresh = panel.PanelSettings(new_run_backend="tickgym", new_run_fresh=True)
    assert fresh.new_run_config == V2 == panel.DEFAULT_NEW_RUN_CONFIG
    assert panel.fresh_headless_config(fresh) == BIG
    assert panel.new_run_config_name(fresh) == BIG  # what the Settings tab shows
    command = panel.new_run_arguments(fresh, V2)
    assert command[:2] == ["--config", str(panel.CONFIGS_DIR / BIG)]
    assert _parsed(command).config == str(panel.CONFIGS_DIR / BIG)
    # On a map added with no lap: the short look-ahead recipe a no-lap league gets.
    no_lap = panel.PanelSettings(new_run_backend="tickgym", new_run_fresh=True, track="nolap")
    assert panel.fresh_headless_config(no_lap) == SHORT
    assert Path(trainer_tool.NO_LAP_LEAGUE_CONFIG).name == SHORT
    lap = panel.PanelSettings(new_run_backend="tickgym", new_run_fresh=True, track="lapmap")
    assert panel.fresh_headless_config(lap) == BIG
    assert (panel.CONFIGS_DIR / BIG).is_file() and (panel.CONFIGS_DIR / SHORT).is_file()


def test_any_other_run_or_a_chosen_config_is_left_as_it_was(runs: Path) -> None:
    for choices in (
        {"new_run_backend": "tickgym", "new_run_source": "big"},  # carries a champion on
        {"new_run_backend": "live", "new_run_fresh": True},  # the live game's own recipe
        {"new_run_backend": "tickgym", "new_run_fresh": True, "new_run_config": SMALL},
        {"new_run_backend": "tickgym", "new_run_fresh": True, "new_run_recipe": SMALL},
        {"new_run_backend": "league", "new_run_fresh": True},
    ):
        settings = panel.PanelSettings(**choices)
        assert panel.fresh_headless_config(settings) is None, choices
    small = ["--config", str(panel.CONFIGS_DIR / SMALL)]
    fresh = {"new_run_backend": "tickgym", "new_run_fresh": True}
    chosen = panel.PanelSettings(**fresh, new_run_config=SMALL)
    assert panel.new_run_arguments(chosen, SMALL)[:2] == small
    recipe = panel.PanelSettings(**fresh, new_run_recipe=SMALL)
    assert panel.new_run_arguments(recipe, V2)[:2] == small
    live = panel.PanelSettings(new_run_fresh=True)
    assert panel.new_run_arguments(live, V2)[:2] == ["--config", str(panel.CONFIGS_DIR / V2)]


# --------------------------------------------------------------------------------------
# Item 19: the sight and network a continued run really gets
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("choices", "words"),
    [
        # A league on a lap-made map, Lidar on Auto, continuing a no-lap league's champion.
        (
            {"new_run_backend": "league_gpu", "new_run_source": "seeing", "track": "lapmap"},
            r"the champion of 'seeing' sees with lidar, but this new run would have none "
            r"\(Lidar is on Auto, which gives lidar only on a map added with no lap, and Lap "
            r"Map was added from a lap\)\. .*set Lidar on the Advanced tab to On",
        ),
        # The other way round: a no-lap map gives lidar, the champion has none.
        (
            {"new_run_backend": "tickgym", "new_run_source": "big", "track": "nolap"},
            r"the champion of 'big' has no lidar, but this new run would see with lidar "
            r"\(Lidar is on Auto, .* Wild was added with no lap\)\. .*to Off",
        ),
        (
            {"new_run_backend": "league", "new_run_source": "seeing", "gym_sight": "off"},
            r"sees with lidar, but this new run would have none \(Lidar is Off on the "
            r"Advanced tab\)",
        ),
        # The source397b driver (no source named) has no lidar either.
        (
            {"new_run_backend": "tickgym", "track": "nolap"},
            r"the source397b driver has no lidar, but this new run would see with lidar",
        ),
        # The network on Plain (the default) and a SimBa champion.
        (
            {"new_run_backend": "league_gpu", "new_run_source": "simba"},
            r"the champion of 'simba' is built as simba-v1, but this new run would be built as "
            r"plain layers\. .*set the network on the Advanced tab to SimBa \(simba-v1\)",
        ),
        (
            {"new_run_backend": "tickgym", "new_run_source": "big", "gym_network": "simba-v1"},
            r"the champion of 'big' is built as plain layers, but this new run would be built "
            r"as simba-v1",
        ),
        # The live game has no lidar and plain layers only.
        (
            {"new_run_backend": "live", "new_run_source": "seeing"},
            r"sees with lidar, but this new run would have none \(the live game has none\)\. "
            r".*choose a headless run",
        ),
        (
            {"new_run_backend": "live", "new_run_source": "simba"},
            r"a run in the live game is built of plain layers only",
        ),
        # IQN too: an IQN league with lidar continued on a lap-made map.
        (
            {
                "new_run_backend": "league_gpu", "new_run_method": "iqn",
                "new_run_source": "iqnlg", "track": "lapmap",
            },
            r"the champion of 'iqnlg' sees with lidar, but this new run would have none",
        ),
    ],
)
def test_a_continued_run_must_really_see_and_be_built_as_its_champion(
    runs: Path, choices: dict[str, Any], words: str
) -> None:
    with pytest.raises(ValueError, match=words):
        panel.check_advanced_choices(panel.PanelSettings(**choices))


def test_what_matches_its_champion_is_let_through(runs: Path) -> None:
    for choices in (
        # Auto gives lidar on a no-lap map, as the no-lap champion has.
        {"new_run_backend": "league_gpu", "new_run_source": "seeing", "track": "nolap"},
        {"new_run_backend": "tickgym", "new_run_source": "seeing", "gym_sight": "on"},
        {"new_run_backend": "league_gpu", "new_run_source": "big", "track": "lapmap"},
        {"new_run_backend": "tickgym", "new_run_source": "simba", "gym_network": "simba-v1"},
        {"new_run_backend": "live", "new_run_source": "big"},
        {"new_run_backend": "live", "new_run_source": "live"},
        {"new_run_backend": "live"},  # the source397b driver in the live game
        {
            "new_run_backend": "league_gpu", "new_run_method": "iqn",
            "new_run_source": "iqnlg", "track": "nolap",
        },
        # From scratch there is nothing to match.
        {"new_run_backend": "league_gpu", "new_run_fresh": True, "track": "nolap"},
        {"new_run_backend": "tickgym", "new_run_fresh": True, "gym_network": "simba-v1"},
    ):
        panel.check_advanced_choices(panel.PanelSettings(**choices))
    # What the run will really get, as the trainer works it out.
    assert panel.new_run_sight(panel.PanelSettings(new_run_backend="tickgym", track="nolap")) == (
        trainer_tool.NO_LAP_SIGHT
    )
    assert panel.new_run_sight(panel.PanelSettings(new_run_backend="tickgym")) is None
    assert panel.new_run_sight(panel.PanelSettings(track="nolap")) is None  # the live game
    assert panel.new_run_network(panel.PanelSettings(new_run_backend="league")) is None


def test_the_new_runs_sight_is_the_one_the_trainer_gives(runs: Path) -> None:
    """The panel's rule and the trainer's (tools/train_forever.py, new_run_sight) agree for
    every Lidar choice on both kinds of map."""

    for track_id in ("lapmap", "nolap"):
        track = panel.find_track(track_id)
        for sight in ("auto", "on", "off"):
            settings = panel.PanelSettings(
                new_run_backend="tickgym", track=track_id, gym_sight=sight
            )
            args = _parsed(panel.gym_arguments(settings))
            assert panel.new_run_sight(settings) == trainer_tool.new_run_sight(args, track)


# --------------------------------------------------------------------------------------
# Item 9: no "fits new critics" claim
# --------------------------------------------------------------------------------------


def test_the_panel_no_longer_says_a_run_from_a_gpu_league_fits_new_critics() -> None:
    text = (ROOT / "tools" / "forever_control_panel.py").read_text(encoding="utf-8")
    assert "fits new critics" not in text
    words = " ".join(text.replace("#", " ").split())  # the comment's lines as one text
    assert "does not fit new critics" in words


# --------------------------------------------------------------------------------------
# Item 18: sessions of another copy of the trainer
# --------------------------------------------------------------------------------------


class FakePsutil(types.ModuleType):
    """psutil's process list, as made up by a test."""

    class NoSuchProcess(Exception):
        pass

    class AccessDenied(Exception):
        pass

    def __init__(self, processes: list[Any]) -> None:
        super().__init__("psutil")
        self.processes = processes

    def process_iter(self, _fields: list[str]) -> list[Any]:
        return self.processes


def _process(pid: int, words: list[str], cwd: str | None = None, name: str = "python.exe") -> Any:
    def folder() -> str:
        if cwd is None:
            raise FakePsutil.AccessDenied()
        return cwd

    return types.SimpleNamespace(info={"pid": pid, "name": name, "cmdline": words}, cwd=folder)


@pytest.fixture
def another_copy(tmp_path: Path) -> Path:
    """Another copy of the project, in a folder with a space and non-English letters."""

    script = tmp_path / "Sam Rivers" / "kopie-ä" / "tools" / "train_forever.py"
    script.parent.mkdir(parents=True)
    script.write_text("", encoding="utf-8")
    return script


def test_only_this_folders_trainer_is_the_panels_own(
    another_copy: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine, relative = str(panel.TRAINER_SCRIPT), "tools/train_forever.py"
    processes = [
        _process(11, ["python", "-u", mine, "train", "--run-name", "mine"]),
        _process(12, ["python", str(another_copy), "train", "--run-name", "dev-iqn-1"]),
        # Named from the folder it was started in: this folder, and the other copy's.
        _process(13, ["python", relative, "play"], cwd=str(panel.PROJECT_ROOT)),
        _process(
            14, ["python", relative, "train", "--run-name", "q"],
            cwd=str(another_copy.parent.parent),
        ),
        # A folder that cannot be read: not counted as this panel's.
        _process(15, ["python", relative, "train", "--run-name", "z"]),
        # A league's car, and programs that are not a trainer session.
        _process(16, ["python", mine, "train", "--run-name", "lg-m01", "--league", "lg"]),
        _process(17, ["python", "other.py", "train"]),
        _process(18, [mine, "train"], name="notepad.exe"),
    ]
    monkeypatch.setitem(sys.modules, "psutil", FakePsutil(processes))
    found = panel.find_trainer_processes()
    assert [(each.pid, each.kind, each.run, each.own) for each in found] == [
        (11, "train", "mine", True),
        (12, "train", "dev-iqn-1", False),
        (13, "play", "main", True),
        (14, "train", "q", False),
        (15, "train", "z", False),
    ]
    assert found[1].copy_words() == str(another_copy.parent.parent)
    assert found[4].script is None and found[4].copy_words() == "a folder this panel cannot read"
    # PANEL_LINK's view is as before: every copy's sessions, as (pid, kind, run).
    assert panel.find_driver_processes() == [
        (11, "train", "mine"), (12, "train", "dev-iqn-1"), (13, "play", "main"),
        (14, "train", "q"), (15, "train", "z"),
    ]  # fmt: skip
    assert panel.is_this_trainer(panel.TRAINER_SCRIPT)
    assert not panel.is_this_trainer(another_copy)
    assert not panel.is_this_trainer(another_copy.parent / "gone.py")  # not there at all
    assert not panel.is_this_trainer(None)
    assert panel.trainer_script(["python", "x.py"], lambda: "C:/") is None


def _view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: Any) -> Any:
    """What the panel's Start, Stop and status use of the panel."""

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(panel, "league_size", lambda run: 0)
    view = types.SimpleNamespace(
        child=None, child_kind=None, child_exit=None, external=[], others=[],
        _others_said=set(), run_name="mine", run_root=tmp_path / "mine",
        settings=panel.PanelSettings(), stop_requested_at=None, last_log_line="",
        monitor=types.SimpleNamespace(status={}, last_session_outcome=None),
        _update_state="", log=[], _fine_tuning=lambda: None,
        _refresh_status=lambda: None, _refresh_footer=lambda: None,
    )  # fmt: skip
    view._append_log = lambda text, **options: view.log.append(text)
    view._running = lambda: panel.ControlPanel._running(view)
    view._state = lambda: panel.ControlPanel._state(view)
    for name, value in changes.items():
        setattr(view, name, value)
    return view


def test_another_copys_session_holds_start_back_and_is_never_sent_a_stop_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, another_copy: Path
) -> None:
    other = panel.TrainerProcess(12, "train", "mine", another_copy, False)
    own = panel.TrainerProcess(11, "train", "queued", panel.TRAINER_SCRIPT, True)
    view = _view(tmp_path, monkeypatch)
    panel.ControlPanel._take_processes(view, [own, other])
    assert view.external == [(11, "train", "queued")] and view.others == [other]
    assert len(view.log) == 1
    assert "another copy of the trainer is training run 'mine'" in view.log[0]
    assert str(another_copy.parent.parent) in view.log[0]
    panel.ControlPanel._take_processes(view, [other])  # told about once
    assert len(view.log) == 1
    # Not this panel's: nothing runs, as far as Stop and the run's own tiles go ...
    assert panel.ControlPanel._running(view) == (False, None, None)
    assert panel.ControlPanel._state(view) == ("Busy", "another copy is training", panel.WARNING)
    # ... Stop writes no stop file here (even for a run of the same name) and says why ...
    panel.ControlPanel.request_stop(view)
    assert not (tmp_path / "mine" / STOP_FILE).exists()
    assert view.log[-1].startswith("Not stopped: another copy of the trainer")
    # ... and Start and Play wait for it.
    monkeypatch.setattr(panel.subprocess, "Popen", lambda *a, **k: pytest.fail("started"))
    view._stop_capture = lambda: None
    panel.ControlPanel._spawn(view, "train", [])
    assert view.log[-1].startswith("Not started: another copy of the trainer is training")
    buttons = {name: types.SimpleNamespace(state=None) for name in ("start", "play", "stop")}
    for name, button in buttons.items():
        button.configure = lambda shown=button, **options: setattr(shown, "state", options["state"])
        setattr(view, f"{name}_button", button)
    view.pill = types.SimpleNamespace(set=lambda *shown: None)
    panel.ControlPanel._refresh_status(view)
    assert {name: button.state for name, button in buttons.items()} == {
        "start": "disabled", "play": "disabled", "stop": "disabled"
    }  # fmt: skip


def test_this_folders_own_session_is_still_stopped_with_its_stop_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    view = _view(tmp_path, monkeypatch)
    panel.ControlPanel._take_processes(
        view, [panel.TrainerProcess(11, "train", "mine", panel.TRAINER_SCRIPT, True)]
    )
    assert view.log == [] and view.others == []
    assert panel.ControlPanel._running(view) == (True, "train", "mine")
    panel.ControlPanel.request_stop(view)
    assert (tmp_path / "mine" / STOP_FILE).is_file()
    assert view.log[-1].startswith("Stop requested")
    # Nothing at all running: as before.
    idle = _view(tmp_path / "idle", monkeypatch)
    panel.ControlPanel.request_stop(idle)
    assert idle.log == ["Nothing is running."]


def test_another_copys_session_keeps_the_panel_off_the_games_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, another_copy: Path
) -> None:
    """Recording a lap for a new map and reading the car hold the game's only telemetry
    connection, which another copy's session may be using: they wait, as for the panel's own."""

    monkeypatch.setattr(panel, "game_is_running", lambda: True)
    monkeypatch.setattr(panel, "track_for_map", lambda uid, preferred="": None)  # a new map
    monkeypatch.setattr(panel, "run_backend", lambda run: None)
    monkeypatch.setattr(panel, "read_car_pose", lambda: "the car was read")
    other = panel.TrainerProcess(12, "train", "dev-iqn-1", another_copy, False)
    busy = _game_users(tmp_path, monkeypatch, [other])
    assert busy.captures == []
    assert busy.messages[-1]["text"].startswith(
        "Not now: another copy of the trainer is training run 'dev-iqn-1'"
    )
    assert "Recording a lap needs the game's telemetry." in busy.messages[-1]["text"]
    assert busy.said and "another copy of the trainer is training run 'dev-iqn-1'" in busy.said[0]
    assert busy.said[0].endswith("stop it from that copy first: it may be using the game")
    assert busy.events.empty()
    # Nothing else running: as before, the lap is recorded and the car is read.
    free = _game_users(tmp_path, monkeypatch, [])
    assert free.captures == ["NewMapUid", "NewMapUid"] and free.said == []
    kind, (_callback, result) = free.events.get(timeout=30)
    assert (kind, result) == ("car_pose", "the car was read")


def _game_users(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, others: list[Any]) -> Any:
    """Follow the game onto a new map, press "Add the map I am on" and ask for the car's
    pose, with ``others`` running; what was started and said."""

    view = _view(
        tmp_path, monkeypatch, others=others, _capture=None, _map_note="",
        settings=panel.PanelSettings(follow_game_map=True), events=queue.Queue(),
        game_map=types.SimpleNamespace(poll=lambda: "NewMapUid"),
        _map_file_for=lambda uid: tmp_path / "new.Map.Gbx", _stop_capture=lambda: None,
        captures=[], messages=[], said=[],
    )  # fmt: skip
    view._start_capture = lambda uid, map_file: view.captures.append(uid)
    view.settings_message = types.SimpleNamespace(
        configure=lambda **options: view.messages.append(options)
    )
    view._say_about_map = lambda text, error=False: view.log.append(text)
    panel.ControlPanel._follow_game_map(view)
    assert panel.ControlPanel._add_current_map(view)
    panel.ControlPanel.request_car_pose(view, view.said.append)
    return view


# --------------------------------------------------------------------------------------
# Item 26: the first read of a run, off the window's thread
# --------------------------------------------------------------------------------------


def _laps(root: Path, count: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {"event": "training_episode", "episode": number, "finish_time_ms": 16_000 + number}
        )
        for number in range(1, count + 1)
    ]
    (root / EVENTS_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _reader_view(root: Path) -> Any:
    view = types.SimpleNamespace(
        run_root=root, events=queue.Queue(), monitor=panel.RunMonitor(root),
        _monitor_reading=None, _monitor_wanted=None, shown=0,
    )  # fmt: skip
    view._load_monitor = lambda: panel.ControlPanel._load_monitor(view)
    view._refresh_tiles = lambda: setattr(view, "shown", view.shown + 1)
    return view


def _next_read(view: Any) -> tuple[Path, Any]:
    kind, payload = view.events.get(timeout=30)
    assert kind == "monitor_read"
    return payload


def test_a_runs_log_is_read_on_a_worker_thread_and_then_shown(tmp_path: Path) -> None:
    _laps(tmp_path / "long", 500)
    monitor = panel.read_run_monitor(tmp_path / "long")
    assert len(monitor.laps) == 500 and len(monitor.rolling_mean(20)) == 500
    view = _reader_view(tmp_path / "long")
    placeholder = view.monitor
    panel.ControlPanel._load_monitor(view)
    assert view._monitor_wanted == tmp_path / "long"  # the tick does not poll meanwhile
    root, read = _next_read(view)
    assert placeholder.laps == []  # the window's own monitor was never touched by the thread
    panel.ControlPanel._on_monitor_read(view, root, read)
    assert view.monitor is read and len(view.monitor.laps) == 500
    assert view._monitor_wanted is None and view._monitor_reading is None and view.shown == 1
    # From now on the window's thread reads only what is new.
    with (tmp_path / "long" / EVENTS_FILE).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "training_episode", "episode": 501}) + "\n")
    assert view.monitor.poll() and len(view.monitor.laps) == 501


def test_a_run_chosen_during_a_read_is_read_next_and_the_old_read_dropped(
    tmp_path: Path,
) -> None:
    _laps(tmp_path / "first", 30)
    _laps(tmp_path / "second", 7)
    view = _reader_view(tmp_path / "first")
    panel.ControlPanel._load_monitor(view)
    view.run_root = tmp_path / "second"  # the run on screen changes (_switch_run) ...
    view.monitor = panel.RunMonitor(view.run_root)
    panel.ControlPanel._load_monitor(view)  # ... and asks for a read: one at a time
    first = _next_read(view)
    assert first[0] == tmp_path / "first" and len(first[1].laps) == 30
    panel.ControlPanel._on_monitor_read(view, *first)  # dropped; the second run is read now
    assert view.shown == 0 and view._monitor_reading == tmp_path / "second"
    panel.ControlPanel._on_monitor_read(view, *_next_read(view))
    assert len(view.monitor.laps) == 7 and view.shown == 1 and view._monitor_wanted is None


def test_a_read_that_fails_leaves_the_reading_to_the_windows_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_root: Path) -> Any:
        raise MemoryError

    monkeypatch.setattr(panel, "read_run_monitor", fail)
    _laps(tmp_path / "run", 3)
    view = _reader_view(tmp_path / "run")
    placeholder = view.monitor
    panel.ControlPanel._load_monitor(view)
    root, read = _next_read(view)
    assert read is None
    panel.ControlPanel._on_monitor_read(view, root, read)
    assert view.monitor is placeholder and view._monitor_wanted is None  # polled as before
    assert view.monitor.poll() and len(view.monitor.laps) == 3
