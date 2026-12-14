"""The control panel's Advanced tab: what each setting tells the trainer, what is refused,
how the settings are kept, and the recipe editor."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_league import BOARD_RECORD_FILE
from tmrl_speedrun.forever_training import RUN_FILE, STATE_FILE, SessionLimits, write_run_config
from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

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


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Runs with a champion to start from: a big driver, a small one, one with lidar and the
    SimBa network, and a live-game run. Returns the map file they drive."""

    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    for name, config, backend in (
        ("big", BIG, TickGymSettings(map_path=map_file)),
        ("small", SMALL, TickGymSettings(map_path=map_file)),
        ("seeing", BIG, TickGymSettings(map_path=map_file, sight="rays-v1", network="simba-v1")),
        ("live", V2, None),
    ):
        write_run_config(tmp_path / name, f"configs/{config}")
        if backend is not None:
            record_run_backend(tmp_path / name / RUN_FILE, backend)
        (tmp_path / name / STATE_FILE).write_bytes(b"")
        (tmp_path / name / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return map_file


def _new(**choices: Any) -> list[str]:
    return panel.new_run_arguments(panel.PanelSettings(**choices), V2)


def _parsed(arguments: list[str]) -> Any:
    """What the trainer makes of the options: every one must be one it accepts."""

    return trainer_tool.build_parser().parse_args(["train", "--run-name", "next", *arguments])


def test_with_every_advanced_setting_at_its_default_the_command_is_as_before(
    runs: Path,
) -> None:
    gym = ["--backend", "tickgym", "--map", str(runs)]
    gpu = [
        *gym, "--league-members", "10", "--shared-learner", "cuda", "--learner-lean",
        "--learner-replay-on-card", "--learner-fast",
    ]  # fmt: skip
    config = ["--config", str(panel.CONFIGS_DIR / V2)]
    # A one-car headless run from scratch does not take V2, the live game's fine-tune recipe.
    fresh_config = ["--config", str(panel.CONFIGS_DIR / BIG)]
    expected = {
        ("live", False, ""): config,
        ("live", True, ""): [*config, "--fresh", "--no-rollback"],
        ("live", False, "live"): [*config, "--source-run", "live"],
        ("tickgym", False, ""): [*config, *gym],
        ("tickgym", True, ""): [*fresh_config, *gym, "--fresh", "--no-rollback"],
        ("tickgym", False, "big"): [*config, *gym, "--source-run", "big"],
        ("league", True, ""): [
            *gym, "--fresh", "--no-rollback", "--league-members", "10",
            "--league-recipe", "calm", "--adopt-margin-ms", "1000",
        ],
        ("league", False, "big"): [
            *gym, "--league-members", "10", "--league-recipe", "calm-only", "--no-rollback",
            "--adopt-margin-ms", "300", "--source-run", "big",
        ],
        ("league", False, "small"): [*gym, "--league-members", "10", "--source-run", "small"],
        ("league_gpu", True, ""): [*gpu, "--fresh"],
        ("league_gpu", False, "big"): [*gpu, "--source-run", "big"],
    }  # fmt: skip
    for (backend, fresh, source), command in expected.items():
        settings = panel.PanelSettings(
            new_run_backend=backend, new_run_fresh=fresh, new_run_source=source
        )
        assert panel.new_run_arguments(settings, V2) == command, (backend, fresh, source)
        assert "Advanced" not in panel.describe_new_run(settings)
        # A run in the live game is tested by the old rule while the tab holds the new one.
        live_rule = ["--laps-per-side", "3", "--promote-margin-ms", "100"]
        session = live_rule if backend == "live" else []
        assert panel.session_arguments(settings, "brand-new") == session
        _parsed(command)
    short = panel.PanelSettings(new_run_backend="league_gpu", new_run_fresh=True)
    short.new_run_reward = "short"
    league_config = ["--league-config", str(panel.CONFIGS_DIR / SHORT)]
    assert panel.new_run_arguments(short, V2) == [*gpu, *league_config, "--fresh"]
    # No setting of the tab leaves its default by itself.
    defaults = panel.advanced_values(panel.PanelSettings())
    assert defaults["learner_start_tries"] == 0.0 and defaults["new_run_recipe"] == ""
    assert panel.PanelSettings().limits() == SessionLimits(polish_after_stall_minutes=120.0)


def test_each_gpu_learner_setting_is_passed_for_a_gpu_league_only(runs: Path) -> None:
    changed = {
        "learner_batch": 2048, "learner_testers": 3, "learner_replay_rows": 1_000_000,
        "learner_average": 0.995, "learner_explore": False, "learner_critic_warmup": 5000,
        "learner_scouts": 2, "learner_practice": True, "learner_start_tries": 0.25,
        "learner_lean": False, "learner_replay_on_card": False, "learner_fast": True,
    }  # fmt: skip
    fresh = _new(new_run_backend="league_gpu", new_run_fresh=True, **changed)
    assert fresh[fresh.index("cuda") + 1 :] == [
        "--learner-fast", "--learner-batch", "2048", "--learner-testers", "3",
        "--learner-replay-rows", "1000000", "--learner-average", "0.995",
        "--no-learner-explore", "--learner-scouts", "2", "--learner-practice",
        "--learner-start-tries", "0.25", "--fresh",
    ]  # fmt: skip
    parsed = _parsed(fresh)
    assert (parsed.learner_batch, parsed.learner_testers, parsed.learner_average) == (
        2048, 3, 0.995,
    )  # fmt: skip
    assert parsed.no_learner_explore and parsed.learner_practice and parsed.learner_scouts == 2
    assert parsed.learner_start_tries == 0.25 and parsed.learner_replay_rows == 1_000_000
    assert not parsed.learner_lean and not parsed.learner_replay_on_card and parsed.learner_fast
    # The critics' warm-up is for a league that goes on from a champion; the extra
    # randomness for one from scratch.
    onward = _new(new_run_backend="league_gpu", new_run_source="big", **changed)
    assert "--learner-critic-warmup" in onward and "--no-learner-explore" not in onward
    assert _parsed(onward).learner_critic_warmup == 5000
    assert "--learner-critic-warmup" not in fresh
    described = panel.describe_new_run(
        panel.PanelSettings(new_run_backend="league_gpu", new_run_fresh=True, **changed)
    )
    assert "Advanced: 2048 samples per update, 3 testing cars" in described
    assert "random start pedals on 25% of laps" in described
    # None of them means anything to another kind of run.
    for backend, source in (("league", "big"), ("tickgym", "big"), ("live", "live")):
        command = _new(new_run_backend=backend, new_run_source=source, **changed)
        assert not any(word.startswith("--learner") for word in command), backend
        assert "--no-learner-explore" not in command
        assert "Advanced" not in panel.describe_new_run(
            panel.PanelSettings(new_run_backend=backend, new_run_source=source, **changed)
        )


def test_what_the_driver_sees_is_passed_for_headless_runs_only(runs: Path) -> None:
    seeing = {"gym_sight": "on", "gym_network": "simba-v1", "gym_steering": "direct_v1"}
    for backend in ("tickgym", "league", "league_gpu"):
        command = _new(new_run_backend=backend, new_run_fresh=True, gym_seed=7, **seeing)
        parsed = _parsed(command)
        assert (parsed.gym_sight, parsed.gym_network) == ("rays-v1", "simba-v1"), backend
        assert (parsed.gym_steering, parsed.gym_seed) == ("direct_v1", 7)
    blind = _new(new_run_backend="tickgym", new_run_fresh=True, gym_sight="off")
    assert _parsed(blind).gym_no_sight and "--gym-sight" not in blind
    # Steering and the seed mean nothing to the live game; they are left out.
    live = _new(gym_steering="direct_v1", gym_seed=7)
    assert not any(word.startswith("--gym") for word in live)
    # A run that continues a champion with lidar and SimBa may say so.
    same = _new(new_run_backend="league_gpu", new_run_source="seeing", **seeing)
    assert same[-2:] == ["--source-run", "seeing"]


def test_a_league_without_a_gpu_learner_takes_its_own_take_over_margin(runs: Path) -> None:
    fresh = _new(new_run_backend="league", new_run_fresh=True, adopt_margin_ms=250)
    assert fresh[-2:] == ["--adopt-margin-ms", "250"] and fresh.count("--adopt-margin-ms") == 1
    big = _new(new_run_backend="league", new_run_source="big", adopt_margin_ms=0)
    assert big[big.index("--adopt-margin-ms") + 1] == "0" and big.count("--adopt-margin-ms") == 1
    small = _new(new_run_backend="league", new_run_source="small", adopt_margin_ms=500)
    assert small[-4:] == ["--adopt-margin-ms", "500", "--source-run", "small"]
    assert _parsed(small).adopt_margin_ms == 500.0
    for backend in ("league_gpu", "tickgym"):
        command = _new(new_run_backend=backend, new_run_fresh=True, adopt_margin_ms=250)
        assert "--adopt-margin-ms" not in command, backend


def test_learner_threads_are_for_a_single_run_each_time_it_starts(
    runs: Path, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import LeagueSpec, default_members, record_league_spec

    single = panel.PanelSettings(new_run_backend="tickgym", torch_threads=4)
    assert panel.session_arguments(single, "brand-new") == ["--torch-threads", "4"]
    assert panel.session_arguments(single, "big") == ["--torch-threads", "4"]  # it exists
    assert _parsed(panel.session_arguments(single, "big")).torch_threads == 4
    league = dataclasses.replace(single, new_run_backend="league_gpu")
    assert panel.session_arguments(league, "brand-new") == []
    # A league that exists is a league, whatever a new run would be.
    write_run_config(tmp_path / "lg", f"configs/{BIG}")
    record_league_spec(tmp_path / "lg" / RUN_FILE, LeagueSpec(members=default_members("lg", 3)))
    assert panel.session_arguments(single, "lg") == []
    # The threads are not part of making a run.
    assert "--torch-threads" not in panel.new_run_arguments(single, V2)


def test_a_chosen_recipe_replaces_the_usual_one_for_every_kind_of_run(runs: Path) -> None:
    path = str(panel.CONFIGS_DIR / BIG)
    single = _new(new_run_backend="tickgym", new_run_source="big", new_run_recipe=BIG)
    assert single[:2] == ["--config", path]
    cpu = _new(new_run_backend="league", new_run_fresh=True, new_run_recipe=BIG)
    assert cpu[-2:] == ["--league-config", path] and "--config" not in cpu
    gpu_settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_recipe=BIG
    )
    gpu_settings.new_run_reward = "short"
    gpu = panel.new_run_arguments(gpu_settings, V2)
    assert gpu.count("--league-config") == 1 and gpu[gpu.index("--league-config") + 1] == path
    assert panel.new_run_config_name(gpu_settings) == BIG
    assert "recipe " + BIG in panel.describe_new_run(gpu_settings)
    assert "short look-ahead" not in panel.describe_new_run(gpu_settings)
    for command in (single, cpu, gpu):
        _parsed(command)


@pytest.mark.parametrize(
    ("choices", "words"),
    [
        ({"gym_sight": "on"}, "lidar works only in the simulator"),
        ({"gym_network": "simba-v1"}, "for headless runs only"),
        (
            {"new_run_backend": "league_gpu", "new_run_fresh": True, "learner_testers": 12},
            "cannot have 12 cars that test",
        ),
        (
            {"new_run_backend": "league_gpu", "new_run_fresh": True, "learner_scouts": 9},
            "at most 8 can be detour scouts",
        ),
        ({"new_run_recipe": "gone.toml"}, "not in configs/ any more"),
        (
            {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_recipe": SMALL},
            "learns the larger driver",
        ),
        (
            {"new_run_backend": "league", "new_run_source": "small", "new_run_recipe": BIG},
            "builds another driver than the champion of 'small'",
        ),
        (
            {"new_run_backend": "league_gpu", "new_run_source": "big", "gym_sight": "on"},
            "the champion of 'big' has no lidar",
        ),
        (
            {"new_run_backend": "league_gpu", "new_run_source": "seeing", "gym_sight": "off"},
            "the champion of 'seeing' sees with lidar",
        ),
        (
            {"new_run_backend": "league_gpu", "new_run_source": "big", "gym_network": "simba-v1"},
            "is built as plain layers",
        ),
        ({"new_run_backend": "tickgym", "gym_sight": "on"}, "the source397b driver has no lidar"),
    ],
)
def test_impossible_choices_are_refused_before_the_trainer_starts(
    runs: Path, choices: dict[str, Any], words: str
) -> None:
    with pytest.raises(ValueError, match=words):
        _new(**choices)


def test_the_advanced_settings_are_saved_and_read_back(tmp_path: Path) -> None:
    changed = panel.PanelSettings(
        learner_batch=2048, learner_testers=3, learner_replay_rows=1_000_000,
        learner_replay_on_card=False, learner_fast=False, learner_lean=False,
        learner_average=0.995, learner_explore=False, learner_critic_warmup=5000,
        adopt_margin_ms=0, torch_threads=4, gym_sight="off", gym_network="simba-v1",
        gym_steering="direct_v1", gym_seed=7, learner_scouts=2, learner_practice=True,
        learner_start_tries=0.25, stop_below_seconds=15.5, new_run_recipe=BIG,
    )  # fmt: skip
    file = tmp_path / "control-panel.json"
    file.write_text(json.dumps({"settings": dataclasses.asdict(changed)}), encoding="utf-8")
    loaded = panel.PanelSettings.from_json(json.loads(file.read_text(encoding="utf-8"))["settings"])
    assert panel.advanced_values(loaded) == panel.advanced_values(changed)
    # A settings file from before the tab has none of them: they are the tested defaults.
    old = {"run_name": "main", "stop_mode": "laps", "stop_laps": 40, "league_cars": 6}
    loaded = panel.PanelSettings.from_json(old)
    assert panel.advanced_values(loaded) == panel.advanced_values(panel.PanelSettings())
    assert (loaded.stop_laps, loaded.league_cars) == (40, 6)
    # Values that cannot be are put back to their defaults, one by one.
    bad = panel.PanelSettings.from_json(
        {
            "learner_batch": 10, "learner_average": 2.0, "learner_replay_rows": 1.5,
            "torch_threads": True, "gym_sight": "x-ray", "gym_network": "huge",
            "gym_steering": "wheel", "new_run_recipe": "../../evil.toml",
            "learner_start_tries": 5.0, "learner_testers": 0, "stop_below_seconds": "soon",
            "learner_explore": "no",
        }
    )  # fmt: skip
    assert panel.advanced_values(bad) == panel.advanced_values(panel.PanelSettings())
    # A true in the file is no share of forced start pedals.
    assert panel.PanelSettings.from_json({"learner_start_tries": True}).learner_start_tries == 0
    assert panel.PanelSettings.from_json({"learner_batch": None}).learner_batch is None


def test_the_tabs_boxes_are_read_in_words(runs: Path) -> None:
    base = panel.PanelSettings()
    read = panel.read_advanced(
        base,
        {
            "learner_batch": "2,048", "learner_replay_rows": "Auto", "learner_average": "off",
            "stop_below_seconds": "15.5", "gym_seed": "7", "learner_start_tries": "0",
            "learner_fast": False, "gym_sight": "on", "new_run_recipe": "",
        },
    )  # fmt: skip
    assert (read.learner_batch, read.learner_replay_rows, read.learner_average) == (
        2048, None, None,
    )  # fmt: skip
    assert (read.stop_below_seconds, read.gym_seed, read.learner_fast) == (15.5, 7, False)
    assert read.gym_sight == "on" and base.learner_batch is None  # the base is left alone
    for texts, words in (
        ({"learner_batch": "lots"}, "Samples per update: 'lots' is not a whole number"),
        ({"learner_batch": "16"}, "Samples per update must be from 32 to 1,000,000"),
        ({"learner_average": "1"}, "must be from 0.5 to 0.9999"),
        ({"learner_testers": "0"}, "Cars that also test the driver must be from 1 to 16"),
        ({"learner_start_tries": "1.5"}, "must be from 0 to 1"),
        ({"gym_sight": "x-ray"}, "lidar is Auto, On or Off"),
        ({"new_run_recipe": "gone.toml"}, "not in configs/"),
    ):
        with pytest.raises(ValueError, match=words):
            panel.read_advanced(base, texts)
    assert panel.advanced_text("learner_batch", None) == "Auto"
    assert panel.advanced_text("stop_below_seconds", None) == "Off"
    assert panel.advanced_text("stop_below_seconds", 15.5) == "15.500"


def test_the_stop_rule_joins_the_other_stop_rules() -> None:
    below = panel.PanelSettings(stop_below_seconds=15.5, polish_when_stalled=False)
    assert below.limits() == SessionLimits(stop_below_ms=15_499)
    # With the PB rule too, whichever time is reached first stops training.
    both = dataclasses.replace(below, stop_at_pb=True, pb_seconds=15.2)
    assert both.limits().stop_below_ms == 15_499
    both = dataclasses.replace(below, stop_at_pb=True, pb_seconds=16.0)
    assert both.limits().stop_below_ms == 15_999
    assert _parsed(["--stop-below-seconds", "15.499"]).stop_below_seconds == 15.499


@pytest.fixture
def configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "configs"
    folder.mkdir()
    for name in (BIG, SMALL):
        shutil.copyfile(ROOT / "configs" / name, folder / name)
    # A recipe that leaves one value to the loader's default.
    text = (ROOT / "configs" / SMALL).read_text(encoding="utf-8")
    assert "num_quantiles = 32\n" in text
    (folder / "sparse.toml").write_text(text.replace("num_quantiles = 32\n", ""), "utf-8")
    monkeypatch.setattr(panel, "CONFIGS_DIR", folder)
    return folder


def _boxes(base: Path) -> dict[tuple[str, str], str]:
    """The editor's boxes as they are filled for ``base``."""

    loaded = load_config(base)
    return {
        (field.section, field.key): panel.recipe_text(field, panel.recipe_value(loaded, field))
        for field in panel.RECIPE_FIELDS
    }


def test_a_saved_recipe_is_the_base_with_only_the_edited_lines_changed(configs: Path) -> None:
    boxes = _boxes(configs / BIG)
    assert boxes[("algorithm", "hidden_sizes")] == "256, 256"
    assert boxes[("observation", "lookahead_m")] == "5, 10, 20, 35, 50, 75, 100, 150, 200"
    boxes.update(
        {
            ("algorithm", "gamma"): "0.99",
            ("reward", "finish"): "50",
            ("algorithm", "n_step"): "10",
            ("algorithm", "target_entropy"): "auto",
            ("observation", "lookahead_m"): "5, 10, 20, 35, 50, 75, 100, 150, 250",
        }
    )
    path = panel.write_custom_recipe(BIG, " Gamma-990 ", boxes)
    assert path == configs / "custom-gamma-990.toml"
    base = (configs / BIG).read_text(encoding="utf-8").splitlines()
    saved = path.read_text(encoding="utf-8").splitlines()
    top = saved.index(base[0])
    assert all(line.startswith("#") for line in saved[:top])
    assert saved[0] == f"# custom-gamma-990: saved by the control panel from {BIG}."
    assert "#   [algorithm] gamma 0.999 -> 0.99" in saved[:top]
    assert "#   [reward] finish 100 -> 50" in saved[:top]
    assert len(saved) - top == len(base)
    changed = [(old, new) for old, new in zip(base, saved[top:], strict=True) if old != new]
    assert changed == [
        ('name = "tmrl-qrsac-forever-tickgym-big-calm2"', 'name = "custom-gamma-990"'),
        (
            "lookahead_m = [5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0]",
            "lookahead_m = [5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 250.0]",
        ),
        ("finish = 100.0", "finish = 50.0"),
        ("gamma = 0.999", "gamma = 0.99"),
        ("target_entropy = -2.0", 'target_entropy = "auto"'),
        ("n_step = 5", "n_step = 10"),
    ]
    # The project's own loader takes it, with the numbers as edited.
    loaded = load_config(path)
    assert (loaded.algorithm.gamma, loaded.reward.finish, loaded.algorithm.n_step) == (
        0.99, 50.0, 10,
    )  # fmt: skip
    assert loaded.experiment.name == "custom-gamma-990"
    # It is offered with the other recipes, and known as one of the big driver's.
    assert panel.custom_recipes() == ["custom-gamma-990.toml"]
    assert panel.forever_configs()[-1] == "custom-gamma-990.toml"
    assert panel.recipe_base("custom-gamma-990.toml") == BIG
    assert panel.is_big_recipe("custom-gamma-990.toml")
    assert panel.driver_shape(path.name) != panel.driver_shape(BIG)  # another look-ahead
    assert panel.PanelSettings.from_json({"new_run_recipe": path.name}).new_run_recipe == (
        path.name
    )
    # Nothing changed is a copy under a new name.
    copy = panel.write_custom_recipe(BIG, "same", _boxes(configs / BIG))
    assert load_config(copy).algorithm == load_config(configs / BIG).algorithm
    assert "Changed: nothing but its name." in copy.read_text(encoding="utf-8")
    assert panel.driver_shape(copy.name) == panel.driver_shape(BIG)


def test_a_value_the_base_leaves_out_is_added_to_its_part(configs: Path) -> None:
    boxes = _boxes(configs / "sparse.toml")
    assert boxes[("algorithm", "num_quantiles")] == "32"  # the loader's default
    boxes[("algorithm", "num_quantiles")] = "16"
    path = panel.write_custom_recipe("sparse.toml", "fewer", boxes)
    assert load_config(path).algorithm.num_quantiles == 16
    saved = path.read_text(encoding="utf-8").splitlines()
    added = saved.index("num_quantiles = 16")
    assert saved[added - 1].startswith("actor_log_probability_semantics")
    assert saved[added + 1] == "" and saved[added + 2] == "[checkpoint]"
    assert not panel.is_big_recipe("custom-fewer.toml")


def test_the_recipe_writer_refuses_in_words_and_writes_nothing(configs: Path) -> None:
    before = {path.name: path.read_bytes() for path in configs.iterdir()}
    boxes = _boxes(configs / BIG)
    for base, name, edits, words in (
        (BIG, "Bad Name!", {}, "small letters, digits and -"),
        (BIG, "x" * 31, {}, "up to 30 characters"),
        ("gone.toml", "fine", {}, r"the recipe to start from \(gone.toml\) is not in configs/"),
        (BIG, "fine", {("algorithm", "gamma"): "lots"}, "\\(gamma\\): 'lots' is not"),
        (BIG, "fine", {("algorithm", "n_step"): "2.5"}, "is not a whole number"),
        (BIG, "fine", {("algorithm", "hidden_sizes"): ""}, "write one or more numbers"),
        (BIG, "fine", {("algorithm", "gamma"): "1.5"}, "would not load.*gamma must be"),
        (BIG, "fine", {("algorithm", "n_step"): "4"}, "would not load.*n_step"),
        (BIG, "fine", {("reward", "time_per_s"): "1"}, "would not load.*non-positive"),
        (BIG, "fine", {("observation", "lookahead_m"): "50, 5"}, "would not load.*sorted"),
        (BIG, "fine", {("algorithm", "tau"): "inf"}, "not a finite number"),
    ):
        with pytest.raises(ValueError, match=words):
            panel.write_custom_recipe(base, name, {**boxes, **edits})
    assert {path.name: path.read_bytes() for path in configs.iterdir()} == before
    # A name in use is refused; a recipe never replaces another.
    first = panel.write_custom_recipe(BIG, "mine", boxes)
    kept = first.read_bytes()
    with pytest.raises(ValueError, match=r"custom-mine\.toml already exists"):
        panel.write_custom_recipe(BIG, "custom-mine", {**boxes, ("algorithm", "gamma"): "0.9"})
    assert first.read_bytes() == kept
    assert {path.name for path in configs.iterdir()} == {*before, first.name}
    # The recipes that came with the trainer are as they were.
    for name in (BIG, SMALL):
        assert (configs / name).read_bytes() == (ROOT / "configs" / name).read_bytes()


def test_the_tabs_menus_and_defaults_are_the_trainers_own() -> None:
    # (Every option the tab sends is parsed by the trainer in the tests above.)
    assert set(panel.NETWORK_LABELS) - {panel.PLAIN_NETWORK} == set(trainer_tool.NETWORKS)
    assert set(panel.STEERING_LABELS) == set(trainer_tool.STEERING_MAPPINGS)
    assert panel.LIDAR == trainer_tool.NO_LAP_SIGHT
    defaults = trainer_tool.build_parser().parse_args(["train"])
    assert (defaults.gym_seed, defaults.learner_testers) == (
        panel.DEFAULT_GYM_SEED,
        panel.DEFAULT_TESTERS,
    )


def test_every_setting_of_the_tab_is_in_one_section_with_a_box_that_fits_it() -> None:
    defaults = panel.PanelSettings()
    names = [setting.name for section in panel.ADVANCED_SECTIONS for setting in section.settings]
    # The method and recipe have a section of their own, with the network in it (the method
    # and recipe menus are built on their own).
    names += [setting.name for setting in panel.RECIPE_SECTION_SETTINGS]
    assert sorted(names) == sorted(
        set(panel.ADVANCED_FIELDS) - {"new_run_recipe", "new_run_method"}
    )
    assert len({section.key for section in panel.ADVANCED_SECTIONS} | {"recipe"}) == len(
        panel.ADVANCED_SECTIONS
    ) + 1
    sections = [*(section.settings for section in panel.ADVANCED_SECTIONS),
                panel.RECIPE_SECTION_SETTINGS]  # fmt: skip
    for section in panel.ADVANCED_SECTIONS:
        assert section.title and section.summary and section.settings
    for settings in sections:
        for setting in settings:
            assert setting.where in panel.APPLIES and setting.label and setting.short
            default = getattr(defaults, setting.name)
            assert (setting.control == "check") == isinstance(default, bool), setting.name
            if setting.control == "spin":
                assert setting.name in panel.PanelSettings.LIMITS
            if setting.control == "menu":
                assert default in panel.ADVANCED_MENUS[setting.name]


def test_the_tab_at_the_tested_setup_reads_back_as_the_tested_setup() -> None:
    defaults = panel.PanelSettings()
    texts = {}
    for name in panel.ADVANCED_FIELDS:
        shown = panel.shown_advanced(name, getattr(defaults, name))
        menu = panel.ADVANCED_MENUS.get(name)
        if menu is not None:  # the tab turns a menu's words back into the setting's value
            shown = next(key for key, words in menu.items() if words == shown)
        elif name == "new_run_recipe":
            assert shown == panel.RECIPE_AUTO_LABEL
            shown = ""
        texts[name] = shown
    assert panel.read_advanced(defaults, texts) == defaults


def test_a_box_counts_as_changed_only_when_it_means_another_setting() -> None:
    same = panel.same_shown
    assert same("Auto", "auto") and same(" auto ", "Auto") and same("", "Auto")
    assert same("3,000,000", "3000000") and same("2", "2.0") and same("0.995", "0.9950")
    assert same(True, True) and not same(True, False)
    assert not same("2", "1") and not same("4096", "Auto") and not same("On", "Off")
    assert not same("Plain layers (tested)", "SimBa (simba-v1)")


def test_every_recipe_number_says_what_it_does_and_the_main_ones_come_first() -> None:
    for title, fields in panel.RECIPE_GROUPS:
        assert all(field.help for field in fields), title
        basics = [field.basic for field in fields]
        # Hiding the expert numbers leaves no gaps: the main ones are at the top.
        assert basics[0] and basics == sorted(basics, reverse=True), title
    field = next(field for field in panel.RECIPE_FIELDS if field.key == "hidden_sizes")
    assert panel.same_recipe_text(field, "256, 256", "256,256")
    assert not panel.same_recipe_text(field, "256, 256", "512, 512")


def test_the_recipe_menus_list_only_the_chosen_methods_recipes() -> None:
    gpu, live = panel.BACKEND_GPU_LEAGUE, panel.BACKEND_LIVE
    tqc = "tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml"
    assert panel.recipe_method(tqc) == panel.METHOD_TQC
    assert panel.recipe_method(BIG) == panel.recipe_method(SHORT) == panel.METHOD_QRSAC
    every = panel.forever_configs()
    by_method = {method: panel.recipes_for(method, live) for method in panel.METHOD_LABELS}
    # Each recipe is under one method, and on the live game every recipe is offered.
    assert sorted(by_method[panel.METHOD_QRSAC] + by_method[panel.METHOD_TQC]) == sorted(every)
    assert tqc in by_method[panel.METHOD_TQC] and tqc not in by_method[panel.METHOD_QRSAC]
    # A GPU league is offered the big recipes only.
    for method in panel.METHOD_LABELS:
        assert all(panel.is_big_recipe(name) for name in panel.recipes_for(method, gpu))
    assert V2 in panel.recipes_for(panel.METHOD_QRSAC, live)
    assert V2 not in panel.recipes_for(panel.METHOD_QRSAC, gpu)
    # The first offered is the tested one, not an old or a second-stage ("-slow") recipe.
    assert panel.first_recipe(panel.recipes_for(panel.METHOD_QRSAC, gpu)) == BIG
    assert panel.first_recipe(panel.recipes_for(panel.METHOD_TQC, gpu)) == tqc
    assert panel.first_recipe([]) == ""


def test_a_recipe_is_described_in_plain_words() -> None:
    words = panel.recipe_words(SHORT)
    assert words.startswith("QR-SAC, network 256 x 256")
    assert "looks about 10 s ahead (gamma 0.995)" in words
    assert "no finish or checkpoint bonus" in words
    assert "looks about 50 s ahead (gamma 0.999)" in panel.recipe_words(BIG)
    tqc = panel.recipe_words("tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml")
    assert tqc.startswith("TQC") and "drops the top 5 quantiles" in tqc
    assert panel.recipe_words("nothing-here.toml") == "nothing-here.toml cannot be read"


def test_a_saved_recipe_is_listed_under_its_own_method(configs: Path) -> None:
    boxes = _boxes(configs / BIG)
    tqc = panel.write_custom_recipe(
        BIG, "mine-tqc", {**boxes, ("algorithm", "drop_top_quantiles"): "5"}
    )
    plain = panel.write_custom_recipe(BIG, "mine", {**boxes, ("algorithm", "gamma"): "0.998"})
    gpu = panel.BACKEND_GPU_LEAGUE
    assert panel.recipes_for(panel.METHOD_TQC, gpu) == [tqc.name]
    assert plain.name in panel.recipes_for(panel.METHOD_QRSAC, gpu)
    assert "made from " + BIG in panel.recipe_words(tqc.name)


def test_a_folding_card_opens_and_closes_on_its_title() -> None:
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        page = tk.Frame(root, bg=panel.PAGE)  # as on the tab: a card's corners need its colour
        page.pack()
        fold = panel.FoldingCard(page, "What the driver sees", "Lidar and more.", 400)
        fold.frame.pack()
        fold.add(tk.Label(fold.body, text="a setting"))
        assert not fold.opened and not fold.body.winfo_manager()
        # A click anywhere on the title line opens it (the window is hidden, so no real click).
        for widget in (fold.head, *fold.head.winfo_children()):
            assert widget.bind("<Button-1>")
        fold.toggle()
        assert fold.opened and fold.body.winfo_manager() == "pack"
        fold.toggle()
        assert not fold.opened and not fold.body.winfo_manager()
        fold.set_state("1 changed", panel.BLUE)
        assert fold.state.cget("text") == "1 changed"
    finally:
        root.destroy()


# --------------------------------------------------------------------------------------
# The Settings tab: folding sections, as the Advanced tab's
# --------------------------------------------------------------------------------------


def test_every_box_of_the_settings_tab_is_in_one_section() -> None:
    placed = [name for section in panel.SETTINGS_SECTIONS for name in section.fields]
    assert sorted(placed) == sorted(panel.SETTINGS_FORM_KEYS)  # each box once, none left out
    defaults = panel.PanelSettings()
    for name, check in panel.SETTINGS_FORM_KEYS.items():
        if hasattr(defaults, name):  # the others hold words (menus and the new run's name)
            assert isinstance(getattr(defaults, name), bool) == check, name
    new_run = next(section for section in panel.SETTINGS_SECTIONS if section.key == "new")
    assert set(panel.NEW_RUN_APPLIES) <= set(new_run.fields)
    for backends in panel.NEW_RUN_APPLIES.values():
        assert set(backends) <= set(panel.BACKEND_LABELS)
    # The two used most are open when the panel starts; the rest are folded.
    assert [section.key for section in panel.SETTINGS_SECTIONS if section.opened] == [
        "map", "stop"
    ]  # fmt: skip


def test_a_settings_box_is_unsaved_only_when_it_holds_something_else() -> None:
    same = panel.same_form_value
    assert same("49.314", "49.3140") and same("10", "10.0") and same(" 8", "8")
    assert same(True, True) and not same(False, True)
    assert not same("main", "Main")  # run and map names are kept exactly
    assert not same("", "main") and same("", "")
    assert not same("F9", "F10")


def test_a_folded_settings_section_says_how_it_is_set() -> None:
    state = panel.settings_fold_state
    values = {
        "track": "TMRL-TRAIN", "run_name": "main", "new_run": "", "stop_mode": "never",
        "stop_laps": "100", "stop_minutes": "60", "stop_at_pb": False,
        "new_run_backend": "Headless league, one GPU learner", "eval_every": "10",
        "laps_per_side": "3", "hotkeys_enabled": True, "toggle_key": "F9", "stop_key": "F10",
    }  # fmt: skip
    assert state("map", values) == "TMRL-TRAIN · run main"
    assert state("map", values | {"new_run": "second"}) == "TMRL-TRAIN · run second"
    assert state("stop", values) == "Until you stop it"
    assert state("stop", values | {"stop_mode": "minutes", "stop_at_pb": True}) == (
        "After 60 minutes, or at your PB"
    )
    assert state("stop", values | {"stop_mode": "laps"}) == "After 100 training laps"
    assert state("new", values) == "Headless league, one GPU learner"
    assert state("tests", values) == "Every 10 laps, 3 laps per driver"
    assert state("panel", values) == "Shortcuts Ctrl+Alt+F9 and Ctrl+Alt+F10"
    assert state("panel", values | {"hotkeys_enabled": False}) == "Shortcuts off"



# --------------------------------------------------------------------------------------
# IQN, the third learning method (experimental, GPU league only)
# --------------------------------------------------------------------------------------

# What a new IQN league is made from (version 2 with gamma 0.995, since 2026-11-27) ...
IQN_SETTINGS = panel.CONFIGS_DIR / panel.IQN_SETTINGS_CONFIG
IQN_CARS = panel.CONFIGS_DIR / panel.IQN_CARS_CONFIG
# ... and what the recorded league of the fixture below was made from (version 2).
V2_SETTINGS = panel.CONFIGS_DIR / "iqn" / "linesight-v2.toml"


def test_a_new_iqn_league_gets_version_2_with_qrsacs_look_ahead() -> None:
    assert panel.IQN_SETTINGS_CONFIG == "iqn/linesight-v2-g995.toml"
    assert panel.IQN_CARS_CONFIG == "iqn/cars-short-g995.toml"


@pytest.fixture
def iqn_league(runs: Path) -> str:
    """An IQN league with a champion, next to the runs of ``runs``."""

    from tmrl_speedrun.algorithms.iqn import IQNSettings, write_settings_file
    from tmrl_speedrun.forever_league import (
        LeagueSpec,
        SharedLearnerSpec,
        default_members,
        record_league_spec,
    )

    root = panel.RUNS_ROOT / "iqnlg"
    write_run_config(root, "configs/iqn/cars-short.toml")
    record_run_backend(root / RUN_FILE, TickGymSettings(map_path=runs))
    shared = SharedLearnerSpec(
        batch_size=512, method="iqn", iqn_config="configs/iqn/linesight-v2.toml"
    )
    members = default_members("iqnlg", 4, recipe=(("configs/iqn/cars-short.toml", 1.0),))
    record_league_spec(root / RUN_FILE, LeagueSpec(members=members, shared_learner=shared))
    write_settings_file(root / "iqn-settings.json", IQNSettings.from_toml(V2_SETTINGS))
    (root / STATE_FILE).write_bytes(b"")
    (root / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return "iqnlg"


def test_iqn_is_a_third_method_offered_for_a_gpu_league_only() -> None:
    assert panel.METHOD_LABELS[panel.METHOD_IQN] == (
        "IQN (Linesight's method, experimental; won on one test map, lost on another)"
    )
    assert panel.METHOD_IQN == trainer_tool.METHOD_IQN  # the trainer's own word for it
    assert panel.methods_for(panel.BACKEND_GPU_LEAGUE) == [
        panel.METHOD_QRSAC, panel.METHOD_TQC, panel.METHOD_IQN, panel.METHOD_RAINBOW,
        panel.METHOD_CROSSQ, panel.METHOD_REDQ, panel.METHOD_PPO, panel.METHOD_HANDOVER,
    ]  # fmt: skip
    for backend in (panel.BACKEND_LIVE, panel.BACKEND_TICKGYM, panel.BACKEND_LEAGUE):
        assert panel.METHOD_IQN not in panel.methods_for(backend), backend
    # IQN has no recipes of its own: the recipe menus stay as they were.
    assert panel.recipes_for(panel.METHOD_IQN, panel.BACKEND_GPU_LEAGUE) == []
    # The method a new run gets: IQN when chosen, else its recipe's (QR-SAC for Auto).
    tqc = "tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml"
    chosen = panel.chosen_method
    assert chosen(panel.PanelSettings()) == panel.METHOD_QRSAC
    assert chosen(panel.PanelSettings(new_run_recipe=tqc)) == panel.METHOD_TQC
    assert chosen(panel.PanelSettings(new_run_method="iqn", new_run_recipe=tqc)) == "iqn"


def test_choosing_iqn_starts_a_gpu_league_with_its_own_settings_and_recipe(
    runs: Path, tmp_path: Path
) -> None:
    gpu = [
        "--backend", "tickgym", "--map", str(runs), "--league-members", "10",
        "--shared-learner", "cuda", "--learner-lean", "--learner-replay-on-card",
        "--learner-fast",
    ]  # fmt: skip
    iqn = [
        "--league-config", str(IQN_CARS), "--learner-method", "iqn",
        "--iqn-config", str(IQN_SETTINGS),
    ]  # fmt: skip
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="iqn"
    )
    command = panel.new_run_arguments(settings, V2)
    assert command == [*gpu, *iqn, "--fresh"]
    # The Advanced tab's recipe and the Settings tab's reward are not IQN's: they are left out.
    other = dataclasses.replace(settings, new_run_recipe=BIG, new_run_reward="short")
    assert panel.new_run_arguments(other, V2) == command
    parsed = _parsed(command)
    assert parsed.learner_method == "iqn" and parsed.shared_learner == "cuda"
    assert Path(parsed.iqn_config) == IQN_SETTINGS and Path(parsed.league_config) == IQN_CARS
    # The trainer takes the command as it is and makes an IQN league with those files.
    from tmrl_speedrun.algorithms.iqn import IQNSettings, load_settings_file

    league = trainer_tool.create_league(tmp_path / "made" / "iqn-new", parsed)
    shared = league.shared_learner
    assert shared is not None and shared.method == "iqn" and shared.batch_size == 512
    assert shared.iqn_config == f"configs/{panel.IQN_SETTINGS_CONFIG}"
    assert not shared.explore_until_champion  # IQN explores by its own schedule
    assert {member.config for member in league.members} == {f"configs/{panel.IQN_CARS_CONFIG}"}
    frozen = load_settings_file(tmp_path / "made" / "iqn-new" / "iqn-settings.json")
    assert frozen == IQNSettings.from_toml(IQN_SETTINGS)
    # What the panel says about it.
    assert panel.new_run_config_name(settings) == panel.IQN_CARS_CONFIG
    described = panel.describe_new_run(settings)
    assert panel.METHOD_LABELS[panel.METHOD_IQN] in described
    assert "short look-ahead reward" not in described.split("Advanced")[0]


def test_qrsac_and_tqc_commands_say_nothing_of_iqn(runs: Path) -> None:
    tqc = "tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml"
    for choices in (
        {"new_run_backend": "league_gpu", "new_run_fresh": True},
        {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_recipe": tqc},
        {"new_run_backend": "league_gpu", "new_run_source": "big"},
        {"new_run_backend": "tickgym", "new_run_fresh": True},
    ):
        command = _new(**choices)
        assert "--learner-method" not in command and "--iqn-config" not in command, choices
        assert not any(Path(word).parent.name == "iqn" for word in command), choices
        assert _parsed(command).learner_method == "qrsac"


@pytest.mark.parametrize(
    ("choices", "words"),
    [
        ({"new_run_backend": "live"}, "not in a run in the live game"),
        ({"new_run_backend": "tickgym"}, "not in a single headless run"),
        ({"new_run_backend": "league"}, "not in a league without a GPU learner"),
        ({"learner_scouts": 2}, "do not work with it: detour scouts"),
        ({"learner_scouts": 2, "learner_practice": True}, "detour scouts, practice from saved"),
        ({"learner_practice": True}, "practice from saved moments"),
        ({"learner_start_tries": 0.25}, "forced random start pedals"),
        ({"gym_network": "simba-v1"}, r"the simba-v1 network \(an IQN driver is plain layers\)"),
        ({"learner_batch": 2048}, "a set number of samples per update"),
        ({"learner_replay_rows": 1_000_000}, "a set replay size"),
        (
            {"new_run_fresh": False, "new_run_source": "big", "learner_critic_warmup": 500},
            "critic warm-up updates",
        ),
        ({"new_run_fresh": False, "new_run_source": "big"}, "'big' learns by QR-SAC"),
    ],
)
def test_what_iqn_cannot_do_is_refused_before_anything_starts(
    runs: Path, choices: dict[str, Any], words: str
) -> None:
    settings = {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_method": "iqn"}
    with pytest.raises(ValueError, match=words):
        _new(**(settings | choices))
    # The Advanced tab says so as well, and shows the same words.
    with pytest.raises(ValueError, match=words):
        panel.check_advanced_choices(panel.PanelSettings(**(settings | choices)))


def test_an_iqn_league_continues_only_as_iqn(runs: Path, iqn_league: str) -> None:
    from tmrl_speedrun.algorithms.iqn import IQNSettings, write_settings_file

    # Made with linesight-v2's mini race, its network reads a clock a new IQN league's
    # settings (no mini race) would always give as 0: it cannot be continued (0.5.1).
    frozen = panel.RUNS_ROOT / iqn_league / "iqn-settings.json"
    with pytest.raises(ValueError, match="mini_race_steps 140 there, 0 here"):
        _new(new_run_backend="league_gpu", new_run_source=iqn_league, new_run_method="iqn")
    # Made with the settings a new IQN league gets, it is continued.
    write_settings_file(frozen, IQNSettings.from_toml(IQN_SETTINGS))
    onward = _new(new_run_backend="league_gpu", new_run_source=iqn_league, new_run_method="iqn")
    assert onward[-2:] == ["--source-run", iqn_league] and "--learner-method" in onward
    assert _parsed(onward).learner_method == "iqn"
    # A run that learns by QR-SAC (or TQC) cannot take over an IQN league's driver.
    for backend in ("league_gpu", "league", "tickgym"):
        with pytest.raises(ValueError, match="is an IQN league"):
            _new(new_run_backend=backend, new_run_source=iqn_league)
    # The critics' warm-up is refused for IQN going on from IQN too; from scratch it is not
    # passed at all, so it is not refused there.
    with pytest.raises(ValueError, match="critic warm-up"):
        _new(
            new_run_backend="league_gpu", new_run_source=iqn_league, new_run_method="iqn",
            learner_critic_warmup=500,
        )  # fmt: skip
    fresh = _new(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="iqn",
        learner_critic_warmup=500,
    )  # fmt: skip
    assert "--learner-critic-warmup" not in fresh


def test_the_iqn_choice_is_saved_read_back_and_reset(tmp_path: Path) -> None:
    chosen = panel.PanelSettings(new_run_backend="league_gpu", new_run_method="iqn")
    file = tmp_path / "control-panel.json"
    file.write_text(json.dumps({"settings": dataclasses.asdict(chosen)}), encoding="utf-8")
    loaded = panel.PanelSettings.from_json(json.loads(file.read_text(encoding="utf-8"))["settings"])
    assert loaded.new_run_method == "iqn"
    assert panel.advanced_values(loaded)["new_run_method"] == "iqn"
    # Anything else in the file is the default: follow the recipe.
    for bad in ("dqn", "IQN", 3, None):
        assert panel.PanelSettings.from_json({"new_run_method": bad}).new_run_method == ""
    # The tab's hidden box holds the setting's own word.
    base = panel.PanelSettings()
    assert panel.read_advanced(base, {"new_run_method": "iqn"}).new_run_method == "iqn"
    assert panel.read_advanced(chosen, {"new_run_method": ""}).new_run_method == ""
    with pytest.raises(ValueError, match="the learning method is QR-SAC, TQC or IQN"):
        panel.read_advanced(base, {"new_run_method": "dqn"})
    # The tested setup is QR-SAC.
    assert panel.advanced_values(panel.PanelSettings())["new_run_method"] == ""
    assert panel.shown_advanced("new_run_method", "iqn") == "iqn"


def test_the_help_and_the_note_say_honestly_what_iqn_is() -> None:
    help_text = panel.METHOD_HELP
    for words in (
        "Linesight project used for Trackmania",
        "settings here are version 2",
        "schedules follow the learning done",
        "newest 200,000 rows",
        "every 50 updates",
        "gamma 0.995",
        "7-second mini race",
        "one run each",
        "finished no lap",
        "0.22 s faster on Vacanza",
        "but lost on Niflheim",
        "missed the finish on 1 to 11 % of starts",
        "QR-SAC stays the tested method",
        "GPU learner only",
    ):
        assert words in help_text, words
    # Rainbow is offered now, for people to test: nothing says it is not, or how it did.
    assert "Rainbow version" not in help_text and "is not offered" not in help_text
    assert "recipe and network menus do not apply" in panel.IQN_NOTE
    assert "configs/iqn/linesight-v2-g995.toml" in panel.IQN_NOTE
    assert "configs/iqn/cars-short-g995.toml" in panel.IQN_NOTE
    # The numbers the help gives are those of the settings file a new IQN league is made from.
    from tmrl_speedrun.algorithms.iqn import ActionSet, IQNSettings

    v2 = IQNSettings.from_toml(IQN_SETTINGS)
    assert (v2.schedule_clock, v2.memory_capacity, v2.publish_every_updates) == (
        "learning", 200_000, 50
    )  # fmt: skip
    assert v2.mini_race_steps == 0
    assert ActionSet(v2.steering_levels, v2.both_pedals).count == 12


def test_an_iqn_leagues_learning_setup_is_shown_as_iqn(runs: Path, iqn_league: str) -> None:
    new = panel.PanelSettings(new_run_backend="league_gpu", new_run_method="iqn")
    assert panel.iqn_settings_file("brand-new", "new", new) == IQN_SETTINGS
    assert panel.iqn_settings_file("brand-new", "new", panel.PanelSettings()) is None
    # A league that exists is shown with its own frozen settings and its cars' recipe.
    assert panel.run_config(iqn_league, V2) == ("iqn/cars-short.toml", "recorded")
    assert panel.run_method(iqn_league) == panel.METHOD_IQN
    assert panel.run_method("big") == panel.METHOD_QRSAC
    frozen = panel.iqn_settings_file(iqn_league, "recorded", panel.PanelSettings())
    assert frozen == panel.RUNS_ROOT / iqn_league / "iqn-settings.json"
    assert panel.iqn_settings_file("big", "recorded", new) is None
    setup = dict(panel.learning_setup("iqn/cars-short.toml", frozen))
    assert setup["Algorithm"] == panel.METHOD_LABELS[panel.METHOD_IQN]
    assert setup["Actions"] == "12 key presses (3 steerings)"
    assert setup["Replay"] == "newest 200,000 rows, batch 512"
    assert setup["Looks ahead"] == "the next 7 s (a mini race)"
    assert setup["Config"].startswith("iqn/cars-short")
    broken = dict(panel.learning_setup("iqn/cars-short.toml", panel.RUNS_ROOT / "gone.json"))
    assert "could not read" in broken["Config"]
    # A QR-SAC run's setup is as before.
    assert dict(panel.learning_setup(BIG))["Algorithm"].startswith("QR-SAC")
    # A run kept in configs/ itself is named as before.
    assert panel.run_config("big", V2) == (BIG, "recorded")


# --------------------------------------------------------------------------------------
# Rainbow: IQN with prioritized replay, noisy nets and double DQN (experimental, GPU league
# only). The trainer makes it an IQN league from Rainbow's own IQN settings.
# --------------------------------------------------------------------------------------

RAINBOW_SETTINGS = panel.CONFIGS_DIR / panel.RAINBOW_SETTINGS_CONFIG


@pytest.fixture
def rainbow_league(runs: Path) -> str:
    """A Rainbow league with a champion, next to the runs of ``runs``: an IQN league whose
    frozen settings have Rainbow's parts on."""

    from tmrl_speedrun.algorithms.iqn import IQNSettings, write_settings_file
    from tmrl_speedrun.forever_league import (
        LeagueSpec,
        SharedLearnerSpec,
        default_members,
        record_league_spec,
    )

    root = panel.RUNS_ROOT / "rblg"
    cars = f"configs/{panel.IQN_CARS_CONFIG}"
    write_run_config(root, cars)
    record_run_backend(root / RUN_FILE, TickGymSettings(map_path=runs))
    shared = SharedLearnerSpec(
        batch_size=512, method="iqn", iqn_config=f"configs/{panel.RAINBOW_SETTINGS_CONFIG}"
    )
    members = default_members("rblg", 4, recipe=((cars, 1.0),))
    record_league_spec(root / RUN_FILE, LeagueSpec(members=members, shared_learner=shared))
    write_settings_file(root / "iqn-settings.json", IQNSettings.from_toml(RAINBOW_SETTINGS))
    (root / STATE_FILE).write_bytes(b"")
    (root / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return "rblg"


def test_rainbow_is_offered_next_to_iqn_for_a_gpu_league_only() -> None:
    assert panel.RAINBOW_SETTINGS_CONFIG == "iqn/rainbow-g995.toml"
    label = panel.METHOD_LABELS[panel.METHOD_RAINBOW]
    assert label == (
        "Rainbow (experimental; IQN with prioritized replay, noisy nets and double DQN)"
    )
    assert panel.METHOD_NAMES[panel.METHOD_RAINBOW] == "Rainbow"
    offered = panel.methods_for(panel.BACKEND_GPU_LEAGUE)
    assert offered.index(panel.METHOD_RAINBOW) == offered.index(panel.METHOD_IQN) + 1
    for backend in (panel.BACKEND_LIVE, panel.BACKEND_TICKGYM, panel.BACKEND_LEAGUE):
        assert panel.METHOD_RAINBOW not in panel.methods_for(backend), backend
    assert panel.recipes_for(panel.METHOD_RAINBOW, panel.BACKEND_GPU_LEAGUE) == []
    chosen = panel.PanelSettings(new_run_method="rainbow", new_run_recipe=BIG)
    assert panel.chosen_method(chosen) == "rainbow"
    # The trainer has no such method: a Rainbow league is an IQN one.
    assert panel.METHOD_RAINBOW not in trainer_tool.LEAGUE_METHODS
    # Saved, read back and checked like the other methods.
    loaded = panel.PanelSettings.from_json(json.loads(json.dumps(dataclasses.asdict(chosen))))
    assert loaded.new_run_method == "rainbow"
    base = panel.PanelSettings()
    assert panel.read_advanced(base, {"new_run_method": "rainbow"}).new_run_method == "rainbow"
    assert panel.PanelSettings.from_json({"new_run_method": "Rainbow"}).new_run_method == ""


def test_choosing_rainbow_starts_an_iqn_league_with_rainbows_settings(
    runs: Path, tmp_path: Path
) -> None:
    gpu = [
        "--backend", "tickgym", "--map", str(runs), "--league-members", "10",
        "--shared-learner", "cuda", "--learner-lean", "--learner-replay-on-card",
        "--learner-fast",
    ]  # fmt: skip
    rainbow = [
        "--league-config", str(IQN_CARS), "--learner-method", "iqn",
        "--iqn-config", str(RAINBOW_SETTINGS),
    ]  # fmt: skip
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="rainbow"
    )
    command = panel.new_run_arguments(settings, V2)
    assert command == [*gpu, *rainbow, "--fresh"]
    # As for IQN, the Advanced tab's recipe and the Settings tab's reward are left out.
    other = dataclasses.replace(settings, new_run_recipe=BIG, new_run_reward="short")
    assert panel.new_run_arguments(other, V2) == command
    parsed = _parsed(command)
    assert parsed.learner_method == "iqn" and Path(parsed.iqn_config) == RAINBOW_SETTINGS
    # The trainer makes an IQN league that the panel then knows as Rainbow.
    from tmrl_speedrun.algorithms.iqn import IQNSettings, load_settings_file

    league = trainer_tool.create_league(tmp_path / "rb-new", parsed)
    assert league.shared_learner is not None and league.shared_learner.method == "iqn"
    assert league.shared_learner.iqn_config == f"configs/{panel.RAINBOW_SETTINGS_CONFIG}"
    frozen = load_settings_file(tmp_path / "rb-new" / "iqn-settings.json")
    assert frozen == IQNSettings.from_toml(RAINBOW_SETTINGS)
    assert frozen.noisy_nets and frozen.prioritized_replay and frozen.target_action == "double"
    assert panel.run_method("rb-new") == panel.METHOD_RAINBOW
    # What the panel says about it.
    assert panel.new_run_config_name(settings) == panel.IQN_CARS_CONFIG
    described = panel.describe_new_run(settings)
    assert panel.METHOD_LABELS[panel.METHOD_RAINBOW] in described
    assert panel.RAINBOW_SETTINGS_CONFIG in described
    assert panel.iqn_settings_file("brand-new", "new", settings) == RAINBOW_SETTINGS


@pytest.mark.parametrize(
    ("choices", "words"),
    [
        ({"new_run_backend": "tickgym"}, "Rainbow learns only in a headless league"),
        ({"learner_scouts": 2}, "Rainbow explores by its noisy nets"),
        ({"gym_network": "simba-v1"}, "a Rainbow driver is IQN's network with noisy layers"),
        ({"learner_batch": 2048}, "Rainbow's is in its settings"),
        ({"new_run_fresh": False, "new_run_source": "big"}, "'big' learns by QR-SAC"),
    ],
)
def test_what_rainbow_cannot_do_is_refused_as_for_iqn(
    runs: Path, choices: dict[str, Any], words: str
) -> None:
    settings = {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_method": "rainbow"}
    with pytest.raises(ValueError, match=words):
        _new(**(settings | choices))
    with pytest.raises(ValueError, match=words):
        panel.check_advanced_choices(panel.PanelSettings(**(settings | choices)))


def test_a_rainbow_league_is_told_from_iqn_and_continues_only_as_rainbow(
    runs: Path, iqn_league: str, rainbow_league: str
) -> None:
    assert panel.run_method(rainbow_league) == panel.METHOD_RAINBOW
    assert panel.run_method(iqn_league) == panel.METHOD_IQN
    assert panel.is_rainbow_league(rainbow_league) and not panel.is_rainbow_league(iqn_league)
    assert not panel.is_rainbow_league("big")  # no IQN settings at all
    onward = _new(
        new_run_backend="league_gpu", new_run_source=rainbow_league, new_run_method="rainbow"
    )
    assert onward[-2:] == ["--source-run", rainbow_league]
    assert Path(_parsed(onward).iqn_config) == RAINBOW_SETTINGS
    # Their networks differ in shape: neither goes on as the other.
    with pytest.raises(ValueError, match="'rblg' learns by Rainbow"):
        _new(new_run_backend="league_gpu", new_run_source=rainbow_league, new_run_method="iqn")
    with pytest.raises(ValueError, match="'iqnlg' learns by IQN"):
        _new(new_run_backend="league_gpu", new_run_source=iqn_league, new_run_method="rainbow")
    # Nor can a run that learns by QR-SAC take over a Rainbow league's driver.
    for backend in ("league_gpu", "league", "tickgym"):
        with pytest.raises(ValueError, match="is a Rainbow league"):
            _new(new_run_backend=backend, new_run_source=rainbow_league)
    # Its learning setup is shown as Rainbow's, from its own frozen settings.
    frozen = panel.iqn_settings_file(rainbow_league, "recorded", panel.PanelSettings())
    assert frozen == panel.RUNS_ROOT / rainbow_league / "iqn-settings.json"
    setup = dict(panel.learning_setup(panel.IQN_CARS_CONFIG, frozen))
    assert setup["Algorithm"] == panel.METHOD_LABELS[panel.METHOD_RAINBOW]
    assert setup["Network"] == "256 x 256 MLP, two noisy heads"
    assert setup["Exploration"] == "noisy nets (sigma0 0.5), no random key presses"
    assert setup["Replay"] == "newest 200,000 rows by priority (alpha 0.5), batch 512"
    # An IQN league's setup is as before.
    iqn = panel.iqn_settings_file(iqn_league, "recorded", panel.PanelSettings())
    plain = dict(panel.learning_setup("iqn/cars-short.toml", iqn))
    assert plain["Algorithm"] == panel.METHOD_LABELS[panel.METHOD_IQN]
    assert plain["Network"] == "256 x 256 MLP, two heads"


def test_the_help_and_the_note_say_what_rainbow_is_and_nothing_of_how_it_did() -> None:
    help_text = panel.METHOD_HELP
    start = help_text.index("Rainbow (experimental")
    rainbow = help_text[start : help_text.index("CrossQ (experimental")]
    for words in (
        "for a league with one GPU learner only",
        "IQN with the three parts of Rainbow DQN (Hessel et al., 2018)",
        "Prioritized replay",
        "Noisy nets",
        "Double DQN",
        f"configs/{panel.RAINBOW_SETTINGS_CONFIG}",
        "starts from scratch or from another Rainbow league",
    ):
        assert words in rainbow, words
    note = panel.own_method_note(panel.METHOD_RAINBOW)
    assert note == panel.RAINBOW_NOTE
    assert "experimental" in note and f"configs/{panel.RAINBOW_SETTINGS_CONFIG}" in note
    assert f"configs/{panel.IQN_CARS_CONFIG}" in note
    # The owner's wish: people test it themselves, so no result is given for it.
    label = panel.METHOD_LABELS[panel.METHOD_RAINBOW]
    for text in (rainbow, note, label):
        for words in ("slower", "faster", "trial", "minute", " s against", "not offered"):
            assert words not in text, (words, text)


# --------------------------------------------------------------------------------------
# CrossQ and REDQ, two more learning methods (experimental, GPU league only)
# --------------------------------------------------------------------------------------

OWN = {
    "crossq": panel.CONFIGS_DIR / "crossq" / "league.toml",
    "redq": panel.CONFIGS_DIR / "redq" / "league.toml",
}
TQC_RECIPE = "tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml"
GPU_COMMAND = [
    "--league-members", "10", "--shared-learner", "cuda", "--learner-lean",
    "--learner-replay-on-card", "--learner-fast",
]  # fmt: skip


def _method_league(runs: Path, method: str) -> str:
    """A CrossQ or REDQ league with a champion, next to the runs of ``runs``."""

    from tmrl_speedrun.algorithms.league_methods import load_settings_file, write_settings_file
    from tmrl_speedrun.forever_league import (
        LeagueSpec,
        SharedLearnerSpec,
        default_members,
        record_league_spec,
    )

    name = f"{method}lg"
    root = panel.RUNS_ROOT / name
    write_run_config(root, f"configs/{BIG}")
    record_run_backend(root / RUN_FILE, TickGymSettings(map_path=runs))
    shared = SharedLearnerSpec(
        batch_size=256, method=method, method_config=f"configs/{method}/league.toml"
    )
    members = default_members(name, 4, recipe=((f"configs/{BIG}", 1.0),))
    record_league_spec(root / RUN_FILE, LeagueSpec(members=members, shared_learner=shared))
    write_settings_file(root / f"{method}-settings.json", load_settings_file(method, OWN[method]))
    (root / STATE_FILE).write_bytes(b"")
    (root / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return name


def test_crossq_and_redq_are_offered_for_a_gpu_league_only() -> None:
    from tmrl_speedrun.algorithms.method_names import ACTOR_CRITIC_METHODS

    assert panel.METHOD_LABELS[panel.METHOD_CROSSQ] == (
        "CrossQ (experimental; no lap in a 15-minute trial)"
    )
    assert panel.METHOD_LABELS[panel.METHOD_REDQ] == (
        "REDQ (experimental; behind QR-SAC in a 15-minute trial)"
    )
    # The trainer's own words for them.
    assert panel.ACTOR_CRITIC_METHODS == ACTOR_CRITIC_METHODS
    assert set(panel.ACTOR_CRITIC_METHODS) <= set(trainer_tool.LEAGUE_METHODS)
    for backend in (panel.BACKEND_LIVE, panel.BACKEND_TICKGYM, panel.BACKEND_LEAGUE):
        assert panel.methods_for(backend) == [panel.METHOD_QRSAC, panel.METHOD_TQC], backend
    gpu = panel.BACKEND_GPU_LEAGUE
    # They take QR-SAC's recipes (for the cars' reward and rows), the big ones for a GPU league.
    for method in panel.ACTOR_CRITIC_METHODS:
        assert panel.recipes_for(method, gpu) == panel.recipes_for(panel.METHOD_QRSAC, gpu)
        assert TQC_RECIPE not in panel.recipes_for(method, gpu)
        assert panel.chosen_method(panel.PanelSettings(new_run_method=method)) == method
        settings = panel.PanelSettings(new_run_method=method, new_run_recipe=SHORT)
        assert panel.chosen_method(settings) == method


@pytest.mark.parametrize("method", ["crossq", "redq"])
def test_choosing_crossq_or_redq_starts_a_gpu_league_with_its_settings(
    runs: Path, tmp_path: Path, method: str
) -> None:
    gym = ["--backend", "tickgym", "--map", str(runs)]
    own = ["--learner-method", method, f"--{method}-config", str(OWN[method])]
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method=method
    )
    command = panel.new_run_arguments(settings, V2)
    assert command == [*gym, *GPU_COMMAND, *own, "--fresh"]
    # The recipe and the reward still choose the cars' recipe, as for QR-SAC.
    short = dataclasses.replace(settings, new_run_reward="short")
    league_config = ["--league-config", str(panel.CONFIGS_DIR / SHORT)]
    assert panel.new_run_arguments(short, V2) == [
        *gym, *GPU_COMMAND, *league_config, *own, "--fresh"
    ]  # fmt: skip
    chosen = dataclasses.replace(settings, new_run_recipe=BIG, learner_batch=1024)
    assert panel.new_run_arguments(chosen, V2) == [
        *gym, *GPU_COMMAND, "--league-config", str(panel.CONFIGS_DIR / BIG), *own,
        "--learner-batch", "1024", "--fresh",
    ]  # fmt: skip
    # Scouts, practice and the league's learner settings go with it as they do with QR-SAC.
    scouts = dataclasses.replace(settings, learner_scouts=2, learner_practice=True)
    assert panel.new_run_arguments(scouts, V2)[-4:] == [
        "--learner-scouts", "2", "--learner-practice", "--fresh"
    ]  # fmt: skip
    parsed = _parsed(command)
    assert parsed.learner_method == method
    assert Path(getattr(parsed, f"{method}_config")) == OWN[method]
    # The trainer takes the command as it is.
    league = trainer_tool.create_league(tmp_path / "made" / f"{method}-new", parsed)
    shared = league.shared_learner
    assert shared is not None and shared.method == method and shared.batch_size == 256
    assert shared.method_config == f"configs/{method}/league.toml"
    assert (tmp_path / "made" / f"{method}-new" / f"{method}-settings.json").is_file()
    # What the panel says about it.
    words = f"learning method {panel.METHOD_LABELS[method]}, with its settings {method}/league.toml"
    assert words in panel.describe_new_run(settings)
    assert panel.advanced_changes(settings)[0] == words
    assert panel.new_run_config_name(settings) == panel.GPU_LEAGUE_CONFIGS["standard"]


@pytest.mark.parametrize("method", ["crossq", "redq"])
@pytest.mark.parametrize(
    ("choices", "words"),
    [
        ({"new_run_backend": "live"}, "not in a run in the live game"),
        ({"new_run_backend": "tickgym"}, "not in a single headless run"),
        ({"new_run_backend": "league"}, "not in a league without a GPU learner"),
        ({"gym_network": "simba-v1"}, "plain layers, so the simba-v1 network"),
        ({"new_run_recipe": TQC_RECIPE}, "is a TQC recipe"),
        ({"new_run_fresh": False, "new_run_source": "big"}, "'big' learns by QR-SAC"),
    ],
)
def test_what_crossq_and_redq_cannot_do_is_refused_before_anything_starts(
    runs: Path, method: str, choices: dict[str, Any], words: str
) -> None:
    settings = {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_method": method}
    with pytest.raises(ValueError, match=words):
        _new(**(settings | choices))
    with pytest.raises(ValueError, match=words):
        panel.check_advanced_choices(panel.PanelSettings(**(settings | choices)))


@pytest.mark.parametrize("method", ["crossq", "redq"])
def test_a_crossq_or_redq_league_continues_only_as_itself(runs: Path, method: str) -> None:
    league = _method_league(runs, method)
    onward = _new(new_run_backend="league_gpu", new_run_source=league, new_run_method=method)
    assert onward[-2:] == ["--source-run", league] and _parsed(onward).learner_method == method
    # With a critic warm-up (it continues a trained driver) and a running average.
    warm = _new(
        new_run_backend="league_gpu", new_run_source=league, new_run_method=method,
        learner_critic_warmup=500, learner_average=0.995,
    )  # fmt: skip
    assert "--learner-critic-warmup" in warm and "--learner-average" in warm
    # A league that learns by QR-SAC or TQC, or by another method, may not take it over.
    name = panel.METHOD_NAMES[method]
    for backend in ("league_gpu", "league"):
        with pytest.raises(ValueError, match=f"is a {name} league"):
            _new(new_run_backend=backend, new_run_source=league)
    other = "redq" if method == "crossq" else "crossq"
    with pytest.raises(ValueError, match=f"learns by {name}"):
        _new(new_run_backend="league_gpu", new_run_source=league, new_run_method=other)
    with pytest.raises(ValueError, match=f"learns by {name}"):
        _new(new_run_backend="league_gpu", new_run_source=league, new_run_method="iqn")
    # A single run takes only the champion's driver (a QR-SAC one) and fits new critics.
    single = _new(new_run_backend="tickgym", new_run_source=league)
    assert single[-2:] == ["--source-run", league]
    # Its learning setup is shown as the method's, with the recipe numbers it uses.
    assert panel.run_method(league) == method
    found = panel.actor_critic_settings_file(league, "recorded", panel.PanelSettings())
    assert found == (method, panel.RUNS_ROOT / league / f"{method}-settings.json")
    setup = dict(panel.learning_setup(BIG, None, found))
    assert setup["Algorithm"] == panel.METHOD_LABELS[method]
    assert setup["Network"] == "256 x 256 MLP driver" and setup["Discount (gamma)"] == "0.999"
    assert setup["Critics"].startswith("2 of 2048 x 2048" if method == "crossq" else "10 of 256")
    new = panel.PanelSettings(new_run_backend="league_gpu", new_run_method=method)
    assert panel.actor_critic_settings_file("brand-new", "new", new) == (method, OWN[method])
    assert panel.actor_critic_settings_file("big", "recorded", new) is None
    assert panel.actor_critic_settings_file("brand-new", "new", panel.PanelSettings()) is None
    broken = dict(panel.learning_setup(BIG, None, (method, panel.RUNS_ROOT / "gone.json")))
    assert "could not read" in broken["Config"]


def test_the_crossq_and_redq_choices_are_saved_read_back_and_reset(tmp_path: Path) -> None:
    for method in ("crossq", "redq"):
        chosen = panel.PanelSettings(new_run_backend="league_gpu", new_run_method=method)
        file = tmp_path / "control-panel.json"
        file.write_text(json.dumps({"settings": dataclasses.asdict(chosen)}), encoding="utf-8")
        raw = json.loads(file.read_text(encoding="utf-8"))["settings"]
        assert panel.PanelSettings.from_json(raw).new_run_method == method
        base = panel.PanelSettings()
        assert panel.read_advanced(base, {"new_run_method": method}).new_run_method == method
    for bad in ("CrossQ", "redq2", "sac"):
        assert panel.PanelSettings.from_json({"new_run_method": bad}).new_run_method == ""
    with pytest.raises(ValueError, match="experimental CrossQ, REDQ or PPO"):
        panel.read_advanced(panel.PanelSettings(), {"new_run_method": "sac"})


def test_qrsac_tqc_and_iqn_commands_say_nothing_of_crossq_or_redq(runs: Path) -> None:
    for choices in (
        {"new_run_backend": "league_gpu", "new_run_fresh": True},
        {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_recipe": TQC_RECIPE},
        {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_method": "iqn"},
        {"new_run_backend": "league_gpu", "new_run_source": "big"},
        {"new_run_backend": "tickgym", "new_run_fresh": True},
    ):
        command = _new(**choices)
        assert "--crossq-config" not in command and "--redq-config" not in command, choices
        assert not any(Path(word).parent.name in ("crossq", "redq") for word in command)
        assert _parsed(command).learner_method in ("qrsac", "iqn")


def test_the_help_and_the_notes_say_honestly_what_crossq_and_redq_are() -> None:
    help_text = panel.METHOD_HELP
    for words in (
        "CrossQ (experimental, for a league with one GPU learner only; Bhatt et al., 2024)",
        "without target critics",
        "REDQ (experimental, for a league with one GPU learner only; Chen et al., 2021",
        "what the TMRL project uses",
        "CrossQ finished no lap",
        "REDQ's fastest lap at minute 15 (19.87 s) was behind QR-SAC's (18.76 s)",
        "neither has had a longer run",
        "configs/crossq/league.toml",
        "configs/redq/league.toml",
        "QR-SAC stays the tested method",
        panel.TRIAL_RESULTS,
    ):
        assert words in help_text, words
    assert "Neither has been run on a map" not in help_text
    assert "not yet been run" not in help_text
    for method in ("crossq", "redq"):
        note = panel.own_method_note(method)
        assert "has not been run on a map" not in note
        assert f"is experimental: {panel.OWN_METHOD_TRIALS[method]}" in note
        assert "15-minute trial" in note
        assert f"configs/{method}/league.toml" in note and "network menu is hidden" in note
        assert "driver's size, gamma, the steps per row and the randomness target" in note
    assert panel.own_method_note("iqn") == panel.IQN_NOTE
    # The numbers the help gives are those of the settings files.
    from tmrl_speedrun.algorithms.league_methods import load_settings_file

    crossq = load_settings_file("crossq", OWN["crossq"])
    redq = load_settings_file("redq", OWN["redq"])
    assert crossq.critic_hidden == (2048, 2048) and crossq.actor_lr == 0.001
    assert crossq.updates_per_row == 1.0
    assert (redq.critic_count, redq.target_subset, redq.updates_per_row, redq.actor_every) == (
        10, 2, 20.0, 20
    )  # fmt: skip
    # The trainer's guide: README.md in the download; a project that has a README of its
    # own keeps the guide as docs/TRAINER_GUIDE.md.
    guide = ROOT / "docs" / "TRAINER_GUIDE.md"
    readme = (guide if guide.is_file() else ROOT / "README.md").read_text(encoding="utf-8")
    assert "**CrossQ (experimental)**" in readme and "**REDQ (experimental)**" in readme
    flowing = " ".join(readme.split())  # the README's lines wrap anywhere
    assert "have not been run on a map" not in flowing
    assert "In a first 15-minute trial on Vacanza from scratch" in flowing
    assert "CrossQ finished no lap" in flowing


# --------------------------------------------------------------------------------------
# The experimental settings: noise scouts, the block step, the record board
# --------------------------------------------------------------------------------------

EXPERIMENTS = {
    "learner_noise_scouts": 2, "learner_noise_sizes": "0.01, 0.03",
    "kill_blocks_when_stalled": 60, "record_board": True,
}  # fmt: skip


def _start(settings: Any, run_name: str) -> tuple[list[str], list[str]]:
    """What the panel's Start hands the trainer for ``run_name``, and what it logged."""

    from types import SimpleNamespace

    spawned: list[list[str]] = []
    logged: list[str] = []
    view = SimpleNamespace(
        settings=settings, run_name=run_name,
        _act_on_the_chosen_run=lambda: None, _sync_kill_blocks=lambda force=False: None,
        _append_log=lambda text, error=False: logged.append(text),
        _spawn=lambda kind, arguments: spawned.append([kind, *arguments]),
    )  # fmt: skip
    panel.ControlPanel.start_training(view)
    return (spawned[0] if spawned else []), logged


def _leagues(runs: Path, tmp_path: Path, track: str | None = None) -> None:
    """A GPU league and a league whose cars each learn, made before (``track``: their map)."""

    from tmrl_speedrun.forever_league import (
        LeagueSpec,
        SharedLearnerSpec,
        default_members,
        record_league_spec,
    )
    from tmrl_speedrun.tracks import record_run_track

    for name, shared in (("gpu-lg", SharedLearnerSpec()), ("cpu-lg", None)):
        write_run_config(tmp_path / name, f"configs/{BIG}")
        record_run_backend(tmp_path / name / RUN_FILE, TickGymSettings(map_path=runs))
        if track is not None:
            record_run_track(tmp_path / name / RUN_FILE, track)
        spec = LeagueSpec(members=default_members(name, 3), shared_learner=shared)
        record_league_spec(tmp_path / name / RUN_FILE, spec)


def test_with_the_experiments_off_start_hands_the_trainer_what_it_always_did(
    runs: Path, tmp_path: Path
) -> None:
    _leagues(runs, tmp_path)
    defaults = panel.PanelSettings()
    assert (defaults.learner_noise_scouts, defaults.kill_blocks_when_stalled) == (0, None)
    assert defaults.learner_noise_sizes == "0.01, 0.02, 0.04" and defaults.record_board is False
    # The champion test rule of new settings: 8 laps a side and a 10 ms margin.
    session = [
        "train", "--eval-every", "10", "--laps-per-side", "8", "--promote-margin-ms", "10",
        "--rollback-after", "3", "--polish-when-stalled", "120",
    ]  # fmt: skip
    gpu = [
        "--backend", "tickgym", "--map", str(runs), "--league-members", "10",
        "--shared-learner", "cuda", "--learner-lean", "--learner-replay-on-card",
        "--learner-fast",
    ]  # fmt: skip
    expected = {
        ("league_gpu", "brand-new"): [*session, *gpu, "--fresh"],
        ("league_gpu", "gpu-lg"): session,
        ("league_gpu", "cpu-lg"): session,
        ("league_gpu", "big"): session,
        # The live game is tested by the old rule while the tab holds the new one (the
        # trainer takes the last of an option given twice).
        ("live", "brand-new"): [*session, "--laps-per-side", "3", "--promote-margin-ms", "100",
                                "--config", str(panel.CONFIGS_DIR / V2), "--fresh",
                                "--no-rollback"],
    }  # fmt: skip
    for (backend, run), command in expected.items():
        settings = panel.PanelSettings(new_run_backend=backend, new_run_fresh=True)
        assert _start(settings, run) == (command, []), (backend, run)
        assert panel.one_learner_arguments(settings, run) == []
        _parsed(command[1:])
    # Nothing of them reaches the session's limits file either.
    assert "blocks_after_stall_minutes" not in defaults.limits().to_json()


def test_the_experiments_are_passed_for_a_gpu_league_only(runs: Path, tmp_path: Path) -> None:
    _leagues(runs, tmp_path)
    on = {"new_run_fresh": True, **EXPERIMENTS}
    fresh = _new(new_run_backend="league_gpu", **on)
    assert fresh[fresh.index("--learner-fast") + 1 :] == [
        "--learner-noise-scouts", "2", "--learner-noise-sizes", "0.01,0.03", "--fresh",
    ]  # fmt: skip
    parsed = _parsed(fresh)
    assert parsed.learner_noise_scouts == 2 and parsed.learner_noise_sizes == "0.01,0.03"
    # The block step and the record board come with every start of a GPU league, new or
    # made before; the noise scouts only with a new one (a league keeps its cars).
    new = panel.PanelSettings(new_run_backend="league_gpu", **on)
    command, logged = _start(new, "brand-new")
    assert logged == [] and command[11:14] == ["--blocks-when-stalled", "60", "--record-board"]
    assert "--learner-noise-scouts" in command
    for run in ("gpu-lg",):
        command, _logged = _start(new, run)
        assert command[11:] == ["--blocks-when-stalled", "60", "--record-board"]
        parsed = _parsed(command[1:])
        assert parsed.blocks_when_stalled == 60.0 and parsed.record_board is True
    # Nothing of them for any other kind of run, new or made before.
    for backend, source, run in (
        ("league", "big", "brand-new"), ("tickgym", "big", "brand-new"),
        ("live", "live", "brand-new"), ("league_gpu", "", "cpu-lg"), ("league_gpu", "", "big"),
    ):  # fmt: skip
        settings = panel.PanelSettings(
            new_run_backend=backend, new_run_source=source, **EXPERIMENTS
        )
        command, _logged = _start(settings, run)
        assert not any(
            word in command
            for word in ("--learner-noise-scouts", "--blocks-when-stalled", "--record-board")
        ), (backend, run)
    described = panel.describe_new_run(new)
    assert "2 noise scouts (sizes 0.01, 0.03)" in described
    assert "a kill block tried after 60 minutes without a faster champion" in described
    assert "the record board" in described
    # The block step is in the limits a running league reads; only a league with one
    # learner acts on it (the trainer checks).
    assert new.limits().blocks_after_stall_minutes == 60.0


def test_impossible_experiments_are_refused_in_words(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun import tracks, trail

    gpu = {"new_run_backend": "league_gpu", "new_run_fresh": True}
    with pytest.raises(ValueError, match="at most 7 can be noise scouts"):
        _new(**gpu, learner_scouts=1, learner_noise_scouts=8)
    with pytest.raises(ValueError, match="Noise sizes: a noise size is from 0 to 1"):
        _new(**gpu, learner_noise_scouts=1, learner_noise_sizes="0.01, 5")
    # Sizes are only looked at when there are noise scouts to use them.
    assert "--learner-noise-sizes" not in _new(**gpu, learner_noise_sizes="0.01, 5")
    # A map added with no lap has no line from a driven lap to place a box by.
    folder = tmp_path / "tracks"
    monkeypatch.setattr(panel, "TRACKS_ROOT", folder)
    no_lap = tracks.Track(
        id="no-lap", name="No lap", map_path=runs, map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip
    tracks.write_track(folder, no_lap)
    with pytest.raises(ValueError, match="a map added with no lap has none"):
        _new(**gpu, track="no-lap", kill_blocks_when_stalled=60)
    # So is a league made before on such a map: Start says so and starts nothing.
    _leagues(runs, tmp_path, track="no-lap")
    settings = panel.PanelSettings(new_run_backend="league_gpu", kill_blocks_when_stalled=60)
    command, logged = _start(settings, "gpu-lg")
    assert command == [] and "a map added with no lap has none" in logged[0]
    # The record board needs no line.
    assert _start(dataclasses.replace(settings, kill_blocks_when_stalled=None, record_board=True),
                  "gpu-lg")[0][-1] == "--record-board"  # fmt: skip


def test_the_experiments_are_read_saved_and_shown_in_words(runs: Path) -> None:
    base = panel.PanelSettings()
    read = panel.read_advanced(
        base,
        {
            "learner_noise_scouts": "3", "learner_noise_sizes": "0.005,0.02",
            "kill_blocks_when_stalled": "90", "record_board": True,
        },
    )  # fmt: skip
    assert (read.learner_noise_scouts, read.learner_noise_sizes) == (3, "0.005, 0.02")
    assert (read.kill_blocks_when_stalled, read.record_board) == (90, True)
    off = panel.read_advanced(read, {"kill_blocks_when_stalled": "Off", "record_board": False})
    assert off.kill_blocks_when_stalled is None and off.record_board is False
    for texts, words in (
        ({"learner_noise_scouts": "17"}, "Noise scout cars must be from 0 to 16"),
        ({"learner_noise_sizes": "small"}, "Noise sizes: noise sizes are numbers"),
        ({"learner_noise_sizes": ""}, "Noise sizes: noise scouts need at least one"),
        ({"kill_blocks_when_stalled": "5"}, "Kill blocks when training stalls must be from 10"),
        ({"kill_blocks_when_stalled": "soon"}, "is not a whole number"),
    ):
        with pytest.raises(ValueError, match=words):
            panel.read_advanced(base, texts)
    assert panel.advanced_text("kill_blocks_when_stalled", None) == "Off"
    assert panel.shown_advanced("learner_noise_sizes", base.learner_noise_sizes) == (
        "0.01, 0.02, 0.04"
    )
    # Kept in the settings file, and anything odd in it is the tested setup again.
    loaded = panel.PanelSettings.from_json(dataclasses.asdict(read))
    assert panel.advanced_values(loaded) == panel.advanced_values(read)
    odd = panel.PanelSettings.from_json(
        {
            "learner_noise_scouts": 40, "learner_noise_sizes": "lots",
            "kill_blocks_when_stalled": 3, "record_board": "yes",
        }
    )  # fmt: skip
    assert panel.advanced_values(odd) == panel.advanced_values(base)


def test_the_experiments_are_on_the_tab_for_gpu_leagues_and_say_what_is_known() -> None:
    placed = {
        setting.name: (section.key, setting)
        for section in panel.ADVANCED_SECTIONS
        for setting in section.settings
    }
    for name in ("learner_noise_scouts", "learner_noise_sizes", "kill_blocks_when_stalled"):
        assert placed[name][0] == "explore"
    assert placed["record_board"][0] == "learning"
    for name in panel.ADVANCED_FIELDS[-4:]:
        _section, setting = placed[name]
        assert setting.where == "gpu" and setting.more, name
    for name in ("learner_noise_scouts", "kill_blocks_when_stalled", "record_board"):
        assert "experimental" in placed[name][1].label
    # The numbers each one rests on are said, as they were measured.
    noise = placed["learner_noise_scouts"][1].more
    assert "16.741 s against 16.852 s" in noise and "13.194 s against 13.348 s" in noise
    assert "2 of 5 runs" in noise and "new seed is running" in noise
    blocks = placed["kill_blocks_when_stalled"][1].more
    assert "18.4 s to 17.828 s" in blocks and "close the reward line are not" in blocks
    board = placed["record_board"][1].more
    assert "0.013 to 0.022 s" in board and "3 of 3 leagues" in board
    assert "Not yet tried as part of a real run" in board


def test_practice_from_saved_moments_needs_no_detour_scout(runs: Path) -> None:
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, learner_practice=True
    )
    panel.check_advanced_choices(settings)  # not refused
    arguments = panel.gpu_learner_arguments(settings)
    assert "--learner-practice" in arguments and "--learner-scouts" not in arguments


def test_old_saved_settings_take_full_lock_steering_and_a_later_choice_is_kept(
    runs: Path,
) -> None:
    v1, v2 = "live_gamepad_v1", "live_gamepad_v2"
    # Saved before full lock existed: v1 was the default, not a choice.
    old = panel.PanelSettings.from_json({"run_name": "main", "gym_steering": v1})
    assert old.gym_steering == v2 and old.settings_format == panel.SETTINGS_FORMAT
    # Chosen and saved by this panel: kept.
    chosen = panel.PanelSettings.from_json(
        {"run_name": "main", "gym_steering": v1, "settings_format": panel.SETTINGS_FORMAT}
    )
    assert chosen.gym_steering == v1
    assert "--gym-steering" not in panel.gym_arguments(old)
    assert panel.gym_arguments(chosen)[-2:] == ["--gym-steering", v1]
