"""Racing IQN drivers in tools/distill_compare.py (the code copy runs/dev-distill's
compare_drivers.py, which the hand-over tool distill_driver.py drives and times through; the
download's own compare_drivers.py is another tool): reading every file an IQN league keeps,
where each driver's IQN settings come from, the check of its inputs, how it drives (its
greedy action, noisy nets on their mean weights), and that a QR-SAC driver loads as before.

Ported from the dev copy's tests/test_compare_iqn.py. The download ships one track,
TMRL-TRAIN, which has no kill blocks: the tests that look for the track's blocks reaching the
simulators read it with two (``two_blocks``).

Everything runs on the processor with small networks; the simulator is a fake one."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun  # noqa: E402
import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun import shared_learner, tickgym_environment  # noqa: E402
from tmrl_speedrun.algorithms.iqn import (  # noqa: E402
    SETTINGS_FILE,
    IQNLearner,
    IQNSettings,
    write_settings_file,
)
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import _ActorDriver, _new_learner  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import SharedLearner  # noqa: E402
from tmrl_speedrun.tickgym_environment import TickGymSettings  # noqa: E402
from tmrl_speedrun.types import Action  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBS = 136  # the recipes' own inputs (no sight)
SIGHT = 53  # what sight rays-v1 adds
WHOLE = OBS + SIGHT
CARS_RECIPE = "configs/iqn/cars-short-g995.toml"  # an IQN league's cars
RUN_RECIPE = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short-slow.toml"  # QR-SAC
TRACK = "tmrl-train"  # the one track the download ships
# Two kill blocks (Vacanza's, as the dev copy's tests had them on its track).
KILL_BLOCKS = [
    {"center": [852.0, 157.0, 888.2], "heading_deg": 90.0, "height_m": 14.0,
     "length_m": 40.0, "name": "Finish outside", "width_m": 24.0},
    {"center": [862.3, 187.4, 903.3], "heading_deg": 50.1, "height_m": 14.0,
     "length_m": 32.0, "name": "Middle outside", "width_m": 30.0},
]  # fmt: skip


def _load_compare() -> Any:
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        found = importlib.util.spec_from_file_location(
            "distill_compare", ROOT / "tools" / "distill_compare.py"
        )
        assert found is not None and found.loader is not None
        module = importlib.util.module_from_spec(found)
        sys.modules[found.name] = module
        found.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return module


compare = _load_compare()


def test_this_copy_is_the_one_under_test() -> None:
    assert Path(tmrl_speedrun.__file__).resolve().is_relative_to(ROOT / "src")
    assert Path(compare.__file__).resolve().is_relative_to(ROOT / "tools")
    # The hand-over's own module, beside the download's compare_drivers.py, not in its place.
    assert Path(compare.__file__).name == "distill_compare.py"
    assert (ROOT / "tools" / "compare_drivers.py").is_file()


@pytest.fixture
def here(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run from the project folder: a track's reward line is named relative to it."""

    monkeypatch.chdir(ROOT)
    return ROOT


@pytest.fixture
def two_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run's track read with two kill blocks (every reader takes ``read_track`` from
    the tracks module when it runs)."""

    from tmrl_speedrun import tracks
    from tmrl_speedrun.kill_blocks import kill_blocks_from_json

    original = tracks.read_track
    blocks = kill_blocks_from_json(KILL_BLOCKS)
    assert len(blocks) == 2 and not original(ROOT / "tracks", TRACK).kill_blocks

    def read(root: Path, track_id: str) -> Any:
        track = original(root, track_id)
        return dataclasses.replace(track, kill_blocks=blocks) if track_id == TRACK else track

    monkeypatch.setattr(tracks, "read_track", read)


def _tiny(**changes: Any) -> IQNSettings:
    values: dict[str, Any] = {
        "torso_sizes": (32, 32),
        "embedding_dim": 16,
        "head_hidden": 32,
        "batch_size": 32,
        "memory_schedule": ((0, 400, 64),),
        "samples_per_row": 0.0,
        "lr_schedule": ((0, 1e-3),),
        "publish_every_updates": 5,
    }
    values.update(changes)
    return IQNSettings(**values)


def _config(recipe: str = CARS_RECIPE) -> Any:
    config = load_config(ROOT / recipe)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=dataclasses.replace(config.algorithm, device="cpu", warmup_steps=32),
    )


def _trained(learner: Any, seed: int = 0, size: float = 0.2) -> Any:
    """Move every weight a little, so the network's choices are not those of its start."""

    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * size)
    return learner


def _observations(count: int, size: int = OBS, seed: int = 1) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.normal(size=size).astype(np.float32) for _ in range(count)]


def _greedy(learner: Any, observation: np.ndarray) -> Action:
    return Action(*(float(value) for value in learner.act(observation, deterministic=True)))


def _board(path: Path, learner: Any) -> Path:
    """A league's ``league-best.pt``: the champion's learner state and its record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"learner": learner.state_dict(), "record": {"time_ms": 1.0}}, path)
    return path


def _league(
    folder: Path, *, sight: str | None = None, config: str = CARS_RECIPE, track: str = TRACK
) -> Path:
    """A league folder's run record (what a driver's own league says about its inputs)."""

    folder.mkdir(parents=True, exist_ok=True)
    backend = {
        "kind": "tickgym", "map_path": str(folder / "map.Map.Gbx"), "seed": 1,
        "steering": "live_gamepad_v1",
    }  # fmt: skip
    if sight is not None:
        backend["sight"] = sight
    record = {"backend": backend, "config": config, "track": track}
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


RUN_BACKEND = {
    "kind": "tickgym", "map_path": "C:/maps/vacanza.Map.Gbx", "seed": 1,
    "steering": "live_gamepad_v1", "sight": "rays-v1",
}  # fmt: skip


def _plan(paths: dict[str, Path], **options: Any) -> tuple[dict[str, Any], list[str]]:
    """``plan_drivers`` on the QR-SAC run used here: its recipe, Vacanza, sight rays-v1."""

    backend = {**RUN_BACKEND, **options.pop("backend", {})}
    backend = {key: value for key, value in backend.items() if value is not None}
    return compare.plan_drivers(
        paths, options.pop("flags", {}), options.pop("recipe", RUN_RECIPE), backend, TRACK
    )


# --------------------------------------------------------------------------------------
# Every file an IQN league keeps
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("noisy", [False, True], ids=["plain", "rainbow"])
def test_each_iqn_file_kind_loads_with_its_settings_and_drives_as_its_network(
    tmp_path: Path, noisy: bool
) -> None:
    settings = _tiny(noisy_nets=noisy)
    trainer = forever.ForeverTrainer.open(
        _config(),
        forever.ForeverSettings(
            run_root=tmp_path / "car", eval_every_episodes=2, eval_laps_per_side=1,
            critic_warmup_updates=0, save_every_episodes=1, rollback_enabled=False,
        ),
        source_path=None, expected_source_sha256=None, fresh=True, iqn=settings,
        log=lambda _line: None,
    )  # fmt: skip
    shared = SharedLearner(
        _config(), OBS, tmp_path / "league", method="iqn", iqn_settings=settings,
        log=lambda _line: None,
    )  # fmt: skip
    _trained(shared.learner, seed=4)
    (tmp_path / "league").mkdir(parents=True, exist_ok=True)
    shared.save()
    board = tmp_path / "league" / "league-best.pt"
    torch.save({"learner": trainer.champion_state, "record": {"time_ms": 1.0}}, board)
    files = {
        board: trainer.learner,  # the board keeps the champion's learner state
        tmp_path / "car" / forever.CHAMPION_ACTOR_FILE: trainer.learner,
        tmp_path / "car" / forever.STATE_FILE: trainer.learner,
        tmp_path / "league" / shared_learner.LEARNER_STATE_FILE: shared.learner,
    }
    for path, source in files.items():
        assert path.is_file(), path
        saved = load_state(path)  # as the tool reads it: plain data only
        assert compare.is_iqn(saved), path
        assert compare.iqn_settings_for("A", path, saved, None) == (settings, "its file")
        assert compare.iqn_inputs("A", path, saved) == OBS
        assert compare.driver_settings(path) == settings  # as before
        driver = compare.iqn_driver(compare.actor_state(path), settings, take=OBS, seen=OBS)
        assert driver.learner.settings.noisy_nets is noisy
        for observation in _observations(20):
            assert driver.act(observation) == _greedy(source, observation), path


# --------------------------------------------------------------------------------------
# Where the settings come from
# --------------------------------------------------------------------------------------


def test_settings_come_from_the_file_then_its_folder_then_the_flag(tmp_path: Path) -> None:
    settings = _tiny(noisy_nets=True)
    learner = IQNLearner(OBS, settings, seed=2)
    actor = learner.actor.state_dict()
    for name, payload in (
        ("bare", {"actor": actor, "observation_dim": OBS}),  # no mark: known by its layers
        ("marked", {"actor": actor, "method": "iqn"}),  # the mark without the settings
    ):
        folder = tmp_path / name
        folder.mkdir()
        path = folder / "champion-actor.pt"
        torch.save(payload, path)
        saved = load_state(path)
        assert compare.is_iqn(saved)
        with pytest.raises(compare.DriverError, match="give them with --a-iqn-settings"):
            compare.iqn_settings_for("A", path, saved, None)
        # The flag, as a league's settings file or as a settings .toml.
        flag = tmp_path / f"{name}-flag" / SETTINGS_FILE
        write_settings_file(flag, settings)
        assert compare.iqn_settings_for("A", path, saved, str(flag)) == (
            settings, f"--a-iqn-settings {flag}"
        )  # fmt: skip
        toml = ROOT / "configs" / "iqn" / "rainbow-g995.toml"
        found, source = compare.iqn_settings_for("B", path, saved, str(toml))
        assert found.noisy_nets and source == f"--b-iqn-settings {toml}"
        # The league's settings file next to it comes before the flag ...
        write_settings_file(folder / SETTINGS_FILE, settings)
        assert compare.iqn_settings_for("A", path, saved, None) == (
            settings, f"{SETTINGS_FILE} next to it"
        )  # fmt: skip
        # ... and a flag that agrees on how it drives is fine; one that does not is refused.
        agreeing = tmp_path / f"{name}-agree.json"
        write_settings_file(agreeing, dataclasses.replace(settings, batch_size=64))
        assert compare.iqn_settings_for("A", path, saved, str(agreeing))[0] == settings
        other = tmp_path / f"{name}-other.json"
        write_settings_file(other, dataclasses.replace(settings, noisy_nets=False))
        with pytest.raises(compare.DriverError, match=r"disagrees .* on noisy_nets"):
            compare.iqn_settings_for("A", path, saved, str(other))
    # The file's own settings come first, before a different settings file in its folder.
    folder = tmp_path / "own"
    write_settings_file(folder / SETTINGS_FILE, _tiny(steering_levels=5))
    path = _board(folder / "league-best.pt", learner)
    assert compare.iqn_settings_for("A", path, load_state(path), None) == (settings, "its file")
    # Settings that cannot be used are refused with the reason.
    broken = tmp_path / "broken.pt"
    torch.save({"actor": actor, "method": "iqn", "iqn_settings": {"steering_levels": 4}}, broken)
    with pytest.raises(compare.DriverError, match=r"cannot be used: .*steering_levels"):
        compare.iqn_settings_for("A", broken, load_state(broken), None)


def test_settings_from_the_folder_or_the_flag_reach_the_workers(tmp_path: Path, here: Path) -> None:
    settings = _tiny()
    learner = _trained(IQNLearner(OBS, settings, seed=5))
    path = _league(tmp_path / "iqn") / "champion-actor.pt"
    torch.save({"actor": learner.actor.state_dict(), "observation_dim": OBS}, path)
    flag = tmp_path / "flag.json"
    write_settings_file(flag, settings)
    flags = {"a": str(flag), "b": str(flag)}
    plans, lines = _plan({"a": path, "b": path}, flags=flags)
    assert plans["a"]["settings"] == settings.to_json() == plans["b"]["settings"]
    assert len(lines) == 2  # one line each; both leagues were checked
    assert f"settings from --a-iqn-settings {flag}" in lines[0]
    assert f"settings from --b-iqn-settings {flag}" in lines[1]
    # B without its flag (and no settings file): refused, naming its flag.
    with pytest.raises(compare.DriverError, match="give them with --b-iqn-settings"):
        _plan({"a": path, "b": path}, flags={"a": str(flag)})
    # The league's own settings file, once there, is used before the flags.
    write_settings_file(path.parent / SETTINGS_FILE, settings)
    plans, lines = _plan({"a": path, "b": path}, flags=flags)
    assert all(f"settings from {SETTINGS_FILE} next to it" in line for line in lines)
    assert plans["a"]["settings"] == settings.to_json()


# --------------------------------------------------------------------------------------
# The inputs
# --------------------------------------------------------------------------------------


def test_the_input_count_is_checked_against_the_first_layer() -> None:
    taken = compare.inputs_taken
    assert taken("A", WHOLE, WHOLE, OBS, "rays-v1") == WHOLE  # the run's whole observation
    assert taken("A", OBS, WHOLE, OBS, "rays-v1") == OBS  # trained without sight
    assert taken("A", OBS, OBS, OBS, None) == OBS
    with pytest.raises(compare.DriverError, match=r"takes 150 inputs; the run gives 189 \(136 "
                       r"from its recipe and 53 from its sight rays-v1\)"):  # fmt: skip
        taken("A", 150, WHOLE, OBS, "rays-v1")
    with pytest.raises(compare.DriverError, match=r"takes 189 inputs; the run gives 136"):
        taken("B", WHOLE, OBS, OBS, None)
    # With its own league known, its sight decides.
    assert taken("A", OBS, WHOLE, OBS, "rays-v1", None) == OBS
    assert taken("A", WHOLE, WHOLE, OBS, "rays-v1", "rays-v1") == WHOLE
    with pytest.raises(compare.DriverError, match="trained with sight rays-v1 and this run"):
        taken("A", WHOLE, OBS, OBS, None, "rays-v1")
    with pytest.raises(compare.DriverError, match="its own league's recipe and sight give 189"):
        taken("A", OBS, WHOLE, OBS, "rays-v1", "rays-v1")


def test_a_file_whose_numbers_disagree_is_refused(tmp_path: Path) -> None:
    learner = IQNLearner(OBS, _tiny(), seed=1)
    path = tmp_path / "champion-actor.pt"
    payload = {
        "actor": learner.actor.state_dict(), "method": "iqn",
        "iqn_settings": learner.settings.to_json(), "observation_dim": OBS + 1,
    }  # fmt: skip
    torch.save(payload, path)
    with pytest.raises(compare.DriverError, match=r"records 137 inputs but .* takes 136"):
        compare.iqn_inputs("A", path, load_state(path))
    torch.save({**payload, "actor": {"other.weight": torch.zeros(2, 2)}}, path)
    with pytest.raises(compare.DriverError, match="no IQN first layer"):
        compare.iqn_inputs("A", path, load_state(path))
    # Weights of the other noisy-nets kind than the settings say: refused, not rebuilt.
    plain = learner.actor.state_dict()
    with pytest.raises(compare.DriverError, match=r"noisy nets off, but .* have them on"):
        compare.iqn_driver(plain, _tiny(noisy_nets=True), take=OBS, seen=OBS)
    with pytest.raises(compare.DriverError, match="do not fit"):
        compare.iqn_driver(plain, _tiny(head_hidden=16), take=OBS, seen=OBS)


def test_each_driver_gets_the_inputs_it_was_trained_on(tmp_path: Path, here: Path) -> None:
    """On a run with sight, a driver trained with it takes everything and one trained
    without takes the run's inputs less the sight's, by its league's record or, without
    one, by its count; anything else is refused before a lap is driven."""

    seeing = _board(_league(tmp_path / "seeing", sight="rays-v1") / "league-best.pt",
                    IQNLearner(WHOLE, _tiny(), seed=1))  # fmt: skip
    blind = _board(_league(tmp_path / "blind") / "league-best.pt",
                   IQNLearner(OBS, _tiny(noisy_nets=True), seed=2))  # fmt: skip
    plans, lines = _plan({"a": seeing, "b": blind})
    assert (plans["a"]["take"], plans["a"]["seen"]) == (WHOLE, WHOLE)
    assert (plans["b"]["take"], plans["b"]["seen"]) == (OBS, WHOLE)
    assert len(lines) == 2  # one line for each IQN driver: both leagues were checked
    assert "driver A (league-best.pt) is an IQN driver, settings from its file" in lines[0]
    assert "no noisy nets; 189 inputs, the run's whole observation" in lines[0]
    rainbow = "noisy nets on, driven on their mean weights; 136 inputs, the run's first 136"
    assert rainbow in lines[1]
    for plan in plans.values():
        pickle.dumps(plan)  # goes to the worker processes as it is
    # Without its league's record, the count decides, and the tool says so.
    loose = _board(tmp_path / "loose" / "league-best.pt", IQNLearner(OBS, _tiny(), seed=3))
    plans, lines = _plan({"a": loose, "b": seeing})
    assert plans["a"]["take"] == OBS and "could not be checked (no run.json" in lines[1]
    odd = _board(tmp_path / "odd" / "league-best.pt", IQNLearner(150, _tiny(), seed=3))
    with pytest.raises(compare.DriverError, match="driver B takes 150 inputs; the run gives 189"):
        _plan({"a": seeing, "b": odd})
    # A run without sight cannot feed a driver that was trained with it.
    with pytest.raises(compare.DriverError, match="trained with sight rays-v1 and this run has"):
        _plan({"a": blind, "b": seeing}, backend={"sight": None})
    # A league whose record says sight but whose driver has the count without it.
    wrong = _board(_league(tmp_path / "wrong", sight="rays-v1") / "league-best.pt",
                   IQNLearner(OBS, _tiny(), seed=4))  # fmt: skip
    with pytest.raises(compare.DriverError, match="its own league's recipe and sight give 189"):
        _plan({"a": wrong, "b": seeing})


def test_a_driver_trained_on_other_inputs_of_the_same_count_is_refused(
    tmp_path: Path, here: Path
) -> None:
    recipe = (ROOT / CARS_RECIPE).read_text(encoding="utf-8")
    assert "history_length = 2" in recipe
    changed = tmp_path / "cars-changed.toml"
    changed.write_text(recipe.replace("history_length = 2", "history_length = 3"), "utf-8")
    other = _board(_league(tmp_path / "other", config=str(changed)) / "league-best.pt",
                   IQNLearner(OBS, _tiny(), seed=1))  # fmt: skip
    with pytest.raises(compare.DriverError, match=r"\[observation\] settings differ"):
        _plan({"a": other, "b": other})
    # The pieces apart: the map first, then the reward line, the recipe's other parts.
    view = compare.road_view(CARS_RECIPE, TRACK, None, ROOT)
    run = compare.road_view(RUN_RECIPE, TRACK, "rays-v1", ROOT)
    assert compare.road_differences(view, run) == []  # an IQN league's cars, a QR-SAC run
    moved = dataclasses.replace(view, line="another line")
    assert compare.road_differences(moved, view) == [
        "its reward line (the track's centerline) is another one"
    ]
    config = view.config
    elsewhere = dataclasses.replace(
        view,
        config=dataclasses.replace(
            config,
            progress=dataclasses.replace(config.progress, expected_map_uid_fingerprint=1),
        ),
    )
    assert compare.road_differences(elsewhere, view) == ["it was trained on another map"]
    faster = dataclasses.replace(
        view,
        config=dataclasses.replace(
            config, action=dataclasses.replace(config.action, frequency_hz=25.0)
        ),
    )
    assert compare.road_differences(faster, view) == ["its recipe's [action] frequency_hz differ"]


# --------------------------------------------------------------------------------------
# How an IQN driver drives
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("noisy", [False, True], ids=["plain", "rainbow"])
def test_the_iqn_driver_is_its_deterministic_greedy_action(tmp_path: Path, noisy: bool) -> None:
    settings = _tiny(noisy_nets=noisy, noisy_sigma0=8.0)
    learner = _trained(IQNLearner(OBS, settings, seed=7), seed=8)
    path = _board(tmp_path / "league-best.pt", learner)
    driver = compare.iqn_driver(compare.actor_state(path), settings, take=OBS, seen=OBS)
    observations = _observations(60, seed=9)
    chosen = [driver.act(observation) for observation in observations]
    for observation, action in zip(observations, chosen, strict=True):
        assert action == _greedy(learner, observation)
        # What the tool drove before: the network's own deterministic sample.
        assert action == _ActorDriver(learner.actor).act(observation)
    # Exploration settings and new noise change nothing: no random action, mean weights.
    driver.learner.set_exploration({"epsilon": 1.0, "epsilon_boltzmann": 1.0})
    if noisy:
        driver.learner.actor.reset_noise()
    assert [driver.act(observation) for observation in observations] == chosen
    if noisy:
        # The noise is large enough to matter: a training race (new noise every decision,
        # no epsilon) would often choose otherwise.
        learner.set_exploration({"epsilon": 0.0, "epsilon_boltzmann": 0.0})
        explored = [
            Action(*(float(value) for value in learner.act(observation)))
            for observation in observations
        ]
        assert sum(a != b for a, b in zip(explored, chosen, strict=True)) > 5
        assert all(layer.noisy for layer in driver.learner.actor.noisy_layers())


def test_a_driver_trained_without_sight_sees_the_runs_inputs_less_the_sights() -> None:
    settings = _tiny(noisy_nets=True)
    learner = _trained(IQNLearner(OBS, settings, seed=3))
    driver = compare.iqn_driver(learner.actor.state_dict(), settings, take=OBS, seen=WHOLE)
    for observation in _observations(20, size=WHOLE):
        assert driver.act(observation) == _greedy(learner, observation[:OBS])
    with pytest.raises(compare.DriverError, match=r"the run gave 136 inputs; .* set up for 189"):
        driver.act(np.zeros(OBS, dtype=np.float32))
    with pytest.raises(compare.DriverError, match="cannot take"):
        compare.iqn_driver(learner.actor.state_dict(), settings, take=OBS, seen=OBS - 1)


# --------------------------------------------------------------------------------------
# QR-SAC drivers as before
# --------------------------------------------------------------------------------------


def test_qrsac_files_still_load_as_before(tmp_path: Path) -> None:
    learner = _new_learner(_config(), OBS)
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.add_(0.05)
    board = _board(tmp_path / "league-best.pt", learner)
    champion = tmp_path / "champion-actor.pt"
    torch.save({"actor": learner.actor.state_dict(), "observation_dim": OBS}, champion)
    for path in (board, champion):
        saved = load_state(path)
        assert not compare.is_iqn(saved) and compare.driver_settings(path) is None
        assert list(compare.actor_state(path)) == list(learner.actor.state_dict())
    # No IQN driver: nothing is read but the two files, and nothing more is said.
    plans, lines = compare.plan_drivers(
        {"a": board, "b": champion}, {}, "no recipe needed", RUN_BACKEND, None
    )
    assert plans == {
        "a": {"kind": "qrsac", "path": str(board)},
        "b": {"kind": "qrsac", "path": str(champion)},
    }
    assert lines == []
    backend = TickGymSettings(map_path=Path("vacanza.Map.Gbx"))
    for plan in plans.values():
        driver = compare.build_driver(plan, _config(), backend)
        assert isinstance(driver, _ActorDriver)
        for observation in _observations(10):
            assert driver.act(observation) == _ActorDriver(learner.actor).act(observation)
    with pytest.raises(compare.DriverError, match="--b-iqn-settings is for an IQN driver"):
        compare.plan_drivers(
            {"a": board, "b": champion}, {"b": "x.json"}, "no recipe needed", RUN_BACKEND, None
        )


def test_a_run_is_named_or_given_as_a_folder_of_a_copy_with_the_same_files(
    tmp_path: Path,
) -> None:
    league = _league(tmp_path / "copy" / "runs" / "forever" / "q-run", sight="rays-v1",
                     config=RUN_RECIPE)  # fmt: skip
    root, config, backend, track = compare.run_setup(str(league))
    assert (root, config, track) == (league.resolve(), RUN_RECIPE, TRACK)
    assert backend["sight"] == "rays-v1"
    assert compare.run_folder("q-run") == ROOT / "runs" / "forever" / "q-run"
    assert compare.copy_root_of(league) == (tmp_path / "copy").resolve()
    compare.same_files_here(root, config, track)  # that copy has none of them: this copy's
    mine = tmp_path / "copy" / RUN_RECIPE
    mine.parent.mkdir(parents=True)
    mine.write_bytes((ROOT / RUN_RECIPE).read_bytes())
    compare.same_files_here(root, config, track)  # the same file
    mine.write_bytes((ROOT / RUN_RECIPE).read_bytes() + b"\n# changed\n")
    with pytest.raises(SystemExit, match="differs from this copy's"):
        compare.same_files_here(root, config, track)


# --------------------------------------------------------------------------------------
# A whole comparison on a fake simulator
# --------------------------------------------------------------------------------------


class FakeGym:
    """A simulator stand-in: inputs that depend on the start and the decision, and a car
    that covers more ground with gas, less with the brake, and always finishes 12 units."""

    tick_ms = 10
    inputs = WHOLE
    made: ClassVar[list[Any]] = []

    def __init__(self, config: Any, settings: Any, **options: Any) -> None:
        FakeGym.made.append((settings.sight, len(options["kill_blocks"])))

    def start(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _look(self) -> np.ndarray:
        rng = np.random.default_rng(self.key * 1000 + self.steps)
        return rng.normal(size=self.inputs).astype(np.float32)

    def reset(self, **_options: Any) -> Any:
        self.key, self.steps, self.distance, self.clock = 0, 0, 0.0, 0
        return SimpleNamespace(observation=self._look())

    def delay_start(self, ticks: int) -> Any:
        self.key, self.clock = ticks, ticks * self.tick_ms
        return SimpleNamespace(observation=self._look())

    def step(self, action: Action) -> Any:
        self.steps += 1
        self.clock += 50
        self.distance += (
            0.5 + 0.5 * action.throttle - 0.2 * action.brake + 0.05 * abs(action.steering)
        )
        finished = self.distance >= 12.0
        return SimpleNamespace(
            observation=self._look(),
            terminated=finished,
            truncated=not finished and self.steps >= 60,
            reason="finish" if finished else "timeout",
            frame=SimpleNamespace(race_time_ms=self.clock),
            info={"progress_fraction": min(1.0, self.distance / 12.0)},
        )


class InlinePool:
    """``multiprocessing``'s pool, run here; each job must still travel as the real one."""

    def __init__(self, _workers: int) -> None:
        pass

    def __enter__(self) -> InlinePool:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def map(self, function: Any, jobs: list[Any]) -> list[Any]:
        return [function(pickle.loads(pickle.dumps(job))) for job in jobs]


def test_an_iqn_driver_races_a_qrsac_driver_on_a_fake_simulator(
    tmp_path: Path,
    here: Path,
    two_blocks: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    from polish_driver import drive_lap

    run = _league(tmp_path / "runs" / "forever" / "q-run", sight="rays-v1", config=RUN_RECIPE)
    settings = _tiny(noisy_nets=True)
    iqn = _trained(IQNLearner(OBS, settings, seed=11), seed=12, size=0.5)
    first = _board(_league(tmp_path / "rainbow") / "league-best.pt", iqn)
    qrsac = _new_learner(load_config(ROOT / RUN_RECIPE), WHOLE)
    second = _board(run / "league-best.pt", qrsac)
    monkeypatch.setattr(tickgym_environment, "TickGymEnvironment", FakeGym)
    monkeypatch.setattr(
        compare,
        "multiprocessing",
        SimpleNamespace(get_context=lambda _kind: SimpleNamespace(Pool=InlinePool)),
    )
    threads = torch.get_num_threads()
    FakeGym.made = []
    out = tmp_path / "laps.json"
    try:
        assert compare.main([
            "--run", str(run), "--a", str(first), "--b", str(second), "--starts", "6",
            "--workers", "2", "--json", str(out),
        ]) == 0  # fmt: skip
    finally:
        torch.set_num_threads(threads)
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("  driver A (league-best.pt) is an IQN driver")
    assert "the run's first 136, its 53 sight inputs left out" in printed[0]
    assert printed[1] == f"6 starts (16 to 21) on run '{run}'"
    assert printed[2].startswith("  A (league-best.pt): finished 6 of 6; mean ")
    assert printed[3].startswith("  B (league-best.pt): finished 6 of 6; mean ")
    assert printed[4].startswith("  same-start difference (B minus A) over 6 starts: ")
    assert printed[-1].startswith("  verdict: ")
    # One simulator per worker, with the run's sight and the track's two kill blocks.
    assert FakeGym.made == [("rays-v1", 2), ("rays-v1", 2)]
    # The same laps again, driven here by the two networks themselves.
    gym = FakeGym(None, SimpleNamespace(sight="rays-v1"), kill_blocks=())
    policies = {
        "a": SimpleNamespace(act=lambda observation: _greedy(iqn, observation[:OBS])),
        "b": _ActorDriver(qrsac.actor),
    }
    expected = {
        name: {str(start): drive_lap(gym, policy, start)[0] for start in range(16, 22)}
        for name, policy in policies.items()
    }
    laps = json.loads(out.read_text(encoding="utf-8"))
    assert laps["starts"] == list(range(16, 22))
    assert laps["times"] == expected
    assert any(value is not None for value in expected["a"].values())
