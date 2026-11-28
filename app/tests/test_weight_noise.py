"""Noise scouts: training races driven with slightly changed weights (no simulator needed)."""

from __future__ import annotations

import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import polish_driver  # noqa: E402
import train_forever as trainer_tool  # noqa: E402

from tmrl_speedrun import networks  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_league import SharedLearnerSpec, read_league_spec  # noqa: E402
from tmrl_speedrun.forever_training import RUN_FILE  # noqa: E402
from tmrl_speedrun.weight_noise import (  # noqa: E402
    DEFAULT_SIZES,
    ChangedDriver,
    NoiseRace,
    WeightNoise,
    changed_weights,
    check_sizes,
    parse_sizes,
    sizes_text,
    unit_steps,
)

OBS = 24
WIDTH = 64
SPREAD_ROW = 1  # of the steering head; row 0 is the steering's mean


def _learner(network: str | None = None, *, seed: int = 7) -> Any:
    """A small driver whose layers each have their own typical size, as a trained one has
    (an untrained driver's read-outs are next to nothing)."""

    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    algorithm = dataclasses.replace(config.algorithm, hidden_sizes=(WIDTH, WIDTH), device="cpu")
    learner = networks.learner_class(network)(
        OBS, algorithm, seed=seed, policy_guard=config.policy_guard
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for index, parameter in enumerate(learner.actor.parameters()):
            parameter.add_(0.02 * (1 + index) * torch.randn(parameter.shape, generator=generator))
    networks.project_to_sphere(learner.actor)  # only simba-v2 has anything to put back
    return learner


def _weights(learner: Any) -> dict[str, Any]:
    return {key: value.detach().clone() for key, value in learner.actor.named_parameters()}


def _same(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[key], second[key]) for key in first
    )


def test_each_weight_is_changed_by_a_share_of_its_layers_typical_size() -> None:
    learner = _learner()
    weights = _weights(learner)
    steps = unit_steps(weights)
    assert steps.keys() == weights.keys()
    typical = {}
    for layer in ("trunk.0", "trunk.2", "pedal_logits", "joint_head"):
        typical[layer] = float(weights[f"{layer}.weight"].double().pow(2).mean().sqrt())
        # One step for the whole layer, and its bias takes the same.
        for kind in ("weight", "bias"):
            step = steps[f"{layer}.{kind}"]
            assert step.shape == weights[f"{layer}.{kind}"].shape
            assert float(step.min()) == float(step.max())
            assert float(step.max()) == pytest.approx(typical[layer], rel=1e-6)
    assert len({round(value, 4) for value in typical.values()}) == 4  # the layers do differ
    # The steering's mean is sized by its own row.
    mean_row = float(weights["steering_head.weight"][0].double().pow(2).mean().sqrt())
    assert float(steps["steering_head.weight"][0].max()) == pytest.approx(mean_row, rel=1e-6)
    assert float(steps["steering_head.bias"][0]) == pytest.approx(mean_row, rel=1e-6)

    # They are the steps polish_driver.py searches "all" a driver's weights with, and the
    # numbers that tool never changes get no step here either.
    state = learner.actor.state_dict()
    layout = polish_driver.layout_of(state)
    flat = polish_driver.flatten(state, layout)
    indices, scales = polish_driver.search_space(flat, layout, "all")
    expected = np.zeros_like(flat)
    expected[indices] = scales
    mine = polish_driver.flatten(steps, layout)
    np.testing.assert_allclose(mine, expected, rtol=1e-6)
    assert set(np.flatnonzero(mine == 0.0).tolist()) == set(range(flat.size)) - set(
        indices.tolist()
    )

    # The noise is Gaussian, of the size asked for in those steps.
    changed = changed_weights(weights, 0.02, np.random.default_rng(3))
    for key in ("trunk.0.weight", "trunk.2.weight"):
        share = (changed[key] - weights[key]) / steps[key]
        assert float(share.std()) == pytest.approx(0.02, rel=0.05)
        assert abs(float(share.mean())) < 0.002
    every = torch.cat(
        [
            ((changed[key] - weights[key]) / steps[key]).flatten()[steps[key].flatten() > 0]
            for key in weights
        ]
    )
    assert float(every.std()) == pytest.approx(0.02, rel=0.03)
    assert float(every.abs().max()) < 0.02 * 6
    # Twice the size is twice the change.
    doubled = changed_weights(weights, 0.04, np.random.default_rng(3))
    for key in weights:
        assert torch.allclose(
            doubled[key] - weights[key], 2 * (changed[key] - weights[key]), atol=1e-6
        )
    # A layer of nothing but zeros still gets a small step, as in polish_driver.py.
    empty = {key: torch.zeros_like(value) for key, value in weights.items()}
    assert float(unit_steps(empty)["trunk.0.weight"].max()) == pytest.approx(1e-3)


def test_the_row_that_sets_the_steerings_spread_is_never_changed() -> None:
    weights = _weights(_learner())
    steps = unit_steps(weights)
    assert float(steps["steering_head.weight"][SPREAD_ROW].abs().max()) == 0.0
    assert float(steps["steering_head.bias"][SPREAD_ROW]) == 0.0
    for seed in range(5):
        # Even a change as large as the weights themselves leaves it as it was.
        changed = changed_weights(weights, 1.0, np.random.default_rng(seed))
        for kind in ("weight", "bias"):
            key = f"steering_head.{kind}"
            assert torch.equal(changed[key][SPREAD_ROW], weights[key][SPREAD_ROW])
            assert not torch.equal(changed[key][0], weights[key][0])
        # Every other set of numbers is changed.
        assert all(not torch.equal(changed[key], weights[key]) for key in weights)
    # A driver whose spread cannot be told from its mean is not changed at all.
    with pytest.raises(ValueError, match="steering head"):
        unit_steps({"network.0.weight": torch.ones(6, 4), "network.0.bias": torch.ones(6)})
    with pytest.raises(ValueError, match="steering head"):
        changed_weights({"network.0.weight": torch.ones(6, 4)}, 0.01, np.random.default_rng(1))


def test_a_races_change_follows_from_the_cars_seed_and_the_races_number() -> None:
    weights = _weights(_learner())
    noise = WeightNoise(seed=11)
    races = [noise.race(number) for number in range(1, 6001)]
    assert noise.races == 6000 and noise.sizes == DEFAULT_SIZES
    assert races[0] == NoiseRace(1, races[0].size)
    # The size is drawn afresh for each race, and no size is preferred.
    drawn = Counter(race.size for race in races)
    assert set(drawn) == set(DEFAULT_SIZES)
    assert max(drawn.values()) < 1.1 * min(drawn.values())
    assert len({race.size for race in races[:10]}) == 3
    # The same car draws the same again, whatever it drew before; another car draws others.
    again = WeightNoise(seed=11)
    assert again.race(57) == races[56]
    assert [again.race(number) for number in range(1, 6001)] == races
    other = WeightNoise(seed=12)
    assert [other.race(number) for number in range(1, 301)] != races[:300]

    first = noise.changed(weights, races[0])
    assert _same(first, again.changed(weights, races[0]))
    assert _same(first, WeightNoise(seed=11, sizes=(0.5,)).changed(weights, races[0]))
    # Another race or another car: another change, also at the same size.
    same_size = next(race for race in races[1:] if race.size == races[0].size)
    assert not _same(first, noise.changed(weights, same_size))
    assert not _same(first, other.changed(weights, races[0]))
    # What it was given is left as it was.
    assert _same(weights, _weights(_learner()))


def test_a_size_of_zero_changes_nothing() -> None:
    learner = _learner()
    weights = _weights(learner)
    unchanged = changed_weights(weights, 0.0, np.random.default_rng(5))
    assert _same(unchanged, weights)
    assert all(unchanged[key] is not weights[key] for key in weights)  # a copy all the same
    still = WeightNoise(seed=3, sizes=(0.0,))
    race = still.race(1)
    assert race.size == 0.0 and _same(still.changed(weights, race), weights)
    driver = ChangedDriver(learner)
    driver.take(still, race)
    assert _same(dict(driver.actor.state_dict()), dict(learner.actor.state_dict()))


def test_the_sizes_are_checked_and_written_as_they_are_read() -> None:
    assert parse_sizes("0.01,0.02,0.04") == DEFAULT_SIZES
    assert sizes_text(DEFAULT_SIZES) == "0.01,0.02,0.04"
    assert parse_sizes(" 0.005 , 0.1,") == (0.005, 0.1)
    odd = (0.0123456789, 1 / 3)
    assert parse_sizes(sizes_text(odd)) == odd
    assert check_sizes([0, 1]) == (0.0, 1.0)
    for text in ("", " , ", "a,b", "0.01;0.02", "-0.1", "2", "nan", "inf"):
        with pytest.raises(ValueError, match="noise size"):
            parse_sizes(text)
    for sizes in ((), (True,), ("0.01",), (0.01, 1.5)):
        with pytest.raises(ValueError):
            WeightNoise(seed=1, sizes=sizes)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WeightNoise(seed=1.5)  # type: ignore[arg-type]
    for number in (-1, 1.5, True):
        with pytest.raises(ValueError):
            WeightNoise(seed=1).race(number)  # type: ignore[arg-type]
    for size in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            changed_weights(_weights(_learner()), size, np.random.default_rng(1))
    # A car's seed may be any whole number.
    assert WeightNoise(seed=-5).race(3).size in DEFAULT_SIZES


def test_every_race_starts_from_the_cars_own_weights_which_are_never_touched() -> None:
    learner = _learner()
    own = _weights(learner)
    noise = WeightNoise(seed=5, sizes=(0.03,))
    driver = ChangedDriver(learner)
    assert driver.actor is not learner.actor
    race = noise.race(1)
    for number in (1, 2, 3):
        race = noise.race(number)
        driver.take(noise, race)
        # This race's change on the car's own weights, and nothing of the races before.
        held = dict(driver.actor.named_parameters())
        assert _same(held, noise.changed(own, race)) and not _same(held, own)
        assert _same(_weights(learner), own)
    fresh = ChangedDriver(learner)
    fresh.take(noise, race)
    assert _same(dict(fresh.actor.state_dict()), dict(driver.actor.state_dict()))
    # Taken twice for one race, it is the same once-changed driver.
    driver.take(noise, race)
    assert _same(dict(driver.actor.named_parameters()), noise.changed(own, race))

    # New weights from the learner: the next race starts from those.
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.mul_(0.5).add_(0.1)
    newer = _weights(learner)
    race = noise.race(4)
    driver.take(noise, race)
    assert _same(dict(driver.actor.named_parameters()), noise.changed(newer, race))
    assert _same(_weights(learner), newer)
    # The copy is only driven with: it is not something that learns.
    assert all(not parameter.requires_grad for parameter in driver.actor.parameters())
    assert all(parameter.requires_grad for parameter in learner.actor.parameters())
    assert driver.actor.training == learner.actor.training


def test_a_changed_driver_decides_the_way_the_driver_does() -> None:
    learner = _learner()
    driver = ChangedDriver(learner)
    still = WeightNoise(seed=5, sizes=(0.0,))
    driver.take(still, still.race(1))
    observations = np.random.default_rng(2).normal(size=(40, OBS)).astype(np.float32)
    # With nothing changed it draws exactly what the driver draws, decision for decision.
    for deterministic in (False, True):
        torch.manual_seed(123)
        own = [learner.act(row, deterministic=deterministic) for row in observations]
        torch.manual_seed(123)
        copy = [driver.act(row, deterministic=deterministic) for row in observations]
        for mine, theirs in zip(copy, own, strict=True):
            assert mine.dtype == np.float32 and mine.shape == (3,)
            np.testing.assert_array_equal(mine, theirs)
    assert len({float(action[0]) for action in own}) > 1
    # With its weights changed the same observations get other steering: the change drives.
    noise = WeightNoise(seed=5, sizes=(0.2,))
    driver.take(noise, noise.race(2))
    changed = [driver.act(row, deterministic=True) for row in observations]
    differ = [float(mine[0]) != float(theirs[0]) for mine, theirs in zip(changed, own, strict=True)]
    assert sum(differ) > 30
    # Pedals are still one of the driver's four choices, and steering within full lock.
    assert all(set(action[1:].tolist()) <= {0.0, 1.0} and abs(action[0]) <= 1 for action in changed)
    with pytest.raises(ValueError, match="dimension"):
        driver.act(np.zeros(OBS + 1, dtype=np.float32))


def test_other_networks_are_changed_layer_by_layer_too() -> None:
    for network in (networks.SIMBA, networks.SIMBA_V2):
        learner = _learner(network)
        own = _weights(learner)
        steps = unit_steps(own)
        # Every set of numbers has a step; only the spread's row has none.
        for key, step in steps.items():
            if key.startswith("steering_head."):
                assert float(step[0].min()) > 0 and float(step[SPREAD_ROW].abs().max()) == 0.0
            else:
                assert float(step.min()) > 0
        noise = WeightNoise(seed=9, sizes=(0.05,))
        driver = ChangedDriver(learner)
        driver.take(noise, noise.race(1))
        held = dict(driver.actor.named_parameters())
        assert _same(_weights(learner), own)
        assert all(not torch.equal(held[key], own[key]) for key in own)
        for kind in ("weight", "bias"):
            key = f"steering_head.{kind}"
            assert torch.equal(held[key][SPREAD_ROW], own[key][SPREAD_ROW])
        observation = np.random.default_rng(4).normal(size=OBS).astype(np.float32)
        assert np.isfinite(driver.act(observation, deterministic=True)).all()
        if network == networks.SIMBA_V2:
            # Its layers are kept at length 1, and a changed copy's are too.
            spheres = [layer for layer in driver.actor.modules() if hasattr(layer, "project")]
            assert spheres
            for layer in spheres:
                lengths = layer.weight.norm(dim=1)
                assert torch.allclose(lengths, torch.ones_like(lengths), atol=1e-5)
        else:
            assert _same(held, noise.changed(own, NoiseRace(1, 0.05)))


def test_a_league_keeps_its_noise_scouts_in_its_record() -> None:
    plain = SharedLearnerSpec()
    assert plain.noise_scouts == 0 and plain.noise_sizes == ()
    assert "noise_scouts" not in plain.to_json() and "noise_sizes" not in plain.to_json()
    spec = SharedLearnerSpec(noise_scouts=3)
    assert spec.noise_sizes == DEFAULT_SIZES
    assert spec.to_json()["noise_scouts"] == 3
    assert spec.to_json()["noise_sizes"] == [0.01, 0.02, 0.04]
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    own = SharedLearnerSpec(noise_scouts=1, noise_sizes=(0.005, 0.03))
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(own.to_json()))) == own
    # A record from before the setting existed, or with something odd in it, means none.
    assert SharedLearnerSpec.from_json({"device": "cuda"}) == plain
    assert SharedLearnerSpec.from_json({"noise_scouts": True}) == plain
    assert SharedLearnerSpec.from_json({"noise_scouts": -2}) == plain
    assert SharedLearnerSpec.from_json({"noise_sizes": [0.5]}) == plain
    for bad in ({"noise_scouts": -1}, {"noise_scouts": 1.0}, {"noise_sizes": (0.01,)}):
        with pytest.raises(ValueError, match="noise"):
            SharedLearnerSpec(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="noise size"):
        SharedLearnerSpec(noise_scouts=1, noise_sizes=(2.0,))
    # The older settings are still given in the order they always were.
    assert SharedLearnerSpec("cuda", 4096, 2, None, False, 3).noise_scouts == 0


def test_the_last_cars_that_do_not_test_are_the_noise_scouts() -> None:
    def scouts(spec: SharedLearnerSpec, cars: int) -> list[int]:
        return [index for index in range(cars) if spec.noise_scout(index, cars)]

    spec = SharedLearnerSpec(testers=2, noise_scouts=3)
    assert scouts(spec, 10) == [7, 8, 9]
    started = [trainer_tool.noise_scout_arguments(spec, index, 10) for index in range(10)]
    assert started[:7] == [[]] * 7
    assert started[7:] == [["--noise-scout", "0.01,0.02,0.04"]] * 3
    own = SharedLearnerSpec(testers=1, noise_scouts=1, noise_sizes=(0.005, 0.03))
    assert trainer_tool.noise_scout_arguments(own, 4, 5) == ["--noise-scout", "0.005,0.03"]
    # With detour scouts as well those keep the very last cars, as they always had, and
    # the noise scouts are the cars before them: no car is both.
    both = SharedLearnerSpec(testers=2, scouts=2, noise_scouts=3)
    assert scouts(both, 10) == [5, 6, 7]
    assert not any(index >= 10 - both.scouts for index in scouts(both, 10))
    # A car that tests is never one, whatever a record asks for.
    assert scouts(SharedLearnerSpec(testers=2, noise_scouts=9), 4) == [2, 3]
    assert scouts(SharedLearnerSpec(testers=2, scouts=2, noise_scouts=9), 4) == []
    # Without the setting no car is, and no car is started any differently.
    assert scouts(SharedLearnerSpec(), 10) == [] == scouts(SharedLearnerSpec(scouts=3), 10)
    assert all(
        trainer_tool.noise_scout_arguments(SharedLearnerSpec(), index, 10) == []
        for index in range(10)
    )


def test_the_trainer_takes_noise_scouts_for_a_league_and_for_a_car(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = trainer_tool.build_parser()
    league = parser.parse_args(["train", "--run-name", "lg", "--learner-noise-scouts", "3"])
    assert league.learner_noise_scouts == 3 and league.learner_noise_sizes == "0.01,0.02,0.04"
    assert league.noise_scout == ""
    off = parser.parse_args(["train", "--run-name", "lg"])
    assert off.learner_noise_scouts == 0 and off.noise_scout == ""
    car = parser.parse_args(["train", "--run-name", "lg-m09", "--noise-scout", "0.01,0.02"])
    assert car.noise_scout == "0.01,0.02" and car.learner_noise_scouts == 0

    runs = tmp_path / "runs"
    monkeypatch.setattr(trainer_tool, "RUNS_ROOT", runs)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    base = [
        "train", "--backend", "tickgym", "--map", str(map_file), "--fresh",
        "--shared-learner", "cuda",
    ]  # fmt: skip

    def create(name: str, *more: str, cars: int = 10) -> Any:
        args = parser.parse_args([*base, "--run-name", name, "--league-members", str(cars), *more])
        return trainer_tool.create_league(runs / name, args)

    made = create("ns", "--learner-noise-scouts", "3", "--learner-noise-sizes", "0.005,0.02")
    shared = made.shared_learner
    assert shared is not None and shared.noise_scouts == 3 and shared.scouts == 0
    assert shared.noise_sizes == (0.005, 0.02) and shared.testers == 2
    # It is in the league's record, so every later start of the league has the same cars.
    assert read_league_spec(runs / "ns" / RUN_FILE) == made
    assert create("usual", "--learner-noise-scouts", "2").shared_learner.noise_sizes == (
        DEFAULT_SIZES
    )
    # Without the option nothing of it is in the record, whatever sizes were named.
    plain = create("plain", "--learner-noise-sizes", "0.3")
    assert plain.shared_learner == create("plain2").shared_learner

    def recorded(name: str) -> dict[str, Any]:
        record = json.loads((runs / name / RUN_FILE).read_text(encoding="utf-8"))
        learner: dict[str, Any] = record["league"]["shared_learner"]
        return learner

    assert not any("noise" in key for key in recorded("plain"))
    assert set(recorded("ns")) - set(recorded("plain")) == {"noise_scouts", "noise_sizes"}
    # With detour scouts as well: different cars.
    both = create("both", "--learner-scouts", "2", "--learner-noise-scouts", "2", cars=6)
    assert (both.shared_learner.scouts, both.shared_learner.noise_scouts) == (2, 2)
    assert [index for index in range(6) if both.shared_learner.noise_scout(index, 6)] == [2, 3]
    # More than there are cars for is refused, not quietly made fewer; so are sizes that
    # make no sense, and noise scouts in a league whose cars each learn for themselves.
    with pytest.raises(SystemExit, match=r"room for 2 noise scout\(s\), not 3"):
        create("bad", "--learner-scouts", "2", "--learner-noise-scouts", "3", cars=6)
    with pytest.raises(SystemExit, match=r"room for 2 noise scout\(s\), not 9"):
        create("bad", "--learner-noise-scouts", "9", cars=4)
    for sizes in ("0.01,7", "small"):
        with pytest.raises(SystemExit, match="noise size"):
            create("bad", "--learner-noise-scouts", "1", "--learner-noise-sizes", sizes)
    alone = [argument for argument in base if argument not in ("--shared-learner", "cuda")]
    asked = [*alone, "--run-name", "bad", "--league-members", "4", "--learner-noise-scouts", "1"]
    with pytest.raises(SystemExit, match="shared learner"):
        trainer_tool.create_league(runs / "bad", parser.parse_args(asked))
    assert not (runs / "bad").exists()

    # A car is one kind of scout or the other; asked for both, it does not start.
    for flags, message in (
        (["--scout", "--noise-scout", "0.01"], "not both"),
        (["--noise-scout", "0.01,x"], "noise sizes"),
    ):
        with pytest.raises(SystemExit, match=message):
            trainer_tool.command_train(parser.parse_args(["train", "--run-name", "c", *flags]))
    assert not (runs / "c").exists()


def test_a_car_started_with_the_option_is_a_noise_scout_with_its_own_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    monkeypatch.chdir(ROOT)  # as the tool does: a recipe names its reward line from there
    monkeypatch.setattr(trainer_tool, "RUNS_ROOT", runs)
    monkeypatch.setattr(trainer_tool, "install_stop_handlers", lambda stop, finished: None)
    # No simulator: the car gets as far as it would start driving, and is looked at there.
    monkeypatch.setattr(
        trainer_tool,
        "open_gym_session",
        lambda *args, **kwargs: SimpleNamespace(environment=None, close=lambda: None),
    )
    started: list[Any] = []

    def run(self: Any, environment: Any, *, stop_requested: Any) -> str:
        started.append(self)
        return "stopped"

    monkeypatch.setattr(trainer_tool.ForeverTrainer, "run", run)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    config = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-v1.toml"
    parser = trainer_tool.build_parser()

    def car(name: str, offset: int, *more: str) -> Any:
        # As its league starts it (train_forever.league_session), less the test settings.
        command = [
            "train", "--run-name", name, "--league", "lg", "--remote-learner", "--fresh",
            "--backend", "tickgym", "--map", str(map_file), "--config", str(config),
            "--member-seed-offset", str(offset), "--torch-threads", "1", *more,
        ]  # fmt: skip
        assert trainer_tool.command_train(parser.parse_args(command)) == 0
        return started[-1]

    scout = car("lg-m09", 8, "--noise-scout", "0.005,0.02")
    base_seed = load_config(config).experiment.seed
    assert scout.weight_noise is not None and scout.weight_noise.sizes == (0.005, 0.02)
    assert scout.weight_noise.seed == base_seed + 8 + 32452843 * 9
    assert scout.remote is not None and scout.detour is None and scout.start_tries is None
    # Another car of the league draws other changes.
    assert car("lg-m10", 9, "--noise-scout", "0.005,0.02").weight_noise.seed != (
        scout.weight_noise.seed
    )
    # A car without the option is as it always was.
    plain = car("lg-m03", 2)
    assert plain.weight_noise is None and plain._changed_driver is None
    assert "Noise scout" in (runs / "lg-m09" / "console.log").read_text(encoding="utf-8")
    assert "Noise scout" not in (runs / "lg-m03" / "console.log").read_text(encoding="utf-8")
