"""IQN set up the way Linesight uses it (algorithms/iqn.py): its pieces, and its place in the
league (shared learner, cars, trainer tool) next to an unchanged QR-SAC.

Ported from the code copy the method was built in; its tests of the test-queue tool
(settings_queue.py) are left out, since the download has no queue tool."""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun  # noqa: E402
import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.algorithms.iqn import (  # noqa: E402
    ActionSet,
    IQNError,
    IQNLearner,
    IQNSettings,
    exponential_schedule,
    linear_schedule,
    load_settings_file,
    network_type,
    quantile_huber_loss,
    recipe_problems,
    settings_in,
    staircase_schedule,
)
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.environment import (  # noqa: E402
    EnvironmentStep,
    MockResearchEnvironment,
    ResetResult,
)
from tmrl_speedrun.forever_league import LeagueSpec, SharedLearnerSpec  # noqa: E402
from tmrl_speedrun.forever_training import ReplayRow, _ActorDriver, _new_learner  # noqa: E402
from tmrl_speedrun.replay import ReplayBatch  # noqa: E402
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    LearnerServer,
    RemoteLearnerLink,
    SharedLearner,
    read_chunk,
)
from tmrl_speedrun.types import Action  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBS = 136
CARS_RECIPE = ROOT / "configs" / "iqn" / "cars-short.toml"
LINESIGHT = ROOT / "configs" / "iqn" / "linesight.toml"
STEPS_PER_LAP = 4


def test_this_copy_is_the_one_under_test() -> None:
    assert Path(tmrl_speedrun.__file__).resolve().is_relative_to(ROOT / "src")


def _tiny(**changes: Any) -> IQNSettings:
    """Small networks and a small replay, otherwise Linesight's settings."""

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


def _components() -> dict[str, float]:
    return dict.fromkeys(REWARD_COMPONENTS, 0.0)


def _config(path: Path = CARS_RECIPE) -> Any:
    config = load_config(path)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=dataclasses.replace(config.algorithm, device="cpu", warmup_steps=32),
    )


def _batch(observations: Any, commands: Any, rewards: Any, **fields: Any) -> ReplayBatch:
    size = len(rewards)
    return ReplayBatch(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(commands, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_observations=np.asarray(
            fields.get("next_observations", observations), dtype=np.float32
        ),
        terminated=np.asarray(fields.get("terminated", np.ones(size)), dtype=np.float32),
        truncated=np.zeros(size, dtype=np.float32),
        reward_components=np.zeros((size, len(REWARD_COMPONENTS)), dtype=np.float32),
        n_steps=np.asarray(fields.get("n_steps", np.ones(size)), dtype=np.uint8),
    )


def _rows(count: int, *, seed: int = 0, start: int = 0) -> list[ReplayRow]:
    """Rows a car driving IQN sends: every command is one of the actions."""

    rng = np.random.default_rng(seed)
    actions = ActionSet()
    rows = []
    for index in range(start, start + count):
        rows.append(
            ReplayRow(
                observation=rng.normal(size=OBS).astype(np.float32),
                action=actions.command(int(rng.integers(actions.count))),
                reward=float(index),
                next_observation=rng.normal(size=OBS).astype(np.float32),
                terminated=index % 50 == 49,
                truncated=False,
                components=_components(),
                n_steps=1 + index % 3,
            )
        )
    return rows


def _load_tool(name: str, file: str) -> Any:
    found = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[found.name] = module
    found.loader.exec_module(module)
    return module


def _wait(condition: Any, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


# --------------------------------------------------------------------------------------
# Settings and schedules
# --------------------------------------------------------------------------------------


def test_the_default_settings_are_linesights_and_the_file_says_the_same() -> None:
    settings = IQNSettings()
    # Linesight's config.py, read 2026-11-26.
    assert (settings.quantiles_learn, settings.quantiles_act, settings.embedding_dim) == (8, 32, 64)
    assert (settings.n_steps, settings.batch_size, settings.mini_race_steps) == (3, 512, 140)
    assert settings.torso_sizes == (256, 256) and settings.head_hidden == 512
    assert settings.dueling and settings.target_action == "per_quantile_max"
    assert settings.target_soft_tau == 0.02 and settings.target_every_samples == 2048
    assert settings.samples_per_row == 32.0 and settings.memory_capacity == 200_000
    assert settings.clip_grad_norm == 30.0 and settings.clip_grad_value == 1000.0
    assert settings.adam_epsilon == 1e-4 and settings.weight_decay_lr_ratio == 0.02
    # The adapted ones (IQN-NOTES.md says why).
    assert (settings.kappa, settings.tau_boltzmann) == (0.025, 0.05)
    # The shipped file is the defaults, written out.
    assert IQNSettings.from_toml(LINESIGHT) == settings
    assert IQNSettings.from_toml(LINESIGHT).fingerprint() == settings.fingerprint()
    again = IQNSettings.from_json(json.loads(json.dumps(settings.to_json())))
    assert again == settings and again.fingerprint() == settings.fingerprint()


def test_bad_settings_are_refused_with_a_reason(tmp_path: Path) -> None:
    for changes, words in (
        ({"steering_levels": 4}, "odd"),
        ({"quantiles_learn": 7}, "even"),
        ({"kappa": 0.0}, "kappa"),
        ({"target_action": "best"}, "target_action"),
        ({"n_steps": 4}, "n_steps"),
        ({"lr_schedule": ((5, 1e-3),)}, "step 0"),
        ({"epsilon_schedule": ((0, 1.0), (10, 2.0))}, "at most 1"),
        ({"memory_schedule": ((0, 10, 20),)}, "rows before learning"),
        ({"batch_size": 8}, "batch_size"),
    ):
        with pytest.raises(IQNError, match=words):
            IQNSettings(**changes)
    with pytest.raises(IQNError, match="unknown IQN setting"):
        IQNSettings.from_json({"iqn_n": 8})
    bad = tmp_path / "bad.toml"
    bad.write_text("[iqn]\nkappa = 0.1\n[other]\nkappa = 0.2\n", encoding="utf-8")
    with pytest.raises(IQNError, match="given twice"):
        IQNSettings.from_toml(bad)
    # Written another way (a whole number for a float), the same settings stay the same.
    assert IQNSettings(samples_per_row=32).fingerprint() == IQNSettings().fingerprint()


def test_schedules_follow_linesights_rules() -> None:
    settings = IQNSettings()
    # Exponential between set points, flat after the last.
    assert settings.epsilon_at(0) == 1.0 and settings.epsilon_at(50_000) == 1.0
    assert settings.epsilon_at(175_000) == pytest.approx(math.sqrt(1.0 * 0.1))
    assert settings.epsilon_at(300_000) == pytest.approx(0.1)
    assert settings.epsilon_at(10**9) == pytest.approx(0.03)
    assert settings.learning_rate_at(1_500_000) == pytest.approx(math.sqrt(1e-3 * 5e-5))
    assert exponential_schedule(((0, 2.0), (10, 8.0)), 5) == pytest.approx(4.0)
    # Gamma is linear: 0.999 until 1.5 million decisions, 1 from 2.5 million.
    assert settings.gamma_at(1_000_000) == pytest.approx(0.999)
    assert settings.gamma_at(2_000_000) == pytest.approx(0.9995)
    assert settings.gamma_at(3_000_000) == 1.0
    assert linear_schedule(((0, 0.0), (10, 1.0)), 4) == pytest.approx(0.4)
    # The memory grows in stairs.
    assert settings.memory_at(0) == (50_000, 20_000)
    assert settings.memory_at(6_000_000) == (100_000, 75_000)
    assert settings.memory_at(9_000_000) == (200_000, 150_000)
    assert staircase_schedule(((0, "a"), (5, "b")), 4) == "a"
    exploring = settings.exploration_at(400_000)
    assert exploring["frames"] == 400_000 and exploring["tau_boltzmann"] == 0.05
    assert exploring["epsilon"] < 0.1 and exploring["epsilon_boltzmann"] < 0.15


def test_a_league_recipe_must_build_the_rows_iqn_learns_from() -> None:
    settings = IQNSettings()
    assert recipe_problems(_config(), settings) == []
    plain = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    problems = recipe_problems(plain, settings)
    assert len(problems) == 1 and "5-step rows" in problems[0]
    guarded = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml")
    assert any("policy_guard" in problem for problem in recipe_problems(guarded, settings))


# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------


def test_actions_are_linesights_key_presses_and_map_back_exactly() -> None:
    actions = ActionSet()
    assert actions.count == 12
    commands = {actions.command(index) for index in range(actions.count)}
    assert len(commands) == 12
    assert {steer for steer, _gas, _brake in commands} == {-1.0, 0.0, 1.0}
    assert {(gas, brake) for _steer, gas, brake in commands} == {
        (1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0),
    }  # fmt: skip
    assert actions.command(0) == (-1.0, 1.0, 0.0) and actions.command(1) == (0.0, 1.0, 0.0)
    indices, exact = actions.index_of(actions.commands)
    assert indices.tolist() == list(range(12)) and exact.all()
    # A command off the grid (another driver's, or a detour's) goes to the nearest action
    # and is marked as not exactly it.
    near, exact = actions.index_of([[0.7, 0.9, 0.0], [-0.2, 0.0, 0.6], [1.0, 1.0, 1.0]])
    assert near.tolist() == [2, 7, 11] and exact.tolist() == [False, False, True]
    # More steering levels (the game's steering is analog), and no joint pedals.
    five = ActionSet(5, both_pedals=False)
    assert five.count == 15 and five.steering.tolist() == [-1.0, -0.5, 0.0, 0.5, 1.0]
    index, exact = five.index_of([[0.5, 1.0, 1.0]])
    assert five.command(int(index[0]))[1:] == (0.0, 1.0) and not exact[0]
    with pytest.raises(IQNError):
        ActionSet(4)
    # The learner's version on tensors says the same.
    learner = IQNLearner(8, _tiny(steering_levels=5))
    rows = np.vstack((learner.actions.commands, [[0.3, 0.0, 0.0], [0.0, 0.6, 0.0]]))
    on_card, exact_on_card = learner.action_indices(torch.as_tensor(rows, dtype=torch.float32))
    expected, expected_exact = learner.actions.index_of(rows)
    assert on_card.tolist() == expected.tolist()
    assert exact_on_card.tolist() == expected_exact.tolist()


# --------------------------------------------------------------------------------------
# Network, loss and targets
# --------------------------------------------------------------------------------------


def test_the_network_has_linesights_shape() -> None:
    settings = _tiny()
    network = network_type()(6, settings)
    observations = torch.randn(5, 6)
    clock = torch.tensor([0, 10, 70, 139, 5])
    q, taus = network(observations, clock, 8)
    assert q.shape == (40, 12) and taus.shape == (40, 1)
    # Quantile-major rows; the fractions come in mirrored pairs, one in each bin.
    pairs = taus.view(8, 5)
    assert torch.allclose(pairs[:4] + pairs[4:], torch.ones(4, 5))
    for k in range(4):
        assert bool(((pairs[k] >= k / 8) & (pairs[k] < (k + 1) / 8)).all())
    # Dueling: the mean over actions is the value head.
    features = network.torso(
        torch.cat(((clock.float().view(5, 1) - 70) / 70, observations), dim=1)
    ).repeat(8, 1) * network.quantile_embedding(torch.cos(taus * network.frequencies))
    assert torch.allclose(q.mean(dim=1, keepdim=True), network.value(features), atol=1e-5)
    # Fixed fractions give the same values every time; the greedy command is an action.
    first = network.mean_q(observations, fixed=True)
    assert torch.equal(first, network.mean_q(observations, fixed=True))
    commands, nothing = network.sample(observations, deterministic=True)
    assert nothing is None and commands.shape == (5, 3)
    assert torch.equal(commands, network.commands[first.argmax(dim=1)])
    # Only weights are saved; the action table is rebuilt from the settings.
    assert not any("commands" in key or "frequencies" in key for key in network.state_dict())


def test_the_quantile_huber_loss_is_linesights() -> None:
    generator = torch.Generator().manual_seed(3)
    targets = torch.randn(3, 5, generator=generator)
    outputs = torch.randn(3, 4, generator=generator)
    taus = torch.rand(3, 4, generator=generator)
    kappa = 0.3
    loss = quantile_huber_loss(targets, outputs, taus, kappa)
    assert loss.shape == (3,)
    for row in range(3):
        total = 0.0
        for j in range(4):
            part = 0.0
            for i in range(5):
                error = float(targets[row, i] - outputs[row, j])
                size = abs(error)
                huber = 0.5 / kappa * error**2 if size < kappa else size - 0.5 * kappa
                weight = 1 - float(taus[row, j]) if error < 0 else float(taus[row, j])
                part += weight * huber
            total += part / 5  # averaged over the targets, summed over the outputs
        assert float(loss[row]) == pytest.approx(total, rel=1e-5)
    # Exact predictions cost nothing; a high fraction is punished more for being low.
    same = torch.full((1, 4), 2.0)
    assert float(quantile_huber_loss(same, same, torch.rand(1, 4), kappa)) == 0.0
    high = torch.tensor([[0.9]])
    low_guess = quantile_huber_loss(torch.tensor([[1.0]]), torch.tensor([[0.0]]), high, kappa)
    high_guess = quantile_huber_loss(torch.tensor([[0.0]]), torch.tensor([[1.0]]), high, kappa)
    assert float(low_guess) > float(high_guess)


def _fixed_target(values: Any) -> Any:
    """A stand-in network whose quantile samples are ``values`` (quantiles, rows, actions)."""

    table = torch.as_tensor(values, dtype=torch.float32)

    def network(observations: Any, clock: Any, count: int, generator: Any = None) -> Any:
        assert count == table.shape[0] and observations.shape[0] == table.shape[1]
        taus = torch.linspace(0.1, 0.9, count).repeat_interleave(table.shape[1]).unsqueeze(1)
        return table.reshape(-1, table.shape[2]), taus

    return network


def test_targets_follow_the_chosen_rule_and_stop_at_an_end() -> None:
    learner = IQNLearner(4, _tiny(quantiles_learn=2))
    # Action 0 has samples (5, -3), mean 1; action 1 has (0, 3), mean 1.5; the rest less.
    values = np.full((2, 2, 12), -10.0)
    values[:, :, 0] = [[5.0], [-3.0]]
    values[:, :, 1] = [[0.0], [3.0]]
    learner.target_critic = _fixed_target(values)
    next_observations = torch.zeros(2, 4)
    clock = torch.zeros(2, dtype=torch.long)
    rewards = torch.tensor([1.0, 1.0])
    discount = torch.tensor([0.5, 0.0])  # the second row ended
    targets, taus = learner.targets(next_observations, clock, rewards, discount)
    # Linesight without double DQN: each sample's own best action (5 and 3).
    assert targets.tolist() == [[3.5, 2.5], [1.0, 1.0]] and taus.shape == (2, 2)
    learner.settings = dataclasses.replace(learner.settings, target_action="mean_greedy")
    targets, _taus = learner.targets(next_observations, clock, rewards, discount)
    assert targets.tolist() == [[1.0, 2.5], [1.0, 1.0]]  # action 1, best by the mean
    # Double DQN: the online network chooses (here action 0), the target values it.
    chooser = np.full((2, 2, 12), -10.0)
    chooser[:, :, 0] = 9.0
    learner.actor = _fixed_target(chooser)
    learner.settings = dataclasses.replace(learner.settings, target_action="double")
    targets, _taus = learner.targets(next_observations, clock, rewards, discount)
    assert targets.tolist() == [[3.5, -0.5], [1.0, 1.0]]


def test_the_mini_race_cuts_rows_at_its_end() -> None:
    learner = IQNLearner(4, _tiny())
    clock = learner.mini_race_clock(200_000)
    assert int(clock.min()) == 0 and int(clock.max()) == 139
    counts = torch.bincount(clock, minlength=140).float() / 200_000
    # Linesight's fold of a draw from -35 to 144: a clock near 0 (a long horizon ahead) is
    # drawn twice as often as a late one, and 0 itself takes in the draws from -5 to 5.
    assert float(counts[10:30].mean()) == pytest.approx(2 / 180, rel=0.1)
    assert float(counts[60:130].mean()) == pytest.approx(1 / 180, rel=0.1)
    assert float(counts[0]) == pytest.approx(11 / 180, rel=0.1)
    steps = torch.tensor([3, 3, 3, 2, 1])
    terminated = torch.tensor([False, False, True, False, False])
    clock = torch.tensor([0, 137, 10, 138, 139])
    next_clock, cut, discount = learner.discounts(clock, steps, terminated, 0.9)
    assert next_clock.tolist() == [3, 140, 13, 140, 140]
    assert cut.tolist() == [False, True, False, True, True]
    assert discount.tolist() == pytest.approx([0.9**3, 0.0, 0.0, 0.0, 0.0])
    assert learner.discounts(torch.tensor([5]), torch.tensor([2]), torch.tensor([False]), 1.0)[
        2
    ].tolist() == [1.0]


def test_iqn_learns_a_two_action_problem_on_the_cpu() -> None:
    learner = IQNLearner(
        4,
        _tiny(lr_schedule=((0, 3e-3),), weight_decay_lr_ratio=0.0, batch_size=64),
        seed=1,
    )
    rng = np.random.default_rng(0)
    left, right = 0, 2  # gas with full left, gas with full right
    for _ in range(300):
        observations = rng.normal(size=(64, 4))
        chosen = rng.choice([left, right], size=64)
        good = (observations[:, 0] > 0) == (chosen == right)
        metrics = learner.update(
            _batch(observations, learner.actions.commands[chosen], good.astype(np.float32))
        )
    assert math.isfinite(metrics.critic_loss) and metrics.off_grid_share == 0.0
    test = torch.as_tensor(rng.normal(size=(400, 4)), dtype=torch.float32)
    with torch.no_grad():
        q = learner.actor.mean_q(test, fixed=True)
    prefers_right = (q[:, right] > q[:, left]).numpy()
    assert (prefers_right == (test[:, 0] > 0).numpy()).mean() > 0.9
    # The values themselves: about 1 for the paying action, 0 for the other.
    clear = test[:, 0].abs() > 0.5
    paying = torch.where(test[:, 0] > 0, q[:, right], q[:, left])[clear]
    other = torch.where(test[:, 0] > 0, q[:, left], q[:, right])[clear]
    assert float(paying.mean()) == pytest.approx(1.0, abs=0.2)
    assert float(other.mean()) == pytest.approx(0.0, abs=0.2)
    assert learner.updates == 300 and learner.samples_used == 300 * 64


def test_the_target_network_trails_the_online_one() -> None:
    learner = IQNLearner(4, _tiny(target_every_samples=64, target_soft_tau=0.5, batch_size=32))
    before = [parameter.clone() for parameter in learner.target_critic.parameters()]
    rng = np.random.default_rng(1)
    batch = _batch(
        rng.normal(size=(32, 4)), learner.actions.commands[np.zeros(32, int)], np.ones(32)
    )
    learner.update(batch)  # 32 rows learned: not yet
    assert all(
        torch.equal(old, new)
        for old, new in zip(before, learner.target_critic.parameters(), strict=True)
    )
    learner.update(batch)  # 64: halfway towards the online network
    for old, target, online in zip(
        before, learner.target_critic.parameters(), learner.actor.parameters(), strict=True
    ):
        assert torch.allclose(target, 0.5 * old + 0.5 * online, atol=1e-6)
    assert learner.next_target_update == 128


def test_a_batch_larger_than_the_target_interval_moves_the_target_for_every_interval() -> None:
    # A batch of 32 every 8 samples crosses four intervals per update: four soft steps of
    # 0.5 leave the target 1/16 of the way from where it was, not a half.
    learner = IQNLearner(4, _tiny(target_every_samples=8, target_soft_tau=0.5, batch_size=32))
    before = [parameter.clone() for parameter in learner.target_critic.parameters()]
    rng = np.random.default_rng(1)
    batch = _batch(
        rng.normal(size=(32, 4)), learner.actions.commands[np.zeros(32, int)], np.ones(32)
    )
    learner.update(batch)
    for old, target, online in zip(
        before, learner.target_critic.parameters(), learner.actor.parameters(), strict=True
    ):
        assert torch.allclose(target, old / 16 + online * 15 / 16, atol=1e-6)
    assert learner.next_target_update == 40  # the next interval after the 32 used


# --------------------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------------------


def test_the_driver_is_greedy_in_tests_and_explores_by_linesights_rule() -> None:
    learner = IQNLearner(6, _tiny(), seed=4)
    observation = np.linspace(-1, 1, 6).astype(np.float32)
    greedy = learner.act(observation, deterministic=True)
    assert learner.last_greedy
    # Test laps repeat exactly, and the test driver (_ActorDriver) drives the same.
    for _ in range(5):
        assert learner.act(observation, deterministic=True).tolist() == greedy.tolist()
    assert _ActorDriver(learner.actor).act(observation) == Action(*greedy.tolist())
    # Before any driver arrives the schedule's start: every action random.
    assert learner.epsilon == 1.0
    picks = {tuple(learner.act(observation).tolist()) for _ in range(300)}
    assert len(picks) == 12
    # No randomness asked for: the training race drives greedily too (the quantile
    # fractions are still drawn at random, as Linesight's are).
    learner.set_exploration({"epsilon": 0.0, "epsilon_boltzmann": 0.0, "frames": 5})
    assert learner.frames == 5 and float(learner.log_alpha) == pytest.approx(math.log(1e-6))
    flags = []
    for _ in range(50):
        learner.act(observation)
        flags.append(learner.last_greedy)
    assert all(flags)
    # Noise on the action values only: the best action mostly, others sometimes.
    learner.set_exploration({"epsilon": 0.0, "epsilon_boltzmann": 1.0, "tau_boltzmann": 10.0})
    flags = []
    for _ in range(200):
        learner.act(observation)
        flags.append(learner.last_greedy)
    assert 0 < sum(flags) < 200
    learner.set_exploration({"epsilon": 0.25, "epsilon_boltzmann": "much"})  # bad values kept out
    assert (
        learner.exploration["epsilon"] == 0.25 and learner.exploration["epsilon_boltzmann"] == 1.0
    )
    assert float(learner.alpha) == pytest.approx(0.25)
    with pytest.raises(IQNError, match="dimension"):
        learner.act(np.zeros(5, dtype=np.float32))


# --------------------------------------------------------------------------------------
# Saving and loading
# --------------------------------------------------------------------------------------


def test_a_learner_saves_and_loads_everything(tmp_path: Path) -> None:
    settings = _tiny(batch_size=32)
    learner = IQNLearner(5, settings, seed=2)
    rng = np.random.default_rng(2)
    for _ in range(4):
        learner.update(
            _batch(
                rng.normal(size=(32, 5)),
                learner.actions.commands[rng.integers(12, size=32)],
                rng.normal(size=32),
                terminated=np.zeros(32),
                n_steps=np.full(32, 3),
            )
        )
    learner.note_rows(1234)
    path = tmp_path / "state.pt"
    torch.save(learner.state_dict(), path)
    state = torch.load(path, weights_only=False)
    assert settings_in(state) == settings and settings_in({"learner": state}) == settings
    again = IQNLearner(5, settings, seed=2)
    again.load_state_dict(state)
    assert (again.updates, again.frames, again.samples_used) == (4, 1234, 128)
    observation = torch.as_tensor(rng.normal(size=(3, 5)), dtype=torch.float32)
    assert torch.equal(
        again.actor.mean_q(observation, fixed=True), learner.actor.mean_q(observation, fixed=True)
    )
    for ours, theirs in zip(
        again.target_critic.parameters(), learner.target_critic.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    assert again.optimizer.state_dict()["state"][0]["step"] == 4
    # Other settings: refused for a full load; the weights still go in.
    other = IQNLearner(5, dataclasses.replace(settings, kappa=0.5), seed=2)
    with pytest.raises(IQNError, match="other IQN settings"):
        other.load_state_dict(state)
    other.load_weights({**state, "rows": 9})
    assert other.frames == 1234 and other.carry_optimizer(state)
    assert other.optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    # A champion from a car: its target network is not a trained one, so it starts as a
    # copy of the driver.
    champion = {key: value for key, value in state.items() if key != "target_critic"}
    fresh = IQNLearner(5, settings, seed=7)
    fresh.load_weights(champion)
    for ours, theirs in zip(
        fresh.target_critic.parameters(), learner.actor.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    # ... and its learning counts as caught up with the decisions driven (1,234 here, of
    # which the first 64 come before learning starts), so only new rows earn updates.
    budgeted = IQNLearner(5, dataclasses.replace(settings, samples_per_row=4.0), seed=7)
    budgeted.load_weights(champion)
    assert budgeted.frames == 1234 and budgeted.samples_used == 4 * (1234 - 64)
    assert budgeted.may_update(400)  # at the budget, one more batch (as Linesight's <=)
    budgeted.samples_used += 32
    assert not budgeted.may_update(400) and not budgeted.may_update(10)
    budgeted.note_rows(10)
    assert budgeted.may_update(400)
    # A QR-SAC driver is refused by name.
    qrsac = _new_learner(_config(), 5)
    with pytest.raises(IQNError, match="not an IQN one"):
        fresh.load_weights(qrsac.state_dict())
    assert settings_in(qrsac.state_dict()) is None and settings_in("nothing") is None
    with pytest.raises(IQNError, match="policy guard"):
        fresh.configure_reference_policy({})
    with pytest.raises(IQNError, match="QR-SAC only"):
        fresh.critic_only_update(None)


# --------------------------------------------------------------------------------------
# The shared learner
# --------------------------------------------------------------------------------------


def _shared(tmp_path: Path, settings: IQNSettings, **options: Any) -> SharedLearner:
    return SharedLearner(
        _config(),
        OBS,
        tmp_path,
        batch_size=4096,
        capacity=3_000_000,
        method="iqn",
        iqn_settings=settings,
        **options,
    )


def test_the_shared_learner_learns_iqn_and_hands_its_driver_to_the_cars(tmp_path: Path) -> None:
    settings = _tiny(samples_per_row=4.0, publish_every_updates=3)
    lines: list[str] = []
    learner = _shared(tmp_path, settings, log=lines.append)
    # IQN's own batch, a ring as large as its largest memory, learning from its own start.
    assert (learner.batch_size, learner.replay.capacity, learner.warmup_rows) == (32, 400, 64)
    assert isinstance(learner.learner, IQNLearner) and learner.publish_every == 3
    server = learner.serve()
    car_link = RemoteLearnerLink(tmp_path, "lg-m01")
    car_link.send(_rows(100))
    assert car_link.flush() and _wait(lambda: len(server._chunks) == 1)
    assert learner.ingest() == 100 and learner.learner.frames == 100
    # Linesight's budget: 4 samples per row from the 64th row on, so 4 x 36 = 144 samples:
    # updates at 0, 32, 64, 96 and 128 samples used, then it waits for more rows.
    done = 0
    while (count := learner.train(0.05)) > 0:
        done += count
    assert done == learner.updates == 5 and learner.learner.samples_used == 160
    assert learner.version == 1
    assert learner.train(0.05) == 0
    learner.publish()
    car = IQNLearner(OBS, settings, seed=9)
    assert car_link.sync(car) and car_link.version == learner.version
    for ours, theirs in zip(
        car.actor.parameters(), learner.learner.actor.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    assert car.exploration == learner.learner.exploration and car.frames == 100
    assert car_link.metrics is not None and {"q_mean", "critic_loss"} <= set(car_link.metrics)
    learner.write_status(running=True)
    status = shared_learner.read_learner_status(tmp_path)
    assert status is not None and status["method"] == "iqn" and status["updates"] == 5
    assert status["epsilon"] == 1.0 and status["memory_rows"] == 400
    assert "IQN" in learner.describe() and "epsilon 1" in learner.describe()
    # The saved weights say what they are, for the tools that rebuild drivers.
    weights = learner.weights()
    assert weights["method"] == "iqn" and settings_in(weights) == settings
    car_link.close()
    server.close()


def test_iqn_draws_only_the_newest_rows_its_memory_holds(tmp_path: Path) -> None:
    from tmrl_speedrun.shared_learner import RowSpool, add_chunk

    settings = _tiny(memory_schedule=((0, 50, 40), (1_000, 120, 60)))
    learner = _shared(tmp_path, settings)
    assert learner.replay.capacity == 120

    def put(rows: list[ReplayRow]) -> None:
        spool = RowSpool()
        spool.add(rows)
        packed = spool.take()
        assert packed is not None
        added = add_chunk(learner.replay, read_chunk(packed))
        learner.rows += added
        learner.learner.note_rows(added)

    put(_rows(100))
    rewards = learner.replay.rewards[learner.newest_slots(2_000)]
    assert rewards.min() >= 50 and rewards.max() == 99  # the newest 50 of 100
    for start in range(100, 1_100, 100):  # past 1,000 decisions: the newest 120, round the ring
        put(_rows(100, start=start))
    assert learner.learner.frames == 1_100
    rewards = learner.replay.rewards[learner.newest_slots(4_000)]
    assert rewards.min() >= 980 and rewards.max() == 1_099
    assert len(set(rewards.tolist())) == 120


def test_a_shared_iqn_learner_restarts_where_it_stopped(tmp_path: Path) -> None:
    from tmrl_speedrun.shared_learner import RowSpool, add_chunk

    settings = _tiny()
    first = _shared(tmp_path, settings, average_decay=0.9)
    spool = RowSpool()
    spool.add(_rows(300))
    packed = spool.take()
    assert packed is not None
    added = add_chunk(first.replay, read_chunk(packed))
    first.rows += added
    first.learner.note_rows(added)
    while first.updates < 4:
        first.train(0.01)
    cache = tmp_path / "cache"
    first.save(cache)
    saved = torch.load(tmp_path / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    assert saved["method"] == "iqn" and saved["full"]["method"] == "iqn"
    # The learner tool reads its saved state with the loader that runs no code: an IQN
    # learner's state is plain data too.
    from tmrl_speedrun.safe_load import load_state

    assert settings_in(load_state(tmp_path / shared_learner.LEARNER_STATE_FILE)) == settings
    again = _shared(tmp_path, settings, average_decay=0.9)
    exact, kept = again.restore(saved, cache)
    assert exact and kept == 300 and again.updates == first.updates
    assert again.learner.frames == 300 and again.learner.samples_used == first.learner.samples_used
    for ours, theirs in zip(
        again.average_actor.parameters(), first.average_actor.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    # Other IQN settings: the weights and the optimiser's averages are kept.
    changed = _shared(tmp_path / "c", dataclasses.replace(settings, kappa=0.1))
    assert changed.restore(saved, cache) == (False, 300)
    assert changed.optimizers_carried and changed.updates == first.updates
    # A QR-SAC learner's saved state is refused with a clear message.
    plain = SharedLearner(_config(), OBS, tmp_path / "q", batch_size=64, capacity=500)
    (tmp_path / "q").mkdir()
    plain.save()
    qrsac = torch.load(tmp_path / "q" / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    with pytest.raises(IQNError, match="not an IQN one"):
        _shared(tmp_path / "x", settings).restore(qrsac)


def test_the_learner_tool_restarts_an_iqn_learner_that_can_learn_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restarted learner waits for its kept rows and 200,000 more; an IQN ring holds 400
    here (200,000 with Linesight's settings), so it must wait for a full ring at most."""

    from tmrl_speedrun.shared_learner import RowSpool, add_chunk

    settings = _tiny()
    root = tmp_path / "lg"
    settings_file = tmp_path / "iqn-settings.json"
    settings_file.write_text(json.dumps(settings.to_json()), encoding="utf-8")
    first = _shared(root, settings)
    spool = RowSpool()
    spool.add(_rows(300))
    packed = spool.take()
    assert packed is not None
    first.rows += add_chunk(first.replay, read_chunk(packed))
    root.mkdir()
    first.save(root / "learner-replay")  # where the tool keeps it outside WSL
    tool = _load_tool("shared_learner_tool_restart", "shared_learner.py")

    class StopAtOnce:
        reason = "test"

        def __init__(self, _root: Path) -> None:
            pass

        def __call__(self) -> bool:
            return True

    monkeypatch.setattr(tool, "StopWatch", StopAtOnce)
    built: list[SharedLearner] = []
    original = shared_learner.SharedLearner.__init__

    def keep(self: SharedLearner, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(shared_learner.SharedLearner, "__init__", keep)
    command = [
        "--run", str(root), "--config", "configs/iqn/cars-short.toml", "--device", "cpu",
        "--method", "iqn", "--iqn-settings", str(settings_file),
    ]  # fmt: skip
    assert tool.main(command) == 0
    learner = built[-1]
    assert learner.replay.size == 300 and learner.warmup_rows == learner.replay.capacity == 400
    console = (root / shared_learner.LEARNER_LOG_FILE).read_text(encoding="utf-8")
    assert "learning resumes at 400 rows" in console and "Method: IQN" in console


def test_qrsac_only_options_are_refused_for_an_iqn_learner(tmp_path: Path) -> None:
    settings = _tiny()
    for options, words in (
        ({"explore_until_champion": True}, "random until a champion"),
        ({"critic_warmup_updates": 10}, "critic warm-up"),
        ({"network": "simba-v1"}, "plain layers"),
    ):
        with pytest.raises(ValueError, match=words):
            _shared(tmp_path, settings, **options)
    with pytest.raises(ValueError, match="needs its IQN settings"):
        SharedLearner(_config(), OBS, tmp_path, method="iqn")
    with pytest.raises(ValueError, match="learning method"):
        SharedLearner(_config(), OBS, tmp_path, method="dqn")


def test_a_qrsac_shared_learner_is_as_it_was(tmp_path: Path) -> None:
    learner = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    assert learner.method == "qrsac" and learner.iqn is None
    assert learner.batch_size == 64 and learner.replay.capacity == 500
    assert "method" not in learner.weights() and "iqn_settings" not in learner.weights()
    server = learner.serve()
    try:
        learner.publish()
        payload = torch.load(io.BytesIO(server._actor[1]), weights_only=False)
        assert set(payload) == {"version", "actor", "log_alpha", "updates", "metrics"}
    finally:
        server.close()
    assert "method" not in learner.status(running=True)
    assert "alpha" in learner.describe()


# --------------------------------------------------------------------------------------
# The car
# --------------------------------------------------------------------------------------


class _Game:
    """A short in-memory race with the IQN recipe's number of inputs."""

    def __init__(self, project_config: Any) -> None:
        initial = MockResearchEnvironment(project_config).reset()
        self.projection = initial.projection
        self.frame = dataclasses.replace(
            initial.frame, sequence=10, session_id=77, map_uid_fingerprint=101,
            race_time_ms=10, start_time_ms=1_000, spawn_status=2, race_state=1,
            finished=False, end_time_ms=0,
        )  # fmt: skip
        self.lap = 0
        self.lap_steps = 0
        self.requested: list[tuple[float, float, float]] = []
        self.rng = np.random.default_rng(5)

    @property
    def observation_dim(self) -> int:
        return OBS

    def start(self) -> None:
        pass

    def neutral(self) -> None:
        pass

    def reset(
        self, *, perform_restart: bool, timeout_s: float, restart_intent: str | None = None
    ) -> ResetResult:
        if perform_restart:
            self.lap += 1
        self.lap_steps = 0
        self.frame = dataclasses.replace(
            self.frame, sequence=self.frame.sequence + 10, race_time_ms=10, finished=False,
            start_time_ms=1_000 + 100_000 * self.lap,
        )  # fmt: skip
        return ResetResult(self._observation(), self.frame, self.projection)

    def _observation(self) -> np.ndarray:
        return self.rng.normal(size=OBS).astype(np.float32)

    def step(self, requested: Action) -> EnvironmentStep:
        self.requested.append(requested.as_tuple())
        self.lap_steps += 1
        terminal = self.lap_steps == STEPS_PER_LAP
        self.frame = dataclasses.replace(
            self.frame, sequence=self.frame.sequence + 1, finished=terminal,
            race_time_ms=55_000 if terminal else 10 + 50 * self.lap_steps,
        )  # fmt: skip
        return EnvironmentStep(
            observation=self._observation(), reward=0.1, terminated=terminal, truncated=False,
            executed_action=requested, frame=self.frame, projection=self.projection,
            reward_components=_components(), reason="finish" if terminal else None,
            info={"needs_reset": False},
        )  # fmt: skip


def _iqn_car(tmp_path: Path, settings: IQNSettings, name: str = "car") -> Any:
    return forever.ForeverTrainer.open(
        _config(),
        forever.ForeverSettings(
            run_root=tmp_path / name, eval_every_episodes=2, eval_laps_per_side=1,
            critic_warmup_updates=0, save_every_episodes=1, rollback_enabled=False,
        ),
        source_path=None, expected_source_sha256=None, fresh=True, iqn=settings,
        log=lambda _line: None,
    )  # fmt: skip


def _driver_payload(settings: IQNSettings, epsilon: float, version: int = 1) -> tuple[Any, bytes]:
    shared = IQNLearner(OBS, settings, seed=11)
    with torch.no_grad():
        for parameter in shared.actor.parameters():
            parameter.add_(0.01)
    packed = io.BytesIO()
    torch.save(
        {
            "version": version, "actor": shared.actor.state_dict(),
            "log_alpha": math.log(max(epsilon, 1e-6)), "updates": 40,
            "metrics": {"q_mean": 1.5, "critic_loss": 0.2}, "method": "iqn",
            "explore": {"epsilon": epsilon, "epsilon_boltzmann": 0.0, "tau_boltzmann": 0.05,
                        "frames": 777},
        },
        packed,
    )  # fmt: skip
    return shared, packed.getvalue()


def test_a_car_drives_the_learners_iqn_driver_and_sends_rows_on_the_grid(
    tmp_path: Path, project_config: Any
) -> None:
    settings = IQNSettings(refresh_every_decisions=2)
    trainer = _iqn_car(tmp_path, settings)
    assert isinstance(trainer.learner, IQNLearner) and trainer.learner.observation_dim == OBS
    shared, packed = _driver_payload(settings, epsilon=0.0)
    server = LearnerServer()
    syncs: list[int] = []
    try:
        server.set_actor(1, packed)
        trainer.remote = RemoteLearnerLink(
            tmp_path / "league", "lg-m01", address=(server.host, server.port)
        )
        sync = trainer.remote.sync
        trainer.remote.sync = lambda learner: (syncs.append(1), sync(learner))[1]  # type: ignore[method-assign]
        game = _Game(project_config)
        trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 1)
        assert trainer.counters.training_episodes == 2 and trainer.counters.eval_blocks == 1
        # It drives the learner's driver, explores as the learner says, and shows epsilon.
        for ours, theirs in zip(
            trainer.learner.actor.parameters(), shared.actor.parameters(), strict=True
        ):
            assert torch.equal(ours, theirs)
        assert trainer.learner.frames == 777 and trainer.learner.epsilon == 0.0
        # Each training race: one take at its start and one after 2 of its 4 decisions.
        assert len(syncs) >= 4
        deadline = time.monotonic() + 5.0
        while len(server._chunks) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        chunks = [read_chunk(chunk) for chunk, _finished in server.take_chunks()]
        actions = np.concatenate([chunk["actions"] for chunk in chunks])
        _indices, exact = ActionSet().index_of(actions)
        assert exact.all()  # every command is one of the actions, so it maps back exactly
        # Greedy driving: whole 3-step rows, as the recipe asks.
        assert chunks[0]["n_steps"].tolist() == [3, 3, 2, 1]
        # The test laps drove the greedy driver; the champion is marked as IQN.
        assert all(action in {tuple(c) for c in ActionSet().commands} for action in game.requested)
        assert trainer.champion_state["method"] == "iqn"
        saved = torch.load(tmp_path / "car" / forever.CHAMPION_ACTOR_FILE, weights_only=False)
        assert saved["method"] == "iqn" and settings_in(saved) == settings
        assert trainer.status(running=False)["entropy_alpha"] == pytest.approx(1e-6, rel=1e-3)
    finally:
        server.close()
    # Started again, it is the same IQN car; a QR-SAC start of it is refused.
    again = _iqn_car(tmp_path, settings)
    assert again.learner.frames == trainer.learner.frames
    with pytest.raises(forever.ForeverTrainingError, match="learns by iqn"):
        forever.ForeverTrainer.open(
            _config(), forever.ForeverSettings(run_root=tmp_path / "car"), source_path=None,
            expected_source_sha256=None, log=lambda _line: None,
        )  # fmt: skip


def test_an_exploring_car_cuts_its_rows_before_a_random_action(
    tmp_path: Path, project_config: Any
) -> None:
    settings = IQNSettings(refresh_every_decisions=0)
    trainer = _iqn_car(tmp_path, settings, "explorer")
    _shared, packed = _driver_payload(settings, epsilon=1.0)
    server = LearnerServer()
    try:
        server.set_actor(1, packed)
        trainer.remote = RemoteLearnerLink(
            tmp_path / "league", "lg-m02", address=(server.host, server.port)
        )
        trainer.run(
            _Game(project_config), stop_requested=lambda: trainer.counters.training_episodes >= 2
        )
        deadline = time.monotonic() + 5.0
        while len(server._chunks) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        steps = np.concatenate([read_chunk(c)["n_steps"] for c, _f in server.take_chunks()])
        # Nearly every action is a random one, so nearly every row stops after its first
        # step (an action that happens to be the greedy one does not cut).
        assert len(steps) == 2 * STEPS_PER_LAP and steps.mean() < 2.0
    finally:
        server.close()


def test_the_nstep_window_cuts_only_when_asked() -> None:
    def step(index: int, greedy: bool, terminal: bool = False) -> Any:
        return forever._Step(
            observation=np.full(2, index, dtype=np.float32), action=(0.0, 1.0, 0.0),
            reward=1.0, next_observation=np.full(2, index + 1, dtype=np.float32),
            terminated=terminal, truncated=False, components=_components(), greedy=greedy,
        )  # fmt: skip

    flags = [True, False, True, True, False]
    for cut, expected in ((True, [1, 3, 2, 1, 1]), (False, [3, 3, 3, 2, 1])):
        window = forever.NStepWindow(
            n_step=3, gamma=0.5, component_names=REWARD_COMPONENTS, cut_at_exploration=cut
        )
        rows = []
        for index, greedy in enumerate(flags):
            rows += window.append(step(index, greedy, terminal=index == len(flags) - 1))
        assert [row.n_steps for row in rows] == expected
        # A cut row's next observation is the one before the random action.
        assert rows[0].next_observation.tolist() == ([1.0, 1.0] if cut else [3.0, 3.0])


def test_iqn_cars_refuse_what_iqn_cannot_do(tmp_path: Path) -> None:
    settings = IQNSettings()
    plain = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    plain = dataclasses.replace(
        plain,
        progress=dataclasses.replace(
            plain.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
    )
    with pytest.raises(forever.ForeverTrainingError, match="5-step rows"):
        forever.ForeverTrainer.open(
            plain, forever.ForeverSettings(run_root=tmp_path / "p"), source_path=None,
            expected_source_sha256=None, fresh=True, iqn=settings,
        )  # fmt: skip
    with pytest.raises(forever.ForeverTrainingError, match="starts fresh"):
        forever.ForeverTrainer.open(
            _config(), forever.ForeverSettings(run_root=tmp_path / "s"),
            source_path=tmp_path / "x.pt", expected_source_sha256=None, iqn=settings,
        )  # fmt: skip
    with pytest.raises(forever.ForeverTrainingError, match="plain layers"):
        _new_learner(_config(), OBS, "simba-v1", settings)
    tool = _load_tool("train_forever_iqn_car", "train_forever.py")
    path = tmp_path / "iqn-settings.json"
    path.write_text(json.dumps(settings.to_json()), encoding="utf-8")
    base = ["train", "--run-name", "car", "--iqn-settings", str(path)]
    for extra, words in (
        ([], "shared learner"),
        (["--remote-learner", "--scout"], "detours"),
        (["--remote-learner", "--start-tries", "0.2"], "random starts"),
    ):
        args = tool.build_parser().parse_args(base + extra)
        with pytest.raises(SystemExit, match=words):
            tool.car_iqn_settings(args)
    args = tool.build_parser().parse_args([*base, "--remote-learner"])
    assert tool.car_iqn_settings(args) == settings
    assert tool.car_iqn_settings(tool.build_parser().parse_args(["train"])) is None


# --------------------------------------------------------------------------------------
# The trainer tool and the tools that read drivers
# --------------------------------------------------------------------------------------


def _league_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> Any:
    tool = _load_tool(name, "train_forever.py")
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    return tool


def _league_args(tool: Any, tmp_path: Path, run: str, *extra: str) -> Any:
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    return tool.build_parser().parse_args(
        [
            "train", "--run-name", run, "--league-members", "4", "--backend", "tickgym",
            "--map", str(map_file), "--fresh", "--shared-learner", "cuda", *extra,
        ]
    )  # fmt: skip


def test_the_trainer_creates_and_starts_an_iqn_league(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_iqn_league")
    runs = tmp_path / "runs"
    args = _league_args(
        tool, tmp_path, "iqn", "--learner-method", "iqn", "--learner-lean",
        "--league-config", str(CARS_RECIPE), "--learner-average", "0.995",
    )  # fmt: skip
    league = tool.create_league(runs / "iqn", args)
    shared = league.shared_learner
    assert shared is not None and shared.method == "iqn"
    assert shared.iqn_config == "configs/iqn/linesight.toml"
    # IQN's batch, and no QR-SAC exploring until a champion (IQN has its own schedule).
    assert shared.batch_size == 512 and not shared.explore_until_champion
    assert {member.config for member in league.members} == {"configs/iqn/cars-short.toml"}
    frozen = load_settings_file(runs / "iqn" / "iqn-settings.json")
    assert frozen == IQNSettings.from_toml(LINESIGHT)
    record = json.loads((runs / "iqn" / "run.json").read_text(encoding="utf-8"))
    assert record["league"]["shared_learner"]["method"] == "iqn"
    assert tool.read_league_spec(runs / "iqn" / "run.json") == league
    command = tool.shared_learner_command(runs / "iqn", league, None, None)
    assert command[command.index("--method") + 1] == "iqn"
    settings_at = command[command.index("--iqn-settings") + 1]
    if tool.THIS_PC.gpu_learner == tool.LEARNER_WSL:
        # A PC whose card PyTorch reaches from WSL: the learner reads the file from there.
        assert settings_at.startswith("/mnt/")
        assert settings_at.endswith("/runs/iqn/iqn-settings.json")
    else:
        assert settings_at == str(runs / "iqn" / "iqn-settings.json")
    assert command[command.index("--batch") + 1] == "512" and "--explore" not in command
    assert "--lean-update" in command  # accepted; the learner says it does nothing for IQN
    # The learner tool takes these options.
    learner_tool = _load_tool("shared_learner_tool_iqn", "shared_learner.py")
    without_settings = [
        "--run", str(tmp_path / "x"), "--config", "configs/iqn/cars-short.toml",
        "--method", "iqn", "--device", "cpu",
    ]  # fmt: skip
    assert learner_tool.main(without_settings) == 2
    # A second stage continues the first IQN league's learner; a QR-SAC league may not.
    (runs / "iqn" / shared_learner.LEARNER_STATE_FILE).write_bytes(b"learner")
    nxt = _league_args(
        tool, tmp_path, "iqn-b", "--learner-method", "iqn", "--league-config", str(CARS_RECIPE)
    )
    nxt.fresh, nxt.source_run = False, "iqn"
    assert tool.create_league(runs / "iqn-b", nxt).source_run == "iqn"
    plain = _league_args(tool, tmp_path, "plain-b")
    plain.fresh, plain.source_run = False, "iqn"
    with pytest.raises(SystemExit, match="IQN league; a QR-SAC league cannot continue"):
        tool.create_league(runs / "plain-b", plain)


def test_an_iqn_league_continues_only_a_network_built_and_read_as_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.algorithms.iqn import network_differences, write_settings_file

    tool = _league_tool(tmp_path, monkeypatch, "train_forever_iqn_continue")
    runs = tmp_path / "runs"
    first = _league_args(
        tool, tmp_path, "iqn", "--learner-method", "iqn", "--league-config", str(CARS_RECIPE)
    )
    tool.create_league(runs / "iqn", first)
    (runs / "iqn" / shared_learner.LEARNER_STATE_FILE).write_bytes(b"learner")
    base = IQNSettings.from_toml(LINESIGHT)

    def onward(run: str, settings: IQNSettings) -> Any:
        file = tmp_path / f"{run}.json"
        write_settings_file(file, settings)
        args = _league_args(
            tool, tmp_path, run, "--learner-method", "iqn", "--league-config", str(CARS_RECIPE),
            "--iqn-config", str(file),
        )  # fmt: skip
        args.fresh, args.source_run = False, "iqn"
        return args

    # What only learning reads may differ (here the discount and the learning rate) ...
    looser = dataclasses.replace(base, gamma_schedule=((0, 0.995),), lr_schedule=((0, 5e-4),))
    assert tool.create_league(runs / "iqn-b", onward("iqn-b", looser)).source_run == "iqn"
    # ... but not what builds the network or what its inputs and outputs mean: refused in
    # words, before anything of the new league is written.
    for change, words in (
        ({"noisy_nets": True}, "noisy_nets off there, on here"),  # Rainbow from IQN
        ({"steering_levels": 5}, "steering_levels 3 there, 5 here"),
        ({"torso_sizes": (512, 512)}, "torso_sizes 256 x 256 there, 512 x 512 here"),
        ({"embedding_dim": 32}, "embedding_dim 64 there, 32 here"),
        ({"dueling": False, "head_hidden": 256}, "dueling on there, off here"),
        ({"mini_race_steps": 0}, "mini_race_steps 140 there, 0 here"),
    ):
        other = dataclasses.replace(base, **change)
        with pytest.raises(SystemExit, match=words) as refused:
            tool.create_league(runs / "iqn-c", onward("iqn-c", other))
        assert "start from scratch (--fresh)" in str(refused.value)
        assert not (runs / "iqn-c").exists()
    assert network_differences(base, base) == []
    # From scratch nothing is compared.
    fresh = onward("iqn-d", dataclasses.replace(base, noisy_nets=True))
    fresh.fresh = True
    assert tool.create_league(runs / "iqn-d", fresh).source_run is None


def test_an_iqn_league_refuses_what_it_cannot_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_iqn_refusals")
    runs = tmp_path / "runs"
    recipe = ["--league-config", str(CARS_RECIPE)]
    for extra, words in (
        (["--learner-scouts", "2"], "--learner-scouts"),
        (["--learner-start-tries", "0.2"], "--learner-start-tries"),
        (["--learner-practice"], "--learner-practice"),
        (["--learner-critic-warmup", "100"], "--learner-critic-warmup"),
        (["--gym-network", "simba-v1"], "--gym-network"),
        # Its batch and replay size are its settings': left out without a word before.
        (["--learner-batch", "8192"], "batch and the replay size in its settings"),
        (["--learner-replay-rows", "500000"], "would be left out: --learner-replay-rows"),
    ):
        args = _league_args(tool, tmp_path, "r", "--learner-method", "iqn", *recipe, *extra)
        with pytest.raises(SystemExit, match=words):
            tool.create_league(runs / "r", args)
    # The usual recipe builds 5-step rows; IQN's settings want 3.
    args = _league_args(tool, tmp_path, "r", "--learner-method", "iqn")
    with pytest.raises(SystemExit, match="5-step rows"):
        tool.create_league(runs / "r", args)
    args = tool.build_parser().parse_args(
        ["train", "--run-name", "r", "--league-members", "4", "--learner-method", "iqn"]
    )
    with pytest.raises(SystemExit, match="shared learner"):
        tool.iqn_league_settings(args)
    args = _league_args(tool, tmp_path, "r", "--iqn-config", str(LINESIGHT))
    with pytest.raises(SystemExit, match="--iqn-config is for --learner-method iqn"):
        tool.create_league(runs / "r", args)
    args = _league_args(tool, tmp_path, "r", "--learner-method", "iqn", *recipe)
    args.fresh = False
    with pytest.raises(SystemExit, match="starts --fresh"):
        tool.create_league(runs / "r", args)
    assert not (runs / "r").exists()  # nothing was written for a refused league
    with pytest.raises(ValueError, match="takes none of: scouts"):
        SharedLearnerSpec(method="iqn", scouts=1)
    with pytest.raises(ValueError, match="'qrsac' or 'iqn'"):
        SharedLearnerSpec(method="dqn")
    with pytest.raises(ValueError, match="method is 'iqn'"):
        SharedLearnerSpec(iqn_config="configs/iqn/linesight.toml")


def test_a_qrsac_league_is_created_and_started_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_iqn_plain")
    runs = tmp_path / "runs"
    args = _league_args(tool, tmp_path, "plain", "--learner-batch", "8192")
    assert args.learner_method == "qrsac" and args.iqn_config is None
    league = tool.create_league(runs / "plain", args)
    assert league.shared_learner == SharedLearnerSpec("cuda", 8192, 2, None, True)
    assert tool.league_method(league) == "qrsac"
    record = json.loads((runs / "plain" / "run.json").read_text(encoding="utf-8"))
    shared = record["league"]["shared_learner"]
    assert "method" not in shared and "iqn_config" not in shared
    assert not (runs / "plain" / "iqn-settings.json").exists()
    command = tool.shared_learner_command(runs / "plain", league, None, None)
    assert "--method" not in command and "--iqn-settings" not in command
    # An old league record (before IQN) reads as QR-SAC.
    old = LeagueSpec.from_json(json.loads(json.dumps(league.to_json())))
    assert old.shared_learner is not None and old.shared_learner.method == "qrsac"


def test_tools_that_read_drivers_know_an_iqn_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = IQNSettings()
    trainer = _iqn_car(tmp_path, settings, "board")
    board = tmp_path / "league-best.pt"
    torch.save({"learner": trainer.champion_state, "record": {"time_ms": 1.0}}, board)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        compare = _load_tool("compare_drivers", "compare_drivers.py")
        polish = _load_tool("polish_driver_iqn", "polish_driver.py")
    finally:
        sys.path.remove(str(ROOT / "tools"))
    assert compare.driver_settings(board) == settings
    learner = _new_learner(_config(), OBS, None, compare.driver_settings(board))
    learner.actor.load_state_dict(compare.actor_state(board))
    observation = np.zeros(OBS, dtype=np.float32)
    assert _ActorDriver(learner.actor).act(observation) == _ActorDriver(trainer.learner.actor).act(
        observation
    )
    qrsac = tmp_path / "qrsac.pt"
    torch.save({"learner": _new_learner(_config(), OBS).state_dict()}, qrsac)
    assert compare.driver_settings(qrsac) is None
    with pytest.raises(SystemExit, match="IQN driver"):
        polish.refuse_iqn_driver(board)
    polish.refuse_iqn_driver(qrsac)  # a QR-SAC driver is fine
    # Play drives QR-SAC champions only.
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_iqn_play")
    (tmp_path / "runs" / "board").mkdir(parents=True)
    (tmp_path / "runs" / "board" / forever.CHAMPION_ACTOR_FILE).write_bytes(
        (tmp_path / "board" / forever.CHAMPION_ACTOR_FILE).read_bytes()
    )
    with pytest.raises(SystemExit, match="IQN driver"):
        tool.command_play(tool.build_parser().parse_args(["play", "--run-name", "board"]))


# --------------------------------------------------------------------------------------
# After the first trial (iqn0): the learning clock, no mini race, the v2 files, and how
# a race ended
# --------------------------------------------------------------------------------------


def test_the_learning_clock_holds_the_schedules_to_the_learning_done() -> None:
    changes: dict[str, Any] = {
        "samples_per_row": 32.0,
        "memory_schedule": ((0, 1000, 100),),
        "epsilon_schedule": ((0, 1.0), (1000, 0.1)),
        "lr_schedule": ((0, 1e-3), (1000, 1e-4)),
    }
    learner = IQNLearner(4, _tiny(schedule_clock="learning", **changes))
    rows = IQNLearner(4, _tiny(**changes))  # Linesight's clock: the rows driven
    for each in (learner, rows):
        each.note_rows(100)
        assert each.schedule_frames() == 100  # before learning starts, both are the rows
        each.note_rows(900)
    assert rows.schedule_frames() == 1000 and rows.epsilon == pytest.approx(0.1)
    # Nothing learned yet: the schedules stay where learning starts.
    assert learner.schedule_frames() == 100
    assert learner.epsilon == pytest.approx(learner.settings.epsilon_at(100))
    # 450 rows' worth of learning (32 uses each): the schedules move on to 550, and the
    # exploration the cars get moves with it at the next delivery, even of no rows.
    learner.samples_used = 32 * 450
    learner.note_rows(0)
    assert learner.schedule_frames() == 550
    assert learner.epsilon == pytest.approx(learner.settings.epsilon_at(550))
    assert learner.exploration["frames"] == 550
    # An update learns at the learning clock's rate.
    rng = np.random.default_rng(0)
    commands = learner.actions.commands[rng.integers(learner.actions.count, size=32)]
    metrics = learner.update(_batch(rng.normal(size=(32, 4)), commands, np.zeros(32)))
    assert metrics.learning_rate == pytest.approx(learner.settings.learning_rate_at(550))
    assert metrics.frames == 1000 and metrics.schedule_frames == 551
    # Never ahead of the rows driven.
    learner.samples_used = 10**9
    assert learner.schedule_frames() == 1000
    with pytest.raises(IQNError, match="schedule_clock"):
        IQNSettings(schedule_clock="updates")


def test_without_a_mini_race_rows_run_on_to_the_races_end() -> None:
    settings = _tiny(mini_race_steps=0, gamma_schedule=((0, 0.995),))
    learner = IQNLearner(4, settings)
    clock = learner.mini_race_clock(50)
    assert clock.tolist() == [0] * 50
    steps = torch.tensor([3, 3, 1])
    terminated = torch.tensor([False, True, False])
    next_clock, cut, discount = learner.discounts(torch.tensor([0, 0, 0]), steps, terminated, 0.995)
    assert next_clock.tolist() == [0, 0, 0] and cut.tolist() == [False, False, False]
    assert discount.tolist() == pytest.approx([0.995**3, 0.0, 0.995])
    rng = np.random.default_rng(1)
    commands = learner.actions.commands[rng.integers(learner.actions.count, size=32)]
    metrics = learner.update(
        _batch(rng.normal(size=(32, 4)), commands, np.ones(32), terminated=np.zeros(32))
    )
    assert math.isfinite(metrics.critic_loss) and metrics.mini_race_cut_share == 0.0
    assert metrics.gamma == pytest.approx(0.995)
    with torch.no_grad():
        assert torch.isfinite(learner.actor.mean_q(torch.randn(5, 4), fixed=True)).all()


def test_the_v2_settings_files_change_only_what_they_say() -> None:
    folder = ROOT / "configs" / "iqn"

    def changed(one: IQNSettings, other: IQNSettings) -> set[str]:
        return {
            item.name
            for item in dataclasses.fields(IQNSettings)
            if getattr(one, item.name) != getattr(other, item.name)
        }

    v2 = IQNSettings.from_toml(folder / "linesight-v2.toml")
    assert changed(IQNSettings(), v2) == {
        "schedule_clock", "memory_schedule", "publish_every_updates"
    }  # fmt: skip
    assert (v2.schedule_clock, v2.memory_at(0), v2.publish_every_updates) == (
        "learning", (200_000, 20_000), 50
    )  # fmt: skip
    g995 = IQNSettings.from_toml(folder / "linesight-v2-g995.toml")
    assert changed(v2, g995) == {"gamma_schedule", "mini_race_steps"}
    assert g995.mini_race_steps == 0 and g995.gamma_at(10**8) == pytest.approx(0.995)
    steer5 = IQNSettings.from_toml(folder / "linesight-v2-steer5.toml")
    assert changed(v2, steer5) == {"steering_levels"}
    assert ActionSet(steer5.steering_levels).count == 20
    # The cars' recipe for the 0.995 settings packs its rows at 0.995 and differs in nothing
    # else that the cars use.
    plain, g995_cars = load_config(CARS_RECIPE), load_config(folder / "cars-short-g995.toml")
    assert g995_cars.algorithm.gamma == 0.995
    assert dataclasses.replace(g995_cars.algorithm, gamma=1.0) == plain.algorithm
    for part in ("reward", "episode", "observation", "action", "replay", "progress"):
        assert getattr(g995_cars, part) == getattr(plain, part)
    assert recipe_problems(_config(folder / "cars-short-g995.toml"), g995) == []


def test_a_race_event_says_where_and_how_fast_it_ended() -> None:
    ended = SimpleNamespace(frame=SimpleNamespace(position=(852.04, 187.4, 903.26), speed_mps=10.0))
    assert forever._end_place(ended) == {  # type: ignore[arg-type]
        "end_position": [852.0, 187.4, 903.3],
        "end_speed_kmh": 36.0,
    }
    assert forever._end_place(SimpleNamespace(frame=None)) == {}  # type: ignore[arg-type]
