"""CrossQ and REDQ for a GPU league (algorithms/league_methods.py, crossq_league.py, redq.py):
their settings, their critics, a few learning updates on small fake batches on the processor,
saving and loading, the shared learner, the cars driving the published driver, and the
trainer and learner tools. Nothing here uses the graphics card or the simulator."""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.algorithms import crossq as project_crossq  # noqa: E402
from tmrl_speedrun.algorithms.crossq_league import (  # noqa: E402
    CrossQLeagueLearner,
    CrossQSettings,
)
from tmrl_speedrun.algorithms.league_methods import (  # noqa: E402
    DEFAULT_CONFIGS,
    SETTINGS_FILES,
    MethodError,
    load_settings_file,
    make_learner,
    method_in,
    network_types,
    recipe_problems,
    write_settings_file,
)
from tmrl_speedrun.algorithms.redq import REDQLearner, REDQSettings  # noqa: E402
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
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    RemoteLearnerLink,
    RowSpool,
    SharedLearner,
    add_chunk,
    observation_dim_for,
    read_chunk,
)
from tmrl_speedrun.types import Action  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
TQC = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short-tqc.toml"
CROSSQ_FILE = ROOT / "configs" / "crossq" / "league.toml"
REDQ_FILE = ROOT / "configs" / "redq" / "league.toml"
OBS = 9
METHODS = ("crossq", "redq")


def _config(path: Path = SHORT, *, small: bool = True) -> Any:
    """A league recipe with the reward line found from here (and a small driver)."""

    config = load_config(path)
    algorithm = dataclasses.replace(config.algorithm, device="cpu")
    if small:
        algorithm = dataclasses.replace(algorithm, hidden_sizes=(32, 32))
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=algorithm,
    )


def _tiny(method: str, **changes: Any) -> Any:
    """Small critics and a small start, otherwise the method's own settings."""

    values: dict[str, Any] = {
        "critic_hidden": (32, 32), "batch_size": 32, "learning_starts": 64,
        "publish_every_updates": 4,
    }  # fmt: skip
    values.update(changes)
    return (CrossQSettings if method == "crossq" else REDQSettings)(**values)


def _learner(method: str, dim: int = OBS, seed: int = 0, **changes: Any) -> Any:
    return make_learner(method, dim, _config().algorithm, _tiny(method, **changes), seed=seed)


def _batch(size: int, rng: np.random.Generator, dim: int = OBS, **fields: Any) -> ReplayBatch:
    gas = rng.integers(0, 2, size)
    brake = rng.integers(0, 2, size)
    actions = np.stack((rng.uniform(-1, 1, size), gas, brake), axis=1)
    return ReplayBatch(
        observations=np.asarray(
            fields.get("observations", rng.normal(size=(size, dim))), dtype=np.float32
        ),
        actions=np.asarray(fields.get("actions", actions), dtype=np.float32),
        rewards=np.asarray(fields.get("rewards", rng.normal(size=size)), dtype=np.float32),
        next_observations=rng.normal(size=(size, dim)).astype(np.float32),
        terminated=np.asarray(fields.get("terminated", rng.random(size) < 0.1), np.float32),
        truncated=np.zeros(size, dtype=np.float32),
        reward_components=np.zeros((size, len(REWARD_COMPONENTS)), dtype=np.float32),
        n_steps=np.asarray(fields.get("n_steps", rng.integers(1, 6, size)), dtype=np.uint8),
    )


def _rows(count: int, *, dim: int = OBS, seed: int = 0) -> list[ReplayRow]:
    """Rows as a car driving QR-SAC's driver sends them (steering and on/off pedals)."""

    rng = np.random.default_rng(seed)
    return [
        ReplayRow(
            observation=rng.normal(size=dim).astype(np.float32),
            action=(float(rng.uniform(-1, 1)), float(rng.integers(2)), float(rng.integers(2))),
            reward=float(rng.normal()),
            next_observation=rng.normal(size=dim).astype(np.float32),
            terminated=index % 40 == 39,
            truncated=False,
            components=dict.fromkeys(REWARD_COMPONENTS, 0.0),
            n_steps=1 + index % 5,
        )
        for index in range(count)
    ]


def _put(learner: SharedLearner, rows: list[ReplayRow]) -> None:
    """Rows into a shared learner's ring as ``ingest`` puts them there."""

    spool = RowSpool()
    spool.add(rows)
    packed = spool.take()
    assert packed is not None
    added = add_chunk(learner.replay, read_chunk(packed))
    learner.rows += added
    learner.learner.note_rows(added)


def _load_tool(name: str, file: str) -> Any:
    found = importlib.util.spec_from_file_location(name, ROOT / "tools" / file)
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[found.name] = module
    found.loader.exec_module(module)
    return module


def _same(first: Any, second: Any) -> bool:
    return all(
        torch.equal(one, two)
        for one, two in zip(first.parameters(), second.parameters(), strict=True)
    )


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


def test_the_default_settings_are_the_papers_and_the_files_say_the_same() -> None:
    crossq = CrossQSettings()
    # Bhatt et al. 2024, which crossq.py (the old trainer's CrossQ) carries as constants.
    assert crossq.critic_count == 2 and crossq.critic_hidden == (2048, 2048)
    assert crossq.critic_hidden == project_crossq.CROSSQ_CRITIC_HIDDEN_SIZES
    assert (crossq.actor_lr, crossq.critic_lr, crossq.entropy_lr) == (1e-3, 1e-3, 1e-3)
    assert crossq.adam_betas == (0.5, 0.999) and crossq.alpha_betas == (0.9, 0.999)
    assert (crossq.actor_every, crossq.updates_per_row, crossq.batch_size) == (3, 1.0, 256)
    assert (crossq.batch_renorm_momentum, crossq.batch_renorm_epsilon) == (0.01, 0.001)
    assert crossq.batch_renorm_warmup_forwards == 100_000
    assert (crossq.batch_renorm_rmax, crossq.batch_renorm_dmax) == (3.0, 5.0)
    redq = REDQSettings()
    # Chen et al. 2021 (and its code): N 10, M 2, G 20, 3e-4, tau 0.005, 2 x 256.
    assert (redq.critic_count, redq.target_subset, redq.critic_hidden) == (10, 2, (256, 256))
    assert (redq.actor_lr, redq.critic_lr, redq.entropy_lr) == (3e-4, 3e-4, 3e-4)
    assert (redq.updates_per_row, redq.actor_every, redq.tau) == (20.0, 20, 0.005)
    assert redq.batch_size == 256 and redq.adam_betas == (0.9, 0.999)
    for settings in (crossq, redq):
        assert settings.learning_starts == 5_000 and settings.gradient_clip_norm == 10.0
    # The shipped files are the defaults written out, and a league's frozen copy reads back.
    assert CrossQSettings.from_toml(CROSSQ_FILE) == crossq
    assert REDQSettings.from_toml(REDQ_FILE) == redq
    assert DEFAULT_CONFIGS == {
        "crossq": "configs/crossq/league.toml", "redq": "configs/redq/league.toml"
    }  # fmt: skip
    for settings in (crossq, redq):
        again = type(settings).from_json(json.loads(json.dumps(settings.to_json())))
        assert again == settings and again.fingerprint() == settings.fingerprint()
    assert crossq.fingerprint() != redq.fingerprint()


def test_bad_settings_are_refused_with_a_reason(tmp_path: Path) -> None:
    for cls, changes, words in (
        (CrossQSettings, {"batch_size": 8}, "batch_size"),
        (CrossQSettings, {"critic_lr": 0.0}, "critic_lr must be above 0"),
        (CrossQSettings, {"adam_betas": (0.5, 1.5)}, "adam_betas"),
        (CrossQSettings, {"critic_hidden": ()}, "critic_hidden"),
        (CrossQSettings, {"batch_renorm_rmax": 0.5}, "batch_renorm_rmax"),
        (CrossQSettings, {"actor_every": 0}, "actor_every"),
        (REDQSettings, {"target_subset": 11}, "target_subset must be at most critic_count"),
        (REDQSettings, {"tau": 2.0}, "tau"),
        (REDQSettings, {"critic_count": 1}, "critic_count"),
        (REDQSettings, {"updates_per_row": -1.0}, "updates_per_row"),
    ):
        with pytest.raises(MethodError, match=words):
            cls(**changes)
    with pytest.raises(MethodError, match="unknown REDQ setting"):
        REDQSettings.from_json({"num_q": 10})
    bad = tmp_path / "bad.toml"
    bad.write_text("[a]\ntau = 0.1\n[b]\ntau = 0.2\n", encoding="utf-8")
    with pytest.raises(MethodError, match="given twice"):
        load_settings_file("redq", bad)
    # Written another way (a whole number for a float), the same settings stay the same.
    assert REDQSettings(updates_per_row=20).fingerprint() == REDQSettings().fingerprint()
    # A league's frozen copy.
    frozen = tmp_path / SETTINGS_FILES["crossq"]
    write_settings_file(frozen, CrossQSettings(batch_size=512))
    assert load_settings_file("crossq", frozen) == CrossQSettings(batch_size=512)
    with pytest.raises(MethodError, match="not CrossQ or REDQ"):
        load_settings_file("iqn", frozen)


def test_a_recipe_must_be_a_plain_qrsac_one() -> None:
    for method in METHODS:
        assert recipe_problems(method, _config()) == []
        tqc = recipe_problems(method, _config(TQC))
        assert len(tqc) == 1 and "TQC recipe" in tqc[0] and "drops the top 5" in tqc[0]
        guarded = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml")
        assert any("policy_guard" in problem for problem in recipe_problems(method, guarded))


# --------------------------------------------------------------------------------------
# The critics
# --------------------------------------------------------------------------------------


def test_the_batch_renormalisation_is_crossqs_own() -> None:
    """One member of the stack's layer computes what crossq.py's BatchRenorm1d computes,
    during the warm-up, after it, and in evaluation."""

    reference = project_crossq.crossq_batch_renorm_layers(
        project_crossq.build_crossq_twin_critic(torch=torch, nn=torch.nn, input_dim=6)
    )[0]
    ours = network_types()["renorm"](
        1, 6, momentum=0.01, epsilon=0.001, warmup_forwards=100_000, rmax=3.0, dmax=5.0
    )
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for layer in (reference, ours):
            layer.weight.copy_(torch.linspace(0.5, 1.5, 6).reshape(layer.weight.shape))
            layer.bias.copy_(torch.linspace(-0.2, 0.3, 6).reshape(layer.bias.shape))
    for forwards in (0, 100_000):  # in the warm-up, and once the corrections are on
        with torch.no_grad():
            reference.training_forwards.fill_(forwards)
            ours.training_forwards.fill_(forwards)
            reference.running_mean.fill_(0.3)
            ours.running_mean.fill_(0.3)
            reference.running_var.fill_(0.2)
            ours.running_var.fill_(0.2)
        for _ in range(3):
            values = 3.0 * torch.randn(16, 6, generator=generator) + 2.0
            reference.train()
            ours.train()
            expected = reference(values)
            got = ours(values.unsqueeze(0))[0]
            assert torch.allclose(got, expected, atol=1e-5)
            assert torch.allclose(ours.running_mean[0], reference.running_mean, atol=1e-6)
            assert torch.allclose(ours.running_var[0], reference.running_var, atol=1e-6)
        assert int(ours.training_forwards) == int(reference.training_forwards) == forwards + 3
        reference.eval()
        ours.eval()
        values = torch.randn(5, 6, generator=generator)
        assert torch.allclose(ours(values.unsqueeze(0))[0], reference(values), atol=1e-5)


def test_the_critic_stack_runs_every_member_or_some() -> None:
    stack = network_types()["critic"](4, 7, (8, 8))
    observations, actions = torch.randn(5, 2), torch.randn(5, 5)
    values = stack(observations, actions)
    assert values.shape == (4, 5)
    # Member by member, the same as the stack's own weights applied one at a time.
    features = torch.cat((observations, actions), dim=1)
    for member in range(4):
        hidden = features
        for index, layer in enumerate(stack.linears):
            hidden = hidden @ layer.weight[member] + layer.bias[member]
            if index < 2:
                hidden = torch.relu(hidden)
        assert torch.allclose(values[member], hidden.squeeze(-1), atol=1e-5)
    some = stack(observations, actions, torch.tensor([3, 1]))
    assert torch.allclose(some, values[[3, 1]], atol=1e-6)
    # Members start differently, each as nn.Linear would (+-1/sqrt(inputs)).
    first = stack.linears[0].weight.detach()
    assert not torch.equal(first[0], first[1]) and float(first.abs().max()) <= 1 / math.sqrt(7)
    renormed = network_types()["critic"](
        2, 7, (8,), {"momentum": 0.01, "epsilon": 1e-3, "warmup_forwards": 0, "rmax": 3.0,
                     "dmax": 5.0},
    )  # fmt: skip
    assert len(renormed.norms) == 2 and renormed(observations, actions).shape == (2, 5)
    with pytest.raises(ValueError, match="runs all of its members"):
        renormed(observations, actions, torch.tensor([0]))


# --------------------------------------------------------------------------------------
# Learning on the processor
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_few_updates_run_and_count_what_they_did(method: str) -> None:
    learner = _learner(method, seed=1)
    rng = np.random.default_rng(1)
    every = learner.settings.actor_every
    actor_before = [parameter.clone() for parameter in learner.actor.parameters()]
    critic_before = [parameter.clone() for parameter in learner.critic.parameters()]
    for _ in range(2 * every):
        metrics = learner.update(_batch(32, rng))
    assert learner.updates == learner.critic_updates == 2 * every
    assert learner.actor_updates == 2  # the driver learns on every actor_every-th update
    assert not any(
        torch.equal(old, new)
        for old, new in zip(critic_before, learner.critic.parameters(), strict=True)
    )
    assert not all(
        torch.equal(old, new)
        for old, new in zip(actor_before, learner.actor.parameters(), strict=True)
    )
    assert math.isfinite(metrics.critic_loss) and math.isfinite(metrics.q_mean)
    assert not metrics.actor_update_rolled_back
    # The numbers are read back every few updates (here: after the first update).
    assert learner.last_metrics is metrics
    # The driver is QR-SAC's: a car's QR-SAC learner of the same recipe takes it as it is.
    car = _new_learner(_config(), OBS)
    car.actor.load_state_dict(learner.actor.state_dict(), strict=True)
    observation = np.linspace(-1, 1, OBS).astype(np.float32)
    command = car.act(observation, deterministic=False)
    assert command.shape == (3,) and -1 <= command[0] <= 1
    assert {float(value) for value in command[1:]} <= {0.0, 1.0}
    assert _ActorDriver(car.actor).act(observation) == _ActorDriver(learner.actor).act(observation)


def test_crossq_has_no_target_critics_and_one_training_forward_per_update() -> None:
    learner = _learner("crossq", seed=2)
    assert learner.target_critic is None and learner.critic.members == 2
    assert len(learner.critic.norms) == 3  # before each of the three layers
    rng = np.random.default_rng(2)
    for _ in range(6):
        learner.update(_batch(32, rng))
    # The joint forward of (s, a) and (s', a') is the only training forward: the driver's
    # steps judge with the running statistics and do not move them.
    for norm in learner.critic.norms:
        assert int(norm.training_forwards) == learner.critic_updates == 6
    assert learner.critic.training  # back in training mode after the driver's step
    # Adam's first beta is CrossQ's 0.5 for the driver and the critics.
    assert learner.critic_optimizer.param_groups[0]["betas"] == (0.5, 0.999)
    assert learner.alpha_optimizer.param_groups[0]["betas"] == (0.9, 0.999)
    assert learner.critic_optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_redq_targets_trail_their_critics_and_take_two_of_ten() -> None:
    learner = _learner("redq", seed=3, actor_every=2)
    assert learner.critic.members == 10 and learner.target_critic is not None
    assert learner.critic.norms is None
    before = [parameter.clone() for parameter in learner.target_critic.parameters()]
    rng = np.random.default_rng(3)
    learner.update(_batch(32, rng))
    tau = learner.settings.tau
    for old, target, critic in zip(
        before, learner.target_critic.parameters(), learner.critic.parameters(), strict=True
    ):
        assert torch.allclose(target, (1 - tau) * old + tau * critic, atol=1e-6)
    # The target critics drawn: two different members of ten, a new pair each update.
    seen: set[tuple[int, ...]] = set()
    original = learner._q_modes

    def watch(critic: Any, observations: Any, steering: Any, members: Any = None) -> Any:
        if members is not None:
            assert len(set(members.tolist())) == 2 and members.max() < 10
            seen.add(tuple(sorted(members.tolist())))
        return original(critic, observations, steering, members)

    learner._q_modes = watch  # type: ignore[method-assign]
    for _ in range(8):
        learner.update(_batch(32, rng))
    assert len(seen) > 1
    assert learner.critic_optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert learner.actor_updates == 4  # every 2nd of the 9 updates


@pytest.mark.parametrize("method", METHODS)
def test_the_critics_learn_what_a_choice_pays(method: str) -> None:
    """A one-decision task: steering right pays 1 where the first input is above 0, left
    pays 1 below it. The critics learn the pay, and the driver comes to steer that way."""

    learner = _learner(method, seed=5, actor_every=1, critic_lr=3e-3, actor_lr=3e-3)
    rng = np.random.default_rng(5)
    for _ in range(250):
        observations = rng.normal(size=(64, OBS))
        steering = rng.uniform(-1, 1, size=64)
        rewards = ((observations[:, 0] > 0) == (steering > 0)).astype(np.float32)
        # The pedals pay nothing either way; every pedal choice is seen.
        actions = np.stack((steering, rng.integers(0, 2, 64), rng.integers(0, 2, 64)), axis=1)
        metrics = learner.update(
            _batch(64, rng, observations=observations, actions=actions, rewards=rewards,
                   terminated=np.ones(64), n_steps=np.ones(64))
        )  # fmt: skip
    # Each critic's squared error: CrossQ's loss is half the sum over its two critics, REDQ's
    # the sum over its ten. Guessing 0.5 everywhere would make it 0.25.
    per_critic = metrics.critic_loss / (1.0 if method == "crossq" else 10.0)
    assert per_critic < 0.15
    test = torch.as_tensor(rng.normal(size=(400, OBS)), dtype=torch.float32)
    with torch.no_grad():
        commands, _ = learner.actor.sample(test, deterministic=True)
    agrees = ((commands[:, 0] > 0) == (test[:, 0] > 0)).float().mean()
    assert float(agrees) > 0.85


@pytest.mark.parametrize("method", METHODS)
def test_a_critic_warm_up_leaves_the_driver_alone(method: str) -> None:
    learner = _learner(method, actor_every=1)
    actor = [parameter.clone() for parameter in learner.actor.parameters()]
    alpha = float(learner.log_alpha.detach())
    rng = np.random.default_rng(6)
    for _ in range(3):
        assert learner.critic_only_update(_batch(32, rng)) is None
    assert learner.critic_updates == 3 and learner.updates == 0 and learner.actor_updates == 0
    assert all(
        torch.equal(old, new) for old, new in zip(actor, learner.actor.parameters(), strict=True)
    )
    assert float(learner.log_alpha.detach()) == alpha


@pytest.mark.parametrize("method", METHODS)
def test_a_number_that_is_not_finite_is_never_stepped_on(method: str) -> None:
    learner = _learner(method)
    rng = np.random.default_rng(7)
    learner.update(_batch(32, rng))
    critic = [parameter.clone() for parameter in learner.critic.parameters()]
    rewards = np.full(32, np.nan)
    with pytest.raises(FloatingPointError, match="critics' step"):
        learner.update(_batch(32, rng, rewards=rewards))
    assert all(
        torch.equal(old, new) for old, new in zip(critic, learner.critic.parameters(), strict=True)
    )
    with pytest.raises(ValueError, match="return horizon"):
        learner.update(_batch(32, rng, n_steps=np.full(32, 9)))  # more steps than the recipe's


@pytest.mark.parametrize("method", METHODS)
def test_the_budget_of_updates_per_row(method: str) -> None:
    learner = _learner(method, updates_per_row=2.0, learning_starts=100)
    assert not learner.may_update(99)  # not enough rows to start
    learner.note_rows(100)
    assert learner.may_update(100)  # at the start: one update
    learner.critic_updates = 1
    assert not learner.may_update(100)
    learner.note_rows(10)  # ten more rows driven: twenty updates more
    assert learner.may_update(110)
    learner.critic_updates = 21
    assert not learner.may_update(110)
    assert learner.updates_per_row_now() == pytest.approx(21 / 10)
    free = _learner(method, updates_per_row=0.0, learning_starts=64)
    free.critic_updates = 10**9
    assert free.may_update(64)


# --------------------------------------------------------------------------------------
# Saving and loading
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_learner_saves_and_loads_everything(method: str, tmp_path: Path) -> None:
    learner = _learner(method, seed=8)
    rng = np.random.default_rng(8)
    for _ in range(5):
        learner.update(_batch(32, rng))
    learner.note_rows(777)
    path = tmp_path / "state.pt"
    torch.save(learner.state_dict(), path)
    state = load_state(path)  # plain data: the loader that runs no code reads it
    assert state["method"] == method and method_in({"full": state}) == method
    again = _learner(method, seed=8)
    again.load_state_dict(state)
    assert (again.updates, again.critic_updates, again.actor_updates, again.rows_seen) == (
        learner.updates, learner.critic_updates, learner.actor_updates, 777
    )  # fmt: skip
    assert _same(again.actor, learner.actor) and _same(again.critic, learner.critic)
    for ours, theirs in zip(again.critic.buffers(), learner.critic.buffers(), strict=True):
        assert torch.equal(ours, theirs)  # the normalisation's running statistics too
    if learner.target_critic is not None:
        assert _same(again.target_critic, learner.target_critic)
    assert float(again.log_alpha.detach()) == float(learner.log_alpha.detach())
    assert again.critic_optimizer.state_dict()["state"][0]["step"] == 5
    # The same next update, given the same random draws, learns the same.
    batch = _batch(32, rng)
    torch.manual_seed(0)
    learner.update(batch)
    torch.manual_seed(0)
    again.update(batch)
    assert _same(again.critic, learner.critic) and _same(again.actor, learner.actor)
    # Other settings or another recipe: refused for a full load; the weights still go in.
    other = make_learner(method, OBS, _config().algorithm, _tiny(method, critic_lr=1e-4))
    with pytest.raises(MethodError, match="other settings"):
        other.load_state_dict(state)
    recipe = dataclasses.replace(_config().algorithm, gamma=0.9)
    with pytest.raises(MethodError, match="another recipe"):
        make_learner(method, OBS, recipe, _tiny(method)).load_state_dict(state)
    other.load_weights({**state, "rows": 9})
    for key, value in other.critic.state_dict().items():
        assert torch.equal(value, state["critic"][key])
    assert other.rows_seen == 777 and other.carry_optimizer(state)
    assert other.critic_optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    # Critics of another size are refused in words; so is a driver of another method.
    wide = make_learner(method, OBS, _config().algorithm, _tiny(method, critic_hidden=(16,)))
    with pytest.raises(MethodError, match="critics are another size"):
        wide.load_weights(state)
    qrsac = _new_learner(_config(), OBS).state_dict()
    with pytest.raises(MethodError, match="learns by QR-SAC"):
        learner.load_weights(qrsac)
    with pytest.raises(MethodError, match="policy guard"):
        learner.configure_reference_policy({})
    assert method_in(qrsac) is None and method_in("nothing") is None


# --------------------------------------------------------------------------------------
# The shared learner
# --------------------------------------------------------------------------------------


def _shared(tmp_path: Path, method: str, **options: Any) -> SharedLearner:
    settings = options.pop("settings", None) or _tiny(method)
    return SharedLearner(
        _config(),
        OBS,
        tmp_path,
        batch_size=settings.batch_size,
        capacity=2_000,
        method=method,
        method_settings=settings,
        **options,
    )


@pytest.mark.parametrize("method", METHODS)
def test_the_shared_learner_learns_and_hands_its_driver_to_the_cars(
    method: str, tmp_path: Path
) -> None:
    lines: list[str] = []
    learner = _shared(tmp_path, method, log=lines.append, explore_until_champion=True)
    cls = CrossQLeagueLearner if method == "crossq" else REDQLearner
    assert isinstance(learner.learner, cls) and learner.method == method
    # Its own start and its own pace of sending the driver; the batch is what it was given.
    assert (learner.batch_size, learner.warmup_rows, learner.publish_every) == (32, 64, 4)
    # Kept random until the first champion, as a QR-SAC league is.
    learner.follow_champion()
    assert learner.exploring and learner.learner.target_entropy == learner.explore_entropy
    server = learner.serve()
    car_link = RemoteLearnerLink(tmp_path, "lg-m01")
    try:
        car_link.send(_rows(100))
        assert car_link.flush()
        deadline = time.monotonic() + 5.0
        while learner.ingest() == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert learner.rows == 100 and learner.learner.rows_seen == 100
        done = 0
        while learner.updates < 8:
            done += learner.train(0.05)
        assert done >= 8 and learner.version >= 2
        learner.publish()
        payload = torch.load(io.BytesIO(server._actor[1]), weights_only=False)
        assert payload["method"] == method and "explore" not in payload
        # A car is a QR-SAC car: its own learner of the recipe takes the driver as it is.
        car = _new_learner(_config(), OBS)
        assert car_link.sync(car) and car_link.version == learner.version
        assert _same(car.actor, learner.learner.actor)
        published = float(learner.learner.log_alpha.detach())
        assert float(car.log_alpha.detach()) == pytest.approx(published)
        assert car_link.metrics is not None and {"q_mean", "critic_loss"} <= set(car_link.metrics)
        observation = np.zeros(OBS, dtype=np.float32)
        assert _ActorDriver(car.actor).act(observation) == _ActorDriver(
            learner.learner.actor
        ).act(observation)
    finally:
        car_link.close()
        server.close()
    learner.write_status(running=True)
    status = shared_learner.read_learner_status(tmp_path)
    assert status is not None and status["method"] == method
    assert status["critic_updates"] == learner.learner.critic_updates >= 8
    assert status["updates_per_row_cap"] == learner.learner.settings.updates_per_row
    assert "entropy_alpha" in status and "policy_entropy" in status
    title = "CrossQ" if method == "crossq" else "REDQ"
    assert f"({title}: " in learner.describe() and "alpha" in learner.describe()
    weights = learner.weights()
    assert weights["method"] == method and ("target_critic" in weights) == (method == "redq")
    assert weights["method_settings"] == learner.learner.settings.to_json()


@pytest.mark.parametrize("method", METHODS)
def test_a_shared_learner_restarts_where_it_stopped(method: str, tmp_path: Path) -> None:
    first = _shared(tmp_path, method, average_decay=0.9)
    _put(first, _rows(300))
    while first.updates < 5:
        first.train(0.01)
    cache = tmp_path / "cache"
    first.save(cache)
    saved = load_state(tmp_path / shared_learner.LEARNER_STATE_FILE)
    assert saved["method"] == method and saved["full"]["method"] == method
    again = _shared(tmp_path, method, average_decay=0.9)
    exact, kept = again.restore(saved, cache)
    assert exact and kept == 300 and again.updates == first.updates
    assert again.learner.critic_updates == first.learner.critic_updates
    assert again.learner.rows_seen == 300
    assert _same(again.learner.critic, first.learner.critic)
    assert _same(again.average_actor, first.average_actor)
    # Other settings: the weights and the optimizers' averages are kept.
    changed = _shared(tmp_path / "c", method, settings=_tiny(method, critic_lr=5e-4))
    assert changed.restore(saved, cache) == (False, 300)
    assert changed.optimizers_carried and changed.updates == first.updates
    assert _same(changed.learner.critic, first.learner.critic)
    # A QR-SAC learner's saved state is refused with a clear message, and the other way round.
    plain = SharedLearner(_config(), OBS, tmp_path / "q", batch_size=32, capacity=500)
    (tmp_path / "q").mkdir()
    plain.save()
    qrsac = load_state(tmp_path / "q" / shared_learner.LEARNER_STATE_FILE)
    with pytest.raises(MethodError, match="learns by QR-SAC"):
        _shared(tmp_path / "x", method).restore(qrsac)
    other = "redq" if method == "crossq" else "crossq"
    with pytest.raises(MethodError, match="learns by"):
        _shared(tmp_path / "y", other).restore(saved)


def test_what_cannot_work_is_refused_by_the_shared_learner(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="plain layers"):
        _shared(tmp_path, "crossq", network="simba-v1")
    with pytest.raises(ValueError, match="needs its REDQ settings"):
        SharedLearner(_config(), OBS, tmp_path, method="redq")
    with pytest.raises(ValueError, match="needs its CrossQ settings"):
        SharedLearner(_config(), OBS, tmp_path, method="crossq", method_settings=_tiny("redq"))
    with pytest.raises(ValueError, match="for a CrossQ or REDQ learner"):
        SharedLearner(_config(), OBS, tmp_path, method_settings=_tiny("redq"))
    with pytest.raises(ValueError, match="TQC recipe"):
        SharedLearner(
            _config(TQC), OBS, tmp_path, method="redq", method_settings=_tiny("redq")
        )
    # Its own rule waits for learning_starts rows in the replay: a smaller replay would
    # never let it learn, whatever this learner's own warm-up.
    for method in METHODS:
        with pytest.raises(ValueError, match="would never learn"):
            _shared(tmp_path, method, settings=_tiny(method, learning_starts=2_001))
        assert _shared(tmp_path, method, settings=_tiny(method, learning_starts=2_000)) is not None
    # A critic warm-up works (only the critics learn), as for QR-SAC.
    learner = _shared(tmp_path, "redq", critic_warmup_updates=3)
    _put(learner, _rows(200))
    learner.train(0.5)
    assert learner.critic_warmup_left == 0 and learner.learner.critic_updates >= 3


def test_the_learner_tool_starts_a_crossq_or_redq_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_tool("shared_learner_tool_crossq_redq", "shared_learner.py")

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
    recipe = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
    for method in METHODS:
        root = tmp_path / method
        settings_file = root / SETTINGS_FILES[method]
        write_settings_file(settings_file, _tiny(method))
        command = [
            "--run", str(root), "--config", recipe, "--device", "cpu", "--batch", "32",
            "--capacity", "1000", "--method", method, "--method-settings", str(settings_file),
            "--lean-update",
        ]  # fmt: skip
        assert tool.main(command) == 0
        assert built[-1].method == method and built[-1].batch_size == 32
        console = (root / shared_learner.LEARNER_LOG_FILE).read_text(encoding="utf-8")
        title = "CrossQ" if method == "crossq" else "REDQ"
        assert f"Method: {title}, experimental (one 15-minute trial so far)" in console
        assert "lean and fast update options are QR-SAC's and do nothing here" in console
        saved = load_state(root / shared_learner.LEARNER_STATE_FILE)
        assert saved["method"] == method
    base = ["--run", str(tmp_path / "z"), "--config", recipe, "--device", "cpu"]
    assert tool.main([*base, "--method", "crossq"]) == 2  # no settings file
    assert tool.main([*base, "--method-settings", str(settings_file)]) == 2  # QR-SAC


# --------------------------------------------------------------------------------------
# A car of such a league
# --------------------------------------------------------------------------------------

STEPS_PER_LAP = 4


class _Game:
    """A short in-memory race with the recipe's number of inputs."""

    def __init__(self, project_config: Any, dim: int) -> None:
        initial = MockResearchEnvironment(project_config).reset()
        self.dim = dim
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
        return self.dim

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
        return ResetResult(self.rng.normal(size=self.dim).astype(np.float32), self.frame,
                           self.projection)  # fmt: skip

    def step(self, requested: Action) -> EnvironmentStep:
        self.requested.append(requested.as_tuple())
        self.lap_steps += 1
        terminal = self.lap_steps == STEPS_PER_LAP
        self.frame = dataclasses.replace(
            self.frame, sequence=self.frame.sequence + 1, finished=terminal,
            race_time_ms=55_000 if terminal else 10 + 50 * self.lap_steps,
        )  # fmt: skip
        return EnvironmentStep(
            observation=self.rng.normal(size=self.dim).astype(np.float32), reward=0.1,
            terminated=terminal, truncated=False, executed_action=requested, frame=self.frame,
            projection=self.projection,
            reward_components=dict.fromkeys(REWARD_COMPONENTS, 0.0),
            reason="finish" if terminal else None, info={"needs_reset": False},
        )  # fmt: skip


@pytest.mark.parametrize("method", METHODS)
def test_a_qrsac_car_drives_the_learners_driver_and_sends_its_rows(
    method: str, tmp_path: Path, project_config: Any
) -> None:
    config = _config(small=False)  # the recipe as a league's cars have it (256 x 256)
    dim = observation_dim_for(config)
    learner = SharedLearner(
        config, dim, tmp_path / "league", batch_size=32, capacity=1_000, method=method,
        method_settings=_tiny(method),
    )  # fmt: skip
    with torch.no_grad():
        for parameter in learner.learner.actor.parameters():
            parameter.add_(0.01)  # not the car's own start
    server = learner.serve()
    try:
        learner.publish()
        trainer = forever.ForeverTrainer.open(
            config,
            forever.ForeverSettings(
                run_root=tmp_path / "car", eval_every_episodes=2, eval_laps_per_side=1,
                critic_warmup_updates=0, save_every_episodes=1, rollback_enabled=False,
            ),
            source_path=None, expected_source_sha256=None, fresh=True, log=lambda _line: None,
        )  # fmt: skip
        trainer.remote = RemoteLearnerLink(
            tmp_path / "league", "lg-m01", address=(server.host, server.port)
        )
        trainer.run(
            _Game(project_config, dim), stop_requested=lambda: trainer.counters.eval_blocks >= 1
        )
        assert trainer.counters.training_episodes == 2
        assert _same(trainer.learner.actor, learner.learner.actor)
        deadline = time.monotonic() + 5.0
        while learner.rows < 2 * STEPS_PER_LAP and time.monotonic() < deadline:
            learner.ingest()
            time.sleep(0.01)
        # The rows the car drove reach the learner, with the recipe's steps per row.
        assert learner.rows >= 2 * STEPS_PER_LAP and learner.learner.rows_seen == learner.rows
        assert int(learner.replay.n_steps[: learner.replay.size].max()) <= config.algorithm.n_step
        # Its champion is an ordinary QR-SAC driver: the tools that read drivers take it.
        saved = load_state(tmp_path / "car" / forever.CHAMPION_ACTOR_FILE)
        assert "method" not in saved and saved["hidden_sizes"] == [256, 256]
    finally:
        server.close()


# --------------------------------------------------------------------------------------
# The trainer tool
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


@pytest.mark.parametrize("method", METHODS)
def test_the_trainer_creates_and_starts_a_league_of_the_method(
    method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, f"train_forever_{method}_league")
    runs = tmp_path / "runs"
    args = _league_args(tool, tmp_path, method, "--learner-method", method, "--learner-lean")
    league = tool.create_league(runs / method, args)
    shared = league.shared_learner
    assert shared is not None and shared.method == method
    assert shared.method_config == f"configs/{method}/league.toml" and shared.iqn_config == ""
    # The method's own batch (the papers' 256); the extra randomness until a champion stays.
    assert shared.batch_size == 256 and shared.explore_until_champion
    # The cars get the usual recipe: they are QR-SAC cars.
    assert {member.config for member in league.members} == {
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    }  # fmt: skip
    frozen = load_settings_file(method, runs / method / SETTINGS_FILES[method])
    assert frozen == load_settings_file(method, ROOT / DEFAULT_CONFIGS[method])
    record = json.loads((runs / method / "run.json").read_text(encoding="utf-8"))
    assert record["league"]["shared_learner"]["method"] == method
    assert "iqn_config" not in record["league"]["shared_learner"]
    assert tool.read_league_spec(runs / method / "run.json") == league
    command = tool.shared_learner_command(runs / method, league, None, None)
    assert command[command.index("--method") + 1] == method
    assert command[command.index("--batch") + 1] == "256" and "--explore" in command
    settings_at = command[command.index("--method-settings") + 1]
    assert settings_at.endswith(f"/runs/{method}/{SETTINGS_FILES[method]}") or settings_at == str(
        runs / method / SETTINGS_FILES[method]
    )
    assert "--iqn-settings" not in command
    # Asked for, the league's batch is the one asked for; scouts and practice go with it.
    asked = _league_args(
        tool, tmp_path, f"{method}-b", "--learner-method", method, "--learner-batch", "1024",
        "--learner-scouts", "1", "--learner-practice",
    )  # fmt: skip
    other = tool.create_league(runs / f"{method}-b", asked).shared_learner
    assert other is not None and other.batch_size == 1024 and other.scouts == 1
    # A second stage continues the first league's learner; a QR-SAC league may not.
    (runs / method / shared_learner.LEARNER_STATE_FILE).write_bytes(b"learner")
    onward = _league_args(tool, tmp_path, f"{method}-c", "--learner-method", method)
    onward.fresh, onward.source_run = False, method
    assert tool.create_league(runs / f"{method}-c", onward).source_run == method
    title = "CrossQ" if method == "crossq" else "REDQ"
    plain = _league_args(tool, tmp_path, "plain-c")
    plain.fresh, plain.source_run = False, method
    with pytest.raises(SystemExit, match=f"is a {title} league; a QR-SAC league cannot"):
        tool.create_league(runs / "plain-c", plain)
    other_method = "redq" if method == "crossq" else "crossq"
    crossed = _league_args(tool, tmp_path, "crossed", "--learner-method", other_method)
    crossed.fresh, crossed.source_run = False, method
    with pytest.raises(SystemExit, match="continues only another"):
        tool.create_league(runs / "crossed", crossed)


def test_a_crossq_or_redq_league_refuses_what_it_cannot_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_crossq_redq_refusals")
    runs = tmp_path / "runs"
    for extra, words in (
        (["--learner-method", "crossq", "--gym-network", "simba-v1"], "plain layers"),
        (["--learner-method", "redq", "--league-config", str(TQC)], "TQC recipe"),
        (["--crossq-config", str(CROSSQ_FILE)], "--crossq-config is for --learner-method"),
        (["--learner-method", "crossq", "--redq-config", str(REDQ_FILE)], "--redq-config is"),
    ):
        args = _league_args(tool, tmp_path, "r", *extra)
        with pytest.raises(SystemExit, match=words):
            tool.create_league(runs / "r", args)
    args = _league_args(tool, tmp_path, "r", "--learner-method", "redq")
    args.fresh = False
    with pytest.raises(SystemExit, match="starts --fresh"):
        tool.create_league(runs / "r", args)
    args = tool.build_parser().parse_args(
        ["train", "--run-name", "r", "--league-members", "4", "--learner-method", "crossq"]
    )
    with pytest.raises(SystemExit, match="shared learner"):
        tool.actor_critic_league_settings(args)
    # A replay smaller than the rows the method waits for before it learns (5,000 by its
    # settings file): it would never learn, so the league is refused before it is recorded.
    args = _league_args(
        tool, tmp_path, "r", "--learner-method", "crossq", "--learner-replay-rows", "4000"
    )
    with pytest.raises(SystemExit, match="would never learn"):
        tool.create_league(runs / "r", args)
    assert not (runs / "r").exists()  # nothing was written for a refused league
    # The league record knows the methods; an old record reads as QR-SAC.
    spec = SharedLearnerSpec(method="redq", method_config="configs/redq/league.toml")
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert SharedLearnerSpec.from_json({"method": "sarsa"}).method == "qrsac"  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="experimental 'crossq', 'redq' or 'ppo'"):
        SharedLearnerSpec(method="dqn")
    with pytest.raises(ValueError, match="CrossQ, REDQ or PPO settings are for"):
        SharedLearnerSpec(method="iqn", method_config="configs/redq/league.toml")
    league = LeagueSpec(members=(), shared_learner=spec)
    assert tool.league_method(league) == "redq"
