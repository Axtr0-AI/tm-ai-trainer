"""PPO for a league with one shared learner (algorithms/ppo.py): its pieces, and its place in
the league (shared learner, cars, trainer tool, learner tool, control panel) next to an
unchanged QR-SAC. Everything runs on the processor, with small networks."""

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

import tmrl_speedrun  # noqa: E402
import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.algorithms.ppo import (  # noqa: E402
    PPO_FIELDS,
    PPOBatch,
    PPOError,
    PPOLearner,
    PPORollout,
    PPOSettings,
    gae,
    load_settings_file,
    log_probability,
    pedal_indices,
    recipe_problems,
    settings_in,
    write_settings_file,
)
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.environment import (  # noqa: E402
    EnvironmentStep,
    MockResearchEnvironment,
    ResetResult,
)
from tmrl_speedrun.forever_league import LeagueSpec, SharedLearnerSpec  # noqa: E402
from tmrl_speedrun.forever_training import ReplayRow, _new_learner  # noqa: E402
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    LearnerServer,
    RemoteLearnerLink,
    RowSpool,
    SharedLearner,
    read_chunk,
)
from tmrl_speedrun.types import Action  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBS = 136
RECIPE = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
PPO_FILE = ROOT / "configs" / "ppo" / "ppo.toml"
STEPS_PER_LAP = 4


def test_this_copy_is_the_one_under_test() -> None:
    assert Path(tmrl_speedrun.__file__).resolve().is_relative_to(ROOT / "src")


def _tiny(**changes: Any) -> PPOSettings:
    """Small batches and a small value network, otherwise the default settings."""

    values: dict[str, Any] = {
        "rollout_rows": 256,
        "minibatch_rows": 64,
        "epochs": 4,
        "value_sizes": (32, 32),
    }
    values.update(changes)
    return PPOSettings(**values)


def _config(hidden: tuple[int, ...] = (32, 32)) -> Any:
    """The GPU league's short recipe on the TMRL-TRAIN line, with a small driver."""

    config = load_config(RECIPE)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=dataclasses.replace(config.algorithm, device="cpu", hidden_sizes=hidden),
    )


def _components() -> dict[str, float]:
    return dict.fromkeys(REWARD_COMPONENTS, 0.0)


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


def _driven_rows(
    learner: PPOLearner, count: int, *, version: int, seed: int = 0, race: int = 50
) -> list[ReplayRow]:
    """Rows a PPO car sends: each action drawn from ``learner``'s driver, with its
    log-probability, steering before squashing, and the driver's version. A race ends
    every ``race`` rows; each row's next state is the next row's state."""

    rng = np.random.default_rng(seed)
    states = rng.normal(size=(count + 1, learner.observation_dim)).astype(np.float32)
    rows = []
    for index in range(count):
        command = learner.act(states[index])
        rows.append(
            ReplayRow(
                observation=states[index],
                action=tuple(float(value) for value in command),
                reward=float(command[0]),
                next_observation=states[index + 1],
                terminated=index % race == race - 1,
                truncated=False,
                components=_components(),
                n_steps=1,
                log_prob=learner.last_log_prob,
                driver_version=version,
                steering_latent=learner.last_steering_latent,
            )
        )
    return rows


def _packed(rows: list[ReplayRow]) -> bytes:
    spool = RowSpool()
    spool.add(rows)
    packed = spool.take()
    assert packed is not None
    return packed


def _shared(root: Path, settings: PPOSettings, **options: Any) -> SharedLearner:
    return SharedLearner(
        _config(), OBS, root, method="ppo", ppo_settings=settings, **options
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


def test_the_defaults_are_the_usual_ppo_ones_and_the_file_says_the_same() -> None:
    settings = PPOSettings()
    # The PPO paper's MuJoCo settings (Schulman et al. 2017, table 3).
    assert (settings.epochs, settings.clip, settings.gamma, settings.gae_lambda) == (
        10, 0.2, 0.99, 0.95,
    )  # fmt: skip
    assert settings.policy_lr == settings.value_lr == 3e-4
    # CleanRL's and Stable-Baselines3's defaults where the paper says nothing.
    assert (settings.max_grad_norm, settings.adam_epsilon, settings.value_loss_weight) == (
        0.5, 1e-5, 0.5,
    )  # fmt: skip
    assert (settings.entropy_steering, settings.entropy_pedals, settings.target_kl) == (
        0.0, 0.01, 0.0,
    )  # fmt: skip
    assert (settings.rollout_rows, settings.minibatch_rows, settings.max_version_lag) == (
        8192, 512, 1,
    )  # fmt: skip
    assert PPOSettings.from_toml(PPO_FILE) == settings
    assert PPOSettings.from_json(settings.to_json()) == settings
    assert PPOSettings.from_json({"clip": 0.2, "value_sizes": [256, 256]}) == settings
    assert PPOSettings(gamma=1).fingerprint() == PPOSettings(gamma=1.0).fingerprint()


def test_bad_settings_are_refused_with_a_reason(tmp_path: Path) -> None:
    for changes, words in (
        ({"clip": 0.0}, "clip must be above 0"),
        ({"rollout_rows": 100}, "rollout_rows must be from 256"),
        ({"minibatch_rows": 9000}, "cannot be more than rollout_rows"),
        ({"gae_lambda": 1.5}, "gae_lambda must be at least 0"),
        ({"value_sizes": ()}, "value_sizes"),
        ({"epochs": True}, "epochs must be a whole number"),
        ({"max_version_lag": 11}, "max_version_lag must be from 0 to 10"),
    ):
        with pytest.raises(PPOError, match=words):
            PPOSettings(**changes)
    with pytest.raises(PPOError, match="unknown PPO setting"):
        PPOSettings.from_json({"learning_rate": 1e-3})
    twice = tmp_path / "twice.toml"
    twice.write_text("[a]\nclip = 0.2\n[b]\nclip = 0.1\n", encoding="utf-8")
    with pytest.raises(PPOError, match="given twice"):
        load_settings_file(twice)
    frozen = tmp_path / "ppo-settings.json"
    write_settings_file(frozen, _tiny())
    assert load_settings_file(frozen) == _tiny()


def test_a_recipe_must_have_the_driver_ppo_learns() -> None:
    from types import SimpleNamespace

    config = _config()
    assert recipe_problems(config) == []
    guarded = SimpleNamespace(
        algorithm=config.algorithm, policy_guard="a guard", replay=config.replay
    )
    assert any("policy_guard" in words for words in recipe_problems(guarded))
    three = SimpleNamespace(
        algorithm=dataclasses.replace(config.algorithm, pedal_modes=3),
        policy_guard=None,
        replay=config.replay,
    )
    assert any("four-pedal-mode" in words for words in recipe_problems(three))


# --------------------------------------------------------------------------------------
# Probabilities and advantages
# --------------------------------------------------------------------------------------


def test_gae_on_a_small_known_example() -> None:
    # Two pieces: rows 0-2 end with the race (row 2 terminated), row 3 is a piece of its own
    # that was cut without the race ending (its next state's value stands in).
    rewards = [1.0, 2.0, 3.0, 4.0]
    values = [0.5, 1.0, 1.5, 2.0]
    next_values = [1.0, 1.5, 9.0, 3.0]  # 9.0 is after a finish: never used
    terminated = [False, False, True, False]
    ends = [False, False, True, True]
    advantages, returns = gae(
        rewards, values, next_values, terminated, ends, gamma=0.5, lam=0.5
    )  # fmt: skip
    # Worked by hand: delta = r + gamma (1 - done) V(next) - V, A = delta + gamma lam A'.
    assert advantages.tolist() == pytest.approx([1.53125, 2.125, 1.5, 3.5])
    assert returns.tolist() == pytest.approx([2.03125, 3.125, 3.0, 5.5])
    # lambda 1, gamma 1: the reward to the race's end (each next state's value is the next
    # row's); lambda 0: one-step differences.
    _whole, to_end = gae([1.0, 2.0, 3.0], [0.5, 0.25, 0.1], [0.25, 0.1, 9.0], [0, 0, 1],
                         [0, 0, 1], gamma=1.0, lam=1.0)  # fmt: skip
    assert to_end.tolist() == pytest.approx([6.0, 5.0, 3.0])
    one, _returns = gae([1.0, 2.0], [0.5, 0.5], [2.0, 2.0], [0, 0], [0, 1], gamma=0.9, lam=0.0)
    assert one.tolist() == pytest.approx([1.0 + 0.9 * 2.0 - 0.5, 2.0 + 0.9 * 2.0 - 0.5])
    with pytest.raises(PPOError, match="one value of each kind"):
        gae([1.0], [0.0, 1.0], [0.0], [0], [1], gamma=0.9, lam=0.9)


def test_the_car_and_the_learner_agree_on_every_log_probability() -> None:
    from tmrl_speedrun.episodic_ppo import joint_log_prob

    car = PPOLearner(OBS, _tiny(), _config().algorithm, seed=3)
    learner = PPOLearner(OBS, _tiny(), _config().algorithm, seed=99)
    learner.actor.load_state_dict(car.actor.state_dict())
    rows = _driven_rows(car, 200, version=1)
    chunk = read_chunk(_packed(rows))
    assert set(PPO_FIELDS) <= set(chunk)
    rollout = PPORollout(_tiny(), OBS)
    assert rollout.add(chunk, driver_version=1) == (200, 0, 0)
    batch = rollout.take()
    sent = torch.as_tensor(batch.log_probs)
    worked_out = learner.log_probabilities(batch)
    assert torch.allclose(worked_out, sent, atol=1e-5, rtol=0.0)
    # The squashed steering the car drove is tanh of the steering it sent before squashing.
    assert np.allclose(np.tanh(batch.steering_latents), batch.actions[:, 0], atol=1e-6)
    # The same probability as the isolated PPO module's (episodic_ppo.py) and as a normal
    # distribution's own, with the tanh correction.
    observations = torch.as_tensor(batch.observations)
    latent = torch.as_tensor(batch.steering_latents).view(-1, 1)
    pedal = torch.as_tensor(pedal_indices(batch.actions)).view(-1, 1)
    with torch.no_grad():
        mean, log_std, logits = learner.actor.parameters_for_distribution(observations)
        theirs = joint_log_prob(mean, log_std, logits, latent, pedal)
        # By hand, in double precision: a normal density, less log(1 - tanh^2), plus the
        # pedal mode's log-probability.
        x = latent.double()
        normal = torch.distributions.Normal(mean.double(), log_std.double().exp()).log_prob(x)
        squash = torch.log1p(-torch.tanh(x).square())
        pedals = torch.log_softmax(logits.double(), -1).gather(1, pedal)
        by_hand = (normal - squash + pedals).squeeze(1)
        ours = log_probability(mean, log_std, logits, latent, pedal)
    assert torch.allclose(ours, theirs, atol=1e-5, rtol=0.0)
    assert torch.allclose(ours.double(), by_hand, atol=1e-4, rtol=0.0)
    # Pedal modes map back as the hybrid driver drew them: coast, gas, brake, both.
    assert pedal_indices([[0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1]]).tolist() == [0, 1, 2, 3]


def test_a_few_updates_on_a_fake_batch_move_the_driver_the_right_way() -> None:
    """Rewards that pay for steering right and for gas: after one update the driver steers
    more to the right and presses the gas more often, on the same states."""

    torch.manual_seed(0)
    settings = _tiny(rollout_rows=512, epochs=8, minibatch_rows=128)
    learner = PPOLearner(8, settings, _config().algorithm, seed=5)
    rng = np.random.default_rng(1)
    states = rng.normal(size=(512, 8)).astype(np.float32)
    commands, log_probs, latents = [], [], []
    for state in states:
        commands.append(learner.act(state))
        log_probs.append(learner.last_log_prob)
        latents.append(learner.last_steering_latent)
    actions = np.asarray(commands, dtype=np.float32)
    rewards = (np.asarray(latents) > 0).astype(np.float32) + (pedal_indices(actions) == 1)
    batch = PPOBatch(
        observations=states, next_observations=states, actions=actions,
        steering_latents=np.asarray(latents, dtype=np.float32),
        log_probs=np.asarray(log_probs, dtype=np.float32), rewards=rewards.astype(np.float32),
        terminated=np.ones(512, dtype=np.bool_), ends=np.ones(512, dtype=np.bool_),
        driver_versions=np.ones(512, dtype=np.int64),
    )  # fmt: skip

    def driver() -> tuple[float, float]:
        with torch.no_grad():
            mean, _log_std, logits = learner.actor.parameters_for_distribution(
                torch.as_tensor(states)
            )
            return float(mean.mean()), float(torch.softmax(logits, -1)[:, 1].mean())

    steer_before, gas_before = driver()
    before = learner.log_probabilities(batch)
    metrics = learner.learn(batch, driver_version=1)
    after = learner.log_probabilities(batch)
    steer_after, gas_after = driver()
    assert steer_after > steer_before + 0.05 and gas_after > gas_before + 0.02
    paid = torch.as_tensor(rewards >= 1.0)
    assert float((after - before)[paid].mean()) > 0 > float((after - before)[~paid].mean())
    # The car and the learner drew with the same driver; every row is the newest driver's.
    assert metrics.fresh_log_prob_gap < 1e-4 and metrics.lagged_share == 0.0
    assert metrics.epochs_done == 8 and metrics.minibatch_updates == 8 * 4
    assert learner.updates == 32 and learner.iterations == 1 and learner.rows_learned == 512
    assert metrics.approx_kl > 0 and 0 <= metrics.clip_fraction <= 1
    assert all(
        math.isfinite(value) for value in (metrics.policy_loss, metrics.critic_loss, metrics.q_mean)
    )
    # An early stop on the driver's move: the first pass already moves it further than this.
    early = PPOLearner(8, dataclasses.replace(settings, target_kl=1e-9), _config().algorithm)
    assert early.learn(batch, driver_version=1).epochs_done == 1


def test_an_update_whose_numbers_stop_being_numbers_is_undone() -> None:
    learner = PPOLearner(8, _tiny(), _config().algorithm, seed=2)
    rng = np.random.default_rng(3)
    states = rng.normal(size=(64, 8)).astype(np.float32)
    batch = PPOBatch(
        observations=states, next_observations=states,
        actions=np.tile(np.asarray([0.0, 1.0, 0.0], dtype=np.float32), (64, 1)),
        steering_latents=np.zeros(64, dtype=np.float32),
        log_probs=np.full(64, -1e30, dtype=np.float32),  # an absurd probability
        rewards=np.ones(64, dtype=np.float32), terminated=np.ones(64, dtype=np.bool_),
        ends=np.ones(64, dtype=np.bool_), driver_versions=np.ones(64, dtype=np.int64),
    )  # fmt: skip
    before = {key: value.clone() for key, value in learner.actor.state_dict().items()}
    metrics = learner.learn(batch, driver_version=1)
    assert metrics.actor_update_rolled_back and metrics.minibatch_updates == 0
    assert learner.updates == 0 and learner.iterations == 0
    for key, value in learner.actor.state_dict().items():
        assert torch.equal(value, before[key])


# --------------------------------------------------------------------------------------
# Rows from old drivers
# --------------------------------------------------------------------------------------


def test_rows_from_a_driver_too_old_are_dropped_and_counted() -> None:
    car = PPOLearner(OBS, _tiny(), _config().algorithm, seed=4)
    rows = _driven_rows(car, 7, version=0, race=100)
    versions = [3, 3, 4, 5, 5, 6, 5]  # 6: newer than any driver yet, which no car can have
    rows = [
        dataclasses.replace(row, driver_version=version)
        for row, version in zip(rows, versions, strict=True)
    ]
    chunk = read_chunk(_packed(rows))
    rollout = PPORollout(_tiny(), OBS)
    # Driver 5 is the newest and one version back is allowed: versions 4 and 5 are kept.
    assert rollout.add(chunk, driver_version=5) == (4, 3, 0)
    batch = rollout.take()
    assert batch.driver_versions.tolist() == [4, 5, 5, 5]
    # A piece of race ends before each row left out: rows 2-4 are one piece, row 6 another.
    assert batch.ends.tolist() == [False, False, True, True]
    assert rollout.rows == 0
    # With no lag allowed only the newest driver's rows count.
    strict = PPORollout(_tiny(max_version_lag=0), OBS)
    assert strict.add(chunk, driver_version=5) == (3, 4, 0)
    # Rows holding something that is not a number, and a chunk without probabilities (a car
    # that does not drive for PPO), are not used either.
    broken = dict(chunk)
    broken["rewards"] = chunk["rewards"].copy()
    broken["rewards"][3] = np.nan
    assert rollout.add(broken, driver_version=5) == (3, 3, 1)
    plain = {name: value for name, value in chunk.items() if name not in PPO_FIELDS}
    assert rollout.add(plain, driver_version=5) == (0, 0, 7)
    # Where the next row does not start where this one ended, a piece ends too.
    jumped = dict(chunk)
    jumped["driver_versions"] = np.full(7, 5)
    jumped["observations"] = chunk["observations"].copy()
    jumped["observations"][4] += 1.0
    fresh = PPORollout(_tiny(), OBS)
    fresh.add(jumped, driver_version=5)
    assert fresh.take().ends.tolist() == [False, False, False, True, False, False, True]


def test_the_shared_learner_learns_only_from_the_newest_drivers(tmp_path: Path) -> None:
    settings = _tiny()
    learner = _shared(tmp_path, settings)
    assert learner.batch_size == 64 and learner.finished is None and learner.replay.capacity == 1
    server = learner.serve()
    car_link = RemoteLearnerLink(tmp_path, "lg-m01")
    try:
        learner.publish()  # version 1, as a league's learner does when it starts
        car = PPOLearner(OBS, settings, _config().algorithm, seed=8)
        assert car_link.sync(car) and car_link.version == 1
        car_link.send(_driven_rows(car, 300, version=car_link.version))
        assert car_link.flush(finished=True, lap_ms=15_500)
        assert _wait(lambda: len(server._chunks) == 1)
        assert learner.ingest() == 300 and learner.rollout.rows == 300
        assert learner.finished_laps == 1 and learner.fastest_lap_ms == 15_500
        # A full batch: one update of a few passes, the batch thrown away, driver 2 out.
        steps = learner.train(0.25)
        assert steps == settings.epochs * 5 == learner.updates  # 300 rows in 5 steps a pass
        assert learner.version == 2 and learner.rollout.rows == 0
        assert learner.learner.iterations == 1 and learner.train(0.25) == 0
        # Rows of driver 1 are one version old: kept. After driver 3, they are stale.
        car_link.send(_driven_rows(car, 40, version=1, seed=1))
        car_link.flush()
        assert _wait(lambda: len(server._chunks) == 1)
        learner.ingest()
        assert learner.rollout.rows == 40 and learner.stale_rows == 0
        learner.publish()
        car_link.send(_driven_rows(car, 30, version=1, seed=2))
        car_link.send(_driven_rows(car, 20, version=3, seed=3))
        car_link.flush()
        assert _wait(lambda: len(server._chunks) == 1)
        learner.ingest()
        assert learner.rollout.rows == 60 and learner.stale_rows == 30
        # A QR-SAC car's rows (no probabilities) are not learned from.
        plain = _driven_rows(car, 10, version=3, seed=4)
        car_link.send([dataclasses.replace(row, log_prob=None) for row in plain])
        car_link.flush()
        assert _wait(lambda: len(server._chunks) == 1)
        learner.ingest()
        assert learner.rollout.rows == 60 and learner.unusable_rows == 10
        learner.write_status(running=True)
        status = shared_learner.read_learner_status(tmp_path)
        assert status is not None and status["method"] == "ppo"
        assert (status["stale_rows"], status["unusable_rows"], status["iterations"]) == (30, 10, 1)
        assert status["replay_rows"] == 60 and status["actor_version"] == 3
        assert status["critic_loss"] is not None and status["approx_kl"] is not None
        assert "PPO" in learner.describe() and "30 stale dropped" in learner.describe()
    finally:
        car_link.close()
        server.close()


# --------------------------------------------------------------------------------------
# Saving and restarting
# --------------------------------------------------------------------------------------


def _batch_of(learner: PPOLearner, count: int, seed: int = 0) -> PPOBatch:
    rollout = PPORollout(learner.settings, learner.observation_dim)
    rollout.add(read_chunk(_packed(_driven_rows(learner, count, version=1, seed=seed))), 1)
    return rollout.take()


def test_a_ppo_learner_saves_and_loads_everything(tmp_path: Path) -> None:
    first = PPOLearner(OBS, _tiny(), _config().algorithm, seed=1)
    first.learn(_batch_of(first, 256), driver_version=1)
    path = tmp_path / "state.pt"
    torch.save(first.state_dict(), path)
    state = load_state(path)  # the loader that runs no code reads it
    again = PPOLearner(OBS, _tiny(), _config().algorithm, seed=77)
    again.load_state_dict(state)
    assert (again.updates, again.iterations, again.rows_learned) == (16, 1, 256)
    for ours, theirs in zip(again.actor.parameters(), first.actor.parameters(), strict=True):
        assert torch.equal(ours, theirs)
    for ours, theirs in zip(again.value.parameters(), first.value.parameters(), strict=True):
        assert torch.equal(ours, theirs)
    # The optimiser and the random streams came back too: the next update is the same.
    batch = _batch_of(first, 256, seed=5)
    first.learn(batch, driver_version=2)
    again.learn(batch, driver_version=2)
    for ours, theirs in zip(again.actor.parameters(), first.actor.parameters(), strict=True):
        assert torch.equal(ours, theirs)
    assert settings_in(state) == _tiny()
    with pytest.raises(PPOError, match="other PPO settings"):
        PPOLearner(OBS, _tiny(clip=0.3), _config().algorithm).load_state_dict(state)
    with pytest.raises(PPOError, match="another number of inputs"):
        PPOLearner(OBS + 1, _tiny(), _config().algorithm).load_state_dict(state)
    qrsac = _new_learner(_config(), OBS).state_dict()
    with pytest.raises(PPOError, match="not a PPO one"):
        PPOLearner(OBS, _tiny(), _config().algorithm).load_weights(qrsac)


def test_a_shared_ppo_learner_restarts_where_it_stopped(tmp_path: Path) -> None:
    settings = _tiny()
    first = _shared(tmp_path, settings)
    server = first.serve()
    try:
        first.publish()
        first.rollout.add(read_chunk(_packed(_driven_rows(first.learner, 256, version=1))), 1)
        first.rows += 256
        first.train(0.25)
        assert first.version == 2
        first.save()
    finally:
        server.close()
    saved = load_state(tmp_path / shared_learner.LEARNER_STATE_FILE)
    assert saved["method"] == "ppo" and saved["full"]["method"] == "ppo"
    assert saved["driver_version"] == 2 and settings_in(saved) == settings
    again = _shared(tmp_path, settings)
    exact, kept = again.restore(saved)
    assert exact and kept == 0
    assert (again.version, again.updates, again.rows) == (2, first.updates, 256)
    for ours, theirs in zip(
        again.learner.actor.parameters(), first.learner.actor.parameters(), strict=True
    ):
        assert torch.equal(ours, theirs)
    again.publish()
    assert again.version == 3  # versions go on counting, so no car's old rows look new
    # Other PPO settings: the driver, the value network and the optimiser's averages stay.
    changed = _shared(tmp_path / "c", _tiny(clip=0.3))
    assert changed.restore(saved) == (False, 0)
    assert changed.optimizers_carried and changed.version == 2
    # A QR-SAC learner's save is refused with a clear message.
    (tmp_path / "q").mkdir()
    plain = SharedLearner(_config(), OBS, tmp_path / "q", batch_size=64, capacity=500)
    plain.save()
    qrsac = load_state(tmp_path / "q" / shared_learner.LEARNER_STATE_FILE)
    with pytest.raises(PPOError, match="not a PPO one"):
        _shared(tmp_path / "x", settings).restore(qrsac)


def test_qrsac_only_options_are_refused_for_a_ppo_learner(tmp_path: Path) -> None:
    for options, words in (
        ({"explore_until_champion": True}, "random until a champion"),
        ({"critic_warmup_updates": 10}, "critic warm-up"),
        ({"network": "simba-v1"}, "plain layers"),
        ({"average_decay": 0.99}, "running average"),
        ({"replay_on_card": True}, "replay on the graphics card"),
        ({"lean_update": True}, "lean, fast or graph"),
        ({"graph_update": True}, "lean, fast or graph"),
    ):
        with pytest.raises(ValueError, match=words):
            _shared(tmp_path, _tiny(), **options)
    with pytest.raises(ValueError, match="needs its PPO settings"):
        SharedLearner(_config(), OBS, tmp_path, method="ppo")
    with pytest.raises(ValueError, match="learning method is one of qrsac, iqn, crossq, redq, ppo"):
        SharedLearner(_config(), OBS, tmp_path, method="a2c")


def test_qrsac_rows_and_drivers_are_as_they_were(tmp_path: Path) -> None:
    """A QR-SAC car's chunk has no PPO columns, and its learner publishes and saves the
    same things as before PPO existed."""

    row = ReplayRow(
        observation=np.zeros(OBS, dtype=np.float32), action=(0.0, 1.0, 0.0), reward=1.0,
        next_observation=np.zeros(OBS, dtype=np.float32), terminated=False, truncated=False,
        components=_components(), n_steps=5,
    )  # fmt: skip
    with np.load(io.BytesIO(_packed([row, row]))) as data:
        assert set(data.files) == set(shared_learner.CHUNK_FIELDS)
    assert set(read_chunk(_packed([row]))) == set(shared_learner.CHUNK_FIELDS)
    learner = SharedLearner(_config(), OBS, tmp_path, batch_size=64, capacity=500)
    assert learner.ppo is None and learner.rollout is None
    assert "method" not in learner.weights() and "driver_version" not in learner.weights()
    server = learner.serve()
    try:
        learner.publish()
        payload = torch.load(io.BytesIO(server._actor[1]), weights_only=False)
        assert set(payload) == {"version", "actor", "log_alpha", "updates", "metrics"}
    finally:
        server.close()


# --------------------------------------------------------------------------------------
# The car
# --------------------------------------------------------------------------------------


class _Game:
    """A short in-memory race with the recipe's number of inputs."""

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


def _ppo_car(tmp_path: Path, settings: PPOSettings, name: str = "car") -> Any:
    return forever.ForeverTrainer.open(
        _config(),
        forever.ForeverSettings(
            run_root=tmp_path / name, eval_every_episodes=2, eval_laps_per_side=1,
            critic_warmup_updates=0, save_every_episodes=1, rollback_enabled=False,
        ),
        source_path=None, expected_source_sha256=None, fresh=True, ppo=settings,
        log=lambda _line: None,
    )  # fmt: skip


def _driver_payload(settings: PPOSettings, version: int = 1) -> tuple[PPOLearner, bytes]:
    """What a PPO league's learner publishes."""

    shared = PPOLearner(OBS, settings, _config().algorithm, seed=11)
    with torch.no_grad():
        for parameter in shared.actor.parameters():
            parameter.add_(0.01)
    packed = io.BytesIO()
    torch.save(
        {
            "version": version, "actor": shared.actor.state_dict(),
            "log_alpha": math.log(settings.entropy_pedals), "updates": 40,
            "metrics": {"q_mean": 1.5, "critic_loss": 0.2}, "method": "ppo",
        },
        packed,
    )  # fmt: skip
    return shared, packed.getvalue()


def test_a_car_drives_the_published_driver_and_sends_rows_with_their_probabilities(
    tmp_path: Path, project_config: Any
) -> None:
    settings = _tiny(refresh_every_decisions=2)
    trainer = _ppo_car(tmp_path, settings)
    assert isinstance(trainer.learner, PPOLearner) and trainer.learner.observation_dim == OBS
    shared, packed = _driver_payload(settings, version=7)
    server = LearnerServer()
    syncs: list[int] = []
    try:
        server.set_actor(7, packed)
        trainer.remote = RemoteLearnerLink(
            tmp_path / "league", "lg-m01", address=(server.host, server.port)
        )
        sync = trainer.remote.sync
        trainer.remote.sync = lambda learner: (syncs.append(1), sync(learner))[1]  # type: ignore[method-assign]
        game = _Game(project_config)
        trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 1)
        assert trainer.counters.training_episodes == 2 and trainer.counters.eval_blocks == 1
        # It drives the learner's driver.
        for ours, theirs in zip(
            trainer.learner.actor.parameters(), shared.actor.parameters(), strict=True
        ):
            assert torch.equal(ours, theirs)
        # Each training race: a take at its start and one after 2 of its 4 decisions, its
        # rows sent before that take and at the race's end.
        assert len(syncs) >= 4
        assert _wait(lambda: len(server._chunks) >= 4)
        chunks = [read_chunk(chunk) for chunk, _finished in server.take_chunks()]
        assert len(chunks) == 4 and all(len(chunk["rewards"]) == 2 for chunk in chunks)
        # One row per decision of the two training races, none of the test laps (their
        # most likely actions are not drawn from the driver).
        rows = np.concatenate([chunk["n_steps"] for chunk in chunks])
        assert rows.tolist() == [1] * (2 * STEPS_PER_LAP)
        assert all(chunk["driver_versions"].tolist() == [7, 7] for chunk in chunks)
        # The learner works out the same probability as the car sent, for every row.
        rollout = PPORollout(settings, OBS)
        for chunk in chunks:
            assert rollout.add(chunk, driver_version=7)[0] == 2
        batch = rollout.take()
        assert torch.allclose(
            shared.log_probabilities(batch), torch.as_tensor(batch.log_probs), atol=1e-5, rtol=0
        )
        # A lap's four rows are one piece of race in two chunks; the last one is its end.
        assert batch.ends.tolist() == [False, True, False, True] * 2
        assert batch.terminated.tolist() == [False, False, False, True] * 2
        # The test laps drove the most likely actions; the champion is marked as PPO's and
        # is the QR-SAC driver network the recipe describes.
        assert trainer.champion_state["method"] == "ppo"
        saved = load_state(tmp_path / "car" / forever.CHAMPION_ACTOR_FILE)
        assert saved["method"] == "ppo" and settings_in(saved) == settings
        assert saved["hidden_sizes"] == [32, 32]
        driver = forever._ActorDriver(trainer.learner.actor)
        observation = np.zeros(OBS, dtype=np.float32)
        steady = trainer.learner.act(observation, deterministic=True)
        assert driver.act(observation).as_tuple() == pytest.approx(tuple(steady), abs=1e-6)
        status = trainer.status(running=False)
        assert status["entropy_alpha"] == pytest.approx(settings.entropy_pedals)
    finally:
        server.close()
    # Started again, it is the same PPO car; a QR-SAC start of it is refused.
    again = _ppo_car(tmp_path, settings)
    assert isinstance(again.learner, PPOLearner)
    with pytest.raises(forever.ForeverTrainingError, match="learns by ppo"):
        forever.ForeverTrainer.open(
            _config(), forever.ForeverSettings(run_root=tmp_path / "car"), source_path=None,
            expected_source_sha256=None, log=lambda _line: None,
        )  # fmt: skip


def test_tools_that_read_drivers_drive_a_ppo_champion_as_a_qrsac_one(tmp_path: Path) -> None:
    """A PPO driver is the recipe's QR-SAC driver network: the tools that time, replay and
    fine-tune drivers (compare_drivers.py, polish_driver.py) read it as one, and a QR-SAC
    learner built from the recipe drives it exactly the same."""

    trainer = _ppo_car(tmp_path, _tiny(), "board")
    with torch.no_grad():
        for parameter in trainer.learner.actor.parameters():
            parameter.add_(0.05)
    board = tmp_path / "league-best.pt"
    torch.save({"learner": trainer.learner.state_dict(), "record": {"time_ms": 1.0}}, board)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        compare = _load_tool("compare_drivers", "compare_drivers.py")
        polish = _load_tool("polish_driver_ppo", "polish_driver.py")
    finally:
        sys.path.remove(str(ROOT / "tools"))
    assert compare.driver_settings(board) is None  # not an IQN driver
    polish.refuse_iqn_driver(board)  # nor refused as one
    qrsac = _new_learner(_config(), OBS)
    qrsac.actor.load_state_dict(compare.actor_state(board))
    rng = np.random.default_rng(2)
    for _ in range(5):
        observation = rng.normal(size=OBS).astype(np.float32)
        ours = forever._ActorDriver(trainer.learner.actor).act(observation)
        assert forever._ActorDriver(qrsac.actor).act(observation) == ours


def test_ppo_cars_refuse_what_ppo_cannot_do(tmp_path: Path) -> None:
    settings = _tiny()
    with pytest.raises(forever.ForeverTrainingError, match="starts fresh"):
        forever.ForeverTrainer.open(
            _config(), forever.ForeverSettings(run_root=tmp_path / "s"),
            source_path=tmp_path / "x.pt", expected_source_sha256=None, ppo=settings,
        )  # fmt: skip
    with pytest.raises(forever.ForeverTrainingError, match="plain layers"):
        _new_learner(_config(), OBS, "simba-v1", None, settings)
    tool = _load_tool("train_forever_ppo_car", "train_forever.py")
    path = tmp_path / "ppo-settings.json"
    write_settings_file(path, settings)
    base = ["train", "--run-name", "car", "--ppo-settings", str(path)]
    for extra, words in (
        ([], "shared learner"),
        (["--remote-learner", "--scout"], "detours"),
        (["--remote-learner", "--start-tries", "0.2"], "random starts"),
        (["--remote-learner", "--remote-average-driver"], "averaged driver"),
        (["--remote-learner", "--iqn-settings", str(path)], "IQN or for PPO"),
        (["--remote-learner", "--noise-scout", "0.01"], "weight noise"),
    ):
        args = tool.build_parser().parse_args(base + extra)
        with pytest.raises(SystemExit, match=words):
            tool.car_ppo_settings(args)
    args = tool.build_parser().parse_args([*base, "--remote-learner"])
    assert tool.car_ppo_settings(args) == settings
    assert tool.car_ppo_settings(tool.build_parser().parse_args(["train"])) is None


# --------------------------------------------------------------------------------------
# The trainer tool, the learner tool and the league record
# --------------------------------------------------------------------------------------


class _Awake:
    """Stands in for the trainer's keep-awake lock: a test leaves this PC's sleep alone."""

    def start(self) -> str:
        return "Kept awake (test)."

    def stop(self) -> None:
        pass


def _league_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> Any:
    tool = _load_tool(name, "train_forever.py")
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    # A league started here neither keeps this PC awake nor depends on its free disk space.
    monkeypatch.setattr(tool, "KeepAwake", _Awake)
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: None)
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


def test_the_trainer_creates_and_starts_a_ppo_league(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_ppo_league")
    runs = tmp_path / "runs"
    args = _league_args(tool, tmp_path, "ppo", "--learner-method", "ppo")
    league = tool.create_league(runs / "ppo", args)
    shared = league.shared_learner
    assert shared is not None and shared.method == "ppo"
    assert shared.method_config == "configs/ppo/ppo.toml" and shared.iqn_config == ""
    # PPO's rows per step, and no QR-SAC exploring until a champion or replay switches.
    assert shared.batch_size == 512 and not shared.explore_until_champion
    assert not (shared.lean_update or shared.fast_update or shared.replay_on_card)
    # The cars drive the usual GPU league recipe; PPO teaches its driver.
    assert {member.config for member in league.members} == {
        "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    }
    assert load_settings_file(runs / "ppo" / "ppo-settings.json") == PPOSettings.from_toml(PPO_FILE)
    record = json.loads((runs / "ppo" / "run.json").read_text(encoding="utf-8"))
    assert record["league"]["shared_learner"]["method"] == "ppo"
    assert "iqn_config" not in record["league"]["shared_learner"]
    assert tool.read_league_spec(runs / "ppo" / "run.json") == league
    assert tool.league_method(league) == "ppo"
    command = tool.shared_learner_command(runs / "ppo", league, None, None)
    assert command[command.index("--method") + 1] == "ppo"
    settings_at = command[command.index("--method-settings") + 1]
    assert settings_at.endswith("ppo-settings.json") and "--iqn-settings" not in command
    assert command[command.index("--batch") + 1] == "512"
    assert not {"--explore", "--lean-update", "--fast-update", "--replay-on-card"} & set(command)
    # Started (the cars and the learner are only recorded here, not run): every car drives for
    # the shared learner with the league's frozen PPO settings, and none is a scout.
    started: list[list[str]] = []

    class Recorded:
        returncode = 0

        def __init__(self, command: list[str], **_options: Any) -> None:
            started.append([str(word) for word in command])

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(tool.subprocess, "Popen", Recorded)
    monkeypatch.setattr(tool, "check_gpu_learner", lambda _shared: None)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda *_args: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    # The record board works with PPO: its driver is QR-SAC's driver network.
    start = _league_args(tool, tmp_path, "ppo", "--learner-method", "ppo", "--record-board")
    assert tool.command_train(start) == 1
    cars, learner = started[:4], started[4]
    for index, car in enumerate(cars):
        assert "--remote-learner" in car and "--scout" not in car and "--fresh" in car
        assert "--noise-scout" not in car
        assert car[car.index("--ppo-settings") + 1] == str(runs / "ppo" / "ppo-settings.json")
        assert ("--record-board" in car) == (index < 2)  # the two cars that test
    assert learner[learner.index("--method") + 1] == "ppo"
    console = (runs / "ppo" / "console.log").read_text(encoding="utf-8")
    assert "Learning method: PPO (experimental" in console and "Record board:" in console
    # Kill blocks when training stalls are refused for the league that exists, in words.
    blocks = _league_args(tool, tmp_path, "ppo", "--blocks-when-stalled", "120")
    with pytest.raises(SystemExit, match="does not work with PPO league 'ppo'"):
        tool.command_train(blocks)
    # A second stage continues the first PPO league's learner; other methods may not.
    (runs / "ppo" / shared_learner.LEARNER_STATE_FILE).write_bytes(b"learner")
    nxt = _league_args(tool, tmp_path, "ppo-b", "--learner-method", "ppo")
    nxt.fresh, nxt.source_run = False, "ppo"
    assert tool.create_league(runs / "ppo-b", nxt).source_run == "ppo"
    plain = _league_args(tool, tmp_path, "plain-b")
    plain.fresh, plain.source_run = False, "ppo"
    with pytest.raises(SystemExit, match="is a PPO league; a league of another method"):
        tool.create_league(runs / "plain-b", plain)
    tool.create_league(runs / "plain", _league_args(tool, tmp_path, "plain"))
    cross = _league_args(tool, tmp_path, "cross", "--learner-method", "ppo")
    cross.fresh, cross.source_run = False, "plain"
    with pytest.raises(SystemExit, match="'plain' is not a PPO league"):
        tool.create_league(runs / "cross", cross)


def test_a_ppo_league_refuses_what_it_cannot_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _league_tool(tmp_path, monkeypatch, "train_forever_ppo_refusals")
    runs = tmp_path / "runs"
    for extra in (
        ["--learner-scouts", "2"], ["--learner-start-tries", "0.2"], ["--learner-practice"],
        ["--learner-critic-warmup", "100"], ["--gym-network", "simba-v1"],
        ["--learner-average", "0.995"], ["--learner-batch", "2048"],
        ["--learner-replay-rows", "100000"], ["--learner-replay-on-card"], ["--learner-lean"],
        ["--learner-fast"], ["--learner-noise-scouts", "2"], ["--blocks-when-stalled", "120"],
    ):  # fmt: skip
        args = _league_args(tool, tmp_path, "r", "--learner-method", "ppo", *extra)
        with pytest.raises(SystemExit, match="not a PPO one: " + extra[0]):
            tool.create_league(runs / "r", args)
    args = tool.build_parser().parse_args(
        ["train", "--run-name", "r", "--league-members", "4", "--learner-method", "ppo"]
    )
    with pytest.raises(SystemExit, match="shared learner"):
        tool.ppo_league_settings(args)
    args = _league_args(tool, tmp_path, "r", "--ppo-config", str(PPO_FILE))
    with pytest.raises(SystemExit, match="--ppo-config is for --learner-method ppo"):
        tool.create_league(runs / "r", args)
    args = _league_args(tool, tmp_path, "r", "--learner-method", "ppo")
    args.fresh = False
    with pytest.raises(SystemExit, match="starts --fresh"):
        tool.create_league(runs / "r", args)
    assert not (runs / "r").exists()  # nothing was written for a refused league
    with pytest.raises(ValueError, match="takes none of: scouts"):
        SharedLearnerSpec(method="ppo", scouts=1)
    with pytest.raises(ValueError, match="a running average"):
        SharedLearnerSpec(method="ppo", average_decay=0.99)
    with pytest.raises(ValueError, match="takes none of: noise scouts"):
        SharedLearnerSpec(method="ppo", noise_scouts=1)
    with pytest.raises(ValueError, match="experimental 'crossq', 'redq' or 'ppo'"):
        SharedLearnerSpec(method="a2c")
    with pytest.raises(ValueError, match="CrossQ, REDQ or PPO settings are for"):
        SharedLearnerSpec(method_config="configs/ppo/ppo.toml")
    spec = SharedLearnerSpec(batch_size=512, method="ppo", method_config="configs/ppo/ppo.toml")
    assert SharedLearnerSpec.from_json(json.loads(json.dumps(spec.to_json()))) == spec
    members = (forever_league_member("lg"),)
    league = LeagueSpec(members=members, shared_learner=spec)
    assert LeagueSpec.from_json(league.to_json()) == league


def forever_league_member(name: str) -> Any:
    from tmrl_speedrun.forever_league import default_members

    return default_members(name, 1)[0]


def test_the_learner_tool_runs_saves_and_restarts_a_ppo_learner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "lg"
    settings_file = tmp_path / "ppo-settings.json"
    write_settings_file(settings_file, _tiny())
    tool = _load_tool("shared_learner_tool_ppo", "shared_learner.py")

    class StopAtOnce:
        reason = "test"

        def __init__(self, _root: Path) -> None:
            pass

        def __call__(self) -> bool:
            return True

    monkeypatch.setattr(tool, "StopWatch", StopAtOnce)
    # A small driver: the tool reads the recipe from its file, so its sizes are made small
    # where it loads it.
    import tmrl_speedrun.config as config_module

    real_load = config_module.load_config
    monkeypatch.setattr(
        config_module,
        "load_config",
        lambda path: dataclasses.replace(
            real_load(path),
            algorithm=dataclasses.replace(real_load(path).algorithm, hidden_sizes=(32, 32)),
        ),
    )
    command = [
        "--run", str(root), "--config", "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml",
        "--device", "cpu", "--method", "ppo", "--method-settings", str(settings_file),
    ]  # fmt: skip
    assert tool.main(command) == 0
    state_file = root / shared_learner.LEARNER_STATE_FILE
    saved = load_state(state_file)
    assert saved["method"] == "ppo" and saved["driver_version"] == 2  # at its start and end
    assert not (root / "learner-replay").exists()  # a PPO learner keeps no replay
    console = (root / shared_learner.LEARNER_LOG_FILE).read_text(encoding="utf-8")
    assert "PPO (experimental, algorithms/ppo.py), starting from an untrained driver" in console
    assert tool.main(command) == 0
    console = (root / shared_learner.LEARNER_LOG_FILE).read_text(encoding="utf-8")
    assert "continuing from its saved state at driver version 2" in console
    assert load_state(state_file)["driver_version"] == 4
    # What the tool refuses.
    assert tool.main([*command, "--source", str(state_file)]) == 2
    without = [word for word in command if word not in ("--method-settings", str(settings_file))]
    assert tool.main(without) == 2
    wrong = [*command[:-4], "--method", "qrsac", "--method-settings", str(settings_file)]
    assert tool.main(wrong) == 2
    with pytest.raises(ValueError, match="PPO does not take"):
        tool.main([*command, "--lean-update"])


# --------------------------------------------------------------------------------------
# The control panel
# --------------------------------------------------------------------------------------


@pytest.fixture
def panel_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Path]:
    """The panel and the trainer tool, with runs to start from next to a map file: a big
    driver, and a PPO league with a champion."""

    pytest.importorskip("tkinter")
    from tmrl_speedrun.forever_league import BOARD_RECORD_FILE, default_members
    from tmrl_speedrun.forever_league import record_league_spec as record_spec
    from tmrl_speedrun.forever_training import RUN_FILE, STATE_FILE, write_run_config
    from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

    panel = _load_tool("forever_control_panel_ppo", "forever_control_panel.py")
    trainer = _load_tool("train_forever_ppo_panel", "train_forever.py")
    monkeypatch.setattr(panel, "RUNS_ROOT", tmp_path)
    map_file = tmp_path / "tmrl-train.Map.Gbx"
    map_file.write_bytes(b"map")
    monkeypatch.setattr(panel, "default_gym_map", lambda: map_file)
    big = "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    write_run_config(tmp_path / "big", f"configs/{big}")
    record_run_backend(tmp_path / "big" / RUN_FILE, TickGymSettings(map_path=map_file))
    root = tmp_path / "ppolg"
    write_run_config(root, f"configs/{big}")
    record_run_backend(root / RUN_FILE, TickGymSettings(map_path=map_file))
    shared = SharedLearnerSpec(batch_size=512, method="ppo", method_config="configs/ppo/ppo.toml")
    league = LeagueSpec(members=default_members("ppolg", 4, recipe=((f"configs/{big}", 1.0),)),
                        shared_learner=shared)  # fmt: skip
    record_spec(root / RUN_FILE, league)
    write_settings_file(root / "ppo-settings.json", PPOSettings.from_toml(PPO_FILE))
    for name in ("big", "ppolg"):
        (tmp_path / name / STATE_FILE).write_bytes(b"")
        (tmp_path / name / BOARD_RECORD_FILE).write_text("{}", encoding="utf-8")
    return panel, trainer, map_file


def test_ppo_is_offered_for_a_gpu_league_only_and_starts_one(
    panel_tools: tuple[Any, Any, Path], tmp_path: Path
) -> None:
    panel, trainer, map_file = panel_tools
    assert panel.METHOD_LABELS[panel.METHOD_PPO] == (
        "PPO (experimental; fast first laps, not faster in longer runs)"
    )
    assert panel.METHOD_PPO == trainer.METHOD_PPO  # the trainer's own word for it
    # PPO comes after the other experimental learners; only IQN + SAC (steps, not a learner)
    # follows it.
    assert panel.methods_for(panel.BACKEND_GPU_LEAGUE)[-2:] == [
        panel.METHOD_PPO, panel.METHOD_HANDOVER
    ]  # fmt: skip
    for backend in (panel.BACKEND_LIVE, panel.BACKEND_TICKGYM, panel.BACKEND_LEAGUE):
        assert panel.METHOD_PPO not in panel.methods_for(backend), backend
    # PPO teaches QR-SAC's driver and takes QR-SAC's recipes, as CrossQ and REDQ do.
    assert panel.recipes_for(panel.METHOD_PPO, panel.BACKEND_GPU_LEAGUE) == panel.recipes_for(
        panel.METHOD_QRSAC, panel.BACKEND_GPU_LEAGUE
    )
    settings = panel.PanelSettings(
        new_run_backend="league_gpu", new_run_fresh=True, new_run_method="ppo"
    )
    assert panel.chosen_method(settings) == "ppo"
    gpu = [
        "--backend", "tickgym", "--map", str(map_file), "--league-members", "10",
        "--shared-learner", "cuda",
    ]  # fmt: skip
    ppo = ["--learner-method", "ppo", "--ppo-config", str(panel.CONFIGS_DIR / "ppo" / "ppo.toml")]
    v2 = "tmrl-train-qrsac-forever-v2.toml"
    command = panel.new_run_arguments(settings, v2)
    # No replay or speed switches: PPO keeps no replay and is not the QR-SAC update.
    assert command == [*gpu, *ppo, "--fresh"]
    # The Advanced tab's recipe sets the cars' reward and inputs and the driver's size.
    big_d = "tmrl-train-qrsac-forever-tickgym-big-d.toml"
    other = dataclasses.replace(settings, new_run_recipe=big_d)
    assert panel.new_run_arguments(other, v2) == [
        *gpu, "--league-config", str(panel.CONFIGS_DIR / big_d), *ppo, "--fresh"
    ]  # fmt: skip
    assert panel.new_run_config_name(other) == big_d
    short = dataclasses.replace(settings, new_run_reward="short")
    short_config = str(panel.CONFIGS_DIR / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    assert panel.new_run_arguments(short, v2) == [
        *gpu, "--league-config", short_config, *ppo, "--fresh"
    ]  # fmt: skip
    assert panel.new_run_config_name(short) == Path(short_config).name
    # The unticked extra randomness does nothing for PPO and is left out too.
    calm = dataclasses.replace(settings, learner_explore=False, learner_fast=False)
    assert panel.new_run_arguments(calm, v2) == command
    assert "fast learner" not in panel.describe_new_run(calm)
    # The trainer takes the command as it is and makes a PPO league.
    parsed = trainer.build_parser().parse_args(["train", "--run-name", "next", *command])
    assert parsed.learner_method == "ppo" and Path(parsed.ppo_config) == PPO_FILE
    monkeypatch_runs = tmp_path / "made"
    trainer.RUNS_ROOT = monkeypatch_runs
    league = trainer.create_league(monkeypatch_runs / "ppo-new", parsed)
    assert league.shared_learner is not None and league.shared_learner.method == "ppo"
    described = panel.describe_new_run(settings)
    assert panel.METHOD_LABELS[panel.METHOD_PPO] in described and "ppo/ppo.toml" in described
    # A testing car count still applies.
    three = dataclasses.replace(settings, learner_testers=3)
    assert panel.new_run_arguments(three, v2)[-3:] == ["--learner-testers", "3", "--fresh"]
    # So does the record board (a PPO driver is QR-SAC's driver network), passed each time
    # the league starts.
    board = dataclasses.replace(settings, record_board=True)
    panel.check_advanced_choices(board)
    assert panel.one_learner_arguments(board, "brand-new") == ["--record-board"]
    # Kill blocks when training stalls are refused, for a PPO league that exists too.
    blocks = dataclasses.replace(settings, kill_blocks_when_stalled=120)
    with pytest.raises(ValueError, match="kill blocks when training stalls"):
        panel.check_advanced_choices(blocks)
    with pytest.raises(ValueError, match="do not work with PPO league 'ppolg'"):
        panel.one_learner_arguments(blocks, "ppolg")
    assert panel.one_learner_arguments(board, "ppolg") == ["--record-board"]


@pytest.mark.parametrize(
    ("choices", "words"),
    [
        ({"new_run_backend": "live"}, "not in a run in the live game"),
        ({"new_run_backend": "tickgym"}, "not in a single headless run"),
        ({"new_run_backend": "league"}, "not in a league without a GPU learner"),
        ({"learner_scouts": 2}, "do not work with it: detour scouts"),
        ({"learner_practice": True}, "practice from saved moments"),
        ({"learner_start_tries": 0.25}, "forced random start pedals"),
        ({"gym_network": "simba-v1"}, r"the simba-v1 network \(a PPO driver is plain layers\)"),
        ({"learner_batch": 2048}, "a set number of samples per update"),
        ({"learner_replay_rows": 1_000_000}, r"a set replay size \(PPO keeps no replay\)"),
        ({"learner_average": 0.995}, "a running average of the driver"),
        ({"learner_noise_scouts": 2}, "noise scout cars"),
        ({"kill_blocks_when_stalled": 120}, "kill blocks when training stalls"),
        (
            {"new_run_fresh": False, "new_run_source": "big", "learner_critic_warmup": 500},
            "critic warm-up updates",
        ),
        ({"new_run_fresh": False, "new_run_source": "big"}, "'big' learns by QR-SAC"),
    ],
)
def test_what_ppo_cannot_do_is_refused_before_anything_starts(
    panel_tools: tuple[Any, Any, Path], choices: dict[str, Any], words: str
) -> None:
    panel, _trainer, _map = panel_tools
    settings = {"new_run_backend": "league_gpu", "new_run_fresh": True, "new_run_method": "ppo"}
    chosen = panel.PanelSettings(**(settings | choices))
    with pytest.raises(ValueError, match=words):
        panel.new_run_arguments(chosen, "tmrl-train-qrsac-forever-v2.toml")
    with pytest.raises(ValueError, match=words):
        panel.check_advanced_choices(chosen)


def test_a_ppo_league_continues_only_as_ppo(panel_tools: tuple[Any, Any, Path]) -> None:
    panel, trainer, _map = panel_tools
    v2 = "tmrl-train-qrsac-forever-v2.toml"
    onward = panel.new_run_arguments(
        panel.PanelSettings(
            new_run_backend="league_gpu", new_run_source="ppolg", new_run_method="ppo"
        ),
        v2,
    )
    assert onward[-2:] == ["--source-run", "ppolg"] and "--learner-method" in onward
    parsed = trainer.build_parser().parse_args(["train", "--run-name", "n", *onward])
    assert parsed.learner_method == "ppo"
    assert panel.run_method("ppolg") == panel.METHOD_PPO
    assert panel.run_method("big") == panel.METHOD_QRSAC
    for backend in ("league_gpu", "league", "tickgym"):
        with pytest.raises(ValueError, match="is a PPO league"):
            panel.new_run_arguments(
                panel.PanelSettings(new_run_backend=backend, new_run_source="ppolg"), v2
            )
    for other in ("iqn", "crossq", "redq"):
        with pytest.raises(ValueError, match="'ppolg' learns by PPO"):
            panel.check_advanced_choices(
                panel.PanelSettings(
                    new_run_backend="league_gpu", new_run_source="ppolg", new_run_method=other
                )
            )


def test_the_ppo_choice_is_saved_read_back_and_explained(
    panel_tools: tuple[Any, Any, Path],
) -> None:
    panel, _trainer, _map = panel_tools
    chosen = panel.PanelSettings(new_run_backend="league_gpu", new_run_method="ppo")
    loaded = panel.PanelSettings.from_json(json.loads(json.dumps(dataclasses.asdict(chosen))))
    assert loaded.new_run_method == "ppo"
    assert panel.PanelSettings.from_json({"new_run_method": "PPO"}).new_run_method == ""
    base = panel.PanelSettings()
    assert panel.read_advanced(base, {"new_run_method": "ppo"}).new_run_method == "ppo"
    with pytest.raises(ValueError, match="the experimental CrossQ, REDQ or PPO"):
        panel.read_advanced(base, {"new_run_method": "a2c"})
    # The "?" help says what PPO is and how its one short trial went, honestly.
    help_text = panel.METHOD_HELP
    for words in (
        "Proximal Policy Optimization",
        "learns from it in a few passes",
        "keeps no memory of past laps",
        "Driving by an older driver is dropped",
        "GPU learner only",
        "its fastest lap at minute 15 was 15.97 and 16.52 s against QR-SAC's 18.76 s",
        "stopped improving after about 45 minutes and did not end faster",
        "level with QR-SAC's on Vacanza",
        "0.17 s slower on Niflheim",
    ):
        assert words in help_text, words
    assert "it has not yet been run on a map" not in help_text
    assert "usually needs much more driving" not in help_text
    assert "fastest method by far" not in help_text
    for words in ("network menu is hidden", "configs/ppo/ppo.toml", "keeps no replay",
                  "not faster than QR-SAC"):  # fmt: skip
        assert words in panel.PPO_NOTE, words
    assert panel.own_method_note(panel.METHOD_PPO) == panel.PPO_NOTE
    assert "the record board work as usual" in help_text
    assert set(panel.PPO_HIDDEN_SETTINGS) <= set(panel.ADVANCED_FIELDS)
    # The numbers the help gives are those of the settings file a new league is made from.
    shipped = PPOSettings.from_toml(PPO_FILE)
    assert (shipped.rollout_rows, shipped.epochs) == (8192, 10)
    assert "8,192 decisions" in help_text and "passes (10)" in help_text


def test_choosing_ppo_on_the_tab_hides_what_does_not_apply(
    panel_tools: tuple[Any, Any, Path],
) -> None:
    """The real Advanced tab, built on a hidden window: choosing PPO keeps it as the setting,
    hides the network menu (the recipe menus stay, as for CrossQ and REDQ), the replay and
    speed switches and the extra randomness (and the section left empty), and shows why;
    QR-SAC shows them again."""

    import tkinter as tk

    panel, _trainer, _map = panel_tools
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        view = object.__new__(panel.ControlPanel)
        view.root = root
        view.settings = panel.PanelSettings(new_run_backend="league_gpu", new_run_fresh=True)
        page = tk.Frame(root, bg=panel.PAGE)
        page.pack()
        view._build_advanced(page)
        view._load_advanced_form()

        def hidden() -> set[str]:
            rows = view._advanced_rows.items()
            folds = view.advanced_folds.items()
            return {name for name, row in rows if not row.frame.winfo_manager()} | {
                f"fold:{key}" for key, fold in folds if not fold.frame.winfo_manager()
            }

        others = hidden()  # the settings of other kinds of run
        assert view._recipe_row.winfo_manager() and not view.iqn_note.winfo_manager()
        view.recipe_method.set(panel.METHOD_LABELS[panel.METHOD_PPO])
        assert view.advanced_form["new_run_method"].get() == "ppo"
        assert panel.read_advanced(view.settings, view._advanced_texts()).new_run_method == "ppo"
        assert view._recipe_row.winfo_manager() and view.iqn_note.winfo_manager()
        assert view.iqn_note.cget("text") == panel.PPO_NOTE
        assert hidden() - others == {*panel.PPO_HIDDEN_SETTINGS, "gym_network", "fold:speed"}
        label = panel.METHOD_LABELS[panel.METHOD_PPO]
        assert f"learning method {label}" in view.advanced_status.cget("text")
        view.recipe_method.set(panel.METHOD_LABELS[panel.METHOD_QRSAC])
        assert view.advanced_form["new_run_method"].get() == ""
        assert hidden() == others and not view.iqn_note.winfo_manager()
        assert view._recipe_row.winfo_manager()
    finally:
        root.destroy()


def test_a_ppo_leagues_learning_setup_is_shown_as_ppo(panel_tools: tuple[Any, Any, Path]) -> None:
    panel, _trainer, _map = panel_tools
    new = panel.PanelSettings(new_run_backend="league_gpu", new_run_method="ppo")
    assert panel.ppo_settings_file("brand-new", "new", new) == PPO_FILE
    assert panel.ppo_settings_file("brand-new", "new", panel.PanelSettings()) is None
    frozen = panel.ppo_settings_file("ppolg", "recorded", panel.PanelSettings())
    assert frozen == panel.RUNS_ROOT / "ppolg" / "ppo-settings.json"
    assert panel.ppo_settings_file("big", "recorded", new) is None
    big = "tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    setup = dict(panel.learning_setup(big, ppo_settings=frozen))
    assert setup["Algorithm"] == panel.METHOD_LABELS[panel.METHOD_PPO]
    assert setup["Network"] == "256 x 256 driver, 256 x 256 value"
    assert setup["Batch"] == "8,192 fresh rows, then dropped"
    assert setup["Passes"] == "10 over each batch, 512 rows a step"
    broken = dict(panel.learning_setup(big, ppo_settings=panel.RUNS_ROOT / "gone.json"))
    assert "could not read" in broken["Config"]
    assert dict(panel.learning_setup(big))["Algorithm"].startswith("QR-SAC")
