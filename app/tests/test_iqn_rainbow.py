"""Rainbow's two other parts as IQN settings (algorithms/iqn.py, algorithms/prioritized.py):
prioritized replay and noisy nets, both off by default, and the rainbow-g995 settings file.

Everything runs on the processor with small networks."""

from __future__ import annotations

import copy
import dataclasses
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.algorithms.iqn import (  # noqa: E402
    LATER_SETTINGS,
    ActionSet,
    IQNError,
    IQNLearner,
    IQNSettings,
    exponential_schedule,
    load_settings_file,
    network_type,
    noisy_linear_type,
    recipe_problems,
    settings_in,
    write_settings_file,
)
from tmrl_speedrun.algorithms.prioritized import PriorityTable  # noqa: E402
from tmrl_speedrun.card_replay import CardReplayBuffer  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import _ActorDriver  # noqa: E402
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer  # noqa: E402
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402
from tmrl_speedrun.shared_learner import (  # noqa: E402
    RemoteLearnerLink,
    SharedLearner,
    add_chunk,
)

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "configs" / "iqn"
OBS = 136  # the IQN car recipe's inputs
OLD_STATE = ROOT / "tests" / "data" / "iqn-state-before-rainbow.pt"
# Fingerprints of the shipped settings files, worked out by the code before Rainbow's options
# existed (2026-11-27, from the download folder runs/share/tm-ai-trainer).
FINGERPRINTS_BEFORE = {
    "linesight.toml": "c56875a34af36c1204e4a2fe3c84b7dc6c4d417b5f71642e47a5a404eb67558b",
    "linesight-v2.toml": "3b50536772c184ad8e4ba0769591500fa53374e0fddffc42462a716c2546dfaa",
    "linesight-v2-g995.toml": "7f3e154d55061a139aefab30bd7a62d4e046ecf94e91b525187e264817491182",
    "linesight-v2-steer5.toml": "e5731041fb8c2a12ba53cdf626f2fe12a70fb35c636831806a63792a619de13c",
}


def test_this_copy_is_the_one_under_test() -> None:
    assert Path(tmrl_speedrun.__file__).resolve().is_relative_to(ROOT / "src")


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


def _config() -> Any:
    config = load_config(FOLDER / "cars-short-g995.toml")
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=dataclasses.replace(config.algorithm, device="cpu", warmup_steps=32),
    )


def _chunk(count: int, *, start: int = 0, dim: int = OBS, seed: int = 0) -> dict[str, Any]:
    """Rows whose reward is their number (so a drawn row says which it was)."""

    rng = np.random.default_rng(seed)
    actions = ActionSet().commands
    return {
        "observations": rng.normal(size=(count, dim)).astype(np.float32),
        "next_observations": rng.normal(size=(count, dim)).astype(np.float32),
        "actions": actions[rng.integers(len(actions), size=count)],
        "rewards": np.arange(start, start + count, dtype=np.float32),
        "terminated": (np.arange(count) % 50 == 49),
        "truncated": np.zeros(count, dtype=bool),
        "n_steps": (1 + np.arange(count) % 3).astype(np.uint8),
        "reward_components": np.zeros((count, len(REWARD_COMPONENTS)), dtype=np.float32),
    }


def _ring(capacity: int, rows: int) -> ReplayBuffer:
    ring = ReplayBuffer(capacity, 4, seed=0)
    added = 0
    while added < rows:
        piece = min(100, rows - added)
        add_chunk(ring, _chunk(piece, start=added, dim=4, seed=added))
        added += piece
    return ring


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


def _shared(root: Path, settings: IQNSettings, **options: Any) -> SharedLearner:
    return SharedLearner(
        _config(), OBS, root, method="iqn", iqn_settings=settings, log=lambda _line: None, **options
    )


# --------------------------------------------------------------------------------------
# Off by default: the same settings, fingerprints and saved states as before
# --------------------------------------------------------------------------------------


def test_new_settings_at_their_defaults_leave_the_record_and_fingerprint_as_before(
    tmp_path: Path,
) -> None:
    for name, fingerprint in FINGERPRINTS_BEFORE.items():
        settings = IQNSettings.from_toml(FOLDER / name)
        assert settings.fingerprint() == fingerprint, name
        assert not set(LATER_SETTINGS) & set(settings.to_json())
        assert not settings.prioritized_replay and not settings.noisy_nets
    assert IQNSettings().fingerprint() == FINGERPRINTS_BEFORE["linesight.toml"]
    # The defaults LATER_SETTINGS names are the class's own, as to_json writes them.
    defaults = json.loads(json.dumps(dataclasses.asdict(IQNSettings())))
    assert {name: defaults[name] for name in LATER_SETTINGS} == LATER_SETTINGS
    # A league's frozen copy written before (no new names) reads as the same settings.
    old = IQNSettings.from_toml(FOLDER / "linesight-v2-g995.toml").to_json()
    path = tmp_path / "iqn-settings.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    assert load_settings_file(path).fingerprint() == FINGERPRINTS_BEFORE["linesight-v2-g995.toml"]
    # Turned on, an option is written down and changes the fingerprint; it reads back.
    rainbow = IQNSettings(prioritized_replay=True, per_alpha=0.6, noisy_nets=True)
    record = rainbow.to_json()
    assert record["prioritized_replay"] and record["noisy_nets"] and record["per_alpha"] == 0.6
    assert "per_epsilon" not in record  # still at its default
    assert rainbow.fingerprint() != IQNSettings().fingerprint()
    write_settings_file(tmp_path / "rainbow.json", rainbow)
    assert load_settings_file(tmp_path / "rainbow.json") == rainbow
    # Without prioritized replay, a shared learner keeps no priorities and draws as before.
    plain = _shared(tmp_path / "plain", _tiny())
    assert plain.priorities is None


def test_bad_rainbow_settings_are_refused_and_zero_exploration_is_allowed() -> None:
    for changes, words in (
        ({"prioritized_replay": 1}, "prioritized_replay"),
        ({"per_alpha": 1.5}, "per_alpha"),
        ({"per_beta_schedule": ((0, 0.0),)}, "per_beta_schedule"),
        ({"per_beta_schedule": ((0, 0.4), (10, 1.2))}, "per_beta_schedule"),
        ({"per_epsilon": 0.0}, "per_epsilon"),
        ({"noisy_nets": "yes"}, "noisy_nets"),
        ({"noisy_sigma0": 0.0}, "noisy_sigma0"),
        ({"epsilon_schedule": ((0, -0.1),)}, "at least 0"),
    ):
        with pytest.raises(IQNError, match=words):
            IQNSettings(**changes)
    # Exploration turned off (noisy nets explore by their noise): 0 is a value now, and a
    # schedule that falls to 0 goes there on a straight line.
    quiet = IQNSettings(epsilon_schedule=((0, 0.0),), epsilon_boltzmann_schedule=((0, 0.0),))
    assert quiet.epsilon_at(0) == 0.0 and quiet.epsilon_boltzmann_at(10**8) == 0.0
    assert exponential_schedule(((0, 1.0), (10, 0.0)), 5) == pytest.approx(0.5)
    assert exponential_schedule(((0, 0.0), (10, 0.0)), 5) == 0.0
    assert exponential_schedule(((0, 2.0), (10, 8.0)), 5) == pytest.approx(4.0)  # as before


def test_a_learner_state_saved_before_rainbow_loads_and_learns_exactly_as_before() -> None:
    """tests/data/iqn-state-before-rainbow.pt was written by the code before these options
    (a small IQN learner after 3 updates, double DQN), with the values it gave for a probe
    and its weights after one more update."""

    saved = torch.load(OLD_STATE, weights_only=True)
    state = saved["state"]
    settings = settings_in(state)
    assert settings is not None and not settings.noisy_nets and not settings.prioritized_replay
    assert settings.fingerprint() == saved["fingerprint_before"]
    assert IQNSettings().fingerprint() == saved["default_fingerprint_before"]
    learner = IQNLearner(saved["observation_dim"], settings, seed=3)
    learner.load_state_dict(state)  # the full load: the same fingerprint
    assert (learner.updates, learner.frames) == (3, 500)
    with torch.no_grad():
        assert torch.allclose(
            learner.actor.mean_q(saved["probe"], fixed=True), saved["q_probe"], atol=1e-6
        )
    values = saved["next_batch"]
    size = len(values["rewards"])
    learner.update(
        ReplayBatch(
            observations=values["observations"].numpy(),
            actions=values["actions"].numpy(),
            rewards=values["rewards"].numpy(),
            next_observations=values["next_observations"].numpy(),
            terminated=values["terminated"].numpy(),
            truncated=np.zeros(size, dtype=np.float32),
            reward_components=np.zeros((size, len(REWARD_COMPONENTS)), dtype=np.float32),
            n_steps=values["n_steps"].numpy(),
        )
    )
    after = learner.actor.state_dict()
    for key, expected in saved["actor_after_next_update"].items():
        assert torch.allclose(after[key], expected, rtol=1e-5, atol=1e-6), key
    assert learner.last_row_losses is None  # no priorities kept without prioritized replay


# --------------------------------------------------------------------------------------
# Prioritized replay
# --------------------------------------------------------------------------------------


def test_prioritized_draws_prefer_rows_of_high_priority() -> None:
    ring = _ring(200, 100)
    table = PriorityTable(200, alpha=0.5, epsilon=1e-6, seed=1)
    assert table.note_new_rows(ring) == 100
    high = torch.arange(0, 100, 10)  # every tenth slot
    table.update(high, torch.full((10,), 9.0))
    low = torch.tensor([slot for slot in range(100) if slot % 10])
    table.update(low, torch.full((90,), 1.0))
    slots, _weights = table.draw(ring, window=100, count=40_000, beta=0.4)
    share = float((slots % 10 == 0).double().mean())
    # 10 rows of weight 9^0.5 = 3 against 90 of weight 1: 30 / 120.
    assert share == pytest.approx(0.25, abs=0.01)
    # With alpha 1 the priorities count in full: 90 / 180.
    linear = PriorityTable(200, alpha=1.0, epsilon=1e-6, seed=2)
    linear.note_new_rows(ring)
    linear.update(high, torch.full((10,), 9.0))
    linear.update(low, torch.full((90,), 1.0))
    slots, _weights = linear.draw(ring, window=100, count=40_000, beta=0.4)
    assert float((slots % 10 == 0).double().mean()) == pytest.approx(0.5, abs=0.01)
    # Without any priorities yet, every row is as likely as any other.
    even = PriorityTable(200, alpha=0.5, epsilon=1e-6, seed=3)
    counts = torch.bincount(even.draw(ring, 100, 50_000, 0.4)[0], minlength=100)[:100]
    assert int(counts.min()) > 380 and int(counts.max()) < 620  # about 500 each


def test_new_rows_get_the_largest_priority_seen_so_far() -> None:
    ring = _ring(300, 100)
    table = PriorityTable(300, alpha=0.5, epsilon=1e-6)
    table.note_new_rows(ring)
    assert torch.equal(table.priorities(torch.arange(100)), torch.ones(100))  # 1 at first
    table.update(torch.tensor([3, 4]), torch.tensor([-5.0, 0.25]))  # the loss's size counts
    assert table.priorities(torch.tensor([3, 4])).tolist() == pytest.approx([5.0, 0.25], rel=1e-5)
    assert float(table.max_priority) == pytest.approx(5.0, rel=1e-5)
    add_chunk(ring, _chunk(50, start=100, dim=4))
    assert table.note_new_rows(ring) == 50 and table.note_new_rows(ring) == 0
    fresh = table.priorities(torch.arange(100, 150))
    assert torch.allclose(fresh, torch.full((50,), 5.0), rtol=1e-5)
    # The rows already there keep theirs; a later, smaller loss does not lower the largest.
    assert float(table.priorities(torch.tensor([4]))) == pytest.approx(0.25, rel=1e-5)
    table.update(torch.tensor([3]), torch.tensor([0.1]))
    assert float(table.max_priority) == pytest.approx(5.0, rel=1e-5)
    # A ring that wraps: the overwritten slots are new rows, at the largest priority too.
    table.update(torch.tensor([0]), torch.tensor([0.5]))
    add_chunk(ring, _chunk(200, start=150, dim=4))  # 350 rows in a ring of 300
    table.note_new_rows(ring)
    assert float(table.priorities(torch.tensor([0]))) == pytest.approx(5.0, rel=1e-5)


def test_importance_weights_are_at_most_one_and_follow_beta() -> None:
    ring = _ring(100, 100)
    table = PriorityTable(100, alpha=0.5, epsilon=1e-6, seed=4)
    table.note_new_rows(ring)
    table.update(torch.arange(50), torch.full((50,), 9.0))  # weight 3
    table.update(torch.arange(50, 100), torch.full((50,), 1.0))  # weight 1
    total = 50 * 3.0 + 50 * 1.0
    for beta in (0.0, 0.4, 0.7, 1.0):
        slots, weights = table.draw(ring, 100, 2_000, beta)
        assert weights.dtype == torch.float32 and float(weights.max()) == 1.0
        assert bool((weights <= 1.0).all()) and bool((weights > 0).all())
        expected = torch.where(slots < 50, 3.0 / total, 1.0 / total).double()
        raw = (100 * expected) ** -beta
        assert torch.allclose(weights.double(), raw / raw.max(), rtol=1e-5)
        # A row drawn three times as often weighs 3^-beta as much.
        ratio = float(weights[slots < 50][0] / weights[slots >= 50][0])
        assert ratio == pytest.approx(3.0**-beta, rel=1e-5)
    # The beta a learner uses follows its settings' schedule on its clock.
    settings = _tiny(prioritized_replay=True, per_beta_schedule=((0, 0.4), (1000, 1.0)))
    assert settings.per_beta_at(0) == pytest.approx(0.4)
    assert settings.per_beta_at(500) == pytest.approx(0.7)
    assert settings.per_beta_at(5000) == pytest.approx(1.0)


def test_rows_outside_the_window_are_never_drawn() -> None:
    ring = _ring(120, 300)  # round the ring: the newest 120 are rows 180 to 299
    table = PriorityTable(120, alpha=1.0, epsilon=1e-6, seed=5)
    table.note_new_rows(ring)
    window_slots = (ring.position - 1 - np.arange(50)) % 120
    outside = torch.as_tensor(np.setdiff1d(np.arange(120), window_slots))
    table.update(outside, torch.full((len(outside),), 1e6))  # far likelier, if they could be
    slots, weights = table.draw(ring, window=50, count=20_000, beta=0.4)
    rewards = ring.rewards[slots.numpy()]
    assert rewards.min() == 250 and rewards.max() == 299  # only the newest 50
    assert len(set(rewards.tolist())) == 50 and weights.shape == (20_000,)
    # A window larger than the rows held draws from the rows there are.
    small = _ring(500, 40)
    other = PriorityTable(500, alpha=0.5, epsilon=1e-6)
    drawn = small.rewards[other.draw(small, window=400, count=5_000, beta=0.4)[0].numpy()]
    assert drawn.min() == 0 and drawn.max() == 39


def _fill(learner: SharedLearner, rows: int, *, finished: int = 0) -> None:
    added = add_chunk(learner.replay, _chunk(rows))
    learner.rows += added
    learner.learner.note_rows(added)
    if finished:
        assert learner.finished is not None
        add_chunk(learner.finished, _chunk(finished, start=10_000, seed=9))


def test_priorities_update_after_each_learning_step(tmp_path: Path) -> None:
    settings = _tiny(prioritized_replay=True, samples_per_row=4.0)
    learner = _shared(tmp_path, settings)
    table = learner.priorities
    assert isinstance(table, PriorityTable) and table.device.type == "cpu"
    assert table.capacity == learner.replay.capacity == 400
    _fill(learner, 300)
    before = table.weighted.clone()
    assert learner.train(0.05) > 0
    assert learner.learner.last_row_losses is not None
    assert learner.learner.last_row_losses.shape == (settings.batch_size,)
    changed = torch.nonzero(table.weighted[:300] != before[:300]).flatten()
    assert 0 < len(changed) <= learner.updates * settings.batch_size
    # The changed rows hold their last loss (averaged over the quantile samples) + epsilon,
    # and none of them is above the largest priority seen.
    assert bool((table.priorities(changed) <= table.max_priority * (1 + 1e-5)).all())
    assert bool((table.priorities(changed) >= settings.per_epsilon).all())
    # One more update: the drawn slots take exactly the new losses (+ epsilon).
    batch = learner.sample()
    slots, _weights = learner._drawn
    learner.last_metrics = learner._prioritized_update(batch)
    losses = learner.learner.last_row_losses
    once = [index for index, slot in enumerate(slots.tolist()) if slots.tolist().count(slot) == 1]
    assert once  # (a slot drawn twice keeps one of its two values)
    for index in once:
        assert float(table.priorities(slots[index : index + 1])) == pytest.approx(
            abs(float(losses[index])) + settings.per_epsilon, rel=1e-4
        )
    # The budget of samples per row is as without priorities: 4 x (300 - 64) rows.
    while learner.train(0.05):
        pass
    assert not learner.learner.may_update(learner.replay.size)
    status = learner.status(running=True)
    assert status["prioritized_replay"]
    assert status["priority_beta"] == pytest.approx(0.4, abs=1e-3)  # 300 rows of 15 million
    assert "by priority, beta 0.4" in learner.describe()
    assert learner.last_metrics.priority_beta == pytest.approx(0.4, abs=1e-3)


def test_prioritized_replay_on_the_card_path_with_the_panels_options(tmp_path: Path) -> None:
    """The panel starts IQN leagues with --learner-lean --learner-replay-on-card
    --learner-fast. Lean and fast change nothing for IQN (its own update is used); with the
    replay on the card the priorities live on the replay's device too, a draw keeps its
    slots there, and it learns exactly as the ring in RAM does. Here the "card" is the
    processor: CardReplayBuffer works on any device."""

    settings = _tiny(prioritized_replay=True, samples_per_row=4.0, noisy_nets=True)
    options = {"lean_update": True, "fast_update": True}
    card = _shared(tmp_path / "card", settings, replay_on_card=True, **options)
    ram = _shared(tmp_path / "ram", settings, **options)
    assert isinstance(card.replay, CardReplayBuffer) and card.replay_on_card
    assert isinstance(card.finished, CardReplayBuffer)
    assert isinstance(card.learner, IQNLearner) and isinstance(ram.learner, IQNLearner)
    assert card.priorities is not None and card.priorities.device == card.replay.device
    assert isinstance(ram.replay, ReplayBuffer) and ram.priorities is not None
    for learner in (card, ram):
        _fill(learner, 300, finished=200)  # 200 finished rows: 3 of each batch of 32
    batch = card.sample()
    slots, weights = card._drawn
    assert torch.is_tensor(batch.n_steps) and len(batch.rewards) == 32
    assert len(slots) == len(weights) == 29  # the ring's rows; 3 come from the finished laps
    assert torch.equal(batch.n_steps[:29], card.replay.n_steps[slots])
    assert batch.rewards[29:].min() >= 10_000  # the finished laps' rows, after the ring's
    plain_batch = ram.sample()  # the same draw from the ring in RAM
    assert np.array_equal(plain_batch.rewards, batch.rewards.numpy())
    assert np.array_equal(plain_batch.n_steps, batch.n_steps.numpy())
    card._drawn = ram._drawn = None
    for _ in range(6):
        assert card.train(0.0) == 1 and ram.train(0.0) == 1
    assert card.updates == ram.updates == 6
    assert torch.equal(card.priorities.weighted, ram.priorities.weighted)
    assert float(card.priorities.max_priority) == float(ram.priorities.max_priority)
    for ours, theirs in zip(
        card.learner.actor.parameters(), ram.learner.actor.parameters(), strict=True
    ):
        assert torch.allclose(ours, theirs, atol=1e-6)


# --------------------------------------------------------------------------------------
# Noisy nets
# --------------------------------------------------------------------------------------


def test_the_head_has_noisy_layers_and_the_torso_has_none() -> None:
    noisy = noisy_linear_type()
    network = network_type()(6, _tiny(noisy_nets=True, noisy_sigma0=0.5))
    for head in (network.advantage, network.value):
        assert isinstance(head[0], noisy) and isinstance(head[2], noisy)
    assert not any(isinstance(layer, noisy) for layer in network.torso)
    assert not any(isinstance(layer, noisy) for layer in network.quantile_embedding)
    assert len(network.noisy_layers()) == 4
    first = network.advantage[0]
    assert torch.allclose(first.weight_sigma, torch.full_like(first.weight_sigma, 0.5 / 32**0.5))
    assert torch.allclose(first.bias_sigma, torch.full_like(first.bias_sigma, 0.5 / 32**0.5))
    # What is saved (and sent to the cars): means and noise scales, not the noise.
    keys = set(network.state_dict())
    assert {"advantage.0.weight_mu", "advantage.0.weight_sigma", "value.2.bias_sigma"} <= keys
    assert not any("noise" in key for key in keys)
    # Without noisy nets: plain layers, as before.
    plain = network_type()(6, _tiny())
    assert plain.noisy_layers() == [] and "advantage.0.weight" in plain.state_dict()
    assert isinstance(plain.advantage[0], torch.nn.Linear)
    # Not dueling: the one head is noisy.
    single = network_type()(6, _tiny(noisy_nets=True, dueling=False))
    assert isinstance(single.q_head[0], noisy) and len(single.noisy_layers()) == 2


def test_training_passes_differ_with_new_noise_and_test_passes_use_the_mean_weights() -> None:
    network = network_type()(6, _tiny(noisy_nets=True))
    observations = torch.randn(5, 6)
    clock = torch.zeros(5, dtype=torch.long)
    taus = network.fixed_taus(5, 8, like=observations)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        network.reset_noise(generator)
        first, _taus = network(observations, clock, 8, taus)
        again, _taus = network(observations, clock, 8, taus)
        network.reset_noise(generator)
        second, _taus = network(observations, clock, 8, taus)
        assert torch.equal(first, again)  # the same noise until it is drawn again
        assert not torch.allclose(first, second)
        # Test passes: the same values whatever the noise, from the mean weights.
        test = network.mean_q(observations, fixed=True)
        network.reset_noise(generator)
        assert torch.equal(test, network.mean_q(observations, fixed=True))
        quiet = copy.deepcopy(network)
        for layer in quiet.noisy_layers():
            layer.weight_sigma.zero_()
            layer.bias_sigma.zero_()
        quiet.reset_noise(generator)
        mean_only, _taus = quiet(observations, clock, 32, network.fixed_taus(5, 32, like=test))
        assert torch.allclose(test, mean_only.view(32, 5, -1).mean(dim=0), atol=1e-6)
        # ... and the layers are noisy again after a test pass.
        assert all(layer.noisy for layer in network.noisy_layers())


def test_every_learning_batch_draws_new_noise_and_the_noise_scales_are_not_decayed() -> None:
    learner = IQNLearner(4, _tiny(noisy_nets=True, target_action="double"), seed=1)
    rng = np.random.default_rng(0)

    def batch() -> ReplayBatch:
        commands = learner.actions.commands[rng.integers(12, size=32)]
        return _batch(rng.normal(size=(32, 4)), commands, rng.normal(size=32))

    def noise(network: Any) -> list[Any]:
        return [layer.noise_in.clone() for layer in network.noisy_layers()]

    online, target = noise(learner.actor), noise(learner.target_critic)
    metrics = learner.update(batch())
    assert math.isfinite(metrics.critic_loss) and metrics.noisy_sigma > 0
    online_after, target_after = noise(learner.actor), noise(learner.target_critic)
    assert all(not torch.equal(a, b) for a, b in zip(online, online_after, strict=True))
    assert all(not torch.equal(a, b) for a, b in zip(target, target_after, strict=True))
    # The online and target networks' noise are drawn apart.
    assert all(not torch.equal(a, b) for a, b in zip(online_after, target_after, strict=True))
    # Linesight's weight decay leaves the noise scales alone (the optimiser's step is
    # switched off here, so only the decay acts).
    decaying = IQNLearner(
        4, _tiny(noisy_nets=True, weight_decay_lr_ratio=100.0, lr_schedule=((0, 1e-3),)), seed=2
    )
    decaying.optimizer.step = lambda: None  # type: ignore[method-assign]
    before = {name: value.clone() for name, value in decaying.actor.named_parameters()}
    decaying.update(batch())
    for name, value in decaying.actor.named_parameters():
        if name.endswith("_sigma"):
            assert torch.equal(value, before[name]), name
        else:
            assert torch.allclose(value, before[name] * 0.9, atol=1e-7), name


def test_a_noisy_learner_with_priorities_learns_a_two_action_problem() -> None:
    settings = _tiny(
        noisy_nets=True,
        prioritized_replay=True,
        target_action="double",
        lr_schedule=((0, 3e-3),),
        weight_decay_lr_ratio=0.0,
        batch_size=64,
    )
    learner = IQNLearner(4, settings, seed=1)
    rng = np.random.default_rng(0)
    left, right = 0, 2
    for _ in range(300):
        observations = rng.normal(size=(64, 4))
        chosen = rng.choice([left, right], size=64)
        good = (observations[:, 0] > 0) == (chosen == right)
        weights = torch.as_tensor(rng.uniform(0.5, 1.0, size=64), dtype=torch.float32)
        learner.update(
            _batch(observations, learner.actions.commands[chosen], good.astype(np.float32)),
            weights=weights,
        )
        assert learner.last_row_losses is not None and learner.last_row_losses.shape == (64,)
    test = torch.as_tensor(rng.normal(size=(400, 4)), dtype=torch.float32)
    with torch.no_grad():
        q = learner.actor.mean_q(test, fixed=True)
    prefers_right = (q[:, right] > q[:, left]).numpy()
    assert (prefers_right == (test[:, 0] > 0).numpy()).mean() > 0.85


def test_a_car_copy_from_the_published_weights_drives_with_new_noise_each_decision(
    tmp_path: Path,
) -> None:
    settings = _tiny(
        noisy_nets=True,
        noisy_sigma0=8.0,  # large, so the noise visibly changes the greedy choice
        epsilon_schedule=((0, 0.0),),
        epsilon_boltzmann_schedule=((0, 0.0),),
    )
    learner = _shared(tmp_path, settings)
    server = learner.serve()
    link = RemoteLearnerLink(tmp_path, "lg-m01")
    try:
        learner.publish()
        payload = torch.load(io.BytesIO(server._actor[1]), weights_only=True)
        assert {"advantage.0.weight_sigma", "value.2.bias_sigma"} <= set(payload["actor"])
        car = IQNLearner(OBS, settings, seed=9)  # a car's own copy, its own seed
        assert link.sync(car) and car.epsilon == 0.0
        for ours, theirs in zip(
            car.actor.parameters(), learner.learner.actor.parameters(), strict=True
        ):
            assert torch.equal(ours, theirs)
        observation = np.random.default_rng(1).normal(size=OBS).astype(np.float32)
        # Training race: new noise for every decision, and the choice is greedy on it.
        drawn, chosen = [], set()
        for _ in range(60):
            chosen.add(tuple(car.act(observation, deterministic=False).tolist()))
            assert car.last_greedy  # no epsilon: the noise is the exploration
            drawn.append(car.actor.noisy_layers()[0].noise_in.clone())
        assert len({tuple(noise.tolist()) for noise in drawn}) == 60
        assert len(chosen) > 1
        # Test laps: the mean weights, the same every time, as the test-lap driver drives
        # and as the learner's own network would.
        greedy = car.act(observation, deterministic=True).tolist()
        for _ in range(5):
            car.act(observation, deterministic=False)
            assert car.act(observation, deterministic=True).tolist() == greedy
        assert list(_ActorDriver(car.actor).act(observation).as_tuple()) == greedy
        assert list(_ActorDriver(learner.learner.actor).act(observation).as_tuple()) == greedy
    finally:
        link.close()
        server.close()


def test_loading_across_noisy_nets_on_and_off_is_refused_with_a_clear_message(
    tmp_path: Path,
) -> None:
    noisy_settings = _tiny(noisy_nets=True)
    noisy = IQNLearner(5, noisy_settings, seed=1)
    plain = IQNLearner(5, _tiny(), seed=1)
    for target, source, made in ((plain, noisy, "on"), (noisy, plain, "off")):
        state = source.state_dict()
        with pytest.raises(IQNError, match=f"made with noisy nets {made}"):
            target.load_state_dict(state)
        with pytest.raises(IQNError, match="cannot switch noisy nets on or off"):
            target.load_weights({**state, "rows": 1})
        champion = {key: value for key, value in state.items() if key != "target_critic"}
        with pytest.raises(IQNError, match="noisy nets"):
            target.load_weights(champion)
    # The same settings load as before, noise scales included.
    again = IQNLearner(5, noisy_settings, seed=7)
    again.load_state_dict(noisy.state_dict())
    for ours, theirs in zip(again.actor.parameters(), noisy.actor.parameters(), strict=True):
        assert torch.equal(ours, theirs)
    # A league's learner restarted with noisy nets switched: refused, not quietly rebuilt.
    first = _shared(tmp_path / "a", _tiny(noisy_nets=True))
    (tmp_path / "a").mkdir()
    first.save()
    saved = load_state(tmp_path / "a" / shared_learner.LEARNER_STATE_FILE)  # as the tool does
    with pytest.raises(IQNError, match="made with noisy nets on"):
        _shared(tmp_path / "b", _tiny()).restore(saved)


# --------------------------------------------------------------------------------------
# The settings file
# --------------------------------------------------------------------------------------


def test_the_rainbow_settings_file_is_g995_with_rainbows_parts() -> None:
    g995 = IQNSettings.from_toml(FOLDER / "linesight-v2-g995.toml")
    rainbow = IQNSettings.from_toml(FOLDER / "rainbow-g995.toml")
    changed = {
        item.name
        for item in dataclasses.fields(IQNSettings)
        if getattr(g995, item.name) != getattr(rainbow, item.name)
    }
    assert changed == {
        "target_action", "prioritized_replay", "noisy_nets", "epsilon_schedule",
        "epsilon_boltzmann_schedule",
    }  # fmt: skip
    assert rainbow.target_action == "double" and rainbow.n_steps == 3 and rainbow.dueling
    assert rainbow.prioritized_replay and rainbow.per_alpha == 0.5
    assert rainbow.per_beta_at(0) == pytest.approx(0.4)
    assert rainbow.per_beta_at(15_000_000) == pytest.approx(1.0)
    assert rainbow.per_epsilon > 0
    assert rainbow.noisy_nets and rainbow.noisy_sigma0 == 0.5
    for frames in (0, 100_000, 10**9):
        assert rainbow.epsilon_at(frames) == 0.0 and rainbow.epsilon_boltzmann_at(frames) == 0.0
    # The same car recipe as the g995 IQN.
    assert recipe_problems(load_config(FOLDER / "cars-short-g995.toml"), rainbow) == []
    assert rainbow.fingerprint() != g995.fingerprint()
    text = (FOLDER / "rainbow-g995.toml").read_text(encoding="utf-8")
    header = text.split("[actions]")[0]
    assert "EXPERIMENTAL" in header
    assert "cars-short-g995.toml" in header
    # A learner of it builds and acts.
    learner = IQNLearner(OBS, rainbow, seed=0)
    assert len(learner.actor.noisy_layers()) == 4
    command = learner.act(np.zeros(OBS, dtype=np.float32))
    assert command.shape == (3,) and learner.last_greedy
