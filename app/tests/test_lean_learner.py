"""The lean learner: the same learning as SACLearner, with fewer waits for the graphics card."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_league import SharedLearnerSpec
from tmrl_speedrun.lean_learner import LeanSACLearner
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.shared_learner import SharedLearner

ROOT = Path(__file__).resolve().parents[1]
OBS = 136


def _config() -> Any:
    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2.toml")
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm,
            hidden_sizes=(16, 16),
            device="cpu",
            warmup_steps=32,
            max_actor_step_kl=None,
        ),
    )


def _learner(kind: type[SACLearner]) -> SACLearner:
    config = _config()
    return kind(OBS, config.algorithm, seed=7, policy_guard=config.policy_guard)


def _replay(rows: int = 400) -> ReplayBuffer:
    rng = np.random.default_rng(3)
    replay = ReplayBuffer(rows, OBS, seed=11)
    for index in range(rows):
        pedal = int(rng.integers(4))
        replay.add(
            rng.normal(size=OBS).astype(np.float32),
            (float(rng.uniform(-1, 1)), float(pedal in (1, 3)), float(pedal in (2, 3))),
            float(rng.normal()),
            rng.normal(size=OBS).astype(np.float32),
            index % 50 == 49,
            False,
            {name: 0.0 for name in REWARD_COMPONENTS},
            n_steps=1 + index % 5,
        )
    return replay


def _same(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def test_the_lean_learner_learns_exactly_what_the_plain_one_does() -> None:
    plain, lean = _learner(SACLearner), _learner(LeanSACLearner)
    assert isinstance(lean, LeanSACLearner) and lean.distributional and not lean.crossq
    replay = _replay()
    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    for _step in range(12):
        batch = replay.sample(64)
        plain_metrics = plain.update(batch, generator=generator_a)
        lean_metrics = lean.update(batch, generator=generator_b)
        assert dataclasses.asdict(plain_metrics) == dataclasses.asdict(lean_metrics)
    # Bit for bit: every weight of the driver and of both critics, and the temperature.
    assert _same(plain.actor.state_dict(), lean.actor.state_dict())
    assert _same(plain.critic.state_dict(), lean.critic.state_dict())
    assert _same(plain.target_critic.state_dict(), lean.target_critic.state_dict())
    assert torch.equal(plain.log_alpha, lean.log_alpha)
    assert plain.updates == lean.updates == 12
    # Four waits for the checks per update (one before each optimizer step and one at the
    # end), where the plain learner makes one per tensor.
    assert lean.read_backs == 4 * 12


def test_the_lean_learner_counts_far_fewer_waits_than_the_plain_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replay = _replay()
    batch = replay.sample(64)
    counts = {"item": 0}
    original = torch.Tensor.item

    def counting(self: torch.Tensor) -> Any:
        counts["item"] += 1
        return original(self)

    monkeypatch.setattr(torch.Tensor, "item", counting)
    waits = {}
    for kind in (SACLearner, LeanSACLearner):
        learner = _learner(kind)
        counts["item"] = 0
        learner.update(batch)
        waits[kind.__name__] = counts["item"]
    # What is left in the lean update is the metrics and a few values the optimizers read
    # on the processor; the per-tensor checks are gone.
    assert waits["SACLearner"] - waits["LeanSACLearner"] >= 30
    assert waits["LeanSACLearner"] < waits["SACLearner"] / 2


def _with(batch: ReplayBatch, **changes: Any) -> ReplayBatch:
    return dataclasses.replace(batch, **changes)


def test_a_bad_number_stops_the_lean_update_before_anything_is_learned_from_it() -> None:
    replay = _replay()
    batch = replay.sample(64)
    rewards = batch.rewards.copy()
    rewards[3] = np.nan
    for kind in (SACLearner, LeanSACLearner):
        learner = _learner(kind)
        before = {name: value.clone() for name, value in learner.critic.state_dict().items()}
        actor_before = {name: value.clone() for name, value in learner.actor.state_dict().items()}
        with pytest.raises(FloatingPointError, match="non-finite replay tensor"):
            learner.update(_with(batch, rewards=rewards))
        assert _same(before, learner.critic.state_dict())
        assert _same(actor_before, learner.actor.state_dict())
        assert learner.updates == 0
        # ... and the learner still works afterwards, with nothing left over from the fault.
        learner.update(batch)
        assert learner.updates == 1


def test_a_bad_critic_stops_the_lean_update_before_the_driver_changes() -> None:
    replay = _replay()
    batch = replay.sample(64)
    for kind in (SACLearner, LeanSACLearner):
        learner = _learner(kind)
        with torch.no_grad():
            next(iter(learner.critic.parameters())).fill_(float("nan"))
        actor_before = {name: value.clone() for name, value in learner.actor.state_dict().items()}
        with pytest.raises(FloatingPointError, match="non-finite critic tensor"):
            learner.update(batch)
        assert _same(actor_before, learner.actor.state_dict())


def test_checks_outside_an_update_are_made_at_once() -> None:
    learner = _learner(LeanSACLearner)
    with pytest.raises(FloatingPointError, match="non-finite probe"):
        learner._require_finite("probe", torch.tensor([1.0, float("inf")]))
    assert learner.read_backs == 0


def test_a_shared_learner_can_use_the_lean_update(tmp_path: Path) -> None:
    plain = SharedLearner(_config(), OBS, tmp_path / "plain", batch_size=64, capacity=500)
    lean = SharedLearner(
        _config(), OBS, tmp_path / "lean", batch_size=64, capacity=500, lean_update=True
    )
    assert type(plain.learner) is SACLearner
    assert type(lean.learner) is LeanSACLearner
    assert plain.status(running=False)["lean_update"] is False
    assert lean.status(running=False)["lean_update"] is True
    # A state saved by one loads into the other: the lean learner adds nothing to it.
    lean.learner.load_state_dict(plain.learner.state_dict())
    plain.learner.load_state_dict(lean.learner.state_dict())


def test_a_league_records_that_its_learner_is_lean() -> None:
    spec = SharedLearnerSpec(lean_update=True)
    assert spec.to_json()["lean_update"] is True
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert "lean_update" not in SharedLearnerSpec().to_json()
    assert SharedLearnerSpec.from_json({"device": "cuda"}).lean_update is False


def test_a_critic_warm_up_holds_the_driver_still(tmp_path: Path) -> None:
    """After a change of reward the critics learn first; the driver is not touched."""

    from tmrl_speedrun import shared_learner
    from tmrl_speedrun.shared_learner import add_chunk

    learner = SharedLearner(
        _config(), OBS, tmp_path, batch_size=64, capacity=500, critic_warmup_updates=5
    )
    replay = _replay(300)
    chunk = {name: getattr(replay, name)[:300] for name in shared_learner.CHUNK_FIELDS}
    learner.rows += add_chunk(learner.replay, chunk)
    actor_before = {k: v.clone() for k, v in learner.learner.actor.state_dict().items()}
    critic_before = {k: v.clone() for k, v in learner.learner.critic.state_dict().items()}
    alpha_before = learner.learner.log_alpha.detach().clone()
    done = 0
    while learner.critic_warmup_left > 0:
        done += learner.train(0.0)
        assert _same(actor_before, learner.learner.actor.state_dict())
    # Five updates went to the critics alone: the driver, its temperature and the count of
    # real updates are untouched.
    assert learner.critic_warmup_done == 5 and learner.updates == 0 and done >= 5
    assert torch.equal(alpha_before, learner.learner.log_alpha.detach())
    assert not _same(critic_before, learner.learner.critic.state_dict())
    assert learner.status(running=True)["critic_warmup_left"] == 0
    # From here on the driver learns again.
    while learner.updates < 2:
        learner.train(0.0)
    assert not _same(actor_before, learner.learner.actor.state_dict())

    # What is left of a warm-up is saved with the learner, so the same league does not
    # warm up again at its next start; a changed recipe warms up as asked.
    (tmp_path / "half").mkdir()
    half = SharedLearner(
        _config(), OBS, tmp_path / "half", batch_size=64, capacity=500, critic_warmup_updates=9
    )
    half.rows += add_chunk(half.replay, chunk)
    while half.critic_warmup_done < 4:
        half.train(0.0)
    left = half.critic_warmup_left
    half.save()
    saved = torch.load(tmp_path / "half" / shared_learner.LEARNER_STATE_FILE, weights_only=False)
    again = SharedLearner(
        _config(), OBS, tmp_path / "half", batch_size=64, capacity=500, critic_warmup_updates=9
    )
    assert again.restore(saved)[0] and again.critic_warmup_left == left < 9
    changed = dataclasses.replace(
        _config(), algorithm=dataclasses.replace(_config().algorithm, gamma=0.995)
    )
    other = SharedLearner(
        changed, OBS, tmp_path / "other", batch_size=64, capacity=500, critic_warmup_updates=7
    )
    assert not other.restore(saved)[0] and other.critic_warmup_left == 7
    with pytest.raises(ValueError):
        SharedLearner(_config(), OBS, tmp_path / "bad", critic_warmup_updates=-1)
    spec = SharedLearnerSpec(critic_warmup_updates=10_000)
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert "critic_warmup_updates" not in SharedLearnerSpec().to_json()
