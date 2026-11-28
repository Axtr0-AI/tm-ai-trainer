"""The fast learner: the same learning as the lean one, with five waits for the card an update."""

from __future__ import annotations

import collections
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import load_config
from tmrl_speedrun.fast_learner import FastSACLearner
from tmrl_speedrun.forever_league import SharedLearnerSpec
from tmrl_speedrun.lean_learner import LeanSACLearner
from tmrl_speedrun.networks import SIMBA, learner_class
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.shared_learner import SharedLearner

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
OBS = 189


def _config(**changes: Any) -> Any:
    """The leagues' recipe (four pedal modes, a limit on the driver's step), small layers."""

    config = load_config(RECIPE)
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm, **{"hidden_sizes": (24, 24), "device": "cpu", **changes}
        ),
    )


def _learner(kind: type[SACLearner], **changes: Any) -> Any:
    config = _config(**changes)
    return kind(OBS, config.algorithm, seed=7, policy_guard=config.policy_guard)


def _replay(rows: int = 600) -> ReplayBuffer:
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


def _same_learning(first: Any, second: Any) -> bool:
    return (
        _same(first.actor.state_dict(), second.actor.state_dict())
        and _same(first.critic.state_dict(), second.critic.state_dict())
        and _same(first.target_critic.state_dict(), second.target_critic.state_dict())
        and bool(torch.equal(first.log_alpha, second.log_alpha))
    )


class DrawnChoiceLearner(FastSACLearner):
    """The fast learner with its switched-off saving on: targets for the drawn choice only."""

    judge_drawn_choice_only = True


def _side_by_side(
    steps: int = 10, kind: type[SACLearner] = FastSACLearner, **changes: Any
) -> tuple[Any, Any, int]:
    lean, fast = _learner(LeanSACLearner, **changes), _learner(kind, **changes)
    replay = _replay()
    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    rolled_back = 0
    for _step in range(steps):
        batch = replay.sample(64)
        lean_metrics = lean.update(batch, generator=generator_a)
        fast_metrics = fast.update(batch, generator=generator_b)
        assert dataclasses.asdict(lean_metrics) == dataclasses.asdict(fast_metrics)
        rolled_back += int(fast_metrics.actor_update_rolled_back)
    assert lean.updates == fast.updates == steps
    return lean, fast, rolled_back


@pytest.mark.parametrize(
    "changes",
    [{}, {"drop_top_quantiles": 5}, {"max_actor_step_kl": None}],
    ids=["leagues-recipe", "truncated-targets", "no-step-limit"],
)
def test_the_fast_learner_learns_exactly_what_the_lean_one_does(changes: dict[str, Any]) -> None:
    lean, fast, _rolled_back = _side_by_side(**changes)
    assert isinstance(fast, FastSACLearner)
    # Bit for bit: every weight of the driver and of all critics, and the temperature.
    assert _same_learning(lean, fast)
    # One wait before the critics' step, two for the guard on the driver's step, one before
    # the temperature's step, one for the last checks and all the metrics.
    waits = 4 if changes.get("max_actor_step_kl", 0.05) is None else 5
    assert fast.read_backs == waits * 10


@pytest.mark.parametrize("changes", [{}, {"drop_top_quantiles": 5}], ids=["plain", "truncated"])
def test_judging_only_the_drawn_choice_gives_the_same_bits_on_the_processor(
    changes: dict[str, Any],
) -> None:
    assert FastSACLearner.judge_drawn_choice_only is False  # off unless asked for
    lean, drawn, _rolled_back = _side_by_side(kind=DrawnChoiceLearner, **changes)
    assert _same_learning(lean, drawn)


def test_a_step_that_is_too_big_is_rolled_back_the_same_way() -> None:
    lean, fast, rolled_back = _side_by_side(max_actor_step_kl=1e-9)
    assert rolled_back == 10  # every step was over the limit, so the guard was exercised
    assert _same_learning(lean, fast)


def test_the_fast_update_waits_for_the_card_five_times(monkeypatch: pytest.MonkeyPatch) -> None:
    replay = _replay()
    batch = replay.sample(64)
    counts: collections.Counter[str] = collections.Counter()
    for name in ("item", "cpu", "tolist"):
        original = getattr(torch.Tensor, name)

        def counting(self: torch.Tensor, *args: Any, _o: Any = original, _n: str = name) -> Any:
            counts[_n] += 1
            return _o(self, *args)

        monkeypatch.setattr(torch.Tensor, name, counting)
    waits = {}
    for kind in (LeanSACLearner, FastSACLearner):
        learner = _learner(kind)
        learner.update(batch)
        counts.clear()
        learner.update(batch)
        waits[kind.__name__] = dict(counts)
    fast = waits["FastSACLearner"]
    # Five grouped reads. What is left as .item() is Adam reading its own step counters,
    # one per weight tensor, which live on the processor (see the next test).
    assert fast.get("tolist", 0) == 5 and fast.get("cpu", 0) == 0
    weight_tensors = len(list(learner.actor.parameters())) + len(list(learner.critic.parameters()))
    assert fast.get("item", 0) == weight_tensors + 1
    assert sum(fast.values()) < sum(waits["LeanSACLearner"].values()) / 2


def test_a_loaded_optimizer_keeps_its_step_counters_on_the_processor() -> None:
    lean, fast, _rolled_back = _side_by_side(steps=3)
    state = fast.state_dict()
    again = _learner(FastSACLearner)
    again.load_state_dict(state)
    for optimizer in (again.actor_optimizer, again.critic_optimizer, again.alpha_optimizer):
        steps = [entry["step"] for entry in optimizer.state.values()]
        assert steps and all(step.device.type == "cpu" for step in steps)
        # Everything else of the optimizer's state is where the weights are.
        assert all(
            value.device == again.device
            for entry in optimizer.state.values()
            for key, value in entry.items()
            if key != "step" and torch.is_tensor(value)
        )
    # ... and the reloaded learner goes on exactly as the lean one reloaded the same way.
    lean_again = _learner(LeanSACLearner)
    lean_again.load_state_dict(lean.state_dict())
    replay = _replay()
    generator_a = torch.Generator(device="cpu").manual_seed(9)
    generator_b = torch.Generator(device="cpu").manual_seed(9)
    for _step in range(4):
        batch = replay.sample(64)
        assert dataclasses.asdict(lean_again.update(batch, generator=generator_a)) == (
            dataclasses.asdict(again.update(batch, generator=generator_b))
        )
    assert _same_learning(lean_again, again)


def _with(batch: ReplayBatch, **changes: Any) -> ReplayBatch:
    return dataclasses.replace(batch, **changes)


def test_a_bad_number_stops_the_fast_update_before_anything_is_learned_from_it() -> None:
    replay = _replay()
    batch = replay.sample(64)
    rewards = batch.rewards.copy()
    rewards[3] = np.nan
    learner = _learner(FastSACLearner)
    critic = {name: value.clone() for name, value in learner.critic.state_dict().items()}
    actor = {name: value.clone() for name, value in learner.actor.state_dict().items()}
    with pytest.raises(FloatingPointError, match="non-finite replay tensor"):
        learner.update(_with(batch, rewards=rewards))
    assert _same(critic, learner.critic.state_dict())
    assert _same(actor, learner.actor.state_dict())
    assert learner.updates == 0
    # ... and the learner still works afterwards, with nothing left over from the fault.
    learner.update(batch)
    assert learner.updates == 1


def test_flags_that_are_not_0_or_1_are_refused_like_before() -> None:
    replay = _replay()
    batch = replay.sample(64)
    flags = batch.terminated.astype(np.float32)
    flags[5] = 0.5
    for kind in (LeanSACLearner, FastSACLearner):
        learner = _learner(kind)
        critic = {name: value.clone() for name, value in learner.critic.state_dict().items()}
        with pytest.raises(ValueError, match="terminated flags must be binary"):
            learner.update(_with(batch, terminated=flags))
        assert _same(critic, learner.critic.state_dict())
        assert learner.updates == 0


def test_a_bad_driver_loss_stops_the_fast_update_before_the_driver_changes() -> None:
    replay = _replay()
    batch = replay.sample(64)
    learner = _learner(FastSACLearner)
    actor = {name: value.clone() for name, value in learner.actor.state_dict().items()}
    original = learner._reference_policy_kl

    def broken(observations: Any) -> Any:
        return original(observations) + float("nan")

    learner._reference_policy_kl = broken  # type: ignore[method-assign]
    with pytest.raises(FloatingPointError, match="non-finite actor loss"):
        learner.update(batch)
    assert _same(actor, learner.actor.state_dict())
    assert learner.updates == 0


def test_a_league_asks_for_the_fast_learner_by_its_record() -> None:
    assert learner_class(None, fast=True) is FastSACLearner
    assert learner_class(None, lean=True) is LeanSACLearner
    simba = learner_class(SIMBA, fast=True)
    assert issubclass(simba, FastSACLearner) and simba.__name__ == "SimbaFastSACLearner"
    spec = SharedLearnerSpec(fast_update=True, lean_update=True)
    assert spec.to_json()["fast_update"] is True
    assert SharedLearnerSpec.from_json(spec.to_json()) == spec
    assert "fast_update" not in SharedLearnerSpec().to_json()
    assert SharedLearnerSpec.from_json({"device": "cuda"}).fast_update is False


def test_the_shared_learner_builds_the_fast_learner(tmp_path: Path) -> None:
    config = _config()
    shared = SharedLearner(
        config, OBS, tmp_path, device="cpu", batch_size=64, capacity=1000,
        lean_update=True, fast_update=True, log=lambda _line: None,
    )  # fmt: skip
    assert isinstance(shared.learner, FastSACLearner)
    assert shared.status(running=False)["fast_update"] is True
