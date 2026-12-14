"""The graph learner: on the processor, the same learning as the fast learner, bit for bit.

Nothing is recorded on the processor (recording needs the graphics card); these tests check
the rewritten update that the card records, the late reading of its checks, and how it
undoes an update whose numbers went bad. ``tools/check_graph_learner.py`` checks the
recording itself on the card.
"""

from __future__ import annotations

import collections
import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tmrl_speedrun.algorithms.sac import SACLearner, quantile_huber_loss
from tmrl_speedrun.config import TemperatureControlConfig, load_config
from tmrl_speedrun.fast_learner import FastSACLearner
from tmrl_speedrun.graph_learner import GraphSACLearner, as_saved_by_plain_adam
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"
OBS = 189


class LateGraphLearner(GraphSACLearner):
    """Reads its checks two updates late on the processor too, as it does on the card."""

    defer_checks = True


def _learner(kind: type[SACLearner], *, temperature: bool = False, **changes: Any) -> Any:
    """The leagues' recipe as the shared learner runs it (no limit on the driver's step),
    with small layers."""

    config = load_config(RECIPE)
    changes = {"hidden_sizes": (24, 24), "device": "cpu", "max_actor_step_kl": None, **changes}
    algorithm = dataclasses.replace(config.algorithm, **changes)
    options: dict[str, Any] = {}
    if temperature:
        options["temperature_control"] = TemperatureControlConfig(mode="fixed_source_v1")
    return kind(OBS, algorithm, seed=7, policy_guard=None, **options)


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


def _everything(learner: Any) -> dict[str, torch.Tensor]:
    """Every number an update changes: weights, targets, temperature and Adam's state."""

    values = {
        f"{part}.{key}": value.detach().clone()
        for part, module in (
            ("actor", learner.actor),
            ("critic", learner.critic),
            ("target", learner.target_critic),
        )
        for key, value in module.state_dict().items()
    }
    values["log_alpha"] = learner.log_alpha.detach().clone()
    for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        for index, entry in getattr(learner, name).state_dict()["state"].items():
            for key, value in entry.items():
                values[f"{name}.{index}.{key}"] = torch.as_tensor(value).detach().clone()
    return values


def _same(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def _side_by_side(
    kind: type[SACLearner] = GraphSACLearner, steps: int = 10, **changes: Any
) -> tuple[Any, Any, list[Any], list[Any]]:
    fast, graph = _learner(FastSACLearner, **changes), _learner(kind, **changes)
    replay = _replay()
    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    fast_metrics, graph_metrics = [], []
    for _step in range(steps):
        batch = replay.sample(64)
        fast_metrics.append(dataclasses.asdict(fast.update(batch, generator=generator_a)))
        graph_metrics.append(dataclasses.asdict(graph.update(batch, generator=generator_b)))
    assert fast.updates == graph.updates == steps
    return fast, graph, fast_metrics, graph_metrics


@pytest.mark.parametrize(
    "changes",
    [{}, {"drop_top_quantiles": 5}, {"temperature": True}, {"n_step": 10}],
    ids=["leagues-recipe", "truncated-targets", "fixed-temperature", "ten-steps"],
)
def test_the_rewritten_update_learns_exactly_what_the_fast_one_does(
    changes: dict[str, Any],
) -> None:
    fast, graph, fast_metrics, graph_metrics = _side_by_side(**changes)
    assert graph._rewritten()
    assert graph_metrics == fast_metrics
    # Bit for bit: every weight, the targets, the temperature and Adam's state.
    assert _same(_everything(fast), _everything(graph))
    # Read before each of the three steps and once at the end, as the fast learner reads.
    steps = 3 if changes.get("temperature") else 4
    assert graph.read_backs == steps * 10


def test_without_a_generator_the_same_random_numbers_are_drawn() -> None:
    fast, graph = _learner(FastSACLearner), _learner(GraphSACLearner)
    replay = _replay()
    for step in range(6):
        batch = replay.sample(64)
        torch.manual_seed(100 + step)
        first = dataclasses.asdict(fast.update(batch))
        torch.manual_seed(100 + step)
        assert dataclasses.asdict(graph.update(batch)) == first
    assert _same(_everything(fast), _everything(graph))


def test_read_late_it_still_learns_exactly_what_the_fast_one_does() -> None:
    fast, late, fast_metrics, late_metrics = _side_by_side(kind=LateGraphLearner)
    assert _same(_everything(fast), _everything(late))
    # The first update runs step by step (Adam has no state yet to undo to); after that
    # each update's numbers come back two updates later.
    assert late_metrics[1] == late_metrics[2] == fast_metrics[0]
    for step in range(3, 10):
        assert late_metrics[step] == fast_metrics[step - 2]
    assert late.settle() == late.settle()  # nothing left on its way back
    assert dataclasses.asdict(late.settle()) == fast_metrics[-1]


def test_the_choice_is_drawn_as_torch_multinomial_draws_it() -> None:
    learner = _learner(GraphSACLearner)
    rng = np.random.default_rng(1)
    for trial in range(20):
        logits = torch.as_tensor(rng.normal(scale=3.0, size=(257, 4)), dtype=torch.float32)
        probabilities = torch.softmax(logits, dim=-1)
        first = torch.Generator().manual_seed(trial)
        second = torch.Generator().manual_seed(trial)
        expected = torch.multinomial(probabilities, 1, replacement=True, generator=first)
        assert torch.equal(learner._draw_choice(probabilities, second), expected)
        # ... and both leave the random numbers in the same place.
        assert torch.equal(torch.rand(3, generator=first), torch.rand(3, generator=second))


@pytest.mark.parametrize("kappa", [1.0, 0.7])
def test_the_quantile_loss_is_the_same(kappa: float) -> None:
    learner = _learner(GraphSACLearner, quantile_huber_kappa=kappa)
    rng = np.random.default_rng(2)
    predictions = torch.as_tensor(rng.normal(size=(64, learner.num_quantiles)), dtype=torch.float32)
    targets = torch.as_tensor(rng.normal(size=(64, learner.num_quantiles)), dtype=torch.float32)
    expected = quantile_huber_loss(predictions, targets, learner.quantile_fractions, kappa=kappa)
    assert torch.equal(learner._huber(predictions, targets), expected)


def test_a_new_entropy_target_reaches_the_update() -> None:
    fast, graph = _learner(FastSACLearner), _learner(GraphSACLearner)
    replay = _replay()
    generator_a = torch.Generator().manual_seed(5)
    generator_b = torch.Generator().manual_seed(5)
    for step in range(8):
        if step == 4:  # as the shared learner's follow_champion sets it
            fast.target_entropy = graph.target_entropy = -3.5
        batch = replay.sample(64)
        assert dataclasses.asdict(fast.update(batch, generator=generator_a)) == (
            dataclasses.asdict(graph.update(batch, generator=generator_b))
        )
    assert float(graph._entropy_target) == -3.5
    assert _same(_everything(fast), _everything(graph))


def test_updates_it_does_not_rewrite_run_as_the_fast_learner_runs_them() -> None:
    # The leagues' recipe as written, with its limit on the driver's step: not rewritten.
    fast, graph, fast_metrics, graph_metrics = _side_by_side(max_actor_step_kl=0.05)
    assert not graph._rewritten()
    assert graph_metrics == fast_metrics
    assert _same(_everything(fast), _everything(graph))
    three = _learner(
        GraphSACLearner, pedal_modes=3, hybrid_mode_distribution="legacy_categorical_v1"
    )
    assert not three._rewritten()


def _with(batch: ReplayBatch, **changes: Any) -> ReplayBatch:
    return dataclasses.replace(batch, **changes)


def _bad_rewards(batch: ReplayBatch) -> ReplayBatch:
    rewards = batch.rewards.copy()
    rewards[3] = np.nan
    return _with(batch, rewards=rewards)


def test_a_bad_number_stops_the_update_before_anything_is_learned_from_it() -> None:
    replay = _replay()
    batch = replay.sample(64)
    learner = _learner(GraphSACLearner)
    before = _everything(learner)
    with pytest.raises(FloatingPointError, match="non-finite replay tensor"):
        learner.update(_bad_rewards(batch))
    assert _same(before, _everything(learner))
    assert learner.updates == 0
    learner.update(batch)
    assert learner.updates == 1


def test_read_late_a_failed_update_undoes_itself_and_the_error_comes_two_updates_later() -> None:
    replay = _replay()
    late = _learner(LateGraphLearner)
    for _step in range(3):
        late.update(replay.sample(64))
    before = _everything(late)
    late.update(_bad_rewards(replay.sample(64)))  # nothing read yet: no error yet
    # ... but nothing of it was kept: weights, targets, temperature and Adam's state.
    assert _same(before, _everything(late))
    late.update(replay.sample(64))
    with pytest.raises(FloatingPointError, match="non-finite replay tensor"):
        late.update(replay.sample(64))
    # The update after the failed one was learned; the learner still works.
    late.update(replay.sample(64))
    late.settle()


def test_read_late_nothing_is_saved_before_the_checks_are_read() -> None:
    replay = _replay()
    late = _learner(LateGraphLearner)
    for _step in range(3):
        late.update(replay.sample(64))
    late.update(_bad_rewards(replay.sample(64)))
    with pytest.raises(FloatingPointError, match="non-finite replay tensor"):
        late.state_dict()


@pytest.mark.parametrize("kind", [GraphSACLearner, LateGraphLearner])
def test_flags_that_are_not_0_or_1_are_refused_like_before(kind: type[SACLearner]) -> None:
    replay = _replay()
    learner = _learner(kind)
    for _step in range(2):
        learner.update(replay.sample(64))
    batch = replay.sample(64)
    flags = batch.terminated.astype(np.float32)
    flags[5] = 0.5
    before = _everything(learner)
    with pytest.raises(ValueError, match="terminated flags must be binary"):
        learner.update(_with(batch, terminated=flags))
        learner.settle()
    assert _same(before, _everything(learner))


def test_n_steps_out_of_range_are_refused_before_anything_is_computed() -> None:
    replay = _replay()
    batch = replay.sample(64)
    steps = np.asarray(batch.n_steps).copy()
    steps[0] = 9  # over the recipe's five
    learner = _learner(GraphSACLearner)
    with pytest.raises(ValueError, match="outside the configured return horizon"):
        learner.update(_with(batch, n_steps=steps))
    with pytest.raises(ValueError, match="batch shape mismatch"):
        learner.update(_with(batch, rewards=batch.rewards[:10]))
    assert learner.updates == 0


def test_the_rewritten_update_reads_back_nothing_but_its_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replay = _replay()
    batches = [replay.sample(64) for _step in range(6)]
    counts: collections.Counter[str] = collections.Counter()
    for name in ("item", "cpu", "tolist", "numpy"):
        original = getattr(torch.Tensor, name)

        def counting(self: torch.Tensor, *args: Any, _o: Any = original, _n: str = name) -> Any:
            counts[_n] += 1
            return _o(self, *args)

        monkeypatch.setattr(torch.Tensor, name, counting)
    late = _learner(LateGraphLearner)
    for batch in batches[:5]:
        late.update(batch)
    counts.clear()
    late.update(batches[5])
    weight_tensors = len(list(late.actor.parameters())) + len(list(late.critic.parameters()))
    # One read: the results of the update two before. What is left as .item() is the plain
    # Adam reading its own step counters on the processor (the card's Adam keeps them on
    # the card).
    assert counts.get("tolist", 0) == 1
    assert counts.get("cpu", 0) == 0 and counts.get("numpy", 0) == 0
    assert counts.get("item", 0) == weight_tensors + 1


def test_saved_states_load_into_either_learner_and_go_on_the_same() -> None:
    fast, graph, _fast_metrics, _graph_metrics = _side_by_side(steps=3)
    fast_again, graph_again = _learner(FastSACLearner), _learner(GraphSACLearner)
    fast_again.load_state_dict(graph.state_dict())
    graph_again.load_state_dict(fast.state_dict())
    replay = _replay()
    generator_a = torch.Generator().manual_seed(9)
    generator_b = torch.Generator().manual_seed(9)
    for _step in range(4):
        batch = replay.sample(64)
        assert dataclasses.asdict(fast_again.update(batch, generator=generator_a)) == (
            dataclasses.asdict(graph_again.update(batch, generator=generator_b))
        )
    assert _same(_everything(fast_again), _everything(graph_again))


def test_a_capturable_adams_state_is_saved_as_the_plain_adam_saves_it() -> None:
    step = torch.tensor(12.0)
    exp_avg = torch.ones(3)
    saved = {
        "state": {0: {"step": step, "exp_avg": exp_avg}},
        "param_groups": [{"lr": 1e-3, "capturable": True, "params": [0]}],
    }
    plain = as_saved_by_plain_adam(saved, torch)
    assert plain["param_groups"] == [{"lr": 1e-3, "capturable": False, "params": [0]}]
    assert plain["state"][0]["step"] is not step  # a copy on the processor
    assert float(plain["state"][0]["step"]) == 12.0
    assert plain["state"][0]["exp_avg"] is exp_avg
    # The live state is left as it was.
    assert saved["param_groups"][0]["capturable"] is True
    assert saved["state"][0]["step"] is step


def test_on_the_processor_nothing_is_recorded() -> None:
    graph = _learner(GraphSACLearner)
    replay = _replay()
    for _step in range(5):
        graph.update(replay.sample(64))
    assert graph.graph_captures == graph.graph_replays == 0
    assert graph.graph_error is None
    assert not graph._capturable()
    groups = [group for optimizer in graph._optimizers() for group in optimizer.param_groups]
    assert not any(group.get("capturable") for group in groups)
