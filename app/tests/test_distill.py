"""The IQN-to-QR-SAC hand-over's arithmetic (src/tmrl_speedrun/distill.py): the action
mapping, the teacher's labels, the copying loss and fit, the steering spread, the reports,
the round files and the league start's files. Small networks on the processor only."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tmrl_speedrun import distill  # noqa: E402
from tmrl_speedrun.algorithms.iqn import ActionSet, IQNLearner, IQNSettings  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import _new_learner  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECIPE = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short-slow.toml"
FIXED = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short-slow-fixedtemp.toml"
OBS = 136


def _config(hidden: tuple[int, ...] = (24, 24), recipe: str = RECIPE) -> Any:
    config = load_config(ROOT / recipe)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
        algorithm=dataclasses.replace(config.algorithm, hidden_sizes=hidden, device="cpu"),
    )


def _tiny(**changes: Any) -> IQNSettings:
    values: dict[str, Any] = {
        "torso_sizes": (32, 32), "embedding_dim": 16, "head_hidden": 32, "batch_size": 32,
        "memory_schedule": ((0, 400, 64),), "samples_per_row": 0.0,
        "lr_schedule": ((0, 1e-3),), "publish_every_updates": 5, "mini_race_steps": 0,
    }  # fmt: skip
    values.update(changes)
    return IQNSettings(**values)


def _shaken(module: Any, seed: int, size: float = 0.3) -> Any:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * size)
    return module


def _states(count: int, size: int = OBS, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(count, size)).astype(np.float32)


# --------------------------------------------------------------------------------------
# 1. The mapping
# --------------------------------------------------------------------------------------

# index: (steering, gas, brake), the student's steering and pedal mode (0 coast, 1 gas,
# 2 brake, 3 both)
TABLE = {
    0: ((-1, 1, 0), -1, 1), 1: ((0, 1, 0), 0, 1), 2: ((1, 1, 0), 1, 1),
    3: ((-1, 0, 0), -1, 0), 4: ((0, 0, 0), 0, 0), 5: ((1, 0, 0), 1, 0),
    6: ((-1, 0, 1), -1, 2), 7: ((0, 0, 1), 0, 2), 8: ((1, 0, 1), 1, 2),
    9: ((-1, 1, 1), -1, 3), 10: ((0, 1, 1), 0, 3), 11: ((1, 1, 1), 1, 3),
}  # fmt: skip


def test_the_twelve_actions_map_as_the_table_says() -> None:
    actions = ActionSet(3, True)
    targets = distill.action_targets(actions)
    assert actions.count == 12
    for index, (command, steering, mode) in TABLE.items():
        assert tuple(actions.commands[index]) == command
        assert distill.target_of(actions, index) == (steering, mode)
        assert targets.steering[index] == steering and targets.mode[index] == mode
        # The goal is held just inside full lock (level 126 needs 0.99236).
        assert targets.goal[index] == pytest.approx(np.clip(steering, -0.993, 0.993))
        # Back to the action through ActionSet.index_of, from the raw and the held goal.
        for steer in (steering, targets.goal[index]):
            assert distill.greedy_index(actions, [steer], [mode])[0] == index
    # IQN's pedal order to QR-SAC's modes is [1, 0, 2, 3], its own inverse, and the
    # pedal_of_code array of ActionSet.
    pedal_to_mode = [TABLE[pedal * 3][2] for pedal in range(4)]
    assert pedal_to_mode == [1, 0, 2, 3] == list(actions.pedal_of_code)
    assert [pedal_to_mode[mode] for mode in pedal_to_mode] == [0, 1, 2, 3]


def test_the_mapping_is_generic() -> None:
    five = ActionSet(5, True)
    targets = distill.action_targets(five)
    assert sorted(set(targets.steering.tolist())) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    halves = [index for index in range(five.count) if abs(targets.steering[index]) == 0.5]
    assert halves and all(abs(targets.goal[index]) == 0.5 for index in halves)
    three_pedals = distill.action_targets(ActionSet(3, False))
    assert sorted(set(three_pedals.mode.tolist())) == [0, 1, 2]
    with pytest.raises(distill.DistillError):
        distill.action_targets(ActionSet(3, True), 0.0)


def test_a_students_pedal_decoding_is_its_cars() -> None:
    """For forced pedal logits, the mode the reports read is what HybridActor.sample
    sends as (throttle, brake)."""

    actor = _new_learner(_config(), OBS).actor
    states = _states(5)
    for mode in range(4):
        with torch.no_grad():
            actor.pedal_logits.weight.zero_()
            actor.joint_head.weight.zero_()
            biases = torch.full((4,), -20.0)
            if mode < 3:
                biases[mode] = 20.0
            actor.pedal_logits.bias.copy_(biases)
            actor.joint_head.bias.fill_(20.0 if mode == 3 else -20.0)
        steering, modes = distill.student_choices(actor, states)
        assert modes.tolist() == [mode] * 5
        with torch.inference_mode():
            action, _ = actor.sample(torch.as_tensor(states), deterministic=True)
        assert np.allclose(action[:, 0].numpy(), steering)
        expected = distill.commands_of(steering, modes)
        assert np.array_equal(action[:, 1:].numpy(), expected[:, 1:])
        assert action[0, 1].item() == float(mode in (1, 3))
        assert action[0, 2].item() == float(mode in (2, 3))


# --------------------------------------------------------------------------------------
# 2. Labels
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("noisy", [False, True], ids=["plain", "rainbow"])
def test_batched_labels_are_the_teachers_greedy_actions(noisy: bool) -> None:
    learner = IQNLearner(OBS, _tiny(noisy_nets=noisy), seed=3)
    _shaken(learner.actor, seed=4)
    learner.actor.eval()
    states = _states(300, seed=5)
    q, labels = distill.label_states(learner.actor, states, chunk=64)
    assert q.shape == (300, 12) and labels.dtype == np.int64
    gap = distill.top_two_gap(q)
    one_by_one = []
    for state in states:
        command = learner.act(state, deterministic=True)
        one_by_one.append(learner.actions.index_of(command)[0][0])
    differ = np.asarray(one_by_one) != labels
    # Batched and one-state arithmetic may choose otherwise only on a near-tie.
    assert np.all(gap[differ] < distill.TIE_GAP)
    assert differ.mean() < 0.01
    report = distill.label_mismatch(
        learner.actions, q, labels, learner.actions.commands[one_by_one]
    )
    assert report["differ_beyond_ties"] == 0 and report["not_exact_actions"] == 0


# --------------------------------------------------------------------------------------
# 3. The copying loss and the fit
# --------------------------------------------------------------------------------------


def test_the_copying_loss_is_finite_at_full_lock_and_leaves_the_spread_alone() -> None:
    actor = _new_learner(_config(), OBS).actor
    states = torch.as_tensor(_states(64))
    for goal in (-1.0, 1.0, -0.993, 0.993):
        steer = torch.full((64,), goal)
        modes = torch.randint(0, 4, (64,), generator=torch.Generator().manual_seed(1))
        actor.zero_grad(set_to_none=True)
        loss, parts = distill.copy_loss(actor, states, steer, modes)
        assert math.isfinite(float(loss.detach())) and parts["steer"] >= 0 and parts["pedal"] > 0
        assert parts["hold"] >= 0
        loss.backward()
        grad = actor.steering_head.weight.grad
        assert torch.count_nonzero(grad[1]) == 0  # the spread's row learns nothing
        assert torch.count_nonzero(grad[0]) > 0
        assert actor.steering_head.bias.grad[1] == 0
        assert torch.count_nonzero(actor.joint_head.weight.grad) > 0  # p(both) learns


def _steering_mean(actor: Any, value: float) -> None:
    """Make the steering's pre-tanh mean ``value`` in every state."""

    with torch.no_grad():
        actor.steering_head.weight[0].zero_()
        actor.steering_head.bias[0].fill_(value)


def test_the_hold_acts_in_pre_tanh_space_only_where_it_should() -> None:
    actor = _new_learner(_config(), OBS).actor
    states = torch.as_tensor(_states(16))
    modes = torch.zeros(16, dtype=torch.int64)
    edge = distill.lock_edge()
    assert edge == pytest.approx(math.atanh(0.993)) and distill.lock_edge(1.0) is None

    def hold_gradient(goal: float, mean: float) -> tuple[float, float]:
        _steering_mean(actor, mean)
        actor.zero_grad(set_to_none=True)
        loss, parts = distill.copy_loss(actor, states, torch.full((16,), goal), modes)
        loss.backward()
        return parts["hold"], float(actor.steering_head.bias.grad[0])

    # A full-lock label past the goal: the tanh-space error barely pulls (1 - tanh^2 is
    # 0.0007 at 4.2), the hold pulls the mean back, strongly.
    hold, grad = hold_gradient(0.993, 4.2)
    assert hold == pytest.approx((4.2 - edge) ** 2, rel=1e-4)
    assert grad == pytest.approx(
        2 * distill.HOLD_WEIGHT * (4.2 - edge)
        + 2 * (math.tanh(4.2) - 0.993) * (1 - math.tanh(4.2) ** 2),
        rel=1e-3,
    )
    # The same on the left, and from below the goal inside the band it pulls up.
    assert hold_gradient(-0.993, -4.2)[1] < -0.5
    hold, grad = hold_gradient(0.993, 2.5)
    assert hold == pytest.approx((2.5 - edge) ** 2, rel=1e-4) and grad < -0.1
    # Below the band (|tanh| under 0.95) only the tanh-space error acts: the turn-in.
    assert hold_gradient(0.993, 1.0)[0] == 0.0
    assert hold_gradient(-0.993, 2.5)[0] == 0.0  # wrong side: the tanh error turns it
    # Any other label: only a mean beyond the edge is held back.
    assert hold_gradient(0.0, 0.5)[0] == 0.0
    hold, grad = hold_gradient(0.0, -3.5)
    assert hold == pytest.approx((3.5 - edge) ** 2, rel=1e-4) and grad < -0.3
    # Without the hold, the old loss.
    _steering_mean(actor, 4.2)
    plain, parts = distill.copy_loss(
        actor, states, torch.full((16,), 0.993), modes, hold_weight=0.0
    )
    assert parts["hold"] == 0.0
    assert float(plain.detach()) == pytest.approx(parts["steer"] + parts["pedal"], rel=1e-6)


def test_a_hold_band_of_zero_pulls_an_under_steering_copy_up_to_full_lock() -> None:
    actor = _new_learner(_config(), OBS).actor
    states = torch.as_tensor(_states(16))
    modes = torch.zeros(16, dtype=torch.int64)
    edge = distill.lock_edge()
    _steering_mean(actor, 1.0)  # |tanh| 0.76: short of full lock, below the usual band
    actor.zero_grad(set_to_none=True)
    loss, parts = distill.copy_loss(actor, states, torch.full((16,), 0.993), modes, hold_band=0.0)
    loss.backward()
    assert parts["hold"] == pytest.approx((1.0 - edge) ** 2, rel=1e-4)
    assert float(actor.steering_head.bias.grad[0]) < -0.5  # pulled up, strongly
    # On the wrong side it still leaves the turn to the tanh error, and other labels are
    # held back only beyond the edge, as with the usual band.
    _steering_mean(actor, -1.0)
    _loss, parts = distill.copy_loss(actor, states, torch.full((16,), 0.993), modes, hold_band=0.0)
    assert parts["hold"] == 0.0
    _steering_mean(actor, 0.5)
    _loss, parts = distill.copy_loss(actor, states, torch.zeros(16), modes, hold_band=0.0)
    assert parts["hold"] == 0.0


def test_the_hold_keeps_full_lock_at_the_goal_not_beyond() -> None:
    """The critique of 2026-11-27: fitted in tanh space alone, a student's steering mean
    runs on deep inside a full-lock region (4.2 median, some at level 127 in its probe).
    With the hold it stays near atanh(0.993) = 2.83 there, the turn-in is learned as well,
    and nothing reaches level 127."""

    size = 4
    states = _states(10_000, size=size, seed=3)
    direction = np.random.default_rng(4).normal(size=size)
    score = states @ (direction / np.linalg.norm(direction))
    steer = np.where(score < -0.6, 0, np.where(score > 0.6, 2, 1))  # left, straight, right
    pedal = np.where(states[:, 0] > 1.0, 2, 0)  # brake or gas (IQN's pedal order)
    labels = (pedal * 3 + steer).astype(np.int64)
    actions = ActionSet(3, True)
    targets = distill.action_targets(actions)
    deep = np.abs(score) > 1.2
    found = {}
    for weight in (0.0, distill.HOLD_WEIGHT):
        torch.manual_seed(1)
        actor = _new_learner(_config((32, 32)), size).actor
        distill.fit_student(
            actor, states, targets.goal[labels], targets.mode[labels], steps=1500,
            batch_size=256, learning_rate=3e-3, final_rate=3e-4, hold_weight=weight, seed=1,
        )  # fmt: skip
        with torch.inference_mode():
            mean = actor.parameters_for_distribution(torch.as_tensor(states))[0][:, 0].numpy()
        steering, modes = distill.student_choices(actor, states)
        found[weight] = {
            "deep": np.abs(mean[deep]),
            "joint": distill.agreement(
                actions, targets, np.zeros((len(states), 12)), labels, steering, modes
            )["joint"],
            "lock": distill.lock_report(actor, states, labels, targets, "live_gamepad_v1"),
        }
    plain, held = found[0.0], found[distill.HOLD_WEIGHT]
    assert np.median(plain["deep"]) > 4.0  # the fault the hold is for
    assert np.percentile(held["deep"], 10) > 2.6
    assert 2.78 <= np.median(held["deep"]) <= 2.95
    assert np.percentile(held["deep"], 90) < 3.2
    assert held["joint"] > 0.97 and held["joint"] > plain["joint"] - 0.02
    lock = held["lock"]
    assert lock["states"] == int(np.sum(np.abs(targets.steering[labels]) == 1.0))
    assert lock["goal_mean"] == pytest.approx(math.atanh(0.993))
    assert lock["level_127"] == 0.0 and lock["level_126"] > 0.5
    assert lock["abs_mean"]["p50"] == pytest.approx(2.8, abs=0.1)
    assert lock["abs_mean"]["max"] < 4.0 < plain["lock"]["abs_mean"]["max"]
    assert lock["wrong_side"] < 0.02
    assert distill.lock_report(actor, states[:0], labels[:0], targets, "live_gamepad_v1") == {
        "states": 0, "goal_mean": distill.lock_edge(),
    }  # fmt: skip


def test_a_tiny_student_learns_a_tiny_teachers_choices() -> None:
    teacher = IQNLearner(8, _tiny(), seed=7)
    _shaken(teacher.actor, seed=8, size=0.2)
    states = _states(3000, size=8, seed=9)
    q, labels = distill.label_states(teacher.actor, states)
    shares = np.bincount(labels, minlength=12) / len(labels)
    assert (shares > 0.1).sum() >= 3  # three actions in good numbers: a choice to learn
    actions = teacher.actions
    targets = distill.action_targets(actions)
    actor = _new_learner(_config((64, 64)), 8).actor
    spread_before = actor.steering_head.weight[1].detach().clone()
    report = distill.fit_student(
        actor, states, targets.goal[labels], targets.mode[labels], steps=4000, batch_size=256,
        learning_rate=3e-3, final_rate=3e-4, seed=1,
    )  # fmt: skip
    assert report["steps"] == 4000 and report["states"] == 3000
    assert torch.equal(actor.steering_head.weight[1].detach(), spread_before)
    steering, modes = distill.student_choices(actor, states)
    found = distill.agreement(actions, targets, q, labels, steering, modes)
    # 96.7 % without the pre-tanh hold, 94.4 % with it: this random teacher steers at full
    # lock on 54 % of states with irregular borders, where holding the mean at 2.83 costs
    # the most (on a smooth rule at 80,000 states it costs 0.3 points).
    assert found["joint"] > 0.93, found
    assert found["steer_bin"] >= found["joint"] and found["pedal"] >= found["joint"]
    # The value given up is never negative: the label is the teacher's best action.
    assert found["value_given_up_mean"] >= 0.0 and found["value_given_up_p95"] >= 0.0
    assert found["steer_mae"] < 0.2


def test_the_rate_falls_along_a_cosine() -> None:
    assert distill.cosine_rate(0, 100, 1e-3, 1e-4) == pytest.approx(1e-3)
    assert distill.cosine_rate(99, 100, 1e-3, 1e-4) == pytest.approx(1e-4)
    assert distill.cosine_rate(50, 101, 1e-3, 1e-4) == pytest.approx(5.5e-4)


# --------------------------------------------------------------------------------------
# 4. The steering spread
# --------------------------------------------------------------------------------------


def test_the_spread_is_a_constant_from_the_entropy_target() -> None:
    value, held = distill.spread_for(-2.0, 0.09)
    assert value == pytest.approx(-2.0 - 0.09 - 0.5 * math.log(2 * math.pi * math.e))
    assert value == pytest.approx(-3.509, abs=1e-3) and not held
    assert distill.spread_for(-9.0, 0.0) == (-5.0, True)
    assert distill.spread_for(3.0, 0.0) == (-1.0, True)
    actor = _shaken(_new_learner(_config(), OBS).actor, seed=2)
    distill.set_constant_spread(actor, value)
    with torch.no_grad():
        _mean, log_std, _logits = actor.parameters_for_distribution(torch.as_tensor(_states(50)))
    assert torch.allclose(log_std, torch.full_like(log_std, value))
    assert distill.wobble_levels(value) == pytest.approx(math.exp(value) * 127 / 0.97)


def test_the_realized_entropy_is_qrsacs_own_estimate() -> None:
    config = _config()
    actor = _new_learner(config, OBS).actor
    states = _states(400, seed=3)
    # Steering means of 0: the tanh barely squashes a narrow spread, so the steering's
    # entropy is the Gaussian's.
    with torch.no_grad():
        actor.steering_head.weight[0].zero_()
        actor.steering_head.bias[0].zero_()
    distill.set_constant_spread(actor, -3.0)
    found = distill.realized_entropy(actor, states, draws=32)
    assert found["steering"] == pytest.approx(-3.0 + distill.HALF_LOG_2PI_E, abs=0.02)
    assert found["pedal"] == pytest.approx(distill.pedal_entropy(actor, states), abs=1e-6)
    assert found["total"] == pytest.approx(found["steering"] + found["pedal"])
    # "match" finds the spread at which the estimate meets the target.
    chosen, held = distill.match_spread(actor, states, -2.0, draws=4)
    assert -5.0 < chosen < -1.0 and not held
    assert distill.realized_entropy(actor, states, draws=4)["total"] == pytest.approx(
        -2.0, abs=0.01
    )
    # A target it cannot meet is held at a limit, and says so (on full lock everywhere the
    # tanh squashes even the widest spread).
    _steering_mean(actor, 2.83)
    assert distill.match_spread(actor, states, -1.0, draws=4) == (-1.0, True)
    assert distill.match_spread(actor, states, -50.0, draws=4) == (-5.0, True)
    _steering_mean(actor, 0.0)
    # At full lock the tanh's Jacobian takes much more off (the critique's point A2).
    distill.set_constant_spread(actor, -3.0)
    with torch.no_grad():
        actor.steering_head.bias[0].fill_(2.8)
    locked = distill.realized_entropy(actor, states, draws=8)
    assert locked["steering"] < found["steering"] - 3.5
    # The same estimate as the learner's own update: -(log pi of a sample + sum p log p).
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        _s, steer_lp, probs, log_probs = actor.steering_sample(
            torch.as_tensor(states), generator=generator
        )
        own = -(steer_lp + (probs * log_probs).sum(dim=1, keepdim=True)).mean()
    single = distill.realized_entropy(actor, states, draws=1, seed=0)
    assert single["total"] == pytest.approx(float(own), abs=1e-5)


def test_the_entropy_target_is_read_as_qrsac_reads_it() -> None:
    config = _config()
    assert distill.target_entropy_of(config) == -2.0
    automatic = dataclasses.replace(
        config, algorithm=dataclasses.replace(config.algorithm, target_entropy="auto")
    )
    assert distill.target_entropy_of(automatic) == pytest.approx(-1 + 0.98 * math.log(4))


STANDARD_SLOW = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-slow.toml"
STANDARD_FIXED = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-slow-fixedtemp.toml"


def test_the_standard_fixed_recipe_is_the_gpu_leagues_slow_recipe_held() -> None:
    """The standard-reward twin is made from the slow sibling of the GPU league's standard
    recipe (forever_league.SHARED_LEARNER_CONFIG), as the short one is from its own."""

    from tmrl_speedrun.forever_league import SHARED_LEARNER_CONFIG

    assert SHARED_LEARNER_CONFIG.replace(".toml", "-slow.toml") == STANDARD_SLOW
    assert STANDARD_SLOW.replace(".toml", "-fixedtemp.toml") == STANDARD_FIXED
    assert RECIPE.replace(".toml", "-fixedtemp.toml") == FIXED


@pytest.mark.parametrize(
    ("recipe", "held"),
    [(RECIPE, FIXED), (STANDARD_SLOW, STANDARD_FIXED)],
    ids=["short", "standard"],
)
def test_the_fixed_temperature_recipe_differs_only_in_its_temperature(
    recipe: str, held: str
) -> None:
    base, fixed = load_config(ROOT / recipe), load_config(ROOT / held)
    assert base.temperature_control is None
    assert fixed.temperature_control is not None
    assert fixed.temperature_control.mode == "fixed_source_v1"
    same = dataclasses.replace(
        fixed,
        temperature_control=None,
        experiment=dataclasses.replace(fixed.experiment, name=base.experiment.name),
        source_path=base.source_path,
    )
    assert same == base


# --------------------------------------------------------------------------------------
# Reports and files
# --------------------------------------------------------------------------------------


def test_steering_levels_count_what_reaches_the_game() -> None:
    found = distill.steering_levels([0.0, 0.01, 0.5, -0.9925, 0.993, 1.0, -1.0], "live_gamepad_v1")
    assert found["decisions"] == 7
    assert found["straight"] == pytest.approx(2 / 7)
    assert found["between"] == pytest.approx(1 / 7)
    assert found["level_126"] == pytest.approx(2 / 7)
    assert found["level_127"] == pytest.approx(2 / 7)


def test_the_split_is_stable_and_disjoint_and_rounds_round_trip(tmp_path: Path) -> None:
    laps = np.repeat(np.arange(40), 5)
    held = distill.held_out_mask(laps)
    assert set(laps[held].tolist()) == {9, 19, 29, 39}
    assert np.array_equal(held, distill.held_out_mask(laps.copy()))
    assert not set(laps[held].tolist()) & set(laps[~held].tolist())
    count = len(laps)
    arrays = {
        "obs": _states(count, size=7), "q": np.ones((count, 12), np.float32),
        "label": np.arange(count, dtype=np.int16) % 12,
        "requested": np.zeros((count, 3), np.float32), "executed": np.ones((count, 3), np.float32),
        "lap": laps.astype(np.int32), "step": np.tile(np.arange(5), 40).astype(np.int16),
    }  # fmt: skip
    path = tmp_path / "round-00.npz"
    distill.save_round(path, arrays)
    back = distill.load_round(path)
    for name, value in arrays.items():
        assert np.array_equal(back[name], value) and back[name].dtype == value.dtype
    assert not (tmp_path / "round-00.npz.tmp").exists()
    with pytest.raises(distill.DistillError, match="needs"):
        distill.save_round(path, {name: arrays[name] for name in ("obs", "q")})
    with pytest.raises(distill.DistillError, match="differ in length"):
        distill.save_round(path, {**arrays, "lap": arrays["lap"][:-1]})


def test_a_student_file_is_written_only_when_it_loads_back(tmp_path: Path) -> None:
    config = _config()
    actor = _shaken(_new_learner(config, OBS).actor, seed=5)
    payload = distill.student_payload(
        actor, observation_dim=OBS, hidden_sizes=(24, 24), pedal_modes=4,
        distribution="joint_residual_v1", log_alpha=-8.5, distill={"note": 1},
    )  # fmt: skip
    assert payload["kind"] == distill.STUDENT_KIND and "method" not in payload
    path = tmp_path / "student-1.pt"
    distill.write_student(path, payload, _new_learner(config, OBS).actor)
    saved = torch.load(path, weights_only=True)
    assert set(saved["actor"]) == set(actor.state_dict())
    wider = _new_learner(_config((32, 32)), OBS).actor
    with pytest.raises(distill.DistillError, match="does not fit"):
        distill.write_student(tmp_path / "other.pt", payload, wider)
    broken = {**payload, "actor": {**payload["actor"]}}
    broken["actor"]["trunk.0.bias"] = torch.full_like(broken["actor"]["trunk.0.bias"], math.nan)
    with pytest.raises(distill.DistillError, match="not numbers"):
        distill.write_student(tmp_path / "nan.pt", broken, _new_learner(config, OBS).actor)


def _learner_state(config: Any, *, updates: int = 7, rows: int = 900) -> dict[str, Any]:
    learner = _new_learner(config, OBS)
    _shaken(learner.critic, seed=11)
    return {
        "actor": learner.actor.state_dict(), "critic": learner.critic.state_dict(),
        "target_critic": learner.target_critic.state_dict(), "log_alpha": -8.5,
        "observation_dim": OBS, "updates": updates, "rows": rows,
        "full": {"algorithm": "qrsac", "config": {"gamma": 0.995, "n_step": 5}},
    }  # fmt: skip


def test_critics_come_only_from_a_trained_qrsac_learner() -> None:
    config = _config()
    good = _learner_state(config)
    found = distill.read_critics_source(good, Path("learner-state.pt"))
    assert found["updates"] == 7 and found["log_alpha"] == -8.5
    assert found["algorithm"] == {"gamma": 0.995, "n_step": 5}
    iqn = IQNLearner(OBS, _tiny(), seed=1).state_dict()
    for refused, words in (
        (iqn, "IQN learner"),
        ({**good, "method": "crossq"}, "crossq"),
        ({"learner": good, "record": {}}, "not a shared learner's own"),
        ({**good, "updates": 0}, "have not learned"),
        ({**good, "rows": 0}, "have not learned"),
        ({**good, "log_alpha": math.nan}, "temperature"),
        ({key: value for key, value in good.items() if key != "target_critic"}, "target"),
    ):
        with pytest.raises(distill.DistillError, match=words):
            distill.read_critics_source(refused, Path("x.pt"))


def test_the_seeded_state_starts_the_leagues_learner_as_planned(tmp_path: Path) -> None:
    config = _config()
    student = _shaken(_new_learner(config, OBS).actor, seed=3)
    critics = distill.read_critics_source(_learner_state(config), Path("learner-state.pt"))
    state = distill.seeded_learner_state(student.state_dict(), critics, OBS)
    assert state["updates"] == 0 and state["rows"] == 0
    assert "full" not in state and "state_id" not in state
    facts = distill.verify_seeded_learner(config, OBS, state, critic_warmup=300, folder=tmp_path)
    assert facts["exact"] is False and facts["rows_kept"] == 0
    assert facts["critic_warmup_left"] == 300
    assert facts["log_alpha"] == pytest.approx(-8.5)
    assert facts["learning_resumes_at_rows"] == 200_000
    assert facts["fixed_temperature"] is False
    fixed = _config(recipe=FIXED)
    assert distill.verify_seeded_learner(fixed, OBS, state, critic_warmup=0, folder=tmp_path)[
        "fixed_temperature"
    ]
    narrow = _new_learner(_config((16, 16)), OBS).actor
    with pytest.raises(distill.DistillError, match="cannot take this start"):
        distill.verify_seeded_learner(
            config, OBS, {**state, "actor": narrow.state_dict()}, critic_warmup=1, folder=tmp_path
        )


def test_soft_pedal_goals_keep_near_ties_and_clear_choices_and_can_be_fitted() -> None:
    actions = ActionSet(3, True)
    targets = distill.action_targets(actions)
    # Two states over the twelve actions: in the first, two actions of different pedal
    # modes are worth the same (a tie); in the second one action is far ahead.
    q = np.zeros((2, 12))
    coast, gas = (int(np.flatnonzero(targets.mode == mode)[0]) for mode in (0, 1))
    q[0] = -10.0
    q[0, [coast, gas]] = 1.0
    q[1] = -10.0
    q[1, gas] = 1.0
    q[1, coast] = 0.0
    shares = distill.soft_modes(q, targets, 1.0)
    assert shares.shape == (2, 4) and np.allclose(shares.sum(axis=1), 1.0)
    assert shares[0, 0] == pytest.approx(0.5, abs=1e-3)  # the tie stays a tie
    assert shares[0, 1] == pytest.approx(0.5, abs=1e-3)
    assert shares[1, 1] > 0.7 and shares[1, 0] < 0.3  # the clear choice stays clear
    # A smaller scale is closer to one mode per state.
    assert distill.soft_modes(q, targets, 0.1)[1, 1] > shares[1, 1]
    with pytest.raises(distill.DistillError):
        distill.soft_modes(q, targets, 0.0)
    with pytest.raises(distill.DistillError):
        distill.soft_modes(q[:, :5], targets, 1.0)
    # The student is fitted to shares as to labels.
    teacher = IQNLearner(8, _tiny(), seed=7)
    _shaken(teacher.actor, seed=8, size=0.2)
    states = _states(600, size=8, seed=9)
    values, labels = distill.label_states(teacher.actor, states)
    actor = _new_learner(_config((32, 32)), 8).actor
    report = distill.fit_student(
        actor, states, targets.goal[labels], distill.soft_modes(values, targets, 1.0),
        steps=200, batch_size=128, seed=1,
    )  # fmt: skip
    assert report["states"] == 600 and math.isfinite(report["pedal_loss"])
