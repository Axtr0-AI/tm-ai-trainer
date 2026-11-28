"""Networks: a driver and critics built as SimBa's blocks instead of plain layers."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import train_forever as trainer_tool  # noqa: E402

import tmrl_speedrun.tickgym_environment as gym_env  # noqa: E402
from tmrl_speedrun import networks  # noqa: E402
from tmrl_speedrun.algorithms.sac import SACLearner  # noqa: E402
from tmrl_speedrun.config import load_config  # noqa: E402
from tmrl_speedrun.forever_training import _new_learner  # noqa: E402
from tmrl_speedrun.lean_learner import LeanSACLearner  # noqa: E402
from tmrl_speedrun.replay import ReplayBuffer  # noqa: E402
from tmrl_speedrun.reward import REWARD_COMPONENTS  # noqa: E402
from tmrl_speedrun.shared_learner import SharedLearner  # noqa: E402

OBS = 189  # two frames and the rays, as the leagues with sight have
WIDTH = 64
SIMBA = networks.SIMBA


def _config(sizes: tuple[int, ...] = (WIDTH, WIDTH)) -> Any:
    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml")
    return dataclasses.replace(
        config,
        algorithm=dataclasses.replace(
            config.algorithm,
            hidden_sizes=sizes,
            device="cpu",
            warmup_steps=32,
            max_actor_step_kl=None,
        ),
    )


def _learner(network: str | None, *, lean: bool = False, seed: int = 7) -> SACLearner:
    config = _config()
    kind = networks.learner_class(network, lean=lean)
    learner: SACLearner = kind(OBS, config.algorithm, seed=seed, policy_guard=config.policy_guard)
    return learner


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


def test_no_network_is_the_plain_learner_and_a_name_must_be_known() -> None:
    assert networks.learner_class(None) is SACLearner
    assert networks.learner_class(None, lean=True) is LeanSACLearner
    simba = networks.learner_class(SIMBA, lean=True)
    assert issubclass(simba, LeanSACLearner) and simba.network == SIMBA
    assert issubclass(networks.learner_class(SIMBA), SACLearner)
    assert not issubclass(networks.learner_class(SIMBA), LeanSACLearner)
    assert networks.learner_class(SIMBA, lean=True) is simba  # one class per choice
    assert networks.check_network(None) is None and networks.check_network(SIMBA) == SIMBA
    with pytest.raises(ValueError, match="network must be one of"):
        networks.learner_class("resnet-900")
    assert getattr(_learner(None), "network", None) is None


def test_the_critics_get_the_recipes_width_and_blocks_and_the_driver_half_of_it() -> None:
    learner = _learner(SIMBA)
    actor = {key: tuple(value.shape) for key, value in learner.actor.state_dict().items()}
    half = max(networks.MIN_DRIVER_WIDTH, WIDTH // 2)
    assert actor["trunk.0.weight"] == (half, OBS)  # inputs to the driver's width
    assert actor["trunk.1.norm.weight"] == (half,)
    assert actor["trunk.1.wide.weight"] == (networks.EXPANSION * half, half)
    assert actor["trunk.1.narrow.weight"] == (half, networks.EXPANSION * half)
    assert actor["trunk.2.weight"] == (half,)  # the normalisation after the last block
    assert "trunk.3.weight" not in actor  # one block
    assert actor["steering_head.weight"] == (2, half)

    critic = {key: tuple(value.shape) for key, value in learner.critic.state_dict().items()}
    inputs = OBS + learner.critic_action_dim
    for q in ("q1", "q2"):
        assert critic[f"{q}.0.weight"] == (WIDTH, inputs)
        for block in (1, 2):  # two numbers in hidden_sizes: two blocks
            assert critic[f"{q}.{block}.wide.weight"] == (networks.EXPANSION * WIDTH, WIDTH)
        assert critic[f"{q}.3.weight"] == (WIDTH,)
        assert critic[f"{q}.4.weight"] == (learner.num_quantiles, WIDTH)
        assert f"{q}.5.weight" not in critic
    # The targets are a copy of the same network.
    assert learner.target_critic.state_dict().keys() == learner.critic.state_dict().keys()

    wide = networks.learner_class(SIMBA)(OBS, _config((256, 256, 256)).algorithm, seed=1)
    assert tuple(wide.actor.state_dict()["trunk.0.weight"].shape) == (128, OBS)
    assert "q1.3.wide.weight" in wide.critic.state_dict()  # three numbers: three blocks


def test_a_block_adds_a_correction_to_what_came_in() -> None:
    learner = _learner(SIMBA)
    block = learner.actor.trunk[1]
    inputs = torch.randn(5, block.norm.normalized_shape[0])
    assert not torch.allclose(block(inputs), inputs)
    with torch.no_grad():
        block.narrow.weight.zero_()
        block.narrow.bias.zero_()
    assert torch.equal(block(inputs), inputs)  # no correction: the inputs pass through


def test_it_drives_and_learns_and_its_state_loads_only_into_the_same_network() -> None:
    learner = _learner(SIMBA)
    observation = np.random.default_rng(1).normal(size=OBS).astype(np.float32)
    action = learner.act(observation, deterministic=True)
    assert action.shape == (3,) and -1.0 <= float(action[0]) <= 1.0
    assert np.array_equal(action, learner.act(observation, deterministic=True))

    before = {key: value.clone() for key, value in learner.actor.state_dict().items()}
    critic_before = {key: value.clone() for key, value in learner.critic.state_dict().items()}
    replay = _replay()
    generator = torch.Generator(device="cpu").manual_seed(5)
    for _step in range(12):
        metrics = learner.update(replay.sample(64), generator=generator)
        assert all(np.isfinite(value) for value in dataclasses.asdict(metrics).values()
                   if isinstance(value, float))  # fmt: skip
    assert learner.updates == 12
    after = learner.actor.state_dict()
    assert not torch.equal(before["trunk.1.wide.weight"], after["trunk.1.wide.weight"])
    assert not torch.equal(before["trunk.2.weight"], after["trunk.2.weight"])
    assert not torch.equal(critic_before["q1.2.narrow.weight"],
                           learner.critic.state_dict()["q1.2.narrow.weight"])  # fmt: skip

    twin = _learner(SIMBA)  # a saved state belongs to its seed
    assert not _same(twin.actor.state_dict(), learner.actor.state_dict())
    twin.load_state_dict(learner.state_dict())
    assert _same(twin.actor.state_dict(), learner.actor.state_dict())
    assert _same(twin.critic.state_dict(), learner.critic.state_dict())
    assert np.array_equal(
        twin.act(observation, deterministic=True), learner.act(observation, deterministic=True)
    )
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        _learner(None).actor.load_state_dict(learner.actor.state_dict(), strict=True)


def test_the_lean_update_learns_exactly_the_same_with_this_network() -> None:
    plain, lean = _learner(SIMBA), _learner(SIMBA, lean=True)
    replay = _replay()
    generator_a = torch.Generator(device="cpu").manual_seed(5)
    generator_b = torch.Generator(device="cpu").manual_seed(5)
    for _step in range(8):
        batch = replay.sample(64)
        plain_metrics = plain.update(batch, generator=generator_a)
        lean_metrics = lean.update(batch, generator=generator_b)
        assert dataclasses.asdict(plain_metrics) == dataclasses.asdict(lean_metrics)
    assert _same(plain.actor.state_dict(), lean.actor.state_dict())
    assert _same(plain.critic.state_dict(), lean.critic.state_dict())
    assert _same(plain.target_critic.state_dict(), lean.target_critic.state_dict())


def test_a_run_records_its_network_and_every_builder_reads_it(tmp_path: Path) -> None:
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    plain = gym_env.TickGymSettings(map_path=map_file)
    assert plain.network is None and "network" not in plain.to_json()
    built = gym_env.TickGymSettings(map_path=map_file, sight="rays-v1", network=SIMBA)
    assert built.to_json()["network"] == SIMBA
    assert gym_env.TickGymSettings.from_json(built.to_json()) == built
    assert gym_env.TickGymSettings.from_json(plain.to_json()).network is None
    with pytest.raises(ValueError, match="network must be one of"):
        gym_env.TickGymSettings(map_path=map_file, network="resnet-900")

    # A car's learner, and the tools that load a driver, build what the record says.
    car = _new_learner(_config(), OBS, built.network)
    assert (
        getattr(car, "network", None) == SIMBA and "trunk.1.wide.weight" in car.actor.state_dict()
    )
    assert type(_new_learner(_config(), OBS)) is SACLearner
    assert type(_new_learner(_config(), OBS, None)) is SACLearner

    # The trainer takes it for a new run; the league's learner is told it.
    parser = trainer_tool.build_parser()
    args = parser.parse_args(["train", "--run-name", "r", "--gym-network", SIMBA])
    assert args.gym_network == SIMBA
    assert parser.parse_args(["train", "--run-name", "r"]).gym_network is None
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--run-name", "r", "--gym-network", "resnet-900"])


def test_a_shared_learner_builds_the_leagues_network(tmp_path: Path) -> None:
    shared = SharedLearner(
        _config(), OBS, tmp_path / "simba", batch_size=64, capacity=500, lean_update=True,
        network=SIMBA,
    )  # fmt: skip
    assert isinstance(shared.learner, LeanSACLearner) and shared.learner.network == SIMBA
    assert shared.status(running=False)["network"] == SIMBA
    plain = SharedLearner(_config(), OBS, tmp_path / "plain", batch_size=64, capacity=500)
    assert type(plain.learner) is SACLearner and plain.status(running=False)["network"] is None
    # What the learner publishes to the cars loads into a car's driver of the same network.
    car = _new_learner(_config(), OBS, SIMBA)
    car.actor.load_state_dict(shared.learner.actor_state_cpu(), strict=True)


# --- simba-v2: SimBaV2's network (layers on the unit sphere) -------------------------------

SIMBA_V2 = networks.SIMBA_V2


def _v2(*, lean: bool = False, fast: bool = False, **changes: Any) -> Any:
    config = _config()
    algorithm = dataclasses.replace(config.algorithm, **changes)
    kind = networks.learner_class(SIMBA_V2, lean=lean, fast=fast)
    return kind(OBS, algorithm, seed=7, policy_guard=config.policy_guard)


def _off_sphere(module: Any) -> tuple[int, float]:
    layers = [layer for layer in module.modules() if hasattr(layer, "project")]
    worst = max(float((layer.weight.detach().norm(dim=1) - 1).abs().max()) for layer in layers)
    return len(layers), worst


def test_simba_v2_is_a_known_network_with_its_own_learner_classes() -> None:
    assert networks.check_network(SIMBA_V2) == SIMBA_V2
    plain = networks.learner_class(SIMBA_V2)
    lean = networks.learner_class(SIMBA_V2, lean=True)
    assert plain.__name__ == "SimbaV2SACLearner" and lean.__name__ == "SimbaV2LeanSACLearner"
    assert issubclass(lean, LeanSACLearner) and lean.network == SIMBA_V2
    assert networks.learner_class(SIMBA_V2, fast=True).__name__ == "SimbaV2FastSACLearner"
    assert networks.learner_class(SIMBA).__name__ == "SimbaSACLearner"  # v1 is untouched


def test_simba_v2_layers_have_no_bias_and_the_recipes_sizes() -> None:
    learner = _v2()
    half = max(networks.MIN_DRIVER_WIDTH, WIDTH // 2)
    actor = {key: tuple(value.shape) for key, value in learner.actor.state_dict().items()}
    assert actor["trunk.0.w.weight"] == (half, OBS + 1)  # the inputs and the constant
    assert actor["trunk.1.w1.weight"] == (networks.EXPANSION * half, half)
    assert actor["trunk.1.w2.weight"] == (half, networks.EXPANSION * half)
    assert actor["trunk.1.alpha.scaler"] == (half,)
    assert actor["trunk.2.w.weight"] == (half, half)  # one block, then the features
    assert not any("trunk" in key and key.endswith("bias") for key in actor)
    assert actor["steering_head.weight"] == (2, half)

    critic = {key: tuple(value.shape) for key, value in learner.critic.state_dict().items()}
    inputs = OBS + learner.critic_action_dim
    for q in ("q1", "q2"):
        assert critic[f"{q}.0.w.weight"] == (WIDTH, inputs + 1)
        for block in (1, 2):  # two numbers in hidden_sizes: two blocks
            assert critic[f"{q}.{block}.w1.weight"] == (networks.EXPANSION * WIDTH, WIDTH)
        assert critic[f"{q}.3.w.weight"] == (WIDTH, WIDTH)
        assert critic[f"{q}.4.weight"] == (learner.num_quantiles, WIDTH)  # the read-out
        assert critic[f"{q}.4.bias"] == (learner.num_quantiles,)


def test_simba_v2_starts_at_the_papers_gains() -> None:
    learner = _v2()
    block = learner.critic.q1[1]
    # alpha starts at 1 / (blocks + 1); the optimizer sees 1 / sqrt(width).
    alpha = block.alpha.scaler.detach() * block.alpha.forward_scaler
    assert torch.allclose(alpha, torch.full((WIDTH,), 1 / 3))
    assert torch.allclose(block.alpha.scaler.detach(), torch.full((WIDTH,), 1 / np.sqrt(WIDTH)))
    embed = learner.critic.q1[0]
    gain = embed.scaler.scaler.detach() * embed.scaler.forward_scaler
    assert torch.allclose(gain, torch.full((WIDTH,), float(np.sqrt(2 / WIDTH))))
    inner = block.scaler.scaler.detach() * block.scaler.forward_scaler
    assert torch.allclose(inner, torch.full((4 * WIDTH,), float(np.sqrt(2 / WIDTH) / 2)))


def test_simba_v2_bodies_put_out_points_on_the_unit_sphere() -> None:
    learner = _v2()
    observations = torch.randn(9, OBS) * 5.0
    embedded = learner.actor.trunk[0](observations)
    assert torch.allclose(embedded.norm(dim=1), torch.ones(9), atol=1e-5)
    mixed = learner.actor.trunk[1](embedded)
    assert torch.allclose(mixed.norm(dim=1), torch.ones(9), atol=1e-5)
    # The features the heads read are about 1 each, not 1 in total.
    features = learner.actor.trunk(observations)
    assert 0.3 < float(features.detach().std()) < 3.0
    # The size of the inputs is kept as a direction: a larger input is a different point.
    assert not torch.allclose(learner.actor.trunk[0](observations * 3.0), embedded, atol=1e-3)


@pytest.mark.parametrize(
    "choice", [{}, {"lean": True}, {"lean": True, "fast": True}], ids=["plain", "lean", "fast"]
)
def test_simba_v2_layers_stay_on_the_sphere_while_learning(choice: dict[str, bool]) -> None:
    learner = _v2(**choice, max_actor_step_kl=0.05)
    for module in (learner.actor, learner.critic, learner.target_critic):
        count, worst = _off_sphere(module)
        assert count >= 4 and worst < 1e-5  # at the start, the targets too
    replay = _replay()
    before = learner.critic.q1[1].w1.weight.detach().clone()
    for _step in range(8):
        metrics = learner.update(replay.sample(64))
        assert np.isfinite(metrics.critic_loss) and np.isfinite(metrics.actor_loss)
    assert not torch.equal(before, learner.critic.q1[1].w1.weight.detach())  # it learned
    assert _off_sphere(learner.critic)[1] < 1e-5
    assert _off_sphere(learner.actor)[1] < 1e-5
    # The target critics are an average of points on the sphere: near it, not on it.
    assert _off_sphere(learner.target_critic)[1] < 0.2


def test_a_rolled_back_simba_v2_step_leaves_the_driver_on_the_sphere() -> None:
    learner = _v2(lean=True, fast=True, max_actor_step_kl=1e-9)
    replay = _replay()
    before = {key: value.clone() for key, value in learner.actor.state_dict().items()}
    metrics = learner.update(replay.sample(64))
    assert metrics.actor_update_rolled_back
    assert _same(before, learner.actor.state_dict())
    assert _off_sphere(learner.actor)[1] < 1e-5


def test_a_simba_v2_learner_saves_loads_and_hands_its_driver_to_a_car() -> None:
    learner = _v2(lean=True)
    replay = _replay()
    for _step in range(4):
        learner.update(replay.sample(64))
    again = _v2(lean=True)
    again.load_state_dict(learner.state_dict())
    assert _same(learner.actor.state_dict(), again.actor.state_dict())
    assert _same(learner.critic.state_dict(), again.critic.state_dict())
    # ... and goes on learning on the sphere after the load.
    again.update(replay.sample(64))
    assert _off_sphere(again.critic)[1] < 1e-5
    car = _v2()  # a car builds the plain kind of learner for the same network
    car.actor.load_state_dict(learner.actor_state_cpu())
    observation = np.random.default_rng(5).normal(size=OBS).astype(np.float32)
    assert np.allclose(
        car.act(observation, deterministic=True), learner.act(observation, deterministic=True)
    )
