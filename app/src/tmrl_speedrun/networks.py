"""Driver and critic networks other than the plain layers ``SACLearner`` builds.

``SACLearner`` builds its driver (actor) and its two critics from plain layers: a layer, a
ReLU, a layer, a ReLU. Which layers it builds is decided in two of its methods, ``_mlp``
(the critics) and ``_hidden_trunk`` (the driver's body), so another network is a subclass
that replaces those two and nothing else: the update rule, the saved state and the checks
are the learner's own.

``simba-v1`` is the network of SimBa (Lee et al., 2024, "SimBa: Simplicity Bias for Scaling
Up Parameters in Deep Reinforcement Learning", checked against the authors' code
2026-11-21):

- a first layer that takes the inputs to the network's width (orthogonal, gain 1);
- blocks that each add a correction to what came in: ``x + narrow(relu(wide(norm(x))))``,
  with ``wide`` four times the width (both He-normal);
- a layer normalisation after the last block, then the read-out.

A recipe's ``hidden_sizes`` is read as: critic width = its first number, critic blocks = how
many numbers it has; the driver gets half that width and one block (the paper's default was
critic 512 wide with 2 blocks, driver 128 with 1, so a 256 recipe gives the paper's driver).
The read-outs keep this project's small start (gain 0.01).

Measured 2026-11-21 on the RX 7900 XTX (lean update, random rows, no cars): plain 256 does
31.9 updates a second at batch 4096 and 42.5 at 1024; SimBa 256 does 12.6 at 4096 and 29.1
at 1024; SimBa 512 does 4.3 at 4096. The critics are judged once per pedal mode in the
targets and the driver's step, so their size counts several times over.

Left out on purpose: the paper's running normalisation of the inputs. This project's inputs
are scaled by hand already, and statistics that move while learning would have to be kept
the same in the learner, its target critics and every car.

``simba-v2`` is the network of SimBaV2 (Lee et al., 2025, "Hyperspherical Normalization
for Scalable Deep Reinforcement Learning", written from the authors' code, repository
DAVIAN-Robotics/SimbaV2, read 2026-11-22). Nothing in it is allowed to grow without bound:

- the inputs get one more number (a constant 3) and are scaled to length 1, so their
  overall size becomes a direction instead of being lost;
- every layer has no bias and rows of length 1, put back on the unit sphere after every
  optimizer step (``project_to_sphere``, hooked onto the driver's and the critics'
  optimizers);
- a block mixes its input with what it computed, ``x + alpha * (mlp(x) - x)`` with a
  learned ``alpha`` per feature, and scales the result to length 1 again; there is no
  layer normalisation and no weight decay;
- learned per-feature scalers stand where a normalisation would otherwise be.

What is NOT SimBaV2 here: the critics stay this project's quantile critics (SimBaV2 scores
with 101 fixed bins and rescales rewards to fit them), so the body's features are scaled
back to about 1 each and read out by this project's own small-start layer; the learning
rates are the recipe's (theirs fall from 1e-4 to 5e-5); and, as for ``simba-v1``, the
running normalisation of the inputs is left out. Sizes are read as for ``simba-v1``.

A run records its network next to its sight (``TickGymSettings.network``), so every place
that builds a driver for that run builds the same one.
"""

from __future__ import annotations

import math
from functools import cache
from typing import Any

SIMBA = "simba-v1"
SIMBA_V2 = "simba-v2"
NETWORKS: tuple[str, ...] = (SIMBA, SIMBA_V2)
EXPANSION = 4  # how much wider a block's inner layer is than the network
MIN_DRIVER_WIDTH = 64
INPUT_SHIFT = 3.0  # SimBaV2's constant extra input (c_shift)
UNIT_EPS = 1e-8


def check_network(name: str | None) -> str | None:
    """``name`` if it is a known network (``None`` is the plain layers)."""

    if name is not None and name not in NETWORKS:
        raise ValueError(f"network must be one of {NETWORKS}, not {name!r}")
    return name


@cache
def _block_class(nn: Any) -> Any:
    class ResidualBlock(nn.Module):  # type: ignore[name-defined, misc]
        """``x + narrow(relu(wide(norm(x))))``."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(width)
            self.wide = nn.Linear(width, EXPANSION * width)
            self.narrow = nn.Linear(EXPANSION * width, width)
            for layer in (self.wide, self.narrow):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

        def forward(self, inputs: Any) -> Any:
            return inputs + self.narrow(nn.functional.relu(self.wide(self.norm(inputs))))

    return ResidualBlock


class SimbaNetworks:
    """Mixed into a ``SACLearner``: its critics and its driver's body become SimBa's."""

    nn: Any
    config: Any
    observation_dim: int

    def _simba_body(self, input_dim: int, width: int, blocks: int) -> list[Any]:
        nn = self.nn
        first = nn.Linear(input_dim, width)
        nn.init.orthogonal_(first.weight, gain=1.0)
        nn.init.zeros_(first.bias)
        block = _block_class(nn)
        return [first, *(block(width) for _ in range(blocks)), nn.LayerNorm(width)]

    def _mlp(self, input_dim: int, output_dim: int) -> Any:
        nn = self.nn
        sizes = [int(size) for size in self.config.hidden_sizes]
        width, blocks = sizes[0], len(sizes)
        final = nn.Linear(width, output_dim)
        nn.init.orthogonal_(final.weight, gain=0.01)
        nn.init.zeros_(final.bias)
        return nn.Sequential(*self._simba_body(input_dim, width, blocks), final)

    def _hidden_trunk(self) -> tuple[Any, int]:
        critic_width = next(int(size) for size in self.config.hidden_sizes)
        width = max(MIN_DRIVER_WIDTH, critic_width // 2)
        return self.nn.Sequential(*self._simba_body(self.observation_dim, width, 1)), width


def unit_length(values: Any, dim: int = -1) -> Any:
    """``values`` scaled to length 1 along ``dim``."""

    return values / values.norm(p=2, dim=dim, keepdim=True).clamp_min(UNIT_EPS)


@cache
def _sphere_classes(nn: Any) -> Any:
    import torch

    class SphereLinear(nn.Linear):  # type: ignore[name-defined, misc]
        """A layer without bias whose rows are kept at length 1 (SimBaV2's HyperDense)."""

        def __init__(self, inputs: int, outputs: int) -> None:
            super().__init__(inputs, outputs, bias=False)
            nn.init.orthogonal_(self.weight, gain=1.0)

        def project(self) -> None:
            with torch.no_grad():
                self.weight.copy_(unit_length(self.weight, dim=1))

    class Scaler(nn.Module):  # type: ignore[name-defined, misc]
        """A learned gain per feature. It starts at ``init``; ``scale`` is the number the
        optimizer sees, so a small ``scale`` makes the gain learn faster."""

        def __init__(self, width: int, init: float, scale: float) -> None:
            super().__init__()
            self.scaler = nn.Parameter(torch.full((width,), float(scale)))
            self.forward_scaler = float(init) / float(scale)

        def forward(self, inputs: Any) -> Any:
            return self.scaler * self.forward_scaler * inputs

    class SphereEmbedder(nn.Module):  # type: ignore[name-defined, misc]
        """Inputs plus the constant, to length 1, to the network's width, to length 1."""

        def __init__(self, inputs: int, width: int) -> None:
            super().__init__()
            gain = math.sqrt(2.0 / width)
            self.w = SphereLinear(inputs + 1, width)
            self.scaler = Scaler(width, gain, gain)

        def forward(self, inputs: Any) -> Any:
            shift = inputs.new_full((*inputs.shape[:-1], 1), INPUT_SHIFT)
            inputs = unit_length(torch.cat((inputs, shift), dim=-1))
            return unit_length(self.scaler(self.w(inputs)))

    class SphereBlock(nn.Module):  # type: ignore[name-defined, misc]
        """``unit(x + alpha * (mlp(x) - x))`` with ``mlp(x)`` itself of length 1."""

        def __init__(self, width: int, blocks: int) -> None:
            super().__init__()
            gain = math.sqrt(2.0 / width) / math.sqrt(EXPANSION)
            self.w1 = SphereLinear(width, EXPANSION * width)
            self.scaler = Scaler(EXPANSION * width, gain, gain)
            self.w2 = SphereLinear(EXPANSION * width, width)
            self.alpha = Scaler(width, 1.0 / (blocks + 1), 1.0 / math.sqrt(width))

        def forward(self, inputs: Any) -> Any:
            inner = nn.functional.relu(self.scaler(self.w1(inputs))) + UNIT_EPS
            inner = unit_length(self.w2(inner))
            return unit_length(inputs + self.alpha(inner - inputs))

    class SphereFeatures(nn.Module):  # type: ignore[name-defined, misc]
        """The body's output, a point on the unit sphere, brought to features of about 1
        each (what a layer normalisation hands on) for this project's own read-outs."""

        def __init__(self, width: int) -> None:
            super().__init__()
            self.w = SphereLinear(width, width)
            self.scaler = Scaler(width, math.sqrt(width), 1.0)

        def forward(self, inputs: Any) -> Any:
            return self.scaler(self.w(inputs))

    return SphereLinear, SphereEmbedder, SphereBlock, SphereFeatures


def project_to_sphere(module: Any) -> None:
    """Put the rows of every sphere layer in ``module`` back to length 1."""

    for layer in module.modules():
        project = getattr(layer, "project", None)
        if project is not None:
            project()


class SimbaV2Networks:
    """Mixed into a ``SACLearner``: its critics and its driver's body become SimBaV2's,
    and their sphere layers are projected after every step of their optimizers."""

    nn: Any
    config: Any
    observation_dim: int
    actor: Any
    critic: Any
    target_critic: Any
    actor_optimizer: Any
    critic_optimizer: Any

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        for module in (self.actor, self.critic, self.target_critic):
            project_to_sphere(module)
        # After every step, whoever makes it: the plain, the lean and the fast update, and
        # before the guard on the driver's step measures how far the step went.
        self.actor_optimizer.register_step_post_hook(
            lambda *_ignored: project_to_sphere(self.actor)
        )
        self.critic_optimizer.register_step_post_hook(
            lambda *_ignored: project_to_sphere(self.critic)
        )

    def _sphere_body(self, input_dim: int, width: int, blocks: int) -> list[Any]:
        _linear, embedder, block, features = _sphere_classes(self.nn)
        return [
            embedder(input_dim, width),
            *(block(width, blocks) for _ in range(blocks)),
            features(width),
        ]

    def _mlp(self, input_dim: int, output_dim: int) -> Any:
        nn = self.nn
        sizes = [int(size) for size in self.config.hidden_sizes]
        width, blocks = sizes[0], len(sizes)
        final = nn.Linear(width, output_dim)
        nn.init.orthogonal_(final.weight, gain=0.01)
        nn.init.zeros_(final.bias)
        return nn.Sequential(*self._sphere_body(input_dim, width, blocks), final)

    def _hidden_trunk(self) -> tuple[Any, int]:
        critic_width = next(int(size) for size in self.config.hidden_sizes)
        width = max(MIN_DRIVER_WIDTH, critic_width // 2)
        return self.nn.Sequential(*self._sphere_body(self.observation_dim, width, 1)), width


@cache
def learner_class(
    network: str | None, *, lean: bool = False, fast: bool = False, graph: bool = False
) -> Any:
    """The learner class that builds ``network``; ``lean`` picks the one that reads its
    checks back from the graphics card in groups (see ``lean_learner``), ``fast`` the one
    that also groups the driver's guard and the metrics (see ``fast_learner``), ``graph``
    the one that records the fast update on the card once and replays it (see
    ``graph_learner``; other networks than plain layers run the fast update there)."""

    from tmrl_speedrun.algorithms.sac import SACLearner
    from tmrl_speedrun.lean_learner import LeanSACLearner

    if graph:
        from tmrl_speedrun.graph_learner import GraphSACLearner

        base: Any = GraphSACLearner
    elif fast:
        from tmrl_speedrun.fast_learner import FastSACLearner

        base = FastSACLearner
    else:
        base = LeanSACLearner if lean else SACLearner
    if check_network(network) is None:
        return base
    if network == SIMBA_V2:
        return type(f"SimbaV2{base.__name__}", (SimbaV2Networks, base), {"network": network})
    return type(f"Simba{base.__name__}", (SimbaNetworks, base), {"network": network})
