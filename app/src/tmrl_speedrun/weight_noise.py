"""Training races driven with slightly changed weights: noise scouts.

A league's driver is kept nearly free of randomness so that it can be refined, and then it
only ever improves the way round it already has. The scouts of ``scout.py`` get a car off
that way by holding its steering for a moment, which is an input forced on the driver. A
noise scout forces nothing. Before each of its training races it takes a copy of the
driver's weights and changes every one of them a little, at random. That changed driver
then decides every input of the race by itself, the way the driver would: nothing is held
and nothing is written over.

What is driven is recorded as it was driven and sent to the learner like any other
training lap. The change is drawn afresh for each race from the car's seed and the race's
number, is made to a copy, and is thrown away with it. The car's own driver is only ever
read, so nothing adds up from race to race and no test lap is ever driven with a change.
Nothing here knows any map.

How much: each weight gets Gaussian noise of ``size`` times the typical size (root mean
square) of the layer it belongs to, a bias taking its layer's. That is the step
``tools/polish_driver.py`` measures a change in ("all" there: every weight deterministic
driving uses). ``size`` is one of a short list, drawn for each race. The row of the
steering head that sets the steering's spread (how random training laps are) is never
changed.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

# The sizes a race's change is drawn from unless the league names its own.
DEFAULT_SIZES = (0.01, 0.02, 0.04)
# A change as large as the weights themselves is another driver, not a changed one.
LARGEST_SIZE = 1.0
# A layer of zeros still gets a step, as in polish_driver.py.
SMALLEST_TYPICAL = 1e-3
# Row 0 of this layer is the steering's mean, row 1 its spread.
STEERING_HEAD = "steering_head"
_SEED_BITS = 2**63 - 1


def check_sizes(sizes: Sequence[float]) -> tuple[float, ...]:
    """``sizes`` as a tuple, if it is a list a race's size can be drawn from."""

    checked = []
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            raise ValueError("a noise size is a number")
        if not math.isfinite(size) or not 0.0 <= size <= LARGEST_SIZE:
            raise ValueError(f"a noise size is from 0 to {LARGEST_SIZE:g}")
        checked.append(float(size))
    if not checked:
        raise ValueError("noise scouts need at least one noise size")
    return tuple(checked)


def parse_sizes(text: str) -> tuple[float, ...]:
    """The sizes written as ``"0.01,0.02,0.04"``."""

    try:
        sizes = [float(part) for part in str(text).split(",") if part.strip()]
    except ValueError:
        raise ValueError(
            f"noise sizes are numbers with commas between them, not {text!r}"
        ) from None
    return check_sizes(sizes)


def sizes_text(sizes: Sequence[float]) -> str:
    """The sizes as ``parse_sizes`` reads them back, digit for digit."""

    return ",".join(repr(float(size)) for size in sizes)


def _typical(values: Any) -> float:
    return max(float(values.detach().double().pow(2).mean().sqrt()), SMALLEST_TYPICAL)


def unit_steps(weights: Mapping[str, Any]) -> dict[str, Any]:
    """For each of a driver's weights, the change that a size of 1 stands for.

    It is the typical size (root mean square) of the layer's weights, for a bias too; a
    set of numbers that is no layer's weights or bias takes its own. The steering head is
    two rows: the mean's gets its own row's typical size, the spread's gets 0.
    """

    import torch

    head = weights.get(f"{STEERING_HEAD}.weight")
    if head is None or head.ndim != 2 or head.shape[0] != 2:
        # Without it there is no telling which numbers set the spread.
        raise ValueError("weight noise needs a driver with a two-row steering head")
    steps = {}
    for key, value in weights.items():
        layer, _, kind = key.rpartition(".")
        if not value.is_floating_point():
            steps[key] = torch.zeros_like(value)
        elif layer == STEERING_HEAD and kind in ("weight", "bias"):
            step = torch.zeros_like(value)
            step[0] = _typical(head[0])
            steps[key] = step
        else:
            sized_by = weights.get(f"{layer}.weight", value) if kind == "bias" else value
            steps[key] = torch.full_like(value, _typical(sized_by))
    return steps


def changed_weights(
    weights: Mapping[str, Any], size: float, random: np.random.Generator
) -> dict[str, Any]:
    """A copy of a driver's weights with noise of ``size`` added. ``weights`` is left as
    it is; a size of 0 gives an exact copy."""

    import torch

    if isinstance(size, bool) or not math.isfinite(size) or size < 0.0:
        raise ValueError("a noise size is 0 or more")
    if size == 0.0:
        return {key: value.detach().clone() for key, value in weights.items()}
    steps = unit_steps(weights)
    changed = {}
    for key, value in weights.items():
        # Drawn for every number, so that what one weight gets does not depend on which
        # others are left alone.
        drawn = random.standard_normal(tuple(value.shape), dtype=np.float32)
        noise = torch.from_numpy(np.asarray(drawn, dtype=np.float32))
        change = float(size) * steps[key] * noise.to(device=value.device, dtype=steps[key].dtype)
        changed[key] = value.detach() + change.to(value.dtype)
    return changed


@dataclass(frozen=True, slots=True)
class NoiseRace:
    """One race's change: the race's number, and the size drawn for it."""

    number: int
    size: float


class WeightNoise:
    """Gives a noise scout each race's change. ``race`` says how large it is, ``changed``
    makes it; both follow from the car's seed and the race's number alone."""

    def __init__(self, seed: int, sizes: Sequence[float] = DEFAULT_SIZES) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("a noise scout's seed is a whole number")
        self.seed = seed & _SEED_BITS
        self.sizes = check_sizes(sizes)
        self.races = 0

    def _random(self, number: int, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, number, stream])

    def race(self, number: int) -> NoiseRace:
        """The change for race ``number`` (the car's count of training races)."""

        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise ValueError("a race's number is a whole number, 0 or more")
        self.races += 1
        return NoiseRace(number, self.sizes[int(self._random(number, 0).integers(len(self.sizes)))])

    def changed(self, weights: Mapping[str, Any], race: NoiseRace) -> dict[str, Any]:
        """A copy of ``weights`` changed for ``race``."""

        return changed_weights(weights, race.size, self._random(race.number, 1))


class ChangedDriver:
    """A second copy of a car's driver, which holds one race's changed weights and decides
    that race's inputs. The car's own driver is only ever read."""

    def __init__(self, learner: Any) -> None:
        self.learner = learner
        self.actor = copy.deepcopy(learner.actor)
        for parameter in self.actor.parameters():
            parameter.requires_grad_(False)

    def take(self, noise: WeightNoise, race: NoiseRace) -> None:
        """Become the car's driver as it is now, changed for ``race``. Whatever an earlier
        race left here is written over first."""

        import torch

        from tmrl_speedrun.networks import project_to_sphere

        own = self.learner.actor
        self.actor.load_state_dict(own.state_dict(), strict=True)
        self.actor.train(own.training)
        if race.size == 0.0:
            return
        changed = noise.changed(dict(own.named_parameters()), race)
        with torch.no_grad():
            for key, parameter in self.actor.named_parameters():
                parameter.copy_(changed[key])
        # A network whose layers are kept at length 1 (networks.py, simba-v2) stays one;
        # for every other network this does nothing.
        project_to_sphere(self.actor)

    def act(
        self, observation: NDArray[np.floating[Any]], *, deterministic: bool = False
    ) -> NDArray[np.float32]:
        """One decision, made the way ``SACLearner.act`` makes the driver's."""

        import torch

        learner = self.learner
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (learner.observation_dim,):
            raise ValueError("SAC observation dimension mismatch")
        with torch.inference_mode():
            tensor = torch.as_tensor(values, device=learner.device).unsqueeze(0)
            action, _ = self.actor.sample(tensor, deterministic=deterministic)
        result: NDArray[np.float32] = action.squeeze(0).cpu().numpy().astype(np.float32, copy=False)
        return result
