"""PPO (Schulman et al., 2017, "Proximal Policy Optimization Algorithms") for a league with one
shared learner.

EXPERIMENTAL in this trainer: it finds a first lap soonest, but in 105-minute runs from scratch
(2026-11-27, one per map) it was level with QR-SAC on Vacanza and 0.17 s slower on Niflheim,
its steering spread near the network's limit. QR-SAC stays the tested method.

PPO learns from the driving of the driver it has now, not from a replay of older driving:

1. Every car drives the learner's newest driver, drawing each decision at random from it (no
   forced inputs). With each row it sends the log-probability of the action it drew under
   that driver, the steering before it was squashed into -1..1 (so that the learner can work
   the same probability out again), and the driver's version.
2. The learner gathers the rows into a batch (``PPOSettings.rollout_rows``). A row from a
   driver more than ``max_version_lag`` versions older than the newest one is dropped and
   counted ("stale"): it shows what an older driver did, which PPO cannot learn from.
3. A value network guesses how much reward follows each moment; with it each row gets an
   advantage by GAE (generalised advantage estimation, gamma and lambda), worked out along
   each piece of a race the rows came in.
4. A few passes (epochs) over the batch in shuffled minibatches move the driver by PPO's
   clipped objective: an action that went better than expected becomes more likely, but no
   more than the clip allows from the driver that drew it.
5. The batch is thrown away and the new driver goes out to the cars with the next version.

The driver is the recipe's own QR-SAC driver network (``SACLearner``'s hybrid actor:
steering from a squashed normal distribution, and one of four pedal choices), so every tool
that drives a QR-SAC champion can drive a PPO one. Only how it learns differs; the recipe's
QR-SAC learning numbers (critics, temperature, replay, n-step rows) are not used. The value
network is PPO's own.

``PPOLearner`` offers the names the league's shared learner and cars use for a QR-SAC
learner (``actor``, ``critic``, ``target_critic``, ``log_alpha``, ``act``, ``state_dict``),
as ``iqn.IQNLearner`` does. PyTorch is imported only when a network is built.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import random
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.algorithms.method_names import METHOD_PPO

# A league's frozen copy of its PPO settings, written once when the league is created.
SETTINGS_FILE = "ppo-settings.json"
DEFAULT_CONFIG = "configs/ppo/ppo.toml"
STATE_SCHEMA_VERSION = 1
# What a PPO car adds to each chunk of rows it sends (shared_learner.RowSpool).
PPO_FIELDS = ("log_probs", "driver_versions", "steering_latents")
# Gas and brake are pressed at 0.5 and above (as SACLearner reads a replay row).
PEDAL_PRESSED = 0.5
# The hybrid actor clamps its log standard deviation to this range.
LOG_STD_RANGE = (-20.0, 2.0)
HALF_LOG_TWO_PI_E = 0.5 * (1.0 + math.log(2.0 * math.pi))


class PPOError(ValueError):
    """PPO settings, rows or saved state that cannot be used."""


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PPOSettings:
    """PPO's settings. The defaults follow the usual practice (the PPO paper's MuJoCo
    settings, and CleanRL's and Stable-Baselines3's defaults where the paper says nothing);
    configs/ppo/ppo.toml gives each one's source. Nothing here has been tuned on a map."""

    # Rows learned from at once. The paper gathers 2,048 decisions per update from one
    # simulator; ten cars here drive about 5,000 decisions a second, so 8,192 rows make a
    # new driver every couple of seconds.
    rollout_rows: int = 8192
    # Passes over each batch (the paper: 10 for MuJoCo, 3 for Atari).
    epochs: int = 10
    # Rows per gradient step (the paper: 64 of 2,048; a graphics card does 512 at once).
    minibatch_rows: int = 512
    # PPO's clip: how far one batch may move the probability of an action (the paper: 0.2).
    clip: float = 0.2
    # Discount and GAE (the paper: 0.99 and 0.95). The QR-SAC recipes here use 0.999.
    gamma: float = 0.99
    gae_lambda: float = 0.95
    # Each minibatch's advantages scaled to mean 0 and spread 1 (as CleanRL and SB3 do).
    normalize_advantages: bool = True
    # Entropy bonus: nothing for the steering (the paper's MuJoCo setting), and the paper's
    # Atari 0.01 for the choice among the four pedal modes.
    entropy_steering: float = 0.0
    entropy_pedals: float = 0.01
    # The value network's loss is 0.5 x the mean squared error, weighted by this (CleanRL's
    # and SB3's vf_coef). With a network of its own it only matters for the gradient clip.
    value_loss_weight: float = 0.5
    # Above 0: the value's step per batch is clipped too (CleanRL's clip_vloss). Off: it
    # was found not to help (Andrychowicz et al. 2021, "What matters in on-policy RL").
    value_clip: float = 0.0
    # Adam (the paper: 3e-4; CleanRL's epsilon 1e-5) and the gradient-norm clip (0.5).
    policy_lr: float = 3e-4
    value_lr: float = 3e-4
    adam_epsilon: float = 1e-5
    max_grad_norm: float = 0.5
    # Above 0: the passes over a batch stop early once the driver has moved this far from
    # the one that drove (mean approximate KL). Off by default, as in CleanRL and SB3.
    target_kl: float = 0.0
    # The value network: two layers of 256 with tanh (CleanRL: 64 and 64).
    value_sizes: tuple[int, ...] = (256, 256)
    # Rows from a driver at most this many versions older than the newest are used (their
    # probabilities are those of the driver that drew them); older ones are dropped.
    max_version_lag: int = 1
    # A car sends its rows and takes a newer driver this often within a race (decisions);
    # 0: only at the start of each race (most rows would then be stale).
    refresh_every_decisions: int = 100

    def __post_init__(self) -> None:
        problems = self.problems()
        if problems:
            raise PPOError("PPO settings: " + "; ".join(problems))
        # One spelling of each value (a file's 3 is 3.0), so that equal settings have equal
        # fingerprints however they were written.
        for item in dataclasses.fields(self):
            value = getattr(self, item.name)
            if item.type == "float":
                value = float(value)
            elif item.name == "value_sizes":
                value = tuple(int(size) for size in value)
            object.__setattr__(self, item.name, value)

    def problems(self) -> list[str]:
        found: list[str] = []

        def whole(name: str, low: int, high: int) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                found.append(f"{name} must be a whole number")
            elif not low <= value <= high:
                found.append(f"{name} must be from {low:,} to {high:,}")

        def number(name: str, low: float, high: float, *, open_low: bool) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                found.append(f"{name} must be a number")
                return
            below = value <= low if open_low else value < low
            if not math.isfinite(value) or below or value > high:
                side = "above" if open_low else "at least"
                found.append(f"{name} must be {side} {low:g} and at most {high:g}")

        def switch(name: str) -> None:
            if not isinstance(getattr(self, name), bool):
                found.append(f"{name} must be true or false")

        whole("rollout_rows", 256, 1_000_000)
        whole("epochs", 1, 100)
        whole("minibatch_rows", 16, 1_000_000)
        if (
            not found
            and isinstance(self.minibatch_rows, int)
            and self.minibatch_rows > self.rollout_rows
        ):
            found.append("minibatch_rows cannot be more than rollout_rows")
        number("clip", 0.0, 1.0, open_low=True)
        number("gamma", 0.0, 1.0, open_low=True)
        number("gae_lambda", 0.0, 1.0, open_low=False)
        switch("normalize_advantages")
        number("entropy_steering", 0.0, 1.0, open_low=False)
        number("entropy_pedals", 0.0, 1.0, open_low=False)
        number("value_loss_weight", 0.0, 100.0, open_low=True)
        number("value_clip", 0.0, 1e6, open_low=False)
        number("policy_lr", 0.0, 1.0, open_low=True)
        number("value_lr", 0.0, 1.0, open_low=True)
        number("adam_epsilon", 0.0, 1.0, open_low=True)
        number("max_grad_norm", 0.0, 1e6, open_low=True)
        number("target_kl", 0.0, 10.0, open_low=False)
        if (
            not isinstance(self.value_sizes, (tuple, list))
            or not self.value_sizes
            or any(
                isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 65_536
                for size in self.value_sizes
            )
        ):
            found.append("value_sizes must be one or more whole numbers from 1 to 65,536")
        whole("max_version_lag", 0, 10)
        whole("refresh_every_decisions", 0, 1_000_000)
        return found

    # ----------------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return json.loads(json.dumps(dataclasses.asdict(self)))  # tuples become lists

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> PPOSettings:
        if not isinstance(raw, Mapping):
            raise PPOError("PPO settings must be a table of names and values")
        known = {item.name for item in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise PPOError(f"unknown PPO setting(s): {', '.join(unknown)}")
        values = {
            name: tuple(value) if isinstance(value, list) else value for name, value in raw.items()
        }
        try:
            return cls(**values)
        except TypeError as exc:  # a value of the wrong kind
            raise PPOError(f"PPO settings: {exc}") from exc

    @classmethod
    def from_toml(cls, path: Path) -> PPOSettings:
        """Read a settings file. Its [sections] only group the names; every name must be
        one of this class's fields, and a missing one keeps its default."""

        try:
            raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise PPOError(f"cannot read PPO settings {path}: {exc}") from exc
        flat: dict[str, Any] = {}
        for key, value in raw.items():
            items = value.items() if isinstance(value, dict) else [(key, value)]
            for name, item in items:
                if name in flat:
                    raise PPOError(f"{path}: {name} is given twice")
                flat[name] = item
        return cls.from_json(flat)

    def fingerprint(self) -> str:
        text = json.dumps(self.to_json(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_settings_file(path: Path) -> PPOSettings:
    """A league's frozen settings (``SETTINGS_FILE``), or settings from a TOML file."""

    path = Path(path)
    if path.suffix.lower() == ".toml":
        return PPOSettings.from_toml(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PPOError(f"cannot read PPO settings {path}: {exc}") from exc
    return PPOSettings.from_json(raw)


def write_settings_file(path: Path, settings: PPOSettings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(settings.to_json(), indent=2, sort_keys=True), "utf-8")
    temporary.replace(path)


def settings_in(saved: Any) -> PPOSettings | None:
    """The PPO settings a saved driver carries (a league's ``league-best.pt``, a car's
    champion or state, a learner's ``learner-state.pt``); ``None`` for any other driver."""

    if not isinstance(saved, Mapping):
        return None
    for place in (saved, saved.get("learner"), saved.get("full")):
        if (
            isinstance(place, Mapping)
            and place.get("method") == METHOD_PPO
            and isinstance(place.get("ppo_settings"), Mapping)
        ):
            return PPOSettings.from_json(place["ppo_settings"])
    return None


def recipe_problems(config: Any) -> list[str]:
    """Why a league's recipe cannot drive for PPO, if it cannot. PPO uses the recipe's
    driver network, inputs and reward; its QR-SAC learning numbers are not used."""

    found = []
    algorithm = config.algorithm
    if algorithm.name != "qrsac" or algorithm.pedal_modes != 4:
        found.append("the recipe's driver is not the four-pedal-mode QR-SAC driver")
    if config.policy_guard is not None:
        found.append("the recipe has a [policy_guard], which is for a QR-SAC driver only")
    if config.replay.action_semantics != "requested_command_v2":
        found.append("the recipe's rows do not hold the requested commands")
    return found


# --------------------------------------------------------------------------------------
# Probabilities, advantages
# --------------------------------------------------------------------------------------


def _torch() -> Any:
    import torch

    return torch


def pedal_indices(actions: Any) -> NDArray[np.int64]:
    """The pedal mode of each (steering, gas, brake) command: 0 coast, 1 gas, 2 brake,
    3 both (the hybrid actor's order)."""

    values = np.asarray(actions, dtype=np.float32).reshape(-1, 3)
    gas = values[:, 1] >= PEDAL_PRESSED
    brake = values[:, 2] >= PEDAL_PRESSED
    return (gas.astype(np.int64) + 2 * brake.astype(np.int64)).astype(np.int64)


def tanh_log_abs_det_jacobian(latent: Any) -> Any:
    """log |d tanh(x) / dx|, worked out stably before squashing (as SACLearner does)."""

    torch = _torch()
    return 2.0 * (math.log(2.0) - latent - torch.nn.functional.softplus(-2.0 * latent))


def log_probability(mean: Any, log_std: Any, logits: Any, latent: Any, pedal: Any) -> Any:
    """The log-probability of each action: the steering's (a normal distribution before it
    is squashed by tanh) plus the chosen pedal mode's. Shapes (n, 1), (n, 1), (n, 4),
    (n, 1), (n, 1) long; returns (n,). It is the probability ``episodic_ppo.joint_log_prob``
    works out, written without its checks, which make a graphics card wait."""

    torch = _torch()
    std = log_std.exp()
    steering = (
        -0.5 * ((latent - mean) / std).square() - log_std - 0.5 * math.log(2.0 * math.pi)
    ) - tanh_log_abs_det_jacobian(latent)
    pedals = torch.nn.functional.log_softmax(logits, dim=-1).gather(1, pedal)
    return (steering + pedals).squeeze(1)


def entropies(log_std: Any, logits: Any) -> tuple[Any, Any]:
    """Mean entropy of the steering (of the normal distribution before squashing; the
    squashed one has no closed form) and of the pedal choice."""

    torch = _torch()
    steering = (HALF_LOG_TWO_PI_E + log_std).mean()
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    pedals = -(log_probs.exp() * log_probs).sum(dim=-1).mean()
    return steering, pedals


def gae(
    rewards: Any,
    values: Any,
    next_values: Any,
    terminated: Any,
    ends: Any,
    *,
    gamma: float,
    lam: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generalised advantage estimation along pieces of races (Schulman et al. 2016).

    Row ``t`` holds one decision: its reward, the value of its state and of the state after
    it. ``terminated`` says the race ended there (nothing follows: no value after it);
    ``ends`` says the piece of race ends there (the race ended, was cut, or the next row
    belongs to another piece). Where a piece ends without the race ending, the value after
    it stands in for what follows. Returns (advantages, value targets = advantages + values).
    """

    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    next_values = np.asarray(next_values, dtype=np.float64)
    alive = 1.0 - np.asarray(terminated, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.bool_)
    count = len(rewards)
    if not (len(values) == len(next_values) == len(alive) == len(ends) == count):
        raise PPOError("GAE needs one value of each kind per row")
    deltas = rewards + gamma * alive * next_values - values
    advantages = np.zeros(count, dtype=np.float64)
    following = 0.0
    for index in range(count - 1, -1, -1):
        if ends[index]:
            following = 0.0
        following = deltas[index] + gamma * lam * following
        advantages[index] = following
    return advantages, advantages + values


# --------------------------------------------------------------------------------------
# The networks
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def _own_random_streams() -> Any:
    """Leave Python's, NumPy's and PyTorch's (processor) random streams as they were."""

    torch = _torch()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def build_actor(observation_dim: int, algorithm: Any, *, seed: int) -> Any:
    """The recipe's QR-SAC driver network (on the processor), as a QR-SAC learner builds it,
    so a PPO driver is a QR-SAC driver to every tool that drives one. Building it does not
    move the caller's random streams."""

    from tmrl_speedrun.algorithms.sac import SACLearner

    if algorithm.name != "qrsac" or algorithm.pedal_modes != 4:
        raise PPOError("a PPO driver is the recipe's four-pedal-mode QR-SAC driver")
    with _own_random_streams():
        learner = SACLearner(
            observation_dim, dataclasses.replace(algorithm, device="cpu"), seed=seed
        )
    return learner.actor


def build_value(observation_dim: int, sizes: Sequence[int], *, seed: int) -> Any:
    """PPO's value network: tanh layers, orthogonal starting weights (gain sqrt 2, the last
    layer 1), as CleanRL builds it."""

    torch = _torch()
    nn = torch.nn
    with _own_random_streams():
        torch.manual_seed(seed)
        layers: list[Any] = []
        width = observation_dim
        for size in sizes:
            layer = nn.Linear(width, int(size))
            nn.init.orthogonal_(layer.weight, math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
            layers += [layer, nn.Tanh()]
            width = int(size)
        last = nn.Linear(width, 1)
        nn.init.orthogonal_(last.weight, 1.0)
        nn.init.zeros_(last.bias)
        return nn.Sequential(*layers, last)


# --------------------------------------------------------------------------------------
# Rows: gathered, filtered, made into a batch
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PPOBatch:
    """One batch of rows, in the order the cars drove them."""

    observations: NDArray[np.float32]
    next_observations: NDArray[np.float32]
    actions: NDArray[np.float32]
    steering_latents: NDArray[np.float32]
    log_probs: NDArray[np.float32]
    rewards: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    ends: NDArray[np.bool_]  # the piece of race ends after this row
    driver_versions: NDArray[np.int64]

    @property
    def size(self) -> int:
        return len(self.rewards)


class PPORollout:
    """The rows gathered for the next update, as the pieces of races they came in."""

    def __init__(self, settings: PPOSettings, observation_dim: int) -> None:
        self.settings = settings
        self.observation_dim = observation_dim
        self._pieces: list[dict[str, NDArray[Any]]] = []
        self.rows = 0

    def add(self, chunk: Mapping[str, Any], driver_version: int) -> tuple[int, int, int]:
        """Take a chunk of one car's rows while ``driver_version`` is the newest driver.
        Returns (rows kept, stale rows dropped, unusable rows dropped). A row is stale when
        its driver is more than ``max_version_lag`` versions older (or newer, which no car
        can have); unusable when it holds a value that is not a number, or when the chunk
        has no probabilities at all (a car that does not drive for PPO)."""

        count = len(np.asarray(chunk["rewards"]))
        if count == 0:
            return 0, 0, 0
        if any(name not in chunk for name in PPO_FIELDS):
            return 0, 0, count
        observations = np.asarray(chunk["observations"], dtype=np.float32)
        next_observations = np.asarray(chunk["next_observations"], dtype=np.float32)
        actions = np.asarray(chunk["actions"], dtype=np.float32)
        rewards = np.asarray(chunk["rewards"], dtype=np.float32)
        terminated = np.asarray(chunk["terminated"], dtype=np.bool_)
        truncated = np.asarray(chunk["truncated"], dtype=np.bool_)
        log_probs = np.asarray(chunk["log_probs"], dtype=np.float32)
        versions = np.asarray(chunk["driver_versions"], dtype=np.int64)
        latents = np.asarray(chunk["steering_latents"], dtype=np.float32)
        if (
            observations.shape != (count, self.observation_dim)
            or next_observations.shape != (count, self.observation_dim)
            or actions.shape != (count, 3)
            or any(len(values) != count for values in (terminated, truncated, log_probs))
            or len(versions) != count
            or len(latents) != count
        ):
            raise PPOError("a chunk of PPO rows does not match the learner's shapes")
        good = (
            np.isfinite(observations).all(axis=1)
            & np.isfinite(next_observations).all(axis=1)
            & np.isfinite(actions).all(axis=1)
            & np.isfinite(rewards)
            & np.isfinite(log_probs)
            & np.isfinite(latents)
        )
        oldest = driver_version - self.settings.max_version_lag
        fresh = (versions >= oldest) & (versions <= driver_version)
        keep = good & fresh
        # Where a piece of race ends: where the race ended or was cut, at the chunk's end,
        # before a row that is left out, and where the next row does not start from the
        # state this one ended in.
        ends = terminated | truncated
        ends[-1] = True
        if count > 1:
            ends[:-1] |= ~keep[1:] | np.any(next_observations[:-1] != observations[1:], axis=1)
        kept = int(keep.sum())
        if kept:
            self._pieces.append(
                {
                    "observations": observations[keep],
                    "next_observations": next_observations[keep],
                    "actions": actions[keep],
                    "steering_latents": latents[keep],
                    "log_probs": log_probs[keep],
                    "rewards": rewards[keep],
                    "terminated": terminated[keep],
                    "ends": ends[keep],
                    "driver_versions": versions[keep],
                }
            )
            self.rows += kept
        return kept, int((good & ~fresh).sum()), int((~good).sum())

    def take(self) -> PPOBatch:
        """Everything gathered, as one batch; the rollout is empty after."""

        pieces, self._pieces, self.rows = self._pieces, [], 0
        if not pieces:
            raise PPOError("no rows gathered yet")
        joined = {name: np.concatenate([piece[name] for piece in pieces]) for name in pieces[0]}
        return PPOBatch(**joined)

    def clear(self) -> None:
        self._pieces, self.rows = [], 0


# --------------------------------------------------------------------------------------
# The learner
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PPOMetrics:
    """One PPO update (a batch learned from in a few passes). ``critic_loss`` (the value
    network's loss) and ``q_mean`` (its mean guess) are named as QR-SAC's are, so the
    league's charts show them."""

    policy_loss: float
    critic_loss: float
    q_mean: float
    return_mean: float
    policy_entropy: float
    steering_entropy: float
    pedal_entropy: float
    steering_std: float
    approx_kl: float
    clip_fraction: float
    explained_variance: float
    gradient_norm: float
    # Before learning: how far the learner's log-probabilities of the rows from the newest
    # driver are from what the cars sent (near 0 when both have the same driver).
    fresh_log_prob_gap: float
    rows: int
    lagged_share: float  # rows from a driver older than the newest
    epochs_done: int
    minibatch_updates: int
    iterations: int
    # Set when the update gave numbers that are not numbers: it was undone.
    actor_update_rolled_back: bool = False


class PPOLearner:
    """PPO's driver and value network, how they learn from a batch, and how a car acts."""

    method = METHOD_PPO

    def __init__(
        self,
        observation_dim: int,
        settings: PPOSettings,
        algorithm: Any,
        *,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if observation_dim <= 0:
            raise PPOError("a PPO driver needs at least one input")
        torch = _torch()
        self.torch = torch
        self.settings = settings
        self.fingerprint = settings.fingerprint()
        self.observation_dim = observation_dim
        self.action_dim = 3
        self.seed = seed
        self.network: str | None = None  # plain layers (a car asks for its network)
        self.hidden_sizes = tuple(int(width) for width in algorithm.hidden_sizes)
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"requested {device}, but torch.cuda.is_available() is false")
        self.device = torch.device(device)
        self.actor = build_actor(observation_dim, algorithm, seed=seed).to(self.device)
        self.value = build_value(observation_dim, settings.value_sizes, seed=seed + 1).to(
            self.device
        )
        # Named as a QR-SAC learner's: what the league saves as "critic" is the value network.
        self.critic = self.value
        self.target_critic = self.value
        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.actor.parameters()), "lr": settings.policy_lr},
                {"params": list(self.value.parameters()), "lr": settings.value_lr},
            ],
            eps=settings.adam_epsilon,
        )
        # What the league shows as a QR-SAC driver's temperature: here the pedal entropy
        # bonus, the nearest thing PPO has. It never changes.
        self.log_alpha = torch.tensor(
            math.log(max(settings.entropy_pedals, 1e-6)), device=self.device
        )
        self.target_entropy = 0.0  # read by the shared learner; PPO has no entropy target
        self.updates = 0  # gradient steps
        self.iterations = 0  # batches learned from
        self.rows_learned = 0
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed + 2)
        self.last_metrics: PPOMetrics | None = None
        # The car's side: its own random stream, and what the last decision was drawn as.
        self.act_generator = torch.Generator(device=self.device)
        self.act_generator.manual_seed(seed + 3)
        self.last_log_prob = 0.0
        self.last_steering_latent = 0.0

    # ----------------------------------------------------------------------------------
    # Interface the league uses for a QR-SAC learner

    @property
    def alpha(self) -> Any:
        return self.log_alpha.exp()

    def actor_state_cpu(self) -> dict[str, Any]:
        return {key: value.detach().cpu().clone() for key, value in self.actor.state_dict().items()}

    def configure_reference_policy(self, *_args: Any, **_kwargs: Any) -> None:
        raise PPOError("the policy guard is for a QR-SAC driver; a PPO driver has none")

    def critic_only_update(self, _batch: Any) -> Any:
        raise PPOError("a critic warm-up is for a QR-SAC driver (PPO has a value network)")

    def update(self, _batch: Any) -> Any:
        raise PPOError("a PPO learner learns from a batch of fresh rows (learn), not a replay")

    # ----------------------------------------------------------------------------------
    # The car's side

    def _tensor(self, values: Any, dtype: Any) -> Any:
        return self.torch.as_tensor(np.asarray(values), device=self.device).to(dtype)

    def act(self, observation: NDArray[np.floating[Any]], *, deterministic: bool = False) -> Any:
        """One decision drawn from the driver (or with ``deterministic`` the most likely
        steering and pedal mode, as a QR-SAC driver drives its test laps). The draw's
        log-probability and its steering before squashing are kept in ``last_log_prob``
        and ``last_steering_latent``, for the row the car sends."""

        torch = self.torch
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.observation_dim,):
            raise PPOError("PPO observation dimension mismatch")
        with torch.inference_mode():
            tensor = torch.as_tensor(values, device=self.device).unsqueeze(0)
            mean, log_std, logits = self.actor.parameters_for_distribution(tensor)
            if deterministic:
                latent = mean
                pedal = logits.argmax(dim=-1, keepdim=True)
            else:
                noise = torch.randn(
                    mean.shape, dtype=mean.dtype, device=mean.device, generator=self.act_generator
                )
                latent = mean + log_std.exp() * noise
                probabilities = torch.softmax(logits, dim=-1)
                pedal = torch.multinomial(probabilities, 1, generator=self.act_generator)
            log_prob = log_probability(mean, log_std, logits, latent, pedal)
            gas = ((pedal == 1) | (pedal == 3)).to(latent.dtype)
            brake = ((pedal == 2) | (pedal == 3)).to(latent.dtype)
            command = torch.cat((torch.tanh(latent), gas, brake), dim=1)[0].cpu().numpy()
            self.last_log_prob = float(log_prob[0])
            self.last_steering_latent = float(latent[0, 0])
        return command.astype(np.float32, copy=False)

    # ----------------------------------------------------------------------------------
    # The learner's side

    def log_probabilities(self, batch: PPOBatch) -> Any:
        """The driver's log-probability of each row's action, as it is now (no gradient)."""

        torch = self.torch
        with torch.no_grad():
            observations = self._tensor(batch.observations, torch.float32)
            latent = self._tensor(batch.steering_latents, torch.float32).view(-1, 1)
            pedal = self._tensor(pedal_indices(batch.actions), torch.long).view(-1, 1)
            mean, log_std, logits = self.actor.parameters_for_distribution(observations)
            return log_probability(mean, log_std, logits, latent, pedal)

    def learn(self, batch: PPOBatch, driver_version: int) -> PPOMetrics:
        """One PPO update: advantages by GAE with the value network as it is, then
        ``epochs`` passes in shuffled minibatches; ``driver_version`` is the newest driver
        (rows from older ones count as lagged). If the numbers stop being numbers, the
        networks and optimiser are put back as they were and the metrics say so."""

        torch, s = self.torch, self.settings
        size = batch.size
        if size == 0:
            raise PPOError("an empty batch")
        observations = self._tensor(batch.observations, torch.float32)
        next_observations = self._tensor(batch.next_observations, torch.float32)
        latent = self._tensor(batch.steering_latents, torch.float32).view(-1, 1)
        pedal = self._tensor(pedal_indices(batch.actions), torch.long).view(-1, 1)
        old_log_probs = self._tensor(batch.log_probs, torch.float32)
        fresh = batch.driver_versions == driver_version
        with torch.no_grad():
            values = self.value(observations).squeeze(-1)
            next_values = self.value(next_observations).squeeze(-1)
            now = self.log_probabilities(batch)
            gap = (now - old_log_probs).abs()
            # One wait for the graphics card: GAE runs over the rows in order on this side.
            values_np = values.cpu().numpy()
            next_values_np = next_values.cpu().numpy()
            gap_np = gap.cpu().numpy()
        advantages_np, returns_np = gae(
            batch.rewards,
            values_np,
            next_values_np,
            batch.terminated,
            batch.ends,
            gamma=s.gamma,
            lam=s.gae_lambda,
        )
        spread = float(np.var(returns_np))
        explained = (
            float(1.0 - np.var(returns_np - values_np) / spread) if spread > 0 else float("nan")
        )
        advantages = self._tensor(advantages_np, torch.float32)
        returns = self._tensor(returns_np, torch.float32)
        old_values = values.detach()
        before = (
            copy.deepcopy(self.actor.state_dict()),
            copy.deepcopy(self.value.state_dict()),
            copy.deepcopy(self.optimizer.state_dict()),
        )
        parameters = [*self.actor.parameters(), *self.value.parameters()]
        groups = max(1, round(size / s.minibatch_rows))
        sums = torch.zeros(9, device=self.device)
        steps = 0
        epochs_done = 0
        self.actor.train()
        self.value.train()
        for _epoch in range(s.epochs):
            order = torch.randperm(size, generator=self.generator, device=self.device)
            epoch_kl = torch.zeros((), device=self.device)
            for rows in torch.tensor_split(order, groups):
                mean, log_std, logits = self.actor.parameters_for_distribution(observations[rows])
                new_log_probs = log_probability(mean, log_std, logits, latent[rows], pedal[rows])
                log_ratio = new_log_probs - old_log_probs[rows]
                ratio = log_ratio.exp()
                advantage = advantages[rows]
                if s.normalize_advantages and len(rows) > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                policy_loss = torch.maximum(
                    -advantage * ratio,
                    -advantage * ratio.clamp(1.0 - s.clip, 1.0 + s.clip),
                ).mean()
                value = self.value(observations[rows]).squeeze(-1)
                value_error = (value - returns[rows]).square()
                if s.value_clip > 0:
                    clipped = old_values[rows] + (value - old_values[rows]).clamp(
                        -s.value_clip, s.value_clip
                    )
                    value_error = torch.maximum(value_error, (clipped - returns[rows]).square())
                value_loss = 0.5 * value_error.mean()
                steering_entropy, pedal_entropy = entropies(log_std, logits)
                loss = (
                    policy_loss
                    + s.value_loss_weight * value_loss
                    - s.entropy_steering * steering_entropy
                    - s.entropy_pedals * pedal_entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, s.max_grad_norm)
                self.optimizer.step()
                steps += 1
                with torch.no_grad():
                    kl = ((ratio - 1.0) - log_ratio).mean()
                    epoch_kl += kl
                    sums += torch.stack(
                        (
                            policy_loss.detach(),
                            value_loss.detach(),
                            steering_entropy.detach(),
                            pedal_entropy.detach(),
                            log_std.detach().exp().mean(),
                            kl,
                            ((ratio - 1.0).abs() > s.clip).float().mean(),
                            norm.detach().to(torch.float32),
                            value.detach().mean(),
                        )
                    )
            epochs_done += 1
            # A wait for the card only when there is an early stop to decide.
            if s.target_kl > 0 and float(epoch_kl) / groups > s.target_kl:
                break
        self.actor.eval()
        self.value.eval()
        means = (sums / max(1, steps)).tolist()
        rolled_back = not all(math.isfinite(number) for number in means)
        if rolled_back:
            self.actor.load_state_dict(before[0])
            self.value.load_state_dict(before[1])
            self.optimizer.load_state_dict(before[2])
        else:
            self.updates += steps
            self.iterations += 1
            self.rows_learned += size
        policy_loss_m, value_loss_m, steer_h, pedal_h, std, kl_m, clipped_m, norm_m, value_m = means
        fresh_gap = float(gap_np[fresh].max()) if bool(fresh.any()) else 0.0
        self.last_metrics = PPOMetrics(
            policy_loss=policy_loss_m,
            critic_loss=value_loss_m,
            q_mean=value_m,
            return_mean=float(returns_np.mean()),
            policy_entropy=steer_h + pedal_h,
            steering_entropy=steer_h,
            pedal_entropy=pedal_h,
            steering_std=std,
            approx_kl=kl_m,
            clip_fraction=clipped_m,
            explained_variance=explained,
            gradient_norm=norm_m,
            fresh_log_prob_gap=fresh_gap,
            rows=size,
            lagged_share=float(1.0 - fresh.mean()),
            epochs_done=epochs_done,
            minibatch_updates=0 if rolled_back else steps,
            iterations=self.iterations,
            actor_update_rolled_back=rolled_back,
        )
        return self.last_metrics

    # ----------------------------------------------------------------------------------
    # Saving and loading

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "method": METHOD_PPO,
            "ppo_settings": self.settings.to_json(),
            "settings_fingerprint": self.fingerprint,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "hidden_sizes": list(self.hidden_sizes),
            "seed": self.seed,
            "updates": self.updates,
            "iterations": self.iterations,
            "rows_learned": self.rows_learned,
            "actor": self.actor.state_dict(),
            "critic": self.value.state_dict(),  # the value network (see __init__)
            "optimizer": self.optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "generator_state": self.generator.get_state(),
            "act_generator_state": self.act_generator.get_state(),
        }

    def _check(self, state: Mapping[str, Any]) -> None:
        if state.get("method") != METHOD_PPO:
            raise PPOError(
                "this saved driver is not a PPO one (it learns by "
                f"{state.get('method') or 'qrsac'}); a PPO league cannot continue from it"
            )
        if int(state.get("observation_dim", -1)) != self.observation_dim:
            raise PPOError("the saved PPO driver has another number of inputs")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Everything back, for the same settings: networks, optimiser, counters, streams."""

        self._check(state)
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise PPOError("unknown PPO state format")
        if state.get("settings_fingerprint") != self.fingerprint:
            raise PPOError("the saved PPO learner was made with other PPO settings")
        self.actor.load_state_dict(state["actor"], strict=True)
        self.value.load_state_dict(state["critic"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])
        self.iterations = int(state["iterations"])
        self.rows_learned = int(state.get("rows_learned", 0))
        for generator, name in (
            (self.generator, "generator_state"),
            (self.act_generator, "act_generator_state"),
        ):
            saved = state.get(name)
            if saved is not None:
                # Saved on another kind of device, it does not fit: this one's stream goes on.
                with contextlib.suppress(RuntimeError, ValueError, TypeError):
                    generator.set_state(saved)

    def load_weights(self, state: Mapping[str, Any]) -> None:
        """Start from a saved driver and value network, with a fresh optimiser. A learner's
        own save (it counts ``rows``) brings its counts along."""

        self._check(state)
        self.actor.load_state_dict(state["actor"], strict=True)
        if isinstance(state.get("critic"), Mapping):
            # Another value network size does not fit: it starts afresh.
            with contextlib.suppress(RuntimeError):
                self.value.load_state_dict(state["critic"], strict=True)
        if "rows" in state:
            for name in ("updates", "iterations", "rows_learned"):
                value = state.get(name)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    setattr(self, name, value)

    def carry_optimizer(self, full: Mapping[str, Any]) -> bool:
        """Keep a saved optimiser's running averages after a settings change, when they fit;
        the learning rates are these settings' own. Returns whether they were kept."""

        saved = full.get("optimizer")
        if full.get("method") != METHOD_PPO or not isinstance(saved, Mapping):
            return False
        before = copy.deepcopy(self.optimizer.state_dict())
        try:
            self.optimizer.load_state_dict(dict(saved))
        except (ValueError, RuntimeError, KeyError, TypeError):
            self.optimizer.load_state_dict(before)
            return False
        rates = (self.settings.policy_lr, self.settings.value_lr)
        for group, rate in zip(self.optimizer.param_groups, rates, strict=True):
            group["lr"] = rate
        return True

    def weights(self) -> dict[str, Any]:
        """What the shared learner adds to its saved weights for a PPO driver."""

        return {
            "method": METHOD_PPO,
            "ppo_settings": self.settings.to_json(),
            "iterations": self.iterations,
            "rows_learned": self.rows_learned,
        }
