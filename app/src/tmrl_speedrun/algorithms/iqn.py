"""IQN (implicit quantile networks), set up the way Linesight uses it, on this project's inputs.

Linesight (github.com/Linesight-RL/linesight) drives Trackmania with an IQN Q-network and a
small set of key presses. This module borrows its method only: the cars keep this project's
observation vector (sight rays included when a league has them), simulator, reward, league
and champion tests. Each setting of ``IQNSettings`` below gives Linesight's value and says
where one was ADAPTED and why; what was left out is Linesight's image branch (the gym has no
pictures), its own inputs and reward, its 5 % held-out memory and its mixed precision.

EXPERIMENTAL in this trainer: in 15-minute trials from scratch on Vacanza (10 cars, one run
each) Linesight's settings and three versions of them finished no lap; version 2 with gamma
0.995 and no mini race (``configs/iqn/linesight-v2-g995.toml``, what a new league gets) did,
and was faster than QR-SAC at minute 15. In 105-minute runs (one per map, lidar), raced
against QR-SAC's champion on the same 116 starts, it was 0.22 s faster on Vacanza and lost on
Niflheim, and its champions missed the finish on 1 to 11 % of starts. QR-SAC stays the tested
method.

The pieces:

* ``IQNSettings``: every setting, with Linesight's values as defaults (read from a TOML
  file such as ``configs/iqn/linesight.toml``). The QR-SAC recipe a league names still sets
  the cars' inputs, reward and n-step rows; it is not changed or read for learning here.
* ``ActionSet``: the discrete actions, each a (steering, gas, brake) command as the cars
  already send. A replay row holds the command a car asked for, so it maps back exactly.
* the Q-network (``network_type``): a plain torso over the observation and the mini-race
  clock, a cosine embedding of the quantile fractions multiplied in, and a dueling head.
* ``IQNLearner``: the online and target networks, the quantile Huber loss, Linesight's
  targets, schedules and replay budget, and the car's way of choosing an action. It offers
  the attribute names the league's shared learner and cars already use for a QR-SAC
  learner (``actor``, ``critic``, ``target_critic``, ``log_alpha``, ``update``, ``act``,
  ``state_dict``), so the league code changes little. The "actor" is the Q-network itself:
  the driver is its greedy choice.

Rainbow (Hessel et al. 2018) has six parts; IQN here already has four of them (a value
distribution, the dueling head, n-step rows, and double DQN as ``target_action =
"double"``). The other two are settings, both OFF by default and EXPERIMENTAL: prioritized
replay (``prioritized_replay``; the priorities live with the replay,
``algorithms/prioritized.py``) and noisy nets (``noisy_nets``: the head's layers are
``NoisyLinear`` ones). Off, the settings, their fingerprint and the network are as before.
``configs/iqn/rainbow-g995.toml`` turns all of them on; the panel offers it as "Rainbow".

PyTorch is imported only when a network is built, like ``sac.py`` does.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

METHOD_QRSAC = "qrsac"
METHOD_IQN = "iqn"
LEARNER_METHODS = (METHOD_QRSAC, METHOD_IQN)
# A league's frozen copy of its IQN settings, written once when the league is created.
SETTINGS_FILE = "iqn-settings.json"
DEFAULT_CONFIG = "configs/iqn/linesight.toml"
STATE_SCHEMA_VERSION = 1
TARGET_ACTIONS = ("per_quantile_max", "double", "mean_greedy")
# What IQN's schedules count (IQNSettings.schedule_clock).
SCHEDULE_CLOCKS = ("rows", "learning")
# The learner reads its numbers back from the graphics card this often (in updates), not
# after every update: each read makes the processor wait for the card.
METRICS_EVERY = 25
# Linesight's network uses leaky ReLUs with this slope.
LEAKY_SLOPE = 0.01
# Gas and brake are pressed at 0.5 and above (``tickgym_environment.TickGymEnvironment.step``).
PEDAL_PRESSED = 0.5
# Settings added after IQN leagues existed (Rainbow's prioritized replay and noisy nets),
# written as ``to_json`` writes them. At their default they are left out of a settings file
# and of the fingerprint, so a league made before them still resumes exactly.
LATER_SETTINGS: dict[str, Any] = {
    "prioritized_replay": False,
    "per_alpha": 0.5,
    "per_beta_schedule": [[0, 0.4], [15_000_000, 1.0]],
    "per_epsilon": 1e-6,
    "noisy_nets": False,
    "noisy_sigma0": 0.5,
}


class IQNError(ValueError):
    """IQN settings or saved state that cannot be used."""


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


Schedule = tuple[tuple[int, float], ...]
MemorySchedule = tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class IQNSettings:
    """IQN's settings. Defaults are Linesight's (config_files/config.py), except where the
    comment says a value was adapted. Steps are counted in decisions ("frames" in
    Linesight); both projects decide 20 times a second, so its step counts carry over."""

    # The actions: Linesight's 12 are 3 steerings x 4 pedal choices (inputs_list.py).
    steering_levels: int = 3
    both_pedals: bool = True
    # The network: Linesight's float branch is two layers of 256 (float_hidden_dim), its
    # quantile embedding 64 cosines (iqn_embedding_dimension), and each dueling head one
    # hidden layer of dense_hidden_dimension // 2 = 512. Its image branch has no
    # counterpart here, so the heads read the 256 torso features only.
    torso_sizes: tuple[int, ...] = (256, 256)
    embedding_dim: int = 64
    head_hidden: int = 512
    dueling: bool = True
    # IQN: quantile samples for learning (iqn_n) and for choosing an action (iqn_k).
    quantiles_learn: int = 8
    quantiles_act: int = 32
    # Linesight's iqn_kappa is 5e-3. ADAPTED x5: this project pays 0.05 per metre where
    # Linesight pays 0.01 (time costs about the same), so its value differences are about
    # five times larger.
    kappa: float = 0.025
    # How the next state's value is taken: Linesight with use_ddqn = False takes the best
    # action of the target network for each quantile sample on its own
    # ("per_quantile_max"); "double" is its use_ddqn = True (the online network chooses,
    # by the mean); "mean_greedy" is the IQN paper's (the target network chooses).
    target_action: str = "per_quantile_max"
    # Linesight scales each row's loss by how spread out its target is
    # (target_self_loss_clamp_ratio = 4).
    loss_by_target_spread: bool = True
    target_spread_clamp_ratio: float = 4.0
    # Discount and horizon. n_steps must equal the recipe's algorithm.n_step (the cars
    # build the rows); Linesight's is 3.
    n_steps: int = 3
    gamma_schedule: Schedule = ((0, 0.999), (1_500_000, 0.999), (2_500_000, 1.0))
    # The "mini race": 7000 ms at 50 ms a decision (temporal_mini_race_duration_ms).
    mini_race_steps: int = 140
    oversample_long_term_steps: int = 40
    oversample_maximum_term_steps: int = 5
    # Optimiser: RAdam, its learning rate falling with the decisions driven.
    batch_size: int = 512
    lr_schedule: Schedule = (
        (0, 1e-3),
        (3_000_000, 5e-5),
        (12_000_000, 5e-5),
        (15_000_000, 1e-5),
    )
    adam_epsilon: float = 1e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    # After each update every weight is multiplied by 1 - learning rate x this.
    weight_decay_lr_ratio: float = 0.02
    clip_grad_norm: float = 30.0
    clip_grad_value: float = 1000.0
    # Target network: moved 2 % of the way to the online one after every 2048 rows learned
    # from (soft_update_tau, number_memories_trained_on_between_target_network_updates).
    target_soft_tau: float = 0.02
    target_every_samples: int = 2048
    # Replay: each row is learned from 32 times on average
    # (number_times_single_memory_is_used_before_discard); batches are drawn from the
    # newest rows only, as many as the memory schedule says (step, rows, rows before
    # learning starts).
    samples_per_row: float = 32.0
    # What the schedules (learning rate, gamma, exploration) count. "rows": decisions driven,
    # as Linesight does; its learner keeps up with its games. "learning" (NOT Linesight's):
    # the decisions Linesight would have driven for the learning done so far, the rows
    # before learning starts plus the rows learned from / samples_per_row, never more than
    # the rows driven. With more cars than the learner keeps up with (ten cars give about
    # 4,500 rows a second, the card learns from about 14 x each), "rows" ran Linesight's
    # schedules out at under half its learning (iqn0, 2026-11-26). The memory schedule
    # always counts rows driven.
    schedule_clock: str = "rows"
    memory_schedule: MemorySchedule = (
        (0, 50_000, 20_000),
        (5_000_000, 100_000, 75_000),
        (7_000_000, 200_000, 150_000),
    )
    # Not Linesight's: the league keeps laps that reached the finish apart and draws this
    # share of a batch from them (shared_learner.FINISHED_SHARE). 0 turns that off.
    finished_share: float = 0.10
    # Exploration in training races: a random action with probability epsilon, else with
    # probability epsilon_boltzmann the best action after Gaussian noise of size
    # tau_boltzmann on the action values, else the best action.
    epsilon_schedule: Schedule = ((0, 1.0), (50_000, 1.0), (300_000, 0.1), (3_000_000, 0.03))
    epsilon_boltzmann_schedule: Schedule = ((0, 0.15), (3_000_000, 0.03))
    # Linesight's tau_epsilon_boltzmann is 0.01. ADAPTED x5, as kappa.
    tau_boltzmann: float = 0.05
    # A row's n steps stop before a later exploring action
    # (discard_non_greedy_actions_in_nsteps).
    cut_n_steps_at_exploration: bool = True
    # The driver goes out to the cars after this many updates
    # (send_shared_network_every_n_batches) ...
    publish_every_updates: int = 10
    # ... and a car takes a newer one every this many decisions of a training race
    # (Linesight: update_inference_network_every_n_actions = 20). ADAPTED to 100: here each
    # take is a round trip to the learner, and every 20 would cost a car about a fifth of
    # its speed. 0: only at the start of each race, as the league's QR-SAC cars do.
    refresh_every_decisions: int = 100
    # --- Rainbow's other two parts (NOT Linesight's; both off by default, EXPERIMENTAL) ---
    # Prioritized replay (Schaul et al. 2016, as Rainbow uses it). Within the window of
    # newest rows the memory schedule gives, a row is drawn with probability proportional
    # to its priority ** per_alpha, and its loss is weighted by (N x P(row)) ** -beta,
    # divided by the batch's largest weight (N: the rows in the window). Beta follows
    # per_beta_schedule on the schedules' clock (straight lines, as Rainbow anneals it; by
    # default from 0.4 to 1 over Linesight's 15 million decisions, where its learning
    # rate ends). A new row gets the largest priority seen so far; after each update a
    # row's priority is its quantile Huber loss averaged over the quantile samples
    # (Rainbow-IQN, Toromanoff et al. 2019) plus per_epsilon. The budget of samples per
    # row, the window and the share from finished laps (weight 1) are as without it.
    prioritized_replay: bool = False
    per_alpha: float = 0.5
    per_beta_schedule: Schedule = ((0, 0.4), (15_000_000, 1.0))
    per_epsilon: float = 1e-6
    # Noisy nets (Fortunato et al. 2018, factorised Gaussian, as Rainbow uses them): the
    # dueling head's layers (value and advantage streams; not the torso) become NoisyLinear
    # ones with learned noise scales, starting at noisy_sigma0 / sqrt(inputs). Noise is
    # drawn anew for every learning batch (online and target networks apart) and for every
    # decision of a training race; test laps and champion timing use the mean weights.
    # Rainbow then explores by the noise alone: a settings file sets epsilon_schedule and
    # epsilon_boltzmann_schedule to [[0, 0.0]] (nothing here forces it).
    noisy_nets: bool = False
    noisy_sigma0: float = 0.5

    def __post_init__(self) -> None:
        problems = self.problems()
        if problems:
            raise IQNError("IQN settings: " + "; ".join(problems))
        # One spelling of each value (a file's 32 is 32.0), so equal settings have equal
        # fingerprints however they were written.
        for item in dataclasses.fields(self):
            value = getattr(self, item.name)
            if item.type == "float":
                value = float(value)
            elif item.name.endswith("_schedule") and item.name != "memory_schedule":
                value = tuple((int(step), float(point)) for step, point in value)
            elif item.name == "memory_schedule":
                value = tuple((int(step), int(rows), int(start)) for step, rows, start in value)
            elif item.name == "adam_betas":
                value = (float(value[0]), float(value[1]))
            elif item.name == "torso_sizes":
                value = tuple(int(size) for size in value)
            object.__setattr__(self, item.name, value)

    def problems(self) -> list[str]:
        found: list[str] = []

        def whole(name: str, low: int, high: int | None = None) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                found.append(f"{name} must be a whole number of at least {low}")
            elif high is not None and value > high:
                found.append(f"{name} must be at most {high}")

        def number(name: str, low: float, high: float | None = None, *, open_low: bool) -> None:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                found.append(f"{name} must be a number")
                return
            below = value <= low if open_low else value < low
            if not math.isfinite(value) or below or (high is not None and value > high):
                side = "above" if open_low else "at least"
                limit = "" if high is None else f" and at most {high:g}"
                found.append(f"{name} must be {side} {low:g}{limit}")

        whole("steering_levels", 3, 255)
        if isinstance(self.steering_levels, int) and self.steering_levels % 2 == 0:
            found.append("steering_levels must be odd, so that straight ahead is one of them")
        if not isinstance(self.both_pedals, bool):
            found.append("both_pedals must be true or false")
        if not self.torso_sizes or any(
            isinstance(size, bool) or not isinstance(size, int) or size < 1
            for size in self.torso_sizes
        ):
            found.append("torso_sizes must be one or more whole numbers of at least 1")
        whole("embedding_dim", 1)
        whole("head_hidden", 1)
        if not isinstance(self.dueling, bool):
            found.append("dueling must be true or false")
        for name in ("quantiles_learn", "quantiles_act"):
            whole(name, 2, 1024)
            if isinstance(getattr(self, name), int) and getattr(self, name) % 2:
                found.append(f"{name} must be even (the fractions are drawn in mirrored pairs)")
        number("kappa", 0.0, open_low=True)
        if self.target_action not in TARGET_ACTIONS:
            found.append(f"target_action must be one of {', '.join(TARGET_ACTIONS)}")
        if not isinstance(self.loss_by_target_spread, bool):
            found.append("loss_by_target_spread must be true or false")
        number("target_spread_clamp_ratio", 1.0, open_low=False)
        if self.n_steps not in (1, 3, 5, 10):
            found.append("n_steps must be 1, 3, 5 or 10 (what a recipe's n_step can be)")
        found += _schedule_problems("gamma_schedule", self.gamma_schedule, 0.0, 1.0)
        whole("mini_race_steps", 0)  # 0: no mini race (the whole race, discounted by gamma)
        whole("oversample_long_term_steps", 0)
        whole("oversample_maximum_term_steps", 0)
        if (
            not found
            and self.mini_race_steps > 0
            and -self.oversample_long_term_steps + self.oversample_maximum_term_steps
            >= self.mini_race_steps + self.oversample_maximum_term_steps
        ):
            found.append("the mini-race clock's draw is empty")
        whole("batch_size", 32, 65_536)
        found += _schedule_problems("lr_schedule", self.lr_schedule, 0.0, None)
        number("adam_epsilon", 0.0, open_low=True)
        if len(self.adam_betas) != 2 or not all(
            isinstance(beta, (int, float)) and 0.0 <= beta < 1.0 for beta in self.adam_betas
        ):
            found.append("adam_betas must be two numbers from 0 to below 1")
        number("weight_decay_lr_ratio", 0.0, open_low=False)
        number("clip_grad_norm", 0.0, open_low=True)
        number("clip_grad_value", 0.0, open_low=True)
        number("target_soft_tau", 0.0, 1.0, open_low=True)
        whole("target_every_samples", 1)
        number("samples_per_row", 0.0, open_low=False)
        if self.schedule_clock not in SCHEDULE_CLOCKS:
            found.append(f"schedule_clock must be one of {', '.join(SCHEDULE_CLOCKS)}")
        found += _memory_problems(self.memory_schedule)
        number("finished_share", 0.0, 0.5, open_low=False)
        # 0 is allowed here: exploration turned off (noisy nets explore by their noise).
        found += _schedule_problems(
            "epsilon_schedule", self.epsilon_schedule, 0.0, 1.0, zero_allowed=True
        )
        found += _schedule_problems(
            "epsilon_boltzmann_schedule",
            self.epsilon_boltzmann_schedule,
            0.0,
            1.0,
            zero_allowed=True,
        )
        number("tau_boltzmann", 0.0, open_low=False)
        if not isinstance(self.cut_n_steps_at_exploration, bool):
            found.append("cut_n_steps_at_exploration must be true or false")
        whole("publish_every_updates", 1)
        whole("refresh_every_decisions", 0)
        if not isinstance(self.prioritized_replay, bool):
            found.append("prioritized_replay must be true or false")
        number("per_alpha", 0.0, 1.0, open_low=False)
        found += _schedule_problems("per_beta_schedule", self.per_beta_schedule, 0.0, 1.0)
        number("per_epsilon", 0.0, open_low=True)
        if not isinstance(self.noisy_nets, bool):
            found.append("noisy_nets must be true or false")
        number("noisy_sigma0", 0.0, open_low=True)
        return found

    # ----------------------------------------------------------------------------------

    @property
    def memory_capacity(self) -> int:
        """The most rows any stage of the memory schedule draws from."""

        return max(rows for _step, rows, _start in self.memory_schedule)

    def to_json(self) -> dict[str, Any]:
        record = json.loads(json.dumps(dataclasses.asdict(self)))  # tuples become lists
        for name, default in LATER_SETTINGS.items():
            # Left out at its default: the same file and fingerprint as before it existed.
            if record.get(name) == default:
                del record[name]
        return record

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> IQNSettings:
        if not isinstance(raw, Mapping):
            raise IQNError("IQN settings must be a table of names and values")
        known = {item.name for item in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise IQNError(f"unknown IQN setting(s): {', '.join(unknown)}")
        values = {name: _tupled(value) for name, value in raw.items()}
        try:
            return cls(**values)
        except TypeError as exc:  # a value of the wrong kind
            raise IQNError(f"IQN settings: {exc}") from exc

    @classmethod
    def from_toml(cls, path: Path) -> IQNSettings:
        """Read a settings file. Its [sections] only group the names; every name must be
        one of this class's fields, and a missing one keeps its default."""

        try:
            raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise IQNError(f"cannot read IQN settings {path}: {exc}") from exc
        flat: dict[str, Any] = {}
        for key, value in raw.items():
            items = value.items() if isinstance(value, dict) else [(key, value)]
            for name, item in items:
                if name in flat:
                    raise IQNError(f"{path}: {name} is given twice")
                flat[name] = item
        return cls.from_json(flat)

    def fingerprint(self) -> str:
        text = json.dumps(self.to_json(), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    # ----------------------------------------------------------------------------------
    # Values that move with the decisions driven ("frames")

    def gamma_at(self, frames: int) -> float:
        return linear_schedule(self.gamma_schedule, frames)

    def learning_rate_at(self, frames: int) -> float:
        return exponential_schedule(self.lr_schedule, frames)

    def epsilon_at(self, frames: int) -> float:
        return exponential_schedule(self.epsilon_schedule, frames)

    def epsilon_boltzmann_at(self, frames: int) -> float:
        return exponential_schedule(self.epsilon_boltzmann_schedule, frames)

    def per_beta_at(self, frames: int) -> float:
        """Prioritized replay's importance-sampling exponent (straight lines, as Rainbow)."""

        return linear_schedule(self.per_beta_schedule, frames)

    def memory_at(self, frames: int) -> tuple[int, int]:
        """(rows drawn from, rows needed before learning) at this many decisions."""

        rows, start = staircase_schedule(
            tuple((step, (rows, start)) for step, rows, start in self.memory_schedule), frames
        )
        return int(rows), int(start)

    def exploration_at(self, frames: int) -> dict[str, float]:
        """What a car needs to explore the way the learner's schedule says."""

        return {
            "frames": int(frames),
            "epsilon": self.epsilon_at(frames),
            "epsilon_boltzmann": self.epsilon_boltzmann_at(frames),
            "tau_boltzmann": float(self.tau_boltzmann),
        }


def _tupled(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tupled(item) for item in value)
    return value


def _schedule_problems(
    name: str, schedule: Any, low: float, high: float | None, *, zero_allowed: bool = False
) -> list[str]:
    """A schedule is (step, value) pairs, the first at step 0, the steps rising, every value
    above ``low`` (at least ``low`` with ``zero_allowed``) and at most ``high``."""

    try:
        pairs = [(int(step), float(value)) for step, value in schedule]
        steps_whole = all(
            not isinstance(step, bool) and float(step) == int(step) for step, _value in schedule
        )
    except (TypeError, ValueError):
        return [f"{name} must be a list of [step, value] pairs"]
    if not pairs or not steps_whole or pairs[0][0] != 0:
        return [f"{name} must begin at step 0 and give whole steps"]
    if any(later[0] <= earlier[0] for earlier, later in itertools.pairwise(pairs)):
        return [f"{name}'s steps must rise"]
    if any(
        not math.isfinite(value)
        or (value < low if zero_allowed else value <= low)
        or (high is not None and value > high)
        for _step, value in pairs
    ):
        limit = f" and at most {high:g}" if high is not None else ""
        side = "at least" if zero_allowed else "above"
        return [f"{name}'s values must be {side} {low:g}{limit}"]
    return []


def _memory_problems(schedule: Any) -> list[str]:
    try:
        rows = [(int(step), int(size), int(start)) for step, size, start in schedule]
    except (TypeError, ValueError):
        return ["memory_schedule must be a list of [step, rows, rows before learning]"]
    if not rows or rows[0][0] != 0:
        return ["memory_schedule must begin at step 0"]
    if any(later[0] <= earlier[0] for earlier, later in itertools.pairwise(rows)):
        return ["memory_schedule's steps must rise"]
    if any(start < 1 or size < start for _step, size, start in rows):
        return ["in memory_schedule, rows before learning must be from 1 to the rows drawn from"]
    return []


def exponential_schedule(schedule: Sequence[tuple[int, float]], step: int) -> float:
    """The value at ``step``, moving between the set points by a constant factor per step
    (Linesight's ``from_exponential_schedule``); after the last point, its value."""

    points = sorted(schedule)
    for (begin_step, begin), (end_step, end) in itertools.pairwise(points):
        if step < end_step:
            if step <= begin_step:
                return float(begin)
            share = (step - begin_step) / (end_step - begin_step)
            if begin <= 0.0 or end <= 0.0:
                # A point at 0 (exploration turned off): no constant factor reaches it, so
                # between these two points the value moves on a straight line.
                return float(begin + (end - begin) * share)
            return float(begin * (end / begin) ** share)
    return float(points[-1][1])


def linear_schedule(schedule: Sequence[tuple[int, float]], step: int) -> float:
    """The value at ``step``, on straight lines between the set points."""

    points = sorted(schedule)
    return float(np.interp(step, [p[0] for p in points], [p[1] for p in points]))


def staircase_schedule(schedule: Sequence[tuple[int, Any]], step: int) -> Any:
    """The value of the last set point at or before ``step``."""

    chosen = schedule[0][1]
    for point, value in sorted(schedule, key=lambda item: item[0]):
        if point <= step:
            chosen = value
    return chosen


def load_settings_file(path: Path) -> IQNSettings:
    """A league's frozen settings (``SETTINGS_FILE``), or settings from a TOML file."""

    path = Path(path)
    if path.suffix.lower() == ".toml":
        return IQNSettings.from_toml(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IQNError(f"cannot read IQN settings {path}: {exc}") from exc
    return IQNSettings.from_json(raw)


def write_settings_file(path: Path, settings: IQNSettings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(settings.to_json(), indent=2, sort_keys=True), "utf-8")
    temporary.replace(path)


# The settings that make a saved Q-network what it is: its shape (the actions, the torso's
# layers, the cosine count of the quantile embedding, the head's hidden layer, the dueling
# head, noisy layers; ``IQNNetwork``, where load_state_dict refuses any change) and what its
# inputs and outputs mean (the order of the actions; the mini-race clock it reads, scaled by
# mini_race_steps, or always 0 without one). A learner goes on from a network saved under
# other settings (load_weights) only where all of these agree; the others (discount,
# learning rate, exploration, replay) may change between leagues.
NETWORK_SETTINGS = (
    "steering_levels",
    "both_pedals",
    "torso_sizes",
    "embedding_dim",
    "head_hidden",
    "dueling",
    "noisy_nets",
    "mini_race_steps",
)


def network_differences(saved: IQNSettings, wanted: IQNSettings) -> list[str]:
    """How ``wanted`` would build or read a network saved under ``saved`` otherwise, in
    words (``NETWORK_SETTINGS``); empty when a learner of ``wanted`` can go on from it."""

    def shown(value: Any) -> str:
        if isinstance(value, bool):
            return "on" if value else "off"
        if isinstance(value, tuple):
            return " x ".join(str(item) for item in value)
        return str(value)

    return [
        f"{name} {shown(getattr(saved, name))} there, {shown(getattr(wanted, name))} here"
        for name in NETWORK_SETTINGS
        if getattr(saved, name) != getattr(wanted, name)
    ]


def settings_in(saved: Any) -> IQNSettings | None:
    """The IQN settings a saved driver carries: a league's ``league-best.pt``, a car's
    ``champion-actor.pt`` or trainer state, or a learner's ``learner-state.pt``. ``None``
    for anything else (a QR-SAC driver)."""

    if not isinstance(saved, Mapping):
        return None
    for place in (saved, saved.get("learner"), saved.get("full")):
        if (
            isinstance(place, Mapping)
            and place.get("method") == METHOD_IQN
            and isinstance(place.get("iqn_settings"), Mapping)
        ):
            return IQNSettings.from_json(place["iqn_settings"])
    return None


def recipe_problems(config: Any, settings: IQNSettings) -> list[str]:
    """Why a league's QR-SAC recipe cannot carry IQN rows, if it cannot."""

    found = []
    if config.algorithm.n_step != settings.n_steps:
        found.append(
            f"the recipe builds {config.algorithm.n_step}-step rows but the IQN settings ask "
            f"for {settings.n_steps} (set algorithm.n_step = {settings.n_steps} in the recipe, "
            "or n_steps in the IQN settings)"
        )
    if config.policy_guard is not None:
        found.append("the recipe has a [policy_guard], which is for a QR-SAC driver only")
    if config.replay.action_semantics != "requested_command_v2":
        found.append("the recipe's replay does not hold the requested commands")
    return found


# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------

# Linesight's pedal choices, in its order: forward, nothing, brake, brake and accelerate.
PEDALS: tuple[tuple[float, float], ...] = ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0), (1.0, 1.0))


class ActionSet:
    """The discrete actions: every pedal choice with every steering level.

    Action ``pedal * steering_levels + steering`` is ``(steering value, gas, brake)``; the
    steering values run evenly from full left (-1) to full right (+1). Three levels are
    Linesight's left, straight and right.
    """

    def __init__(self, steering_levels: int = 3, both_pedals: bool = True) -> None:
        if steering_levels < 3 or steering_levels % 2 == 0:
            raise IQNError("steering_levels must be odd and at least 3")
        self.steering = np.linspace(-1.0, 1.0, steering_levels).astype(np.float32)
        self.steering[steering_levels // 2] = 0.0  # exactly straight
        self.pedals = PEDALS if both_pedals else PEDALS[:3]
        self.both_pedals = both_pedals
        self.commands = np.asarray(
            [(steer, gas, brake) for gas, brake in self.pedals for steer in self.steering],
            dtype=np.float32,
        )
        # (gas pressed) + 2 x (brake pressed) -> pedal choice; without the joint choice,
        # a row with both pressed is counted as braking (and as off the grid).
        self.pedal_of_code = np.asarray([1, 0, 2, 3 if both_pedals else 2], dtype=np.int64)

    @property
    def count(self) -> int:
        return len(self.commands)

    def command(self, index: int) -> tuple[float, float, float]:
        steer, gas, brake = (float(value) for value in self.commands[int(index)])
        return (steer, gas, brake)

    def index_of(self, commands: Any) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
        """The action of each (steering, gas, brake) row, and whether the row is exactly
        that action (a car driving IQN only sends exact ones)."""

        values = np.asarray(commands, dtype=np.float32).reshape(-1, 3)
        steer_index = np.abs(values[:, 0:1] - self.steering[None, :]).argmin(axis=1)
        gas, brake = values[:, 1] >= PEDAL_PRESSED, values[:, 2] >= PEDAL_PRESSED
        code = gas.astype(np.int64) + 2 * brake.astype(np.int64)
        index = self.pedal_of_code[code] * len(self.steering) + steer_index
        exact = (
            (np.abs(values[:, 0] - self.steering[steer_index]) < 1e-5)
            & (values[:, 1] == gas.astype(np.float32))
            & (values[:, 2] == brake.astype(np.float32))
            & (self.both_pedals | (code != 3))
        )
        return index.astype(np.int64), exact


# --------------------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------------------


def _torch() -> tuple[Any, Any]:
    import torch
    import torch.nn as nn

    return torch, nn


def _scaled_noise(values: Any) -> Any:
    """Fortunato et al.'s f(x) = sign(x) sqrt(|x|) for factorised noise."""

    return values.abs().sqrt().copysign(values)


@functools.cache
def noisy_linear_type() -> Any:
    """The NoisyLinear layer class (Fortunato et al. 2018, factorised Gaussian noise)."""

    torch, nn = _torch()
    functional = torch.nn.functional

    class NoisyLinear(nn.Module):  # type: ignore[misc, name-defined]
        """y = (mu_w + sigma_w * eps_w) x + mu_b + sigma_b * eps_b, with the factorised
        noise eps_w = f(eps_out) f(eps_in)^T and eps_b = f(eps_out) (one Gaussian draw per
        input and per output). The noise is drawn by ``reset_noise`` only; with ``noisy``
        False the layer is the plain layer of its mean weights.

        The noise vectors are buffers that are not saved: what is saved and sent to the
        cars is the means and the noise scales (``weight_mu``, ``weight_sigma``,
        ``bias_mu``, ``bias_sigma``). ``weight`` and ``bias`` are the means, so code that
        sets up a plain layer's weights sets up this layer's means the same way.
        """

        def __init__(self, in_features: int, out_features: int, sigma0: float) -> None:
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            bound = 1.0 / math.sqrt(in_features)
            # Fortunato's start for the factorised layer: means uniform in +-1/sqrt(p), noise
            # scales sigma0/sqrt(p) (p: the inputs). The IQN network then gives the means
            # Linesight's start, as for its plain layers.
            self.weight_mu = nn.Parameter(
                torch.empty(out_features, in_features).uniform_(-bound, bound)
            )
            self.weight_sigma = nn.Parameter(
                torch.full((out_features, in_features), sigma0 * bound)
            )
            self.bias_mu = nn.Parameter(torch.empty(out_features).uniform_(-bound, bound))
            self.bias_sigma = nn.Parameter(torch.full((out_features,), sigma0 * bound))
            self.register_buffer("noise_in", torch.zeros(in_features), persistent=False)
            self.register_buffer("noise_out", torch.zeros(out_features), persistent=False)
            self.noisy = True

        @property
        def weight(self) -> Any:
            return self.weight_mu

        @property
        def bias(self) -> Any:
            return self.bias_mu

        def reset_noise(self, generator: Any = None) -> None:
            with torch.no_grad():
                for buffer in (self.noise_in, self.noise_out):
                    drawn = torch.randn(
                        buffer.shape, generator=generator, device=buffer.device, dtype=buffer.dtype
                    )
                    buffer.copy_(_scaled_noise(drawn))

        def forward(self, inputs: Any) -> Any:
            if not self.noisy:
                return functional.linear(inputs, self.weight_mu, self.bias_mu)
            # The noisy weights in full (cheaper than a second product with the inputs for
            # the few hundred rows a car or a batch passes through the head at once).
            noise = torch.outer(self.noise_out, self.noise_in)
            weight = torch.addcmul(self.weight_mu, self.weight_sigma, noise)
            bias = torch.addcmul(self.bias_mu, self.bias_sigma, self.noise_out)
            return functional.linear(inputs, weight, bias)

        def extra_repr(self) -> str:
            return f"in_features={self.in_features}, out_features={self.out_features}"

    return NoisyLinear


@functools.cache
def network_type() -> Any:
    """The Q-network class (built on first use, so importing this module needs no torch)."""

    torch, nn = _torch()

    class IQNNetwork(nn.Module):  # type: ignore[misc, name-defined]
        """Q(observation, mini-race clock, quantile fraction) for every action.

        ``forward`` returns (q, taus) with q of shape (n * batch, actions) and taus of
        shape (n * batch, 1), quantile-major: row ``k * batch + b`` is sample ``k`` of
        observation ``b`` (Linesight's layout).
        """

        def __init__(self, observation_dim: int, settings: IQNSettings) -> None:
            super().__init__()
            actions = ActionSet(settings.steering_levels, settings.both_pedals)
            self.observation_dim = observation_dim
            self.n_actions = actions.count
            self.quantiles_act = settings.quantiles_act
            self.mini_race_steps = settings.mini_race_steps
            self.dueling = settings.dueling
            layers: list[Any] = []
            width = observation_dim + 1  # the mini-race clock comes first
            for size in settings.torso_sizes:
                layers += [nn.Linear(width, size), nn.LeakyReLU(LEAKY_SLOPE)]
                width = size
            self.torso = nn.Sequential(*layers)
            self.quantile_embedding = nn.Sequential(
                nn.Linear(settings.embedding_dim, width), nn.LeakyReLU(LEAKY_SLOPE)
            )
            # Rainbow's noisy nets: the head's layers are noisy ones (the torso is not).
            self.noisy_nets = settings.noisy_nets
            noisy = noisy_linear_type() if settings.noisy_nets else None

            def head_layer(inputs: int, outputs: int) -> Any:
                if noisy is None:
                    return nn.Linear(inputs, outputs)
                return noisy(inputs, outputs, settings.noisy_sigma0)

            def head(outputs: int) -> Any:
                return nn.Sequential(
                    head_layer(width, settings.head_hidden),
                    nn.LeakyReLU(LEAKY_SLOPE),
                    head_layer(settings.head_hidden, outputs),
                )

            if self.dueling:
                self.advantage = head(self.n_actions)
                self.value = head(1)
                heads = [self.advantage, self.value]
            else:
                self.q_head = head(self.n_actions)
                heads = [self.q_head]
            # Not saved: rebuilt from the settings.
            frequencies = torch.arange(1, settings.embedding_dim + 1, dtype=torch.float32)
            self.register_buffer("frequencies", frequencies * math.pi, persistent=False)
            self.register_buffer("commands", torch.as_tensor(actions.commands), persistent=False)
            # Linesight's start: orthogonal weights, zero biases; the embedding's layer gets
            # twice the variance (a cosine has variance 1/2), the last layers gain 1.
            gain = nn.init.calculate_gain("leaky_relu", LEAKY_SLOPE)
            hidden = [layer for layer in self.torso if isinstance(layer, nn.Linear)]
            hidden += [module[0] for module in heads]
            for layer in hidden:
                nn.init.orthogonal_(layer.weight, gain)
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(self.quantile_embedding[0].weight, math.sqrt(2.0) * gain)
            nn.init.zeros_(self.quantile_embedding[0].bias)
            for module in heads:
                nn.init.orthogonal_(module[-1].weight, 1.0)
                nn.init.zeros_(module[-1].bias)
            # The noisy layers, found once (a car draws new noise at every decision).
            self._noisy_layers: tuple[Any, ...] = (
                () if noisy is None else tuple(m for m in self.modules() if isinstance(m, noisy))
            )
            if self.noisy_nets:
                self.reset_noise()  # a first draw, so the layers never drive on zero noise

        # ------------------------------------------------------------------------------
        # Noisy nets (settings.noisy_nets); without them these do nothing

        def noisy_layers(self) -> list[Any]:
            return list(self._noisy_layers)

        def reset_noise(self, generator: Any = None) -> None:
            """Draw new noise for every noisy layer (one draw per learning batch, and per
            decision of a training race): one Gaussian draw for all of them at once, which
            costs a car far less than a draw per layer and vector."""

            layers = self._noisy_layers
            if not layers:
                return
            sizes = [size for layer in layers for size in (layer.in_features, layer.out_features)]
            like = layers[0].noise_in
            with torch.no_grad():
                drawn = torch.randn(
                    sum(sizes), generator=generator, device=like.device, dtype=like.dtype
                )
                pieces = _scaled_noise(drawn).split(sizes)
                for index, layer in enumerate(layers):
                    # Straight into the layers' (unsaved) buffers: a car does this at every
                    # decision, and Module.__setattr__ is slow by comparison.
                    layer._buffers["noise_in"] = pieces[2 * index]
                    layer._buffers["noise_out"] = pieces[2 * index + 1]

        @contextlib.contextmanager
        def mean_weights(self) -> Any:
            """Within this, the noisy layers use their mean weights (test laps, timing)."""

            layers = self.noisy_layers()
            before = [layer.noisy for layer in layers]
            for layer in layers:
                layer.noisy = False
            try:
                yield self
            finally:
                for layer, was in zip(layers, before, strict=True):
                    layer.noisy = was

        def random_taus(self, batch: int, count: int, generator: Any = None, *, like: Any) -> Any:
            """Linesight's draw: one fraction in each of the lower ``count / 2`` equal bins,
            mirrored about 0.5 for the upper half."""

            half = count // 2
            bins = torch.arange(half, device=like.device, dtype=like.dtype)
            bins = bins.repeat_interleave(batch).unsqueeze(1)
            jitter = torch.rand(
                (half * batch, 1), generator=generator, device=like.device, dtype=like.dtype
            )
            taus = (bins + jitter) / count
            return torch.cat((taus, 1.0 - taus), dim=0)

        @staticmethod
        def fixed_taus(batch: int, count: int, *, like: Any) -> Any:
            """The middles of ``count`` equal bins: the same every time, for driving that
            repeats exactly (test laps)."""

            middles = (torch.arange(count, device=like.device, dtype=like.dtype) + 0.5) / count
            return middles.repeat_interleave(batch).unsqueeze(1)

        def forward(
            self,
            observations: Any,
            clock: Any,
            count: int,
            taus: Any = None,
            generator: Any = None,
        ) -> tuple[Any, Any]:
            batch = observations.shape[0]
            if self.mini_race_steps > 0:
                half = self.mini_race_steps / 2.0
                clock_feature = (clock.to(observations.dtype).reshape(batch, 1) - half) / half
            else:  # no mini race: the clock input is always 0
                clock_feature = observations.new_zeros((batch, 1))
            features = self.torso(torch.cat((clock_feature, observations), dim=1))
            if taus is None:
                taus = self.random_taus(batch, count, generator, like=observations)
            embedded = self.quantile_embedding(torch.cos(taus * self.frequencies))
            mixed = features.repeat(count, 1) * embedded
            if self.dueling:
                advantage = self.advantage(mixed)
                q = self.value(mixed) + advantage - advantage.mean(dim=1, keepdim=True)
            else:
                q = self.q_head(mixed)
            return q, taus

        def mean_q(
            self, observations: Any, *, fixed: bool, generator: Any = None, count: int = 0
        ) -> Any:
            """Each action's value at the start of a mini race, the mean over ``count``
            quantile samples (the acting count by default): shape (batch, actions). With
            ``fixed`` (test laps) the fractions are fixed and noisy layers use their mean
            weights, so the values repeat exactly."""

            count = count or self.quantiles_act
            batch = observations.shape[0]
            clock = observations.new_zeros(batch)
            taus = self.fixed_taus(batch, count, like=observations) if fixed else None
            if fixed and self.noisy_nets:
                with self.mean_weights():
                    q, _taus = self.forward(observations, clock, count, taus, generator)
            else:
                q, _taus = self.forward(observations, clock, count, taus, generator)
            return q.view(count, batch, self.n_actions).mean(dim=0)

        def sample(
            self, observations: Any, deterministic: bool = True, generator: Any = None
        ) -> tuple[Any, None]:
            """The greedy action's command for each observation (fixed quantile fractions
            when ``deterministic``), in the shape a QR-SAC actor's ``sample`` gives."""

            values = self.mean_q(observations, fixed=deterministic, generator=generator)
            return self.commands[values.argmax(dim=1)], None

    return IQNNetwork


def quantile_huber_loss(targets: Any, outputs: Any, output_taus: Any, kappa: float) -> Any:
    """Linesight's IQN loss for each row.

    ``targets`` (batch, n'), ``outputs`` and ``output_taus`` (batch, n). The Huber loss is
    divided by kappa (so it is the plain quantile loss for errors beyond kappa), weighted by
    ``tau`` or ``1 - tau``, summed over the outputs and averaged over the targets.
    """

    torch, _nn = _torch()
    error = targets.unsqueeze(2) - outputs.unsqueeze(1)  # (batch, n', n)
    size = error.abs()
    huber = torch.where(size < kappa, (0.5 / kappa) * error.square(), size - 0.5 * kappa)
    taus = output_taus.unsqueeze(1).expand_as(error)
    weight = torch.where(error < 0, 1.0 - taus, taus)
    return (weight * huber).sum(dim=2).mean(dim=1)


# --------------------------------------------------------------------------------------
# The learner
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IQNMetrics:
    """Averages over the last few updates (``METRICS_EVERY``)."""

    critic_loss: float
    q_mean: float
    target_q_mean: float
    gradient_norm: float
    learning_rate: float
    gamma: float
    epsilon: float
    epsilon_boltzmann: float
    mini_race_cut_share: float  # rows ended by the mini race's end
    off_grid_share: float  # rows whose command is not exactly one of the actions
    memory_rows: int
    samples_per_row: float
    frames: int
    # Read by the shared learner as for QR-SAC; an IQN update never undoes itself.
    actor_update_rolled_back: bool = False
    # Where the schedules are (IQNLearner.schedule_frames); the rows driven by default.
    schedule_frames: int = 0
    # Rainbow's options: prioritized replay's beta now (0 without it), and the noisy
    # layers' mean noise scale |sigma| (0 without noisy nets; it falls if they learn to be
    # less random).
    priority_beta: float = 0.0
    noisy_sigma: float = 0.0


def _metric_fields() -> tuple[str, ...]:
    return ("critic_loss", "q_mean", "target_q_mean", "gradient_norm", "cut", "off_grid")


class IQNLearner:
    """IQN's online and target networks, how they learn, and how a car acts with them."""

    method = METHOD_IQN

    def __init__(
        self,
        observation_dim: int,
        settings: IQNSettings,
        *,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if observation_dim <= 0:
            raise IQNError("an IQN driver needs at least one input")
        torch, _nn = _torch()
        self.torch = torch
        self.settings = settings
        self.fingerprint = settings.fingerprint()
        self.actions = ActionSet(settings.steering_levels, settings.both_pedals)
        self.observation_dim = observation_dim
        self.action_dim = 3
        self.seed = seed
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"requested {device}, but torch.cuda.is_available() is false")
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            network = network_type()(observation_dim, settings)
        # The driver is the Q-network's greedy choice, so "actor" and "critic" are the same
        # network: what the league sends to the cars as the driver is the online network.
        self.actor = network.to(self.device)
        self.critic = self.actor
        self.target_critic = copy.deepcopy(self.actor)
        for parameter in self.target_critic.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.RAdam(
            self.actor.parameters(),
            lr=settings.learning_rate_at(0),
            betas=tuple(settings.adam_betas),
            eps=settings.adam_epsilon,
        )
        # What the league shows as the "temperature" of a QR-SAC driver: here the log of the
        # chance of a random action (epsilon), the nearest thing IQN has.
        self.log_alpha = torch.tensor(0.0, device=self.device)
        self.target_entropy = 0.0  # read by the shared learner; IQN has no entropy target
        self.updates = 0
        self.frames = 0  # decisions driven by the league (rows received); drives the schedules
        self.samples_used = 0
        self.next_target_update = settings.target_every_samples
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed + 1)
        self.typical_self_loss = torch.tensor(0.01, device=self.device)
        self.typical_clamped_self_loss = torch.tensor(0.01, device=self.device)
        self._sums = torch.zeros(len(_metric_fields()), device=self.device)
        self._summed = 0
        # The action table on the learner's device, copied there once: a copy from RAM to
        # the graphics card in every update would make the processor wait for the card.
        self._steering = torch.as_tensor(self.actions.steering, device=self.device)
        self._pedal_lookup = torch.as_tensor(self.actions.pedal_of_code, device=self.device)
        self.last_metrics: IQNMetrics | None = None
        # Prioritized replay: each row's loss in the last update, averaged over the quantile
        # samples, before any weighting (the row's new priority; on the learner's device).
        self.last_row_losses: Any | None = None
        # The car's side: how it explores (set from the learner's schedule) and its own
        # random streams, so cars with other seeds explore differently.
        self.rng = np.random.default_rng(seed + 2)
        self.act_generator = torch.Generator()
        self.act_generator.manual_seed(seed + 3)
        self.exploration = settings.exploration_at(0)
        self.last_greedy = True
        self._set_log_alpha()

    # ----------------------------------------------------------------------------------
    # Interface the league uses for a QR-SAC learner

    @property
    def alpha(self) -> Any:
        return self.log_alpha.exp()

    @property
    def epsilon(self) -> float:
        return float(self.exploration["epsilon"])

    def actor_state_cpu(self) -> dict[str, Any]:
        return {key: value.detach().cpu().clone() for key, value in self.actor.state_dict().items()}

    def configure_reference_policy(self, *_args: Any, **_kwargs: Any) -> None:
        raise IQNError("the policy guard is for a QR-SAC driver; an IQN driver has none")

    def critic_only_update(self, _batch: Any) -> Any:
        raise IQNError(
            "an IQN learner has no separate critic to warm up (critic warm-up is QR-SAC only)"
        )

    def _set_log_alpha(self) -> None:
        with self.torch.no_grad():
            self.log_alpha.fill_(math.log(max(self.epsilon, 1e-6)))

    # ----------------------------------------------------------------------------------
    # The car's side

    def set_exploration(self, values: Mapping[str, Any]) -> None:
        """Take the exploration the learner's schedule gives now (sent with the driver)."""

        current = dict(self.exploration)
        for name in ("epsilon", "epsilon_boltzmann", "tau_boltzmann"):
            value = values.get(name)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
            ):
                current[name] = float(value)
        frames = values.get("frames")
        if isinstance(frames, int) and not isinstance(frames, bool) and frames >= 0:
            current["frames"] = frames
            self.frames = frames
        self.exploration = current
        self._set_log_alpha()

    def act(self, observation: NDArray[np.floating[Any]], *, deterministic: bool = False) -> Any:
        """One decision: the greedy action, or in a training race (``deterministic`` False)
        Linesight's exploration. ``last_greedy`` says whether the greedy action was taken."""

        torch = self.torch
        values = np.asarray(observation, dtype=np.float32)
        if values.shape != (self.observation_dim,):
            raise IQNError("IQN observation dimension mismatch")
        generator = self.act_generator if self.device.type == "cpu" else None
        if self.settings.noisy_nets and not deterministic:
            # Noisy nets: new noise for every decision of a training race (a test lap
            # drives the mean weights, in ``mean_q``).
            self.actor.reset_noise(generator)
        with torch.inference_mode():
            tensor = torch.as_tensor(values, device=self.device).unsqueeze(0)
            q = self.actor.mean_q(tensor, fixed=deterministic, generator=generator)
            q_values = q[0].cpu().numpy().astype(np.float64)
        greedy = int(np.argmax(q_values))
        chosen = greedy
        if not deterministic:
            draw = self.rng.random()
            epsilon = float(self.exploration["epsilon"])
            boltzmann = float(self.exploration["epsilon_boltzmann"])
            if draw < epsilon:
                chosen = int(np.argmax(self.rng.standard_normal(len(q_values))))
            elif draw < epsilon + boltzmann:
                noise = self.rng.standard_normal(len(q_values))
                chosen = int(np.argmax(q_values + self.exploration["tau_boltzmann"] * noise))
        self.last_greedy = chosen == greedy
        return self.actions.commands[chosen].copy()

    # ----------------------------------------------------------------------------------
    # The learner's side

    def memory_now(self) -> tuple[int, int]:
        return self.settings.memory_at(self.frames)

    def schedule_frames(self) -> int:
        """Where the schedules (learning rate, gamma, exploration) are: the rows driven, or
        with ``schedule_clock = "learning"`` the rows Linesight would have driven for the
        learning done so far (IQNSettings.schedule_clock)."""

        s = self.settings
        if s.schedule_clock == "rows" or s.samples_per_row <= 0:
            return self.frames
        _memory, start = self.memory_now()
        if self.frames <= start:
            return self.frames
        return min(self.frames, start + int(self.samples_used / s.samples_per_row))

    def note_rows(self, count: int) -> None:
        """Rows the league drove since the last call: they move the schedules. (With the
        learning clock the exploration moves with the updates too; it is taken again here,
        at every delivery of rows, which is often enough for what goes out to the cars.)"""

        if count > 0:
            self.frames += int(count)
        if count > 0 or self.settings.schedule_clock == "learning":
            self.exploration = self.settings.exploration_at(self.schedule_frames())
            self._set_log_alpha()

    def may_update(self, replay_rows: int) -> bool:
        """Whether one more update is due: enough rows to start (the memory schedule's
        own start), and within Linesight's budget of samples per row driven."""

        _memory, start = self.memory_now()
        if replay_rows < start:
            return False
        ratio = self.settings.samples_per_row
        if ratio <= 0:
            return True
        return self.samples_used <= ratio * (self.frames - start)

    def samples_per_row_now(self) -> float:
        _memory, start = self.memory_now()
        return self.samples_used / max(1, self.frames - start)

    def _tensor(self, values: Any, dtype: Any) -> Any:
        torch = self.torch
        if torch.is_tensor(values):
            return values.to(device=self.device, dtype=dtype)
        return torch.as_tensor(np.asarray(values), device=self.device).to(dtype)

    def action_indices(self, actions: Any) -> tuple[Any, Any]:
        """The action index of each replay row and whether its command is exactly it."""

        steering, lookup = self._steering, self._pedal_lookup
        steer = actions[:, 0:1]
        steer_index = (steer - steering.view(1, -1)).abs().argmin(dim=1)
        gas = actions[:, 1] >= PEDAL_PRESSED
        brake = actions[:, 2] >= PEDAL_PRESSED
        code = gas.long() + 2 * brake.long()
        index = lookup[code] * len(self.actions.steering) + steer_index
        exact = (
            ((steer[:, 0] - steering[steer_index]).abs() < 1e-5)
            & (actions[:, 1] == gas.to(actions.dtype))
            & (actions[:, 2] == brake.to(actions.dtype))
        )
        if not self.actions.both_pedals:
            exact = exact & (code != 3)
        return index, exact

    def mini_race_clock(self, batch: int) -> Any:
        """Linesight's draw of where in its mini race each row is: |uniform| folded so the
        rows near the start of a mini race (with a long horizon) are drawn more often."""

        torch, s = self.torch, self.settings
        if s.mini_race_steps == 0:  # no mini race: every row is at its start
            return torch.zeros(batch, dtype=torch.long, device=self.device)
        low = -s.oversample_long_term_steps + s.oversample_maximum_term_steps
        high = s.mini_race_steps + s.oversample_maximum_term_steps
        drawn = torch.randint(low, high, (batch,), generator=self.generator, device=self.device)
        return (drawn.abs() - s.oversample_maximum_term_steps).clamp(min=0)

    def discounts(
        self, clock: Any, steps: Any, terminated: Any, gamma: float
    ) -> tuple[Any, Any, Any]:
        """For rows at these mini-race clocks: the next state's clock, whether the row's
        steps reach the mini race's end, and the factor on the next state's value (0 where
        the race or the mini race ended, else gamma to the row's number of steps)."""

        torch = self.torch
        if self.settings.mini_race_steps == 0:  # no mini race: the clock stays at 0
            next_clock = clock
            cut = torch.zeros_like(terminated)
        else:
            next_clock = clock + steps
            cut = next_clock >= self.settings.mini_race_steps
        ends = terminated | cut
        factor = torch.full(steps.shape, float(gamma), device=steps.device) ** steps.float()
        return next_clock, cut, torch.where(ends, torch.zeros_like(factor), factor)

    def targets(
        self, next_observations: Any, next_clock: Any, rewards: Any, discount: Any
    ) -> tuple[Any, Any]:
        """The IQN targets ``reward + discount x Z(next state)``, one per quantile sample of
        the target network: shape (batch, quantiles_learn), and those samples' fractions in
        the same shape. ``discount`` is 0 where nothing follows (the race or the mini race
        ended), else gamma to the row's number of steps."""

        torch, s = self.torch, self.settings
        count, n_actions = s.quantiles_learn, self.actions.count
        size = next_observations.shape[0]
        with torch.no_grad():
            target_q, target_taus = self.target_critic(
                next_observations, next_clock, count, generator=self.generator
            )
            target_q = target_q.view(count, size, n_actions)
            if s.target_action == "per_quantile_max":
                # Linesight without double DQN: each quantile sample takes its own best action.
                next_values = target_q.max(dim=2).values
            else:
                if s.target_action == "double":
                    chooser, _taus = self.actor(
                        next_observations, next_clock, count, generator=self.generator
                    )
                    chooser = chooser.view(count, size, n_actions)
                else:
                    chooser = target_q
                best = chooser.mean(dim=0).argmax(dim=1)
                next_values = target_q.gather(
                    2, best.view(1, size, 1).expand(count, size, 1)
                ).squeeze(2)
            values = rewards.view(1, size) + discount.view(1, size) * next_values
        return values.t(), target_taus.view(count, size).t()

    def update(self, batch: Any, *, weights: Any = None) -> IQNMetrics:
        """One update on a replay batch (rows of up to n decisions, as the cars made them).

        ``weights`` (prioritized replay's importance-sampling weights, one per row) scale
        each row's loss. With prioritized replay on, ``last_row_losses`` holds each row's
        new priority before epsilon afterwards."""

        torch, s = self.torch, self.settings
        observations = self._tensor(batch.observations, torch.float32)
        next_observations = self._tensor(batch.next_observations, torch.float32)
        actions = self._tensor(batch.actions, torch.float32)
        rewards = self._tensor(batch.rewards, torch.float32)
        terminated = self._tensor(batch.terminated, torch.float32) > 0.5
        size = observations.shape[0]
        if batch.n_steps is None:
            steps = torch.ones(size, dtype=torch.long, device=self.device)
        else:
            steps = self._tensor(batch.n_steps, torch.long)
        index, exact = self.action_indices(actions)
        count, n_actions = s.quantiles_learn, self.actions.count

        # The mini race: each row is placed at a random moment of a race of
        # ``mini_race_steps`` decisions (the clock is an input of the network). A row whose
        # n steps reach the mini race's end is its last, and nothing after is counted.
        # Linesight shortens such a row's reward to the steps that fit; these rows hold only
        # their whole n-step sum, so it is kept whole (at most n - 1 decisions' pay too
        # much, on rows within n decisions of the end of a mini race).
        clock = self.mini_race_clock(size)
        schedule_at = self.schedule_frames()
        gamma = s.gamma_at(schedule_at)
        next_clock, cut, discount = self.discounts(clock, steps, terminated, gamma)

        self.actor.train()
        if s.noisy_nets:
            # New noise for this batch: the online network's (used for the rows' values and,
            # with double DQN, to choose the next action) and the target network's apart.
            self.actor.reset_noise(self.generator)
            self.target_critic.reset_noise(self.generator)
        targets, target_taus = self.targets(next_observations, next_clock, rewards, discount)
        q, taus = self.actor(observations, clock, count, generator=self.generator)
        chosen = (
            q.view(count, size, n_actions)
            .gather(2, index.view(1, size, 1).expand(count, size, 1))
            .squeeze(2)
            .t()
        )
        loss = quantile_huber_loss(targets, chosen, taus.view(count, size).t(), s.kappa)
        if s.prioritized_replay:
            # Rainbow-IQN's priority: the row's quantile Huber loss averaged over the quantile
            # samples (the loss sums over the online samples and averages over the targets).
            self.last_row_losses = loss.detach() / count
        if s.loss_by_target_spread:
            # Linesight: a row whose target is widely spread would dominate the batch, so each
            # row's loss is divided by its target's own spread (kept from falling below a
            # quarter of the usual spread) and multiplied by the usual clamped spread.
            with torch.no_grad():
                spread = quantile_huber_loss(targets, targets, target_taus, s.kappa).sqrt()
                self.typical_self_loss = 0.99 * self.typical_self_loss + 0.01 * spread.mean()
                clamped = spread.clamp(min=self.typical_self_loss / s.target_spread_clamp_ratio)
                self.typical_clamped_self_loss = (
                    0.99 * self.typical_clamped_self_loss + 0.01 * clamped.mean()
                )
                scale = self.typical_clamped_self_loss / clamped
            loss = loss * scale
        if weights is not None:
            # Prioritized replay: undo the bias of drawing some rows more often.
            loss = loss * self._tensor(weights, torch.float32)
        total = loss.sum()  # Linesight sums over the batch

        learning_rate = s.learning_rate_at(schedule_at)
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        parameters = [parameter for parameter in self.actor.parameters()]
        norm = torch.nn.utils.clip_grad_norm_(parameters, s.clip_grad_norm)
        torch.nn.utils.clip_grad_value_(parameters, s.clip_grad_value)
        self.optimizer.step()
        decayed = parameters
        if s.noisy_nets:
            # Linesight's weight decay is for weights; noisy layers' noise scales are left
            # out of it, so the noise shrinks only as far as learning shrinks it.
            decayed = [
                parameter
                for name, parameter in self.actor.named_parameters()
                if not name.endswith("_sigma")
            ]
        with torch.no_grad():
            decay = 1.0 - learning_rate * s.weight_decay_lr_ratio
            if decay != 1.0:
                torch._foreach_mul_(decayed, decay)
        self.updates += 1
        self.samples_used += size
        if self.samples_used >= self.next_target_update:
            # One update can cross more than one target interval (a batch larger than
            # target_every_samples): each crossed interval counts. k soft steps toward the
            # same weights are one step of 1 - (1 - tau)^k, so the target moves at the
            # rate the settings ask for, whatever the batch.
            crossed = 1 + (self.samples_used - self.next_target_update) // s.target_every_samples
            self.next_target_update += crossed * s.target_every_samples
            self.soft_update_target(steps=crossed)

        with torch.no_grad():
            self._sums += torch.stack(
                (
                    loss.detach().mean(),
                    chosen.detach().mean(),
                    targets.mean(),
                    norm.detach().to(torch.float32),
                    cut.to(torch.float32).mean(),
                    (~exact).to(torch.float32).mean(),
                )
            )
        self._summed += 1
        if self.last_metrics is None or self._summed >= METRICS_EVERY:
            self.last_metrics = self._read_metrics(learning_rate, gamma)
        return self.last_metrics

    def soft_update_target(self, steps: int = 1) -> None:
        """Move the target network ``steps`` soft steps toward the online one (in one go:
        the online weights do not change in between)."""

        torch = self.torch
        tau = 1.0 - (1.0 - self.settings.target_soft_tau) ** max(1, int(steps))
        with torch.no_grad():
            targets = list(self.target_critic.parameters())
            torch._foreach_lerp_(targets, list(self.actor.parameters()), tau)

    def _read_metrics(self, learning_rate: float, gamma: float) -> IQNMetrics:
        """Average the summed numbers (one wait for the graphics card) and start again."""

        torch, s = self.torch, self.settings
        sums = self._sums / max(1, self._summed)
        layers = self.actor.noisy_layers() if s.noisy_nets else []
        if layers:  # the noise scales' mean, read in the same wait
            with torch.no_grad():
                scales = [
                    torch.cat((layer.weight_sigma.abs().flatten(), layer.bias_sigma.abs()))
                    for layer in layers
                ]
                sums = torch.cat((sums, torch.cat(scales).mean().view(1)))
        means = sums.tolist()
        self._sums.zero_()
        self._summed = 0
        loss, q_mean, target_mean, norm, cut, off_grid = means[:6]
        noisy_sigma = means[6] if layers else 0.0
        if not math.isfinite(loss) or not math.isfinite(q_mean):
            raise FloatingPointError("the IQN loss or Q-values are no longer finite numbers")
        memory, _start = self.memory_now()
        return IQNMetrics(
            critic_loss=loss,
            q_mean=q_mean,
            target_q_mean=target_mean,
            gradient_norm=norm,
            learning_rate=learning_rate,
            gamma=gamma,
            epsilon=self.epsilon,
            epsilon_boltzmann=float(self.exploration["epsilon_boltzmann"]),
            mini_race_cut_share=cut,
            off_grid_share=off_grid,
            memory_rows=memory,
            samples_per_row=self.samples_per_row_now(),
            frames=self.frames,
            schedule_frames=self.schedule_frames(),
            priority_beta=s.per_beta_at(self.schedule_frames()) if s.prioritized_replay else 0.0,
            noisy_sigma=noisy_sigma,
        )

    # ----------------------------------------------------------------------------------
    # Saving and loading

    def state_dict(self) -> dict[str, Any]:
        online = self.actor.state_dict()
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "method": METHOD_IQN,
            "iqn_settings": self.settings.to_json(),
            "settings_fingerprint": self.fingerprint,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "seed": self.seed,
            "updates": self.updates,
            "frames": self.frames,
            "samples_used": self.samples_used,
            "next_target_update": self.next_target_update,
            "actor": online,
            "critic": online,  # the same network (see __init__)
            "target_critic": self.target_critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "exploration": dict(self.exploration),
            "typical_self_loss": float(self.typical_self_loss),
            "typical_clamped_self_loss": float(self.typical_clamped_self_loss),
            "generator_state": self.generator.get_state(),
        }

    def _check(self, state: Mapping[str, Any]) -> None:
        if state.get("method") != METHOD_IQN:
            raise IQNError(
                "this saved driver is not an IQN one (it is a QR-SAC driver); an IQN league "
                "cannot continue from it"
            )
        if int(state.get("observation_dim", -1)) != self.observation_dim:
            raise IQNError("the saved IQN driver has another number of inputs")
        actor = state.get("actor")
        if isinstance(actor, Mapping):
            # The network's shape tells: noisy layers save means and noise scales.
            saved_noisy = any(str(key).endswith(".weight_mu") for key in actor)
            if saved_noisy != self.settings.noisy_nets:
                made, wanted = ("on", "off") if saved_noisy else ("off", "on")
                raise IQNError(
                    f"the saved IQN driver was made with noisy nets {made} and these IQN "
                    f"settings have them {wanted}: the networks differ in shape, so a league "
                    "cannot switch noisy nets on or off (start a new league for that, or set "
                    f"noisy_nets = {'true' if saved_noisy else 'false'} as the driver was made)"
                )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Everything back, for the same settings: networks, optimiser, counters."""

        self._check(state)
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise IQNError("unknown IQN state format")
        if state.get("settings_fingerprint") != self.fingerprint:
            raise IQNError("the saved IQN learner was made with other IQN settings")
        self.actor.load_state_dict(state["actor"], strict=True)
        self.target_critic.load_state_dict(state["target_critic"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])
        self.frames = int(state["frames"])
        self.samples_used = int(state["samples_used"])
        self.next_target_update = int(state["next_target_update"])
        exploration = state.get("exploration")
        self.exploration = (
            dict(exploration)
            if isinstance(exploration, Mapping)
            else self.settings.exploration_at(self.frames)
        )
        torch = self.torch
        self.typical_self_loss = torch.tensor(
            float(state.get("typical_self_loss", 0.01)), device=self.device
        )
        self.typical_clamped_self_loss = torch.tensor(
            float(state.get("typical_clamped_self_loss", 0.01)), device=self.device
        )
        generator_state = state.get("generator_state")
        if generator_state is not None:
            # Saved on another kind of device, it does not fit: this one's stream goes on.
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                self.generator.set_state(generator_state)
        self._set_log_alpha()

    def load_weights(self, state: Mapping[str, Any]) -> None:
        """Start from a saved driver's network, with a fresh optimiser.

        A learner's own save (it counts ``rows``) brings its target network; a champion
        from a car does not hold a trained one (cars do not learn), so the target network
        starts as a copy of the driver. The decision count comes along where it is known,
        so the schedules (exploration, learning rate) go on from where they were.
        """

        self._check(state)
        self.actor.load_state_dict(state["actor"], strict=True)
        if "rows" in state and isinstance(state.get("target_critic"), Mapping):
            self.target_critic.load_state_dict(state["target_critic"], strict=True)
        else:
            self.target_critic.load_state_dict(self.actor.state_dict(), strict=True)
        frames = state.get("frames")
        if isinstance(frames, int) and not isinstance(frames, bool) and frames >= 0:
            self.frames = frames
        if "rows" in state:
            for name in ("samples_used", "next_target_update"):
                value = state.get(name)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    setattr(self, name, value)
        else:
            # A car has learned from nothing: count the learning as caught up with the
            # decisions driven, so the budget allows updates for new rows only.
            _memory, start = self.memory_now()
            self.samples_used = int(self.settings.samples_per_row * max(0, self.frames - start))
            self.next_target_update = self.samples_used + self.settings.target_every_samples
        if isinstance(frames, int) and not isinstance(frames, bool) and frames >= 0:
            self.exploration = self.settings.exploration_at(self.schedule_frames())
        self._set_log_alpha()

    def carry_optimizer(self, full: Mapping[str, Any]) -> bool:
        """Keep a saved optimiser's running averages after a settings change, when they fit;
        the learning rate is this settings' own. Returns whether they were kept."""

        saved = full.get("optimizer")
        if full.get("method") != METHOD_IQN or not isinstance(saved, Mapping):
            return False
        before = copy.deepcopy(self.optimizer.state_dict())
        try:
            self.optimizer.load_state_dict(dict(saved))
        except (ValueError, RuntimeError, KeyError, TypeError):
            self.optimizer.load_state_dict(before)
            return False
        rate = self.settings.learning_rate_at(self.schedule_frames())
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        return True

    def weights(self) -> dict[str, Any]:
        """What the shared learner adds to its saved weights for an IQN driver."""

        return {
            "method": METHOD_IQN,
            "iqn_settings": self.settings.to_json(),
            "frames": self.frames,
            "samples_used": self.samples_used,
            "next_target_update": self.next_target_update,
        }
