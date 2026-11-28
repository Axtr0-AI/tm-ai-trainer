"""Two more ways a GPU league's learner can learn: CrossQ and REDQ. Both are EXPERIMENTAL:
neither has been run on a map in this trainer yet.

A GPU league learns in one shared learner for all of its cars (``shared_learner.py``). It
learns by QR-SAC (the recipe's own method, the tested one) unless the league was made with
another method (``forever_league.SharedLearnerSpec.method``):

* ``"iqn"``: IQN set up the way Linesight uses it, a Q-network over key presses (``iqn.py``);
* ``"crossq"``: CrossQ (Bhatt et al., 2024), ``crossq_league.py``;
* ``"redq"``: REDQ (Chen et al., 2021), ``redq.py``.

CrossQ and REDQ are actor-critics like QR-SAC and keep its driver exactly: SACLearner's own
network (the recipe's ``hidden_sizes``), steering drawn from a squashed Gaussian, one of four
pedal choices, and the automatic temperature aimed at the recipe's randomness target. A car of
such a league is an ordinary QR-SAC car that drives the driver it is sent; only how the
learner's critics judge that driver differs. So Play, ``compare_drivers.py`` and
``polish_driver.py`` take a CrossQ or REDQ champion as they take a QR-SAC one.

Of a league's recipe the cars use what they always use ([observation], [reward], [action],
[episode], ...). The learner reads from its [algorithm] only:

* ``hidden_sizes``: the driver's size;
* ``gamma`` and ``n_step``: the rows the cars build, and how a row's target is discounted
  (gamma to the row's own number of steps, as QR-SAC does here);
* ``target_entropy``: how random the driver is kept;
* the driver's form: ``pedal_modes`` (4), ``hybrid_mode_distribution`` and
  ``actor_log_probability_semantics``.

Everything else about learning (the critics, learning rates, batch, updates per row, how often
the driver learns, warm-up rows, gradient clipping, how often the cars get the driver) is in
the method's own settings file (``configs/crossq/``, ``configs/redq/``), frozen into the
league's folder when the league is made (``SETTINGS_FILES``). The recipe's other [algorithm]
numbers (actor_lr, critic_lr, entropy_lr, tau, the quantile settings, warmup_steps,
updates_per_env_step, policy_sync_interval_updates, gradient_clip_norm, max_actor_step_kl)
are not used.

This module holds what the two share: their names and files, reading their settings, a stack
of critics that runs as one batched matrix product (with batch renormalisation for CrossQ),
and the learner both are built on (``ActorCriticLeagueLearner``). PyTorch is imported only
when a network is built, as ``sac.py`` does.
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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tmrl_speedrun.algorithms.method_names import (
    ACTOR_CRITIC_METHODS,
    DEFAULT_CONFIGS,
    LEAGUE_METHODS,
    METHOD_CROSSQ,
    METHOD_IQN,
    METHOD_QRSAC,
    METHOD_REDQ,
    SETTINGS_FILES,
    TITLES,
)
from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics
from tmrl_speedrun.config import AlgorithmConfig
from tmrl_speedrun.replay import ReplayBatch

__all__ = [
    "ACTOR_CRITIC_METHODS",
    "DEFAULT_CONFIGS",
    "LEAGUE_METHODS",
    "METHOD_CROSSQ",
    "METHOD_IQN",
    "METHOD_QRSAC",
    "METHOD_REDQ",
    "SETTINGS_FILES",
    "TITLES",
    "ActorCriticLeagueLearner",
    "MethodError",
    "load_settings_file",
    "make_learner",
    "method_in",
    "recipe_problems",
    "settings_class",
    "write_settings_file",
]
STATE_SCHEMA_VERSION = 1
# The learner reads its numbers back from the graphics card this often (in updates); each
# read makes the processor wait for the card.
METRICS_EVERY = 25
# What a critic update adds up, and what a driver update adds up (``_read_metrics``).
CRITIC_SUMS = ("critic_loss", "q_mean", "target_q_mean", "disagreement", "critic_norm")
ACTOR_SUMS = ("actor_loss", "actor_norm", "alpha_loss", "policy_entropy")
PEDAL_MODES = 4  # forever training drives the four-mode QR-SAC driver only


class MethodError(ValueError):
    """CrossQ or REDQ settings, a recipe or a saved state that cannot be used."""


# --------------------------------------------------------------------------------------
# Settings (the dataclasses are in crossq_league.py and redq.py)
# --------------------------------------------------------------------------------------


def settings_class(method: str) -> Any:
    """The settings dataclass of ``method``."""

    if method == METHOD_CROSSQ:
        from tmrl_speedrun.algorithms.crossq_league import CrossQSettings

        return CrossQSettings
    if method == METHOD_REDQ:
        from tmrl_speedrun.algorithms.redq import REDQSettings

        return REDQSettings
    raise MethodError(f"'{method}' is not CrossQ or REDQ")


def whole_problem(settings: Any, name: str, low: int, high: int | None = None) -> str | None:
    value = getattr(settings, name)
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        return f"{name} must be a whole number of at least {low}"
    if high is not None and value > high:
        return f"{name} must be at most {high}"
    return None


def number_problem(
    settings: Any, name: str, low: float, high: float | None = None, *, open_low: bool
) -> str | None:
    value = getattr(settings, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{name} must be a number"
    below = value <= low if open_low else value < low
    if not math.isfinite(value) or below or (high is not None and value > high):
        side = "above" if open_low else "at least"
        limit = "" if high is None else f" and at most {high:g}"
        return f"{name} must be {side} {low:g}{limit}"
    return None


def common_problems(settings: Any) -> list[str]:
    """What is wrong with the settings both methods have."""

    found = [
        whole_problem(settings, "batch_size", 32, 65_536),
        number_problem(settings, "actor_lr", 0.0, 1.0, open_low=True),
        number_problem(settings, "critic_lr", 0.0, 1.0, open_low=True),
        number_problem(settings, "entropy_lr", 0.0, 1.0, open_low=True),
        whole_problem(settings, "critic_count", 2, 64),
        whole_problem(settings, "actor_every", 1, 1_000),
        # 0: no budget, the learner learns as fast as it can.
        number_problem(settings, "updates_per_row", 0.0, open_low=False),
        whole_problem(settings, "learning_starts", 1),
        number_problem(settings, "gradient_clip_norm", 0.0, open_low=True),
        whole_problem(settings, "publish_every_updates", 1),
    ]
    for name in ("adam_betas", "alpha_betas"):
        betas = getattr(settings, name)
        if (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
            or not all(
                isinstance(beta, (int, float)) and not isinstance(beta, bool) and 0 <= beta < 1
                for beta in betas
            )
        ):
            found.append(f"{name} must be two numbers from 0 to below 1")
    hidden = settings.critic_hidden
    if (
        not isinstance(hidden, (tuple, list))
        or not hidden
        or any(isinstance(size, bool) or not isinstance(size, int) or size < 1 for size in hidden)
    ):
        found.append("critic_hidden must be one or more whole numbers of at least 1")
    return [problem for problem in found if problem]


def settle(settings: Any) -> None:
    """Refuse bad settings with every reason, then give each value one spelling (a file's 1
    is 1.0, a list is a tuple), so equal settings have equal fingerprints however written."""

    problems = settings.problems()
    if problems:
        raise MethodError(f"{settings.title} settings: " + "; ".join(problems))
    for item in dataclasses.fields(settings):
        value = getattr(settings, item.name)
        if item.type == "float":
            value = float(value)
        elif item.name in ("adam_betas", "alpha_betas"):
            value = (float(value[0]), float(value[1]))
        elif item.name == "critic_hidden":
            value = tuple(int(size) for size in value)
        object.__setattr__(settings, item.name, value)


def settings_to_json(settings: Any) -> dict[str, Any]:
    return json.loads(json.dumps(dataclasses.asdict(settings)))  # tuples become lists


def settings_from_json(cls: Any, raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        raise MethodError(f"{cls.title} settings must be a table of names and values")
    known = {item.name for item in dataclasses.fields(cls)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise MethodError(f"unknown {cls.title} setting(s): {', '.join(unknown)}")
    values = {
        name: tuple(value) if isinstance(value, list) else value for name, value in raw.items()
    }
    try:
        return cls(**values)
    except TypeError as exc:  # a value of the wrong kind
        raise MethodError(f"{cls.title} settings: {exc}") from exc


def settings_from_toml(cls: Any, path: Path) -> Any:
    """Read a settings file. Its [sections] only group the names; every name must be one of
    the settings, and a missing one keeps its default."""

    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise MethodError(f"cannot read {cls.title} settings {path}: {exc}") from exc
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        items = value.items() if isinstance(value, dict) else [(key, value)]
        for name, item in items:
            if name in flat:
                raise MethodError(f"{path}: {name} is given twice")
            flat[name] = item
    return settings_from_json(cls, flat)


def settings_fingerprint(settings: Any) -> str:
    text = json.dumps({"method": settings.method, **settings_to_json(settings)}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_settings_file(method: str, path: Path) -> Any:
    """A league's frozen settings (``SETTINGS_FILES``), or settings from a TOML file."""

    cls = settings_class(method)
    path = Path(path)
    if path.suffix.lower() == ".toml":
        return settings_from_toml(cls, path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MethodError(f"cannot read {cls.title} settings {path}: {exc}") from exc
    return settings_from_json(cls, raw)


def write_settings_file(path: Path, settings: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(settings_to_json(settings), indent=2, sort_keys=True), "utf-8")
    temporary.replace(path)


def method_in(saved: Any) -> str | None:
    """The method a saved learner file says it learns by (a learner's ``learner-state.pt``
    or its ``full`` state), when it is CrossQ or REDQ; ``None`` for anything else."""

    if not isinstance(saved, Mapping):
        return None
    for place in (saved, saved.get("full")):
        if isinstance(place, Mapping) and place.get("method") in ACTOR_CRITIC_METHODS:
            return str(place["method"])
    return None


def recipe_problems(method: str, config: Any) -> list[str]:
    """Why a league's recipe cannot be learned from by ``method``, if it cannot."""

    title = TITLES[method]
    algorithm = config.algorithm
    found = []
    if algorithm.name != "qrsac" or algorithm.pedal_modes != PEDAL_MODES:
        found.append(
            f"{title} keeps the four-mode QR-SAC driver, and the recipe is not a QR-SAC recipe "
            "with four pedal modes"
        )
    if algorithm.drop_top_quantiles:
        found.append(
            f"the recipe is a TQC recipe (it drops the top {algorithm.drop_top_quantiles} "
            f"quantiles), and {title}'s critics learn one value each, not quantiles; choose a "
            "QR-SAC recipe"
        )
    if config.policy_guard is not None:
        found.append("the recipe has a [policy_guard], which is for a QR-SAC driver only")
    if config.temperature_control is not None:
        found.append(
            f"the recipe keeps a fixed temperature ([temperature_control]); {title} learns its "
            "temperature towards the recipe's target_entropy"
        )
    if config.replay.action_semantics != "requested_command_v2":
        found.append("the recipe's replay does not hold the requested commands")
    return found


def make_learner(
    method: str,
    observation_dim: int,
    algorithm: AlgorithmConfig,
    settings: Any,
    *,
    device: str = "cpu",
    seed: int = 0,
) -> ActorCriticLeagueLearner:
    """The CrossQ or REDQ learner for these settings."""

    if method == METHOD_CROSSQ:
        from tmrl_speedrun.algorithms.crossq_league import CrossQLeagueLearner

        return CrossQLeagueLearner(observation_dim, algorithm, settings, device=device, seed=seed)
    if method == METHOD_REDQ:
        from tmrl_speedrun.algorithms.redq import REDQLearner

        return REDQLearner(observation_dim, algorithm, settings, device=device, seed=seed)
    raise MethodError(f"'{method}' is not CrossQ or REDQ")


# --------------------------------------------------------------------------------------
# The critics: a stack of members run as one batched product
# --------------------------------------------------------------------------------------


@functools.cache
def network_types() -> dict[str, Any]:
    """The critic stack and its parts (built on first use, so importing needs no torch)."""

    import torch
    import torch.nn as nn

    class BatchRenorm(nn.Module):  # type: ignore[misc]
        """Batch renormalisation (Ioffe, 2017) of each member's features, as CrossQ uses it.

        The arithmetic is ``crossq.py``'s ``BatchRenorm1d`` (the project's CrossQ for the
        live-game trainer), done for every member at once on (members, rows, width), and
        without its read-backs from the graphics card: whether the warm-up is over is
        decided on the card, and nothing checks for numbers that are not finite here (the
        learner checks its losses and gradients before every step instead).
        """

        def __init__(
            self,
            members: int,
            width: int,
            *,
            momentum: float,
            epsilon: float,
            warmup_forwards: int,
            rmax: float,
            dmax: float,
        ) -> None:
            super().__init__()
            self.members, self.width = members, width
            self.momentum, self.epsilon = momentum, epsilon
            self.warmup_forwards, self.rmax, self.dmax = warmup_forwards, rmax, dmax
            self.weight = nn.Parameter(torch.ones(members, width))
            self.bias = nn.Parameter(torch.zeros(members, width))
            self.register_buffer("running_mean", torch.zeros(members, width))
            self.register_buffer("running_var", torch.ones(members, width))
            self.register_buffer("training_forwards", torch.zeros((), dtype=torch.int64))

        def forward(self, values: Any) -> Any:
            running_mean = self.running_mean.unsqueeze(1)
            running_std = torch.sqrt(self.running_var.unsqueeze(1) + self.epsilon)
            if self.training:
                mean = values.mean(dim=1, keepdim=True)
                variance = values.var(dim=1, unbiased=False, keepdim=True)
                std = torch.sqrt(variance + self.epsilon)
                renorm = self.training_forwards >= self.warmup_forwards
                scale = torch.where(
                    renorm,
                    (std / running_std).detach().clamp(1.0 / self.rmax, self.rmax),
                    torch.ones_like(std),
                )
                shift = torch.where(
                    renorm,
                    ((mean - running_mean) / running_std).detach().clamp(-self.dmax, self.dmax),
                    torch.zeros_like(mean),
                )
                normalized = (values - mean) / std
                normalized = normalized * scale + shift
                with torch.no_grad():
                    self.running_mean.lerp_(mean.squeeze(1).detach(), self.momentum)
                    self.running_var.lerp_(variance.squeeze(1).detach(), self.momentum)
                    self.training_forwards.add_(1)
            else:
                normalized = (values - running_mean) / running_std
            return normalized * self.weight.unsqueeze(1) + self.bias.unsqueeze(1)

    class StackedLinear(nn.Module):  # type: ignore[misc]
        """One linear layer for each member, run as one batched product. Each member starts
        as PyTorch's own ``nn.Linear`` does (weights and biases uniform in +-1/sqrt(inputs))."""

        def __init__(self, members: int, inputs: int, outputs: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(members, inputs, outputs))
            self.bias = nn.Parameter(torch.empty(members, 1, outputs))
            bound = 1.0 / math.sqrt(inputs)
            nn.init.uniform_(self.weight, -bound, bound)
            nn.init.uniform_(self.bias, -bound, bound)

        def forward(self, values: Any, members: Any = None) -> Any:
            weight, bias = self.weight, self.bias
            if members is not None:
                weight, bias = weight.index_select(0, members), bias.index_select(0, members)
            if values.shape[0] != weight.shape[0]:
                values = values.expand(weight.shape[0], -1, -1)
            return torch.baddbmm(bias, values, weight)

    class CriticStack(nn.Module):  # type: ignore[misc]
        """``members`` critics, each a plain MLP from (observation, steering, pedal choice)
        to one value, kept as one stack. With ``renorm`` (CrossQ) every layer's input is
        batch-renormalised first, the input itself included, as in ``crossq.py``.

        ``forward(observations, actions, members=None)`` gives (members, rows); ``members``
        (a tensor of member numbers) runs only those (REDQ's targets).
        """

        def __init__(
            self,
            members: int,
            input_dim: int,
            hidden: tuple[int, ...],
            renorm: Mapping[str, Any] | None = None,
        ) -> None:
            super().__init__()
            self.members = members
            self.input_dim = input_dim
            widths = [input_dim, *hidden, 1]
            self.linears = nn.ModuleList(
                StackedLinear(members, inputs, outputs)
                for inputs, outputs in itertools.pairwise(widths)
            )
            self.norms = (
                None
                if renorm is None
                else nn.ModuleList(BatchRenorm(members, width, **renorm) for width in widths[:-1])
            )

        def forward(self, observations: Any, actions: Any, members: Any = None) -> Any:
            if members is not None and self.norms is not None:
                raise ValueError("a batch-renormalised critic stack runs all of its members")
            values = torch.cat((observations, actions), dim=-1).unsqueeze(0)
            last = len(self.linears) - 1
            for index, linear in enumerate(self.linears):
                if self.norms is not None:
                    values = self.norms[index](values.expand(self.members, -1, -1))
                values = linear(values, members)
                if index < last:
                    values = torch.relu(values)
            return values.squeeze(-1)

    return {"critic": CriticStack, "renorm": BatchRenorm, "linear": StackedLinear}


# --------------------------------------------------------------------------------------
# The learner both methods are built on
# --------------------------------------------------------------------------------------


class ActorCriticLeagueLearner(SACLearner):
    """What CrossQ's and REDQ's learners share.

    The driver, its temperature and their checks are ``SACLearner``'s own, built exactly as
    for QR-SAC from the recipe, so a car's QR-SAC learner takes this driver as it is. The
    critics are a ``CriticStack`` of the method's own size. On top: the method's optimizers,
    a budget of critic updates per row the cars drove (``may_update``), numbers read back
    from the graphics card every ``METRICS_EVERY`` updates, one wait for the card before
    each optimizer step (no step is ever taken on a number that is not finite), and saving
    and loading. It offers what the league's shared learner calls on an IQN learner
    (``note_rows``, ``may_update``, ``load_weights``, ``carry_optimizer``, ``weights``).

    A method writes ``_critic_loss`` (and ``_judge``, how its members' values are combined
    for the driver); ``update`` does the rest.
    """

    method = ""
    title = ""

    def __init__(
        self,
        observation_dim: int,
        algorithm: AlgorithmConfig,
        settings: Any,
        *,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        if getattr(settings, "method", None) != self.method:
            raise MethodError(f"a {self.title} learner needs {self.title} settings")
        if algorithm.name != "qrsac" or algorithm.pedal_modes != PEDAL_MODES:
            raise MethodError(
                f"{self.title} keeps the four-mode QR-SAC driver: the recipe must be a QR-SAC "
                "recipe with four pedal modes"
            )
        self.settings = settings
        self.fingerprint = settings_fingerprint(settings)
        self.recipe_algorithm = algorithm
        # SACLearner builds the driver as for QR-SAC. Its checks want a scalar-critic SAC
        # description; the critics it builds are this class's own (``_build_critic``).
        driver_only = dataclasses.replace(
            algorithm,
            name="hybrid_sac",
            device=device,
            critic_type="scalar",
            num_quantiles=1,
            num_critics=2,
            drop_top_quantiles=0,
            max_actor_step_kl=None,
        )
        super().__init__(observation_dim, driver_only, seed=seed)
        torch = self.torch
        if not self.keeps_target:
            self.target_critic = None
        betas = tuple(settings.adam_betas)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=settings.actor_lr, betas=betas
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=settings.critic_lr, betas=betas
        )
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=settings.entropy_lr, betas=tuple(settings.alpha_betas)
        )
        self.critic_updates = 0  # critic steps, a critic warm-up's included
        self.actor_updates = 0  # driver (and temperature) steps
        self.rows_seen = 0  # rows the cars drove, as delivered to the learner
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed + 1)
        self._sums = torch.zeros(len(CRITIC_SUMS), device=self.device)
        self._actor_sums = torch.zeros(len(ACTOR_SUMS), device=self.device)
        self._summed = 0
        self._actor_summed = 0
        self.last_metrics: SACMetrics | None = None

    # ----------------------------------------------------------------------------------
    # What each method decides

    keeps_target = True  # whether the critics have a slowly following copy (REDQ: yes)

    def _renorm(self) -> Mapping[str, Any] | None:
        """The batch renormalisation of the critics' layers, if any (CrossQ)."""

        return None

    def _critic_loss(
        self, observations: Any, features: Any, rewards: Any, next_observations: Any, discount: Any
    ) -> tuple[Any, Any, Any]:
        """(loss, every member's value of the batch's rows (members, rows), the target)."""

        raise NotImplementedError

    def _judge(self, values: Any) -> Any:
        """The members' values (members, ...) combined into one for the driver."""

        raise NotImplementedError

    def _after_critic_step(self) -> None:
        """Anything after the critics' step (REDQ moves its target critics)."""

    # ----------------------------------------------------------------------------------
    # Building

    def _build_critic(self) -> Any:
        settings = self.settings
        return network_types()["critic"](
            settings.critic_count,
            self.observation_dim + self.critic_action_dim,
            tuple(settings.critic_hidden),
            self._renorm(),
        )

    def configure_reference_policy(self, *_args: Any, **_kwargs: Any) -> None:
        raise MethodError(f"the policy guard is for a QR-SAC driver; {self.title} has none")

    # ----------------------------------------------------------------------------------
    # The budget of updates per row

    def note_rows(self, count: int) -> None:
        """Rows the cars drove since the last call (counted for the budget)."""

        if count > 0:
            self.rows_seen += int(count)

    def may_update(self, replay_rows: int) -> bool:
        """Whether one more update is due: enough rows to start, and no more critic updates
        than ``updates_per_row`` for each row driven since then (0: no budget)."""

        settings = self.settings
        if replay_rows < settings.learning_starts:
            return False
        if settings.updates_per_row <= 0:
            return True
        driven = max(0, self.rows_seen - settings.learning_starts)
        return self.critic_updates <= settings.updates_per_row * driven

    def updates_per_row_now(self) -> float:
        return self.critic_updates / max(1, self.rows_seen - self.settings.learning_starts)

    # ----------------------------------------------------------------------------------
    # Learning

    def _rows(self, batch: ReplayBatch) -> tuple[Any, Any, Any, Any, Any]:
        """A batch on the learner's device: observations, the critics' action features,
        rewards, next observations, and the factor on the next state's value (gamma to the
        row's own number of steps, 0 where the race ended there)."""

        torch = self.torch
        observations = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(batch.rewards, device=self.device, dtype=torch.float32)
        next_observations = torch.as_tensor(
            batch.next_observations, device=self.device, dtype=torch.float32
        )
        terminated = torch.as_tensor(batch.terminated, device=self.device, dtype=torch.float32)
        size = rewards.shape[0]
        if (
            size < 2
            or observations.shape != (size, self.observation_dim)
            or next_observations.shape != (size, self.observation_dim)
            or actions.shape != (size, self.action_dim)
            or terminated.shape != (size,)
        ):
            raise MethodError(f"{self.title}: the replay batch does not fit the learner")
        discount = self._bootstrap_discounts(batch).squeeze(1) * (1.0 - terminated)
        features = self._env_actions_to_critic_features(actions)
        return observations, features, rewards, next_observations, discount

    def _q_modes(self, critic: Any, observations: Any, steering: Any, members: Any = None) -> Any:
        """Every member's value of each pedal choice with this steering:
        (members, rows, pedal choices)."""

        rows, modes = observations.shape[0], self.pedal_modes
        features = self._hybrid_mode_features(steering)
        features = features.reshape(rows * modes, self.critic_action_dim)
        expanded = observations.unsqueeze(1).expand(-1, modes, -1)
        values = critic(expanded.reshape(rows * modes, self.observation_dim), features, members)
        return values.view(values.shape[0], rows, modes)

    def _require_all_finite(self, step: str, *tensors: Any) -> None:
        """One wait for the graphics card: every number about to be stepped on is finite."""

        torch = self.torch
        flags = torch.stack([torch.isfinite(tensor).all() for tensor in tensors])
        if not bool(flags.all().item()):
            raise FloatingPointError(
                f"{self.title}: a number of {step} is not finite (not a number, or infinite); "
                "that step was not taken"
            )

    def _learn(self, batch: ReplayBatch) -> Any:
        """One step of the critics; returns the batch's observations (for the driver)."""

        torch = self.torch
        rows = self._rows(batch)
        loss, current, target = self._critic_loss(*rows)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.settings.gradient_clip_norm
        )
        self._require_all_finite("the critics' step", loss, norm)
        self.critic_optimizer.step()
        self.critic_updates += 1
        self._after_critic_step()
        with torch.no_grad():
            values = current.detach()
            spread = (values.max(dim=0).values - values.min(dim=0).values).mean()
            self._sums += torch.stack(
                (
                    loss.detach(),
                    self._judge(values).mean(),
                    target.mean(),
                    spread,
                    norm.detach().to(torch.float32),
                )
            )
        self._summed += 1
        return rows[0]

    def _actor_step(self, observations: Any) -> None:
        """One step of the driver and its temperature, as QR-SAC's hybrid driver takes it:
        both pedal choices' terms weighed by their chances, the critics' values combined by
        the method's ``_judge``."""

        torch = self.torch
        steering, steer_log_prob, probs, log_probs = self.actor.steering_sample(observations)
        values = self._judge(self._q_modes(self.critic, observations, steering))
        alpha = self.alpha.detach()
        actor_loss = (probs * (alpha * (steer_log_prob + log_probs) - values)).sum(dim=1).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        # Only the driver's weights learn from this loss, not the critics'.
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        actor_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.settings.gradient_clip_norm
        )
        expected = steer_log_prob + (probs * log_probs).sum(dim=1, keepdim=True)
        alpha_loss = -(self.log_alpha * (expected.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self._require_all_finite(
            "the driver's step", actor_loss, actor_norm, alpha_loss, self.log_alpha.grad
        )
        self.actor_optimizer.step()
        self.alpha_optimizer.step()
        self.actor_updates += 1
        with torch.no_grad():
            self._actor_sums += torch.stack(
                (
                    actor_loss.detach(),
                    actor_norm.detach().to(torch.float32),
                    alpha_loss.detach(),
                    -expected.detach().mean(),
                )
            )
        self._actor_summed += 1

    def update(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        """One update: the critics learn from the batch, and on every ``actor_every``-th
        update the driver and its temperature learn too. ``generator`` is not used: the
        draws come from PyTorch's own stream, as a QR-SAC league's do."""

        due = (self.updates + 1) % self.settings.actor_every == 0
        observations = self._learn(batch)
        if due:
            self._actor_step(observations)
        self.updates += 1
        if self.last_metrics is None or self._summed >= METRICS_EVERY:
            self.last_metrics = self._read_metrics()
        return self.last_metrics

    def critic_only_update(self, batch: ReplayBatch, *, generator: Any | None = None) -> None:
        """A step of the critics only (a league's critic warm-up): the driver and its
        temperature stay as they are."""

        self._learn(batch)

    def _read_metrics(self) -> SACMetrics:
        """Average the summed numbers (one wait for the graphics card) and start again."""

        torch = self.torch
        critic = self._sums / max(1, self._summed)
        actor = self._actor_sums / max(1, self._actor_summed)
        values = torch.cat((critic, actor, self.log_alpha.detach().reshape(1))).tolist()
        had_actor = self._actor_summed > 0
        self._sums.zero_()
        self._actor_sums.zero_()
        self._summed = self._actor_summed = 0
        loss, q_mean, target_mean, spread, critic_norm = values[:5]
        if not had_actor:  # no driver step in this stretch: nothing to say about it
            values[5:9] = [math.nan] * 4
        actor_loss, actor_norm, alpha_loss, entropy = values[5:9]
        if not math.isfinite(loss) or not math.isfinite(q_mean):
            raise FloatingPointError(f"the {self.title} loss or values are no longer finite")
        return SACMetrics(
            critic_loss=loss,
            actor_loss=actor_loss,
            entropy_alpha_loss=alpha_loss,
            entropy_alpha=math.exp(values[9]),
            policy_entropy=entropy,
            q_mean=q_mean,
            target_q_mean=target_mean,
            critic_gradient_norm=critic_norm,
            actor_gradient_norm=actor_norm,
            base_actor_loss=actor_loss,
            reference_kl=0.0,
            weighted_reference_kl=0.0,
            actor_update_applied=had_actor,
            quantile_spread=0.0,
            critic_disagreement=spread,
            step_kl=None,
            actor_update_rolled_back=False,
        )

    # ----------------------------------------------------------------------------------
    # Saving and loading

    def driver_record(self) -> dict[str, Any]:
        """The numbers of the recipe this learner learns with (a changed recipe is a new
        learner: its weights still go in, as for QR-SAC)."""

        algorithm = self.recipe_algorithm
        return {
            "hidden_sizes": [int(size) for size in algorithm.hidden_sizes],
            "gamma": float(algorithm.gamma),
            "n_step": int(algorithm.n_step),
            "target_entropy": algorithm.target_entropy,
            "pedal_modes": int(algorithm.pedal_modes),
            "hybrid_mode_distribution": algorithm.hybrid_mode_distribution,
            "actor_log_probability_semantics": algorithm.actor_log_probability_semantics,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": STATE_SCHEMA_VERSION,
            "method": self.method,
            "method_settings": settings_to_json(self.settings),
            "settings_fingerprint": self.fingerprint,
            "driver": self.driver_record(),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "seed": self.seed,
            "updates": self.updates,
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
            "rows_seen": self.rows_seen,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": (
                None if self.target_critic is None else self.target_critic.state_dict()
            ),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "generator_state": self.generator.get_state(),
        }

    def _check(self, state: Any) -> None:
        saved = state.get("method") if isinstance(state, Mapping) else None
        if saved != self.method:
            what = TITLES.get(saved if isinstance(saved, str) else METHOD_QRSAC, str(saved))
            raise MethodError(
                f"this saved driver learns by {what}, not {self.title}; a {self.title} league "
                "cannot continue from it"
            )
        if int(state.get("observation_dim", -1)) != self.observation_dim:
            raise MethodError(f"the saved {self.title} driver has another number of inputs")

    def _set_log_alpha(self, value: Any) -> None:
        torch = self.torch
        with torch.no_grad():
            self.log_alpha.copy_(torch.as_tensor(value, dtype=torch.float32).to(self.device))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Everything back, for the same settings and recipe: networks, optimizers,
        temperature and counters."""

        self._check(state)
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise MethodError(f"unknown {self.title} state format")
        if state.get("settings_fingerprint") != self.fingerprint:
            raise MethodError(f"the saved {self.title} learner was made with other settings")
        if state.get("driver") != self.driver_record():
            raise MethodError(f"the saved {self.title} learner was made with another recipe")
        self.actor.load_state_dict(state["actor"], strict=True)
        self.critic.load_state_dict(state["critic"], strict=True)
        if self.target_critic is not None:
            self.target_critic.load_state_dict(state["target_critic"], strict=True)
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self._set_log_alpha(state["log_alpha"])
        for name in ("updates", "critic_updates", "actor_updates", "rows_seen"):
            setattr(self, name, int(state[name]))
        generator_state = state.get("generator_state")
        if generator_state is not None:
            # Saved on another kind of device, it does not fit: this one's stream goes on.
            with contextlib.suppress(RuntimeError, ValueError, TypeError):
                self.generator.set_state(generator_state)

    def load_weights(self, state: Mapping[str, Any]) -> None:
        """Start from a saved learner's networks and temperature, with fresh optimizers (another
        device, other settings or another recipe). A learner's own save (it counts ``rows``)
        also brings its counts of rows and updates, so its budget goes on from there."""

        self._check(state)
        try:
            self.actor.load_state_dict(state["actor"], strict=True)
        except (RuntimeError, KeyError) as exc:
            raise MethodError(
                f"the saved {self.title} driver is another size than this recipe's "
                "(hidden_sizes)"
            ) from exc
        try:
            self.critic.load_state_dict(state["critic"], strict=True)
        except (RuntimeError, KeyError) as exc:
            raise MethodError(
                f"the saved {self.title} critics are another size than these settings' "
                "(critic_count, critic_hidden)"
            ) from exc
        if self.target_critic is not None:
            saved_target = state.get("target_critic")
            self.target_critic.load_state_dict(
                saved_target if isinstance(saved_target, Mapping) else self.critic.state_dict(),
                strict=True,
            )
        self._set_log_alpha(state["log_alpha"])
        if "rows" in state:
            for name in ("rows_seen", "critic_updates", "actor_updates"):
                value = state.get(name)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    setattr(self, name, value)

    def carry_optimizer(self, full: Mapping[str, Any]) -> bool:
        """Keep a saved learner's optimizer averages after a change of settings or recipe,
        when they fit; the learning rates and betas are these settings' own. Returns whether
        they were kept."""

        if full.get("method") != self.method:
            return False
        settings = self.settings
        wanted = (
            ("actor_optimizer", self.actor_optimizer, settings.actor_lr, settings.adam_betas),
            ("critic_optimizer", self.critic_optimizer, settings.critic_lr, settings.adam_betas),
            ("alpha_optimizer", self.alpha_optimizer, settings.entropy_lr, settings.alpha_betas),
        )
        if not all(isinstance(full.get(name), Mapping) for name, *_rest in wanted):
            return False
        before = [copy.deepcopy(optimizer.state_dict()) for _name, optimizer, *_rest in wanted]
        try:
            for name, optimizer, rate, betas in wanted:
                optimizer.load_state_dict(dict(full[name]))
                for group in optimizer.param_groups:
                    group["lr"] = float(rate)
                    group["betas"] = tuple(betas)
        except (ValueError, RuntimeError, KeyError, TypeError):
            for (_name, optimizer, *_rest), state in zip(wanted, before, strict=True):
                optimizer.load_state_dict(state)
            return False
        return True

    def weights(self) -> dict[str, Any]:
        """What the shared learner adds to its saved weights for this driver."""

        return {
            "method": self.method,
            "method_settings": settings_to_json(self.settings),
            "rows_seen": self.rows_seen,
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
        }

    def status_extra(self) -> dict[str, Any]:
        """What the shared learner's status adds for this method."""

        return {
            "method": self.method,
            "critic_updates": self.critic_updates,
            "actor_updates": self.actor_updates,
            "updates_per_row": self.updates_per_row_now(),
            "updates_per_row_cap": self.settings.updates_per_row,
            "learning_starts_at_rows": self.settings.learning_starts,
        }
