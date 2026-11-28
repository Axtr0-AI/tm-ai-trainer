"""Isolated episodic PPO updates for the four-mode Trackmania actor.

This module deliberately has no environment, replay, critic, learner, or
controller dependency.  It consumes a frozen batch of complete own-gameplay
episodes whose behavior log probabilities were recorded while one immutable
actor generated the whole batch.  The returned actor is diagnostic: neither
the episode timer nor this update claims an official personal best, promotion,
resume authority, or production readiness.
"""

from __future__ import annotations

import copy
import math
import random
import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from tmrl_speedrun.distributed_migration import state_digest

CASE = "hybrid_episodic_ppo_v1"
ACTION_CONTRACT = "joint_residual_v1"
EPISODES_PER_BATCH = 32
MAX_ROWS_PER_EPISODE = 4096
NONFINISH_SCORE = -120.0
ADAM_LR = 1.0e-5
EPOCHS = 4
CLIP_EPSILON = 0.1
MAX_GRAD_NORM = 0.5
MAX_EXACT_KL = 0.003
OLD_LOG_PROB_TOLERANCE = 2.0e-5


class EpisodicPPOError(ValueError):
    """Raised when an episodic PPO input or invariant is not authentic."""


@dataclass(frozen=True, slots=True)
class HybridActionSample:
    """A sampled requested command plus its unrecoverable latent evidence."""

    steering_pretanh: Any
    pedal_index: Any
    requested_action: Any
    joint_log_prob: Any


@dataclass(frozen=True, slots=True)
class EpisodicPPORow:
    episode_id: int
    observation: tuple[float, ...]
    steering_pretanh: float
    pedal_index: int
    old_joint_log_prob: float


@dataclass(frozen=True, slots=True)
class EpisodicPPOEpisode:
    episode_id: int
    finished: bool
    finish_time_s: float | None
    rows: tuple[EpisodicPPORow, ...]


@dataclass(frozen=True, slots=True)
class PPOEpochMetrics:
    epoch_index: int
    accepted: bool
    rolled_back: bool
    loss: float | None
    ratio_mean: float | None
    gradient_norm: float | None
    exact_kl: float | None
    failure_reason: str | None
    post_step_actor_sha256: str | None
    retained_actor_sha256: str
    retained_optimizer_sha256: str


@dataclass(frozen=True, slots=True)
class EpisodicPPOResult:
    source_actor_sha256: str
    candidate_actor_sha256: str
    actor_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    optimizer_sha256: str
    episode_scores: tuple[float, ...]
    episode_advantages: tuple[float, ...]
    score_std: float
    row_count: int
    old_log_prob_max_abs_error: float
    batch_log_prob_roundoff_max_abs_error: float
    epochs: tuple[PPOEpochMetrics, ...]
    no_op: bool
    no_op_reason: str | None
    diagnostic_only: bool = True
    resume_eligible: bool = False
    promotable: bool = False
    official_pb_claimed: bool = False


@dataclass(frozen=True, slots=True)
class _PreparedBatch:
    observations: Any
    steering_pretanh: Any
    pedal_index: Any
    old_joint_log_prob: Any
    advantages: Any
    scores: tuple[float, ...]
    episode_advantages: tuple[float, ...]
    score_std: float


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised by dependency admission
        raise EpisodicPPOError("PyTorch is required for episodic PPO") from exc
    return torch


def _numpy_state_equal(left: Any, right: Any) -> bool:
    return all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b
        for a, b in zip(left, right, strict=True)
    )


@contextmanager
def _preserve_runtime_state() -> Iterator[None]:
    torch = _torch()
    python_before = copy.deepcopy(random.getstate())
    numpy_before = copy.deepcopy(np.random.get_state())
    torch_before = torch.random.get_rng_state().clone()
    threads_before = torch.get_num_threads()
    grad_before = torch.is_grad_enabled()
    cuda_before = (
        tuple(value.clone() for value in torch.cuda.get_rng_state_all())
        if torch.cuda.is_initialized()
        else None
    )
    try:
        yield
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)
        if cuda_before is not None:
            torch.cuda.set_rng_state_all(list(cuda_before))
        torch.set_num_threads(threads_before)
        torch.set_grad_enabled(grad_before)
        restored = (
            random.getstate() == python_before
            and _numpy_state_equal(np.random.get_state(), numpy_before)
            and torch.equal(torch.random.get_rng_state(), torch_before)
            and torch.get_num_threads() == threads_before
            and torch.is_grad_enabled() is grad_before
            and (
                cuda_before is None
                or all(
                    torch.equal(actual, expected)
                    for actual, expected in zip(
                        torch.cuda.get_rng_state_all(), cuda_before, strict=True
                    )
                )
            )
        )
        if not restored:
            raise EpisodicPPOError(
                "episodic PPO failed to restore caller RNG, thread, or grad state"
            )


def _sha256(value: str, *, context: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise EpisodicPPOError(f"{context} must be a SHA-256 digest")
    return value.lower()


def _digest(value: Any, *, context: str) -> str:
    try:
        return state_digest(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise EpisodicPPOError(f"could not digest {context}: {exc}") from exc


def _actor_state(actor: Any) -> dict[str, Any]:
    torch = _torch()
    if not hasattr(actor, "state_dict"):
        raise EpisodicPPOError("actor does not expose state_dict")
    state = actor.state_dict()
    if not isinstance(state, Mapping) or not state:
        raise EpisodicPPOError("actor state is empty")
    copied: dict[str, Any] = {}
    for name, value in state.items():
        if type(name) is not str or not name or not torch.is_tensor(value):
            raise EpisodicPPOError("actor state has an invalid key or value")
        tensor = value.detach()
        if tensor.device.type != "cpu":
            raise EpisodicPPOError("episodic PPO actor must remain on CPU")
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all().item()
        ):
            raise EpisodicPPOError(f"actor state {name} is non-finite")
        copied[name] = tensor.clone()
    return copied


def actor_digest(actor: Any) -> str:
    """Return the exact digest of a finite CPU actor state."""

    return _digest(_actor_state(actor), context="actor state")


def _observations(value: Any) -> Any:
    torch = _torch()
    if not torch.is_tensor(value):
        raise EpisodicPPOError("observations must be a torch tensor")
    if value.device.type != "cpu" or value.dtype != torch.float32 or value.ndim not in {1, 2}:
        raise EpisodicPPOError("observations must be rank-one or rank-two CPU float32")
    observations = value.unsqueeze(0) if value.ndim == 1 else value
    if observations.shape[0] <= 0 or observations.shape[1] <= 0:
        raise EpisodicPPOError("observation batch is empty")
    if not bool(torch.isfinite(observations).all().item()):
        raise EpisodicPPOError("observations are non-finite")
    return observations


def distribution_parameters(actor: Any, observations: Any) -> tuple[Any, Any, Any]:
    """Return mean, clamped log standard deviation, and four effective mode logits."""

    torch = _torch()
    obs = _observations(observations)
    for name in ("trunk", "steering_head", "pedal_logits", "joint_head"):
        if not hasattr(actor, name):
            raise EpisodicPPOError(
                "actor is not the four-mode joint_residual_v1 hybrid architecture"
            )
    hidden = actor.trunk(obs)
    steering = actor.steering_head(hidden)
    raw_logits = actor.pedal_logits(hidden)
    joint_residual = actor.joint_head(hidden)
    if (
        steering.ndim != 2
        or steering.shape != (obs.shape[0], 2)
        or raw_logits.ndim != 2
        or raw_logits.shape != (obs.shape[0], 4)
        or joint_residual.ndim != 2
        or joint_residual.shape != (obs.shape[0], 1)
    ):
        raise EpisodicPPOError("actor distribution heads have incompatible shapes")
    mean, log_std = steering.chunk(2, dim=-1)
    three_logits = torch.stack(
        (
            torch.logaddexp(raw_logits[:, 0], raw_logits[:, 3]),
            raw_logits[:, 1],
            raw_logits[:, 2],
        ),
        dim=1,
    )
    joint = torch.logsumexp(three_logits, dim=1, keepdim=True) + joint_residual
    logits = torch.cat((three_logits, joint), dim=1)
    if not all(bool(torch.isfinite(value).all().item()) for value in (mean, log_std, logits)):
        raise EpisodicPPOError("actor distribution parameters are non-finite")
    return mean, log_std.clamp(-20.0, 2.0), logits


def _tanh_log_abs_det_jacobian(raw: Any) -> Any:
    torch = _torch()
    return 2.0 * (math.log(2.0) - raw - torch.nn.functional.softplus(-2.0 * raw))


def joint_log_prob(
    steering_mean: Any,
    steering_log_std: Any,
    pedal_logits: Any,
    steering_pretanh: Any,
    pedal_index: Any,
) -> Any:
    """Evaluate the transformed steering plus categorical joint log probability."""

    torch = _torch()
    if not all(
        torch.is_tensor(value)
        for value in (
            steering_mean,
            steering_log_std,
            pedal_logits,
            steering_pretanh,
            pedal_index,
        )
    ):
        raise EpisodicPPOError("joint log-probability inputs must be tensors")
    rows = steering_mean.shape[0] if steering_mean.ndim == 2 else -1
    if (
        rows <= 0
        or steering_mean.shape != (rows, 1)
        or steering_log_std.shape != (rows, 1)
        or pedal_logits.shape != (rows, 4)
        or steering_pretanh.shape != (rows, 1)
        or pedal_index.shape != (rows, 1)
        or pedal_index.dtype != torch.int64
    ):
        raise EpisodicPPOError("joint log-probability inputs have incompatible shapes")
    if bool(((pedal_index < 0) | (pedal_index > 3)).any().item()):
        raise EpisodicPPOError("pedal index is outside the four-mode contract")
    if not all(
        bool(torch.isfinite(value).all().item())
        for value in (steering_mean, steering_log_std, pedal_logits, steering_pretanh)
    ):
        raise EpisodicPPOError("joint log-probability inputs are non-finite")
    std = steering_log_std.exp()
    normal = torch.distributions.Normal(steering_mean, std)
    steering_log_prob = normal.log_prob(steering_pretanh) - _tanh_log_abs_det_jacobian(
        steering_pretanh
    )
    pedal_log_prob = torch.nn.functional.log_softmax(pedal_logits, dim=-1).gather(1, pedal_index)
    combined = (steering_log_prob + pedal_log_prob).squeeze(1)
    if not bool(torch.isfinite(combined).all().item()):
        raise EpisodicPPOError("joint log probability is non-finite")
    return combined


def sample_action(actor: Any, observations: Any, *, generator: Any) -> HybridActionSample:
    """Sample with an explicit generator without consuming the caller's global RNG."""

    torch = _torch()
    if not isinstance(generator, torch.Generator):
        raise EpisodicPPOError("sample_action requires an explicit torch.Generator")
    global_before = torch.random.get_rng_state().clone()
    try:
        with torch.no_grad():
            mean, log_std, logits = distribution_parameters(actor, observations)
            noise = torch.randn(
                mean.shape,
                dtype=mean.dtype,
                device=mean.device,
                generator=generator,
            )
            raw = mean + log_std.exp() * noise
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            pedal_index = torch.multinomial(
                probabilities,
                num_samples=1,
                replacement=True,
                generator=generator,
            )
            log_prob = joint_log_prob(mean, log_std, logits, raw, pedal_index)
            steering = torch.tanh(raw)
            throttle = ((pedal_index == 1) | (pedal_index == 3)).to(steering.dtype)
            brake = ((pedal_index == 2) | (pedal_index == 3)).to(steering.dtype)
            requested = torch.cat((steering, throttle, brake), dim=1)
    finally:
        global_after = torch.random.get_rng_state()
        if not torch.equal(global_before, global_after):
            torch.random.set_rng_state(global_before)
            raise EpisodicPPOError("explicit action sampling consumed global torch RNG")
    return HybridActionSample(
        steering_pretanh=raw.detach().clone(),
        pedal_index=pedal_index.detach().clone(),
        requested_action=requested.detach().clone(),
        joint_log_prob=log_prob.detach().clone(),
    )


def _hybrid_kl_rows(old_actor: Any, new_actor: Any, observations: Any) -> Any:
    torch = _torch()
    old_mean, old_log_std, old_logits = distribution_parameters(old_actor, observations)
    new_mean, new_log_std, new_logits = distribution_parameters(new_actor, observations)
    old_variance = (2.0 * old_log_std).exp()
    new_variance = (2.0 * new_log_std).exp()
    steering_kl = (
        new_log_std
        - old_log_std
        + (old_variance + (old_mean - new_mean).pow(2)) / (2.0 * new_variance)
        - 0.5
    ).squeeze(1)
    old_log_probs = torch.nn.functional.log_softmax(old_logits, dim=-1)
    new_log_probs = torch.nn.functional.log_softmax(new_logits, dim=-1)
    pedal_kl = (old_log_probs.exp() * (old_log_probs - new_log_probs)).sum(dim=1)
    rows = steering_kl + pedal_kl
    if not bool(torch.isfinite(rows).all().item()):
        raise EpisodicPPOError("exact hybrid KL is non-finite")
    if float(rows.min().item()) < -1.0e-6:
        raise EpisodicPPOError("exact hybrid KL is materially negative")
    return rows.clamp_min(0.0)


def exact_hybrid_kl(old_actor: Any, new_actor: Any, observations: Any) -> Any:
    """Return mean analytic KL(old||new) for latent Gaussian plus categorical modes."""

    rows = _hybrid_kl_rows(old_actor, new_actor, observations)
    return rows.mean()


def _episode_score(episode: EpisodicPPOEpisode) -> float:
    if type(episode.finished) is not bool:
        raise EpisodicPPOError("episode finished flag must be bool")
    if episode.finished:
        value = episode.finish_time_s
        if type(value) is not float or not math.isfinite(value) or value <= 0.0 or value > 120.0:
            raise EpisodicPPOError("finished episode has an invalid finish time")
        return -value
    if episode.finish_time_s is not None:
        raise EpisodicPPOError("non-finish episode must not claim a finish time")
    return NONFINISH_SCORE


def episode_scores_and_advantages(
    episodes: Sequence[EpisodicPPOEpisode],
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Compute leave-one-out episode advantages using one population score std."""

    if len(episodes) != EPISODES_PER_BATCH:
        raise EpisodicPPOError(f"episodic PPO requires exactly {EPISODES_PER_BATCH} episodes")
    scores = tuple(_episode_score(episode) for episode in episodes)
    mean = math.fsum(scores) / EPISODES_PER_BATCH
    variance = math.fsum((score - mean) ** 2 for score in scores) / EPISODES_PER_BATCH
    score_std = math.sqrt(max(variance, 0.0))
    if not math.isfinite(score_std):
        raise EpisodicPPOError("episode score standard deviation is non-finite")
    if score_std <= 1.0e-12:
        return scores, tuple(0.0 for _ in scores), score_std
    total = math.fsum(scores)
    advantages = tuple(
        (score - (total - score) / (EPISODES_PER_BATCH - 1)) / score_std for score in scores
    )
    if not all(math.isfinite(value) for value in advantages):
        raise EpisodicPPOError("episode advantages are non-finite")
    return scores, advantages, score_std


def _prepare_batch(
    episodes: Sequence[EpisodicPPOEpisode],
    old_actor: Any,
) -> tuple[_PreparedBatch, float, float]:
    torch = _torch()
    if any(
        isinstance(episode.episode_id, bool)
        or not isinstance(episode.episode_id, int)
        or episode.episode_id != index
        for index, episode in enumerate(episodes)
    ):
        raise EpisodicPPOError("episode IDs must be ordered exactly 0 through 31")
    scores, episode_advantages, score_std = episode_scores_and_advantages(episodes)
    observations: list[tuple[float, ...]] = []
    raw_values: list[float] = []
    pedal_values: list[int] = []
    old_log_probs: list[float] = []
    row_advantages: list[float] = []
    observation_dim: int | None = None
    for episode, advantage in zip(episodes, episode_advantages, strict=True):
        if not episode.rows or len(episode.rows) > MAX_ROWS_PER_EPISODE:
            raise EpisodicPPOError("episode row count is outside the bounded contract")
        for row in episode.rows:
            if row.episode_id != episode.episode_id or isinstance(row.episode_id, bool):
                raise EpisodicPPOError("row episode ID does not match its episode")
            if type(row.observation) is not tuple or not row.observation:
                raise EpisodicPPOError("row observation must be a non-empty float tuple")
            if observation_dim is None:
                observation_dim = len(row.observation)
            if len(row.observation) != observation_dim or any(
                type(value) is not float or not math.isfinite(value) for value in row.observation
            ):
                raise EpisodicPPOError("row observation is malformed or non-finite")
            if type(row.steering_pretanh) is not float or not math.isfinite(row.steering_pretanh):
                raise EpisodicPPOError("row steering latent is invalid")
            if (
                isinstance(row.pedal_index, bool)
                or not isinstance(row.pedal_index, int)
                or row.pedal_index not in range(4)
            ):
                raise EpisodicPPOError("row pedal index is outside the four-mode contract")
            if type(row.old_joint_log_prob) is not float or not math.isfinite(
                row.old_joint_log_prob
            ):
                raise EpisodicPPOError("row old joint log probability is invalid")
            observations.append(row.observation)
            raw_values.append(row.steering_pretanh)
            pedal_values.append(row.pedal_index)
            old_log_probs.append(row.old_joint_log_prob)
            row_advantages.append(advantage)
    observation_tensor = torch.tensor(observations, dtype=torch.float32)
    raw_tensor = torch.tensor(raw_values, dtype=torch.float32).unsqueeze(1)
    pedal_tensor = torch.tensor(pedal_values, dtype=torch.int64).unsqueeze(1)
    old_log_prob_tensor = torch.tensor(old_log_probs, dtype=torch.float32)
    advantage_tensor = torch.tensor(row_advantages, dtype=torch.float32)
    with torch.no_grad():
        mean, log_std, logits = distribution_parameters(old_actor, observation_tensor)
        batched_log_prob = joint_log_prob(mean, log_std, logits, raw_tensor, pedal_tensor)
        single_log_probs: list[Any] = []
        for index in range(observation_tensor.shape[0]):
            single_mean, single_log_std, single_logits = distribution_parameters(
                old_actor, observation_tensor[index : index + 1]
            )
            single_log_probs.append(
                joint_log_prob(
                    single_mean,
                    single_log_std,
                    single_logits,
                    raw_tensor[index : index + 1],
                    pedal_tensor[index : index + 1],
                )
            )
        single_log_prob = torch.cat(single_log_probs, dim=0)
    behavior_error = float((single_log_prob - old_log_prob_tensor).abs().max().item())
    if behavior_error > OLD_LOG_PROB_TOLERANCE:
        raise EpisodicPPOError(
            "stored behavior log probabilities do not match the frozen source actor"
        )
    batch_roundoff = float((batched_log_prob - single_log_prob).abs().max().item())
    if not math.isfinite(batch_roundoff):
        raise EpisodicPPOError("batched behavior log-probability roundoff is non-finite")
    return (
        _PreparedBatch(
            observations=observation_tensor,
            steering_pretanh=raw_tensor,
            pedal_index=pedal_tensor,
            # The recorded single-row value authenticates behavior above.  PPO uses
            # a frozen-source denominator evaluated with the same batched GEMM shape
            # as every candidate epoch, so harmless GEMV/GEMM accumulation roundoff
            # cannot create a fake policy ratio at epoch zero.
            old_joint_log_prob=batched_log_prob.detach().clone(),
            advantages=advantage_tensor,
            scores=scores,
            episode_advantages=episode_advantages,
            score_std=score_std,
        ),
        behavior_error,
        batch_roundoff,
    )


def _optimizer_state(optimizer: Any) -> dict[str, Any]:
    return copy.deepcopy(optimizer.state_dict())


def _validate_optimizer(optimizer: Any) -> None:
    torch = _torch()
    if len(optimizer.param_groups) != 1:
        raise EpisodicPPOError("PPO optimizer must have exactly one parameter group")
    group = optimizer.param_groups[0]
    expected: dict[str, Any] = {
        "lr": ADAM_LR,
        "betas": (0.9, 0.999),
        "eps": 1.0e-8,
        "weight_decay": 0,
        "amsgrad": False,
        "maximize": False,
        "capturable": False,
        "differentiable": False,
    }
    for name, value in expected.items():
        if name not in group or type(group[name]) is not type(value) or group[name] != value:
            raise EpisodicPPOError(f"PPO optimizer parameter {name} changed")
    parameter_list = group["params"]
    if type(parameter_list) is not list or not parameter_list:
        raise EpisodicPPOError("PPO optimizer has no parameters")
    if len({id(parameter) for parameter in parameter_list}) != len(parameter_list):
        raise EpisodicPPOError("PPO optimizer contains duplicate parameters")
    parameters = set(parameter_list)
    if optimizer.state and set(optimizer.state) != parameters:
        raise EpisodicPPOError("nonempty PPO Adam state must cover every parameter")
    if not set(optimizer.state).issubset(parameters):
        raise EpisodicPPOError("PPO optimizer state contains an unknown parameter")
    observed_steps: set[int] = set()
    for parameter, state in optimizer.state.items():
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise EpisodicPPOError("PPO Adam state has unexpected fields")
        step = state["step"]
        if torch.is_tensor(step):
            if step.numel() != 1 or not bool(torch.isfinite(step).all().item()):
                raise EpisodicPPOError("PPO Adam step is invalid")
            step_value = float(step.item())
        elif isinstance(step, (int, float)) and not isinstance(step, bool):
            step_value = float(step)
        else:
            raise EpisodicPPOError("PPO Adam step has an invalid type")
        if step_value < 0.0 or not step_value.is_integer():
            raise EpisodicPPOError("PPO Adam step must be a nonnegative integer")
        observed_steps.add(int(step_value))
        for name in ("exp_avg", "exp_avg_sq"):
            value = state[name]
            if (
                not torch.is_tensor(value)
                or value.shape != parameter.shape
                or value.dtype != parameter.dtype
                or value.device != parameter.device
                or not bool(torch.isfinite(value).all().item())
            ):
                raise EpisodicPPOError(f"PPO Adam {name} is malformed or non-finite")
            if name == "exp_avg_sq" and bool((value < 0).any().item()):
                raise EpisodicPPOError("PPO Adam exp_avg_sq must be nonnegative")
    if len(observed_steps) > 1:
        raise EpisodicPPOError("PPO Adam parameter steps disagree")


def _load_optimizer_state(optimizer: Any, supplied: Mapping[str, Any] | None) -> None:
    if supplied is None:
        _validate_optimizer(optimizer)
        return
    if set(supplied) != {"state", "param_groups"}:
        raise EpisodicPPOError("PPO optimizer state has unexpected top-level fields")
    groups = supplied["param_groups"]
    if type(groups) is not list or len(groups) != 1 or not isinstance(groups[0], Mapping):
        raise EpisodicPPOError("PPO optimizer parameter groups are malformed")
    fresh = optimizer.state_dict()
    if set(groups[0]) != set(fresh["param_groups"][0]):
        raise EpisodicPPOError("PPO optimizer parameter-group schema changed")
    params = groups[0].get("params")
    fresh_params = fresh["param_groups"][0]["params"]
    if (
        type(params) is not list
        or len(params) != len(fresh_params)
        or any(
            type(value) is not int or value != expected
            for value, expected in zip(params, fresh_params, strict=True)
        )
    ):
        raise EpisodicPPOError("PPO optimizer parameter IDs are malformed")
    state = supplied["state"]
    if not isinstance(state, Mapping):
        raise EpisodicPPOError("PPO optimizer parameter state is malformed")
    if any(type(key) is not int for key in state) or (state and set(state) != set(params)):
        raise EpisodicPPOError("nonempty PPO optimizer state must cover all parameter IDs")
    try:
        optimizer.load_state_dict(copy.deepcopy(dict(supplied)))
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise EpisodicPPOError(f"could not load PPO optimizer state: {exc}") from exc
    _validate_optimizer(optimizer)


def _load_actor_state(actor: Any, state: Mapping[str, Any]) -> None:
    try:
        actor.load_state_dict(copy.deepcopy(dict(state)), strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise EpisodicPPOError(f"could not restore PPO actor state: {exc}") from exc


def _finite_gradients(actor: Any) -> bool:
    torch = _torch()
    return all(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all().item())
        for parameter in actor.parameters()
    )


def _run_impl(
    actor: Any,
    episodes: Sequence[EpisodicPPOEpisode],
    *,
    expected_actor_sha256: str,
    optimizer_state: Mapping[str, Any] | None,
) -> EpisodicPPOResult:
    torch = _torch()
    source_digest = actor_digest(actor)
    expected = _sha256(expected_actor_sha256, context="expected actor")
    if source_digest != expected:
        raise EpisodicPPOError("frozen source actor digest does not match the expected actor")
    source_actor = copy.deepcopy(actor).cpu().eval()
    for parameter in source_actor.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    candidate = copy.deepcopy(actor).cpu()
    candidate.train()
    for parameter in candidate.parameters():
        parameter.requires_grad_(True)
        parameter.grad = None
    source_keys = set(_actor_state(source_actor))
    if set(_actor_state(candidate)) != source_keys:
        raise EpisodicPPOError("PPO candidate actor keys differ from the frozen source")
    batch, old_log_prob_error, batch_log_prob_roundoff = _prepare_batch(episodes, source_actor)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=ADAM_LR)
    supplied_digest = (
        _digest(optimizer_state, context="supplied optimizer state")
        if optimizer_state is not None
        else None
    )
    _load_optimizer_state(optimizer, optimizer_state)
    if (
        optimizer_state is not None
        and _digest(optimizer_state, context="supplied optimizer state") != supplied_digest
    ):
        raise EpisodicPPOError("caller PPO optimizer state changed while loading")
    _validate_optimizer(optimizer)
    if batch.score_std <= 1.0e-12:
        result_actor_state = _actor_state(candidate)
        result_optimizer_state = _optimizer_state(optimizer)
        return EpisodicPPOResult(
            source_actor_sha256=source_digest,
            candidate_actor_sha256=_digest(result_actor_state, context="candidate actor state"),
            actor_state=result_actor_state,
            optimizer_state=result_optimizer_state,
            optimizer_sha256=_digest(result_optimizer_state, context="PPO optimizer state"),
            episode_scores=batch.scores,
            episode_advantages=batch.episode_advantages,
            score_std=batch.score_std,
            row_count=int(batch.observations.shape[0]),
            old_log_prob_max_abs_error=old_log_prob_error,
            batch_log_prob_roundoff_max_abs_error=batch_log_prob_roundoff,
            epochs=(),
            no_op=True,
            no_op_reason="zero_episode_score_variance",
        )
    metrics: list[PPOEpochMetrics] = []
    for epoch_index in range(1, EPOCHS + 1):
        actor_before = _actor_state(candidate)
        optimizer_before = _optimizer_state(optimizer)
        optimizer.zero_grad(set_to_none=True)
        mean, log_std, logits = distribution_parameters(candidate, batch.observations)
        new_log_prob = joint_log_prob(
            mean,
            log_std,
            logits,
            batch.steering_pretanh,
            batch.pedal_index,
        )
        log_ratio = new_log_prob - batch.old_joint_log_prob
        ratio = log_ratio.exp()
        unclipped = ratio * batch.advantages
        clipped = ratio.clamp(1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON) * batch.advantages
        loss = -torch.minimum(unclipped, clipped).sum() / EPISODES_PER_BATCH
        raw_ratio_mean = float(ratio.detach().mean().item())
        raw_loss_value = float(loss.detach().item())
        loss_value = raw_loss_value if math.isfinite(raw_loss_value) else None
        ratio_mean = raw_ratio_mean if math.isfinite(raw_ratio_mean) else None
        failure_reason = (
            None if loss_value is not None and ratio_mean is not None else "nonfinite_loss_or_ratio"
        )
        rejected = failure_reason is not None
        gradient_norm: float | None = None
        post_digest: str | None = None
        exact_kl: float | None = None
        if not rejected:
            loss.backward()
            rejected = not _finite_gradients(candidate)
            if rejected:
                failure_reason = "nonfinite_or_missing_gradient"
        if not rejected:
            norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), MAX_GRAD_NORM)
            raw_gradient_norm = float(norm.item())
            gradient_norm = raw_gradient_norm if math.isfinite(raw_gradient_norm) else None
            rejected = gradient_norm is None
            if rejected:
                failure_reason = "nonfinite_gradient_norm"
        if not rejected:
            try:
                optimizer.step()
                post_digest = actor_digest(candidate)
                _validate_optimizer(optimizer)
                with torch.no_grad():
                    raw_exact_kl = float(
                        exact_hybrid_kl(source_actor, candidate, batch.observations).item()
                    )
                exact_kl = raw_exact_kl if math.isfinite(raw_exact_kl) else None
                if exact_kl is None:
                    rejected = True
                    failure_reason = "nonfinite_exact_kl"
                elif exact_kl > MAX_EXACT_KL:
                    rejected = True
                    failure_reason = "exact_kl_limit_exceeded"
            except (RuntimeError, TypeError, ValueError):
                rejected = True
                failure_reason = "post_step_actor_or_optimizer_validation_failed"
        if rejected:
            _load_actor_state(candidate, actor_before)
            optimizer.load_state_dict(optimizer_before)
            optimizer.zero_grad(set_to_none=True)
            _validate_optimizer(optimizer)
            retained_actor = actor_digest(candidate)
            retained_optimizer_state = _optimizer_state(optimizer)
            metrics.append(
                PPOEpochMetrics(
                    epoch_index=epoch_index,
                    accepted=False,
                    rolled_back=True,
                    loss=loss_value,
                    ratio_mean=ratio_mean,
                    gradient_norm=gradient_norm,
                    exact_kl=exact_kl,
                    failure_reason=failure_reason,
                    post_step_actor_sha256=post_digest,
                    retained_actor_sha256=retained_actor,
                    retained_optimizer_sha256=_digest(
                        retained_optimizer_state, context="retained PPO optimizer state"
                    ),
                )
            )
            break
        optimizer.zero_grad(set_to_none=True)
        retained_optimizer_state = _optimizer_state(optimizer)
        metrics.append(
            PPOEpochMetrics(
                epoch_index=epoch_index,
                accepted=True,
                rolled_back=False,
                loss=loss_value,
                ratio_mean=ratio_mean,
                gradient_norm=gradient_norm,
                exact_kl=exact_kl,
                failure_reason=None,
                post_step_actor_sha256=post_digest,
                retained_actor_sha256=actor_digest(candidate),
                retained_optimizer_sha256=_digest(
                    retained_optimizer_state, context="retained PPO optimizer state"
                ),
            )
        )
    result_actor_state = _actor_state(candidate)
    result_optimizer_state = _optimizer_state(optimizer)
    return EpisodicPPOResult(
        source_actor_sha256=source_digest,
        candidate_actor_sha256=_digest(result_actor_state, context="candidate actor state"),
        actor_state=result_actor_state,
        optimizer_state=result_optimizer_state,
        optimizer_sha256=_digest(result_optimizer_state, context="PPO optimizer state"),
        episode_scores=batch.scores,
        episode_advantages=batch.episode_advantages,
        score_std=batch.score_std,
        row_count=int(batch.observations.shape[0]),
        old_log_prob_max_abs_error=old_log_prob_error,
        batch_log_prob_roundoff_max_abs_error=batch_log_prob_roundoff,
        epochs=tuple(metrics),
        no_op=False,
        no_op_reason=None,
    )


def run_episodic_ppo(
    actor: Any,
    episodes: Sequence[EpisodicPPOEpisode],
    *,
    expected_actor_sha256: str,
    optimizer_state: Mapping[str, Any] | None = None,
) -> EpisodicPPOResult:
    """Run one guarded 32-episode update without mutating caller-owned inputs."""

    source_before = actor_digest(actor)
    optimizer_before = (
        _digest(optimizer_state, context="caller PPO optimizer state")
        if optimizer_state is not None
        else None
    )
    try:
        with _preserve_runtime_state():
            torch = _torch()
            torch.set_num_threads(1)
            return _run_impl(
                actor,
                episodes,
                expected_actor_sha256=expected_actor_sha256,
                optimizer_state=optimizer_state,
            )
    finally:
        if actor_digest(actor) != source_before:
            raise EpisodicPPOError("caller-owned source actor changed during episodic PPO")
        if (
            optimizer_state is not None
            and _digest(optimizer_state, context="caller PPO optimizer state") != optimizer_before
        ):
            raise EpisodicPPOError("caller-owned PPO optimizer state changed")
