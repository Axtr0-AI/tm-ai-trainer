"""Pure within-episode n-step return construction shared by replay paths."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


class EpisodeReturnError(ValueError):
    """Raised when a complete raw episode cannot form exact bounded returns."""


def discounted_window_return(
    rewards: Sequence[float],
    reward_components: Sequence[Mapping[str, float]],
    *,
    gamma: float,
    component_names: tuple[str, ...],
) -> tuple[float, dict[str, float]]:
    """Reduce one ordered window using the accumulator's exact float operation order."""

    if not rewards or len(rewards) != len(reward_components):
        raise EpisodeReturnError("discounted return window is empty or misaligned")
    if not math.isfinite(gamma) or not 0.0 < gamma <= 1.0:
        raise EpisodeReturnError("discounted return gamma must be finite and in (0, 1]")
    if not component_names or len(set(component_names)) != len(component_names):
        raise EpisodeReturnError("reward component names must be non-empty and unique")
    reward = 0.0
    components = {name: 0.0 for name in component_names}
    discount = 1.0
    for raw_reward, raw_components in zip(
        rewards, reward_components, strict=True
    ):
        step_reward = float(raw_reward)
        if not math.isfinite(step_reward):
            raise EpisodeReturnError("discounted return contains a non-finite reward")
        reward += discount * step_reward
        if set(raw_components) != set(component_names):
            raise EpisodeReturnError("discounted return component schema drifted")
        for name in component_names:
            value = float(raw_components[name])
            if not math.isfinite(value):
                raise EpisodeReturnError(
                    "discounted return contains a non-finite reward component"
                )
            components[name] += discount * value
        discount *= gamma
    return reward, components


def complete_episode_n_step_arrays(
    *,
    observations: Any,
    actions: Any,
    rewards: Sequence[float],
    next_observations: Any,
    terminated: Any,
    truncated: Any,
    reward_components: Sequence[Mapping[str, float]],
    n_step: int,
    gamma: float,
    observation_dim: int,
    action_dim: int,
    component_names: tuple[str, ...],
    storage_dtype: str,
) -> dict[str, NDArray[Any]]:
    """Transform one complete raw episode without crossing its terminal boundary.

    There is one output row per raw source position. Full windows have ``n_step``
    transitions and the terminal tail contracts down to one. Rewards and every reward
    component are accumulated as Python floats, then cast exactly once for replay storage.
    """

    if isinstance(n_step, bool) or not isinstance(n_step, int) or n_step < 1:
        raise EpisodeReturnError("episode n_step must be a positive integer")
    if not math.isfinite(gamma) or not 0.0 < gamma <= 1.0:
        raise EpisodeReturnError("episode gamma must be finite and in (0, 1]")
    raw_observations = np.asarray(observations, dtype=storage_dtype)
    raw_actions = np.asarray(actions, dtype=np.float32)
    raw_next = np.asarray(next_observations, dtype=storage_dtype)
    raw_terminated = np.asarray(terminated)
    raw_truncated = np.asarray(truncated)
    length = len(rewards)
    if (
        length <= 0
        or len(reward_components) != length
        or raw_observations.shape != (length, observation_dim)
        or raw_actions.shape != (length, action_dim)
        or raw_next.shape != (length, observation_dim)
        or raw_terminated.shape != (length,)
        or raw_truncated.shape != (length,)
        or raw_terminated.dtype.kind != "b"
        or raw_truncated.dtype.kind != "b"
    ):
        raise EpisodeReturnError("raw complete episode arrays are misaligned")
    if (
        np.any(raw_terminated[:-1])
        or not bool(raw_terminated[-1])
        or np.any(raw_truncated)
    ):
        raise EpisodeReturnError("raw complete episode must finish only on its last row")
    if length > 1 and not np.array_equal(raw_next[:-1], raw_observations[1:]):
        raise EpisodeReturnError("raw complete episode is not transition-continuous")

    output_rewards: list[float] = []
    output_components: list[list[float]] = []
    endpoints = np.empty(length, dtype=np.int64)
    horizons = np.empty(length, dtype=np.uint8)
    for index in range(length):
        horizon = min(n_step, length - index)
        endpoint = index + horizon - 1
        reduced_reward, reduced_components = discounted_window_return(
            rewards[index : index + horizon],
            reward_components[index : index + horizon],
            gamma=gamma,
            component_names=component_names,
        )
        output_rewards.append(reduced_reward)
        output_components.append(
            [reduced_components[name] for name in component_names]
        )
        endpoints[index] = endpoint
        horizons[index] = horizon

    return {
        "observations": np.ascontiguousarray(raw_observations).copy(),
        "actions": np.ascontiguousarray(raw_actions).copy(),
        "rewards": np.asarray(output_rewards, dtype=np.float32),
        "next_observations": np.ascontiguousarray(raw_next[endpoints]).copy(),
        "terminated": np.ascontiguousarray(raw_terminated[endpoints]).copy(),
        "truncated": np.ascontiguousarray(raw_truncated[endpoints]).copy(),
        "n_steps": horizons,
        "reward_components": np.asarray(output_components, dtype=np.float32),
    }
