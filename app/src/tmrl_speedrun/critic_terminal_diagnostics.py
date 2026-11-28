"""Offline absorbing-terminal errors for explicitly aggregated replay rewards.

A terminated transition has no bootstrap or entropy contribution to its Bellman
target, regardless of its return horizon. This policy-independent terminal check
does not establish nonterminal, off-policy Monte Carlo or return-distribution
calibration, and a reward value alone does not establish a successful finish.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def _float_array(value: Any, name: str, ndim: int) -> NDArray[np.float64]:
    if (
        not isinstance(value, np.ndarray)
        or np.ma.isMaskedArray(value)
        or value.ndim != ndim
        or not np.issubdtype(value.dtype, np.floating)
        or not bool(np.isfinite(value).all())
    ):
        raise ValueError(f"{name} must be a finite floating NumPy rank-{ndim} array")
    with np.errstate(over="ignore", invalid="ignore"):
        converted = value.astype(np.float64, copy=False)
    if not bool(np.isfinite(converted).all()):
        raise ValueError(f"{name} is outside the finite float64 diagnostic range")
    return converted


def _error_statistics(errors: NDArray[np.float64]) -> dict[str, float]:
    absolute = np.abs(errors)
    return {
        "signed_mean": float(errors.mean()),
        "absolute_mean": float(absolute.mean()),
        "absolute_p90": float(np.percentile(absolute, 90)),
        "absolute_max": float(absolute.max()),
    }


def terminal_quantile_diagnostics(
    *,
    rewards: NDArray[np.floating[Any]],
    terminated: NDArray[np.bool_],
    q1: NDArray[np.floating[Any]],
    q2: NDArray[np.floating[Any]],
) -> dict[str, Any]:
    """Compare terminal twin quantiles to replay rewards, without changing inputs.

    Rewards must already contain the caller's actual n-step aggregation. Only
    ``terminated`` selects rows; truncation cannot add a bootstrap when that flag
    is true. All statistics reduce in float64, not production float32 arithmetic.
    Each twin and ``min(mean(q1), mean(q2))`` are reported separately so one twin
    cannot be hidden by a conservative minimum. No passing or promotion gate is
    inferred, and an empty terminal subset has explicitly null metrics.
    """
    reward_values = _float_array(rewards, "rewards", 1)
    first = _float_array(q1, "q1", 2)
    second = _float_array(q2, "q2", 2)
    if (
        not isinstance(terminated, np.ndarray)
        or np.ma.isMaskedArray(terminated)
        or terminated.dtype != np.dtype(np.bool_)
        or terminated.ndim != 1
        or terminated.shape != reward_values.shape
    ):
        raise ValueError("terminated must be an explicit matching boolean NumPy vector")
    if first.shape != second.shape or first.shape[0] != len(reward_values) or first.shape[1] < 1:
        raise ValueError("twin quantiles must share (reward rows, positive quantile count)")

    count = int(np.count_nonzero(terminated))
    result: dict[str, Any] = {
        "kind": "tmrl_terminal_quantile_diagnostics_v1",
        "total_rows": len(reward_values),
        "terminal_rows": count,
        "quantiles_per_twin": first.shape[1],
        "target_semantics": "explicit_already_aggregated_replay_reward_no_bootstrap_or_entropy",
        "statistics_dtype": "float64_not_production_float32_reduction",
        "success_inferred_from_reward": False,
        "metrics": None,
    }
    if count == 0:
        return result

    target = reward_values[terminated]
    first_terminal, second_terminal = first[terminated], second[terminated]
    try:
        with np.errstate(over="raise", invalid="raise"):
            mean1, mean2 = first_terminal.mean(axis=1), second_terminal.mean(axis=1)
            conservative = np.minimum(mean1, mean2)
            error1, error2 = mean1 - target, mean2 - target
            atom1, atom2 = first_terminal - target[:, None], second_terminal - target[:, None]
            result["metrics"] = {
                "reward_mean": float(target.mean()),
                "reward_min": float(target.min()),
                "reward_max": float(target.max()),
                "q1_mean": float(mean1.mean()),
                "q2_mean": float(mean2.mean()),
                "conservative_twin_mean": float(conservative.mean()),
                "mean_td_errors": {
                    "q1": _error_statistics(error1),
                    "q2": _error_statistics(error2),
                    "conservative_minimum_of_twin_means": _error_statistics(conservative - target),
                    "pooled_twins": _error_statistics(np.concatenate((error1, error2))),
                },
                "individual_quantile_errors": {
                    "q1": _error_statistics(atom1),
                    "q2": _error_statistics(atom2),
                    "pooled_twins": _error_statistics(np.concatenate((atom1, atom2), axis=1)),
                },
            }
    except FloatingPointError as exc:
        raise ValueError("terminal statistics exceed the finite float64 diagnostic range") from exc
    return result
