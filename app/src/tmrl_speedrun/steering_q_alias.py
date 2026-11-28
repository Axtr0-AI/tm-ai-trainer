"""Pure, forward-only diagnostics for nominal steering-limiter action aliases.

The caller supplies one state at a time and must use the *previous executed software
steering* observation, not physical input telemetry. Arithmetic is float64, but converting
a stored float32 observation cannot recover the native controller's lost precision. This
module does not sample replay, run a network, change a policy, or drive the game.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class SteeringAliasDiagnosticError(ValueError):
    """An action-alias diagnostic is not well-defined for the supplied inputs."""


def _positive_number(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SteeringAliasDiagnosticError(f"{name} must be finite and positive")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise SteeringAliasDiagnosticError(f"{name} must be finite and positive") from error
    if not np.isfinite(number) or number <= 0.0:
        raise SteeringAliasDiagnosticError(f"{name} must be finite and positive")
    return number


def _finite_array(value: ArrayLike, name: str) -> FloatArray:
    try:
        original = np.asarray(value)
        if original.dtype.kind not in "iuf":
            raise SteeringAliasDiagnosticError(f"{name} must contain finite real numbers")
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise SteeringAliasDiagnosticError(f"{name} must contain finite real numbers") from error
    if not np.all(np.isfinite(result)):
        raise SteeringAliasDiagnosticError(f"{name} must contain finite real numbers")
    return result


def _previous_scalar(value: float) -> float:
    result = _finite_array(value, "previous steering")
    if result.ndim != 0 or abs(float(result)) > 1.0:
        raise SteeringAliasDiagnosticError("previous steering must be a scalar in [-1, 1]")
    return float(result)


def nominal_steering_delta(*, rate_per_s: float, frequency_hz: float) -> float:
    """The environment passes the nominal period, not the measured step duration."""

    delta = _positive_number(rate_per_s, "rate_per_s") / _positive_number(
        frequency_hz, "frequency_hz"
    )
    if not np.isfinite(delta) or delta <= 0.0:
        raise SteeringAliasDiagnosticError("nominal steering delta must be finite and positive")
    return delta


def native_project_steering(
    previous: ArrayLike,
    requested: ArrayLike,
    *,
    rate_per_s: float,
    frequency_hz: float,
) -> FloatArray:
    """Mirror ``ActionRateLimiter.apply`` without mutating the limiter's state."""

    previous_array = _finite_array(previous, "previous steering")
    requested_array = _finite_array(requested, "requested steering")
    if np.any(np.abs(previous_array) > 1.0):
        raise SteeringAliasDiagnosticError("previous steering must be in [-1, 1]")
    delta = nominal_steering_delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz)
    try:
        difference = np.clip(requested_array, -1.0, 1.0) - previous_array
    except ValueError as error:
        raise SteeringAliasDiagnosticError(
            "steering arrays must have broadcastable shapes"
        ) from error
    return np.asarray(
        np.clip(previous_array + np.clip(difference, -delta, delta), -1.0, 1.0),
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class SteeringCandidates:
    requested: FloatArray
    projected: FloatArray
    labels: tuple[str, ...]
    canonical_mask: NDArray[np.bool_]


def build_steering_candidates(
    previous: float,
    recorded: float,
    deterministic: float,
    stochastic: float,
    *,
    rate_per_s: float,
    frequency_hz: float,
    tolerance: float = 1e-6,
) -> SteeringCandidates:
    """Create paired requested/canonical probes and interior clipping-tail probes.

    Exact +/-1 endpoints are legitimate Q probes, but the caller must not use them as
    finite tanh-density probes. Duplicate requests remain explicit and are not counted as
    nontrivial aliases. Tail representatives are halfway into a nonempty clipping tail.
    """

    previous = _previous_scalar(previous)
    margin = _positive_number(tolerance, "tolerance")
    requests = _finite_array([recorded, deterministic, stochastic], "candidate steering")
    projected = native_project_steering(
        previous, requests, rate_per_s=rate_per_s, frequency_hz=frequency_hz
    )
    labels = ["recorded", "deterministic", "stochastic"]
    values = requests.tolist() + projected.tolist()
    labels.extend(f"canonical_{label}" for label in labels[:3])
    canonical = [False] * 3 + [True] * 3
    delta = nominal_steering_delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz)
    lower = max(-1.0, previous - delta)
    upper = min(1.0, previous + delta)
    for label, boundary, endpoint in (
        ("interior_lower_tail", lower, -1.0),
        ("interior_upper_tail", upper, 1.0),
    ):
        if abs(endpoint - boundary) > 2.0 * margin:
            representative = (boundary + endpoint) / 2.0
            values.extend([representative, float(native_project_steering(
                previous, representative, rate_per_s=rate_per_s, frequency_hz=frequency_hz
            ))])
            labels.extend([label, f"canonical_{label}"])
            canonical.extend([False, True])
    requested_array = np.asarray(values, dtype=np.float64)
    return SteeringCandidates(
        requested=requested_array,
        projected=native_project_steering(
            previous, requested_array, rate_per_s=rate_per_s, frequency_hz=frequency_hz
        ),
        labels=tuple(labels),
        canonical_mask=np.asarray(canonical, dtype=np.bool_),
    )


@dataclass(frozen=True, slots=True)
class SteeringAliasClass:
    indices: tuple[int, ...]
    projected_steering: float
    pedal_mode: int
    nontrivial: bool
    boundary_ambiguous: bool = False


def group_steering_aliases(
    previous: float,
    requested: ArrayLike,
    pedal_modes: ArrayLike,
    *,
    rate_per_s: float,
    frequency_hz: float,
    canonical_mask: ArrayLike | None = None,
    tolerance: float = 1e-6,
    boundary_margin: float = 1e-6,
) -> tuple[SteeringAliasClass, ...]:
    """Group one state's probes, never merging pedal modes or tolerance chains.

    Near-boundary raw requests are conservatively singletons, not alias evidence. An
    explicitly marked canonical request may lie at the boundary only when it is itself
    unchanged by the projector to floating-point arithmetic precision (not merely 1e-6).
    The caller must guarantee that equal pedal-mode labels mean equal full pedal actions;
    this is true for the pinned four binary modes with nominal pedal delta >= 1.
    """

    previous = _previous_scalar(previous)
    tol = _positive_number(tolerance, "tolerance")
    margin = _positive_number(boundary_margin, "boundary_margin")
    requests = _finite_array(requested, "requested steering")
    if requests.ndim != 1 or requests.size == 0:
        raise SteeringAliasDiagnosticError("requested steering must be a nonempty 1D array")
    modes = np.asarray(pedal_modes)
    if modes.shape != requests.shape or modes.dtype.kind not in "iu":
        raise SteeringAliasDiagnosticError("pedal modes must be a matching integer array")
    if np.any(modes < 0):
        raise SteeringAliasDiagnosticError("pedal modes must be non-negative")
    if canonical_mask is None:
        canonical = np.zeros(requests.shape, dtype=np.bool_)
    else:
        canonical = np.asarray(canonical_mask)
        if canonical.shape != requests.shape or canonical.dtype.kind != "b":
            raise SteeringAliasDiagnosticError("canonical mask must be a matching boolean array")
    projected = native_project_steering(
        previous, requests, rate_per_s=rate_per_s, frequency_hz=frequency_hz
    )
    arithmetic_tolerance = 16.0 * np.finfo(np.float64).eps
    if np.any(canonical & (np.abs(requests - projected) > arithmetic_tolerance)):
        raise SteeringAliasDiagnosticError(
            "canonical requests must be native-projector fixed points"
        )
    delta = nominal_steering_delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz)
    # A physical endpoint is not a clipping boundary when no nonempty tail exists.
    boundaries = tuple(value for value in (previous - delta, previous + delta) if -1 < value < 1)
    ambiguous = np.zeros(requests.shape, dtype=np.bool_)
    for boundary in boundaries:
        ambiguous |= np.abs(np.clip(requests, -1.0, 1.0) - boundary) <= margin
    ambiguous &= ~canonical
    groups: list[list[int]] = []
    for index in range(requests.size):
        if not ambiguous[index]:
            for group in groups:
                representative = group[0]
                if (
                    not ambiguous[representative]
                    and modes[index] == modes[representative]
                    and all(abs(projected[index] - projected[other]) <= tol for other in group)
                ):
                    group.append(index)
                    break
            else:
                groups.append([index])
        else:
            groups.append([index])
    return tuple(
        SteeringAliasClass(
            indices=tuple(group),
            projected_steering=float(projected[group[0]]),
            pedal_mode=int(modes[group[0]]),
            nontrivial=bool(len(group) > 1 and np.ptp(requests[group]) > tol),
            boundary_ambiguous=bool(ambiguous[group[0]]),
        )
        for group in groups
    )


def summarize_alias_q(
    classes: tuple[SteeringAliasClass, ...],
    q1: ArrayLike,
    q2: ArrayLike,
    *,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Describe twin quantile values without claiming a counterfactual driving gain.

    The actor's conservative score is min(mean(Q1), mean(Q2)), not mean(min(Q1,Q2)).
    Class-mean rankings here are only an explicitly labelled sensitivity diagnostic; they
    do not calibrate Q, modify actor optimization, or establish which physical action wins.
    """

    tol = _positive_number(tolerance, "tolerance")
    first = _finite_array(q1, "q1")
    second = _finite_array(q2, "q2")
    if first.ndim != 2 or first.shape != second.shape or min(first.shape, default=0) <= 0:
        raise SteeringAliasDiagnosticError(
            "twin Q arrays must have equal nonempty [candidate,Q] shape"
        )
    indices = [index for group in classes for index in group.indices]
    if sorted(indices) != list(range(first.shape[0])):
        raise SteeringAliasDiagnosticError(
            "alias classes must partition all candidate rows exactly"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        first_mean = first.mean(axis=1)
        second_mean = second.mean(axis=1)
    if not np.all(np.isfinite(first_mean)) or not np.all(np.isfinite(second_mean)):
        raise SteeringAliasDiagnosticError("twin Q means must be finite")
    conservative = np.minimum(first_mean, second_mean)
    rows: list[dict[str, Any]] = []
    for group in classes:
        selected = list(group.indices)
        rows.append({
            "indices": selected,
            "pedal_mode": group.pedal_mode,
            "projected_steering": group.projected_steering,
            "nontrivial_alias": group.nontrivial,
            "boundary_ambiguous": group.boundary_ambiguous,
            "q1_mean_spread": float(np.ptp(first_mean[selected])),
            "q2_mean_spread": float(np.ptp(second_mean[selected])),
            "conservative_mean_spread": float(np.ptp(conservative[selected])),
            "q1_quantile_vector_max_spread": float(np.ptp(first[selected], axis=0).max()),
            "q2_quantile_vector_max_spread": float(np.ptp(second[selected], axis=0).max()),
            "twin_mean_disagreement_max": float(
                np.abs(first_mean[selected] - second_mean[selected]).max()
            ),
            "diagnostic_class_average_conservative_mean": float(conservative[selected].mean()),
        })
    alias_rows = [row for row in rows if row["nontrivial_alias"]]
    genuine_gaps = [
        abs(
            rows[left]["diagnostic_class_average_conservative_mean"]
            - rows[right]["diagnostic_class_average_conservative_mean"]
        )
        for left, right in combinations(range(len(classes)), 2)
        if not classes[left].boundary_ambiguous and not classes[right].boundary_ambiguous
        and (
            classes[left].pedal_mode != classes[right].pedal_mode
            or abs(classes[left].projected_steering - classes[right].projected_steering) > tol
        )
    ]
    alias_gap = max((row["conservative_mean_spread"] for row in alias_rows), default=0.0)
    genuine_gap = max(genuine_gaps, default=0.0)
    raw_winner = int(np.argmax(conservative))
    raw_winner_class = next(
        index for index, group in enumerate(classes) if raw_winner in group.indices
    )
    collapsed_winner = int(np.argmax([
        row["diagnostic_class_average_conservative_mean"] for row in rows
    ]))
    return {
        "candidate_q1_means": first_mean.tolist(),
        "candidate_q2_means": second_mean.tolist(),
        "candidate_conservative_means": conservative.tolist(),
        "class_count": len(classes),
        "nontrivial_alias_class_count": len(alias_rows),
        "boundary_ambiguous_candidate_count": sum(
            len(group.indices) for group in classes if group.boundary_ambiguous
        ),
        "max_alias_conservative_mean_spread": alias_gap,
        "max_alias_q1_quantile_vector_spread": max(
            (row["q1_quantile_vector_max_spread"] for row in alias_rows), default=0.0
        ),
        "max_alias_q2_quantile_vector_spread": max(
            (row["q2_quantile_vector_max_spread"] for row in alias_rows), default=0.0
        ),
        "genuine_distinct_class_pair_count": len(genuine_gaps),
        "max_genuine_class_average_conservative_mean_gap": genuine_gap,
        "max_alias_to_genuine_gap_ratio": alias_gap / genuine_gap if genuine_gap > 0.0 else None,
        "twin_mean_disagreement_max": float(np.abs(first_mean - second_mean).max()),
        "raw_winner_candidate_index": raw_winner,
        "raw_winner_class_index": raw_winner_class,
        "diagnostic_class_average_winner_index": collapsed_winner,
        "diagnostic_winner_class_changed": raw_winner_class != collapsed_winner,
        "classes": rows,
    }
