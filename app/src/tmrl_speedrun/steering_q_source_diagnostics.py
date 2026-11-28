"""Pure source checks for a forward-only steering-alias critic diagnostic.

These helpers neither sample replay nor estimate counterfactual driving outcomes.
Recurrence uses a row's explicit one-step next observation, never adjacent replay
storage. Support is a descriptive nearest-neighbor heuristic in the caller's full,
already-normalized observation coordinates, not a confidence or correctness gate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from tmrl_speedrun.steering_q_alias import (
    SteeringAliasDiagnosticError,
    native_project_steering,
    nominal_steering_delta,
)

_RECURRENCE_TOLERANCE = 1e-6


class SteeringSourceDiagnosticError(ValueError):
    """A source recurrence or conditional-support diagnostic is ambiguous."""


def _float_array(value: ArrayLike, *, name: str, dimensions: int) -> NDArray[np.float64]:
    try:
        source = np.asarray(value)
        if source.dtype.kind != "f":
            raise SteeringSourceDiagnosticError(f"{name} must be a floating-point array")
        result = np.asarray(source, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise SteeringSourceDiagnosticError(
            f"{name} must be a finite floating-point array",
        ) from error
    if result.ndim != dimensions or not np.isfinite(result).all():
        raise SteeringSourceDiagnosticError(f"{name} must be a finite {dimensions}D array")
    return result


def _observations(value: ArrayLike, *, name: str) -> NDArray[np.float64]:
    result = _float_array(value, name=name, dimensions=2)
    if not all(result.shape):
        raise SteeringSourceDiagnosticError(f"{name} must have nonempty rows and coordinates")
    return result


def _previous_index(value: int, dimension: int) -> int:
    if type(value) is not int or not 0 <= value < dimension:
        raise SteeringSourceDiagnosticError("previous_steering_index must identify one coordinate")
    return value


def _previous_values(observations: NDArray[np.float64], index: int) -> NDArray[np.float64]:
    result = observations[:, index]
    if np.any(np.abs(result) > 1.0):
        raise SteeringSourceDiagnosticError("previous executed steering must be in [-1, 1]")
    return result


def _actions(value: ArrayLike, rows: int, *, name: str) -> NDArray[np.float64]:
    result = _float_array(value, name=name, dimensions=2)
    if result.shape != (rows, 3):
        raise SteeringSourceDiagnosticError(f"{name} must have shape ({rows}, 3)")
    if np.any(np.abs(result[:, 0]) > 1.0) or not np.isin(result[:, 1:], (0.0, 1.0)).all():
        raise SteeringSourceDiagnosticError(
            f"{name} must contain bounded steering and binary pedals",
        )
    return result


def _boolean_mask(value: ArrayLike, rows: int, *, name: str) -> NDArray[np.bool_]:
    result = np.asarray(value)
    if result.shape != (rows,) or result.dtype.kind != "b":
        raise SteeringSourceDiagnosticError(f"{name} must be an explicit matching boolean mask")
    return result


def _projection(
    previous: ArrayLike, requested: ArrayLike, *, rate_per_s: float, frequency_hz: float,
) -> NDArray[np.float64]:
    try:
        return native_project_steering(
            previous, requested, rate_per_s=rate_per_s, frequency_hz=frequency_hz,
        )
    except SteeringAliasDiagnosticError as error:
        raise SteeringSourceDiagnosticError(str(error)) from error


def _delta(*, rate_per_s: float, frequency_hz: float) -> float:
    try:
        return nominal_steering_delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz)
    except SteeringAliasDiagnosticError as error:
        raise SteeringSourceDiagnosticError(str(error)) from error


def _distribution(values: NDArray[np.float64]) -> dict[str, float | None]:
    if not values.size:
        return dict.fromkeys(("min", "median", "p90", "p95", "p99", "max", "mean"))
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def gaussian_steering_projection_mass(
    previous: ArrayLike,
    gaussian_mean: ArrayLike,
    gaussian_log_std: ArrayLike,
    *,
    rate_per_s: float,
    frequency_hz: float,
) -> dict[str, Any]:
    """Analytic limiter-boundary atom mass for an ideal tanh-Gaussian request.

    Inputs broadcast together, and log standard deviations must respect the native
    actor's [-20, 2] bounds. ``erfc`` gives both tails directly, avoiding cancellation
    in ``1 - CDF``. Exact +/-1 bounds never enter ``atanh`` or a log-density formula.
    This is *not* executed differential entropy: the clipped distribution has atoms.
    Float32 tanh rounding can introduce further endpoint atoms and is not modeled.
    """

    def finite_parameter(value: ArrayLike, name: str) -> NDArray[np.float64]:
        try:
            raw = np.asarray(value)
            if raw.dtype.kind not in "iuf":
                raise SteeringSourceDiagnosticError(f"{name} must contain finite real numbers")
            result = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise SteeringSourceDiagnosticError(
                f"{name} must contain finite real numbers",
            ) from error
        if not result.size or not np.isfinite(result).all():
            raise SteeringSourceDiagnosticError(f"{name} must contain finite real numbers")
        return result

    p = finite_parameter(previous, "previous steering")
    mean = finite_parameter(gaussian_mean, "gaussian mean")
    log_std = finite_parameter(gaussian_log_std, "gaussian log standard deviation")
    if np.any(np.abs(p) > 1.0):
        raise SteeringSourceDiagnosticError("previous executed steering must be in [-1, 1]")
    if np.any((log_std < -20.0) | (log_std > 2.0)):
        raise SteeringSourceDiagnosticError("gaussian log standard deviation must be in [-20, 2]")
    try:
        p, mean, log_std = np.broadcast_arrays(p, mean, log_std)
    except ValueError as error:
        raise SteeringSourceDiagnosticError("Gaussian projection inputs must broadcast") from error
    delta = _delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz)
    lower = np.maximum(-1.0, p - delta)
    upper = np.minimum(1.0, p + delta)
    std = np.exp(log_std)

    def tail_mass(bounds: NDArray[np.float64], *, lower_tail: bool) -> NDArray[np.float64]:
        result = np.zeros(bounds.shape, dtype=np.float64)
        result[bounds >= 1.0 if lower_tail else bounds <= -1.0] = 1.0
        interior_bounds = (bounds > -1.0) & (bounds < 1.0)
        with np.errstate(over="ignore", under="ignore", invalid="raise"):
            z = (np.arctanh(bounds[interior_bounds]) - mean[interior_bounds]) / (
                std[interior_bounds] * math.sqrt(2.0)
            )
        sign = -1.0 if lower_tail else 1.0
        result[interior_bounds] = np.fromiter(
            (0.5 * math.erfc(sign * float(value)) for value in z.flat),
            dtype=np.float64,
            count=z.size,
        ).reshape(z.shape)
        return result

    lower_mass = tail_mass(lower, lower_tail=True)
    upper_mass = tail_mass(upper, lower_tail=False)
    boundary_mass = np.clip(lower_mass + upper_mass, 0.0, 1.0)
    interior_mass = 1.0 - boundary_mass
    return {
        "kind": "ideal_tanh_gaussian_steering_projection_boundary_mass_v1",
        "broadcast_shape": list(p.shape),
        "previous_executed_steering": p.tolist(),
        "gaussian_mean": mean.tolist(),
        "gaussian_log_std": log_std.tolist(),
        "nominal_steering_delta": delta,
        "lower_executed_steering_boundary": lower.tolist(),
        "upper_executed_steering_boundary": upper.tolist(),
        "lower_boundary_atom_mass": lower_mass.tolist(),
        "upper_boundary_atom_mass": upper_mass.tolist(),
        "total_boundary_atom_mass": boundary_mass.tolist(),
        "interior_mass": interior_mass.tolist(),
        "total_boundary_atom_mass_distribution": _distribution(boundary_mass.reshape(-1)),
        "arithmetic_dtype": "float64",
        "density_or_log_density_evaluated_at_tanh_endpoints": False,
        "executed_differential_entropy_estimated": False,
        "ideal_real_valued_tanh_gaussian_float32_saturation_not_modeled": True,
        "native_controller_precision_not_recovered_from_stored_observations": True,
    }


def raw_one_step_recurrence(
    observations: ArrayLike,
    requested_actions: ArrayLike,
    next_observations: ArrayLike,
    n_steps: ArrayLike,
    *,
    previous_steering_index: int,
    rate_per_s: float,
    frequency_hz: float,
    valid_mask: ArrayLike,
    exclusion_reasons: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Compare known projection with explicitly linked raw next-observation state.

    All rows must declare ``n_steps == 1``, including excluded rows. The caller must
    explicitly exclude terminal/rebaseline/reset rows whose next observation cannot
    attest the held action. No terminal classification is inferred from row order.
    Float64 arithmetic does not recover native precision lost in float32 storage.
    """

    obs = _observations(observations, name="observations")
    next_obs = _observations(next_observations, name="next_observations")
    if obs.shape != next_obs.shape:
        raise SteeringSourceDiagnosticError("one-step observation shapes must match")
    count, dimension = obs.shape
    index = _previous_index(previous_steering_index, dimension)
    previous = _previous_values(obs, index)
    observed = _previous_values(next_obs, index)
    actions = _actions(requested_actions, count, name="requested_actions")
    steps = np.asarray(n_steps)
    if steps.shape != (count,) or steps.dtype.kind not in "iu" or np.any(steps != 1):
        raise SteeringSourceDiagnosticError("recurrence requires exclusively raw n_steps == 1")
    mask = _boolean_mask(valid_mask, count, name="valid_mask")
    if exclusion_reasons is None:
        reasons = [None if accepted else "caller_excluded" for accepted in mask]
    else:
        if len(exclusion_reasons) != count:
            raise SteeringSourceDiagnosticError("exclusion_reasons must match source rows")
        reasons = list(exclusion_reasons)
        for accepted, reason in zip(mask, reasons, strict=True):
            if (accepted and reason is not None) or (
                not accepted and (not isinstance(reason, str) or not reason.strip())
            ):
                raise SteeringSourceDiagnosticError("exclusion reasons must agree with valid_mask")
    predicted = _projection(
        previous, actions[:, 0], rate_per_s=rate_per_s, frequency_hz=frequency_hz,
    )
    errors = np.abs(predicted - observed)
    included = np.flatnonzero(mask)
    excluded = np.flatnonzero(~mask)
    mismatches = included[errors[included] > _RECURRENCE_TOLERANCE]
    return {
        "kind": "explicit_raw_one_step_previous_steering_recurrence_v1",
        "source_rows": count,
        "valid_rows": len(included),
        "excluded_rows": len(excluded),
        "valid_mask": mask.tolist(),
        "excluded": [
            {"row_index": int(row), "reason": reasons[int(row)]} for row in excluded
        ],
        "previous_steering_index": index,
        "nominal_steering_delta": _delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz),
        "tolerance": _RECURRENCE_TOLERANCE,
        "mismatch_rows": len(mismatches),
        "mismatch_row_indices": mismatches.tolist(),
        "absolute_error_distribution": _distribution(errors[included]),
        "rows": [
            {
                "row_index": int(row),
                "previous_executed_steering": float(previous[row]),
                "requested_steering": float(actions[row, 0]),
                "predicted_executed_steering": float(predicted[row]),
                "next_observed_previous_executed_steering": float(observed[row]),
                "absolute_error": float(errors[row]),
                "within_tolerance": bool(errors[row] <= _RECURRENCE_TOLERANCE),
            }
            for row in included
        ],
        "arithmetic_dtype": "float64",
        "observation_source_dtype": str(np.asarray(observations).dtype),
        "next_observation_source_dtype": str(np.asarray(next_observations).dtype),
        "native_controller_precision_not_recovered_from_stored_observations": True,
        "caller_exclusions_are_not_inferred_terminal_classification": True,
        "adjacent_storage_rows_used": False,
    }


def conditional_action_support(
    reference_observations: ArrayLike,
    reference_actions: ArrayLike,
    query_observations: ArrayLike,
    candidate_steering: ArrayLike,
    candidate_pedal_modes: ArrayLike,
    *,
    previous_steering_index: int,
    rate_per_s: float,
    frequency_hz: float,
    nearest_k: int = 8,
    query_reference_indices: ArrayLike | None = None,
    reference_eligible_mask: ArrayLike | None = None,
    compact_exclusions: bool = False,
) -> dict[str, Any]:
    """Describe same-pedal neighbors, excluding self and exact duplicate states.

    Candidate arrays have shape ``(queries, candidates)`` and modes are exactly
    coast/gas/brake/joint = 0/1/2/3. Neighbors are ranked by RMS distance over *all*
    supplied normalized observation coordinates, with source row index as tie-break.
    Repeated full-observation/full-requested-action reference rows retain their lowest
    eligible original row index. Same observations with different requests remain.
    Both candidate and neighbor requests are projected at the query's previous
    steering. Projecting a neighbor at its own previous steering would compare
    different-state actuator outcomes instead of same-state command equivalence.

    ``compact_exclusions`` changes only exclusion serialization. It omits each
    query's full excluded-index list; that list is reconstructable as the sorted
    union of global ineligible rows, global excluded duplicate-reference indices,
    the query's exact duplicate-observation rows, and its non-negative self index.
    The default retains the historical dictionary and field order exactly.
    """

    if type(compact_exclusions) is not bool:
        raise SteeringSourceDiagnosticError("compact_exclusions must be an explicit boolean")
    reference = _observations(reference_observations, name="reference_observations")
    queries = _observations(query_observations, name="query_observations")
    if reference.shape[1] != queries.shape[1]:
        raise SteeringSourceDiagnosticError("reference and query observation dimensions must match")
    reference_count, dimension = reference.shape
    query_count = len(queries)
    index = _previous_index(previous_steering_index, dimension)
    _previous_values(reference, index)
    previous = _previous_values(queries, index)
    actions = _actions(reference_actions, reference_count, name="reference_actions")
    candidates = _float_array(candidate_steering, name="candidate_steering", dimensions=2)
    if candidates.shape[0] != query_count or not candidates.shape[1]:
        raise SteeringSourceDiagnosticError(
            "candidate_steering must have matching nonempty queries",
        )
    if np.any(np.abs(candidates) > 1.0):
        raise SteeringSourceDiagnosticError("candidate steering must be in [-1, 1]")
    modes = np.asarray(candidate_pedal_modes)
    if modes.shape != candidates.shape or modes.dtype.kind not in "iu":
        raise SteeringSourceDiagnosticError("candidate_pedal_modes must be matching integer modes")
    if np.any((modes < 0) | (modes > 3)):
        raise SteeringSourceDiagnosticError("candidate pedal modes must be exactly 0, 1, 2 or 3")
    if type(nearest_k) is not int or not 1 <= nearest_k <= 8:
        raise SteeringSourceDiagnosticError("nearest_k must be an exact integer from 1 to 8")
    if query_reference_indices is None:
        selves = np.full(query_count, -1, dtype=np.int64)
    else:
        selves = np.asarray(query_reference_indices)
        if selves.shape != (query_count,) or selves.dtype.kind not in "iu":
            raise SteeringSourceDiagnosticError("query_reference_indices must be matching integers")
        if np.any((selves < -1) | (selves >= reference_count)):
            raise SteeringSourceDiagnosticError(
                "query reference index is outside the reference rows",
            )
    eligible = (
        np.ones(reference_count, dtype=np.bool_)
        if reference_eligible_mask is None
        else _boolean_mask(
            reference_eligible_mask, reference_count, name="reference_eligible_mask",
        )
    )
    eligible_indices = np.flatnonzero(eligible)
    deduplicated_eligible = np.zeros(reference_count, dtype=np.bool_)
    excluded_duplicates: list[dict[str, int]] = []
    if eligible_indices.size:
        _, first_positions, inverse = np.unique(
            np.concatenate((reference[eligible], actions[eligible]), axis=1),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        representative_indices = eligible_indices[first_positions]
        deduplicated_eligible[representative_indices] = True
        representative_for_position = representative_indices[inverse.reshape(-1)]
        excluded_duplicates = [
            {"excluded_row_index": int(row), "retained_row_index": int(representative)}
            for row, representative in zip(
                eligible_indices, representative_for_position, strict=True,
            )
            if row != representative
        ]
    reference_modes = actions[:, 1].astype(np.int64) + 2 * actions[:, 2].astype(np.int64)
    projected_candidates = _projection(
        previous[:, None], candidates, rate_per_s=rate_per_s, frequency_hz=frequency_hz,
    )
    query_reports = []
    for query_index, query in enumerate(queries):
        duplicates = np.all(reference == query, axis=1)
        self_mask = np.arange(reference_count) == selves[query_index]
        allowed = deduplicated_eligible & ~duplicates & ~self_mask
        try:
            with np.errstate(over="raise", invalid="raise"):
                differences = reference - query
                scale = np.max(np.abs(differences), axis=1)
                safe_scale = np.where(scale > 0.0, scale, 1.0)
                normalized = differences / safe_scale[:, None]
                rms = scale * np.sqrt(np.mean(normalized * normalized, axis=1))
        except FloatingPointError as error:
            raise SteeringSourceDiagnosticError(
                "full observation distance arithmetic must remain finite",
            ) from error
        if not np.isfinite(rms).all():
            raise SteeringSourceDiagnosticError("full observation distances must remain finite")
        neighbors_by_mode: dict[int, tuple[NDArray[np.int64], int]] = {}
        for mode in np.unique(modes[query_index]):
            same_mode = allowed & (reference_modes == mode)
            neighbor_indices = np.flatnonzero(same_mode)
            ordering = np.lexsort((neighbor_indices, rms[neighbor_indices]))
            neighbors_by_mode[int(mode)] = (
                neighbor_indices[ordering[:nearest_k]], int(same_mode.sum()),
            )
        candidate_reports = []
        for candidate_index, requested in enumerate(candidates[query_index]):
            mode = int(modes[query_index, candidate_index])
            neighbors, eligible_count = neighbors_by_mode[mode]
            neighbor_projected = _projection(
                previous[query_index], actions[neighbors, 0],
                rate_per_s=rate_per_s, frequency_hz=frequency_hz,
            )
            candidate_projected = projected_candidates[query_index, candidate_index]
            candidate_reports.append({
                "candidate_index": candidate_index,
                "requested_steering": float(requested),
                "projected_steering_at_query_previous": float(candidate_projected),
                "pedal_mode": mode,
                "eligible_same_mode_rows": eligible_count,
                "neighbors": [
                    {
                        "reference_row_index": int(row),
                        "full_normalized_observation_rms_distance": float(rms[row]),
                        "neighbor_requested_steering": float(actions[row, 0]),
                        "neighbor_projected_steering_at_query_previous": float(projected),
                        "absolute_requested_steering_distance": float(
                            abs(requested - actions[row, 0]),
                        ),
                        "absolute_projected_steering_distance_at_query_previous": float(
                            abs(candidate_projected - projected),
                        ),
                    }
                    for row, projected in zip(neighbors, neighbor_projected, strict=True)
                ],
            })
        query_reports.append({
            "query_index": query_index,
            "previous_executed_steering": float(previous[query_index]),
            "explicit_self_reference_row_index": int(selves[query_index]),
            "exact_duplicate_observation_row_indices": np.flatnonzero(duplicates).tolist(),
            **({} if compact_exclusions else {
                "excluded_reference_row_indices": np.flatnonzero(~allowed).tolist(),
            }),
            "candidates": candidate_reports,
        })
    result: dict[str, Any] = {
        "kind": "conditional_requested_action_support_heuristic_v1",
        "reference_rows": reference_count,
        "eligible_reference_rows_before_deduplication": int(eligible.sum()),
        "deduplicated_eligible_reference_rows": int(deduplicated_eligible.sum()),
        "excluded_duplicate_reference_rows": excluded_duplicates,
        "reference_deduplication_key": "exact full observation and full requested action",
        "reference_deduplication_retention": "lowest eligible original reference row index",
        "query_rows": query_count,
        "observation_dimension": dimension,
        "previous_steering_index": index,
        "nearest_k": nearest_k,
        "nominal_steering_delta": _delta(rate_per_s=rate_per_s, frequency_hz=frequency_hz),
        "queries": query_reports,
        "arithmetic_dtype": "float64",
        "observation_distance": "RMS over every supplied normalized observation coordinate",
        "same_pedal_mode_only": True,
        "self_and_all_exact_duplicate_observations_excluded": True,
        "repeated_other_reference_observation_action_pairs_deduplicated": True,
        "both_requested_commands_projected_at_query_previous_executed_steering": True,
        "neighbor_ordering": "observation RMS ascending, then original reference row index",
        "causal_confidence_or_support_thresholds_inferred": False,
        "counterfactual_driving_outcomes_estimated": False,
        "replay_or_rng_mutated": False,
        "native_controller_precision_not_recovered_from_stored_observations": True,
    }
    if compact_exclusions:
        result["exclusion_encoding"] = {
            "kind": "global_plus_query_identity_union_v1",
            "global_ineligible_reference_row_indices": np.flatnonzero(~eligible).tolist(),
            "global_duplicate_reference_rows_field": "excluded_duplicate_reference_rows",
            "global_duplicate_index_field": "excluded_row_index",
            "query_exact_observation_indices_field": "exact_duplicate_observation_row_indices",
            "query_self_index_field": "explicit_self_reference_row_index",
            "full_excluded_set_reconstruction": (
                "sorted unique union of global ineligible reference row indices, "
                "global duplicate excluded_row_index values, query exact observation "
                "duplicate row indices, and the query self index when non-negative"
            ),
        }
    return result
