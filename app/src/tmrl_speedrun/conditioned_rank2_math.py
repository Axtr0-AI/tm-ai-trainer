"""Deterministic numerical primitives for a distinct frozen rank-two readout.

No artifact, training, checkpoint or game admission lives here.  The caller must
pin the original source/panel and these recipe bytes before collecting fitness.
Panel bounds describe only the supplied own-gameplay observations, not new states.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any

import torch

_WIDTH = 64
_RANK = 2
_CHUNK = 1024
_VARIANCE_ABSOLUTE_FLOOR = 1e-12
_VARIANCE_RELATIVE_FLOOR = 1e-10
_CUTOFF_ABSOLUTE_GAP = 1e-12
_CUTOFF_RELATIVE_GAP = 1e-8
_MAX_CONDITION = 1e8
_PROJECTOR_ZERO_TOLERANCE = 1e-12
_PROJECTOR_PIVOT_TOLERANCE = 1e-10
_CERTIFICATE_TOLERANCE = 2e-8
_COMPILED_AFFINE_ERROR_TOLERANCE = 2e-5
_CAPS = (0.4, 3.0, 3.0, 3.0)

RECIPE: dict[str, Any] = {
    "algorithm": "centered_canonical_projector_rank2_symmetric_whitening_v1",
    "hidden_width": _WIDTH,
    "rank": _RANK,
    "observation_dim": 106,
    "hidden_chunk_rows": _CHUNK,
    "required_torch_threads": 1,
    "hidden_forward_dtype": "float32",
    "numerical_dtype": "float64",
    "covariance": "population_centered_two_pass_fixed_row_order",
    "eigensolver": "torch.linalg.eigh_cpu_float64_descending",
    "canonicalization": "projector_columns_lexicographic_two_pass_gram_schmidt",
    "sign": "positive_selected_coordinate",
    "projector_zero_tolerance": _PROJECTOR_ZERO_TOLERANCE,
    "projector_pivot_tolerance": _PROJECTOR_PIVOT_TOLERANCE,
    "variance_absolute_floor": _VARIANCE_ABSOLUTE_FLOOR,
    "variance_relative_floor": _VARIANCE_RELATIVE_FLOOR,
    "cutoff_absolute_gap": _CUTOFF_ABSOLUTE_GAP,
    "cutoff_relative_gap": _CUTOFF_RELATIVE_GAP,
    "max_projected_condition": _MAX_CONDITION,
    "whitening": "full_projected_covariance_unique_symmetric_inverse_square_root",
    "certificate_tolerance": _CERTIFICATE_TOLERANCE,
    "raw_head_order": ["steering_mean", "raw_gas", "raw_brake", "joint_residual"],
    "raw_head_panel_caps": list(_CAPS),
    "row_scaling": "caps_divided_by_max_panel_projection_l2",
    "coefficient_shape": [4, 2],
    "coefficient_global_l2_max": 1.0,
    "compilation": "immutable_float32_base_plus_float64_delta_then_one_float32_cast",
    "compiled_affine_error_tolerance": _COMPILED_AFFINE_ERROR_TOLERANCE,
    "compiled_affine_error_scope": "coefficient_quantization_only_not_float32_matmul",
    "panel_bounds_are_global": False,
}


class Rank2NumericalError(ValueError):
    """A finite, nondegenerate, reproducible rank-two readout cannot be proved."""


def _one_thread() -> None:
    if torch.get_num_threads() != 1:
        raise Rank2NumericalError("rank2 math requires exactly one Torch thread")


def _tensor(value: Any, shape: tuple[int, ...], label: str) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.device.type != "cpu"
        or value.dtype != torch.float64
        or tuple(value.shape) != shape
        or value.requires_grad
        or not bool(torch.isfinite(value).all())
    ):
        raise Rank2NumericalError(f"{label} requires a finite detached CPU float64{shape}")
    return value


def _near(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    if not torch.allclose(
        actual, expected, rtol=_CERTIFICATE_TOLERANCE, atol=_CERTIFICATE_TOLERANCE,
    ):
        raise Rank2NumericalError(f"rank2 {label} certificate differs")


def hidden_panel(policy: Any, observations: Any) -> torch.Tensor:
    """Read the unchanged frozen CPU trunk in float32, preserving row order.

    The caller controls thread count.  This helper neither changes it nor exposes
    an optimizer, a sampling surface, or a persistent feature cache.
    """
    _one_thread()
    if (
        getattr(policy, "observation_dim", None) != 106
        or getattr(policy, "parameters_frozen", None) is not True
        or getattr(getattr(policy, "actor", None), "training", None) is not False
        or not callable(getattr(policy, "require_unchanged", None))
    ):
        raise Rank2NumericalError("hidden panel requires the frozen 106-dimensional CPU actor")
    before = policy.require_unchanged()
    try:
        try:
            panel = torch.as_tensor(observations)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise Rank2NumericalError("observation panel cannot be decoded") from exc
        if (
            panel.device.type != "cpu" or panel.dtype != torch.float32
            or panel.ndim != 2 or panel.shape[0] < 3 or panel.shape[1] != 106
            or panel.requires_grad or not bool(torch.isfinite(panel).all())
            or bool((panel.abs() > 5.0).any())
        ):
            raise Rank2NumericalError("observations require finite normalized CPU float32[N,106]")
        if any(
            parameter.device.type != "cpu" or parameter.dtype != torch.float32
            or parameter.requires_grad or parameter.grad is not None
            for parameter in policy.actor.parameters()
        ):
            raise Rank2NumericalError("hidden trunk is not entirely frozen CPU float32")
        rows = []
        with torch.inference_mode():
            for start in range(0, len(panel), _CHUNK):
                hidden = policy.actor.trunk(panel[start : start + _CHUNK])
                if (
                    not isinstance(hidden, torch.Tensor) or hidden.device.type != "cpu"
                    or hidden.dtype != torch.float32
                    or tuple(hidden.shape) != (min(_CHUNK, len(panel) - start), _WIDTH)
                    or not bool(torch.isfinite(hidden).all())
                ):
                    raise Rank2NumericalError("frozen trunk produced invalid float32 hidden rows")
                rows.append(hidden.detach().clone().to(dtype=torch.float64))
        return torch.cat(rows, dim=0)
    finally:
        if policy.require_unchanged() != before:
            raise Rank2NumericalError("frozen actor changed during hidden-panel construction")


def _canonical_projector_basis(projector: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
    """Canonicalize a separated two-dimensional subspace, not individual eigenvectors."""
    _tensor(projector, (_WIDTH, _WIDTH), "projector")
    _near(projector, projector.T, "symmetric projector")
    _near(projector @ projector, projector, "idempotent projector")
    columns: list[torch.Tensor] = []
    pivots: list[int] = []
    for index in range(_WIDTH):
        candidate = projector[:, index].clone()
        for _ in range(2):
            for previous in columns:
                candidate -= previous * torch.dot(previous, candidate)
        norm = float(torch.linalg.vector_norm(candidate))
        if norm <= _PROJECTOR_ZERO_TOLERANCE:
            continue
        if norm < _PROJECTOR_PIVOT_TOLERANCE:
            raise Rank2NumericalError("ambiguous canonical projector pivot")
        candidate /= norm
        if abs(float(candidate[index])) < _PROJECTOR_PIVOT_TOLERANCE:
            raise Rank2NumericalError("ambiguous canonical projector sign")
        if float(candidate[index]) < 0:
            candidate.neg_()
        columns.append(candidate)
        pivots.append(index)
        if len(columns) == _RANK:
            result = torch.stack(columns, dim=1)
            _near(result.T @ result, torch.eye(_RANK, dtype=torch.float64), "orthonormal basis")
            _near(result @ result.T, projector, "canonical subspace")
            return result, pivots
    raise Rank2NumericalError("projector has fewer than two canonical directions")


def _inverse_sqrt(projected: torch.Tensor) -> torch.Tensor:
    """Use the complete 2x2 SPD covariance after canonical rotation."""
    _tensor(projected, (_RANK, _RANK), "projected covariance")
    _near(projected, projected.T, "symmetric projected covariance")
    try:
        values, vectors = torch.linalg.eigh(projected)
    except RuntimeError as exc:
        raise Rank2NumericalError("projected covariance eigensolver failed") from exc
    minimum, maximum = float(values[0]), float(values[-1])
    if (
        minimum <= _VARIANCE_ABSOLUTE_FLOOR or not math.isfinite(maximum)
        or maximum / minimum > _MAX_CONDITION
    ):
        raise Rank2NumericalError("projected covariance is singular or ill-conditioned")
    inverse = (vectors * values.rsqrt().unsqueeze(0)) @ vectors.T
    _near(inverse @ projected @ inverse, torch.eye(_RANK, dtype=torch.float64), "SPD whitening")
    return _tensor(inverse, (_RANK, _RANK), "SPD inverse square root")


def build_rank2_basis(hidden: torch.Tensor) -> dict[str, Any]:
    """Build a fixed, outcome-free basis from already frozen own hidden features."""
    _one_thread()
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2 or hidden.shape[0] < 3:
        raise Rank2NumericalError("hidden panel requires at least three rows")
    _tensor(hidden, (len(hidden), _WIDTH), "hidden panel")
    mean = hidden.mean(dim=0)
    centered = hidden - mean
    covariance = centered.T @ centered / len(hidden)
    covariance = (covariance + covariance.T) * 0.5
    if not bool(torch.isfinite(covariance).all()):
        raise Rank2NumericalError("hidden covariance overflowed")
    try:
        values, vectors = torch.linalg.eigh(covariance)
    except RuntimeError as exc:
        raise Rank2NumericalError("hidden covariance eigensolver failed") from exc
    values, vectors = values.flip(0), vectors.flip(1)
    maximum, second, third = (float(values[i]) for i in range(3))
    floor = max(_VARIANCE_ABSOLUTE_FLOOR, maximum * _VARIANCE_RELATIVE_FLOOR)
    cutoff = max(_CUTOFF_ABSOLUTE_GAP, maximum * _CUTOFF_RELATIVE_GAP)
    if maximum <= floor or second <= floor or maximum / second > _MAX_CONDITION:
        raise Rank2NumericalError("hidden panel has insufficient nondegenerate rank2 variance")
    if second - third <= cutoff:
        raise Rank2NumericalError("rank2 cutoff eigenvalue gap is ambiguous")
    if float(values[-1]) < -floor:
        raise Rank2NumericalError("hidden covariance is not positive semidefinite")
    projector = vectors[:, :_RANK] @ vectors[:, :_RANK].T
    canonical, pivots = _canonical_projector_basis(projector)
    projected = canonical.T @ covariance @ canonical
    projected = (projected + projected.T) * 0.5
    scaled = canonical @ _inverse_sqrt(projected)
    projections = centered @ scaled
    maximum_projection = float(torch.linalg.vector_norm(projections, dim=1).max())
    if not math.isfinite(maximum_projection) or maximum_projection <= 0:
        raise Rank2NumericalError("rank2 panel projection is nonfinite or empty")
    return {
        "recipe": copy.deepcopy(RECIPE),
        "mean": mean.clone(),
        "covariance": covariance.clone(),
        "canonical_basis": canonical.clone(),
        "scaled_basis": scaled.clone(),
        "eigenvalues": values.clone(),
        "projected_covariance": projected.clone(),
        "panel_max_projection_norm": maximum_projection,
        "row_scales": torch.tensor(_CAPS, dtype=torch.float64) / maximum_projection,
        "panel_hidden_abs_max": hidden.abs().amax(dim=0).clone(),
        "row_count": len(hidden),
        "canonical_pivots": pivots,
        "torch_runtime_version": str(torch.__version__),
    }


def _validated_basis(basis: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(basis, Mapping) or basis.get("recipe") != RECIPE:
        raise Rank2NumericalError("rank2 numerical recipe differs")
    mean = _tensor(basis.get("mean"), (_WIDTH,), "hidden mean")
    covariance = _tensor(basis.get("covariance"), (_WIDTH, _WIDTH), "covariance")
    canonical = _tensor(basis.get("canonical_basis"), (_WIDTH, _RANK), "canonical basis")
    scaled = _tensor(basis.get("scaled_basis"), (_WIDTH, _RANK), "scaled basis")
    projected = _tensor(basis.get("projected_covariance"), (_RANK, _RANK), "projected covariance")
    scales = _tensor(basis.get("row_scales"), (4,), "row scales")
    maximum = basis.get("panel_max_projection_norm")
    if type(maximum) is not float or not math.isfinite(maximum) or maximum <= 0:
        raise Rank2NumericalError("invalid panel maximum projection norm")
    if not torch.equal(scales, torch.tensor(_CAPS, dtype=torch.float64) / maximum):
        raise Rank2NumericalError("rank2 row scales differ from the fixed panel caps")
    _near(canonical.T @ canonical, torch.eye(_RANK, dtype=torch.float64), "canonical orthogonality")
    _near(projected, canonical.T @ covariance @ canonical, "projected covariance")
    _near(scaled, canonical @ _inverse_sqrt(projected), "scaled-basis reconstruction")
    _near(
        scaled.T @ covariance @ scaled, torch.eye(_RANK, dtype=torch.float64),
        "whitened covariance",
    )
    return mean, scaled, scales


def compile_rank2_actor(
    base_actor: Mapping[str, torch.Tensor], basis: Mapping[str, Any], coefficients: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compile bounded coefficients into original head coordinates, never a new network.

    The compact panel maximum bounds the *ideal* centered float64 perturbation.
    The additional error bound covers coefficient-to-float32-parameter rounding
    only.  The caller must independently measure actual float32 F.linear panel
    differences; that operation's accumulation error is not certified here.
    """
    _one_thread()
    mean, scaled, scales = _validated_basis(basis)
    _tensor(coefficients, (4, _RANK), "coefficients")
    if float(torch.linalg.vector_norm(coefficients)) > 1.0:
        raise Rank2NumericalError("rank2 coefficient global L2 exceeds one")
    if not isinstance(base_actor, Mapping) or not base_actor:
        raise Rank2NumericalError("rank2 base actor is empty")
    if any(
        type(name) is not str or not isinstance(value, torch.Tensor)
        or value.device.type != "cpu" or value.dtype != torch.float32 or value.requires_grad
        or not bool(torch.isfinite(value).all())
        for name, value in base_actor.items()
    ):
        raise Rank2NumericalError("base actor requires finite CPU float32 tensors")
    heads = (("steering_head", 0, 2), ("pedal_logits", 1, 4),
             ("pedal_logits", 2, 4), ("joint_head", 0, 1))
    for name, _row, rows in heads:
        if (
            name + ".weight" not in base_actor or name + ".bias" not in base_actor
            or tuple(base_actor[name + ".weight"].shape) != (rows, _WIDTH)
            or tuple(base_actor[name + ".bias"].shape) != (rows,)
        ):
            raise Rank2NumericalError("base actor head layout differs")
    maxima = _tensor(basis.get("panel_hidden_abs_max"), (_WIDTH,), "panel hidden absolute maximum")
    if bool((maxima < 0).any()):
        raise Rank2NumericalError("panel hidden absolute maximum is negative")
    result = {name: value.detach().clone() for name, value in base_actor.items()}
    if not bool(torch.count_nonzero(coefficients)):
        return result
    amplitudes = coefficients * scales[:, None]
    delta_weight = amplitudes @ scaled.T
    delta_bias = -(delta_weight @ mean)
    if not bool(torch.isfinite(delta_weight).all()) or not bool(torch.isfinite(delta_bias).all()):
        raise Rank2NumericalError("rank2 head delta overflowed")
    for index, (name, row, _rows) in enumerate(heads):
        old_weight, old_bias = base_actor[name + ".weight"][row], base_actor[name + ".bias"][row]
        new_weight = (old_weight.double() + delta_weight[index]).float()
        new_bias = (old_bias.double() + delta_bias[index]).float()
        if not bool(torch.isfinite(new_weight).all()) or not bool(torch.isfinite(new_bias)):
            raise Rank2NumericalError("compiled float32 head overflowed")
        weight_error = new_weight.double() - old_weight.double() - delta_weight[index]
        bias_error = new_bias.double() - old_bias.double() - delta_bias[index]
        affine_error_bound = float(weight_error.abs() @ maxima + bias_error.abs())
        if (
            not math.isfinite(affine_error_bound)
            or affine_error_bound > _COMPILED_AFFINE_ERROR_TOLERANCE
        ):
            raise Rank2NumericalError("float32 compiled-affine cancellation exceeds tolerance")
        result[name + ".weight"][row].copy_(new_weight)
        result[name + ".bias"][row].copy_(new_bias)
    return result
