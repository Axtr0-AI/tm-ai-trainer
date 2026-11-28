"""Opt-in, stateless append-only geometry for a separately identified experiment.

This codec never builds, widens, or relabels a legacy observation history. Callers must
first supply the original float32 observation and its exact specification. Both arms
validate and calculate the same current-frame geometry; the control masks only the
new tail. Numerical validation here does not replace map/progress or control safety.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import pairwise
from numbers import Real
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.observation import ObservationSpec
from tmrl_speedrun.progress import Centerline, Projection
from tmrl_speedrun.types import RacePhase, TelemetryFrame

GeometryPreviewArm = Literal["zero_control", "geometry_treatment"]
GEOMETRY_PREVIEW_LAYOUT_ID = "append_only_current_body_local_geometry_v1"
GEOMETRY_PREVIEW_SCHEMA_VERSION = 1


class GeometryPreviewError(ValueError):
    """An explicit preview input or layout cannot be validated."""


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise GeometryPreviewError(f"{name} must be a finite real number, not a boolean")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GeometryPreviewError(f"{name} cannot be represented as a finite float") from exc
    if not math.isfinite(result):
        raise GeometryPreviewError(f"{name} must be finite")
    return result


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> None:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise GeometryPreviewError(f"{name} must be an integer in the permitted range")


def _vector(value: object, name: str) -> NDArray[np.float64]:
    if isinstance(value, tuple):
        if len(value) != 3:
            raise GeometryPreviewError(f"{name} must contain exactly three coordinates")
        coordinates = value
    elif type(value) is np.ndarray and value.shape == (3,):
        coordinates = tuple(value)
    else:
        raise GeometryPreviewError(f"{name} must be a three-coordinate tuple or array")
    return np.asarray([_real(item, name) for item in coordinates], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class GeometryPreviewSpec:
    """New layout/arm identity; the supplied legacy names remain an exact prefix."""

    legacy_names: tuple[str, ...]
    distances_m: tuple[float, ...]
    arm: GeometryPreviewArm

    def __post_init__(self) -> None:
        if type(self.legacy_names) is not tuple or not self.legacy_names or any(
            type(name) is not str or not name for name in self.legacy_names
        ) or len(set(self.legacy_names)) != len(self.legacy_names):
            raise GeometryPreviewError("legacy names must be a nonempty tuple of unique strings")
        if type(self.arm) is not str or self.arm not in {"zero_control", "geometry_treatment"}:
            raise GeometryPreviewError("unknown geometry preview arm")
        if type(self.distances_m) is not tuple or not self.distances_m:
            raise GeometryPreviewError("preview distances must be a nonempty tuple")
        distances = tuple(_real(value, "preview distance") for value in self.distances_m)
        if any(value <= 0 for value in distances) or any(
            later <= earlier for earlier, later in pairwise(distances)
        ):
            raise GeometryPreviewError("preview distances must be positive, sorted, and unique")
        object.__setattr__(self, "distances_m", distances)
        if set(self.legacy_names).intersection(self.tail_names):
            raise GeometryPreviewError("new preview names collide with the legacy prefix")

    @property
    def legacy_dimension(self) -> int:
        return len(self.legacy_names)

    @property
    def tail_names(self) -> tuple[str, ...]:
        return tuple(
            f"preview_now/lookahead_{distance:.17g}m_{axis}"
            for distance in self.distances_m
            for axis in ("left", "up", "forward")
        )

    @property
    def names(self) -> tuple[str, ...]:
        return self.legacy_names + self.tail_names

    @property
    def dimension(self) -> int:
        return self.legacy_dimension + len(self.tail_names)

    def layout_identity(self) -> dict[str, Any]:
        """Return independent schema metadata, identical between the two arms."""

        return {
            "schema_version": GEOMETRY_PREVIEW_SCHEMA_VERSION,
            "layout_id": GEOMETRY_PREVIEW_LAYOUT_ID,
            "legacy_names": list(self.legacy_names),
            "tail_names": list(self.tail_names),
            "legacy_dimension": self.legacy_dimension,
            "dimension": self.dimension,
            "distances_m": list(self.distances_m),
            "tail_history": "current_frame_only",
            "basis_order": ["left", "up", "forward"],
            "normalization": "body_local_displacement_divided_by_distance_m",
            "clip": [-5.0, 5.0],
            "dtype": "float32",
        }

    @property
    def layout_sha256(self) -> str:
        content = json.dumps(
            self.layout_identity(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(content).hexdigest()

    def identity(self) -> dict[str, Any]:
        """The explicit arm mask is part of identity, not historical observation metadata."""

        return {
            **self.layout_identity(),
            "layout_sha256": self.layout_sha256,
            "arm": self.arm,
            "tail_mask": "all_zero" if self.arm == "zero_control" else "unmasked",
        }


def _validate_frame(frame: TelemetryFrame) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not isinstance(frame, TelemetryFrame) or type(frame.protocol) is not str or (
        frame.protocol != "v1" or frame.valid is not True or type(frame.finished) is not bool
    ):
        raise GeometryPreviewError("preview requires valid rich v1 telemetry")
    for name, minimum, maximum in (
        ("sequence", 0, 0xFFFFFFFF), ("plugin_time_ms", 0, 0xFFFFFFFF),
        ("session_id", 0, 0xFFFFFFFF), ("race_time_ms", 1, 86_400_000),
        ("race_state", 0, 11), ("spawn_status", 0, 2),
        ("map_uid_fingerprint", 0, 0xFFFFFF), ("start_time_ms", 0, 0x7FFFFFFF),
        ("respawns", 0, None), ("receive_generation", 0, None),
        ("received_monotonic_ns", 0, None),
    ):
        _integer(getattr(frame, name), name, minimum, maximum)
    if frame.race_phase not in {RacePhase.ACTIVE, RacePhase.FINISHED} or (
        frame.finished and frame.race_state != 11
    ):
        raise GeometryPreviewError("preview requires ACTIVE or valid FINISHED telemetry")
    position = _vector(frame.position, "position")
    basis = np.stack([_vector(getattr(frame, name), name) for name in ("left", "up", "forward")])
    with np.errstate(over="ignore", invalid="ignore"):
        gram = basis @ basis.T
    if not np.isfinite(gram).all() or not np.allclose(gram, np.eye(3), rtol=0.0, atol=0.001):
        raise GeometryPreviewError("body basis must be finite, unit length, and orthogonal")
    return position, basis


def _validate_projection(projection: Projection, centerline: Centerline) -> float:
    if not isinstance(projection, Projection) or not isinstance(centerline, Centerline):
        raise GeometryPreviewError("preview requires a Projection and Centerline")
    total_length = _real(centerline.total_length_m, "centerline length")
    if total_length <= 0:
        raise GeometryPreviewError("centerline length must be positive")
    _integer(projection.segment_index, "segment_index", 0, centerline.segment_count - 1)
    _integer(projection.checkpoint, "checkpoint", 0)
    if type(projection.off_track) is not bool or type(projection.jump_rejected) is not bool:
        raise GeometryPreviewError("projection status flags must be booleans")
    scalars = {
        name: _real(getattr(projection, name), name)
        for name in (
            "segment_fraction", "arc_length_m", "progress_fraction", "delta_m",
            "max_arc_length_m", "lateral_distance_m", "signed_lateral_m", "vertical_offset_m",
        )
    }
    if not 0 <= scalars["segment_fraction"] <= 1 or not 0 <= scalars["progress_fraction"] <= 1:
        raise GeometryPreviewError("projection fractions must be in [0, 1]")
    arc = scalars["arc_length_m"]
    if not 0 <= arc <= scalars["max_arc_length_m"] <= total_length:
        raise GeometryPreviewError("projection arc/max arc must lie within the centerline")
    if scalars["lateral_distance_m"] < 0:
        raise GeometryPreviewError("projection lateral distance must be nonnegative")
    _vector(projection.point, "projection point")
    _vector(projection.tangent, "projection tangent")
    return arc


@dataclass(frozen=True, slots=True, init=False)
class GeometryPreviewCodec:
    """Pure composition; no history, tracker, learner, RNG, or controller state."""

    spec: GeometryPreviewSpec

    def __init__(
        self,
        legacy_spec: ObservationSpec,
        *,
        arm: GeometryPreviewArm,
        distances_m: tuple[float, ...] = (120.0, 180.0),
    ) -> None:
        if type(legacy_spec) is not ObservationSpec:
            raise GeometryPreviewError("legacy specification must be an ObservationSpec")
        object.__setattr__(self, "spec", GeometryPreviewSpec(legacy_spec.names, distances_m, arm))

    def append(
        self,
        legacy_observation: NDArray[np.float32],
        *,
        frame: TelemetryFrame,
        projection: Projection,
        centerline: Centerline,
    ) -> NDArray[np.float32]:
        if type(legacy_observation) is not np.ndarray or legacy_observation.dtype != np.float32:
            raise GeometryPreviewError("legacy prefix must already be a float32 array")
        if legacy_observation.shape != (self.spec.legacy_dimension,):
            raise GeometryPreviewError("legacy prefix dimension does not match its specification")
        if not np.isfinite(legacy_observation).all():
            raise GeometryPreviewError("legacy prefix contains non-finite values")
        position, basis = _validate_frame(frame)
        arc = _validate_projection(projection, centerline)
        values: list[float] = []
        for distance in self.spec.distances_m:
            sample_arc = arc + distance
            if not math.isfinite(sample_arc):
                raise GeometryPreviewError("preview sample arc overflowed")
            try:
                sample = centerline.sample(sample_arc)
            except (TypeError, ValueError, OverflowError, IndexError) as exc:
                raise GeometryPreviewError("centerline preview sampling failed") from exc
            if type(sample) is not tuple or len(sample) != 3:
                raise GeometryPreviewError(
                    "centerline sample must contain point, tangent, checkpoint"
                )
            point = _vector(sample[0], "sampled point")
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                local = (basis @ (point - position)) / distance
                stored = local.astype(np.float32)
            if not np.isfinite(local).all() or not np.isfinite(stored).all():
                raise GeometryPreviewError("preview geometry overflowed or became non-finite")
            values.extend(float(value) for value in stored)
        tail = np.asarray(values, dtype=np.float32)
        np.clip(tail, -5.0, 5.0, out=tail)
        if self.spec.arm == "zero_control":
            tail.fill(0.0)
        # Concatenation copies the prefix without arithmetic or shared storage.
        return np.concatenate((legacy_observation, tail), dtype=np.float32)
