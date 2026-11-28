"""Ordered, continuity-constrained projection onto map-derived centerline geometry."""

from __future__ import annotations

import csv
import re
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ProgressConfig
from tmrl_speedrun.protocol import map_uid_fingerprint

FloatArray = NDArray[np.float64]


class CenterlineError(ValueError):
    pass


_BOUND_METADATA_KEYS = frozenset(
    {
        "format",
        "map_uid",
        "map_uid_fingerprint",
        "map_sha256",
    }
)
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


@dataclass(frozen=True, slots=True)
class CenterlineIdentity:
    """Map identity embedded by the construction-only centerline builder."""

    map_uid: str
    map_uid_fingerprint: int
    map_sha256: str


def _parse_centerline_identity(
    metadata: dict[str, tuple[str, int]], source: Path
) -> CenterlineIdentity | None:
    present = _BOUND_METADATA_KEYS.intersection(metadata)
    if not present:
        return None
    missing = sorted(_BOUND_METADATA_KEYS - present)
    if missing:
        raise CenterlineError(
            f"{source}: incomplete bound centerline metadata; missing {', '.join(missing)}"
        )

    format_value, format_line = metadata["format"]
    if format_value != "tmrl-centerline-v1":
        raise CenterlineError(
            f"{source}:{format_line}: unsupported centerline format {format_value!r}"
        )

    map_uid, uid_line = metadata["map_uid"]
    if not map_uid:
        raise CenterlineError(f"{source}:{uid_line}: map_uid must not be empty")
    fingerprint_text, fingerprint_line = metadata["map_uid_fingerprint"]
    try:
        fingerprint = int(fingerprint_text)
    except ValueError as exc:
        raise CenterlineError(
            f"{source}:{fingerprint_line}: map_uid_fingerprint must be an integer"
        ) from exc
    if not 1 <= fingerprint <= 0xFFFFFF:
        raise CenterlineError(
            f"{source}:{fingerprint_line}: map_uid_fingerprint must be in [1, 16777215]"
        )
    calculated = map_uid_fingerprint(map_uid)
    if fingerprint != calculated:
        raise CenterlineError(
            f"{source}:{fingerprint_line}: map_uid_fingerprint {fingerprint} does not "
            f"match map_uid {map_uid!r} ({calculated})"
        )

    map_sha256, sha_line = metadata["map_sha256"]
    if _SHA256_PATTERN.fullmatch(map_sha256) is None:
        raise CenterlineError(
            f"{source}:{sha_line}: map_sha256 must contain exactly 64 hexadecimal digits"
        )
    return CenterlineIdentity(
        map_uid=map_uid,
        map_uid_fingerprint=fingerprint,
        map_sha256=map_sha256.lower(),
    )


@dataclass(frozen=True, slots=True)
class Projection:
    segment_index: int
    segment_fraction: float
    arc_length_m: float
    progress_fraction: float
    delta_m: float
    max_arc_length_m: float
    point: tuple[float, float, float]
    tangent: tuple[float, float, float]
    lateral_distance_m: float
    signed_lateral_m: float
    vertical_offset_m: float
    off_track: bool
    jump_rejected: bool
    checkpoint: int


class Centerline:
    def __init__(
        self,
        points: FloatArray,
        checkpoints: NDArray[np.int64],
        *,
        identity: CenterlineIdentity | None = None,
    ) -> None:
        points = np.asarray(points, dtype=np.float64)
        checkpoints = np.asarray(checkpoints, dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 2:
            raise CenterlineError("centerline requires at least two xyz points")
        if checkpoints.shape != (points.shape[0],):
            raise CenterlineError("one checkpoint label is required per centerline point")
        if not np.isfinite(points).all():
            raise CenterlineError("centerline contains non-finite coordinates")
        if (checkpoints < 0).any() or (np.diff(checkpoints) < 0).any():
            raise CenterlineError("checkpoint labels must be non-negative and non-decreasing")

        segments = np.diff(points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if (lengths <= 1e-6).any():
            indices = np.flatnonzero(lengths <= 1e-6).tolist()
            raise CenterlineError(f"duplicate/zero-length centerline segments at {indices}")

        self.points = points
        self.checkpoints = checkpoints
        self.segments = segments
        self.lengths = lengths
        self.tangents = segments / lengths[:, None]
        self.cumulative = np.concatenate((np.zeros(1), np.cumsum(lengths)))
        self.total_length_m = float(self.cumulative[-1])
        self.identity = identity

    @classmethod
    def from_csv(cls, path: str | Path) -> Centerline:
        source = Path(path)
        points: list[tuple[float, float, float]] = []
        checkpoints: list[int] = []
        metadata: dict[str, tuple[str, int]] = {}
        try:
            with source.open("r", newline="", encoding="utf-8-sig") as handle:
                for line_number, line in enumerate(handle, start=1):
                    stripped = line.strip()
                    if stripped.startswith("#"):
                        comment = stripped[1:].strip()
                        if "=" in comment:
                            key, value = (part.strip() for part in comment.split("=", 1))
                            if key in _BOUND_METADATA_KEYS:
                                if key in metadata:
                                    first_line = metadata[key][1]
                                    raise CenterlineError(
                                        f"{source}:{line_number}: duplicate {key} metadata "
                                        f"(first declared on line {first_line})"
                                    )
                                metadata[key] = (value, line_number)
                        continue
                    row = next(csv.reader([line]))
                    if not row or all(not cell.strip() for cell in row):
                        continue
                    if len(row) != 4:
                        raise CenterlineError(
                            f"{source}:{line_number}: expected x,y,z,checkpoint"
                        )
                    try:
                        x, y, z = (float(cell.strip()) for cell in row[:3])
                        checkpoint = int(row[3].strip())
                    except ValueError as exc:
                        raise CenterlineError(
                            f"{source}:{line_number}: invalid numeric value"
                        ) from exc
                    points.append((x, y, z))
                    checkpoints.append(checkpoint)
        except OSError as exc:
            raise CenterlineError(f"could not read centerline {source}: {exc}") from exc
        identity = _parse_centerline_identity(metadata, source)
        return cls(np.asarray(points), np.asarray(checkpoints), identity=identity)

    @property
    def segment_count(self) -> int:
        return len(self.lengths)

    @property
    def checkpoint_count(self) -> int:
        return int(self.checkpoints.max(initial=0))

    def sample(self, arc_length_m: float) -> tuple[FloatArray, FloatArray, int]:
        s = float(np.clip(arc_length_m, 0.0, self.total_length_m))
        index = min(
            int(np.searchsorted(self.cumulative, s, side="right") - 1),
            self.segment_count - 1,
        )
        fraction = (s - self.cumulative[index]) / self.lengths[index]
        point = self.points[index] + fraction * self.segments[index]
        return point, self.tangents[index], int(self.checkpoints[index])


def validate_live_map_binding(
    config: ProgressConfig,
    centerline: Centerline,
    telemetry_map_uid_fingerprint: int,
) -> CenterlineIdentity:
    """Fail closed unless config, geometry provenance, and rich telemetry name one map.

    This check is intended for the passive rich-telemetry baseline, before any controller
    action or automatic restart is issued. A zero configuration value deliberately marks
    offline/mock configurations as unbound and is never accepted for a live run.
    """

    expected = config.expected_map_uid_fingerprint
    if expected == 0:
        raise CenterlineError(
            "live map identity is unbound: progress.expected_map_uid_fingerprint must be nonzero"
        )
    if not 1 <= telemetry_map_uid_fingerprint <= 0xFFFFFF:
        raise CenterlineError(
            "rich telemetry did not provide a valid nonzero 24-bit map UID fingerprint"
        )
    if centerline.identity is None:
        raise CenterlineError("live centerline has no validated map identity metadata")
    if centerline.identity.map_uid_fingerprint != expected:
        raise CenterlineError(
            "configured map UID fingerprint does not match centerline provenance: "
            f"expected {expected}, centerline {centerline.identity.map_uid_fingerprint}"
        )
    if telemetry_map_uid_fingerprint != expected:
        raise CenterlineError(
            "live telemetry map UID fingerprint does not match configured geometry: "
            f"expected {expected}, observed {telemetry_map_uid_fingerprint}"
        )
    return centerline.identity


class OrderedProgressTracker:
    """Project locally, never globally, so spatially overlapping track sections cannot jump."""

    def __init__(self, centerline: Centerline, config: ProgressConfig) -> None:
        self.centerline = centerline
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.segment_index = 0
        self.arc_length_m = 0.0
        self.max_arc_length_m = 0.0
        self.checkpoint = 0
        self.initialized = False

    def rebaseline_same_race(
        self, position: tuple[float, float, float], checkpoint: int
    ) -> Projection:
        """Accept a new neutral baseline without forgetting the trusted track section.

        Recovery is not a race restart. Search only the previous local neighborhood and
        fail closed if its nearest projection cannot satisfy the normal continuity bounds.
        In particular, do not choose a worse, apparently eligible projection merely because
        the nearest one implies an unobserved jump. Preview on a copy so rejected evidence
        cannot corrupt the last trusted position or the physical race's maximum progress.
        """

        if not self.initialized:
            raise RuntimeError("same-race progress rebaseline requires a trusted projection")
        if checkpoint < self.checkpoint:
            raise RuntimeError("same-race progress rebaseline refused checkpoint regression")
        candidate = copy(self)
        # Keep segment_index and max_arc_length_m. This removes only the per-step filter
        # while finding the nearest LOCAL projection; the bounds are checked below.
        candidate.initialized = False
        projection = candidate.update(position, checkpoint)
        delta = projection.arc_length_m - self.arc_length_m
        if (
            delta > self.config.max_forward_jump_m
            or -delta > self.config.max_backward_jump_m
            or projection.off_track
        ):
            raise RuntimeError(
                "same-race progress rebaseline refused unprovable local continuity: "
                f"delta={delta:.3f}m, lateral={projection.lateral_distance_m:.3f}m"
            )
        self.segment_index = candidate.segment_index
        self.arc_length_m = candidate.arc_length_m
        self.max_arc_length_m = candidate.max_arc_length_m
        self.checkpoint = candidate.checkpoint
        return projection

    def _candidate_indices(self, checkpoint: int) -> NDArray[np.int64]:
        start = max(0, self.segment_index - self.config.search_window_behind)
        stop = min(
            self.centerline.segment_count,
            self.segment_index + self.config.search_window_ahead + 1,
        )
        indices = np.arange(start, stop, dtype=np.int64)
        labels = self.centerline.checkpoints[indices]
        # A reported checkpoint allows the segment leading into the next gate, but never an
        # arbitrary later section. The tolerance accommodates maps whose counter updates one
        # frame after crossing geometry.
        upper = checkpoint + 1 + self.config.checkpoint_regression_tolerance
        lower = max(0, checkpoint - self.config.checkpoint_regression_tolerance)
        gated = indices[(labels >= lower) & (labels <= upper)]
        return gated if len(gated) else indices

    def update(self, position: tuple[float, float, float], checkpoint: int) -> Projection:
        pos = np.asarray(position, dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("position must contain three finite coordinates")
        checkpoint = max(0, int(checkpoint))
        if checkpoint + self.config.checkpoint_regression_tolerance < self.checkpoint:
            checkpoint = self.checkpoint

        indices = self._candidate_indices(checkpoint)
        starts = self.centerline.points[indices]
        segments = self.centerline.segments[indices]
        lengths_sq = self.centerline.lengths[indices] ** 2
        fractions = np.einsum("ij,ij->i", pos - starts, segments) / lengths_sq
        fractions = np.clip(fractions, 0.0, 1.0)
        projected = starts + fractions[:, None] * segments
        distances_sq = np.einsum("ij,ij->i", pos - projected, pos - projected)
        arc_candidates = (
            self.centerline.cumulative[indices]
            + fractions * self.centerline.lengths[indices]
        )

        jump_rejected = False
        if self.initialized:
            eligible = (
                (arc_candidates - self.arc_length_m <= self.config.max_forward_jump_m)
                & (self.arc_length_m - arc_candidates <= self.config.max_backward_jump_m)
            )
            if eligible.any():
                eligible_positions = np.flatnonzero(eligible)
                local_choice = eligible_positions[int(np.argmin(distances_sq[eligible]))]
            else:
                jump_rejected = True
                # Preserve continuity on a corrupt/outlier frame instead of fabricating progress.
                point, tangent, label = self.centerline.sample(self.arc_length_m)
                offset = pos - point
                return self._projection(
                    self.segment_index,
                    (self.arc_length_m - self.centerline.cumulative[self.segment_index])
                    / self.centerline.lengths[self.segment_index],
                    self.arc_length_m,
                    0.0,
                    point,
                    tangent,
                    offset,
                    checkpoint=max(self.checkpoint, label),
                    jump_rejected=True,
                )
        else:
            local_choice = int(np.argmin(distances_sq))

        index = int(indices[local_choice])
        fraction = float(fractions[local_choice])
        arc = float(arc_candidates[local_choice])
        point = projected[local_choice]
        tangent = self.centerline.tangents[index]
        offset = pos - point
        delta = arc - self.arc_length_m if self.initialized else 0.0

        self.segment_index = index
        self.arc_length_m = arc
        self.max_arc_length_m = max(self.max_arc_length_m, arc)
        self.checkpoint = max(self.checkpoint, checkpoint)
        self.initialized = True
        return self._projection(
            index,
            fraction,
            arc,
            delta,
            point,
            tangent,
            offset,
            checkpoint=self.checkpoint,
            jump_rejected=jump_rejected,
        )

    def _projection(
        self,
        index: int,
        fraction: float,
        arc: float,
        delta: float,
        point: FloatArray,
        tangent: FloatArray,
        offset: FloatArray,
        *,
        checkpoint: int,
        jump_rejected: bool,
    ) -> Projection:
        up = np.asarray((0.0, 1.0, 0.0))
        left = np.cross(up, tangent)
        horizontal_norm = float(np.linalg.norm(left))
        signed_lateral = 0.0
        if horizontal_norm > 1e-6:
            signed_lateral = float(np.dot(offset, left / horizontal_norm))
        vertical = float(offset[1])
        lateral_distance = float(np.linalg.norm(offset))
        return Projection(
            segment_index=index,
            segment_fraction=float(fraction),
            arc_length_m=arc,
            progress_fraction=arc / self.centerline.total_length_m,
            delta_m=delta,
            max_arc_length_m=self.max_arc_length_m,
            point=(float(point[0]), float(point[1]), float(point[2])),
            tangent=(float(tangent[0]), float(tangent[1]), float(tangent[2])),
            lateral_distance_m=lateral_distance,
            signed_lateral_m=signed_lateral,
            vertical_offset_m=vertical,
            off_track=lateral_distance > self.config.max_lateral_distance_m,
            jump_rejected=jump_rejected,
            checkpoint=checkpoint,
        )
