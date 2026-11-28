"""Opt-in transactional composition around the unchanged legacy observation builder.

This is not an environment factory or telemetry authentication. The caller still owns
same-frame/progress/map admission. Every newly constructed pipeline, including
``_Pipeline.preview_same_race_rebaseline``, needs the same explicit observation factory;
replacing just the initial observations is insufficient.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ObservationConfig
from tmrl_speedrun.geometry_preview import (
    GeometryPreviewCodec,
    GeometryPreviewError,
    GeometryPreviewSpec,
)
from tmrl_speedrun.observation import ObservationBuilder, ObservationSpec
from tmrl_speedrun.progress import Centerline, Projection
from tmrl_speedrun.types import Action, TelemetryFrame


def _stage_legacy(builder: ObservationBuilder) -> ObservationBuilder:
    """Copy temporal arrays, preserving exact shared dependencies and frame provenance."""

    return deepcopy(builder, {
        id(builder.config): builder.config,
        id(builder.centerline): builder.centerline,
        id(builder.spec): builder.spec,
        id(builder._previous_race_frame): builder._previous_race_frame,
    })


class GeometryPreviewObservationBuilder:
    """Privately owned legacy temporal state plus a validated current-only preview tail."""

    def __init__(self, legacy_builder: ObservationBuilder, *, codec: GeometryPreviewCodec) -> None:
        if type(legacy_builder) is not ObservationBuilder or (
            type(codec) is not GeometryPreviewCodec
        ):
            raise GeometryPreviewError(
                "preview adapter requires an actual legacy builder and codec"
            )
        selector = legacy_builder.config.geometry_preview
        expected = ObservationBuilder(
            legacy_builder.config, legacy_builder.centerline,
            preview_prefix_only=selector != "disabled",
        ).spec
        if codec.spec.legacy_dimension != 106 or codec.spec.dimension != 112 or (
            codec.spec.distances_m != (120.0, 180.0)
            or codec.spec.legacy_names != expected.names
            or legacy_builder.spec.names != expected.names
        ):
            raise GeometryPreviewError(
                "preview adapter requires the exact matching legacy106 layout"
            )
        if selector != "disabled" and codec.spec.arm != {
            "zero_control_v1": "zero_control", "geometry_treatment_v1": "geometry_treatment",
        }[selector]:
            raise GeometryPreviewError(
                "preview codec arm conflicts with the versioned configuration"
            )
        self._legacy = _stage_legacy(legacy_builder)
        self._codec = codec
        self._spec = ObservationSpec(codec.spec.names)

    @property
    def spec(self) -> ObservationSpec:
        return self._spec

    @property
    def legacy_spec(self) -> ObservationSpec:
        return self._legacy.spec

    @property
    def codec(self) -> GeometryPreviewCodec:
        return self._codec

    @property
    def preview_spec(self) -> GeometryPreviewSpec:
        return self._codec.spec

    @property
    def config(self) -> ObservationConfig:
        return self._legacy.config

    @property
    def centerline(self) -> Centerline:
        return self._legacy.centerline

    @property
    def _previous_race_frame(self) -> TelemetryFrame | None:
        # Existing _Pipeline.preview_transition memo reads this exact frozen object.
        return self._legacy._previous_race_frame

    def __deepcopy__(self, memo: dict[int, Any]) -> GeometryPreviewObservationBuilder:
        result = object.__new__(GeometryPreviewObservationBuilder)
        memo[id(self)] = result
        result._legacy = _stage_legacy(self._legacy)
        result._codec = self._codec
        result._spec = self._spec
        return result

    def reset(self) -> None:
        self._legacy.reset()

    def build(
        self, frame: TelemetryFrame, projection: Projection, previous_action: Action,
    ) -> NDArray[np.float32]:
        # This private zero vector is a validation carrier, never a replay/history row.
        # Sampling and every preview validation happen before legacy temporal staging.
        validated = self._codec.append(
            np.zeros(self.legacy_spec.dimension, dtype=np.float32),
            frame=frame, projection=projection, centerline=self.centerline,
        )
        tail = validated[self.legacy_spec.dimension:]
        staged = _stage_legacy(self._legacy)
        prefix = staged.build(frame, projection, previous_action)
        if type(prefix) is not np.ndarray or prefix.dtype != np.float32 or (
            prefix.shape != (self.legacy_spec.dimension,) or not np.isfinite(prefix).all()
        ):
            raise GeometryPreviewError("legacy observation did not produce a finite float32 prefix")
        result = np.concatenate((prefix, tail), dtype=np.float32)
        if result.shape != (self.spec.dimension,) or not np.isfinite(result).all():
            raise GeometryPreviewError("preview observation did not produce a finite112 vector")
        self._legacy = staged
        return result
