"""Explicit observation-layout factory, including newly created recovery pipelines."""

from __future__ import annotations

from tmrl_speedrun.config import ObservationConfig
from tmrl_speedrun.geometry_preview import GeometryPreviewArm, GeometryPreviewCodec
from tmrl_speedrun.geometry_preview_observation import GeometryPreviewObservationBuilder
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.progress import Centerline


def make_observation_builder(
    config: ObservationConfig, centerline: Centerline,
) -> ObservationBuilder | GeometryPreviewObservationBuilder:
    if config.geometry_preview == "disabled":
        return ObservationBuilder(config, centerline)
    arm: GeometryPreviewArm
    if config.geometry_preview == "zero_control_v1":
        arm = "zero_control"
    elif config.geometry_preview == "geometry_treatment_v1":
        arm = "geometry_treatment"
    else:
        raise ValueError("unsupported geometry preview layout/arm version")
    legacy = ObservationBuilder(config, centerline, preview_prefix_only=True)
    codec = GeometryPreviewCodec(legacy.spec, arm=arm)
    return GeometryPreviewObservationBuilder(legacy, codec=codec)
