"""Versioned observation-only factors for frozen-actor diagnostics.

The original checkpoint configuration remains the strict-load authority. This
descriptor derives observation settings only; it never grants resume/promotion
eligibility or changes receipt, freshness, reward, reset or actuator clocks.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from tmrl_speedrun.config import ObservationConfig, ProjectConfig

AccelerationTimebase = Literal["received_monotonic_v1", "race_time_v1"]


class AccelerationTimebaseExperimentError(ValueError):
    """Raised when an observation factor escapes its isolated contract."""


@dataclass(frozen=True, slots=True)
class AccelerationTimebaseExperiment:
    source_config_sha256: str
    source_observation: ObservationConfig
    effective_timebase: AccelerationTimebase

    def __post_init__(self) -> None:
        if not isinstance(self.source_config_sha256, str) or re.fullmatch(
            r"[0-9a-fA-F]{64}", self.source_config_sha256
        ) is None:
            raise AccelerationTimebaseExperimentError("source config needs a full SHA-256")
        if not isinstance(self.source_observation, ObservationConfig):
            raise AccelerationTimebaseExperimentError("source observation must be typed")
        if self.source_observation.acceleration_timebase != "received_monotonic_v1":
            raise AccelerationTimebaseExperimentError("source must retain the legacy timebase")
        if self.source_observation.include_kinematics is not True:
            raise AccelerationTimebaseExperimentError("acceleration features must be enabled")
        if type(self.effective_timebase) is not str or self.effective_timebase not in (
            "received_monotonic_v1", "race_time_v1",
        ):
            raise AccelerationTimebaseExperimentError("unknown acceleration timebase factor")
        object.__setattr__(self, "source_config_sha256", self.source_config_sha256.lower())

    @property
    def effective_observation(self) -> ObservationConfig:
        return replace(self.source_observation, acceleration_timebase=self.effective_timebase)

    def derive_effective_config(self, source_config: ProjectConfig) -> ProjectConfig:
        if (
            not isinstance(source_config, ProjectConfig)
            or source_config.observation != self.source_observation
            or source_config.bridge.protocol != "v1"
        ):
            raise AccelerationTimebaseExperimentError("source observation/protocol mismatch")
        return replace(source_config, observation=self.effective_observation)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "tmrl_acceleration_timebase_experiment",
            "source_config_sha256": self.source_config_sha256,
            "source_observation": asdict(self.source_observation),
            "effective_observation": asdict(self.effective_observation),
            "factor_name": "acceleration_timebase",
            "factor_value": self.effective_timebase,
            "observation_semantics_changed": self.effective_timebase != "received_monotonic_v1",
            "receipt_reward_reset_watchdog_and_actuator_clocks_changed": False,
            "diagnostic_only": True,
            "promotable": False,
            "resume_eligible": False,
            "requires_new_training_lineage_if_adopted": True,
        }
