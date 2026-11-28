"""Explicit, diagnostic-only steering-rate factors for frozen actor evaluation.

The checkpoint's original configuration remains the strict-load authority. This
descriptor derives a separate actuator configuration and neither reads nor writes
artifacts, creates training state, or grants resume/promotion eligibility.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, replace
from typing import Any

from tmrl_speedrun.config import ActionConfig, ProjectConfig

STEERING_RATE_EXPERIMENT_SCHEMA_VERSION = 1
STEERING_RATE_EXPERIMENT_KIND = "tmrl_steering_rate_experiment"


class SteeringRateExperimentError(ValueError):
    """Raised when a steering-rate factor is outside its isolated experiment."""


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class SteeringRateExperiment:
    """Bind an original 20 Hz, 8/s action contract to an explicit 8/s or 16/s arm."""

    source_config_sha256: str
    source_action: ActionConfig
    effective_steering_rate_per_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.source_config_sha256, str) or re.fullmatch(
            r"[0-9a-fA-F]{64}", self.source_config_sha256
        ) is None:
            raise SteeringRateExperimentError(
                "source_config_sha256 must be a 64-character hexadecimal SHA-256"
            )
        if not isinstance(self.source_action, ActionConfig):
            raise SteeringRateExperimentError("source_action must be an ActionConfig")
        if (
            not _finite_number(self.source_action.frequency_hz)
            or self.source_action.frequency_hz != 20.0
            or not _finite_number(self.source_action.steering_rate_limit_per_s)
            or self.source_action.steering_rate_limit_per_s != 8.0
        ):
            raise SteeringRateExperimentError("source_action must use 20 Hz and 8/s steering")
        if (
            not _finite_number(self.effective_steering_rate_per_s)
            or self.effective_steering_rate_per_s not in (8.0, 16.0)
        ):
            raise SteeringRateExperimentError(
                "effective_steering_rate_per_s must be finite and exactly 8 or 16"
            )
        object.__setattr__(self, "source_config_sha256", self.source_config_sha256.lower())
        object.__setattr__(
            self, "effective_steering_rate_per_s", float(self.effective_steering_rate_per_s)
        )

    @property
    def effective_action(self) -> ActionConfig:
        """Return the original action contract with only the selected rate replaced."""

        return replace(
            self.source_action,
            steering_rate_limit_per_s=self.effective_steering_rate_per_s,
        )

    def derive_effective_config(self, source_config: ProjectConfig) -> ProjectConfig:
        """Derive control-only settings without mutating strict-load source settings."""

        if (
            not isinstance(source_config, ProjectConfig)
            or source_config.action != self.source_action
        ):
            raise SteeringRateExperimentError(
                "source configuration action does not match the experiment source_action"
            )
        return replace(source_config, action=self.effective_action)

    def to_payload(self) -> dict[str, Any]:
        """Bind both contracts and keep this factor non-resumable/non-promotable."""

        return {
            "schema_version": STEERING_RATE_EXPERIMENT_SCHEMA_VERSION,
            "kind": STEERING_RATE_EXPERIMENT_KIND,
            "source_config_sha256": self.source_config_sha256,
            "source_action": asdict(self.source_action),
            "effective_action": asdict(self.effective_action),
            "factor_name": "steering_rate_limit_per_s",
            "factor_value": self.effective_steering_rate_per_s,
            "steering_rate_changed": (
                self.effective_steering_rate_per_s != self.source_action.steering_rate_limit_per_s
            ),
            "diagnostic_only": True,
            "promotable": False,
            "resume_eligible": False,
        }
