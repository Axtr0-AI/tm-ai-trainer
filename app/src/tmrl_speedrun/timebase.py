"""Opt-in, versioned clock that charges the reward's time terms.

Every legacy path charges the reward with the difference of the frames' receive stamps,
``time.monotonic_ns()``. On CPython before 3.13 for Windows that clock is GetTickCount64
with a 15.625 ms resolution, so a 50 ms control step is charged 46/47 or 62/63 ms (see
docs/HOST_CLOCK_QUANTIZATION.md). The physics time between the two observed frames, which
is the interval over which progress is rewarded, is exact in their ``race_time_ms``.

The receive stamps themselves stay unchanged. Startup, reset and safety checks compare
them against coarse ``time.monotonic_ns()`` readings with both strict and non-strict
ordering, and only a stamp equal to the coarse reading satisfies both. A finer receive
clock therefore needs its own frame field (after PPO batch03), not a different
``received_monotonic_ns``.

Nothing here changes the legacy default. A run opts in with a non-default
:class:`TimebaseConfig`; the default's summary is empty, so legacy fingerprints and
identities are unchanged.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from tmrl_speedrun.types import TelemetryFrame

REWARD_DT_RECEIVED_MONOTONIC_V1: Final = "received_monotonic_v1"
REWARD_DT_RACE_TIME_V1: Final = "race_time_v1"

RewardDtSource = Literal["received_monotonic_v1", "race_time_v1"]

_REWARD_DT_SOURCES = (REWARD_DT_RECEIVED_MONOTONIC_V1, REWARD_DT_RACE_TIME_V1)
# The reward rejects dt outside [0, 2] seconds; both sources clamp to the same range.
MAX_STEP_DT_S = 2.0


@dataclass(frozen=True, slots=True)
class TimebaseConfig:
    """Which clock charges the reward's time terms. The default is the legacy one."""

    reward_dt: RewardDtSource = "received_monotonic_v1"

    def __post_init__(self) -> None:
        if self.reward_dt not in _REWARD_DT_SOURCES:
            raise ValueError(f"reward_dt must be one of {_REWARD_DT_SOURCES}")

    @property
    def is_legacy(self) -> bool:
        return not timebase_summary(self)


LEGACY_TIMEBASE = TimebaseConfig()
RACE_TIME_TIMEBASE = TimebaseConfig(reward_dt=REWARD_DT_RACE_TIME_V1)


def timebase_summary(config: TimebaseConfig) -> dict[str, str]:
    """Identity contribution: only non-legacy fields, so a legacy run contributes nothing."""

    summary: dict[str, str] = {}
    if config.reward_dt != REWARD_DT_RECEIVED_MONOTONIC_V1:
        summary["reward_dt"] = config.reward_dt
    return summary


def parse_timebase(raw: Mapping[str, Any] | None) -> TimebaseConfig:
    """Inverse of :func:`timebase_summary`; ``None`` or ``{}`` is the legacy timebase."""

    if raw is None:
        return LEGACY_TIMEBASE
    if not isinstance(raw, Mapping):
        raise ValueError("timebase must be a mapping")
    unknown = sorted(set(raw) - {"reward_dt"})
    if unknown:
        raise ValueError(f"unknown timebase keys: {unknown}")
    values = dict(raw)
    for key, value in values.items():
        if not isinstance(value, str):
            raise ValueError(f"timebase {key} must be a string")
    return TimebaseConfig(**values)


def host_clock_info() -> dict[str, Any]:
    """Interpreter clock facts worth recording with a run (they change across Pythons)."""

    info: dict[str, Any] = {}
    for name in ("monotonic", "perf_counter"):
        clock = time.get_clock_info(name)
        info[name] = {"implementation": clock.implementation, "resolution_s": clock.resolution}
    return info


def received_step_dt_s(previous: TelemetryFrame, frame: TelemetryFrame) -> float:
    """The legacy reward dt (environment ``_Pipeline.transition``), bit for bit."""

    return max(
        0.0,
        min(
            MAX_STEP_DT_S,
            (frame.received_monotonic_ns - previous.received_monotonic_ns) / 1e9,
        ),
    )


def race_time_step_dt_s(previous: TelemetryFrame, frame: TelemetryFrame) -> float:
    """Game-clock seconds between two observed frames of one race.

    Progress is measured between exactly these two frames, so this dt makes an episode's
    time penalty sum to the exact race time, independent of host scheduling or game speed.
    Frames from different races (session or start-time change, a non-running timer, or the
    legacy TMRL feed, which always reports a zero race time) fall back to the receive dt.
    Those transitions are truncated with the reward suppressed anyway, so the fallback only
    fills ``info``.
    """

    if (
        previous.session_id != frame.session_id
        or previous.start_time_ms != frame.start_time_ms
        or previous.race_time_ms <= 0
        or frame.race_time_ms <= 0
    ):
        return received_step_dt_s(previous, frame)
    return max(0.0, min(MAX_STEP_DT_S, (frame.race_time_ms - previous.race_time_ms) / 1000.0))


def step_dt_s(previous: TelemetryFrame, frame: TelemetryFrame, source: RewardDtSource) -> float:
    if source == REWARD_DT_RACE_TIME_V1:
        return race_time_step_dt_s(previous, frame)
    if source == REWARD_DT_RECEIVED_MONOTONIC_V1:
        return received_step_dt_s(previous, frame)
    raise ValueError(f"unknown reward dt source {source!r}")
