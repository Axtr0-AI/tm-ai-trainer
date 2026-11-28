"""Passive, aggregate diagnostics for the deterministic steering rate limiter.

The observer mirrors the software limiter's steering recurrence without changing
requested or executed actions.  It retains bounded counters and histograms only;
raw actions, observations, and telemetry are deliberately not persisted.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from tmrl_speedrun.types import Action

STEERING_LIMITER_DIAGNOSTIC_SCHEMA_VERSION = 1
STEERING_LIMITER_DIAGNOSTIC_KIND = "tmrl_steering_limiter_diagnostics"
EXECUTION_TOLERANCE = 1e-6
STRONG_CLIPPED_LAG_THRESHOLD = 0.05
PROGRESS_STRATUM_WIDTH_M = 500.0
BOUNDED_PROGRESS_MAX_M = 3000.0

# Every valid requested/executed steering pair lies in [-1, 1], so lag is at
# most two.  Fixed bins make quantile work a bounded finalize-only operation.
_LAG_UPPER_BOUNDS = (
    1e-9,
    1e-6,
    1e-4,
    1e-3,
    5e-3,
    1e-2,
    2.5e-2,
    5e-2,
    1e-1,
    2e-1,
    4e-1,
    8e-1,
    1.2,
    1.6,
    2.0,
)
_PAYLOAD_KEYS = {
    "schema_version",
    "kind",
    "valid",
    "invalid_reasons",
    "config",
    "coverage",
    "execution_mismatch_count",
    "nonfinite_sample_count",
    "out_of_bounds_sample_count",
    "unverifiable_sample_count",
    "all_steps",
    "nonstartup_steps",
    "progress_strata",
}
_SCOPE_KEYS = {
    "sample_count",
    "clipped_count",
    "clipped_fraction",
    "backlog_step_count",
    "backlog_fraction",
    "backlog_burst_count",
    "max_backlog_burst_steps",
    "backlog_sign_reversal_count",
    "strong_clipped_step_count",
    "strong_clipped_fraction",
    "strong_clipped_burst_count",
    "max_consecutive_strong_clipped_steps",
    "mean_abs_requested_executed_lag",
    "max_abs_requested_executed_lag",
    "lag_histogram",
    "approx_p50_abs_lag_bounds",
    "approx_p95_abs_lag_bounds",
}


class SteeringLimiterDiagnosticError(ValueError):
    """Raised when a limiter diagnostic/configuration is structurally invalid."""


def _finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _strict_nonnegative_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SteeringLimiterDiagnosticError(f"{field_name} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class SteeringLimiterDiagnosticConfig:
    """Authenticated settings for one passive deterministic-evaluation observer."""

    steering_rate_per_s: float
    nominal_period_s: float
    startup_cutoff_ms: int = 250

    def __post_init__(self) -> None:
        if not _finite_number(self.steering_rate_per_s) or self.steering_rate_per_s <= 0:
            raise SteeringLimiterDiagnosticError(
                "steering_rate_per_s must be finite and positive"
            )
        if not _finite_number(self.nominal_period_s) or self.nominal_period_s <= 0:
            raise SteeringLimiterDiagnosticError("nominal_period_s must be finite and positive")
        if (
            isinstance(self.startup_cutoff_ms, bool)
            or not isinstance(self.startup_cutoff_ms, int)
            or self.startup_cutoff_ms < 0
        ):
            raise SteeringLimiterDiagnosticError(
                "startup_cutoff_ms must be a non-negative integer"
            )
        if not math.isfinite(self.nominal_delta) or self.nominal_delta <= 0:
            raise SteeringLimiterDiagnosticError("nominal steering delta is invalid")

    @property
    def nominal_delta(self) -> float:
        return float(self.steering_rate_per_s) * float(self.nominal_period_s)

    def to_payload(self) -> dict[str, Any]:
        return {
            "steering_rate_per_s": float(self.steering_rate_per_s),
            "nominal_period_s": float(self.nominal_period_s),
            "startup_cutoff_ms": self.startup_cutoff_ms,
            "nominal_delta": self.nominal_delta,
            "execution_tolerance": EXECUTION_TOLERANCE,
            "strong_clipped_lag_threshold": STRONG_CLIPPED_LAG_THRESHOLD,
            "progress_stratum_width_m": PROGRESS_STRATUM_WIDTH_M,
            "bounded_progress_max_m": BOUNDED_PROGRESS_MAX_M,
        }


def _direction(value: float) -> int:
    if value > EXECUTION_TOLERANCE:
        return 1
    if value < -EXECUTION_TOLERANCE:
        return -1
    return 0


@dataclass(slots=True)
class _ScopeAccumulator:
    sample_count: int = 0
    clipped_count: int = 0
    backlog_step_count: int = 0
    backlog_burst_count: int = 0
    max_backlog_burst_steps: int = 0
    backlog_sign_reversal_count: int = 0
    strong_clipped_step_count: int = 0
    strong_clipped_burst_count: int = 0
    max_consecutive_strong_clipped_steps: int = 0
    lag_sum: float = 0.0
    max_lag: float = 0.0
    histogram: list[int] = field(default_factory=lambda: [0] * len(_LAG_UPPER_BOUNDS))
    _current_burst_steps: int = 0
    _previous_backlog_direction: int = 0
    _current_strong_clipped_steps: int = 0
    _last_global_step: int = 0

    def observe(
        self,
        *,
        global_step: int,
        clipped: bool,
        lag: float,
        demand_direction: int,
        backlog_direction: int,
    ) -> None:
        # A stratum may be revisited.  Separated visits are not one continuous burst.
        if self._last_global_step and global_step != self._last_global_step + 1:
            self._current_burst_steps = 0
            self._current_strong_clipped_steps = 0
            self._previous_backlog_direction = 0
        self._last_global_step = global_step
        self.sample_count += 1
        self.clipped_count += int(clipped)
        self.lag_sum += lag
        self.max_lag = max(self.max_lag, lag)
        bin_index = min(bisect_left(_LAG_UPPER_BOUNDS, lag), len(self.histogram) - 1)
        self.histogram[bin_index] += 1
        if backlog_direction:
            self.backlog_step_count += 1
            if self._current_burst_steps == 0:
                self.backlog_burst_count += 1
            self._current_burst_steps += 1
            self.max_backlog_burst_steps = max(
                self.max_backlog_burst_steps, self._current_burst_steps
            )
        else:
            self._current_burst_steps = 0
        if self._previous_backlog_direction * demand_direction < 0:
            self.backlog_sign_reversal_count += 1
        self._previous_backlog_direction = backlog_direction
        if lag >= STRONG_CLIPPED_LAG_THRESHOLD:
            self.strong_clipped_step_count += 1
            if self._current_strong_clipped_steps == 0:
                self.strong_clipped_burst_count += 1
            self._current_strong_clipped_steps += 1
            self.max_consecutive_strong_clipped_steps = max(
                self.max_consecutive_strong_clipped_steps,
                self._current_strong_clipped_steps,
            )
        else:
            self._current_strong_clipped_steps = 0

    def _approximate_quantile_bounds(self, quantile: float) -> dict[str, float] | None:
        if self.sample_count == 0:
            return None
        rank = max(1, math.ceil(quantile * self.sample_count))
        cumulative = 0
        for index, count in enumerate(self.histogram):
            cumulative += count
            if cumulative >= rank:
                return {
                    "lower_bound": 0.0 if index == 0 else _LAG_UPPER_BOUNDS[index - 1],
                    "upper_bound": _LAG_UPPER_BOUNDS[index],
                }
        raise SteeringLimiterDiagnosticError("lag histogram does not cover its samples")

    def to_payload(self) -> dict[str, Any]:
        sample_count = self.sample_count
        histogram = []
        for index, count in enumerate(self.histogram):
            histogram.append(
                {
                    "lower_bound": 0.0 if index == 0 else _LAG_UPPER_BOUNDS[index - 1],
                    "upper_bound": _LAG_UPPER_BOUNDS[index],
                    "count": count,
                }
            )
        return {
            "sample_count": sample_count,
            "clipped_count": self.clipped_count,
            "clipped_fraction": (
                self.clipped_count / sample_count if sample_count else None
            ),
            "backlog_step_count": self.backlog_step_count,
            "backlog_fraction": (
                self.backlog_step_count / sample_count if sample_count else None
            ),
            "backlog_burst_count": self.backlog_burst_count,
            "max_backlog_burst_steps": self.max_backlog_burst_steps,
            "backlog_sign_reversal_count": self.backlog_sign_reversal_count,
            "strong_clipped_step_count": self.strong_clipped_step_count,
            "strong_clipped_fraction": (
                self.strong_clipped_step_count / sample_count if sample_count else None
            ),
            "strong_clipped_burst_count": self.strong_clipped_burst_count,
            "max_consecutive_strong_clipped_steps": (
                self.max_consecutive_strong_clipped_steps
            ),
            "mean_abs_requested_executed_lag": (
                self.lag_sum / sample_count if sample_count else None
            ),
            "max_abs_requested_executed_lag": self.max_lag if sample_count else None,
            "lag_histogram": histogram,
            "approx_p50_abs_lag_bounds": self._approximate_quantile_bounds(0.50),
            "approx_p95_abs_lag_bounds": self._approximate_quantile_bounds(0.95),
        }


@dataclass(slots=True)
class _ProgressStratum:
    label: str
    lower_bound_m: float
    upper_bound_m: float | None
    overflow: bool
    all_steps: _ScopeAccumulator = field(default_factory=_ScopeAccumulator)
    nonstartup_steps: _ScopeAccumulator = field(default_factory=_ScopeAccumulator)

    def to_payload(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "lower_bound_m": self.lower_bound_m,
            "upper_bound_m": self.upper_bound_m,
            "overflow": self.overflow,
            "all_steps": self.all_steps.to_payload(),
            "nonstartup_steps": self.nonstartup_steps.to_payload(),
        }


def _new_progress_strata() -> list[_ProgressStratum]:
    strata = [
        _ProgressStratum(
            label=f"{index * 500}-{(index + 1) * 500}m",
            lower_bound_m=index * PROGRESS_STRATUM_WIDTH_M,
            upper_bound_m=(index + 1) * PROGRESS_STRATUM_WIDTH_M,
            overflow=False,
        )
        for index in range(6)
    ]
    strata.append(
        _ProgressStratum(
            label="3000m+",
            lower_bound_m=BOUNDED_PROGRESS_MAX_M,
            upper_bound_m=None,
            overflow=True,
        )
    )
    return strata


class SteeringLimiterDiagnosticsAccumulator:
    """Per-attempt constant-space observer of the software steering recurrence."""

    def __init__(self, config: SteeringLimiterDiagnosticConfig) -> None:
        self.config = config
        self._previous_executed = 0.0
        self._chain_verifiable = True
        self._observed_steps = 0
        self._nonstartup_expected_steps = 0
        self._nonstartup_observed_steps = 0
        self._terminal_count = 0
        self._finalized = False
        self._execution_mismatch_count = 0
        self._nonfinite_sample_count = 0
        self._out_of_bounds_sample_count = 0
        self._unverifiable_sample_count = 0
        self._invalid_reasons: set[str] = set()
        self._all_steps = _ScopeAccumulator()
        self._nonstartup_steps = _ScopeAccumulator()
        self._progress_strata = _new_progress_strata()

    @staticmethod
    def _move(current: float, target: float, maximum_delta: float) -> float:
        return current + max(-maximum_delta, min(maximum_delta, target - current))

    def _invalidate(self, reason: str) -> None:
        self._invalid_reasons.add(reason)

    def observe(
        self,
        *,
        requested: Action,
        executed: Action,
        race_time_ms: int,
        progress_m: float,
        terminal: bool,
    ) -> None:
        if self._finalized:
            raise SteeringLimiterDiagnosticError("cannot observe after diagnostics finalize")
        self._observed_steps += 1
        global_step = self._observed_steps
        if type(terminal) is not bool:
            self._unverifiable_sample_count += 1
            self._invalidate("terminal_flag_unverifiable")
            terminal = False
        if terminal:
            self._terminal_count += 1
            if self._terminal_count > 1:
                self._unverifiable_sample_count += 1
                self._invalidate("multiple_terminal_steps")

        numeric = (
            requested.steering,
            executed.steering,
            race_time_ms,
            progress_m,
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric):
            self._unverifiable_sample_count += 1
            self._invalidate("sample_type_unverifiable")
            self._chain_verifiable = False
            return
        values = tuple(float(value) for value in numeric)
        if not all(math.isfinite(value) for value in values):
            self._nonfinite_sample_count += 1
            self._invalidate("nonfinite_sample")
            self._chain_verifiable = False
            return
        requested_steering, executed_steering, race_time, progress = values
        nonstartup = race_time > self.config.startup_cutoff_ms
        if nonstartup:
            self._nonstartup_expected_steps += 1
        out_of_bounds = (
            requested_steering < -1.0
            or requested_steering > 1.0
            or executed_steering < -1.0
            or executed_steering > 1.0
            or race_time < 0.0
            or progress < 0.0
        )
        if out_of_bounds:
            self._out_of_bounds_sample_count += 1
            self._invalidate("out_of_bounds_sample")
        if not self._chain_verifiable:
            self._unverifiable_sample_count += 1
            self._invalidate("recursive_chain_unverifiable")
            if -1.0 <= executed_steering <= 1.0:
                self._previous_executed = executed_steering
            return

        target = min(1.0, max(-1.0, requested_steering))
        target_delta = target - self._previous_executed
        # Record whether the limiter's delta bound actually selected a bound.  Comparing
        # the reconstructed sum with ``target`` would misclassify ordinary FP cancellation
        # (for example 0.4 + (0.1 - 0.4)) as a physical slew-limit event.
        clipped = abs(target_delta) > self.config.nominal_delta
        expected = self._move(self._previous_executed, target, self.config.nominal_delta)
        expected = min(1.0, max(-1.0, expected))
        execution_matches = abs(executed_steering - expected) <= EXECUTION_TOLERANCE
        if not execution_matches:
            self._execution_mismatch_count += 1
            self._invalidate("execution_mismatch")
            # A mismatch means the observer no longer has proof that its recursive
            # software state matches the native limiter.  Do not silently re-seed it.
            self._chain_verifiable = False
        lag = abs(target - executed_steering)
        demand_direction = _direction(target - self._previous_executed)
        backlog_direction = _direction(target - executed_steering) if clipped else 0
        if not out_of_bounds:
            self._all_steps.observe(
                global_step=global_step,
                clipped=clipped,
                lag=lag,
                demand_direction=demand_direction,
                backlog_direction=backlog_direction,
            )
            if nonstartup:
                self._nonstartup_steps.observe(
                    global_step=global_step,
                    clipped=clipped,
                    lag=lag,
                    demand_direction=demand_direction,
                    backlog_direction=backlog_direction,
                )
                self._nonstartup_observed_steps += 1
            stratum_index = min(int(progress // PROGRESS_STRATUM_WIDTH_M), 6)
            stratum = self._progress_strata[stratum_index]
            stratum.all_steps.observe(
                global_step=global_step,
                clipped=clipped,
                lag=lag,
                demand_direction=demand_direction,
                backlog_direction=backlog_direction,
            )
            if nonstartup:
                stratum.nonstartup_steps.observe(
                    global_step=global_step,
                    clipped=clipped,
                    lag=lag,
                    demand_direction=demand_direction,
                    backlog_direction=backlog_direction,
                )
        self._previous_executed = executed_steering

    def finalize(self, *, expected_steps: int) -> dict[str, Any]:
        if self._finalized:
            raise SteeringLimiterDiagnosticError("diagnostics were already finalized")
        self._finalized = True
        _strict_nonnegative_int(expected_steps, field_name="expected_steps")
        if expected_steps != self._observed_steps:
            self._invalidate("all_step_coverage_mismatch")
        if self._terminal_count != 1:
            self._invalidate("terminal_step_coverage_mismatch")
        if self._all_steps.sample_count != self._observed_steps:
            self._invalidate("all_step_metrics_incomplete")
        if self._nonstartup_observed_steps != self._nonstartup_expected_steps:
            self._invalidate("nonstartup_metrics_incomplete")
        payload = {
            "schema_version": STEERING_LIMITER_DIAGNOSTIC_SCHEMA_VERSION,
            "kind": STEERING_LIMITER_DIAGNOSTIC_KIND,
            "valid": not self._invalid_reasons,
            "invalid_reasons": sorted(self._invalid_reasons),
            "config": self.config.to_payload(),
            "coverage": {
                "expected_steps": expected_steps,
                "observed_steps": self._observed_steps,
                "terminal_step_observed": self._terminal_count == 1,
                "nonstartup_expected_steps": self._nonstartup_expected_steps,
                "nonstartup_observed_steps": self._nonstartup_observed_steps,
            },
            "execution_mismatch_count": self._execution_mismatch_count,
            "nonfinite_sample_count": self._nonfinite_sample_count,
            "out_of_bounds_sample_count": self._out_of_bounds_sample_count,
            "unverifiable_sample_count": self._unverifiable_sample_count,
            "all_steps": self._all_steps.to_payload(),
            "nonstartup_steps": self._nonstartup_steps.to_payload(),
            "progress_strata": [stratum.to_payload() for stratum in self._progress_strata],
        }
        _validate_steering_limiter_diagnostics(payload, expected_steps=expected_steps)
        return payload


def _require_exact_keys(value: Mapping[str, Any], keys: set[str], *, label: str) -> None:
    if set(value) != keys:
        raise SteeringLimiterDiagnosticError(f"{label} keys do not match the schema")


def _validate_scope(scope: object, *, label: str) -> None:
    if not isinstance(scope, Mapping):
        raise SteeringLimiterDiagnosticError(f"{label} must be a mapping")
    _require_exact_keys(scope, _SCOPE_KEYS, label=label)
    sample_count = _strict_nonnegative_int(
        scope["sample_count"], field_name=f"{label}.sample_count"
    )
    for key in (
        "clipped_count",
        "backlog_step_count",
        "backlog_burst_count",
        "max_backlog_burst_steps",
        "backlog_sign_reversal_count",
        "strong_clipped_step_count",
        "strong_clipped_burst_count",
        "max_consecutive_strong_clipped_steps",
    ):
        count = _strict_nonnegative_int(scope[key], field_name=f"{label}.{key}")
        if count > sample_count:
            raise SteeringLimiterDiagnosticError(f"{label}.{key} exceeds sample_count")
    if scope["backlog_burst_count"] > scope["backlog_step_count"]:
        raise SteeringLimiterDiagnosticError(f"{label}.backlog_burst_count is impossible")
    if scope["max_backlog_burst_steps"] > scope["backlog_step_count"]:
        raise SteeringLimiterDiagnosticError(f"{label}.max_backlog_burst_steps is impossible")
    if scope["strong_clipped_burst_count"] > scope["strong_clipped_step_count"]:
        raise SteeringLimiterDiagnosticError(f"{label}.strong_clipped_burst_count is impossible")
    if (
        scope["max_consecutive_strong_clipped_steps"]
        > scope["strong_clipped_step_count"]
    ):
        raise SteeringLimiterDiagnosticError(
            f"{label}.max_consecutive_strong_clipped_steps is impossible"
        )
    for key in ("clipped_fraction", "backlog_fraction", "strong_clipped_fraction"):
        value = scope[key]
        if sample_count == 0:
            if value is not None:
                raise SteeringLimiterDiagnosticError(f"{label}.{key} must be null when empty")
        elif not _finite_number(value) or not 0.0 <= float(value) <= 1.0:
            raise SteeringLimiterDiagnosticError(f"{label}.{key} must be a finite fraction")
        else:
            count_key = {
                "clipped_fraction": "clipped_count",
                "backlog_fraction": "backlog_step_count",
                "strong_clipped_fraction": "strong_clipped_step_count",
            }[key]
            if float(value) != scope[count_key] / sample_count:
                raise SteeringLimiterDiagnosticError(f"{label}.{key} contradicts its count")
    for key in ("mean_abs_requested_executed_lag", "max_abs_requested_executed_lag"):
        value = scope[key]
        if sample_count == 0:
            if value is not None:
                raise SteeringLimiterDiagnosticError(f"{label}.{key} must be null when empty")
        elif not _finite_number(value) or not 0.0 <= float(value) <= 2.0 + EXECUTION_TOLERANCE:
            raise SteeringLimiterDiagnosticError(f"{label}.{key} is outside lag bounds")
    histogram = scope["lag_histogram"]
    if not isinstance(histogram, list) or len(histogram) != len(_LAG_UPPER_BOUNDS):
        raise SteeringLimiterDiagnosticError(f"{label}.lag_histogram has invalid bins")
    histogram_total = 0
    for index, row in enumerate(histogram):
        if not isinstance(row, Mapping) or set(row) != {"lower_bound", "upper_bound", "count"}:
            raise SteeringLimiterDiagnosticError(f"{label}.lag_histogram row is invalid")
        expected_lower = 0.0 if index == 0 else _LAG_UPPER_BOUNDS[index - 1]
        if row["lower_bound"] != expected_lower or row["upper_bound"] != _LAG_UPPER_BOUNDS[index]:
            raise SteeringLimiterDiagnosticError(f"{label}.lag_histogram bounds changed")
        histogram_total += _strict_nonnegative_int(
            row["count"], field_name=f"{label}.lag_histogram.count"
        )
    if histogram_total != sample_count:
        raise SteeringLimiterDiagnosticError(f"{label}.lag_histogram coverage mismatch")
    for key, quantile in (
        ("approx_p50_abs_lag_bounds", 0.50),
        ("approx_p95_abs_lag_bounds", 0.95),
    ):
        bounds = scope[key]
        if sample_count == 0:
            if bounds is not None:
                raise SteeringLimiterDiagnosticError(f"{label}.{key} must be null when empty")
        elif (
            not isinstance(bounds, Mapping)
            or set(bounds) != {"lower_bound", "upper_bound"}
            or not _finite_number(bounds["lower_bound"])
            or not _finite_number(bounds["upper_bound"])
            or not 0.0 <= float(bounds["lower_bound"]) <= float(bounds["upper_bound"]) <= 2.0
        ):
            raise SteeringLimiterDiagnosticError(f"{label}.{key} is invalid")
        else:
            rank = max(1, math.ceil(quantile * sample_count))
            cumulative = 0
            expected_bounds: dict[str, float] | None = None
            for row in histogram:
                cumulative += row["count"]
                if cumulative >= rank:
                    expected_bounds = {
                        "lower_bound": float(row["lower_bound"]),
                        "upper_bound": float(row["upper_bound"]),
                    }
                    break
            if dict(bounds) != expected_bounds:
                raise SteeringLimiterDiagnosticError(f"{label}.{key} contradicts histogram")
    if sample_count:
        mean_lag = float(scope["mean_abs_requested_executed_lag"])
        max_lag = float(scope["max_abs_requested_executed_lag"])
        if mean_lag > max_lag + EXECUTION_TOLERANCE:
            raise SteeringLimiterDiagnosticError(f"{label} mean lag exceeds maximum lag")
        highest_nonempty = max(index for index, row in enumerate(histogram) if row["count"])
        lower = 0.0 if highest_nonempty == 0 else _LAG_UPPER_BOUNDS[highest_nonempty - 1]
        upper = _LAG_UPPER_BOUNDS[highest_nonempty]
        if max_lag < lower or max_lag > upper + EXECUTION_TOLERANCE:
            raise SteeringLimiterDiagnosticError(f"{label} maximum lag contradicts histogram")


def _validate_strata_totals(
    aggregate: Mapping[str, Any],
    strata: list[Any],
    *,
    scope_name: str,
) -> None:
    for key in (
        "sample_count",
        "clipped_count",
        "backlog_step_count",
        "strong_clipped_step_count",
    ):
        observed = sum(row[scope_name][key] for row in strata)
        if observed != aggregate[key]:
            raise SteeringLimiterDiagnosticError(
                f"progress-stratum {scope_name}.{key} total changed"
            )
    for index in range(len(_LAG_UPPER_BOUNDS)):
        observed = sum(row[scope_name]["lag_histogram"][index]["count"] for row in strata)
        if observed != aggregate["lag_histogram"][index]["count"]:
            raise SteeringLimiterDiagnosticError(
                f"progress-stratum {scope_name} histogram total changed"
            )


def _validate_steering_limiter_diagnostics(
    payload: Mapping[str, Any], *, expected_steps: int
) -> None:
    expected_steps = _strict_nonnegative_int(expected_steps, field_name="expected_steps")
    if not isinstance(payload, Mapping):
        raise SteeringLimiterDiagnosticError("diagnostic payload must be a mapping")
    _require_exact_keys(payload, _PAYLOAD_KEYS, label="diagnostic")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != STEERING_LIMITER_DIAGNOSTIC_SCHEMA_VERSION
    ):
        raise SteeringLimiterDiagnosticError("diagnostic schema_version is unsupported")
    if payload["kind"] != STEERING_LIMITER_DIAGNOSTIC_KIND:
        raise SteeringLimiterDiagnosticError("diagnostic kind is invalid")
    if type(payload["valid"]) is not bool:
        raise SteeringLimiterDiagnosticError("diagnostic valid flag must be boolean")
    reasons = payload["invalid_reasons"]
    if (
        not isinstance(reasons, list)
        or any(not isinstance(reason, str) or not reason for reason in reasons)
        or reasons != sorted(set(reasons))
    ):
        raise SteeringLimiterDiagnosticError("diagnostic invalid_reasons are malformed")
    config_payload = payload["config"]
    if not isinstance(config_payload, Mapping):
        raise SteeringLimiterDiagnosticError("diagnostic config must be a mapping")
    steering_rate = config_payload.get("steering_rate_per_s")
    nominal_period = config_payload.get("nominal_period_s")
    startup_cutoff = config_payload.get("startup_cutoff_ms")
    if not _finite_number(steering_rate) or not _finite_number(nominal_period):
        raise SteeringLimiterDiagnosticError("diagnostic config rates are invalid")
    if isinstance(startup_cutoff, bool) or not isinstance(startup_cutoff, int):
        raise SteeringLimiterDiagnosticError("diagnostic config cutoff is invalid")
    config = SteeringLimiterDiagnosticConfig(
        steering_rate_per_s=float(cast(int | float, steering_rate)),
        nominal_period_s=float(cast(int | float, nominal_period)),
        startup_cutoff_ms=startup_cutoff,
    )
    if dict(config_payload) != config.to_payload():
        raise SteeringLimiterDiagnosticError("diagnostic config payload changed")
    coverage = payload["coverage"]
    if not isinstance(coverage, Mapping) or set(coverage) != {
        "expected_steps",
        "observed_steps",
        "terminal_step_observed",
        "nonstartup_expected_steps",
        "nonstartup_observed_steps",
    }:
        raise SteeringLimiterDiagnosticError("diagnostic coverage is malformed")
    if coverage["expected_steps"] != expected_steps:
        raise SteeringLimiterDiagnosticError("diagnostic expected-step coverage changed")
    observed_steps = _strict_nonnegative_int(
        coverage["observed_steps"], field_name="coverage.observed_steps"
    )
    nonstartup_expected = _strict_nonnegative_int(
        coverage["nonstartup_expected_steps"],
        field_name="coverage.nonstartup_expected_steps",
    )
    nonstartup_observed = _strict_nonnegative_int(
        coverage["nonstartup_observed_steps"],
        field_name="coverage.nonstartup_observed_steps",
    )
    if type(coverage["terminal_step_observed"]) is not bool:
        raise SteeringLimiterDiagnosticError("terminal coverage flag must be boolean")
    for key in (
        "execution_mismatch_count",
        "nonfinite_sample_count",
        "out_of_bounds_sample_count",
        "unverifiable_sample_count",
    ):
        _strict_nonnegative_int(payload[key], field_name=key)
    _validate_scope(payload["all_steps"], label="all_steps")
    _validate_scope(payload["nonstartup_steps"], label="nonstartup_steps")
    if payload["all_steps"]["sample_count"] > observed_steps:
        raise SteeringLimiterDiagnosticError("all-step metric coverage exceeds observations")
    if payload["nonstartup_steps"]["sample_count"] != nonstartup_observed:
        raise SteeringLimiterDiagnosticError("nonstartup metric coverage changed")
    if nonstartup_expected > observed_steps or nonstartup_observed > nonstartup_expected:
        raise SteeringLimiterDiagnosticError("nonstartup coverage is impossible")
    strata = payload["progress_strata"]
    expected_strata = _new_progress_strata()
    if not isinstance(strata, list) or len(strata) != len(expected_strata):
        raise SteeringLimiterDiagnosticError("diagnostic progress strata are malformed")
    all_strata_samples = 0
    nonstartup_strata_samples = 0
    for index, (row, expected) in enumerate(zip(strata, expected_strata, strict=True)):
        if not isinstance(row, Mapping) or set(row) != {
            "label",
            "lower_bound_m",
            "upper_bound_m",
            "overflow",
            "all_steps",
            "nonstartup_steps",
        }:
            raise SteeringLimiterDiagnosticError("diagnostic progress-stratum row is malformed")
        if (
            row["label"] != expected.label
            or row["lower_bound_m"] != expected.lower_bound_m
            or row["upper_bound_m"] != expected.upper_bound_m
            or row["overflow"] is not expected.overflow
        ):
            raise SteeringLimiterDiagnosticError(f"progress stratum {index} bounds changed")
        _validate_scope(row["all_steps"], label=f"progress_strata[{index}].all_steps")
        _validate_scope(
            row["nonstartup_steps"], label=f"progress_strata[{index}].nonstartup_steps"
        )
        all_strata_samples += row["all_steps"]["sample_count"]
        nonstartup_strata_samples += row["nonstartup_steps"]["sample_count"]
    if all_strata_samples != payload["all_steps"]["sample_count"]:
        raise SteeringLimiterDiagnosticError("progress-stratum all-step coverage changed")
    if nonstartup_strata_samples != payload["nonstartup_steps"]["sample_count"]:
        raise SteeringLimiterDiagnosticError("progress-stratum nonstartup coverage changed")
    _validate_strata_totals(payload["all_steps"], strata, scope_name="all_steps")
    _validate_strata_totals(
        payload["nonstartup_steps"], strata, scope_name="nonstartup_steps"
    )
    if bool(reasons) == bool(payload["valid"]):
        raise SteeringLimiterDiagnosticError("diagnostic valid flag contradicts reasons")


def require_valid_steering_limiter_diagnostics(
    payload: Mapping[str, Any], *, expected_steps: int
) -> None:
    """Require complete, internally consistent, zero-anomaly diagnostic evidence."""

    _validate_steering_limiter_diagnostics(payload, expected_steps=expected_steps)
    if not payload["valid"] or payload["invalid_reasons"]:
        raise SteeringLimiterDiagnosticError("steering limiter diagnostics are not valid")
    coverage = payload["coverage"]
    if (
        coverage["expected_steps"] != coverage["observed_steps"]
        or not coverage["terminal_step_observed"]
        or coverage["nonstartup_expected_steps"] != coverage["nonstartup_observed_steps"]
        or payload["all_steps"]["sample_count"] != expected_steps
    ):
        raise SteeringLimiterDiagnosticError("steering limiter diagnostics are incomplete")
    if any(
        payload[key] != 0
        for key in (
            "execution_mismatch_count",
            "nonfinite_sample_count",
            "out_of_bounds_sample_count",
            "unverifiable_sample_count",
        )
    ):
        raise SteeringLimiterDiagnosticError("steering limiter diagnostics contain anomalies")
    scopes = [payload["all_steps"], payload["nonstartup_steps"]]
    for row in payload["progress_strata"]:
        scopes.extend((row["all_steps"], row["nonstartup_steps"]))
    for scope in scopes:
        histogram_backlog_capacity = sum(
            row["count"]
            for row in scope["lag_histogram"]
            if row["upper_bound"] > EXECUTION_TOLERANCE
        )
        if (
            scope["backlog_step_count"] > scope["clipped_count"]
            or scope["strong_clipped_step_count"] > scope["backlog_step_count"]
            or scope["backlog_step_count"] > histogram_backlog_capacity
        ):
            raise SteeringLimiterDiagnosticError(
                "valid steering limiter diagnostics contradict clipping or lag evidence"
            )
