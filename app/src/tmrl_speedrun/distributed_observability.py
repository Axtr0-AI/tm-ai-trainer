"""Read-only distributed-run metrics normalization, sampling, and reporting.

Nothing in this module imports the controller, environment, learner, bridge client, or async
transport.  Transport owners must explicitly adapt their state into the strict normalized
sample schema below.  Unknown fields fail closed, missing observations remain unavailable,
and rates are never combined across different monotonic clocks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import subprocess
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import fmean, median
from typing import Any, Protocol

from tmrl_speedrun.checkpoint import atomic_json

SCHEMA_VERSION = 1
WINDOWS_POWERSHELL = Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_GPU_ENGINE_INSTANCE = re.compile(
    r"^pid_(?P<pid>[0-9]+)_.+?_engtype_(?P<engine_type>.+)$", re.IGNORECASE
)

_NORMALIZED_SAMPLE_KEYS = frozenset(
    {
        "schema_version",
        "sample_monotonic_ns",
        "clock_id",
        "observer",
        "counters",
        "actor_sync",
        "watermarks",
        "queues",
        "transport",
    }
)
_COUNTER_KEYS = frozenset({"collector_environment_steps", "learner_training_updates"})
_ACTOR_KEYS = frozenset(
    {
        "published_revision",
        "delivered_revision",
        "applied_revision",
        "used_revision",
        "source_transition_id",
        "source_training_updates",
        "delivery_latency_ms",
        "apply_latency_ms",
    }
)
_WATERMARK_KEYS = frozenset({"accepted_through", "checkpointed_through"})
_QUEUE_KEYS = frozenset(
    {
        "name",
        "owner",
        "depth",
        "capacity",
        "soft_limit",
        "oldest_uncheckpointed_age_ms",
        "backpressure_active",
    }
)
_TRANSPORT_KEYS = frozenset(
    {
        "inflight",
        "max_inflight",
        "roundtrip_latency_ms",
        "journal_fsync_latency_ms",
        "sample_fsync_latency_ms",
        "rng_fsync_latency_ms",
        "transitions_sent",
        "acknowledgements",
        "reconnects",
        "transitions_sent_per_second",
        "acknowledgements_per_second",
        "policy_source_transition_lag",
        "policy_samples",
        "accepted_lag",
        "checkpoint_lag",
        "max_inflight_observed",
        "connected",
        "healthy",
        "cleanly_stopped",
        "worker_failure_type",
    }
)


class ObservabilityError(ValueError):
    """Raised when an observational input is malformed or semantically ambiguous."""


@dataclass(frozen=True, slots=True)
class QueueObservation:
    name: str
    owner: str
    depth: int
    capacity: int | None
    soft_limit: int | None
    oldest_uncheckpointed_age_ms: float | None
    backpressure_active: bool | None


@dataclass(frozen=True, slots=True)
class NormalizedDistributedSample:
    sample_monotonic_ns: int
    clock_id: str
    observer: str
    collector_environment_steps: int | None
    learner_training_updates: int | None
    published_revision: int | None
    delivered_revision: int | None
    applied_revision: int | None
    used_revision: int | None
    source_transition_id: int | None
    source_training_updates: int | None
    delivery_latency_ms: float | None
    apply_latency_ms: float | None
    accepted_through: int | None
    checkpointed_through: int | None
    queues: tuple[QueueObservation, ...]
    inflight: int | None
    max_inflight: int | None
    roundtrip_latency_ms: float | None
    journal_fsync_latency_ms: float | None
    sample_fsync_latency_ms: float | None
    rng_fsync_latency_ms: float | None
    transitions_sent: int | None
    acknowledgements: int | None
    reconnects: int | None
    transitions_sent_per_second: float | None
    acknowledgements_per_second: float | None
    policy_source_transition_lag: int | None
    policy_samples: int | None
    accepted_lag: int | None
    checkpoint_lag: int | None
    max_inflight_observed: int | None
    connected: bool | None
    healthy: bool | None
    cleanly_stopped: bool | None
    worker_failure_type: str | None


@dataclass(frozen=True, slots=True)
class TelemetrySequencePoint:
    sequence: int
    session_id: int
    received_monotonic_ns: int
    plugin_time_ms: int | None


@dataclass(frozen=True, slots=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    error: str | None = None


class CommandRunner(Protocol):
    def __call__(self, argv: Sequence[str], timeout_s: float = 15.0) -> CommandResult: ...


def normalized_sample_schema() -> dict[str, Any]:
    """Return the exact transport-agnostic adapter contract."""

    return {
        "schema_version": SCHEMA_VERSION,
        "sample_monotonic_ns": "integer >= 1; local to clock_id",
        "clock_id": "stable identifier; rates never cross clock IDs",
        "observer": "identifier naming the component that made this snapshot",
        "counters": {
            "collector_environment_steps": "integer >= 0 or null",
            "learner_training_updates": "integer >= 0 or null",
        },
        "actor_sync": {
            "published_revision": "integer >= 0 or null",
            "delivered_revision": "integer >= 0 or null",
            "applied_revision": "integer >= 0 or null",
            "used_revision": "integer >= 0 or null",
            "source_transition_id": "integer >= 0 or null",
            "source_training_updates": "integer >= 0 or null",
            "delivery_latency_ms": "explicit finite non-negative latency or null",
            "apply_latency_ms": "explicit finite non-negative latency or null",
        },
        "watermarks": {
            "accepted_through": "integer >= 0 or null",
            "checkpointed_through": "integer >= 0 or null",
        },
        "queues": [
            {
                "name": "stable identifier",
                "owner": "collector or learner",
                "depth": "integer >= 0",
                "capacity": "explicit hard queue limit >= 1 or null",
                "soft_limit": "explicit soft queue limit >= 1 or null",
                "oldest_uncheckpointed_age_ms": "finite non-negative value or null",
                "backpressure_active": "boolean or null; never inferred from depth",
            }
        ],
        "transport": {
            "inflight": "integer >= 0 or null",
            "max_inflight": "integer >= 1 or null",
            "roundtrip_latency_ms": "finite non-negative value or null",
            "journal_fsync_latency_ms": "finite non-negative value or null",
            "sample_fsync_latency_ms": "finite non-negative value or null",
            "rng_fsync_latency_ms": "finite non-negative value or null",
            "transitions_sent": "integer >= 0 or null",
            "acknowledgements": "integer >= 0 or null",
            "reconnects": "integer >= 0 or null",
            "transitions_sent_per_second": "explicit finite non-negative rate or null",
            "acknowledgements_per_second": "explicit finite non-negative rate or null",
            "policy_source_transition_lag": "explicit integer >= 0 or null",
            "policy_samples": "explicit integer >= 0 or null",
            "accepted_lag": "explicit integer >= 0 or null",
            "checkpoint_lag": "explicit integer >= 0 or null",
            "max_inflight_observed": "explicit integer >= 0 or null",
            "connected": "explicit boolean or null",
            "healthy": "explicit boolean or null",
            "cleanly_stopped": "explicit boolean or null",
            "worker_failure_type": "explicit safe identifier or null",
        },
        "unknown_fields": "rejected",
    }


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise ObservabilityError(
            f"{context} fields do not match normalized schema; missing={missing}, unknown={unknown}"
        )


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ObservabilityError(f"{context} must be an object")
    return value


def _identifier(value: Any, context: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise ObservabilityError(f"{context} must be a safe identifier")
    return value


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ObservabilityError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _optional_integer(value: Any, context: str, *, minimum: int = 0) -> int | None:
    return None if value is None else _integer(value, context, minimum=minimum)


def _finite(value: Any, context: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObservabilityError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        qualifier = "finite" if minimum is None else f"finite and >= {minimum}"
        raise ObservabilityError(f"{context} must be {qualifier}")
    return result


def _optional_finite(value: Any, context: str, *, minimum: float | None = None) -> float | None:
    return None if value is None else _finite(value, context, minimum=minimum)


def _optional_bool(value: Any, context: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ObservabilityError(f"{context} must be boolean or null")
    return value


def _optional_identifier(value: Any, context: str) -> str | None:
    return None if value is None else _identifier(value, context)


def parse_normalized_sample(value: Mapping[str, Any]) -> NormalizedDistributedSample:
    """Strictly parse one adapter-produced distributed observation."""

    _exact_keys(value, _NORMALIZED_SAMPLE_KEYS, "distributed sample")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ObservabilityError("distributed sample schema version mismatch")
    counters = _mapping(value["counters"], "counters")
    actor = _mapping(value["actor_sync"], "actor_sync")
    watermarks = _mapping(value["watermarks"], "watermarks")
    transport = _mapping(value["transport"], "transport")
    _exact_keys(counters, _COUNTER_KEYS, "counters")
    _exact_keys(actor, _ACTOR_KEYS, "actor_sync")
    _exact_keys(watermarks, _WATERMARK_KEYS, "watermarks")
    _exact_keys(transport, _TRANSPORT_KEYS, "transport")

    raw_queues = value["queues"]
    if not isinstance(raw_queues, list):
        raise ObservabilityError("queues must be an array")
    queues: list[QueueObservation] = []
    identities: set[tuple[str, str]] = set()
    for index, raw in enumerate(raw_queues):
        item = _mapping(raw, f"queues[{index}]")
        _exact_keys(item, _QUEUE_KEYS, f"queues[{index}]")
        owner = _identifier(item["owner"], f"queues[{index}].owner")
        if owner not in {"collector", "learner"}:
            raise ObservabilityError("queue owner must be collector or learner")
        name = _identifier(item["name"], f"queues[{index}].name")
        identity = (owner, name)
        if identity in identities:
            raise ObservabilityError(f"duplicate queue observation {owner}:{name}")
        identities.add(identity)
        depth = _integer(item["depth"], f"queues[{index}].depth")
        capacity = _optional_integer(item["capacity"], f"queues[{index}].capacity", minimum=1)
        soft_limit = _optional_integer(item["soft_limit"], f"queues[{index}].soft_limit", minimum=1)
        if capacity is not None and depth > capacity:
            raise ObservabilityError(f"queue {owner}:{name} depth exceeds capacity")
        if capacity is not None and soft_limit is not None and soft_limit > capacity:
            raise ObservabilityError(f"queue {owner}:{name} soft limit exceeds capacity")
        queues.append(
            QueueObservation(
                name=name,
                owner=owner,
                depth=depth,
                capacity=capacity,
                soft_limit=soft_limit,
                oldest_uncheckpointed_age_ms=_optional_finite(
                    item["oldest_uncheckpointed_age_ms"],
                    f"queues[{index}].oldest_uncheckpointed_age_ms",
                    minimum=0.0,
                ),
                backpressure_active=_optional_bool(
                    item["backpressure_active"],
                    f"queues[{index}].backpressure_active",
                ),
            )
        )

    revisions = {
        name: _optional_integer(actor[name], f"actor_sync.{name}")
        for name in (
            "published_revision",
            "delivered_revision",
            "applied_revision",
            "used_revision",
        )
    }
    ordered = [revisions[name] for name in revisions]
    present = [item for item in ordered if item is not None]
    if any(left < right for left, right in pairwise(present)):
        raise ObservabilityError(
            "actor revisions must satisfy published >= delivered >= applied >= used"
        )

    accepted = _optional_integer(watermarks["accepted_through"], "accepted_through")
    checkpointed = _optional_integer(watermarks["checkpointed_through"], "checkpointed_through")
    if accepted is not None and checkpointed is not None and checkpointed > accepted:
        raise ObservabilityError("checkpointed watermark exceeds accepted watermark")
    inflight = _optional_integer(transport["inflight"], "transport.inflight")
    max_inflight = _optional_integer(transport["max_inflight"], "transport.max_inflight", minimum=1)
    if inflight is not None and max_inflight is not None and inflight > max_inflight:
        raise ObservabilityError("transport inflight exceeds max_inflight")

    environment_steps = _optional_integer(
        counters["collector_environment_steps"], "collector_environment_steps"
    )
    training_updates = _optional_integer(
        counters["learner_training_updates"], "learner_training_updates"
    )
    source_transition_id = _optional_integer(
        actor["source_transition_id"], "actor_sync.source_transition_id"
    )
    source_training_updates = _optional_integer(
        actor["source_training_updates"], "actor_sync.source_training_updates"
    )
    if (
        training_updates is not None
        and source_training_updates is not None
        and source_training_updates > training_updates
    ):
        raise ObservabilityError("actor source training update exceeds learner counter")
    if (
        accepted is not None
        and source_transition_id is not None
        and source_transition_id > accepted
    ):
        raise ObservabilityError("actor source transition exceeds accepted watermark")

    return NormalizedDistributedSample(
        sample_monotonic_ns=_integer(
            value["sample_monotonic_ns"], "sample_monotonic_ns", minimum=1
        ),
        clock_id=_identifier(value["clock_id"], "clock_id"),
        observer=_identifier(value["observer"], "observer"),
        collector_environment_steps=environment_steps,
        learner_training_updates=training_updates,
        published_revision=revisions["published_revision"],
        delivered_revision=revisions["delivered_revision"],
        applied_revision=revisions["applied_revision"],
        used_revision=revisions["used_revision"],
        source_transition_id=source_transition_id,
        source_training_updates=source_training_updates,
        delivery_latency_ms=_optional_finite(
            actor["delivery_latency_ms"], "actor_sync.delivery_latency_ms", minimum=0.0
        ),
        apply_latency_ms=_optional_finite(
            actor["apply_latency_ms"], "actor_sync.apply_latency_ms", minimum=0.0
        ),
        accepted_through=accepted,
        checkpointed_through=checkpointed,
        queues=tuple(queues),
        inflight=inflight,
        max_inflight=max_inflight,
        roundtrip_latency_ms=_optional_finite(
            transport["roundtrip_latency_ms"],
            "transport.roundtrip_latency_ms",
            minimum=0.0,
        ),
        journal_fsync_latency_ms=_optional_finite(
            transport["journal_fsync_latency_ms"],
            "transport.journal_fsync_latency_ms",
            minimum=0.0,
        ),
        sample_fsync_latency_ms=_optional_finite(
            transport["sample_fsync_latency_ms"],
            "transport.sample_fsync_latency_ms",
            minimum=0.0,
        ),
        rng_fsync_latency_ms=_optional_finite(
            transport["rng_fsync_latency_ms"],
            "transport.rng_fsync_latency_ms",
            minimum=0.0,
        ),
        transitions_sent=_optional_integer(
            transport["transitions_sent"], "transport.transitions_sent"
        ),
        acknowledgements=_optional_integer(
            transport["acknowledgements"], "transport.acknowledgements"
        ),
        reconnects=_optional_integer(transport["reconnects"], "transport.reconnects"),
        transitions_sent_per_second=_optional_finite(
            transport["transitions_sent_per_second"],
            "transport.transitions_sent_per_second",
            minimum=0.0,
        ),
        acknowledgements_per_second=_optional_finite(
            transport["acknowledgements_per_second"],
            "transport.acknowledgements_per_second",
            minimum=0.0,
        ),
        policy_source_transition_lag=_optional_integer(
            transport["policy_source_transition_lag"],
            "transport.policy_source_transition_lag",
        ),
        policy_samples=_optional_integer(transport["policy_samples"], "transport.policy_samples"),
        accepted_lag=_optional_integer(transport["accepted_lag"], "transport.accepted_lag"),
        checkpoint_lag=_optional_integer(transport["checkpoint_lag"], "transport.checkpoint_lag"),
        max_inflight_observed=_optional_integer(
            transport["max_inflight_observed"], "transport.max_inflight_observed"
        ),
        connected=_optional_bool(transport["connected"], "transport.connected"),
        healthy=_optional_bool(transport["healthy"], "transport.healthy"),
        cleanly_stopped=_optional_bool(transport["cleanly_stopped"], "transport.cleanly_stopped"),
        worker_failure_type=_optional_identifier(
            transport["worker_failure_type"], "transport.worker_failure_type"
        ),
    )


def _reject_constant(value: str) -> None:
    raise ObservabilityError(f"non-standard JSON constant {value!r} is forbidden")


def _read_json_line(line: str, context: str) -> Mapping[str, Any]:
    try:
        value = json.loads(line, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ObservabilityError) as exc:
        raise ObservabilityError(f"invalid JSON at {context}: {exc}") from exc
    return _mapping(value, context)


def read_normalized_metrics(paths: Sequence[str | Path]) -> list[NormalizedDistributedSample]:
    samples: list[NormalizedDistributedSample] = []
    last_by_clock: dict[str, int] = {}
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ObservabilityError(f"could not read metrics file {path}: {exc}") from exc
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            sample = parse_normalized_sample(_read_json_line(line, f"{path}:{line_number}"))
            previous = last_by_clock.get(sample.clock_id)
            if previous is not None and sample.sample_monotonic_ns <= previous:
                raise ObservabilityError(
                    f"sample_monotonic_ns did not increase for clock {sample.clock_id}"
                )
            last_by_clock[sample.clock_id] = sample.sample_monotonic_ns
            samples.append(sample)
    return samples


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot calculate a percentile of no values")
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _distribution(values: Sequence[float], *, unit: str) -> dict[str, Any]:
    if not values:
        return {"status": "unavailable", "reason": "no observations", "unit": unit}
    finite = [float(value) for value in values]
    if not all(math.isfinite(value) for value in finite):
        raise ObservabilityError("distribution contains non-finite values")
    return {
        "status": "available",
        "unit": unit,
        "count": len(finite),
        "mean": fmean(finite),
        "median": median(finite),
        "p25": _percentile(finite, 25.0),
        "p75": _percentile(finite, 75.0),
        "p95": _percentile(finite, 95.0),
        "min": min(finite),
        "max": max(finite),
    }


def _counter_rates_for_clock(
    samples: Sequence[NormalizedDistributedSample], attribute: str
) -> dict[str, Any]:
    points = [
        (sample.sample_monotonic_ns, getattr(sample, attribute))
        for sample in samples
        if getattr(sample, attribute) is not None
    ]
    if len(points) < 2:
        return {
            "status": "unavailable",
            "reason": "fewer than two counter observations on this clock",
        }
    rates: list[float] = []
    for (before_ns, before_value), (after_ns, after_value) in pairwise(points):
        assert before_value is not None and after_value is not None
        if after_value < before_value:
            raise ObservabilityError(f"{attribute} regressed")
        elapsed_s = (after_ns - before_ns) / 1_000_000_000.0
        if elapsed_s <= 0.0:
            raise ObservabilityError("counter sample time did not advance")
        rates.append((after_value - before_value) / elapsed_s)
    first_ns, first_value = points[0]
    last_ns, last_value = points[-1]
    assert first_value is not None and last_value is not None
    return {
        **_distribution(rates, unit="per_second"),
        "counter_observations": len(points),
        "first_counter": first_value,
        "last_counter": last_value,
        "elapsed_s": (last_ns - first_ns) / 1_000_000_000.0,
        "overall_rate": (last_value - first_value) / ((last_ns - first_ns) / 1_000_000_000.0),
    }


def _rates_by_clock(
    samples: Sequence[NormalizedDistributedSample], attribute: str
) -> dict[str, Any]:
    grouped: dict[str, list[NormalizedDistributedSample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.clock_id].append(sample)
    results = {
        clock_id: _counter_rates_for_clock(values, attribute)
        for clock_id, values in grouped.items()
    }
    available = [name for name, value in results.items() if value["status"] == "available"]
    if not available:
        return {
            "status": "unavailable",
            "reason": "no clock has two usable counter observations",
            "by_clock": results,
        }
    return {
        "status": "available" if len(available) == 1 else "available_separate_clocks",
        "available_clocks": available,
        "combined_across_clocks": False,
        "by_clock": results,
    }


def _counter_observation_summary(
    samples: Sequence[NormalizedDistributedSample],
    attribute: str,
    *,
    unit: str,
) -> dict[str, Any]:
    observed = [
        (sample, int(value))
        for sample in samples
        if (value := getattr(sample, attribute)) is not None
    ]
    if not observed:
        return {
            "status": "unavailable",
            "reason": "no observations",
            "unit": unit,
            "observation_count": 0,
            "latest_by_clock": {},
        }
    latest: dict[str, tuple[NormalizedDistributedSample, int]] = {}
    for sample, value in observed:
        previous = latest.get(sample.clock_id)
        if previous is None or sample.sample_monotonic_ns > previous[0].sample_monotonic_ns:
            latest[sample.clock_id] = (sample, value)
    return {
        "status": "available",
        "unit": unit,
        "observation_count": len(observed),
        "distribution": _distribution([float(value) for _, value in observed], unit=unit),
        "latest_by_clock": {
            clock_id: {
                "value": value,
                "sample_monotonic_ns": sample.sample_monotonic_ns,
                "observer": sample.observer,
            }
            for clock_id, (sample, value) in sorted(latest.items())
        },
    }


def aggregate_distributed_metrics(
    samples: Sequence[NormalizedDistributedSample],
) -> dict[str, Any]:
    """Aggregate normalized observations without crossing clocks or inferring missing state."""

    for clock_id in {sample.clock_id for sample in samples}:
        clock_samples = [sample for sample in samples if sample.clock_id == clock_id]
        timestamps = [sample.sample_monotonic_ns for sample in clock_samples]
        if any(after <= before for before, after in pairwise(timestamps)):
            raise ObservabilityError(f"sample_monotonic_ns did not increase for clock {clock_id}")
        for attribute in (
            "collector_environment_steps",
            "learner_training_updates",
            "published_revision",
            "delivered_revision",
            "applied_revision",
            "used_revision",
            "source_transition_id",
            "source_training_updates",
            "accepted_through",
            "checkpointed_through",
            "transitions_sent",
            "acknowledgements",
            "reconnects",
            "policy_samples",
            "max_inflight_observed",
        ):
            observed = [
                int(value)
                for sample in clock_samples
                if (value := getattr(sample, attribute)) is not None
            ]
            if any(after < before for before, after in pairwise(observed)):
                raise ObservabilityError(f"{attribute} regressed on clock {clock_id}")

    actor_values: dict[str, list[float]] = defaultdict(list)
    watermark_lags: list[float] = []
    inflight_values: list[float] = []
    roundtrip_values: list[float] = []
    fsync_values: list[float] = []
    sample_fsync_values: list[float] = []
    rng_fsync_values: list[float] = []
    sent_rate_values: list[float] = []
    ack_rate_values: list[float] = []
    policy_lag_values: list[float] = []
    accepted_lag_values: list[float] = []
    checkpoint_lag_values: list[float] = []
    max_inflight_observed_values: list[float] = []
    state_values: dict[str, list[bool]] = defaultdict(list)
    worker_failure_types: dict[str, int] = defaultdict(int)
    for sample in samples:
        if sample.published_revision is not None and sample.delivered_revision is not None:
            actor_values["published_to_delivered_revision_lag"].append(
                float(sample.published_revision - sample.delivered_revision)
            )
        if sample.published_revision is not None and sample.applied_revision is not None:
            actor_values["published_to_applied_revision_lag"].append(
                float(sample.published_revision - sample.applied_revision)
            )
        if sample.published_revision is not None and sample.used_revision is not None:
            actor_values["published_to_used_revision_lag"].append(
                float(sample.published_revision - sample.used_revision)
            )
        if sample.delivery_latency_ms is not None:
            actor_values["delivery_latency_ms"].append(sample.delivery_latency_ms)
        if sample.apply_latency_ms is not None:
            actor_values["apply_latency_ms"].append(sample.apply_latency_ms)
        if (
            sample.learner_training_updates is not None
            and sample.source_training_updates is not None
        ):
            actor_values["source_training_update_lag"].append(
                float(sample.learner_training_updates - sample.source_training_updates)
            )
        if sample.accepted_through is not None and sample.source_transition_id is not None:
            actor_values["source_transition_lag"].append(
                float(sample.accepted_through - sample.source_transition_id)
            )
        if sample.accepted_through is not None and sample.checkpointed_through is not None:
            watermark_lags.append(float(sample.accepted_through - sample.checkpointed_through))
        if sample.inflight is not None:
            inflight_values.append(float(sample.inflight))
        if sample.roundtrip_latency_ms is not None:
            roundtrip_values.append(sample.roundtrip_latency_ms)
        if sample.journal_fsync_latency_ms is not None:
            fsync_values.append(sample.journal_fsync_latency_ms)
        if sample.sample_fsync_latency_ms is not None:
            sample_fsync_values.append(sample.sample_fsync_latency_ms)
        if sample.rng_fsync_latency_ms is not None:
            rng_fsync_values.append(sample.rng_fsync_latency_ms)
        if sample.transitions_sent_per_second is not None:
            sent_rate_values.append(sample.transitions_sent_per_second)
        if sample.acknowledgements_per_second is not None:
            ack_rate_values.append(sample.acknowledgements_per_second)
        if sample.policy_source_transition_lag is not None:
            policy_lag_values.append(float(sample.policy_source_transition_lag))
        if sample.accepted_lag is not None:
            accepted_lag_values.append(float(sample.accepted_lag))
        if sample.checkpoint_lag is not None:
            checkpoint_lag_values.append(float(sample.checkpoint_lag))
        if sample.max_inflight_observed is not None:
            max_inflight_observed_values.append(float(sample.max_inflight_observed))
        for name in ("connected", "healthy", "cleanly_stopped"):
            if (state := getattr(sample, name)) is not None:
                state_values[name].append(bool(state))
        if sample.worker_failure_type is not None:
            worker_failure_types[sample.worker_failure_type] += 1

    queue_groups: dict[tuple[str, str], list[QueueObservation]] = defaultdict(list)
    for sample in samples:
        for queue in sample.queues:
            queue_groups[(queue.owner, queue.name)].append(queue)
    queues: dict[str, Any] = {}
    for (owner, name), observations in sorted(queue_groups.items()):
        capacities = {item.capacity for item in observations if item.capacity is not None}
        if len(capacities) > 1:
            raise ObservabilityError(f"queue capacity changed for {owner}:{name}")
        capacity = next(iter(capacities)) if capacities else None
        soft_limits = {item.soft_limit for item in observations if item.soft_limit is not None}
        if len(soft_limits) > 1:
            raise ObservabilityError(f"queue soft limit changed for {owner}:{name}")
        soft_limit = next(iter(soft_limits)) if soft_limits else None
        explicit_backpressure = [
            item.backpressure_active
            for item in observations
            if item.backpressure_active is not None
        ]
        oldest = [
            item.oldest_uncheckpointed_age_ms
            for item in observations
            if item.oldest_uncheckpointed_age_ms is not None
        ]
        depths = [float(item.depth) for item in observations]
        queues[f"{owner}:{name}"] = {
            "owner": owner,
            "name": name,
            "sample_count": len(observations),
            "depth": _distribution(depths, unit="records"),
            "capacity": capacity,
            "soft_limit": soft_limit,
            "occupancy_ratio": (
                _distribution([value / capacity for value in depths], unit="ratio")
                if capacity is not None
                else {
                    "status": "unavailable",
                    "reason": "queue capacity was not observed",
                    "unit": "ratio",
                }
            ),
            "oldest_uncheckpointed_age_ms": _distribution(oldest, unit="ms"),
            "backpressure": (
                {
                    "status": "available",
                    "explicit_sample_count": len(explicit_backpressure),
                    "active_sample_count": sum(explicit_backpressure),
                    "active_rate": sum(explicit_backpressure) / len(explicit_backpressure),
                    "inferred_from_depth": False,
                }
                if explicit_backpressure
                else {
                    "status": "unavailable",
                    "reason": "source did not explicitly report backpressure state",
                    "inferred_from_depth": False,
                }
            ),
        }

    actor_observations = {
        name: _counter_observation_summary(samples, name, unit=unit)
        for name, unit in (
            ("published_revision", "revision"),
            ("delivered_revision", "revision"),
            ("applied_revision", "revision"),
            ("used_revision", "revision"),
            ("source_transition_id", "transition_id"),
            ("source_training_updates", "training_updates"),
        )
    }
    actor_lags = {
        name: _distribution(actor_values.get(name, []), unit=unit)
        for name, unit in (
            ("published_to_delivered_revision_lag", "revisions"),
            ("published_to_applied_revision_lag", "revisions"),
            ("published_to_used_revision_lag", "revisions"),
            ("source_training_update_lag", "training_updates"),
            ("source_transition_lag", "transitions"),
        )
    }
    actor_latencies = {
        name: _distribution(actor_values.get(name, []), unit="ms")
        for name in ("delivery_latency_ms", "apply_latency_ms")
    }
    actor_status = (
        "available"
        if any(value["status"] == "available" for value in actor_observations.values())
        or any(value["status"] == "available" for value in actor_latencies.values())
        else "unavailable"
    )
    watermarks = {
        "accepted_through": _counter_observation_summary(
            samples, "accepted_through", unit="transition_id"
        ),
        "checkpointed_through": _counter_observation_summary(
            samples, "checkpointed_through", unit="transition_id"
        ),
        "accepted_minus_checkpointed_lag": _distribution(watermark_lags, unit="transitions"),
    }

    return {
        "status": "available" if samples else "unavailable",
        "sample_count": len(samples),
        "clock_ids": sorted({sample.clock_id for sample in samples}),
        "environment_steps_per_second": _rates_by_clock(samples, "collector_environment_steps"),
        "learner_updates_per_second": _rates_by_clock(samples, "learner_training_updates"),
        "actor_policy_sync": {
            "status": actor_status,
            "revision_and_source_observations": actor_observations,
            "lags": actor_lags,
            "latencies": actor_latencies,
            "revision_ordering_enforced": "published >= delivered >= applied >= used",
        },
        "watermarks": watermarks,
        "queues": queues,
        "transport": {
            "inflight": _distribution(inflight_values, unit="transitions"),
            "max_inflight": _distribution(
                [
                    float(sample.max_inflight)
                    for sample in samples
                    if sample.max_inflight is not None
                ],
                unit="transitions",
            ),
            "roundtrip_latency_ms": _distribution(roundtrip_values, unit="ms"),
            "journal_fsync_latency_ms": _distribution(fsync_values, unit="ms"),
            "sample_fsync_latency_ms": _distribution(sample_fsync_values, unit="ms"),
            "rng_fsync_latency_ms": _distribution(rng_fsync_values, unit="ms"),
            "transitions_sent": _counter_observation_summary(
                samples, "transitions_sent", unit="transitions"
            ),
            "transitions_sent_per_second": _rates_by_clock(samples, "transitions_sent"),
            "acknowledgements": _counter_observation_summary(
                samples, "acknowledgements", unit="acknowledgements"
            ),
            "acknowledgements_per_second": _rates_by_clock(samples, "acknowledgements"),
            "reconnects": _counter_observation_summary(samples, "reconnects", unit="reconnects"),
            "source_reported_transitions_sent_per_second": _distribution(
                sent_rate_values, unit="transitions_per_second"
            ),
            "source_reported_acknowledgements_per_second": _distribution(
                ack_rate_values, unit="acknowledgements_per_second"
            ),
            "policy_source_transition_lag": _distribution(policy_lag_values, unit="transitions"),
            "policy_samples": _counter_observation_summary(
                samples, "policy_samples", unit="samples"
            ),
            "policy_samples_per_second": _rates_by_clock(samples, "policy_samples"),
            "accepted_lag": _distribution(accepted_lag_values, unit="transitions"),
            "checkpoint_lag": _distribution(checkpoint_lag_values, unit="transitions"),
            "max_inflight_observed": _distribution(
                max_inflight_observed_values, unit="transitions"
            ),
            "states": {
                name: (
                    {
                        "status": "available",
                        "observation_count": len(values),
                        "true_count": sum(values),
                        "true_rate": sum(values) / len(values),
                    }
                    if values
                    else {"status": "unavailable", "reason": "no observations"}
                )
                for name, values in (
                    ("connected", state_values["connected"]),
                    ("healthy", state_values["healthy"]),
                    ("cleanly_stopped", state_values["cleanly_stopped"]),
                )
            },
            "worker_failure_types": {
                "status": "available" if worker_failure_types else "unavailable",
                "counts": dict(sorted(worker_failure_types.items())),
                "reason": None if worker_failure_types else "no explicit worker failures",
            },
        },
        "cross_clock_rates_combined": False,
        "latency_policy": (
            "Only explicit source-reported delivery/apply latency is aggregated; timestamps "
            "from Windows and WSL monotonic clocks are never subtracted."
        ),
    }


def _telemetry_payload(value: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if "protocol" in value and "sequence" in value:
        return value
    if value.get("event") == "telemetry_frame":
        return _mapping(value.get("metrics"), "telemetry_frame.metrics")
    return None


def read_telemetry_sequences(
    paths: Sequence[str | Path],
) -> tuple[list[TelemetrySequencePoint], dict[str, int]]:
    points: list[TelemetrySequencePoint] = []
    skipped = 0
    parsed_lines = 0
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ObservabilityError(f"could not read telemetry file {path}: {exc}") from exc
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            parsed_lines += 1
            raw = _read_json_line(line, f"{path}:{line_number}")
            payload = _telemetry_payload(raw)
            if payload is None:
                skipped += 1
                continue
            plugin_value = payload.get("plugin_time_ms")
            points.append(
                TelemetrySequencePoint(
                    sequence=_integer(payload.get("sequence"), "telemetry.sequence"),
                    session_id=_integer(payload.get("session_id"), "telemetry.session_id"),
                    received_monotonic_ns=_integer(
                        payload.get("received_monotonic_ns"),
                        "telemetry.received_monotonic_ns",
                        minimum=1,
                    ),
                    plugin_time_ms=(
                        None
                        if plugin_value is None
                        else _integer(plugin_value, "telemetry.plugin_time_ms")
                    ),
                )
            )
    return points, {"parsed_nonblank_lines": parsed_lines, "skipped_nontelemetry_lines": skipped}


def aggregate_render_frame_rate(
    points: Sequence[TelemetrySequencePoint],
) -> dict[str, Any]:
    sessions: dict[int, list[TelemetrySequencePoint]] = defaultdict(list)
    for point in points:
        _integer(point.sequence, "telemetry.sequence")
        _integer(point.session_id, "telemetry.session_id")
        _integer(
            point.received_monotonic_ns,
            "telemetry.received_monotonic_ns",
            minimum=1,
        )
        if point.plugin_time_ms is not None:
            _integer(point.plugin_time_ms, "telemetry.plugin_time_ms")
        sessions[point.session_id].append(point)
    render_rates: list[float] = []
    arrival_rates: list[float] = []
    total_sequence_delta = 0
    total_plugin_delta_ms = 0
    sequence_gap_count = 0
    zero_plugin_delta_pairs = 0
    same_session_pairs = 0
    for values in sessions.values():
        for before, after in pairwise(values):
            same_session_pairs += 1
            sequence_delta = after.sequence - before.sequence
            if sequence_delta <= 0:
                raise ObservabilityError("telemetry sequence did not increase within a session")
            if sequence_delta > 1:
                sequence_gap_count += 1
            receive_delta_ns = after.received_monotonic_ns - before.received_monotonic_ns
            if receive_delta_ns < 0:
                raise ObservabilityError("telemetry receive timestamp regressed")
            if receive_delta_ns > 0:
                arrival_rates.append(1_000_000_000.0 / receive_delta_ns)
            if before.plugin_time_ms is None or after.plugin_time_ms is None:
                continue
            plugin_delta_ms = after.plugin_time_ms - before.plugin_time_ms
            if plugin_delta_ms < 0:
                raise ObservabilityError("plugin time regressed within a telemetry session")
            if plugin_delta_ms == 0:
                zero_plugin_delta_pairs += 1
                continue
            rate = sequence_delta * 1000.0 / plugin_delta_ms
            render_rates.append(rate)
            total_sequence_delta += sequence_delta
            total_plugin_delta_ms += plugin_delta_ms
    render = _distribution(render_rates, unit="frames_per_second")
    if render["status"] == "available":
        render.update(
            weighted_overall_fps=total_sequence_delta * 1000.0 / total_plugin_delta_ms,
            sequence_delta_total=total_sequence_delta,
            plugin_elapsed_ms_total=total_plugin_delta_ms,
            source="Openplanet bridge render-frame sequence / plugin_time_ms",
            semantics=(
                "The bridge emits one sequence per render frame. Sequence gaps remain in the "
                "frame delta; this estimates game render FPS, not file-record arrival FPS."
            ),
        )
    else:
        render["reason"] = "fewer than two same-session frames had increasing plugin_time_ms"
    session_windows = [
        {
            "session_id": session_id,
            "frame_observation_count": len(values),
            "first_sequence": values[0].sequence,
            "last_sequence": values[-1].sequence,
            "first_received_monotonic_ns": values[0].received_monotonic_ns,
            "last_received_monotonic_ns": values[-1].received_monotonic_ns,
        }
        for session_id, values in sessions.items()
    ]
    sequence_observation: dict[str, Any]
    receive_observation: dict[str, Any]
    if points:
        sequence_observation = {
            "status": "available",
            "observation_count": len(points),
            "session_count": len(sessions),
            "by_session": session_windows,
        }
        receive_values = [point.received_monotonic_ns for point in points]
        receive_observation = {
            "status": "available",
            "clock_semantics": "local telemetry receiver monotonic clock",
            "observation_count": len(receive_values),
            "first_in_input_order": receive_values[0],
            "last_in_input_order": receive_values[-1],
            "minimum": min(receive_values),
            "maximum": max(receive_values),
        }
    else:
        sequence_observation = {
            "status": "unavailable",
            "reason": "no telemetry frames were provided",
            "observation_count": 0,
            "by_session": [],
        }
        receive_observation = {
            "status": "unavailable",
            "reason": "no telemetry receive timestamps were provided",
            "observation_count": 0,
        }
    return {
        "sequence_observation": sequence_observation,
        "receive_monotonic_ns_observation": receive_observation,
        "render_frame_fps": render,
        "telemetry_record_arrival_fps": _distribution(arrival_rates, unit="records_per_second"),
        "frame_count": len(points),
        "same_session_pair_count": same_session_pairs,
        "sequence_gap_pair_count": sequence_gap_count,
        "zero_plugin_delta_pair_count": zero_plugin_delta_pairs,
        "render_and_arrival_rates_are_distinct": True,
    }


def _default_runner(argv: Sequence[str], timeout_s: float = 15.0) -> CommandResult:
    arguments = tuple(str(value) for value in argv)
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CommandResult(arguments, 127, "", "", f"{type(exc).__name__}: {exc}")
    return CommandResult(
        arguments,
        int(completed.returncode),
        completed.stdout,
        completed.stderr,
    )


def _unavailable_gpu_sample(reason: str, *, command: CommandResult) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "provider": "Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine",
        "sample_unix_ns": None,
        "status": "unavailable",
        "unavailable_reason": reason,
        "processes": [],
        "engines": [],
        "collection": {
            "argv": list(command.argv),
            "returncode": command.returncode,
            "stderr": command.stderr.strip() or None,
            "error": command.error,
        },
    }


def _normalize_gpu_provider_payload(
    value: Mapping[str, Any], *, command: CommandResult
) -> dict[str, Any]:
    if frozenset(value) != frozenset({"sample_unix_ns", "processes", "engines"}):
        raise ObservabilityError("GPU provider payload fields do not match sampler schema")
    sample_unix_ns = _integer(value["sample_unix_ns"], "GPU sample_unix_ns", minimum=1)
    raw_processes = value["processes"]
    raw_engines = value["engines"]
    if not isinstance(raw_processes, list) or not isinstance(raw_engines, list):
        raise ObservabilityError("GPU provider processes/engines must be arrays")
    processes: list[dict[str, Any]] = []
    process_ids: set[int] = set()
    for index, raw in enumerate(raw_processes):
        item = _mapping(raw, f"GPU processes[{index}]")
        if frozenset(item) != frozenset({"Name", "ProcessId"}):
            raise ObservabilityError("GPU provider process fields do not match schema")
        name = item["Name"]
        if not isinstance(name, str) or not name:
            raise ObservabilityError("GPU provider process name is invalid")
        pid = _integer(item["ProcessId"], "GPU process PID", minimum=1)
        if pid in process_ids:
            raise ObservabilityError("GPU provider returned duplicate process PID")
        process_ids.add(pid)
        processes.append({"name": name, "pid": pid})
    engines: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_engines):
        item = _mapping(raw, f"GPU engines[{index}]")
        if frozenset(item) != frozenset({"Name", "UtilizationPercentage"}):
            raise ObservabilityError("GPU provider engine fields do not match schema")
        instance = item["Name"]
        if not isinstance(instance, str):
            raise ObservabilityError("GPU engine instance name is invalid")
        match = _GPU_ENGINE_INSTANCE.fullmatch(instance)
        if match is None:
            raise ObservabilityError(f"could not parse GPU engine instance {instance!r}")
        pid = int(match.group("pid"))
        if pid not in process_ids:
            raise ObservabilityError("GPU engine PID is absent from target process snapshot")
        utilization = _finite(
            item["UtilizationPercentage"],
            "GPU engine utilization",
            minimum=0.0,
        )
        if utilization > 100.0:
            raise ObservabilityError("single GPU engine utilization exceeds 100 percent")
        engines.append(
            {
                "instance_name": instance,
                "pid": pid,
                "engine_type": match.group("engine_type"),
                "utilization_percentage": utilization,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "provider": "Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine",
        "sample_unix_ns": sample_unix_ns,
        "status": "available",
        "unavailable_reason": None,
        "processes": processes,
        "engines": engines,
        "collection": {
            "argv": list(command.argv),
            "returncode": command.returncode,
            "stderr": command.stderr.strip() or None,
            "error": command.error,
        },
    }


def collect_windows_gpu_engine_sample(*, runner: CommandRunner = _default_runner) -> dict[str, Any]:
    """Collect one read-only per-process GPU Engine snapshot or mark it unavailable."""

    script = (
        "$ErrorActionPreference='Stop';"
        "$names=@('Trackmania.exe','vmmemWSL.exe','vmmemWSL','vmmem.exe','vmmem',"
        "'vmwp.exe','vmwp');"
        "$processes=@(Get-CimInstance Win32_Process | Where-Object { $names -contains $_.Name } "
        "| Select-Object Name,ProcessId);"
        "$pids=@($processes | ForEach-Object { [uint32]$_.ProcessId });"
        "$all=@(Get-CimInstance "
        "Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine);"
        "$engines=@($all | Where-Object {"
        "$m=[regex]::Match($_.Name,'^pid_([0-9]+)_');"
        "$m.Success -and $pids -contains [uint32]$m.Groups[1].Value"
        "} | Select-Object Name,UtilizationPercentage);"
        "$payload=[ordered]@{"
        "sample_unix_ns=[long]([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()*1000000);"
        "processes=$processes;engines=$engines};"
        "ConvertTo-Json -InputObject $payload -Depth 4 -Compress"
    )
    result = runner(
        (
            str(WINDOWS_POWERSHELL),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ),
        30.0,
    )
    if result.returncode != 0:
        return _unavailable_gpu_sample(
            "Windows GPU Engine performance counter query failed", command=result
        )
    try:
        decoded = json.loads(result.stdout, parse_constant=_reject_constant)
        payload = _mapping(decoded, "GPU provider payload")
        return _normalize_gpu_provider_payload(payload, command=result)
    except (json.JSONDecodeError, ObservabilityError) as exc:
        return _unavailable_gpu_sample(
            f"Windows GPU Engine payload was invalid: {exc}", command=result
        )


_GPU_SAMPLE_KEYS = frozenset(
    {
        "schema_version",
        "provider",
        "sample_unix_ns",
        "status",
        "unavailable_reason",
        "processes",
        "engines",
        "collection",
    }
)
_GPU_COLLECTION_KEYS = frozenset({"argv", "returncode", "stderr", "error"})


def _validate_gpu_sample(value: Mapping[str, Any]) -> dict[str, Any]:
    _exact_keys(value, _GPU_SAMPLE_KEYS, "GPU sample")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ObservabilityError("GPU sample schema version mismatch")
    if value["provider"] != "Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine":
        raise ObservabilityError("unsupported GPU sample provider")
    status_value = value["status"]
    if status_value not in {"available", "unavailable"}:
        raise ObservabilityError("GPU sample status is invalid")
    reason = value["unavailable_reason"]
    if status_value == "unavailable":
        if not isinstance(reason, str) or not reason:
            raise ObservabilityError("unavailable GPU sample requires a reason")
        if value["sample_unix_ns"] is not None or value["processes"] or value["engines"]:
            raise ObservabilityError("unavailable GPU sample cannot contain invented counters")
    else:
        if reason is not None:
            raise ObservabilityError("available GPU sample cannot have unavailable_reason")
        _integer(value["sample_unix_ns"], "GPU sample_unix_ns", minimum=1)
    if not isinstance(value["processes"], list) or not isinstance(value["engines"], list):
        raise ObservabilityError("GPU sample processes/engines must be arrays")
    process_ids: set[int] = set()
    for index, raw in enumerate(value["processes"]):
        process = _mapping(raw, f"GPU sample processes[{index}]")
        if frozenset(process) != frozenset({"name", "pid"}):
            raise ObservabilityError("normalized GPU process fields do not match schema")
        if not isinstance(process["name"], str) or not process["name"]:
            raise ObservabilityError("normalized GPU process name is invalid")
        pid = _integer(process["pid"], "normalized GPU process PID", minimum=1)
        if pid in process_ids:
            raise ObservabilityError("normalized GPU process PID is duplicated")
        process_ids.add(pid)
    for index, raw in enumerate(value["engines"]):
        engine = _mapping(raw, f"GPU sample engines[{index}]")
        if frozenset(engine) != frozenset(
            {"instance_name", "pid", "engine_type", "utilization_percentage"}
        ):
            raise ObservabilityError("normalized GPU engine fields do not match schema")
        instance = engine["instance_name"]
        engine_type = engine["engine_type"]
        if not isinstance(instance, str) or not isinstance(engine_type, str):
            raise ObservabilityError("normalized GPU engine identity is invalid")
        match = _GPU_ENGINE_INSTANCE.fullmatch(instance)
        pid = _integer(engine["pid"], "normalized GPU engine PID", minimum=1)
        if (
            match is None
            or int(match.group("pid")) != pid
            or match.group("engine_type") != engine_type
        ):
            raise ObservabilityError("normalized GPU engine instance identity is inconsistent")
        if pid not in process_ids:
            raise ObservabilityError("normalized GPU engine PID has no process")
        utilization = _finite(
            engine["utilization_percentage"],
            "normalized GPU engine utilization",
            minimum=0.0,
        )
        if utilization > 100.0:
            raise ObservabilityError("normalized single GPU engine utilization exceeds 100")
    collection = _mapping(value["collection"], "GPU sample collection")
    _exact_keys(collection, _GPU_COLLECTION_KEYS, "GPU sample collection")
    argv = collection["argv"]
    if not isinstance(argv, list) or not all(isinstance(item, str) for item in argv):
        raise ObservabilityError("GPU sample collection argv must be an array of strings")
    _integer(collection["returncode"], "GPU sample collection returncode")
    for name in ("stderr", "error"):
        field = collection[name]
        if field is not None and not isinstance(field, str):
            raise ObservabilityError(f"GPU sample collection {name} must be string or null")
    return dict(value)


def read_gpu_samples(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ObservabilityError(f"could not read GPU sample file {path}: {exc}") from exc
        try:
            decoded = json.loads(text, parse_constant=_reject_constant)
            values = decoded if isinstance(decoded, list) else [decoded]
        except (json.JSONDecodeError, ObservabilityError):
            values = [
                _read_json_line(line, f"{path}:{index}")
                for index, line in enumerate(text.splitlines(), start=1)
                if line.strip()
            ]
        for value in values:
            samples.append(_validate_gpu_sample(_mapping(value, f"GPU sample {path}")))
    return samples


def _process_classification(name: str) -> str | None:
    normalized = name.casefold().removesuffix(".exe")
    if normalized == "trackmania":
        return "trackmania"
    if normalized == "vmmemwsl":
        return "wsl_vmmem_verified"
    if normalized == "vmmem":
        return "vmmem_candidate"
    if normalized == "vmwp":
        return "vmwp_candidate"
    return None


def _gpu_group_summary(samples: Sequence[Mapping[str, Any]], classification: str) -> dict[str, Any]:
    sums: list[float] = []
    maxima: list[float] = []
    process_ids: set[int] = set()
    process_names: set[str] = set()
    engine_types: set[str] = set()
    presence_samples = 0
    counter_samples = 0
    instance_values: dict[tuple[str, int], dict[str, Any]] = {}
    for sample in samples:
        processes = [
            item
            for item in sample["processes"]
            if _process_classification(str(item["name"])) == classification
        ]
        if not processes:
            continue
        presence_samples += 1
        pids = {int(item["pid"]) for item in processes}
        process_ids.update(pids)
        process_names.update(str(item["name"]) for item in processes)
        for process in processes:
            identity = (str(process["name"]), int(process["pid"]))
            instance = instance_values.setdefault(
                identity,
                {
                    "presence_samples": 0,
                    "counter_samples": 0,
                    "sums": [],
                    "maxima": [],
                    "engine_types": set(),
                },
            )
            instance["presence_samples"] += 1
            process_engines = [
                item for item in sample["engines"] if int(item["pid"]) == identity[1]
            ]
            if process_engines:
                instance["counter_samples"] += 1
                process_utilization = [
                    float(item["utilization_percentage"]) for item in process_engines
                ]
                instance["sums"].append(sum(process_utilization))
                instance["maxima"].append(max(process_utilization))
                instance["engine_types"].update(
                    str(item["engine_type"]) for item in process_engines
                )
        engines = [item for item in sample["engines"] if int(item["pid"]) in pids]
        if not engines:
            continue
        counter_samples += 1
        utilization = [float(item["utilization_percentage"]) for item in engines]
        sums.append(sum(utilization))
        maxima.append(max(utilization))
        engine_types.update(str(item["engine_type"]) for item in engines)
    process_instances = [
        {
            "process_name": name,
            "pid": pid,
            "process_presence_samples": values["presence_samples"],
            "engine_counter_samples": values["counter_samples"],
            "engine_types": sorted(values["engine_types"]),
            "engine_utilization_percent_sum": _distribution(
                values["sums"], unit="engine_percent_sum"
            ),
            "max_single_engine_utilization_percent": _distribution(
                values["maxima"], unit="engine_percent"
            ),
        }
        for (name, pid), values in sorted(instance_values.items())
    ]
    if not presence_samples:
        return {
            "status": "unavailable",
            "reason": "target process was not present in any available sample",
            "attributed_zero": False,
            "process_instances": [],
        }
    if not counter_samples:
        return {
            "status": "unavailable",
            "reason": "target process was present but had no GPU Engine counter instances",
            "process_presence_samples": presence_samples,
            "attributed_zero": False,
            "process_instances": process_instances,
        }
    return {
        "status": "available",
        "process_names": sorted(process_names),
        "process_ids": sorted(process_ids),
        "process_presence_samples": presence_samples,
        "engine_counter_samples": counter_samples,
        "engine_types": sorted(engine_types),
        "process_instances": process_instances,
        "engine_utilization_percent_sum": _distribution(sums, unit="engine_percent_sum"),
        "max_single_engine_utilization_percent": _distribution(maxima, unit="engine_percent"),
        "sum_semantics": (
            "Sum of per-engine counters for the target processes; it is not whole-device GPU "
            "utilization and can exceed 100 when multiple engines are active."
        ),
    }


def aggregate_windows_gpu_engine(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    validated = [_validate_gpu_sample(sample) for sample in samples]
    available = [sample for sample in validated if sample.get("status") == "available"]
    unavailable_reasons = [
        str(sample.get("unavailable_reason"))
        for sample in validated
        if sample.get("status") == "unavailable"
    ]
    if not available:
        return {
            "status": "unavailable",
            "reason": (
                "; ".join(dict.fromkeys(unavailable_reasons))
                if unavailable_reasons
                else "no Windows GPU Engine samples were provided"
            ),
            "sample_count": len(validated),
            "invented_utilization": False,
        }
    trackmania = _gpu_group_summary(available, "trackmania")
    verified_wsl = _gpu_group_summary(available, "wsl_vmmem_verified")
    vmmem_candidate = _gpu_group_summary(available, "vmmem_candidate")
    vmwp_candidate = _gpu_group_summary(available, "vmwp_candidate")
    return {
        "status": "available",
        "sample_count": len(validated),
        "available_sample_count": len(available),
        "unavailable_sample_reasons": list(dict.fromkeys(unavailable_reasons)),
        "trackmania": {
            **trackmania,
            "attribution": "exact Trackmania process name and PID from the same sampler query",
        },
        "wsl": {
            "verified_vmmemwsl": {
                **verified_wsl,
                "attribution": "exact vmmemWSL process name",
            },
            "generic_vmmem_candidates": {
                **vmmem_candidate,
                "attribution": "ambiguous candidate; not added to verified WSL utilization",
            },
            "vmwp_candidates": {
                **vmwp_candidate,
                "attribution": (
                    "ambiguous Hyper-V worker; PID is not called WSL without an external VM "
                    "identity mapping"
                ),
            },
            "ambiguous_candidates_combined_with_verified": False,
        },
        "whole_device_utilization_available": False,
        "whole_device_reason": (
            "GPU Engine exposes per-engine process counters; this reporter does not sum them "
            "into a fabricated whole-device percentage."
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _input_fact(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ObservabilityError(f"observability input is not a file: {resolved}")
    metadata = resolved.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise ObservabilityError(f"observability input is not regular: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": metadata.st_size,
        "mtime_ns": metadata.st_mtime_ns,
        "sha256": _sha256_file(resolved),
    }


def build_observability_report(
    *,
    telemetry_paths: Sequence[str | Path] = (),
    normalized_metrics_paths: Sequence[str | Path] = (),
    gpu_sample_paths: Sequence[str | Path] = (),
) -> dict[str, Any]:
    if not telemetry_paths and not normalized_metrics_paths and not gpu_sample_paths:
        raise ObservabilityError("at least one observational input is required")
    telemetry, telemetry_read = read_telemetry_sequences(telemetry_paths)
    metrics = read_normalized_metrics(normalized_metrics_paths)
    gpu_samples = read_gpu_samples(gpu_sample_paths)
    render = aggregate_render_frame_rate(telemetry)
    distributed = aggregate_distributed_metrics(metrics)
    gpu = aggregate_windows_gpu_engine(gpu_samples)
    unavailable: list[str] = []
    if render["sequence_observation"]["status"] != "available":
        unavailable.append("trackmania_telemetry_sequence")
    if render["receive_monotonic_ns_observation"]["status"] != "available":
        unavailable.append("trackmania_telemetry_receive_monotonic_ns")
    if render["render_frame_fps"]["status"] != "available":
        unavailable.append("trackmania_render_frame_fps")
    if distributed["environment_steps_per_second"]["status"] == "unavailable":
        unavailable.append("environment_steps_per_second")
    if distributed["learner_updates_per_second"]["status"] == "unavailable":
        unavailable.append("learner_updates_per_second")
    actor_sync = distributed["actor_policy_sync"]
    if actor_sync["status"] != "available":
        unavailable.append("actor_policy_sync")
    for name, value in actor_sync["revision_and_source_observations"].items():
        if value["status"] != "available":
            unavailable.append(f"actor_{name}")
    for name, value in actor_sync["latencies"].items():
        if value["status"] != "available":
            unavailable.append(f"actor_{name}")
    for name in ("accepted_through", "checkpointed_through"):
        if distributed["watermarks"][name]["status"] != "available":
            unavailable.append(f"watermark_{name}")
    if not distributed["queues"]:
        unavailable.extend(
            [
                "queue_depth",
                "queue_capacity",
                "queue_oldest_uncheckpointed_age",
                "queue_backpressure",
            ]
        )
    else:
        queues = list(distributed["queues"].values())
        if all(queue["capacity"] is None for queue in queues):
            unavailable.append("queue_capacity")
        if all(queue["oldest_uncheckpointed_age_ms"]["status"] != "available" for queue in queues):
            unavailable.append("queue_oldest_uncheckpointed_age")
        if all(queue["backpressure"]["status"] != "available" for queue in queues):
            unavailable.append("queue_backpressure")
    if gpu["status"] != "available":
        unavailable.append("windows_gpu_engine")
    else:
        if gpu["trackmania"]["status"] != "available":
            unavailable.append("windows_gpu_engine_trackmania")
        wsl_groups = (
            gpu["wsl"]["verified_vmmemwsl"],
            gpu["wsl"]["generic_vmmem_candidates"],
            gpu["wsl"]["vmwp_candidates"],
        )
        if all(group["status"] != "available" for group in wsl_groups):
            unavailable.append("windows_gpu_engine_wsl_process")
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": True,
        "scope": {
            "read_only": True,
            "actuation_performed": False,
            "training_performed": False,
            "trackmania_control_contacted": False,
            "network_access_performed": False,
            "async_transport_imported": False,
        },
        "normalized_adapter_schema": normalized_sample_schema(),
        "inputs": {
            "telemetry": [_input_fact(path) for path in telemetry_paths],
            "normalized_metrics": [_input_fact(path) for path in normalized_metrics_paths],
            "windows_gpu_samples": [_input_fact(path) for path in gpu_sample_paths],
            "telemetry_read": telemetry_read,
        },
        "trackmania": render,
        "distributed": distributed,
        "windows_gpu_engine": gpu,
        "unavailable_metrics": unavailable,
        "gates": {
            "input_schema_validation": "passed",
            "read_only_scope": "passed",
            "all_requested_metrics_observed": "passed" if not unavailable else "incomplete",
            "unavailable_values_may_be_treated_as_zero": False,
        },
        "availability_policy": (
            "Missing observations are explicit unavailable values; zero is reported only when "
            "a valid source counter explicitly observed zero."
        ),
    }


def _resolve_output(project_root: str | Path, output_path: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve()
    raw = Path(output_path).expanduser()
    output = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    allowed = (root / "dist" / "gpu").resolve()
    try:
        output.relative_to(allowed)
    except ValueError as exc:
        raise ObservabilityError(f"output must be below {allowed}") from exc
    if output == allowed or output.suffix.lower() != ".json":
        raise ObservabilityError("output must be a JSON file below dist/gpu")
    return output


def write_observability_artifact(
    value: Mapping[str, Any],
    output_path: str | Path,
    *,
    project_root: str | Path,
) -> Path:
    output = _resolve_output(project_root, output_path)
    atomic_json(output, dict(value))
    return output


def write_gpu_engine_sample(
    sample: Mapping[str, Any],
    output_path: str | Path,
    *,
    project_root: str | Path,
) -> Path:
    _validate_gpu_sample(sample)
    return write_observability_artifact(sample, output_path, project_root=project_root)


GpuSampleCollector = Callable[[], dict[str, Any]]
