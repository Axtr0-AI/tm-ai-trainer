"""Explicit, read-only adapters from distributed runtime snapshots to observability JSONL.

The functions in this module call only public snapshot/metrics APIs.  They never start,
stop, enqueue, acknowledge, actuate, or train.  A missing runtime fact is encoded as null;
no lag, revision, watermark, queue state, or latency is reconstructed from another field.
"""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

from tmrl_speedrun.async_transport import AsyncLearnerServer, CollectorCoordinator
from tmrl_speedrun.distributed_collector import (
    BackgroundCollector,
    BackgroundCollectorMetrics,
    CollectorPolicySample,
)
from tmrl_speedrun.distributed_learner import DistributedLearnerCore
from tmrl_speedrun.distributed_observability import (
    NormalizedDistributedSample,
    ObservabilityError,
    aggregate_windows_gpu_engine,
    collect_windows_gpu_engine_sample,
    parse_normalized_sample,
    read_normalized_metrics,
)

_BACKGROUND_KEYS = frozenset(field.name for field in dataclasses.fields(BackgroundCollectorMetrics))


def _validated_payload(value: dict[str, Any]) -> dict[str, Any]:
    parse_normalized_sample(value)
    return value


def _sample_shell(
    *,
    sample_monotonic_ns: int,
    clock_id: str,
    observer: str,
    collector_environment_steps: int | None,
    learner_training_updates: int | None,
    published_revision: int | None,
    delivered_revision: int | None,
    applied_revision: int | None,
    used_revision: int | None,
    source_transition_id: int | None,
    source_training_updates: int | None,
    delivery_latency_ms: float | None,
    apply_latency_ms: float | None,
    accepted_through: int | None,
    checkpointed_through: int | None,
    queues: list[dict[str, Any]],
    inflight: int | None,
    max_inflight: int | None,
    roundtrip_latency_ms: float | None,
    journal_fsync_latency_ms: float | None,
    sample_fsync_latency_ms: float | None,
    rng_fsync_latency_ms: float | None,
    transitions_sent: int | None,
    acknowledgements: int | None,
    reconnects: int | None,
    transitions_sent_per_second: float | None,
    acknowledgements_per_second: float | None,
    policy_source_transition_lag: int | None,
    policy_samples: int | None,
    accepted_lag: int | None,
    checkpoint_lag: int | None,
    max_inflight_observed: int | None,
    connected: bool | None,
    healthy: bool | None,
    cleanly_stopped: bool | None,
    worker_failure_type: str | None,
) -> dict[str, Any]:
    return _validated_payload(
        {
            "schema_version": 1,
            "sample_monotonic_ns": sample_monotonic_ns,
            "clock_id": clock_id,
            "observer": observer,
            "counters": {
                "collector_environment_steps": collector_environment_steps,
                "learner_training_updates": learner_training_updates,
            },
            "actor_sync": {
                "published_revision": published_revision,
                "delivered_revision": delivered_revision,
                "applied_revision": applied_revision,
                "used_revision": used_revision,
                "source_transition_id": source_transition_id,
                "source_training_updates": source_training_updates,
                "delivery_latency_ms": delivery_latency_ms,
                "apply_latency_ms": apply_latency_ms,
            },
            "watermarks": {
                "accepted_through": accepted_through,
                "checkpointed_through": checkpointed_through,
            },
            "queues": queues,
            "transport": {
                "inflight": inflight,
                "max_inflight": max_inflight,
                "roundtrip_latency_ms": roundtrip_latency_ms,
                "journal_fsync_latency_ms": journal_fsync_latency_ms,
                "sample_fsync_latency_ms": sample_fsync_latency_ms,
                "rng_fsync_latency_ms": rng_fsync_latency_ms,
                "transitions_sent": transitions_sent,
                "acknowledgements": acknowledgements,
                "reconnects": reconnects,
                "transitions_sent_per_second": transitions_sent_per_second,
                "acknowledgements_per_second": acknowledgements_per_second,
                "policy_source_transition_lag": policy_source_transition_lag,
                "policy_samples": policy_samples,
                "accepted_lag": accepted_lag,
                "checkpoint_lag": checkpoint_lag,
                "max_inflight_observed": max_inflight_observed,
                "connected": connected,
                "healthy": healthy,
                "cleanly_stopped": cleanly_stopped,
                "worker_failure_type": worker_failure_type,
            },
        }
    )


def adapt_learner_runtime(
    server: AsyncLearnerServer,
    core: DistributedLearnerCore,
    *,
    sample_monotonic_ns: int,
    clock_id: str,
    observer: str = "wsl-learner",
) -> dict[str, Any]:
    """Snapshot the real learner core/server through their public read-only APIs."""

    # Core first: an accepted journal watermark can only be at or beyond this processed state.
    core_snapshot = core.snapshot()
    transport = server.metrics()
    return _sample_shell(
        sample_monotonic_ns=sample_monotonic_ns,
        clock_id=clock_id,
        observer=observer,
        collector_environment_steps=core_snapshot.environment_steps,
        learner_training_updates=core_snapshot.training_updates,
        published_revision=core_snapshot.actor_revision,
        delivered_revision=None,
        applied_revision=None,
        used_revision=None,
        source_transition_id=core_snapshot.actor_source_transition_id,
        source_training_updates=core_snapshot.actor_source_training_updates,
        delivery_latency_ms=None,
        apply_latency_ms=None,
        accepted_through=transport.accepted_through,
        checkpointed_through=transport.checkpointed_through,
        queues=[
            {
                "name": "learner-journal-pending",
                "owner": "learner",
                "depth": transport.queue_depth,
                "capacity": None,
                "soft_limit": None,
                "oldest_uncheckpointed_age_ms": None,
                "backpressure_active": None,
            }
        ],
        inflight=None,
        max_inflight=None,
        roundtrip_latency_ms=None,
        journal_fsync_latency_ms=transport.last_journal_fsync_ms,
        sample_fsync_latency_ms=None,
        rng_fsync_latency_ms=None,
        transitions_sent=None,
        acknowledgements=None,
        reconnects=transport.retryable_disconnects,
        transitions_sent_per_second=None,
        acknowledgements_per_second=None,
        policy_source_transition_lag=None,
        policy_samples=None,
        accepted_lag=None,
        checkpoint_lag=None,
        max_inflight_observed=None,
        connected=None,
        healthy=None,
        cleanly_stopped=None,
        worker_failure_type=None,
    )


def adapt_collector_coordinator(
    coordinator: CollectorCoordinator,
    *,
    sample_monotonic_ns: int,
    clock_id: str,
    observer: str = "windows-collector-coordinator",
) -> dict[str, Any]:
    """Map exactly what the current coordinator exposes; unavailable facts stay null."""

    transport = coordinator.metrics()
    return _sample_shell(
        sample_monotonic_ns=sample_monotonic_ns,
        clock_id=clock_id,
        observer=observer,
        collector_environment_steps=None,
        learner_training_updates=None,
        published_revision=None,
        delivered_revision=None,
        applied_revision=None,
        used_revision=None,
        source_transition_id=None,
        source_training_updates=None,
        delivery_latency_ms=transport.last_actor_delivery_ms,
        apply_latency_ms=None,
        accepted_through=coordinator.spool.accepted_through,
        checkpointed_through=coordinator.spool.checkpointed_through,
        queues=[
            {
                "name": "collector-durable-spool",
                "owner": "collector",
                "depth": transport.queue_depth,
                "capacity": coordinator.config.max_spool_records,
                "soft_limit": None,
                "oldest_uncheckpointed_age_ms": None,
                "backpressure_active": None,
            }
        ],
        inflight=transport.inflight,
        max_inflight=coordinator.config.max_inflight,
        roundtrip_latency_ms=transport.last_roundtrip_ms,
        journal_fsync_latency_ms=None,
        sample_fsync_latency_ms=None,
        rng_fsync_latency_ms=None,
        transitions_sent=transport.transitions_sent,
        acknowledgements=transport.acknowledgements,
        reconnects=transport.reconnects,
        transitions_sent_per_second=None,
        acknowledgements_per_second=None,
        policy_source_transition_lag=transport.policy_source_transition_lag,
        policy_samples=None,
        accepted_lag=transport.accepted_lag,
        checkpoint_lag=transport.checkpoint_lag,
        max_inflight_observed=transport.max_inflight_observed,
        connected=coordinator.connected,
        healthy=None,
        cleanly_stopped=None,
        worker_failure_type=None,
    )


def _background_mapping(value: object) -> dict[str, Any]:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        raw = dataclasses.asdict(cast(Any, value))
    elif isinstance(value, Mapping):
        raw = dict(value)
    else:
        raise ObservabilityError("background collector metrics must be a dataclass or mapping")
    observed = frozenset(raw)
    if observed != _BACKGROUND_KEYS:
        missing = sorted(_BACKGROUND_KEYS - observed)
        unknown = sorted(observed - _BACKGROUND_KEYS)
        raise ObservabilityError(
            "background collector metrics fields do not match adapter schema; "
            f"missing={missing}, unknown={unknown}"
        )
    return raw


def adapt_background_collector_metrics(
    value: object,
    *,
    clock_id: str,
    max_inflight: int | None = None,
    collector_environment_steps: int | None = None,
    used_actor_revision: int | None = None,
    observer: str = "windows-background-collector",
) -> dict[str, Any]:
    """Map one exact real ``BackgroundCollectorMetrics`` value without aliases."""

    metrics = _background_mapping(value)
    return _sample_shell(
        sample_monotonic_ns=metrics["observed_monotonic_ns"],
        clock_id=clock_id,
        observer=observer,
        collector_environment_steps=collector_environment_steps,
        learner_training_updates=None,
        published_revision=None,
        delivered_revision=None,
        applied_revision=metrics["actor_revision"],
        used_revision=used_actor_revision,
        source_transition_id=metrics["actor_source_transition_id"],
        source_training_updates=metrics["actor_source_training_updates"],
        delivery_latency_ms=None,
        apply_latency_ms=metrics["actor_apply_latency_ms"],
        accepted_through=metrics["spool_accepted_through"],
        checkpointed_through=metrics["spool_checkpointed_through"],
        queues=[
            {
                "name": "collector-background-queue",
                "owner": "collector",
                "depth": metrics["queue_depth"],
                "capacity": metrics["hard_queue_limit"],
                "soft_limit": metrics["soft_queue_limit"],
                "oldest_uncheckpointed_age_ms": None,
                "backpressure_active": metrics["soft_backpressure"],
            }
        ],
        inflight=metrics["inflight"],
        max_inflight=max_inflight,
        roundtrip_latency_ms=None,
        journal_fsync_latency_ms=None,
        sample_fsync_latency_ms=None,
        rng_fsync_latency_ms=metrics["last_rng_fsync_latency_ms"],
        transitions_sent=metrics["transitions_sent"],
        acknowledgements=metrics["acknowledgements"],
        reconnects=metrics["reconnects"],
        transitions_sent_per_second=metrics["send_rate_per_s"],
        acknowledgements_per_second=metrics["acknowledgement_rate_per_s"],
        policy_source_transition_lag=metrics["policy_source_transition_lag"],
        policy_samples=metrics["policy_samples"],
        accepted_lag=metrics["transport_accepted_lag"],
        checkpoint_lag=metrics["transport_checkpoint_lag"],
        max_inflight_observed=metrics["max_inflight_observed"],
        connected=metrics["connected"],
        healthy=metrics["healthy"],
        cleanly_stopped=metrics["cleanly_stopped"],
        worker_failure_type=metrics["worker_failure_type"],
    )


def adapt_background_collector(
    collector: BackgroundCollector,
    *,
    clock_id: str,
    collector_environment_steps: int | None = None,
    last_policy_sample: CollectorPolicySample | None = None,
    observer: str = "windows-background-collector",
) -> dict[str, Any]:
    """Call only ``metrics()`` on a background collector and strictly adapt the result."""

    metrics = collector.metrics()
    if last_policy_sample is not None and last_policy_sample.sample_index != metrics.policy_samples:
        raise ObservabilityError(
            "last policy sample index differs from background policy sample counter"
        )
    return adapt_background_collector_metrics(
        metrics,
        clock_id=clock_id,
        max_inflight=collector.coordinator.config.max_inflight,
        collector_environment_steps=collector_environment_steps,
        used_actor_revision=(
            None if last_policy_sample is None else last_policy_sample.applied_actor.actor_revision
        ),
        observer=observer,
    )


def _resolve_jsonl_output(
    output_path: str | Path, *, project_root: str | Path, filename_kind: str
) -> Path:
    root = Path(project_root).expanduser().resolve()
    raw = Path(output_path).expanduser()
    output = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    allowed = (root / "dist" / "gpu").resolve()
    try:
        output.relative_to(allowed)
    except ValueError as exc:
        raise ObservabilityError(f"{filename_kind} output must be below {allowed}") from exc
    if output == allowed or output.suffix.lower() != ".jsonl":
        raise ObservabilityError(f"{filename_kind} output must be a .jsonl file below dist/gpu")
    return output


class NormalizedMetricsJsonlEmitter:
    """Single-writer, fsynced JSONL sink with cross-restart monotonic-clock validation."""

    def __init__(self, output_path: str | Path, *, project_root: str | Path) -> None:
        self.path = _resolve_jsonl_output(
            output_path, project_root=project_root, filename_kind="normalized metrics"
        )
        self._lock = threading.Lock()
        self._last_by_clock: dict[str, int] = {}
        if self.path.exists():
            for sample in read_normalized_metrics([self.path]):
                self._last_by_clock[sample.clock_id] = sample.sample_monotonic_ns

    def emit(self, value: Mapping[str, Any]) -> NormalizedDistributedSample:
        sample = parse_normalized_sample(value)
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            previous = self._last_by_clock.get(sample.clock_id)
            if previous is not None and sample.sample_monotonic_ns <= previous:
                raise ObservabilityError(
                    f"sample_monotonic_ns did not increase for clock {sample.clock_id}"
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            self._last_by_clock[sample.clock_id] = sample.sample_monotonic_ns
        return sample


def emit_learner_runtime(
    emitter: NormalizedMetricsJsonlEmitter,
    server: AsyncLearnerServer,
    core: DistributedLearnerCore,
    *,
    clock_id: str,
    observer: str = "wsl-learner",
    monotonic_ns: Callable[[], int] = time.monotonic_ns,
) -> NormalizedDistributedSample:
    return emitter.emit(
        adapt_learner_runtime(
            server,
            core,
            sample_monotonic_ns=monotonic_ns(),
            clock_id=clock_id,
            observer=observer,
        )
    )


def emit_background_collector(
    emitter: NormalizedMetricsJsonlEmitter,
    collector: BackgroundCollector,
    *,
    clock_id: str,
    collector_environment_steps: int | None = None,
    last_policy_sample: CollectorPolicySample | None = None,
    observer: str = "windows-background-collector",
) -> NormalizedDistributedSample:
    return emitter.emit(
        adapt_background_collector(
            collector,
            clock_id=clock_id,
            collector_environment_steps=collector_environment_steps,
            last_policy_sample=last_policy_sample,
            observer=observer,
        )
    )


GpuCollector = Callable[[], dict[str, Any]]


class PeriodicWindowsGpuJsonlSampler:
    """Bounded, read-only GPU sampler; it never contacts Trackmania or the learner."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        project_root: str | Path,
        collector: GpuCollector = collect_windows_gpu_engine_sample,
    ) -> None:
        self.path = _resolve_jsonl_output(
            output_path, project_root=project_root, filename_kind="Windows GPU sample"
        )
        self.collector = collector
        self._lock = threading.Lock()

    def sample_once(self) -> dict[str, Any]:
        sample = self.collector()
        aggregate_windows_gpu_engine([sample])  # strict schema validation, no inference
        encoded = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
        return sample

    def run(
        self,
        *,
        stop_event: threading.Event,
        interval_s: float,
        max_samples: int,
    ) -> int:
        if not isinstance(interval_s, (int, float)) or interval_s <= 0:
            raise ObservabilityError("GPU sample interval must be positive")
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
            raise ObservabilityError("GPU max_samples must be an integer >= 1")
        collected = 0
        while collected < max_samples and not stop_event.is_set():
            self.sample_once()
            collected += 1
            if collected < max_samples and stop_event.wait(float(interval_s)):
                break
        return collected
