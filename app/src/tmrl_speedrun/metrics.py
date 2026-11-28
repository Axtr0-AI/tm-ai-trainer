"""Low-overhead local/offline experiment manifests and JSONL metrics."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tmrl_speedrun import __version__
from tmrl_speedrun.checkpoint import atomic_json
from tmrl_speedrun.config import ProjectConfig, config_summary


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-")
    return cleaned[:64] or "experiment"


class MetricsPersistenceError(RuntimeError):
    """Background metrics cannot prove complete, ordered persistence."""


@dataclass(frozen=True)
class _MetricsLine:
    encoded: str
    update_latest: bool


@dataclass(frozen=True)
class _FlushBarrier:
    done: threading.Event


@dataclass
class MetricsWriter:
    run_dir: Path
    flush_interval_s: float = 2.0
    background: bool = field(default=False, kw_only=True)
    queue_capacity: int = field(default=1024, kw_only=True)

    def __post_init__(self) -> None:
        if type(self.background) is not bool:
            raise ValueError("background must be a boolean")
        if type(self.queue_capacity) is not int or self.queue_capacity < 1:
            raise ValueError("metrics queue capacity must be a positive integer")
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.events_path = self.run_dir / "events.jsonl"
        self.latest_path = self.run_dir / "latest.json"
        self._handle = self.events_path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._last_flush = time.monotonic()
        self._condition = threading.Condition()
        self._queue: deque[_MetricsLine | _FlushBarrier] = deque()
        self._outstanding = 0
        self._closing = False
        self._background_error: BaseException | None = None
        self._worker: threading.Thread | None = None
        if self.background:
            self._worker = threading.Thread(
                target=self._background_loop, name="tmrl-metrics-writer", daemon=True,
            )
            try:
                self._worker.start()
            except BaseException:
                self._handle.close()
                raise

    @classmethod
    def create(
        cls, config: ProjectConfig, *, background: bool = False, queue_capacity: int = 1024,
    ) -> MetricsWriter:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}-{_slug(config.experiment.name)}-{uuid.uuid4().hex[:8]}"
        writer = cls(
            Path(config.experiment.run_root) / run_id, config.metrics.flush_interval_s,
            background=background, queue_capacity=queue_capacity,
        )
        try:
            atomic_json(
                writer.run_dir / "manifest.json",
                {
                    "schema_version": 1,
                    "run_id": run_id,
                    "created_at_utc": datetime.now(UTC).isoformat(),
                    "project_version": __version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "pid": os.getpid(),
                    "config": config_summary(config),
                },
            )
        except BaseException:
            writer.close()
            raise
        return writer

    def _raise_background_error(self) -> None:
        if self._background_error is not None:
            raise MetricsPersistenceError(
                f"background metrics persistence failed: {self._background_error}"
            ) from self._background_error

    def _fail_background(self, error: BaseException) -> None:
        # Caller holds the condition only for state changes, never during disk I/O.
        if self._background_error is None:
            self._background_error = error
        self._condition.notify_all()

    def _enqueue(self, line: _MetricsLine) -> None:
        with self._condition:
            self._raise_background_error()
            if self._closing:
                raise MetricsPersistenceError("background metrics writer is closing or closed")
            if self._outstanding >= self.queue_capacity:
                self._fail_background(MetricsPersistenceError(
                    "metrics queue saturated; current event was not accepted"
                ))
                self._raise_background_error()
            self._queue.append(line)
            self._outstanding += 1
            self._condition.notify_all()

    def _flush_handle(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._last_flush = time.monotonic()

    def _persist_line(self, line: _MetricsLine) -> None:
        encoded = line.encoded + "\n"
        if self._handle.write(encoded) != len(encoded):
            raise OSError("metrics event append was incomplete")
        now = time.monotonic()
        if line.update_latest and now - self._last_flush >= self.flush_interval_s:
            self._flush_handle()
        if line.update_latest:
            atomic_json(self.latest_path, json.loads(line.encoded))

    def _background_loop(self) -> None:
        active: _MetricsLine | _FlushBarrier | None = None
        try:
            while True:
                with self._condition:
                    while not self._queue and not self._closing:
                        self._condition.wait()
                    if not self._queue:
                        break
                    active = self._queue.popleft()
                # The in-flight item still counts toward the hard capacity bound.
                if isinstance(active, _FlushBarrier):
                    self._flush_handle()
                else:
                    self._persist_line(active)
                with self._condition:
                    self._outstanding -= 1
                    if isinstance(active, _FlushBarrier):
                        active.done.set()
                    active = None
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                self._fail_background(exc)
        finally:
            try:
                self._flush_handle()
            except BaseException as exc:
                with self._condition:
                    self._fail_background(exc)
            try:
                self._handle.close()
            except BaseException as exc:
                with self._condition:
                    self._fail_background(exc)
            with self._condition:
                if isinstance(active, _FlushBarrier):
                    active.done.set()
                for pending in self._queue:
                    if isinstance(pending, _FlushBarrier):
                        pending.done.set()
                self._queue.clear()
                self._outstanding = 0
                self._closing = True
                self._condition.notify_all()

    def _log(
        self,
        event: str,
        *,
        step: int,
        metrics: dict[str, Any],
        update_latest: bool,
    ) -> None:
        record = {
            "schema_version": 1,
            "event": event,
            "step": step,
            "wall_time_utc": datetime.now(UTC).isoformat(),
            "monotonic_ns": time.monotonic_ns(),
            "metrics": metrics,
        }
        encoded = json.dumps(record, separators=(",", ":"), allow_nan=False)
        if self.background:
            self._enqueue(_MetricsLine(encoded=encoded, update_latest=update_latest))
            return
        with self._lock:
            self._handle.write(encoded + "\n")
            now = time.monotonic()
            # High-rate history is observational and already line-buffered.  A synchronous
            # Windows fsync here can stall the 20 Hz collector for 250-600 ms while the last
            # steering/throttle action remains latched.  Only low-rate status/boundary records
            # may pay the durability cost in-band; close() still fsyncs all history.
            if update_latest and now - self._last_flush >= self.flush_interval_s:
                self._handle.flush()
                os.fsync(self._handle.fileno())
                self._last_flush = now
            if update_latest:
                atomic_json(self.latest_path, record)

    def log(self, event: str, *, step: int, metrics: dict[str, Any]) -> None:
        """Append an event and atomically publish it as the latest status."""

        self._log(event, step=step, metrics=metrics, update_latest=True)

    def log_history(self, event: str, *, step: int, metrics: dict[str, Any]) -> None:
        """Append a high-rate history event without an atomic latest-file rewrite."""

        self._log(event, step=step, metrics=metrics, update_latest=False)

    @staticmethod
    def _deadline(timeout_s: float) -> float:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("metrics persistence timeout must be finite and positive")
        return time.monotonic() + timeout_s

    def flush(self, *, timeout_s: float = 10.0) -> None:
        """Persist prior accepted records; background waits are explicitly bounded."""
        deadline = self._deadline(timeout_s)
        if not self.background:
            with self._lock:
                if not self._handle.closed:
                    self._flush_handle()
            return
        barrier = _FlushBarrier(threading.Event())
        with self._condition:
            self._raise_background_error()
            if self._closing:
                raise MetricsPersistenceError("background metrics writer is closing or closed")
            while self._outstanding >= self.queue_capacity:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._fail_background(TimeoutError("metrics flush queue wait timed out"))
                self._raise_background_error()
                self._condition.wait(remaining)
                self._raise_background_error()
                if self._closing:
                    raise MetricsPersistenceError("background metrics writer closed during flush")
            self._queue.append(barrier)
            self._outstanding += 1
            self._condition.notify_all()
        if not barrier.done.wait(max(0.0, deadline - time.monotonic())):
            with self._condition:
                self._fail_background(TimeoutError("metrics flush persistence timed out"))
                self._raise_background_error()
        with self._condition:
            self._raise_background_error()

    def close(self, *, timeout_s: float = 10.0) -> None:
        deadline = self._deadline(timeout_s)
        if self.background:
            with self._condition:
                self._closing = True
                self._condition.notify_all()
            assert self._worker is not None
            self._worker.join(max(0.0, deadline - time.monotonic()))
            with self._condition:
                if self._worker.is_alive():
                    self._fail_background(TimeoutError("metrics close persistence timed out"))
                self._raise_background_error()
            return
        with self._lock:
            if not self._handle.closed:
                self._handle.flush()
                os.fsync(self._handle.fileno())
                self._handle.close()

    def __enter__(self) -> MetricsWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
