"""Background latest-value telemetry pump so render-rate packets never build a stale queue."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Protocol

from tmrl_speedrun.bridge.client import TelemetryDisconnected
from tmrl_speedrun.types import TelemetryFrame

CONTINUITY_HISTORY_CAPACITY = 2048
MAX_CONTINUITY_HISTORY_SPAN_S = 3.0
MAX_CONTINUITY_COMMIT_SUFFIX_FRAMES = 16
MAX_CONTINUITY_COMMIT_CRITICAL_S = 0.025


class TelemetryContinuityError(RuntimeError):
    """Retained actual packets cannot prove one bounded connection-local history."""


class ShutdownTelemetryHistoryError(TelemetryContinuityError):
    """Prospective shutdown failure retains its actual bounded, unverified packets."""

    def __init__(self, message: str, frames: tuple[TelemetryFrame, ...] = ()) -> None:
        super().__init__(message)
        self.frames = frames


class TelemetryReader(Protocol):
    def connect(self) -> None: ...

    def read(self) -> TelemetryFrame: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class TelemetryPumpSnapshot:
    """Atomic latest-frame and connection-generation provenance."""

    frame: TelemetryFrame | None
    frame_receive_generation: int | None
    connection_generation: int
    connected: bool

    @property
    def frame_is_current(self) -> bool:
        return bool(
            self.connected
            and self.frame is not None
            and self.frame_receive_generation == self.connection_generation
            and self.connection_generation > 0
        )


class TelemetryContinuityCommit:
    """One bounded, lock-held publication snapshot with reversible state installation.

    Callbacks must only install/restore already staged caller state. No native safety
    queries, durable writes, actor inference or complete evidence encoding belong here.
    """

    def __init__(
        self, frames: tuple[TelemetryFrame, ...], generation: int,
        check: Callable[[], None],
    ) -> None:
        self._frames = frames
        self._generation = generation
        self._check = check
        self._rollback: Callable[[], None] | None = None
        self._active = True
        self._commit_failed = False

    @property
    def frames(self) -> tuple[TelemetryFrame, ...]:
        return self._frames

    @property
    def connection_generation(self) -> int:
        return self._generation

    def commit(self, apply: Callable[[], None], rollback: Callable[[], None]) -> None:
        if not self._active or self._rollback is not None:
            if self._active:
                self._commit_failed = True
            raise TelemetryContinuityError("continuity commit is inactive or already installed")
        try:
            self._check()
            self._rollback = rollback
            apply()
            self._check()
        except BaseException:
            self._commit_failed = True
            raise

    def _finish(self, *, failed: bool) -> None:
        try:
            if not failed:
                if self._commit_failed:
                    raise TelemetryContinuityError("continuity commit installation failed")
                self._check()
        except BaseException:
            failed = True
            raise
        finally:
            self._active = False
            if failed and self._rollback is not None:
                self._rollback()


class TelemetryPump:
    def __init__(self, client: TelemetryReader, *, reconnect_delay_s: float = 1.0) -> None:
        if reconnect_delay_s < 0:
            raise ValueError("reconnect_delay_s must be non-negative")
        self.client = client
        self.reconnect_delay_s = reconnect_delay_s
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_stops = 0
        self._latest: TelemetryFrame | None = None
        self._history: deque[TelemetryFrame] = deque(maxlen=CONTINUITY_HISTORY_CAPACITY)
        self._error: str | None = None
        self._fatal_failures: list[tuple[str, BaseException]] = []
        self._connected = False
        self.received_frames = 0
        self.connection_count = 0

    @property
    def running(self) -> bool:
        with self._condition:
            thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def connected(self) -> bool:
        with self._condition:
            return self._connected

    @property
    def last_error(self) -> str | None:
        with self._condition:
            return self._error

    @property
    def latest(self) -> TelemetryFrame | None:
        with self._condition:
            return self._latest

    @property
    def latest_with_generation(self) -> TelemetryPumpSnapshot:
        """Return the latest frame and both generations under the pump lock."""

        with self._condition:
            frame = self._latest
            return TelemetryPumpSnapshot(
                frame=frame,
                frame_receive_generation=(
                    None if frame is None else frame.receive_generation
                ),
                connection_generation=self.connection_count,
                connected=self._connected,
            )

    def startup_history_snapshot(
        self,
    ) -> tuple[TelemetryPumpSnapshot, tuple[TelemetryFrame, ...], int]:
        """Observe the complete bounded startup buffer without clearing or filtering it.

        The caller must prove this is a fresh pump and compare the lifetime receive
        count with the retained history length; a truncated prefix is not admission.
        This never starts, reconnects, drains, changes counters, or operates controls.
        """
        if not self._condition.acquire(timeout=0.005):
            raise TelemetryContinuityError("startup history lock acquisition timed out")
        try:
            self._raise_if_failed()
            frame = self._latest
            return (
                TelemetryPumpSnapshot(
                    frame=frame,
                    frame_receive_generation=None if frame is None else frame.receive_generation,
                    connection_generation=self.connection_count,
                    connected=self._connected,
                ),
                tuple(self._history),
                self.received_frames,
            )
        finally:
            self._condition.release()

    def shutdown_snapshot(self) -> TelemetryPumpSnapshot:
        """Prospective pre-neutral in-memory snapshot, with a fixed 5ms lock bound.

        This performs no socket/native/file operations. The caller must still
        write neutral and tear down safely if this observational query fails.
        """
        started_ns = time.perf_counter_ns()
        if not self._condition.acquire(timeout=0.005):
            raise TelemetryContinuityError("shutdown snapshot lock acquisition timed out")
        try:
            if time.perf_counter_ns() - started_ns > 5_000_000:
                raise TelemetryContinuityError("shutdown snapshot exceeded its lock budget")
            self._raise_if_failed()
            frame = self._latest
            snapshot = TelemetryPumpSnapshot(
                frame=frame,
                frame_receive_generation=None if frame is None else frame.receive_generation,
                connection_generation=self.connection_count,
                connected=self._connected,
            )
            if self._stop.is_set() or not snapshot.frame_is_current:
                raise TelemetryContinuityError("shutdown snapshot has no current connected frame")
            return snapshot
        finally:
            self._condition.release()

    def shutdown_telemetry_history(
        self, previous: TelemetryFrame, target: TelemetryFrame,
    ) -> tuple[TelemetryFrame, ...]:
        """Complete prospective <=250ms shutdown prefix; never filters invalid packets.

        No positive race-time span is required: Finish may freeze its timer.
        This creates no transition/recovery authority and does not alter the
        stricter historical continuity_history recovery contract.
        """
        if type(previous) is not TelemetryFrame or type(target) is not TelemetryFrame:
            raise ShutdownTelemetryHistoryError("shutdown history requires exact telemetry anchors")
        started_ns = time.perf_counter_ns()
        if not self._condition.acquire(timeout=0.005):
            raise ShutdownTelemetryHistoryError("shutdown history lock acquisition timed out")
        try:
            retained = tuple(self._history)
            if time.perf_counter_ns() - started_ns > 5_000_000:
                raise ShutdownTelemetryHistoryError(
                    "shutdown history exceeded its lock budget", retained,
                )
            try:
                self._raise_if_failed()
            except TelemetryDisconnected as exc:
                raise ShutdownTelemetryHistoryError(
                    "shutdown history pump failed", retained,
                ) from exc
            generation = self.connection_count
            if (self._stop.is_set() or not self._connected
                    or type(generation) is not int or generation <= 0
                    or previous.receive_generation != generation
                    or target.receive_generation != generation):
                raise ShutdownTelemetryHistoryError(
                    "shutdown history lost its connected generation", retained,
                )
        finally:
            self._condition.release()

        def exact(stored: TelemetryFrame, anchor: TelemetryFrame) -> bool:
            return (stored == anchor and stored.receive_generation == anchor.receive_generation
                    and stored.received_monotonic_ns == anchor.received_monotonic_ns)

        starts = [index for index, frame in enumerate(retained) if exact(frame, previous)]
        ends = [index for index, frame in enumerate(retained) if exact(frame, target)]
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            raise ShutdownTelemetryHistoryError(
                "shutdown exact ordered anchors are not fully retained", retained,
            )
        frames = retained[starts[0]:ends[0] + 1]
        if not 2 <= len(frames) <= 513:
            raise ShutdownTelemetryHistoryError(
                "shutdown history exceeds its bounded packet capacity", frames,
            )
        for index, frame in enumerate(frames):
            if (frame.protocol != "v1" or type(frame.receive_generation) is not int
                    or frame.receive_generation != generation
                    or type(frame.sequence) is not int or not 0 <= frame.sequence <= 0xFFFFFFFF
                    or type(frame.plugin_time_ms) is not int
                    or not 0 <= frame.plugin_time_ms <= 0xFFFFFFFF
                    or type(frame.received_monotonic_ns) is not int
                    or frame.received_monotonic_ns < 0):
                raise ShutdownTelemetryHistoryError("shutdown packet provenance is invalid", frames)
            if index:
                before = frames[index - 1]
                if (frame.sequence != before.sequence + 1
                        or not 0 <= frame.plugin_time_ms - before.plugin_time_ms <= 250
                        or not 0 <= frame.received_monotonic_ns - before.received_monotonic_ns
                        <= 250_000_000):
                    raise ShutdownTelemetryHistoryError(
                        "shutdown packet sequence/clock gap or wrap", frames,
                    )
        now_ns = time.monotonic_ns()
        if (not 0 <= now_ns - target.received_monotonic_ns <= 250_000_000
                or not 0 <= target.received_monotonic_ns - previous.received_monotonic_ns
                <= 250_000_000
                or not 0 <= target.plugin_time_ms - previous.plugin_time_ms <= 250):
            raise ShutdownTelemetryHistoryError(
                "shutdown history is stale or beyond its time bound", frames,
            )
        return frames

    def continuity_history(
        self,
        previous: TelemetryFrame,
        target: TelemetryFrame,
        *,
        max_gap_s: float,
        max_span_s: float,
    ) -> tuple[TelemetryFrame, ...]:
        """Return an inclusive immutable slice of actual, consecutively received packets.

        This is a recovery-only provenance/time proof, never a replacement for the latest
        hot path. Invalid/lifecycle-changing packets are retained, not filtered: the caller
        must reject unsafe lifecycle/geometry and recheck current generation and freshness.
        """

        if (
            isinstance(max_gap_s, bool) or not isinstance(max_gap_s, (int, float))
            or isinstance(max_span_s, bool) or not isinstance(max_span_s, (int, float))
            or not 0.0 < max_gap_s <= max_span_s <= MAX_CONTINUITY_HISTORY_SPAN_S
        ):
            raise ValueError("continuity bounds must satisfy 0 < gap <= span <= 3 seconds")
        if not isinstance(previous, TelemetryFrame) or not isinstance(target, TelemetryFrame):
            raise TelemetryContinuityError("continuity anchors must be telemetry frames")
        with self._condition:
            try:
                self._raise_if_failed()
            except TelemetryDisconnected as exc:
                raise TelemetryContinuityError(
                    "continuity pump has a fatal worker failure"
                ) from exc
            generation = self.connection_count
            if (
                self._stop.is_set() or not self._connected or generation <= 0
                or previous.receive_generation != generation
                or target.receive_generation != generation
            ):
                raise TelemetryContinuityError(
                    "continuity requires the current connected generation"
                )
            retained = tuple(self._history)
        # TelemetryFrame equality intentionally omits both local provenance fields.
        def same_anchor(stored: TelemetryFrame, anchor: TelemetryFrame) -> bool:
            return bool(
                stored.sequence == anchor.sequence
                and stored.received_monotonic_ns == anchor.received_monotonic_ns
                and stored.receive_generation == anchor.receive_generation
                and stored == anchor
            )

        starts = [index for index, frame in enumerate(retained) if same_anchor(frame, previous)]
        ends = [index for index, frame in enumerate(retained) if same_anchor(frame, target)]
        if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
            raise TelemetryContinuityError(
                "exact ordered continuity anchors are not fully retained"
            )
        frames = retained[starts[0]:ends[0] + 1]
        gap_ns = int(max_gap_s * 1_000_000_000)
        span_ns = int(max_span_s * 1_000_000_000)
        for index, frame in enumerate(frames):
            if (
                frame.protocol != "v1" or frame.receive_generation != generation
                or type(frame.sequence) is not int or not 0 <= frame.sequence <= 0xFFFFFFFF
                or type(frame.received_monotonic_ns) is not int or frame.received_monotonic_ns < 0
                or type(frame.plugin_time_ms) is not int
                or not 0 <= frame.plugin_time_ms <= 0xFFFFFFFF
                or type(frame.race_time_ms) is not int
            ):
                raise TelemetryContinuityError(
                    "continuity frame protocol/provenance/time is invalid"
                )
            if index == 0:
                continue
            before = frames[index - 1]
            deltas_ns = (
                frame.received_monotonic_ns - before.received_monotonic_ns,
                (frame.plugin_time_ms - before.plugin_time_ms) * 1_000_000,
                (frame.race_time_ms - before.race_time_ms) * 1_000_000,
            )
            # Reject uint32 wrap rather than weakening the existing environment's ordered
            # endpoint rule. Equal clock buckets are valid; packet order comes from sequence.
            if frame.sequence != before.sequence + 1:
                raise TelemetryContinuityError(
                    "continuity packets are missing, reordered, or wrapped"
                )
            if any(delta < 0 or delta > gap_ns for delta in deltas_ns):
                raise TelemetryContinuityError(
                    "continuity packet clock regressed or exceeded gap bound"
                )
        spans_ns = (
            target.received_monotonic_ns - previous.received_monotonic_ns,
            (target.plugin_time_ms - previous.plugin_time_ms) * 1_000_000,
            (target.race_time_ms - previous.race_time_ms) * 1_000_000,
        )
        if (
            spans_ns[0] <= 0 or spans_ns[2] <= 0
            or any(span < 0 or span > span_ns for span in spans_ns)
        ):
            raise TelemetryContinuityError(
                "continuity window is not advancing within its span bound"
            )
        return frames

    @contextmanager
    def continuity_commit_guard(
        self, previous: TelemetryFrame, proven_target: TelemetryFrame, *,
        max_gap_s: float, max_span_s: float,
    ) -> Iterator[TelemetryContinuityCommit]:
        """Linearize a fresh recovery boundary against actual packet publication.

        This never drops a packet or advances to an unproved endpoint. The caller proves
        the exact full prefix and every retained trailing packet while publication is
        paused, then optionally installs its staged state. Oversize tails, timeout,
        disconnection, generation change or an overlong critical section fail closed.
        """
        acquire_started_ns = time.perf_counter_ns()
        if not self._condition.acquire(timeout=MAX_CONTINUITY_COMMIT_CRITICAL_S):
            raise TelemetryContinuityError("continuity commit lock acquisition timed out")
        started_ns = time.perf_counter_ns()
        try:
            if started_ns - acquire_started_ns > int(MAX_CONTINUITY_COMMIT_CRITICAL_S * 1e9):
                raise TelemetryContinuityError("continuity commit lock acquisition timed out")
            generation = self.connection_count
            target = self._latest
            if target is None:
                raise TelemetryContinuityError("continuity commit has no current endpoint")
            frames = self.continuity_history(
                previous, target, max_gap_s=max_gap_s, max_span_s=max_span_s,
            )
            anchors = [
                index for index, frame in enumerate(frames)
                if frame.sequence == proven_target.sequence
                and frame.received_monotonic_ns == proven_target.received_monotonic_ns
                and frame.receive_generation == proven_target.receive_generation
                and frame == proven_target
            ]
            if len(anchors) != 1:
                raise TelemetryContinuityError("continuity commit lost its proven endpoint")
            if len(frames) - anchors[0] - 1 > MAX_CONTINUITY_COMMIT_SUFFIX_FRAMES:
                raise TelemetryContinuityError("continuity commit trailing packet bound exceeded")

            def check() -> None:
                if time.perf_counter_ns() - started_ns > int(
                    MAX_CONTINUITY_COMMIT_CRITICAL_S * 1e9,
                ):
                    raise TelemetryContinuityError("continuity commit critical section timed out")
                if (
                    self._stop.is_set() or not self._connected
                    or self.connection_count != generation or self._fatal_failures
                    or self._latest is not target
                ):
                    raise TelemetryContinuityError(
                        "continuity commit connection or endpoint changed",
                    )

            check()
            guard = TelemetryContinuityCommit(frames, generation, check)
            try:
                yield guard
            except BaseException:
                guard._finish(failed=True)
                raise
            else:
                guard._finish(failed=False)
        finally:
            self._condition.release()

    def start(self) -> None:
        with self._condition:
            if self._active_stops:
                self._raise_if_failed()
                raise RuntimeError("telemetry pump shutdown is in progress")
            if self._thread is not None:
                self._raise_if_failed()
                if self._stop.is_set() or not self._thread.is_alive():
                    # A failed or stop-requested worker must be joined by stop() before
                    # a new run can discard its state or clear the shared stop event.
                    raise RuntimeError("telemetry pump worker must be joined before restart")
                return
            self._fatal_failures.clear()
            self._history.clear()
            self._error = None
            self._connected = False
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="openplanet-telemetry", daemon=True
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        with self._condition:
            self._active_stops += 1
            thread = self._thread
            self._stop.set()
            self._connected = False
            self._condition.notify_all()
        try:
            try:
                self.client.close()  # interrupt a blocking recv
            except BaseException as exc:
                self._record_failure("stop close", exc)
            finally:
                with self._condition:
                    self._connected = False
                    self._condition.notify_all()
            if thread is not None:
                try:
                    thread.join(timeout_s)
                except BaseException as exc:
                    self._record_failure("stop join", exc)
                    self._raise_if_failed()
                if thread.is_alive():
                    with self._condition:
                        failures = tuple(self._fatal_failures)
                    detail = self._failure_detail(failures)
                    cause = failures[0][1] if failures else None
                    raise RuntimeError(f"telemetry thread did not stop{detail}") from cause
                with self._condition:
                    if self._thread is thread:
                        self._thread = None
            self._raise_if_failed()
        finally:
            with self._condition:
                self._active_stops -= 1
                self._condition.notify_all()

    @staticmethod
    def _failure_detail(failures: tuple[tuple[str, BaseException], ...]) -> str:
        if not failures:
            return ""
        return "; " + "; ".join(
            f"{phase}: {type(exc).__name__}: {exc}" for phase, exc in failures
        )

    def _record_failure(self, phase: str, exc: BaseException) -> None:
        with self._condition:
            self._fatal_failures.append((phase, exc))
            self._error = "telemetry pump failed" + self._failure_detail(
                tuple(self._fatal_failures)
            )
            self._connected = False
            self._stop.set()
            self._condition.notify_all()

    def _raise_if_failed(self) -> None:
        with self._condition:
            failures = tuple(self._fatal_failures)
        if failures:
            raise TelemetryDisconnected(
                "telemetry pump failed" + self._failure_detail(failures)
            ) from failures[0][1]

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    self.client.connect()
                    with self._condition:
                        if self._stop.is_set():
                            break
                        self._connected = True
                        self._error = None
                        self.connection_count += 1
                        self._history.clear()
                        self._condition.notify_all()
                    while not self._stop.is_set():
                        incoming = self.client.read()
                        with self._condition:
                            if self._stop.is_set():
                                break
                            frame = replace(
                                incoming,
                                receive_generation=self.connection_count,
                            )
                            self._latest = frame
                            self._history.append(frame)
                            self.received_frames += 1
                            self._condition.notify_all()
                except (OSError, TimeoutError, TelemetryDisconnected, RuntimeError) as exc:
                    if not self._stop.is_set():
                        with self._condition:
                            self._error = f"{type(exc).__name__}: {exc}"
                            self._condition.notify_all()
                except BaseException as exc:
                    self._record_failure("worker", exc)
                finally:
                    with self._condition:
                        self._connected = False
                        self._condition.notify_all()
                    try:
                        self.client.close()
                    except BaseException as exc:
                        self._record_failure("worker close", exc)
                    finally:
                        with self._condition:
                            self._connected = False
                            self._condition.notify_all()
                self._stop.wait(self.reconnect_delay_s)
        except BaseException as exc:
            self._record_failure("worker", exc)
        finally:
            with self._condition:
                self._connected = False
                self._condition.notify_all()

    def wait_for_frame(
        self,
        *,
        after_received_ns: int | None = None,
        valid_only: bool = True,
        timeout_s: float = 1.0,
    ) -> TelemetryFrame:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                self._raise_if_failed()
                if self._stop.is_set():
                    raise TelemetryDisconnected("telemetry pump stopped")
                frame = self._latest
                if frame is not None:
                    is_new = (
                        after_received_ns is None
                        or frame.received_monotonic_ns > after_received_ns
                    )
                    from_current_connection = (
                        self._connected
                        and frame.receive_generation == self.connection_count
                        and self.connection_count > 0
                    )
                    if (
                        from_current_connection
                        and is_new
                        and (frame.valid or not valid_only)
                    ):
                        return frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = f"; last error: {self._error}" if self._error else ""
                    raise TimeoutError(f"no fresh telemetry within {timeout_s:.3f}s{detail}")
                self._condition.wait(remaining)
