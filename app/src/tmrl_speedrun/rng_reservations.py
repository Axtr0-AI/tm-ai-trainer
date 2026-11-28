"""Bounded, durable-before-take RNG reservations (not sampled-action evidence).

This deliberately does not know any probability distribution or import torch. An
integration must provide an ``advance`` callback reproducing one action's exact
generator calls, order, shapes, dtype, device and generator implementation. The
callback receives/returns the *complete* serialized generator state, including
normal-sample caches. Actual policy sampling must start from the reservation's
before-state and verify its resulting after-state before applying controls.

``commit`` runs only on the worker and must synchronously make the entire block
durable (including fsync) before returning None. Nothing is available to ``take``
before that return. Neither callback runs while the queue lock is held.

These version-1 reservation blocks are a different protocol from the historical
collector RNG v2 sampled-action journal. A reservation does not identify an actor,
observation, sampling time, accepted transition, or physically executed action.
``taken_count`` is volatile queue bookkeeping, NOT durable execution evidence.
After a crash the reserved tail is ambiguous without a separate authenticated
consumption protocol. This module intentionally implements no automatic resume.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

RNG_RESERVATION_SCHEMA_VERSION = 1
RNG_RESERVATION_KIND = "tmrl_collector_rng_reservation_block_v1"
_ZERO_SHA256 = "0" * 64
_HASH_DOMAIN = b"tmrl.collector.rng-reservation.block.v1\0"


class RNGReservationError(RuntimeError):
    """The reservation contract failed; callers must keep controls neutral."""


class RNGReservationUnavailable(RNGReservationError):
    """No committed slot is ready; never wait with driving controls applied."""


def _positive_integer(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _digest(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _state(value: bytes, *, expected_length: int | None = None) -> bytes:
    if not isinstance(value, bytes) or not value:
        raise ValueError("RNG state must be non-empty immutable bytes")
    if expected_length is not None and len(value) != expected_length:
        raise ValueError("RNG state length changed while reserving a block")
    return value


def _timeout(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout must be a finite non-negative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError("timeout must be a finite non-negative number")
    return float(value)


@dataclass(frozen=True, slots=True)
class RNGReservationBlock:
    """Immutable state chain; states[0] precedes the first reserved draw slot."""

    identity_sha256: str
    first_index: int
    states: tuple[bytes, ...]
    previous_block_sha256: str = _ZERO_SHA256
    block_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        _digest(self.identity_sha256, "identity_sha256")
        _digest(self.previous_block_sha256, "previous_block_sha256")
        _positive_integer(self.first_index, "first_index")
        if not isinstance(self.states, tuple) or len(self.states) < 2:
            raise ValueError("a reservation block requires a tuple of at least two states")
        size = len(_state(self.states[0]))
        for state in self.states[1:]:
            _state(state, expected_length=size)
        digest = hashlib.sha256(_HASH_DOMAIN + self._payload_bytes()).hexdigest()
        object.__setattr__(self, "block_sha256", digest)

    @property
    def count(self) -> int:
        return len(self.states) - 1

    @property
    def last_index(self) -> int:
        return self.first_index + self.count - 1

    def _payload(self) -> dict[str, object]:
        return {
            "schema_version": RNG_RESERVATION_SCHEMA_VERSION,
            "kind": RNG_RESERVATION_KIND,
            "identity_sha256": self.identity_sha256,
            "first_index": self.first_index,
            "previous_block_sha256": self.previous_block_sha256,
            "states_b64": [base64.b64encode(state).decode("ascii") for state in self.states],
        }

    def _payload_bytes(self) -> bytes:
        return json.dumps(self._payload(), sort_keys=True, separators=(",", ":")).encode("ascii")

    def to_bytes(self) -> bytes:
        payload = self._payload()
        payload["block_sha256"] = self.block_sha256
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")

    def verify_successor(self, previous: RNGReservationBlock) -> None:
        """Verify block-level identity, sequence, digest and exact state continuity."""
        if (
            self.identity_sha256 != previous.identity_sha256
            or self.first_index != previous.last_index + 1
            or self.previous_block_sha256 != previous.block_sha256
            or self.states[0] != previous.states[-1]
        ):
            raise RNGReservationError("RNG reservation block chain is inconsistent")

    @classmethod
    def from_bytes(cls, encoded: bytes) -> RNGReservationBlock:
        """Decode exactly this canonical protocol; never reinterpret older journals."""
        try:
            payload = json.loads(encoded)
            if not isinstance(payload, dict) or set(payload) != {
                "schema_version", "kind", "identity_sha256", "first_index",
                "previous_block_sha256", "states_b64", "block_sha256",
            }:
                raise ValueError("reservation record fields do not match schema")
            if (
                type(payload["schema_version"]) is not int
                or payload["schema_version"] != RNG_RESERVATION_SCHEMA_VERSION
                or payload["kind"] != RNG_RESERVATION_KIND
            ):
                raise ValueError("unsupported RNG reservation protocol")
            encoded_states = payload["states_b64"]
            if not isinstance(encoded_states, list) or any(
                not isinstance(state, str) for state in encoded_states
            ):
                raise ValueError("reservation states must be base64 strings")
            states = tuple(base64.b64decode(state, validate=True) for state in encoded_states)
            block = cls(
                identity_sha256=payload["identity_sha256"],
                first_index=payload["first_index"],
                states=states,
                previous_block_sha256=payload["previous_block_sha256"],
            )
            if block.block_sha256 != payload["block_sha256"] or block.to_bytes() != encoded:
                raise ValueError("reservation block hash or canonical encoding mismatch")
            return block
        except (TypeError, ValueError, UnicodeError) as exc:
            raise RNGReservationError(f"invalid RNG reservation block: {exc}") from exc


@dataclass(frozen=True, slots=True)
class RNGReservation:
    """A durable random-input slot, explicitly not proof an action was sampled."""

    index: int
    before_state: bytes
    after_state: bytes
    block_sha256: str

    def verify_after_state(self, actual_state: bytes) -> None:
        """Fail closed if real policy sampling consumed a different generator stream."""
        try:
            _state(actual_state, expected_length=len(self.after_state))
        except ValueError as exc:
            raise RNGReservationError("sampled RNG state does not match reservation") from exc
        if actual_state != self.after_state:
            raise RNGReservationError("sampled RNG state does not match reservation")


@dataclass(frozen=True, slots=True)
class RNGReservationSnapshot:
    ready_count: int
    inflight_count: int
    uncertain_count: int
    capacity: int
    committed_count: int
    taken_count: int
    abandoned_count: int
    reserved_through_index: int
    taken_through_index: int
    sealed: bool
    closed: bool
    worker_alive: bool
    failure: str | None


class AsyncRNGReservations:
    """Single producer with a bounded ready-plus-building/committing slot count.

    Consumption is nonblocking except for a short in-memory lock. Fixed-size
    blocks are generated only when there is room for the entire block, so a
    capacity not divisible by block_size can leave some capacity unused.
    ``wait_ready``, ``drain`` and ``close`` are startup/neutral-shutdown operations,
    never control-loop operations. Callers own durable consumption/crash recovery.
    """

    def __init__(
        self,
        *,
        identity_sha256: str,
        initial_state: bytes,
        next_reservation_index: int,
        advance: Callable[[bytes], bytes],
        commit: Callable[[RNGReservationBlock], object],
        block_size: int,
        capacity: int,
        previous_block_sha256: str = _ZERO_SHA256,
    ) -> None:
        self._identity = _digest(identity_sha256, "identity_sha256")
        self._state = _state(initial_state)
        self._next_index = _positive_integer(next_reservation_index, "next_reservation_index")
        self._block_size = _positive_integer(block_size, "block_size")
        self._capacity = _positive_integer(capacity, "capacity")
        if self._block_size > self._capacity:
            raise ValueError("block_size must not exceed capacity")
        if not callable(advance) or not callable(commit):
            raise ValueError("advance and commit must be callable")
        self._previous_hash = _digest(previous_block_sha256, "previous_block_sha256")
        self._advance = advance
        self._commit = commit
        self._condition = threading.Condition()
        self._ready: deque[RNGReservation] = deque()
        self._inflight = 0
        self._uncertain = 0
        self._committed = 0
        self._taken = 0
        self._abandoned = 0
        self._reserved_through = self._next_index - 1
        self._taken_through = self._next_index - 1
        self._sealed = False
        self._closed = False
        self._failure: BaseException | None = None
        self._worker = threading.Thread(
            target=self._run, name="tmrl-rng-reservations", daemon=True,
        )
        self._worker.start()

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise RNGReservationError("RNG reservation worker failed") from self._failure

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    while not self._sealed and (
                        len(self._ready) + self._block_size > self._capacity
                    ):
                        self._condition.wait()
                    if self._sealed:
                        return
                    self._inflight = self._block_size
                # No producer callback, hashing, or persistence holds the queue lock.
                states = [self._state]
                for _ in range(self._block_size):
                    states.append(_state(
                        self._advance(states[-1]), expected_length=len(self._state),
                    ))
                block = RNGReservationBlock(
                    identity_sha256=self._identity,
                    first_index=self._next_index,
                    states=tuple(states),
                    previous_block_sha256=self._previous_hash,
                )
                if self._commit(block) is not None:
                    raise RNGReservationError(
                        "commit must return None only after durable completion"
                    )
                slots = tuple(
                    RNGReservation(
                        index=block.first_index + offset,
                        before_state=block.states[offset],
                        after_state=block.states[offset + 1],
                        block_sha256=block.block_sha256,
                    )
                    for offset in range(block.count)
                )
                with self._condition:
                    self._state = block.states[-1]
                    self._next_index = block.last_index + 1
                    self._previous_hash = block.block_sha256
                    self._reserved_through = block.last_index
                    self._committed += block.count
                    self._inflight = 0
                    if self._closed:
                        self._abandoned += block.count
                    else:
                        self._ready.extend(slots)
                    self._condition.notify_all()
                # Do not retain an old block while constructing the next one.
                del states, block, slots
        except BaseException as exc:
            with self._condition:
                self._failure = exc
                self._sealed = True
                # A callback may have written bytes before failing. Do not count
                # those slots as committed, available, or definitely absent.
                self._uncertain = self._inflight
                self._inflight = 0
                self._condition.notify_all()

    def take(self) -> RNGReservation:
        """Take one already-durable slot; NEVER waits for generation or fsync."""
        with self._condition:
            self._raise_failure()
            if self._closed:
                raise RNGReservationError("RNG reservations are closed")
            if not self._ready:
                raise RNGReservationUnavailable("no durably committed RNG reservation is ready")
            slot = self._ready.popleft()
            self._taken += 1
            self._taken_through = slot.index
            self._condition.notify_all()
            return slot

    def wait_ready(self, *, timeout: float, minimum: int = 1) -> None:
        """Startup-only bounded wait; a timeout does not turn slots into durable ones."""
        deadline = time.monotonic() + _timeout(timeout)
        _positive_integer(minimum, "minimum")
        if minimum > self._capacity:
            raise ValueError("minimum must not exceed capacity")
        with self._condition:
            while True:
                self._raise_failure()
                if self._closed:
                    raise RNGReservationError("RNG reservations are closed")
                if len(self._ready) >= minimum:
                    return
                if self._sealed and self._inflight == 0:
                    raise RNGReservationUnavailable(
                        "sealed RNG reservations cannot satisfy readiness"
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RNGReservationUnavailable(
                        "timed out waiting for durable RNG reservations"
                    )
                self._condition.wait(remaining)

    def seal(self) -> None:
        """Stop refilling; allow an in-flight commit and ready-slot consumption to finish."""
        with self._condition:
            self._sealed = True
            self._condition.notify_all()

    def drain(self, *, timeout: float) -> RNGReservationSnapshot:
        """Seal and await the in-flight commit; this does not consume ready slots."""
        timeout = _timeout(timeout)
        self.seal()
        self._worker.join(timeout)
        if self._worker.is_alive():
            raise RNGReservationError("RNG reservation drain timed out; worker is still active")
        with self._condition:
            self._raise_failure()
        return self.snapshot()

    def close(self, *, timeout: float) -> RNGReservationSnapshot:
        """Prevent further takes, abandon unused slots, and await any in-flight commit.

        Timeout is a failed shutdown, not proof that persistence has stopped.
        The caller must remain neutral and may retry close after the worker exits.
        """
        timeout = _timeout(timeout)
        with self._condition:
            self._closed = True
            self._sealed = True
            self._abandoned += len(self._ready)
            self._ready.clear()
            self._condition.notify_all()
        self._worker.join(timeout)
        if self._worker.is_alive():
            raise RNGReservationError("RNG reservation close timed out; worker is still active")
        with self._condition:
            self._raise_failure()
        return self.snapshot()

    def snapshot(self) -> RNGReservationSnapshot:
        """Read in-memory counters; never touch the persistence callback or RNG."""
        with self._condition:
            return RNGReservationSnapshot(
                ready_count=len(self._ready), inflight_count=self._inflight,
                uncertain_count=self._uncertain,
                capacity=self._capacity, committed_count=self._committed,
                taken_count=self._taken, abandoned_count=self._abandoned,
                reserved_through_index=self._reserved_through,
                taken_through_index=self._taken_through, sealed=self._sealed,
                closed=self._closed, worker_alive=self._worker.is_alive(),
                failure=None if self._failure is None else repr(self._failure),
            )
