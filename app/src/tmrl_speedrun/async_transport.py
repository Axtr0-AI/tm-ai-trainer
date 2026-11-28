"""Authenticated fake-runtime transport for the future Windows/WSL split.

This module is intentionally not connected to Trackmania, the live controller, SAC, or the
training CLI.  It provides a blocking, single-writer loopback TCP boundary that integration
tests can exercise with fake learner callbacks.  Durable ownership and ordering remain in
``async_durability``; this module only coordinates those already-validated primitives.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import socket
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import islice
from typing import Any, Final, Self, cast

from tmrl_speedrun.async_durability import (
    DurableCollectorSpool,
    DurableLearnerJournal,
    _begin_diagnostics,
    _finish_diagnostics,
    diagnostic_phase,
)
from tmrl_speedrun.async_ipc import (
    MAX_ACTOR_PAYLOAD_BYTES,
    MAX_FRAME_BYTES,
    ActorSnapshotMetadata,
    AsyncProtocolError,
    FrameDecoder,
    MessageType,
    SessionHello,
    TransitionAck,
    TransitionRecord,
    WireMessage,
    canonical_json_bytes,
    encode_wire_message,
    generate_auth_challenge,
    handshake_proof,
    validate_ipc_endpoint,
    validate_session_pair,
    verify_handshake_proof,
)

TRANSPORT_SCHEMA_VERSION: Final = 1
_TOKEN_HEX_LENGTH: Final = 64

ActorProvider = Callable[[], tuple[ActorSnapshotMetadata, bytes] | None]
ActorSink = Callable[[ActorSnapshotMetadata, bytes], None]
FakeLearnerCallback = Callable[[TransitionRecord, DurableLearnerJournal], None]
StopCallback = Callable[[str, DurableLearnerJournal], None]


class AsyncTransportError(AsyncProtocolError):
    """Base error for the bounded TCP coordinator."""


class RetryableTransportError(AsyncTransportError):
    """A connection-level failure for which durable-spool resend is safe."""


class TransportTimeout(RetryableTransportError):
    """A bounded socket operation exceeded its configured deadline."""


class TransportClosed(RetryableTransportError):
    """The peer closed or reset a session before the expected response."""


class TransportBackpressure(AsyncTransportError):
    """The durable spool reached its configured hard limit; no record was dropped."""


class DropConnectionAfterJournal(Exception):
    """Fake-callback signal used to exercise crash-after-fsync recovery."""


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        detail = []
        if missing:
            detail.append(f"missing={','.join(missing)}")
        if unknown:
            detail.append(f"unknown={','.join(unknown)}")
        raise AsyncTransportError(f"{context} fields do not match schema ({'; '.join(detail)})")


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AsyncTransportError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _positive_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AsyncTransportError(f"{context} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise AsyncTransportError(f"{context} must be finite and positive")
    return normalized


def _sha256(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise AsyncTransportError(f"{context} must be a SHA-256 hex digest")
    return value.lower()


def _auth_token(value: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != _TOKEN_HEX_LENGTH
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise AsyncTransportError("authentication token must contain exactly 256 bits")
    return value.lower()


def _safe_reason(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 64
        or any(not (character.isalnum() or character in "._:-") for character in value)
    ):
        raise AsyncTransportError("stop reason must be a safe non-empty identifier")
    return value


@dataclass(frozen=True, slots=True)
class SocketTransportConfig:
    """Bounded socket configuration. Literal loopback is the default and expected mode.

    Port zero is accepted only for a fake server's ephemeral test bind. A client always rejects
    port zero. Private LAN/WSL addresses require explicit ``allow_private=True``.
    """

    host: str = "127.0.0.1"
    port: int = 47821
    connect_timeout_s: float = 1.0
    io_timeout_s: float = 1.0
    accept_poll_s: float = 0.1
    reconnect_delay_s: float = 0.01
    max_frame_bytes: int = MAX_FRAME_BYTES
    max_actor_payload_bytes: int = MAX_ACTOR_PAYLOAD_BYTES
    max_inflight: int = 4
    max_spool_records: int = 10_000
    allow_private: bool = False
    write_chunk_bytes: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.port, bool)
            or not isinstance(self.port, int)
            or not 0 <= self.port <= 65535
        ):
            raise AsyncTransportError("transport port must be an integer in [0, 65535]")
        normalized_host = validate_ipc_endpoint(
            self.host,
            1 if self.port == 0 else self.port,
            allow_private=self.allow_private,
        )
        object.__setattr__(self, "host", normalized_host)
        for name in ("connect_timeout_s", "io_timeout_s", "accept_poll_s", "reconnect_delay_s"):
            object.__setattr__(self, name, _positive_float(getattr(self, name), name))
        max_frame = _integer(self.max_frame_bytes, "max_frame_bytes", minimum=1)
        if max_frame > MAX_FRAME_BYTES:
            raise AsyncTransportError("max_frame_bytes exceeds the protocol hard limit")
        max_actor = _integer(self.max_actor_payload_bytes, "max_actor_payload_bytes", minimum=1)
        if max_actor > MAX_ACTOR_PAYLOAD_BYTES:
            raise AsyncTransportError("max_actor_payload_bytes exceeds the protocol hard limit")
        _integer(self.max_inflight, "max_inflight", minimum=1)
        _integer(self.max_spool_records, "max_spool_records", minimum=1)
        if not isinstance(self.allow_private, bool):
            raise AsyncTransportError("allow_private must be boolean")
        if self.write_chunk_bytes is not None:
            _integer(self.write_chunk_bytes, "write_chunk_bytes", minimum=1)


class _WireConnection:
    """One strict message-ID stream plus bounded exact binary reads."""

    def __init__(self, connection: socket.socket, config: SocketTransportConfig) -> None:
        self.socket = connection
        self.config = config
        self.socket.settimeout(config.io_timeout_s)
        self.next_send_id = 0
        self.next_receive_id = 0
        self.bytes_sent = 0
        self.bytes_received = 0

    def close(self) -> None:
        with suppress(OSError):
            self.socket.shutdown(socket.SHUT_RDWR)
        with suppress(OSError):
            self.socket.close()

    def _send_bytes(self, payload: bytes) -> None:
        position = 0
        try:
            while position < len(payload):
                limit = len(payload)
                if self.config.write_chunk_bytes is not None:
                    limit = min(limit, position + self.config.write_chunk_bytes)
                written = self.socket.send(payload[position:limit])
                if written <= 0:
                    raise TransportClosed("socket closed during send")
                position += written
                self.bytes_sent += written
        except TimeoutError as exc:
            raise TransportTimeout("socket send timed out") from exc
        except OSError as exc:
            raise TransportClosed("socket send failed") from exc

    def _receive_exact(self, length: int) -> bytes:
        expected = _integer(length, "binary receive length")
        chunks = bytearray()
        try:
            while len(chunks) < expected:
                chunk = self.socket.recv(expected - len(chunks))
                if not chunk:
                    raise TransportClosed("peer closed the socket")
                chunks.extend(chunk)
                self.bytes_received += len(chunk)
        except TimeoutError as exc:
            raise TransportTimeout("socket receive timed out") from exc
        except OSError as exc:
            raise TransportClosed("socket receive failed") from exc
        return bytes(chunks)

    def send_message(self, message_type: MessageType, payload: dict[str, Any]) -> None:
        frame = encode_wire_message(
            WireMessage(message_type, self.next_send_id, payload),
            max_bytes=self.config.max_frame_bytes,
        )
        self._send_bytes(frame)
        self.next_send_id += 1

    def receive_message(self) -> WireMessage:
        header = self._receive_exact(4)
        frame_length = int.from_bytes(header, "big")
        if frame_length <= 0 or frame_length > self.config.max_frame_bytes:
            raise AsyncTransportError(
                f"invalid wire frame length {frame_length}; "
                f"maximum is {self.config.max_frame_bytes}"
            )
        body = self._receive_exact(frame_length)
        decoder = FrameDecoder(max_bytes=self.config.max_frame_bytes)
        decoded = decoder.feed(header + body)
        if len(decoded) != 1 or decoder.buffered_bytes:
            raise AsyncTransportError("wire frame did not decode to exactly one message")
        message = decoded[0]
        if canonical_json_bytes(message.to_mapping()) != body:
            raise AsyncTransportError("wire frame is not canonical JSON")
        if message.message_id != self.next_receive_id:
            raise AsyncTransportError(
                f"wire message ID mismatch: expected {self.next_receive_id}, "
                f"observed {message.message_id}"
            )
        self.next_receive_id += 1
        return message

    def send_actor(self, metadata: ActorSnapshotMetadata, payload: bytes) -> None:
        self.send_message("actor_metadata", metadata.to_payload())
        self._send_bytes(payload)

    def receive_actor_bytes(self, metadata: ActorSnapshotMetadata) -> bytes:
        if metadata.payload_bytes > self.config.max_actor_payload_bytes:
            raise AsyncTransportError("actor payload exceeds configured transport limit")
        return self._receive_exact(metadata.payload_bytes)


def _validate_actor(
    metadata: ActorSnapshotMetadata,
    payload: bytes,
    *,
    expected_identity_sha256: str,
    max_payload_bytes: int,
) -> None:
    if not isinstance(payload, bytes):
        raise AsyncTransportError("actor payload must be raw bytes")
    if metadata.continuation_identity_sha256 != expected_identity_sha256:
        raise AsyncTransportError("actor continuation identity mismatch")
    if not payload or len(payload) != metadata.payload_bytes:
        raise AsyncTransportError("actor payload byte length mismatch")
    if len(payload) > max_payload_bytes:
        raise AsyncTransportError("actor payload exceeds configured transport limit")
    observed = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(observed, metadata.payload_sha256):
        raise AsyncTransportError("actor payload SHA-256 mismatch")


def _hello_for_peer(template: SessionHello, learner: SessionHello) -> SessionHello:
    if template.role != "collector" or learner.role != "learner":
        raise AsyncTransportError("transport requires collector and learner session roles")
    adjusted = replace(template, next_transition_id=learner.next_transition_id)
    validate_session_pair(adjusted, learner)
    return adjusted


@dataclass(frozen=True, slots=True)
class LearnerTransportMetrics:
    connections: int
    authenticated_sessions: int
    protocol_failures: int
    retryable_disconnects: int
    transitions_received: int
    duplicate_transitions: int
    clean_stops: int
    queue_depth: int
    accepted_through: int
    checkpointed_through: int
    last_journal_fsync_ms: float
    max_journal_fsync_ms: float
    last_callback_ms: float
    max_callback_ms: float


@dataclass(frozen=True, slots=True)
class CollectorTransportMetrics:
    connection_attempts: int
    authenticated_sessions: int
    reconnects: int
    transitions_sent: int
    acknowledgements: int
    duplicate_acknowledgements: int
    actor_snapshots_applied: int
    clean_stops: int
    queue_depth: int
    inflight: int
    max_inflight_observed: int
    accepted_lag: int
    checkpoint_lag: int
    policy_source_transition_lag: int | None
    last_roundtrip_ms: float
    mean_roundtrip_ms: float
    max_roundtrip_ms: float
    last_actor_delivery_ms: float | None


class AsyncLearnerServer:
    """Serial loopback learner endpoint for fake callbacks and durability tests only."""

    def __init__(
        self,
        *,
        config: SocketTransportConfig,
        auth_token: str,
        journal: DurableLearnerJournal,
        on_transition: FakeLearnerCallback | None = None,
        actor_provider: ActorProvider | None = None,
        on_stop: StopCallback | None = None,
    ) -> None:
        if journal.manifest.hello.role != "learner":
            raise AsyncTransportError("learner server requires a learner journal")
        self.config = config
        self._token = _auth_token(auth_token)
        self.journal = journal
        self.on_transition = on_transition
        self.actor_provider = actor_provider
        self.on_stop = on_stop
        self._listener: socket.socket | None = None
        self._active_socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._stopped = threading.Event()
        self._lock = threading.RLock()
        self._bound_port: int | None = None
        self._fatal_error: BaseException | None = None
        self._connections = 0
        self._authenticated = 0
        self._protocol_failures = 0
        self._retryable_disconnects = 0
        self._transitions = 0
        self._duplicates = 0
        self._clean_stops = 0
        self._last_journal_ms = 0.0
        self._max_journal_ms = 0.0
        self._last_callback_ms = 0.0
        self._max_callback_ms = 0.0

    @property
    def bound_port(self) -> int:
        if self._bound_port is None:
            raise RuntimeError("learner server has not started")
        return self._bound_port

    @property
    def fatal_error(self) -> BaseException | None:
        return self._fatal_error

    def metrics(self) -> LearnerTransportMetrics:
        with self._lock:
            return LearnerTransportMetrics(
                connections=self._connections,
                authenticated_sessions=self._authenticated,
                protocol_failures=self._protocol_failures,
                retryable_disconnects=self._retryable_disconnects,
                transitions_received=self._transitions,
                duplicate_transitions=self._duplicates,
                clean_stops=self._clean_stops,
                queue_depth=self.journal.pending_count,
                accepted_through=self.journal.accepted_through,
                checkpointed_through=self.journal.checkpointed_through,
                last_journal_fsync_ms=self._last_journal_ms,
                max_journal_fsync_ms=self._max_journal_ms,
                last_callback_ms=self._last_callback_ms,
                max_callback_ms=self._max_callback_ms,
            )

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                raise RuntimeError("learner server is already started")
            listener = socket.socket(socket.AF_INET6 if ":" in self.config.host else socket.AF_INET)
            try:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind((self.config.host, self.config.port))
                listener.listen(1)
                listener.settimeout(self.config.accept_poll_s)
            except BaseException:
                listener.close()
                raise
            self._listener = listener
            self._bound_port = int(listener.getsockname()[1])
            self._thread = threading.Thread(
                target=self._serve,
                name="tmrl-fake-async-learner",
                daemon=True,
            )
            self._thread.start()

    def stop(self, *, timeout_s: float = 2.0) -> None:
        self._shutdown.set()
        with self._lock:
            listener = self._listener
            active = self._active_socket
        if active is not None:
            with suppress(OSError):
                active.shutdown(socket.SHUT_RDWR)
        if listener is not None:
            with suppress(OSError):
                listener.close()
        thread = self._thread
        if thread is not None:
            thread.join(_positive_float(timeout_s, "server stop timeout_s"))
            if thread.is_alive():
                raise RuntimeError("learner server did not stop within the deadline")

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()

    def _serve(self) -> None:
        try:
            while not self._shutdown.is_set():
                listener = self._listener
                if listener is None:
                    break
                try:
                    connection, _address = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._shutdown.is_set():
                        break
                    raise
                with self._lock:
                    self._connections += 1
                    self._active_socket = connection
                try:
                    self._handle_connection(connection)
                except RetryableTransportError:
                    with self._lock:
                        self._retryable_disconnects += 1
                except AsyncProtocolError:
                    with self._lock:
                        self._protocol_failures += 1
                finally:
                    with suppress(OSError):
                        connection.close()
                    with self._lock:
                        self._active_socket = None
        except BaseException as exc:
            self._fatal_error = exc
        finally:
            self._stopped.set()

    def _send_error(self, wire: _WireConnection, code: str) -> None:
        with suppress(RetryableTransportError):
            wire.send_message(
                "error",
                {"schema_version": TRANSPORT_SCHEMA_VERSION, "code": code, "fatal": True},
            )

    def _server_snapshot(self) -> tuple[ActorSnapshotMetadata, bytes] | None:
        if self.actor_provider is None:
            return None
        snapshot = self.actor_provider()
        if snapshot is None:
            return None
        metadata, payload = snapshot
        _validate_actor(
            metadata,
            payload,
            expected_identity_sha256=self.journal.manifest.hello.continuation_identity_sha256,
            max_payload_bytes=self.config.max_actor_payload_bytes,
        )
        if metadata.source_transition_id > self.journal.accepted_through:
            raise AsyncTransportError("actor snapshot source transition exceeds learner journal")
        return metadata, payload

    def _maybe_send_actor(
        self,
        wire: _WireConnection,
        *,
        snapshot: tuple[ActorSnapshotMetadata, bytes] | None,
        last_revision: int,
    ) -> int:
        if snapshot is None:
            return last_revision
        metadata, payload = snapshot
        if metadata.actor_revision < last_revision:
            raise AsyncTransportError("actor provider revision regressed")
        if metadata.actor_revision == last_revision:
            return last_revision
        wire.send_actor(metadata, payload)
        return metadata.actor_revision

    def _handle_connection(self, connection: socket.socket) -> None:
        wire = _WireConnection(connection, self.config)
        authenticated = False
        try:
            server_hello = self.journal.current_hello()
            challenge = generate_auth_challenge()
            wire.send_message(
                "server_challenge",
                {
                    "schema_version": TRANSPORT_SCHEMA_VERSION,
                    "challenge": challenge,
                    "hello": server_hello.to_payload(),
                },
            )
            message = wire.receive_message()
            if message.message_type != "session_hello":
                raise AsyncTransportError("first collector message must be session_hello")
            _exact_keys(
                message.payload,
                frozenset({"schema_version", "hello", "client_challenge", "proof"}),
                "session hello envelope",
            )
            if message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                raise AsyncTransportError("transport schema version mismatch")
            raw_hello = message.payload["hello"]
            if not isinstance(raw_hello, dict):
                raise AsyncTransportError("session hello must be an object")
            collector_hello = SessionHello.from_payload(raw_hello)
            validate_session_pair(server_hello, collector_hello)
            client_challenge = _sha256(
                message.payload["client_challenge"], "client authentication challenge"
            )
            proof = _sha256(message.payload["proof"], "collector authentication proof")
            verify_handshake_proof(self._token, challenge, raw_hello, proof)

            initial_actor = self._server_snapshot()
            ready = {
                "schema_version": TRANSPORT_SCHEMA_VERSION,
                "hello": server_hello.to_payload(),
                "accepted_through": self.journal.accepted_through,
                "checkpointed_through": self.journal.checkpointed_through,
                "chain_sha256": self.journal.chain_sha256,
                "actor_available": initial_actor is not None,
            }
            ready_proof = handshake_proof(self._token, client_challenge, ready)
            wire.send_message("session_ready", {**ready, "proof": ready_proof})
            authenticated = True
            with self._lock:
                self._authenticated += 1
            last_actor_revision = -1
            last_actor_revision = self._maybe_send_actor(
                wire, snapshot=initial_actor, last_revision=last_actor_revision
            )

            while not self._shutdown.is_set():
                message = wire.receive_message()
                if message.message_type == "transition":
                    transition = TransitionRecord.from_payload(
                        message.payload,
                        observation_dim=server_hello.observation_dim,
                        action_dim=server_hello.action_dim,
                        component_names=server_hello.reward_components,
                    )
                    started = time.perf_counter_ns()
                    ack = self.journal.append(transition)
                    journal_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                    with self._lock:
                        self._last_journal_ms = journal_ms
                        self._max_journal_ms = max(self._max_journal_ms, journal_ms)
                        self._transitions += 1
                        if ack.duplicate:
                            self._duplicates += 1
                    if not ack.duplicate and self.on_transition is not None:
                        callback_started = time.perf_counter_ns()
                        try:
                            self.on_transition(transition, self.journal)
                        finally:
                            callback_ms = (time.perf_counter_ns() - callback_started) / 1_000_000.0
                            with self._lock:
                                self._last_callback_ms = callback_ms
                                self._max_callback_ms = max(self._max_callback_ms, callback_ms)
                    latest_actor = self._server_snapshot()
                    last_actor_revision = self._maybe_send_actor(
                        wire,
                        snapshot=latest_actor,
                        last_revision=last_actor_revision,
                    )
                    response = TransitionAck(
                        transition_id=transition.transition_id,
                        content_sha256=transition.content_sha256,
                        accepted_through=self.journal.accepted_through,
                        checkpointed_through=self.journal.checkpointed_through,
                        duplicate=ack.duplicate,
                    )
                    wire.send_message("transition_ack", response.to_payload())
                    continue
                if message.message_type == "heartbeat":
                    _exact_keys(message.payload, frozenset({"schema_version"}), "heartbeat")
                    if message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                        raise AsyncTransportError("heartbeat schema version mismatch")
                    latest_actor = self._server_snapshot()
                    last_actor_revision = self._maybe_send_actor(
                        wire,
                        snapshot=latest_actor,
                        last_revision=last_actor_revision,
                    )
                    wire.send_message(
                        "metrics",
                        {
                            "schema_version": TRANSPORT_SCHEMA_VERSION,
                            "accepted_through": self.journal.accepted_through,
                            "checkpointed_through": self.journal.checkpointed_through,
                            "chain_sha256": self.journal.chain_sha256,
                            "queue_depth": self.journal.pending_count,
                            "actor_revision": max(last_actor_revision, 0),
                        },
                    )
                    continue
                if message.message_type == "stop_request":
                    _exact_keys(
                        message.payload,
                        frozenset({"schema_version", "reason"}),
                        "stop request",
                    )
                    if message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                        raise AsyncTransportError("stop request schema version mismatch")
                    reason = _safe_reason(message.payload["reason"])
                    if self.on_stop is not None:
                        callback_started = time.perf_counter_ns()
                        try:
                            self.on_stop(reason, self.journal)
                        finally:
                            callback_ms = (time.perf_counter_ns() - callback_started) / 1_000_000.0
                            with self._lock:
                                self._last_callback_ms = callback_ms
                                self._max_callback_ms = max(self._max_callback_ms, callback_ms)
                    wire.send_message(
                        "stop_ack",
                        {
                            "schema_version": TRANSPORT_SCHEMA_VERSION,
                            "reason": reason,
                            "accepted_through": self.journal.accepted_through,
                            "checkpointed_through": self.journal.checkpointed_through,
                            "chain_sha256": self.journal.chain_sha256,
                        },
                    )
                    with self._lock:
                        self._clean_stops += 1
                    return
                raise AsyncTransportError(
                    f"unexpected authenticated collector message {message.message_type!r}"
                )
        except DropConnectionAfterJournal:
            raise TransportClosed("fake learner dropped connection after journal fsync") from None
        except AsyncProtocolError:
            if authenticated:
                self._send_error(wire, "protocol_violation")
            raise
        except BaseException:
            if authenticated:
                self._send_error(wire, "learner_callback_failed")
            raise
        finally:
            wire.close()


class CollectorCoordinator:
    """Windows-side durable sender with bounded inflight and reconnect/resend."""

    def __init__(
        self,
        *,
        config: SocketTransportConfig,
        auth_token: str,
        spool: DurableCollectorSpool,
        actor_sink: ActorSink | None = None,
    ) -> None:
        if config.port == 0:
            raise AsyncTransportError("collector client cannot connect to ephemeral port zero")
        if spool.manifest.hello.role != "collector":
            raise AsyncTransportError("collector coordinator requires a collector spool")
        self.config = config
        self._token = _auth_token(auth_token)
        self.spool = spool
        self.actor_sink = actor_sink
        # Serialize admission and its WAL barrier even if a diagnostic caller
        # submits concurrently. Checkpoint compaction only frees capacity.
        self._enqueue_lock = threading.RLock()
        self._wire: _WireConnection | None = None
        self._server_accepted = spool.checkpointed_through
        self._server_checkpointed = spool.checkpointed_through
        self._session_sent_through = spool.checkpointed_through
        self._latest_actor: ActorSnapshotMetadata | None = None
        self._connection_attempts = 0
        self._authenticated = 0
        self._reconnects = 0
        self._transitions_sent = 0
        self._acks = 0
        self._duplicate_acks = 0
        self._actors = 0
        self._clean_stops = 0
        self._inflight = 0
        self._max_inflight = 0
        self._last_rtt_ms = 0.0
        self._total_rtt_ms = 0.0
        self._max_rtt_ms = 0.0
        self._last_actor_delivery_ms: float | None = None

    @property
    def connected(self) -> bool:
        return self._wire is not None

    def close(self) -> None:
        wire = self._wire
        self._wire = None
        self._inflight = 0
        if wire is not None:
            wire.close()

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def enqueue(
        self, transition: TransitionRecord, *, diagnostics: dict[str, Any] | None = None,
    ) -> TransitionAck:
        """Durably enqueue one record, failing before append at the hard queue limit."""

        _begin_diagnostics(
            diagnostics, operation="coordinator_enqueue", transition_id=transition.transition_id,
        )
        try:
            with self._enqueue_lock:
                with diagnostic_phase(diagnostics, "capacity_check"):
                    if self.spool.pending_count >= self.config.max_spool_records:
                        raise TransportBackpressure(
                            "collector durable spool is full; "
                            "collection must stop without dropping data"
                        )
                with diagnostic_phase(diagnostics, "spool_append"):
                    if diagnostics is None:
                        ack = self.spool.append(transition)
                    else:
                        append_diagnostics: dict[str, Any] = {}
                        diagnostics["append"] = append_diagnostics
                        ack = self.spool.append(transition, diagnostics=append_diagnostics)
            if diagnostics is not None:
                diagnostics["completed"] = True
            return ack
        finally:
            _finish_diagnostics(diagnostics)

    def batch_capacity(self, max_count: int = 8) -> int:
        """Bound a custody prefix before committing it; never relax hard/generation limits."""
        if type(max_count) is not int or not 1 <= max_count <= 8:
            raise AsyncTransportError("batch capacity requires integer1..8")
        with self._enqueue_lock:
            available = self.config.max_spool_records - self.spool.pending_count
            if self.spool.audit_retention is not None:
                available = min(available, 5000 - self.spool.pending_count)
            return max(0, min(max_count, available))

    def enqueue_batch(
        self, transitions: Sequence[TransitionRecord], *,
        diagnostics: dict[str, Any] | None = None,
    ) -> tuple[TransitionAck, ...]:
        """Commit1..8 already-custodied rows behind one collector WAL fsync barrier."""
        if not isinstance(transitions, Sequence):
            raise AsyncTransportError("batch enqueue requires1..8 transitions")
        prefix = tuple(islice(transitions, 9))
        if not 1 <= len(prefix) <= 8 or len(transitions) != len(prefix):
            raise AsyncTransportError("batch enqueue requires1..8 transitions")
        _begin_diagnostics(diagnostics, operation="coordinator_enqueue_batch",
                           transition_id=prefix[0].transition_id)
        try:
            with self._enqueue_lock:
                if len(prefix) > self.batch_capacity():
                    raise TransportBackpressure("batch would exceed hard queue/generation capacity")
                append_diagnostics: dict[str, Any] | None = {} if diagnostics is not None else None
                if diagnostics is not None:
                    diagnostics["append"] = append_diagnostics
                acknowledgements = self.spool.append_batch(
                    prefix, diagnostics=append_diagnostics,
                )
            if diagnostics is not None:
                diagnostics.update(completed=True, batch_count=len(prefix))
            return acknowledgements
        finally:
            _finish_diagnostics(diagnostics)

    def metrics(self) -> CollectorTransportMetrics:
        accepted_lag = max(0, self.spool.accepted_through - self._server_accepted)
        checkpoint_lag = max(0, self.spool.accepted_through - self._server_checkpointed)
        policy_lag: int | None = None
        if self._latest_actor is not None:
            policy_lag = max(
                0,
                self.spool.accepted_through - self._latest_actor.source_transition_id,
            )
        mean = self._total_rtt_ms / self._acks if self._acks else 0.0
        return CollectorTransportMetrics(
            connection_attempts=self._connection_attempts,
            authenticated_sessions=self._authenticated,
            reconnects=self._reconnects,
            transitions_sent=self._transitions_sent,
            acknowledgements=self._acks,
            duplicate_acknowledgements=self._duplicate_acks,
            actor_snapshots_applied=self._actors,
            clean_stops=self._clean_stops,
            queue_depth=self.spool.pending_count,
            inflight=self._inflight,
            max_inflight_observed=self._max_inflight,
            accepted_lag=accepted_lag,
            checkpoint_lag=checkpoint_lag,
            policy_source_transition_lag=policy_lag,
            last_roundtrip_ms=self._last_rtt_ms,
            mean_roundtrip_ms=mean,
            max_roundtrip_ms=self._max_rtt_ms,
            last_actor_delivery_ms=self._last_actor_delivery_ms,
        )

    def _connect_socket(self) -> socket.socket:
        address_family = socket.AF_INET6 if ":" in self.config.host else socket.AF_INET
        connection = socket.socket(address_family)
        connection.settimeout(self.config.connect_timeout_s)
        try:
            connection.connect((self.config.host, self.config.port))
        except TimeoutError as exc:
            connection.close()
            raise TransportTimeout("collector connect timed out") from exc
        except OSError as exc:
            connection.close()
            raise TransportClosed("collector could not connect to learner") from exc
        return connection

    def connect(self) -> None:
        if self._wire is not None:
            raise RuntimeError("collector is already connected")
        self._connection_attempts += 1
        connection = self._connect_socket()
        wire = _WireConnection(connection, self.config)
        try:
            challenge_message = wire.receive_message()
            if challenge_message.message_type != "server_challenge":
                raise AsyncTransportError("first learner message must be server_challenge")
            _exact_keys(
                challenge_message.payload,
                frozenset({"schema_version", "challenge", "hello"}),
                "server challenge",
            )
            if challenge_message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                raise AsyncTransportError("transport schema version mismatch")
            challenge = _sha256(
                challenge_message.payload["challenge"], "server authentication challenge"
            )
            raw_server_hello = challenge_message.payload["hello"]
            if not isinstance(raw_server_hello, dict):
                raise AsyncTransportError("server hello must be an object")
            server_hello = SessionHello.from_payload(raw_server_hello)
            collector_hello = _hello_for_peer(self.spool.manifest.hello, server_hello)
            client_challenge = generate_auth_challenge()
            hello_payload = collector_hello.to_payload()
            proof = handshake_proof(self._token, challenge, hello_payload)
            wire.send_message(
                "session_hello",
                {
                    "schema_version": TRANSPORT_SCHEMA_VERSION,
                    "hello": hello_payload,
                    "client_challenge": client_challenge,
                    "proof": proof,
                },
            )
            ready_message = wire.receive_message()
            if ready_message.message_type == "error":
                self._raise_remote_error(ready_message.payload)
            if ready_message.message_type != "session_ready":
                raise AsyncTransportError("learner did not return session_ready")
            _exact_keys(
                ready_message.payload,
                frozenset(
                    {
                        "schema_version",
                        "hello",
                        "accepted_through",
                        "checkpointed_through",
                        "chain_sha256",
                        "actor_available",
                        "proof",
                    }
                ),
                "session ready",
            )
            ready = dict(ready_message.payload)
            ready_proof = _sha256(ready.pop("proof"), "learner authentication proof")
            verify_handshake_proof(self._token, client_challenge, ready, ready_proof)
            if ready["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                raise AsyncTransportError("transport schema version mismatch")
            if ready["hello"] != raw_server_hello:
                raise AsyncTransportError("authenticated learner hello changed during handshake")
            authenticated_hello = SessionHello.from_payload(cast(dict[str, Any], ready["hello"]))
            validate_session_pair(collector_hello, authenticated_hello)
            actor_available = ready["actor_available"]
            if not isinstance(actor_available, bool):
                raise AsyncTransportError("actor_available must be boolean")
            accepted = _integer(ready["accepted_through"], "accepted_through")
            checkpointed = _integer(ready["checkpointed_through"], "checkpointed_through")
            chain = _sha256(ready["chain_sha256"], "learner transition chain")
            if accepted != authenticated_hello.next_transition_id - 1:
                raise AsyncTransportError("learner hello/accepted watermark mismatch")
            self._reconcile_watermarks(accepted, checkpointed, chain)
            self._wire = wire
            self._authenticated += 1
            if self._authenticated > 1:
                self._reconnects += 1
            self._session_sent_through = self.spool.checkpointed_through
            if actor_available:
                actor_message = wire.receive_message()
                self._receive_actor(actor_message, wire)
        except BaseException:
            wire.close()
            raise

    def _digest_at(self, transition_id: int) -> str:
        if transition_id == self.spool.checkpointed_through:
            return self.spool.manifest.chain_anchor_sha256
        for record in self.spool.pending_records():
            if record.transition_id == transition_id:
                return record.content_sha256
        raise AsyncTransportError(
            f"learner watermark transition {transition_id} is absent from collector spool"
        )

    def _reconcile_watermarks(self, accepted: int, checkpointed: int, chain: str) -> None:
        if checkpointed > accepted:
            raise AsyncTransportError("learner checkpoint watermark exceeds accepted watermark")
        if checkpointed < self.spool.checkpointed_through:
            raise AsyncTransportError("learner checkpoint watermark regressed behind collector")
        if accepted < checkpointed or accepted > self.spool.accepted_through:
            raise AsyncTransportError("learner accepted watermark is outside collector spool")
        expected_chain = self._digest_at(accepted)
        if not hmac.compare_digest(expected_chain, chain):
            raise AsyncTransportError("learner accepted chain SHA-256 mismatch")
        if checkpointed > self.spool.checkpointed_through:
            checkpoint_digest = self._digest_at(checkpointed)
            reconciliation = TransitionAck(
                transition_id=checkpointed,
                content_sha256=checkpoint_digest,
                accepted_through=accepted,
                checkpointed_through=checkpointed,
                duplicate=True,
            )
            self.spool.acknowledge(reconciliation)
        self._server_accepted = accepted
        self._server_checkpointed = checkpointed

    def _receive_actor(self, message: WireMessage, wire: _WireConnection) -> None:
        if message.message_type != "actor_metadata":
            raise AsyncTransportError("expected actor_metadata before binary actor payload")
        metadata = ActorSnapshotMetadata.from_payload(message.payload)
        payload = wire.receive_actor_bytes(metadata)
        _validate_actor(
            metadata,
            payload,
            expected_identity_sha256=self.spool.manifest.hello.continuation_identity_sha256,
            max_payload_bytes=self.config.max_actor_payload_bytes,
        )
        if self._latest_actor is not None:
            if metadata.actor_revision < self._latest_actor.actor_revision:
                raise AsyncTransportError("received actor revision regressed")
            if metadata.actor_revision == self._latest_actor.actor_revision:
                if not hmac.compare_digest(
                    metadata.payload_sha256, self._latest_actor.payload_sha256
                ):
                    raise AsyncTransportError("same actor revision has different payload")
                return
        if self.actor_sink is not None:
            self.actor_sink(metadata, payload)
        self._latest_actor = metadata
        self._actors += 1
        self._last_actor_delivery_ms = max(
            0.0, (time.time_ns() - metadata.created_unix_ns) / 1_000_000.0
        )

    def _raise_remote_error(self, payload: Mapping[str, Any]) -> None:
        _exact_keys(payload, frozenset({"schema_version", "code", "fatal"}), "remote error")
        if payload["schema_version"] != TRANSPORT_SCHEMA_VERSION or payload["fatal"] is not True:
            raise AsyncTransportError("remote error envelope is invalid")
        code = _safe_reason(payload["code"])
        raise AsyncTransportError(f"learner rejected session: {code}")

    def _receive_until_ack(
        self,
        inflight: dict[int, tuple[TransitionRecord, int]],
    ) -> None:
        wire = self._wire
        if wire is None:
            raise TransportClosed("collector is not connected")
        while True:
            message = wire.receive_message()
            if message.message_type == "actor_metadata":
                self._receive_actor(message, wire)
                continue
            if message.message_type == "error":
                self._raise_remote_error(message.payload)
            if message.message_type != "transition_ack":
                raise AsyncTransportError(
                    f"unexpected learner message while awaiting ACK: {message.message_type!r}"
                )
            ack = TransitionAck.from_payload(message.payload)
            sent = inflight.pop(ack.transition_id, None)
            if sent is None:
                raise AsyncTransportError("learner ACK does not match an inflight transition")
            record, sent_ns = sent
            if not hmac.compare_digest(record.content_sha256, ack.content_sha256):
                raise AsyncTransportError("learner ACK content SHA-256 mismatch")
            if ack.accepted_through < self._server_accepted:
                raise AsyncTransportError("learner accepted ACK watermark regressed")
            if ack.checkpointed_through < self._server_checkpointed:
                raise AsyncTransportError("learner checkpoint ACK watermark regressed")
            self.spool.acknowledge(ack)
            self._server_accepted = ack.accepted_through
            self._server_checkpointed = ack.checkpointed_through
            self._session_sent_through = max(self._session_sent_through, ack.transition_id)
            elapsed_ms = (time.perf_counter_ns() - sent_ns) / 1_000_000.0
            self._last_rtt_ms = elapsed_ms
            self._total_rtt_ms += elapsed_ms
            self._max_rtt_ms = max(self._max_rtt_ms, elapsed_ms)
            self._acks += 1
            if ack.duplicate:
                self._duplicate_acks += 1
            self._inflight = len(inflight)
            return

    def _flush_connected(self, *, max_records: int | None) -> int:
        wire = self._wire
        if wire is None:
            raise TransportClosed("collector is not connected")
        pending = tuple(
            record
            for record in self.spool.pending_records()
            if record.transition_id > self._session_sent_through
        )
        if max_records is not None:
            pending = pending[: _integer(max_records, "max_records", minimum=1)]
        inflight: dict[int, tuple[TransitionRecord, int]] = {}
        next_index = 0
        acknowledged = 0
        while next_index < len(pending) or inflight:
            while next_index < len(pending) and len(inflight) < self.config.max_inflight:
                record = pending[next_index]
                record.verify_content_hash()
                wire.send_message("transition", record.to_payload())
                inflight[record.transition_id] = (record, time.perf_counter_ns())
                next_index += 1
                self._transitions_sent += 1
                self._inflight = len(inflight)
                self._max_inflight = max(self._max_inflight, self._inflight)
            self._receive_until_ack(inflight)
            acknowledged += 1
        return acknowledged

    def flush_pending(
        self,
        *,
        reconnect_attempts: int = 3,
        max_records: int | None = None,
    ) -> int:
        attempts = _integer(reconnect_attempts, "reconnect_attempts")
        completed = 0
        failures = 0
        while True:
            try:
                if self._wire is None:
                    self.connect()
                completed += self._flush_connected(max_records=max_records)
                return completed
            except RetryableTransportError:
                self.close()
                if failures >= attempts:
                    raise
                failures += 1
                time.sleep(self.config.reconnect_delay_s)

    def poll_status(self) -> CollectorTransportMetrics:
        wire = self._wire
        if wire is None:
            raise TransportClosed("collector is not connected")
        wire.send_message("heartbeat", {"schema_version": TRANSPORT_SCHEMA_VERSION})
        while True:
            message = wire.receive_message()
            if message.message_type == "actor_metadata":
                self._receive_actor(message, wire)
                continue
            if message.message_type == "error":
                self._raise_remote_error(message.payload)
            if message.message_type != "metrics":
                raise AsyncTransportError("expected metrics response to heartbeat")
            _exact_keys(
                message.payload,
                frozenset(
                    {
                        "schema_version",
                        "accepted_through",
                        "checkpointed_through",
                        "chain_sha256",
                        "queue_depth",
                        "actor_revision",
                    }
                ),
                "learner metrics",
            )
            if message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION:
                raise AsyncTransportError("learner metrics schema mismatch")
            accepted = _integer(message.payload["accepted_through"], "accepted_through")
            checkpointed = _integer(message.payload["checkpointed_through"], "checkpointed_through")
            chain = _sha256(message.payload["chain_sha256"], "learner transition chain")
            _integer(message.payload["queue_depth"], "learner queue_depth")
            _integer(message.payload["actor_revision"], "learner actor_revision")
            self._reconcile_watermarks(accepted, checkpointed, chain)
            return self.metrics()

    def request_stop(self, *, reason: str = "collector_shutdown") -> None:
        normalized_reason = _safe_reason(reason)
        wire = self._wire
        if wire is None:
            return
        wire.send_message(
            "stop_request",
            {"schema_version": TRANSPORT_SCHEMA_VERSION, "reason": normalized_reason},
        )
        message = wire.receive_message()
        if message.message_type == "error":
            self._raise_remote_error(message.payload)
        if message.message_type != "stop_ack":
            raise AsyncTransportError("learner did not acknowledge clean stop")
        _exact_keys(
            message.payload,
            frozenset(
                {
                    "schema_version",
                    "reason",
                    "accepted_through",
                    "checkpointed_through",
                    "chain_sha256",
                }
            ),
            "stop ACK",
        )
        if (
            message.payload["schema_version"] != TRANSPORT_SCHEMA_VERSION
            or message.payload["reason"] != normalized_reason
        ):
            raise AsyncTransportError("clean stop ACK does not match request")
        accepted = _integer(message.payload["accepted_through"], "accepted_through")
        checkpointed = _integer(message.payload["checkpointed_through"], "checkpointed_through")
        chain = _sha256(message.payload["chain_sha256"], "learner transition chain")
        self._reconcile_watermarks(accepted, checkpointed, chain)
        self._clean_stops += 1
        self.close()
