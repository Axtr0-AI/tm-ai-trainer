"""Resilient TCP clients for the rich and legacy Openplanet telemetry feeds."""

from __future__ import annotations

import math
import socket
import struct
import threading
import time
from contextlib import suppress
from dataclasses import dataclass

from tmrl_speedrun.protocol import PACKET_SIZE, ProtocolError, decode_v1_packet, validate_frame
from tmrl_speedrun.types import TelemetryFrame


class TelemetryDisconnected(ConnectionError):
    pass


@dataclass(slots=True)
class StreamStats:
    packets: int = 0
    dropped_sequences: int = 0
    reconnects: int = 0
    last_sequence: int | None = None
    last_receive_ns: int | None = None
    mean_interval_ms: float = 0.0
    max_interval_ms: float = 0.0

    def observe(self, frame: TelemetryFrame) -> None:
        if self.last_sequence is not None and frame.protocol == "v1":
            delta = (frame.sequence - self.last_sequence) & 0xFFFFFFFF
            if 1 < delta < 0x80000000:
                self.dropped_sequences += delta - 1
        if self.last_receive_ns is not None:
            interval_ms = (frame.received_monotonic_ns - self.last_receive_ns) / 1e6
            n = self.packets
            self.mean_interval_ms += (interval_ms - self.mean_interval_ms) / max(1, n)
            self.max_interval_ms = max(self.max_interval_ms, interval_ms)
        self.last_sequence = frame.sequence
        self.last_receive_ns = frame.received_monotonic_ns
        self.packets += 1


class _FixedPacketClient:
    packet_size: int

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 2.0,
        read_timeout_s: float = 1.0,
    ) -> None:
        self.host = host
        self.port = port
        self.connect_timeout_s = connect_timeout_s
        self.read_timeout_s = read_timeout_s
        self._lifecycle_lock = threading.Lock()
        self._connection_generation = 0
        self._socket: socket.socket | None = None
        self._receive_buffer = bytearray()
        self.stats = StreamStats()

    @property
    def connected(self) -> bool:
        with self._lifecycle_lock:
            return self._socket is not None

    @staticmethod
    def _close_socket(sock: socket.socket | None) -> None:
        if sock is not None:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                sock.close()

    def _require_connection(self, sock: socket.socket, generation: int) -> None:
        """Check socket ownership while the lifecycle lock is held."""

        if self._socket is not sock or self._connection_generation != generation:
            raise TelemetryDisconnected("telemetry connection closed or replaced during read")

    def connect(self) -> None:
        with self._lifecycle_lock:
            self._connection_generation += 1
            generation = self._connection_generation
            previous_socket = self._socket
            self._socket = None
            self._receive_buffer.clear()
        self._close_socket(previous_socket)
        sock: socket.socket | None = None
        try:
            sock = socket.create_connection(
                (self.host, self.port), timeout=self.connect_timeout_s
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                with self._lifecycle_lock:
                    if self._connection_generation != generation:
                        raise TelemetryDisconnected("telemetry connection attempt was cancelled")
                    read_timeout_s = self.read_timeout_s
                sock.settimeout(read_timeout_s)
                with self._lifecycle_lock:
                    if self._connection_generation != generation:
                        raise TelemetryDisconnected("telemetry connection attempt was cancelled")
                    if self.read_timeout_s != read_timeout_s:
                        continue
                    self._socket = sock
                    self.stats.reconnects += 1
                    return
        except TelemetryDisconnected:
            self._close_socket(sock)
            raise
        except OSError as exc:
            self._close_socket(sock)
            raise TelemetryDisconnected(
                f"could not connect to Openplanet at {self.host}:{self.port}: {exc}"
            ) from exc
        except BaseException:
            self._close_socket(sock)
            raise

    def close(self) -> None:
        # Detach exactly once. Socket operations must be outside this lock so close
        # can interrupt recv, including a concurrent stop and worker-finally close.
        with self._lifecycle_lock:
            self._connection_generation += 1
            sock = self._socket
            self._socket = None
            self._receive_buffer.clear()
        self._close_socket(sock)

    def set_read_timeout(self, timeout_s: float) -> None:
        """Update the timeout used by future reads, including an already-connected socket."""

        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("read timeout must be finite and positive")
        with self._lifecycle_lock:
            self.read_timeout_s = float(timeout_s)
            sock = self._socket
            generation = self._connection_generation
        if sock is None:
            return
        while True:
            with self._lifecycle_lock:
                if self._socket is not sock or self._connection_generation != generation:
                    return
                current_timeout_s = self.read_timeout_s
            sock.settimeout(current_timeout_s)
            with self._lifecycle_lock:
                if self._socket is not sock or self._connection_generation != generation:
                    return
                if self.read_timeout_s == current_timeout_s:
                    return

    def _recv_exact(self, size: int) -> bytes:
        with self._lifecycle_lock:
            sock = self._socket
            generation = self._connection_generation
        if sock is None:
            raise TelemetryDisconnected("telemetry client is not connected")
        while True:
            with self._lifecycle_lock:
                self._require_connection(sock, generation)
                if len(self._receive_buffer) >= size:
                    packet = bytes(self._receive_buffer[:size])
                    del self._receive_buffer[:size]
                    return packet
                remaining = size - len(self._receive_buffer)
            try:
                chunk = sock.recv(remaining)
            except TimeoutError as exc:
                with self._lifecycle_lock:
                    self._require_connection(sock, generation)
                    read_timeout_s = self.read_timeout_s
                raise TimeoutError(
                    f"no complete telemetry packet within {read_timeout_s:.3f}s"
                ) from exc
            except OSError as exc:
                raise TelemetryDisconnected(f"telemetry read failed: {exc}") from exc
            with self._lifecycle_lock:
                self._require_connection(sock, generation)
                if not chunk:
                    raise TelemetryDisconnected("Openplanet closed the telemetry connection")
                self._receive_buffer.extend(chunk)

    def __enter__(self) -> _FixedPacketClient:
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class SocketTelemetryClient(_FixedPacketClient):
    packet_size = PACKET_SIZE

    def read(self) -> TelemetryFrame:
        frame = decode_v1_packet(self._recv_exact(self.packet_size), time.monotonic_ns())
        self.stats.observe(frame)
        return frame


LEGACY_STRUCT = struct.Struct("<11f")


class LegacyTmrlClient(_FixedPacketClient):
    """Adapter for the installed TMRL_GrabData.op v0.3 fixed 11-float feed."""

    packet_size = LEGACY_STRUCT.size

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout_s: float = 2.0,
        read_timeout_s: float = 1.0,
    ) -> None:
        super().__init__(
            host,
            port,
            connect_timeout_s=connect_timeout_s,
            read_timeout_s=read_timeout_s,
        )
        self._sequence = 0
        self._session_id = int(time.time_ns()) & 0xFFFFFFFF
        self._previous_position: tuple[float, float, float] | None = None
        self._previous_receive_ns: int | None = None

    def read(self) -> TelemetryFrame:
        values = LEGACY_STRUCT.unpack(self._recv_exact(self.packet_size))
        if not all(math.isfinite(x) for x in values):
            raise ProtocolError("legacy TMRL packet contains a non-finite value")
        speed, distance, x, y, z, steer, gas, brake, finished, gear, rpm = values
        received_ns = time.monotonic_ns()
        position = (x, y, z)
        velocity = (0.0, 0.0, 0.0)
        if self._previous_position is not None and self._previous_receive_ns is not None:
            dt = (received_ns - self._previous_receive_ns) / 1e9
            if 0.001 <= dt <= 0.5:
                velocity = (
                    (position[0] - self._previous_position[0]) / dt,
                    (position[1] - self._previous_position[1]) / dt,
                    (position[2] - self._previous_position[2]) / dt,
                )
        self._previous_position = position
        self._previous_receive_ns = received_ns
        self._sequence = (self._sequence + 1) & 0xFFFFFFFF
        frame = TelemetryFrame(
            protocol="legacy_tmrl",
            sequence=self._sequence,
            plugin_time_ms=0,
            session_id=self._session_id,
            valid=True,
            race_time_ms=0,
            position=position,
            velocity=velocity,
            left=(1.0, 0.0, 0.0),
            up=(0.0, 1.0, 0.0),
            forward=(0.0, 0.0, 1.0),
            speed_mps=speed,
            distance_m=distance,
            input_steer=steer,
            input_gas=gas,
            input_brake=brake,
            engine_rpm=rpm,
            gear=round(gear),
            wheels_contact_count=0,
            wheels_skidding_count=0,
            checkpoint_count=0,
            lap=0,
            respawns=0,
            finished=finished >= 0.5,
            race_state=0,
            is_touching_ground=False,
            is_in_air=False,
            is_in_water=False,
            is_in_offzone=False,
            start_time_ms=-1,
            end_time_ms=-1,
            lap_time_ms=0,
            skidding_duration_ms=0,
            skidding_distance_m=0.0,
            flying_duration_ms=0,
            flying_distance_m=0.0,
            spawn_status=0,
            map_uid_fingerprint=0,
            received_monotonic_ns=received_ns,
        )
        validate_frame(frame)
        self.stats.observe(frame)
        return frame
