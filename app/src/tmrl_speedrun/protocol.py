"""Versioned binary telemetry protocol shared with the Openplanet plugin."""

from __future__ import annotations

import math
import struct
import time
from collections.abc import Sequence

from tmrl_speedrun.types import TelemetryFrame

MAGIC_BYTES = b"TMR1"
MAGIC_U32 = 0x31524D54  # little-endian bytes: 54 4d 52 31 ("TMR1")
PROTOCOL_VERSION = 1
HEADER_WORDS = 6
PAYLOAD_FLOATS = 44
PACKET_STRUCT = struct.Struct(f"<6I{PAYLOAD_FLOATS}f")
PACKET_SIZE = PACKET_STRUCT.size

PAYLOAD_FIELDS = (
    "valid",
    "race_time_ms",
    "position_x",
    "position_y",
    "position_z",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "left_x",
    "left_y",
    "left_z",
    "up_x",
    "up_y",
    "up_z",
    "forward_x",
    "forward_y",
    "forward_z",
    "speed_mps",
    "distance_m",
    "input_steer",
    "input_gas",
    "input_brake",
    "engine_rpm",
    "gear",
    "wheels_contact_count",
    "wheels_skidding_count",
    "checkpoint_count",
    "lap",
    "respawns",
    "finished",
    "race_state",
    "is_touching_ground",
    "is_in_air",
    "is_in_water",
    "is_in_offzone",
    "start_time_ms",
    "end_time_ms",
    "lap_time_ms",
    "skidding_duration_ms",
    "skidding_distance_m",
    "flying_duration_ms",
    "flying_distance_m",
    "spawn_status",
    "map_uid_fingerprint",
)


class ProtocolError(RuntimeError):
    """A packet was incomplete, incompatible, or semantically invalid."""


def map_uid_fingerprint(map_uid: str) -> int:
    """Return the bridge's 24-bit FNV-1a fingerprint for an ASCII Trackmania map UID."""

    if not map_uid:
        return 0
    try:
        encoded = map_uid.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("Trackmania map UID must be ASCII") from exc
    value = 2166136261
    for byte in encoded:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value & 0xFFFFFF


def _finite(payload: Sequence[float]) -> None:
    for index, value in enumerate(payload):
        if not math.isfinite(value):
            raise ProtocolError(f"non-finite payload value {PAYLOAD_FIELDS[index]}={value!r}")


def _require_integer_payload(payload: dict[str, float], names: Sequence[str]) -> None:
    for name in names:
        value = payload[name]
        if abs(value - round(value)) > 1e-5:
            raise ProtocolError(f"{name} must be integer-valued, got {value}")


def _require_boolean_payload(payload: dict[str, float], names: Sequence[str]) -> None:
    for name in names:
        value = payload[name]
        if min(abs(value), abs(value - 1.0)) > 1e-5:
            label = "input_brake (InputIsBraking)" if name == "input_brake" else name
            raise ProtocolError(f"{label} must be 0.0 or 1.0, got {value}")


def decode_v1_packet(packet: bytes, received_ns: int | None = None) -> TelemetryFrame:
    if len(packet) != PACKET_SIZE:
        raise ProtocolError(f"v1 packet has {len(packet)} bytes; expected {PACKET_SIZE}")
    unpacked = PACKET_STRUCT.unpack(packet)
    magic, version, packet_size, sequence, plugin_time_ms, session_id = unpacked[:6]
    payload = unpacked[6:]
    if magic != MAGIC_U32:
        observed = struct.pack("<I", magic)
        raise ProtocolError(f"bad telemetry magic {observed!r}; expected {MAGIC_BYTES!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported telemetry version {version}")
    if packet_size != PACKET_SIZE:
        raise ProtocolError(f"packet advertises {packet_size} bytes; expected {PACKET_SIZE}")
    _finite(payload)

    p = dict(zip(PAYLOAD_FIELDS, payload, strict=True))
    _require_integer_payload(
        p,
        (
            "gear",
            "wheels_contact_count",
            "wheels_skidding_count",
            "checkpoint_count",
            "lap",
            "respawns",
            "race_state",
            "start_time_ms",
            "end_time_ms",
            "lap_time_ms",
            "skidding_duration_ms",
            "flying_duration_ms",
            "spawn_status",
            "map_uid_fingerprint",
        ),
    )
    _require_boolean_payload(
        p,
        (
            "valid",
            "input_brake",
            "finished",
            "is_touching_ground",
            "is_in_air",
            "is_in_water",
            "is_in_offzone",
        ),
    )
    frame = TelemetryFrame(
        protocol="v1",
        sequence=sequence,
        plugin_time_ms=plugin_time_ms,
        session_id=session_id,
        valid=p["valid"] >= 0.5,
        race_time_ms=round(p["race_time_ms"]),
        position=(p["position_x"], p["position_y"], p["position_z"]),
        velocity=(p["velocity_x"], p["velocity_y"], p["velocity_z"]),
        left=(p["left_x"], p["left_y"], p["left_z"]),
        up=(p["up_x"], p["up_y"], p["up_z"]),
        forward=(p["forward_x"], p["forward_y"], p["forward_z"]),
        speed_mps=p["speed_mps"],
        distance_m=p["distance_m"],
        input_steer=p["input_steer"],
        input_gas=p["input_gas"],
        input_brake=p["input_brake"],
        engine_rpm=p["engine_rpm"],
        gear=round(p["gear"]),
        wheels_contact_count=round(p["wheels_contact_count"]),
        wheels_skidding_count=round(p["wheels_skidding_count"]),
        checkpoint_count=round(p["checkpoint_count"]),
        lap=round(p["lap"]),
        respawns=round(p["respawns"]),
        finished=p["finished"] >= 0.5,
        race_state=round(p["race_state"]),
        is_touching_ground=p["is_touching_ground"] >= 0.5,
        is_in_air=p["is_in_air"] >= 0.5,
        is_in_water=p["is_in_water"] >= 0.5,
        is_in_offzone=p["is_in_offzone"] >= 0.5,
        start_time_ms=round(p["start_time_ms"]),
        end_time_ms=round(p["end_time_ms"]),
        lap_time_ms=max(0, round(p["lap_time_ms"])),
        skidding_duration_ms=max(0, round(p["skidding_duration_ms"])),
        skidding_distance_m=p["skidding_distance_m"],
        flying_duration_ms=max(0, round(p["flying_duration_ms"])),
        flying_distance_m=p["flying_distance_m"],
        spawn_status=round(p["spawn_status"]),
        map_uid_fingerprint=round(p["map_uid_fingerprint"]),
        received_monotonic_ns=time.monotonic_ns() if received_ns is None else received_ns,
    )
    validate_frame(frame)
    return frame


def validate_frame(frame: TelemetryFrame) -> None:
    """Reject corrupt values before they can enter replay or normalization state."""

    if not frame.valid:
        return
    if not -1.05 <= frame.input_steer <= 1.05:
        raise ProtocolError(f"steering outside expected range: {frame.input_steer}")
    if not -0.05 <= frame.input_gas <= 1.05:
        raise ProtocolError(f"gas outside expected range: {frame.input_gas}")
    if min(abs(frame.input_brake), abs(frame.input_brake - 1.0)) > 1e-5:
        raise ProtocolError(
            f"brake must be the serialized InputIsBraking state (0.0 or 1.0): {frame.input_brake}"
        )
    if frame.speed_mps < -1 or frame.speed_mps > 500:
        raise ProtocolError(f"implausible speed: {frame.speed_mps} m/s")
    if frame.race_time_ms < -600_000 or frame.race_time_ms > 86_400_000:
        raise ProtocolError(f"implausible signed race time: {frame.race_time_ms} ms")
    if not 0 <= frame.wheels_contact_count <= 8:
        raise ProtocolError(f"implausible wheel contact count: {frame.wheels_contact_count}")
    if frame.checkpoint_count < 0 or frame.respawns < 0:
        raise ProtocolError("negative checkpoint or respawn count")
    if frame.spawn_status not in (0, 1, 2):
        raise ProtocolError(f"unknown spawn status: {frame.spawn_status}")
    if not 0 <= frame.race_state <= 11:
        raise ProtocolError(f"unknown EUISequence value: {frame.race_state}")
    if not 0 <= frame.map_uid_fingerprint <= 0xFFFFFF:
        raise ProtocolError(
            "map UID fingerprint must be an exactly representable 24-bit integer: "
            f"{frame.map_uid_fingerprint}"
        )


def encode_v1_packet(frame: TelemetryFrame) -> bytes:
    """Encode a frame for mock servers and protocol round-trip tests."""

    payload = (
        float(frame.valid),
        float(frame.race_time_ms),
        *frame.position,
        *frame.velocity,
        *frame.left,
        *frame.up,
        *frame.forward,
        frame.speed_mps,
        frame.distance_m,
        frame.input_steer,
        frame.input_gas,
        frame.input_brake,
        frame.engine_rpm,
        float(frame.gear),
        float(frame.wheels_contact_count),
        float(frame.wheels_skidding_count),
        float(frame.checkpoint_count),
        float(frame.lap),
        float(frame.respawns),
        float(frame.finished),
        float(frame.race_state),
        float(frame.is_touching_ground),
        float(frame.is_in_air),
        float(frame.is_in_water),
        float(frame.is_in_offzone),
        float(frame.start_time_ms),
        float(frame.end_time_ms),
        float(frame.lap_time_ms),
        float(frame.skidding_duration_ms),
        frame.skidding_distance_m,
        float(frame.flying_duration_ms),
        frame.flying_distance_m,
        float(frame.spawn_status),
        float(frame.map_uid_fingerprint),
    )
    if len(payload) != PAYLOAD_FLOATS:
        raise AssertionError(f"encoder payload has {len(payload)} floats")
    return PACKET_STRUCT.pack(
        MAGIC_U32,
        PROTOCOL_VERSION,
        PACKET_SIZE,
        frame.sequence & 0xFFFFFFFF,
        frame.plugin_time_ms & 0xFFFFFFFF,
        frame.session_id & 0xFFFFFFFF,
        *payload,
    )
