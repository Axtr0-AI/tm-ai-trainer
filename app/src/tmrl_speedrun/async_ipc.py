"""Fail-closed primitives for a future Windows collector / WSL learner boundary.

This module deliberately contains no sockets, controller access, or live-runner integration.
It defines the transport and state invariants that both processes must obey before an
asynchronous path can be enabled: authenticated version negotiation, bounded framing,
content-addressed transition ordering, and binary-safe atomic actor publication.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import secrets
import struct
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Final, Literal, cast

from tmrl_speedrun.checkpoint import atomic_json

PROTOCOL_NAME: Final = "tmrl-speedrun-async"
PROTOCOL_VERSION: Final = 1
MAX_FRAME_BYTES: Final = 1024 * 1024
MAX_ACTOR_PAYLOAD_BYTES: Final = 64 * 1024 * 1024
DEFAULT_ACTOR_PAYLOAD_RETENTION: Final = 3
TOKEN_BYTES: Final = 32
SHA256_HEX_LENGTH: Final = 64
MAX_EPISODE_FINISH_TIME_MS: Final = 24 * 60 * 60 * 1000

MessageType = Literal[
    "server_challenge",
    "session_hello",
    "session_ready",
    "transition",
    "transition_ack",
    "actor_metadata",
    "actor_payload",
    "metrics",
    "heartbeat",
    "stop_request",
    "stop_ack",
    "error",
]
Role = Literal["collector", "learner"]

_MESSAGE_TYPES: Final = frozenset(
    {
        "server_challenge",
        "session_hello",
        "session_ready",
        "transition",
        "transition_ack",
        "actor_metadata",
        "actor_payload",
        "metrics",
        "heartbeat",
        "stop_request",
        "stop_ack",
        "error",
    }
)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_ACTOR_FILENAME = re.compile(r"^actor-([0-9]{12})\.bin$")
_RFC1918_V4: Final = tuple(
    ipaddress.ip_network(value) for value in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_ULA_V6: Final = ipaddress.ip_network("fc00::/7")


class AsyncProtocolError(ValueError):
    """Raised when an asynchronous-boundary artifact fails strict validation."""


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        details: list[str] = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if unknown:
            details.append(f"unknown={','.join(unknown)}")
        raise AsyncProtocolError(f"{context} fields do not match schema ({'; '.join(details)})")


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise AsyncProtocolError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise AsyncProtocolError(f"{context} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise AsyncProtocolError(f"{context} must be finite")
    return result


def _identifier(value: Any, context: str) -> str:
    if not isinstance(value, str) or _IDENTIFIER.fullmatch(value) is None:
        raise AsyncProtocolError(f"{context} is not a safe identifier")
    return value


def _sha256(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise AsyncProtocolError(f"{context} must be a 64-character SHA-256 hex digest")
    return value.lower()


def _optional_sha256(value: Any, context: str) -> str | None:
    return None if value is None else _sha256(value, context)


def _validate_json(value: Any, context: str = "$") -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AsyncProtocolError(f"{context} contains a non-finite number")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json(item, f"{context}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise AsyncProtocolError(f"{context} contains a non-string object key")
            _validate_json(item, f"{context}.{key}")
        return
    raise AsyncProtocolError(f"{context} contains a non-JSON value of type {type(value).__name__}")


def canonical_json_bytes(value: Any) -> bytes:
    """Encode a JSON-compatible value deterministically, rejecting NaN and custom objects."""

    _validate_json(value)
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AsyncProtocolError(f"value is not canonical JSON: {exc}") from exc


def validate_ipc_endpoint(host: str, port: int, *, allow_private: bool = False) -> str:
    """Return a normalized literal IP after enforcing loopback/private-only transport.

    Loopback is accepted by default. RFC1918 IPv4 and IPv6 ULA addresses require an explicit
    opt-in because they expose the service beyond the local host. Hostnames, wildcard binds,
    link-local addresses, and globally routed addresses fail closed.
    """

    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise AsyncProtocolError("IPC port must be an integer in [1, 65535]")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise AsyncProtocolError("IPC host must be a literal loopback/private IP address") from exc
    if address.is_loopback:
        return address.compressed
    if allow_private:
        if isinstance(address, ipaddress.IPv4Address) and any(
            address in network for network in _RFC1918_V4
        ):
            return address.compressed
        if isinstance(address, ipaddress.IPv6Address) and address in _ULA_V6:
            return address.compressed
    raise AsyncProtocolError(
        "IPC endpoint is not loopback; RFC1918/ULA requires explicit allow_private=True"
    )


def generate_auth_token() -> str:
    """Generate a per-run 256-bit pre-shared token. The token must never enter metrics."""

    return secrets.token_hex(TOKEN_BYTES)


def generate_auth_challenge() -> str:
    return secrets.token_hex(TOKEN_BYTES)


def _secret_bytes(value: str, context: str) -> bytes:
    normalized = _sha256(value, context)
    return bytes.fromhex(normalized)


def handshake_proof(token: str, challenge: str, hello_payload: Mapping[str, Any]) -> str:
    """Authenticate canonical hello metadata without sending the pre-shared token."""

    key = _secret_bytes(token, "authentication token")
    challenge_bytes = _secret_bytes(challenge, "authentication challenge")
    message = challenge_bytes + b"\x00" + canonical_json_bytes(dict(hello_payload))
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def verify_handshake_proof(
    token: str,
    challenge: str,
    hello_payload: Mapping[str, Any],
    proof: str,
) -> None:
    observed = _sha256(proof, "authentication proof")
    expected = handshake_proof(token, challenge, hello_payload)
    if not hmac.compare_digest(observed, expected):
        raise AsyncProtocolError("session authentication proof mismatch")


@dataclass(frozen=True, slots=True)
class WireMessage:
    message_type: MessageType
    message_id: int
    payload: dict[str, Any]

    def __post_init__(self) -> None:
        if self.message_type not in _MESSAGE_TYPES:
            raise AsyncProtocolError(f"unsupported message type {self.message_type!r}")
        _integer(self.message_id, "message_id")
        if not isinstance(self.payload, dict):
            raise AsyncProtocolError("wire payload must be an object")
        _validate_json(self.payload, "payload")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION,
            "message_type": self.message_type,
            "message_id": self.message_id,
            "payload": self.payload,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> WireMessage:
        _exact_keys(
            value,
            frozenset({"protocol", "protocol_version", "message_type", "message_id", "payload"}),
            "wire message",
        )
        if value["protocol"] != PROTOCOL_NAME:
            raise AsyncProtocolError("wire protocol name mismatch")
        if value["protocol_version"] != PROTOCOL_VERSION:
            raise AsyncProtocolError("wire protocol version mismatch")
        raw_type = value["message_type"]
        if not isinstance(raw_type, str) or raw_type not in _MESSAGE_TYPES:
            raise AsyncProtocolError("unsupported wire message type")
        payload = value["payload"]
        if not isinstance(payload, dict):
            raise AsyncProtocolError("wire payload must be an object")
        return cls(
            message_type=cast(MessageType, raw_type),
            message_id=_integer(value["message_id"], "message_id"),
            payload=payload,
        )


def encode_wire_message(message: WireMessage, *, max_bytes: int = MAX_FRAME_BYTES) -> bytes:
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    body = canonical_json_bytes(message.to_mapping())
    if not body or len(body) > max_bytes:
        raise AsyncProtocolError(f"wire message has {len(body)} bytes; maximum is {max_bytes}")
    return struct.pack(">I", len(body)) + body


def _reject_json_constant(value: str) -> None:
    raise AsyncProtocolError(f"non-standard JSON constant {value!r} is forbidden")


def _reject_duplicate_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects before protocol hashing or schema validation."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AsyncProtocolError(f"duplicate JSON object key {key!r} is forbidden")
        result[key] = value
    return result


class FrameDecoder:
    """Incremental uint32-BE length-prefixed canonical-JSON decoder."""

    def __init__(self, *, max_bytes: int = MAX_FRAME_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = max_bytes
        self._buffer = bytearray()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    def feed(self, data: bytes) -> list[WireMessage]:
        if not isinstance(data, bytes):
            raise TypeError("framed IPC input must be bytes")
        self._buffer.extend(data)
        messages: list[WireMessage] = []
        while len(self._buffer) >= 4:
            length = struct.unpack(">I", self._buffer[:4])[0]
            if length == 0 or length > self.max_bytes:
                raise AsyncProtocolError(
                    f"invalid wire frame length {length}; maximum is {self.max_bytes}"
                )
            if len(self._buffer) < 4 + length:
                break
            body = bytes(self._buffer[4 : 4 + length])
            del self._buffer[: 4 + length]
            try:
                decoded = json.loads(
                    body.decode("utf-8"),
                    parse_constant=_reject_json_constant,
                    object_pairs_hook=_reject_duplicate_json_pairs,
                )
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AsyncProtocolError(f"invalid wire JSON: {exc}") from exc
            if not isinstance(decoded, dict):
                raise AsyncProtocolError("wire frame root must be an object")
            messages.append(WireMessage.from_mapping(decoded))
        return messages


@dataclass(frozen=True, slots=True)
class SessionHello:
    role: Role
    run_id: str
    lineage_id: str
    continuation_identity_sha256: str
    parent_checkpoint_sha256: str | None
    observation_dim: int
    action_dim: int
    reward_components: tuple[str, ...]
    next_transition_id: int
    checkpoint_schema_version: int = 2
    learner_schema_version: int = 1
    replay_schema_version: int = 2

    def __post_init__(self) -> None:
        if self.role not in {"collector", "learner"}:
            raise AsyncProtocolError("session role must be collector or learner")
        _identifier(self.run_id, "run_id")
        _identifier(self.lineage_id, "lineage_id")
        object.__setattr__(
            self,
            "continuation_identity_sha256",
            _sha256(self.continuation_identity_sha256, "continuation identity"),
        )
        object.__setattr__(
            self,
            "parent_checkpoint_sha256",
            _optional_sha256(self.parent_checkpoint_sha256, "parent checkpoint"),
        )
        _integer(self.observation_dim, "observation_dim", minimum=1)
        _integer(self.action_dim, "action_dim", minimum=1)
        _integer(self.next_transition_id, "next_transition_id", minimum=1)
        _integer(self.checkpoint_schema_version, "checkpoint_schema_version", minimum=1)
        _integer(self.learner_schema_version, "learner_schema_version", minimum=1)
        _integer(self.replay_schema_version, "replay_schema_version", minimum=1)
        if not self.reward_components or len(set(self.reward_components)) != len(
            self.reward_components
        ):
            raise AsyncProtocolError("reward component schema must be non-empty and unique")
        for name in self.reward_components:
            _identifier(name, "reward component")

    def to_payload(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "run_id": self.run_id,
            "lineage_id": self.lineage_id,
            "continuation_identity_sha256": self.continuation_identity_sha256,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "reward_components": list(self.reward_components),
            "next_transition_id": self.next_transition_id,
            "checkpoint_schema_version": self.checkpoint_schema_version,
            "learner_schema_version": self.learner_schema_version,
            "replay_schema_version": self.replay_schema_version,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> SessionHello:
        _exact_keys(
            payload,
            frozenset(
                {
                    "role",
                    "run_id",
                    "lineage_id",
                    "continuation_identity_sha256",
                    "parent_checkpoint_sha256",
                    "observation_dim",
                    "action_dim",
                    "reward_components",
                    "next_transition_id",
                    "checkpoint_schema_version",
                    "learner_schema_version",
                    "replay_schema_version",
                }
            ),
            "session hello",
        )
        role = payload["role"]
        if role not in {"collector", "learner"}:
            raise AsyncProtocolError("session role must be collector or learner")
        raw_components = payload["reward_components"]
        if not isinstance(raw_components, list) or not all(
            isinstance(item, str) for item in raw_components
        ):
            raise AsyncProtocolError("reward_components must be a string array")
        return cls(
            role=cast(Role, role),
            run_id=_identifier(payload["run_id"], "run_id"),
            lineage_id=_identifier(payload["lineage_id"], "lineage_id"),
            continuation_identity_sha256=_sha256(
                payload["continuation_identity_sha256"], "continuation identity"
            ),
            parent_checkpoint_sha256=_optional_sha256(
                payload["parent_checkpoint_sha256"], "parent checkpoint"
            ),
            observation_dim=_integer(payload["observation_dim"], "observation_dim", minimum=1),
            action_dim=_integer(payload["action_dim"], "action_dim", minimum=1),
            reward_components=tuple(raw_components),
            next_transition_id=_integer(
                payload["next_transition_id"], "next_transition_id", minimum=1
            ),
            checkpoint_schema_version=_integer(
                payload["checkpoint_schema_version"],
                "checkpoint_schema_version",
                minimum=1,
            ),
            learner_schema_version=_integer(
                payload["learner_schema_version"], "learner_schema_version", minimum=1
            ),
            replay_schema_version=_integer(
                payload["replay_schema_version"], "replay_schema_version", minimum=1
            ),
        )


def validate_session_pair(local: SessionHello, peer: SessionHello) -> None:
    if local.role == peer.role:
        raise AsyncProtocolError("session peers cannot have the same role")
    comparable = (
        "run_id",
        "lineage_id",
        "continuation_identity_sha256",
        "parent_checkpoint_sha256",
        "observation_dim",
        "action_dim",
        "reward_components",
        "next_transition_id",
        "checkpoint_schema_version",
        "learner_schema_version",
        "replay_schema_version",
    )
    for field_name in comparable:
        if getattr(local, field_name) != getattr(peer, field_name):
            raise AsyncProtocolError(f"session peer {field_name} mismatch")


@dataclass(frozen=True, slots=True)
class CollectorWatermark:
    environment_steps: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None

    def __post_init__(self) -> None:
        for name in (
            "environment_steps",
            "episodes_started",
            "episodes_completed",
            "automatic_resets",
            "finishes",
        ):
            _integer(getattr(self, name), f"collector watermark {name}")
        if self.episodes_completed > self.episodes_started:
            raise AsyncProtocolError("completed episodes exceed started episodes")
        if self.finishes > self.episodes_completed:
            raise AsyncProtocolError("finishes exceed completed episodes")
        best_progress_m = _finite_float(self.best_progress_m, "best_progress_m")
        if best_progress_m < 0:
            raise AsyncProtocolError("best_progress_m must be non-negative")
        object.__setattr__(self, "best_progress_m", best_progress_m)
        if self.best_finish_time_ms is not None:
            _integer(self.best_finish_time_ms, "best_finish_time_ms", minimum=1)

    def to_payload(self) -> dict[str, Any]:
        return {
            "environment_steps": self.environment_steps,
            "episodes_started": self.episodes_started,
            "episodes_completed": self.episodes_completed,
            "automatic_resets": self.automatic_resets,
            "finishes": self.finishes,
            "best_progress_m": self.best_progress_m,
            "best_finish_time_ms": self.best_finish_time_ms,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> CollectorWatermark:
        _exact_keys(
            payload,
            frozenset(
                {
                    "environment_steps",
                    "episodes_started",
                    "episodes_completed",
                    "automatic_resets",
                    "finishes",
                    "best_progress_m",
                    "best_finish_time_ms",
                }
            ),
            "collector watermark",
        )
        raw_best_time = payload["best_finish_time_ms"]
        return cls(
            environment_steps=_integer(payload["environment_steps"], "environment_steps"),
            episodes_started=_integer(payload["episodes_started"], "episodes_started"),
            episodes_completed=_integer(payload["episodes_completed"], "episodes_completed"),
            automatic_resets=_integer(payload["automatic_resets"], "automatic_resets"),
            finishes=_integer(payload["finishes"], "finishes"),
            best_progress_m=_finite_float(payload["best_progress_m"], "best_progress_m"),
            best_finish_time_ms=(
                None
                if raw_best_time is None
                else _integer(raw_best_time, "best_finish_time_ms", minimum=1)
            ),
        )


def _float_vector(value: Any, length: int, context: str) -> tuple[float, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise AsyncProtocolError(f"{context} must contain exactly {length} values")
    try:
        items = tuple(value)
    except TypeError as exc:
        raise AsyncProtocolError(f"{context} must contain exactly {length} values") from exc
    if len(items) != length:
        raise AsyncProtocolError(f"{context} must contain exactly {length} values")
    return tuple(_finite_float(item, f"{context}[{index}]") for index, item in enumerate(items))


def _validated_episode_finish_time(
    *,
    schema_version: int,
    terminated: bool,
    truncated: bool,
    terminal_reason: str | None,
    reward_components: Mapping[str, float],
    episode_finish_time_ms: Any,
) -> int | None:
    """Validate terminal-only lap time without changing historical schema-v1 semantics."""

    if schema_version == 1:
        if episode_finish_time_ms is not None:
            raise AsyncProtocolError(
                "schema-v1 transition cannot carry unauthenticated episode_finish_time_ms"
            )
        return None
    finish_component = reward_components.get("finish")
    successful_finish = (
        terminated
        and not truncated
        and terminal_reason == "finish"
        and isinstance(finish_component, Real)
        and not isinstance(finish_component, bool)
        and math.isfinite(float(finish_component))
        and float(finish_component) > 0.0
    )
    if terminal_reason == "finish" and not successful_finish:
        raise AsyncProtocolError(
            "finish terminal reason contradicts transition flags or finish reward"
        )
    if (
        isinstance(finish_component, Real)
        and not isinstance(finish_component, bool)
        and float(finish_component) > 0.0
        and not successful_finish
    ):
        raise AsyncProtocolError(
            "positive finish reward requires a successful finish transition"
        )
    if episode_finish_time_ms is None:
        if successful_finish:
            raise AsyncProtocolError(
                "schema-v2 successful finish requires episode_finish_time_ms"
            )
        return None
    normalized = _integer(
        episode_finish_time_ms,
        "episode_finish_time_ms",
        minimum=1,
    )
    if normalized > MAX_EPISODE_FINISH_TIME_MS:
        raise AsyncProtocolError("episode_finish_time_ms exceeds the protocol bound")
    if not successful_finish:
        raise AsyncProtocolError(
            "episode_finish_time_ms is allowed only on a successful finish transition"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    schema_version: int
    collector_session_id: str
    transition_id: int
    previous_transition_sha256: str
    policy_revision: int
    policy_source_training_updates: int
    policy_source_transition_id: int
    observation: tuple[float, ...]
    replay_action: tuple[float, ...]
    reward: float
    next_observation: tuple[float, ...]
    terminated: bool
    truncated: bool
    terminal_reason: str | None
    episode_finish_time_ms: int | None
    reward_components: dict[str, float]
    collector: CollectorWatermark
    content_sha256: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version not in {1, 2}
        ):
            raise AsyncProtocolError("transition schema version mismatch")
        _identifier(self.collector_session_id, "collector_session_id")
        _integer(self.transition_id, "transition_id", minimum=1)
        object.__setattr__(
            self,
            "previous_transition_sha256",
            _sha256(self.previous_transition_sha256, "previous transition"),
        )
        _integer(self.policy_revision, "policy_revision")
        _integer(self.policy_source_training_updates, "policy_source_training_updates")
        _integer(self.policy_source_transition_id, "policy_source_transition_id")
        observation = _float_vector(self.observation, len(self.observation), "observation")
        action = _float_vector(self.replay_action, len(self.replay_action), "replay_action")
        next_observation = _float_vector(
            self.next_observation, len(self.next_observation), "next_observation"
        )
        if not observation or len(next_observation) != len(observation) or not action:
            raise AsyncProtocolError(
                "transition vectors must be non-empty and dimensionally stable"
            )
        if len(action) == 3 and not (
            -1.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0 and 0.0 <= action[2] <= 1.0
        ):
            raise AsyncProtocolError("replay action is outside Trackmania action bounds")
        object.__setattr__(self, "observation", observation)
        object.__setattr__(self, "replay_action", action)
        object.__setattr__(self, "next_observation", next_observation)
        object.__setattr__(self, "reward", _finite_float(self.reward, "reward"))
        if not isinstance(self.terminated, bool) or not isinstance(self.truncated, bool):
            raise AsyncProtocolError("transition termination flags must be booleans")
        if self.terminated and self.truncated:
            raise AsyncProtocolError("transition cannot be terminated and truncated")
        if self.terminal_reason is not None and (
            not isinstance(self.terminal_reason, str) or not self.terminal_reason.strip()
        ):
            raise AsyncProtocolError("terminal_reason must be null or a non-empty string")
        if (self.terminated or self.truncated) != (self.terminal_reason is not None):
            raise AsyncProtocolError("terminal_reason does not match transition boundary flags")
        if not isinstance(self.reward_components, dict) or not self.reward_components:
            raise AsyncProtocolError("transition reward components must be a non-empty object")
        components = {
            name: _finite_float(value, f"reward_components.{name}")
            for name, value in self.reward_components.items()
            if _identifier(name, "reward component")
        }
        object.__setattr__(self, "reward_components", components)
        normalized_finish_time = _validated_episode_finish_time(
            schema_version=self.schema_version,
            terminated=self.terminated,
            truncated=self.truncated,
            terminal_reason=self.terminal_reason,
            reward_components=components,
            episode_finish_time_ms=self.episode_finish_time_ms,
        )
        object.__setattr__(self, "episode_finish_time_ms", normalized_finish_time)
        if not isinstance(self.collector, CollectorWatermark):
            raise AsyncProtocolError("transition collector watermark is invalid")
        if self.episode_finish_time_ms is not None and (
            self.collector.finishes < 1
            or
            self.collector.best_finish_time_ms is None
            or self.collector.best_finish_time_ms > self.episode_finish_time_ms
        ):
            raise AsyncProtocolError(
                "collector best finish time is inconsistent with current episode finish"
            )
        observed_digest = _sha256(self.content_sha256, "transition content")
        expected_digest = hashlib.sha256(canonical_json_bytes(self._content_payload())).hexdigest()
        if not hmac.compare_digest(observed_digest, expected_digest):
            raise AsyncProtocolError("transition content SHA-256 mismatch")
        object.__setattr__(self, "content_sha256", observed_digest)

    def _content_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "collector_session_id": self.collector_session_id,
            "transition_id": self.transition_id,
            "previous_transition_sha256": self.previous_transition_sha256,
            "policy_revision": self.policy_revision,
            "policy_source_training_updates": self.policy_source_training_updates,
            "policy_source_transition_id": self.policy_source_transition_id,
            "observation": list(self.observation),
            "replay_action": list(self.replay_action),
            "reward": self.reward,
            "next_observation": list(self.next_observation),
            "terminated": self.terminated,
            "truncated": self.truncated,
            "terminal_reason": self.terminal_reason,
            "reward_components": self.reward_components,
            "collector": self.collector.to_payload(),
        }
        if self.schema_version >= 2:
            payload["episode_finish_time_ms"] = self.episode_finish_time_ms
        return payload

    def verify_content_hash(self) -> None:
        """Recheck the digest in case a mutable component mapping changed after decoding."""

        expected_digest = hashlib.sha256(canonical_json_bytes(self._content_payload())).hexdigest()
        if not hmac.compare_digest(self.content_sha256, expected_digest):
            raise AsyncProtocolError("transition content SHA-256 mismatch")

    def to_payload(self) -> dict[str, Any]:
        return {**self._content_payload(), "content_sha256": self.content_sha256}

    @classmethod
    def create(
        cls,
        *,
        collector_session_id: str,
        transition_id: int,
        previous_transition_sha256: str,
        policy_revision: int,
        policy_source_training_updates: int,
        policy_source_transition_id: int,
        observation: Sequence[float],
        replay_action: Sequence[float],
        reward: float,
        next_observation: Sequence[float],
        terminated: bool,
        truncated: bool,
        terminal_reason: str | None,
        episode_finish_time_ms: int | None = None,
        reward_components: Mapping[str, float],
        collector: CollectorWatermark,
        observation_dim: int,
        action_dim: int,
        component_names: tuple[str, ...],
    ) -> TransitionRecord:
        session_id = _identifier(collector_session_id, "collector_session_id")
        normalized_transition_id = _integer(transition_id, "transition_id", minimum=1)
        previous_digest = _sha256(previous_transition_sha256, "previous transition")
        normalized_policy_revision = _integer(policy_revision, "policy_revision")
        normalized_source_updates = _integer(
            policy_source_training_updates, "policy_source_training_updates"
        )
        normalized_source_transition = _integer(
            policy_source_transition_id, "policy_source_transition_id"
        )
        observation_values = _float_vector(observation, observation_dim, "observation")
        action_values = _float_vector(replay_action, action_dim, "replay_action")
        next_observation_values = _float_vector(
            next_observation, observation_dim, "next_observation"
        )
        if set(reward_components) != set(component_names):
            raise AsyncProtocolError("transition reward component schema mismatch")
        component_values = {
            name: _finite_float(reward_components[name], f"reward_components.{name}")
            for name in component_names
        }
        normalized_finish_time = _validated_episode_finish_time(
            schema_version=2,
            terminated=terminated,
            truncated=truncated,
            terminal_reason=terminal_reason,
            reward_components=component_values,
            episode_finish_time_ms=episode_finish_time_ms,
        )
        content = {
            "schema_version": 2,
            "collector_session_id": session_id,
            "transition_id": normalized_transition_id,
            "previous_transition_sha256": previous_digest,
            "policy_revision": normalized_policy_revision,
            "policy_source_training_updates": normalized_source_updates,
            "policy_source_transition_id": normalized_source_transition,
            "observation": list(observation_values),
            "replay_action": list(action_values),
            "reward": _finite_float(reward, "reward"),
            "next_observation": list(next_observation_values),
            "terminated": terminated,
            "truncated": truncated,
            "terminal_reason": terminal_reason,
            "episode_finish_time_ms": normalized_finish_time,
            "reward_components": component_values,
            "collector": collector.to_payload(),
        }
        digest = hashlib.sha256(canonical_json_bytes(content)).hexdigest()
        return cls.from_payload(
            {**content, "content_sha256": digest},
            observation_dim=observation_dim,
            action_dim=action_dim,
            component_names=component_names,
        )

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        observation_dim: int,
        action_dim: int,
        component_names: tuple[str, ...],
    ) -> TransitionRecord:
        schema_version = payload.get("schema_version")
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version not in {1, 2}
        ):
            raise AsyncProtocolError("transition schema version mismatch")
        expected = {
                "schema_version",
                "collector_session_id",
                "transition_id",
                "previous_transition_sha256",
                "policy_revision",
                "policy_source_training_updates",
                "policy_source_transition_id",
                "observation",
                "replay_action",
                "reward",
                "next_observation",
                "terminated",
                "truncated",
                "terminal_reason",
                "reward_components",
                "collector",
                "content_sha256",
            }
        if schema_version >= 2:
            expected.add("episode_finish_time_ms")
        _exact_keys(payload, frozenset(expected), "transition")
        if not isinstance(payload["terminated"], bool) or not isinstance(
            payload["truncated"], bool
        ):
            raise AsyncProtocolError("transition termination flags must be booleans")
        terminated = payload["terminated"]
        truncated = payload["truncated"]
        if terminated and truncated:
            raise AsyncProtocolError("transition cannot be terminated and truncated")
        terminal_reason = payload["terminal_reason"]
        if terminal_reason is not None and (
            not isinstance(terminal_reason, str) or not terminal_reason.strip()
        ):
            raise AsyncProtocolError("terminal_reason must be null or a non-empty string")
        if (terminated or truncated) != (terminal_reason is not None):
            raise AsyncProtocolError("terminal_reason does not match transition boundary flags")
        raw_components = payload["reward_components"]
        if not isinstance(raw_components, dict) or set(raw_components) != set(component_names):
            raise AsyncProtocolError("transition reward component schema mismatch")
        components = {
            name: _finite_float(raw_components[name], f"reward_components.{name}")
            for name in component_names
        }
        finish_time = _validated_episode_finish_time(
            schema_version=int(schema_version),
            terminated=terminated,
            truncated=truncated,
            terminal_reason=terminal_reason,
            reward_components=components,
            episode_finish_time_ms=payload.get("episode_finish_time_ms"),
        )
        raw_collector = payload["collector"]
        if not isinstance(raw_collector, dict):
            raise AsyncProtocolError("collector watermark must be an object")
        observation = _float_vector(payload["observation"], observation_dim, "observation")
        action = _float_vector(payload["replay_action"], action_dim, "replay_action")
        next_observation = _float_vector(
            payload["next_observation"], observation_dim, "next_observation"
        )
        if action_dim == 3 and not (
            -1.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0 and 0.0 <= action[2] <= 1.0
        ):
            raise AsyncProtocolError("replay action is outside Trackmania action bounds")
        observed_digest = _sha256(payload["content_sha256"], "transition content")
        content = {key: payload[key] for key in payload if key != "content_sha256"}
        expected_digest = hashlib.sha256(canonical_json_bytes(content)).hexdigest()
        if not hmac.compare_digest(observed_digest, expected_digest):
            raise AsyncProtocolError("transition content SHA-256 mismatch")
        return cls(
            schema_version=int(schema_version),
            collector_session_id=_identifier(
                payload["collector_session_id"], "collector_session_id"
            ),
            transition_id=_integer(payload["transition_id"], "transition_id", minimum=1),
            previous_transition_sha256=_sha256(
                payload["previous_transition_sha256"], "previous transition"
            ),
            policy_revision=_integer(payload["policy_revision"], "policy_revision"),
            policy_source_training_updates=_integer(
                payload["policy_source_training_updates"], "policy_source_training_updates"
            ),
            policy_source_transition_id=_integer(
                payload["policy_source_transition_id"], "policy_source_transition_id"
            ),
            observation=observation,
            replay_action=action,
            reward=_finite_float(payload["reward"], "reward"),
            next_observation=next_observation,
            terminated=terminated,
            truncated=truncated,
            terminal_reason=terminal_reason,
            episode_finish_time_ms=finish_time,
            reward_components=components,
            collector=CollectorWatermark.from_payload(raw_collector),
            content_sha256=observed_digest,
        )


@dataclass(frozen=True, slots=True)
class TransitionAck:
    transition_id: int
    content_sha256: str
    accepted_through: int
    checkpointed_through: int
    duplicate: bool

    def __post_init__(self) -> None:
        _integer(self.transition_id, "ack transition_id", minimum=1)
        object.__setattr__(
            self, "content_sha256", _sha256(self.content_sha256, "ack transition content")
        )
        _integer(self.accepted_through, "ack accepted_through")
        _integer(self.checkpointed_through, "ack checkpointed_through")
        if self.transition_id > self.accepted_through:
            raise AsyncProtocolError("ACK transition exceeds accepted watermark")
        if self.checkpointed_through > self.accepted_through:
            raise AsyncProtocolError("ACK checkpointed watermark exceeds accepted watermark")
        if not isinstance(self.duplicate, bool):
            raise AsyncProtocolError("ACK duplicate flag must be boolean")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "transition_id": self.transition_id,
            "content_sha256": self.content_sha256,
            "accepted_through": self.accepted_through,
            "checkpointed_through": self.checkpointed_through,
            "duplicate": self.duplicate,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> TransitionAck:
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "transition_id",
                    "content_sha256",
                    "accepted_through",
                    "checkpointed_through",
                    "duplicate",
                }
            ),
            "transition ACK",
        )
        if payload["schema_version"] != 1:
            raise AsyncProtocolError("transition ACK schema version mismatch")
        duplicate = payload["duplicate"]
        if not isinstance(duplicate, bool):
            raise AsyncProtocolError("ACK duplicate flag must be boolean")
        return cls(
            transition_id=_integer(payload["transition_id"], "ack transition_id", minimum=1),
            content_sha256=_sha256(payload["content_sha256"], "ack transition content"),
            accepted_through=_integer(payload["accepted_through"], "ack accepted_through"),
            checkpointed_through=_integer(
                payload["checkpointed_through"], "ack checkpointed_through"
            ),
            duplicate=duplicate,
        )


class OrderedTransitionLedger:
    """Enforce exactly-once order before a caller journals/inserts a transition.

    The caller is responsible for durable journal I/O before exposing the returned ACK on the
    network. ``mark_checkpointed`` advances only after a full learner/replay/RNG checkpoint is
    atomically durable.
    """

    def __init__(
        self,
        *,
        next_transition_id: int,
        chain_anchor_sha256: str,
        checkpointed_through: int | None = None,
    ) -> None:
        self.next_transition_id = _integer(next_transition_id, "next_transition_id", minimum=1)
        self.previous_transition_sha256 = _sha256(chain_anchor_sha256, "transition chain anchor")
        self.accepted_through = self.next_transition_id - 1
        initial_checkpointed = (
            self.accepted_through if checkpointed_through is None else checkpointed_through
        )
        self.checkpointed_through = _integer(initial_checkpointed, "checkpointed_through")
        if self.checkpointed_through > self.accepted_through:
            raise AsyncProtocolError("checkpointed transition exceeds accepted transition")
        self._accepted_hashes: dict[int, str] = {}

    @property
    def uncheckpointed_count(self) -> int:
        return self.accepted_through - self.checkpointed_through

    def accept(self, transition: TransitionRecord) -> TransitionAck:
        transition.verify_content_hash()
        if transition.transition_id < self.next_transition_id:
            observed = self._accepted_hashes.get(transition.transition_id)
            if observed is None:
                raise AsyncProtocolError(
                    "duplicate transition is older than the retained idempotency window"
                )
            if not hmac.compare_digest(observed, transition.content_sha256):
                raise AsyncProtocolError("duplicate transition ID has different content")
            return TransitionAck(
                transition_id=transition.transition_id,
                content_sha256=transition.content_sha256,
                accepted_through=self.accepted_through,
                checkpointed_through=self.checkpointed_through,
                duplicate=True,
            )
        if transition.transition_id > self.next_transition_id:
            raise AsyncProtocolError(
                f"transition gap: expected {self.next_transition_id}, "
                f"observed {transition.transition_id}"
            )
        if not hmac.compare_digest(
            transition.previous_transition_sha256, self.previous_transition_sha256
        ):
            raise AsyncProtocolError("transition predecessor SHA-256 mismatch")
        self._accepted_hashes[transition.transition_id] = transition.content_sha256
        self.accepted_through = transition.transition_id
        self.next_transition_id += 1
        self.previous_transition_sha256 = transition.content_sha256
        return TransitionAck(
            transition_id=transition.transition_id,
            content_sha256=transition.content_sha256,
            accepted_through=self.accepted_through,
            checkpointed_through=self.checkpointed_through,
            duplicate=False,
        )

    def mark_checkpointed(self, transition_id: int) -> None:
        value = _integer(transition_id, "checkpointed transition")
        if value < self.checkpointed_through:
            raise AsyncProtocolError("checkpointed transition watermark cannot regress")
        if value > self.accepted_through:
            raise AsyncProtocolError("cannot checkpoint beyond accepted transitions")
        self.checkpointed_through = value

    def forget_checkpointed_hashes(self, through: int) -> None:
        value = _integer(through, "idempotency prune watermark")
        if value > self.checkpointed_through:
            raise AsyncProtocolError("cannot prune uncheckpointed transition hashes")
        self._accepted_hashes = {
            transition_id: digest
            for transition_id, digest in self._accepted_hashes.items()
            if transition_id > value
        }


@dataclass(frozen=True, slots=True)
class ActorSnapshotMetadata:
    actor_revision: int
    continuation_identity_sha256: str
    source_training_updates: int
    source_transition_id: int
    payload_sha256: str
    payload_bytes: int
    filename: str
    created_unix_ns: int
    serialization: str = "torch_actor_state_bytes_v1"

    def __post_init__(self) -> None:
        _integer(self.actor_revision, "actor_revision")
        _integer(self.source_training_updates, "source_training_updates")
        _integer(self.source_transition_id, "source_transition_id")
        _integer(self.payload_bytes, "payload_bytes", minimum=1)
        _integer(self.created_unix_ns, "created_unix_ns", minimum=1)
        object.__setattr__(
            self,
            "continuation_identity_sha256",
            _sha256(self.continuation_identity_sha256, "continuation identity"),
        )
        object.__setattr__(self, "payload_sha256", _sha256(self.payload_sha256, "actor payload"))
        expected_name = f"actor-{self.actor_revision:012d}.bin"
        if self.filename != expected_name or _ACTOR_FILENAME.fullmatch(self.filename) is None:
            raise AsyncProtocolError("actor snapshot filename/revision mismatch")
        if self.serialization != "torch_actor_state_bytes_v1":
            raise AsyncProtocolError("actor snapshot serialization mismatch")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "actor_revision": self.actor_revision,
            "continuation_identity_sha256": self.continuation_identity_sha256,
            "source_training_updates": self.source_training_updates,
            "source_transition_id": self.source_transition_id,
            "payload_sha256": self.payload_sha256,
            "payload_bytes": self.payload_bytes,
            "filename": self.filename,
            "created_unix_ns": self.created_unix_ns,
            "serialization": self.serialization,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ActorSnapshotMetadata:
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "actor_revision",
                    "continuation_identity_sha256",
                    "source_training_updates",
                    "source_transition_id",
                    "payload_sha256",
                    "payload_bytes",
                    "filename",
                    "created_unix_ns",
                    "serialization",
                }
            ),
            "actor snapshot metadata",
        )
        if payload["schema_version"] != 1:
            raise AsyncProtocolError("actor snapshot schema version mismatch")
        filename = payload["filename"]
        serialization = payload["serialization"]
        if not isinstance(filename, str) or not isinstance(serialization, str):
            raise AsyncProtocolError("actor filename/serialization must be strings")
        return cls(
            actor_revision=_integer(payload["actor_revision"], "actor_revision"),
            continuation_identity_sha256=_sha256(
                payload["continuation_identity_sha256"], "continuation identity"
            ),
            source_training_updates=_integer(
                payload["source_training_updates"], "source_training_updates"
            ),
            source_transition_id=_integer(payload["source_transition_id"], "source_transition_id"),
            payload_sha256=_sha256(payload["payload_sha256"], "actor payload"),
            payload_bytes=_integer(payload["payload_bytes"], "payload_bytes", minimum=1),
            filename=filename,
            created_unix_ns=_integer(payload["created_unix_ns"], "created_unix_ns", minimum=1),
            serialization=serialization,
        )


def _atomic_binary(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class AtomicActorSnapshotStore:
    """Publish immutable binary actor payloads followed by an atomic JSON manifest."""

    def __init__(
        self,
        root: str | Path,
        *,
        retained_payloads: int = DEFAULT_ACTOR_PAYLOAD_RETENTION,
    ) -> None:
        if (
            isinstance(retained_payloads, bool)
            or not isinstance(retained_payloads, int)
            or retained_payloads < 3
        ):
            raise ValueError("retained_payloads must be an integer >= 3")
        self.root = Path(root)
        self.manifest_path = self.root / "actor-latest.json"
        self.retained_payloads = retained_payloads

    def _prune_obsolete_payloads(self, *, current_revision: int) -> None:
        """Best-effort cleanup after a new manifest has been durably published.

        Three retained payloads give a reader that already consumed an older manifest two
        further publications in which to open its referenced immutable payload. Cleanup is
        deliberately conservative: only regular, non-symlink files with the exact generated
        actor filename are candidates, and payloads newer than the committed manifest are
        left alone in case another publisher is in flight.

        Publication has already committed by the time this runs. A transient directory or
        sharing error must therefore leave an extra payload for a later cleanup attempt rather
        than report a false publication failure to the caller.
        """

        try:
            entries = list(self.root.iterdir())
        except OSError:
            return

        candidates: list[tuple[int, Path]] = []
        for entry in entries:
            match = _ACTOR_FILENAME.fullmatch(entry.name)
            if match is None:
                continue
            try:
                if entry.is_symlink() or not entry.is_file():
                    continue
            except OSError:
                continue
            revision = int(match.group(1))
            if revision <= current_revision:
                candidates.append((revision, entry))

        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, obsolete_path in candidates[self.retained_payloads :]:
            try:
                obsolete_path.unlink()
            except OSError:
                # A Windows reader may still have the immutable payload open. Retention is
                # retried on the next publication, while this publication remains successful.
                continue

    def publish(
        self,
        payload: bytes,
        *,
        actor_revision: int,
        continuation_identity_sha256: str,
        source_training_updates: int,
        source_transition_id: int,
    ) -> ActorSnapshotMetadata:
        if not isinstance(payload, bytes):
            raise TypeError("actor payload must be raw bytes")
        if not payload or len(payload) > MAX_ACTOR_PAYLOAD_BYTES:
            raise AsyncProtocolError(
                f"actor payload size must be in [1, {MAX_ACTOR_PAYLOAD_BYTES}]"
            )
        revision = _integer(actor_revision, "actor_revision")
        if self.manifest_path.exists():
            current, _ = self.read_latest(expected_identity_sha256=continuation_identity_sha256)
            if revision <= current.actor_revision:
                raise AsyncProtocolError("actor revision must increase monotonically")
        filename = f"actor-{revision:012d}.bin"
        metadata = ActorSnapshotMetadata(
            actor_revision=revision,
            continuation_identity_sha256=continuation_identity_sha256,
            source_training_updates=source_training_updates,
            source_transition_id=source_transition_id,
            payload_sha256=hashlib.sha256(payload).hexdigest(),
            payload_bytes=len(payload),
            filename=filename,
            created_unix_ns=time.time_ns(),
        )
        _atomic_binary(self.root / filename, payload)
        atomic_json(self.manifest_path, metadata.to_payload())
        self._prune_obsolete_payloads(current_revision=revision)
        return metadata

    def read_latest(
        self,
        *,
        expected_identity_sha256: str,
        minimum_revision: int | None = None,
        max_payload_bytes: int = MAX_ACTOR_PAYLOAD_BYTES,
    ) -> tuple[ActorSnapshotMetadata, bytes]:
        expected_identity = _sha256(expected_identity_sha256, "continuation identity")
        if max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be positive")
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AsyncProtocolError(f"could not read actor snapshot manifest: {exc}") from exc
        if not isinstance(raw, dict):
            raise AsyncProtocolError("actor snapshot manifest must be an object")
        metadata = ActorSnapshotMetadata.from_payload(raw)
        if metadata.continuation_identity_sha256 != expected_identity:
            raise AsyncProtocolError("actor snapshot continuation identity mismatch")
        if minimum_revision is not None and metadata.actor_revision < _integer(
            minimum_revision, "minimum_revision"
        ):
            raise AsyncProtocolError("actor snapshot revision is stale")
        if metadata.payload_bytes > max_payload_bytes:
            raise AsyncProtocolError("actor snapshot exceeds configured payload limit")
        # ActorSnapshotMetadata has already proven that this is a basename generated from the
        # numeric revision, so no manifest-controlled traversal can escape ``root``.
        path = self.root / metadata.filename
        try:
            payload = path.read_bytes()
        except OSError as exc:
            raise AsyncProtocolError(f"could not read actor payload: {exc}") from exc
        if len(payload) != metadata.payload_bytes:
            raise AsyncProtocolError("actor payload byte length mismatch")
        observed_sha = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(observed_sha, metadata.payload_sha256):
            raise AsyncProtocolError("actor payload SHA-256 mismatch")
        return metadata, payload
