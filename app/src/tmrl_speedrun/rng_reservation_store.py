"""Fresh-session durable custody for reserved RNG, separate from historical v2.

All mutating methods perform synchronous I/O and are WORKER/neutral-shutdown only.
The reservation worker may commit blocks while one custody worker records samples
and transition bindings. Snapshot reads do not acquire the I/O lock. No record
claims a sampled action was physically executed. Rejected/unlinked samples and
unused reserved slots remain explicitly distinct. A missing clean final is an
ambiguous crash tail, never an automatic write-mode recovery opportunity.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import math
import os
import re
import stat
import threading
import uuid
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.rng_reservations import (
    RNGReservation,
    RNGReservationBlock,
    RNGReservationError,
)

RESERVED_RNG_SCHEMA_VERSION = 1
RESERVED_RNG_SESSION_KIND = "tmrl_reserved_rng_session_v1"
RESERVED_RNG_SAMPLE_KIND = "tmrl_reserved_rng_sample_v1"
RESERVED_RNG_LINK_KIND = "tmrl_reserved_rng_transition_link_v1"
RESERVED_RNG_FINAL_KIND = "tmrl_reserved_rng_clean_final_v1"
RESERVED_RNG_FINAL_FILENAME = "clean-final.json"
_ZERO = "0" * 64
_MAX_RECORD_BYTES = 4 * 1024 * 1024
_MAX_STATE_BYTES = 64 * 1024
_MAX_VECTOR = 4096
_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_INDEX_PATTERN = re.compile(r"[0-9]{20}\.json\Z")
_HEADER_FIELDS = {
    "session_id", "identity_sha256", "initial_state_b64", "initial_sample_counter",
    "initial_transition_id", "initial_transition_sha256", "provenance", "max_bytes",
}
_SAMPLE_FIELDS = {
    "session_sha256", "identity_sha256", "sample_index", "sample_monotonic_ns",
    "block_sha256", "before_state_sha256", "after_state_sha256", "applied_actor",
    "observation", "action", "previous_sample_sha256",
}
_LINK_FIELDS = {
    "session_sha256", "identity_sha256", "sample_index", "sample_sha256",
    "previous_link_sha256", "transition",
}
_FINAL_FIELDS = {
    "session_sha256", "identity_sha256", "sample_counter", "generator_state_b64",
    "applied_actor", "sample_count", "last_sample_sha256", "transition_id",
    "transition_sha256", "link_count", "last_link_sha256", "last_bound_sample_index",
    "block_count", "last_block_sha256", "reserved_through_index",
    "reserved_state_sha256", "unused_reserved_count", "sampled_unlinked_count",
    "bytes_before_final", "completion_semantics",
}
_COMPLETION = "clean_sample_custody_not_physical_execution_no_automatic_resume_v1"


class ReservedRNGStoreError(RuntimeError):
    """Custody is not proven; stop and preserve the session for investigation."""


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 10**20 - 1:
        raise ReservedRNGStoreError(f"{label} must be a bounded integer >= {minimum}")
    return int(value)


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or _DIGEST_PATTERN.fullmatch(value) is None:
        raise ReservedRNGStoreError(f"{label} must be lowercase SHA-256")
    return value


def _state(value: Any) -> bytes:
    if not isinstance(value, bytes) or not 0 < len(value) <= _MAX_STATE_BYTES:
        raise ReservedRNGStoreError("full RNG state must be bounded nonempty immutable bytes")
    return value


def _decode_state(value: Any) -> bytes:
    try:
        if not isinstance(value, str):
            raise ValueError("state encoding is not a string")
        return _state(base64.b64decode(value, validate=True))
    except ValueError as exc:
        raise ReservedRNGStoreError("invalid RNG state encoding") from exc


def _state_sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _vector(value: Any, *, length: int | None = None) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or not 0 < len(value) <= _MAX_VECTOR:
        raise ReservedRNGStoreError("vector must be a bounded nonempty list or tuple")
    if length is not None and len(value) != length:
        raise ReservedRNGStoreError("vector dimension mismatch")
    result = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, Real):
            raise ReservedRNGStoreError("vector contains a nonnumeric component")
        converted = float(component)
        if not math.isfinite(converted):
            raise ReservedRNGStoreError("vector contains a nonfinite component")
        result.append(converted)
    return tuple(result)


def _action(value: Any) -> tuple[float, ...]:
    result = _vector(value, length=3)
    if not (-1 <= result[0] <= 1 and 0 <= result[1] <= 1 and 0 <= result[2] <= 1):
        raise ReservedRNGStoreError("requested action is outside Trackmania bounds")
    return result


def _record(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    content = {"schema_version": RESERVED_RNG_SCHEMA_VERSION, "kind": kind, **payload}
    digest = hashlib.sha256(b"tmrl.reserved-rng.custody.v1\0" + canonical_json_bytes(content))
    return {**content, "record_sha256": digest.hexdigest()}


def _decode_record(encoded: bytes, kind: str, fields: set[str]) -> dict[str, Any]:
    try:
        payload = json.loads(encoded)
        if not isinstance(payload, dict) or set(payload) != fields | {
            "schema_version", "kind", "record_sha256",
        }:
            raise ValueError("unexpected custody record fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("unsupported custody record schema")
        if payload["kind"] != kind:
            raise ValueError("custody record kind mismatch")
        digest = _digest(payload["record_sha256"], "record_sha256")
        content = {key: value for key, value in payload.items() if key != "record_sha256"}
        expected = hashlib.sha256(
            b"tmrl.reserved-rng.custody.v1\0" + canonical_json_bytes(content)
        ).hexdigest()
        if digest != expected or canonical_json_bytes(payload) != encoded:
            raise ValueError("custody record hash/canonical encoding mismatch")
        return payload
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ReservedRNGStoreError(f"invalid {kind} record: {exc}") from exc


def _regular(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ReservedRNGStoreError(f"custody path is a symlink/reparse point: {path}")
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid or (not directory and info.st_nlink != 1):
        raise ReservedRNGStoreError(f"custody path is not an exclusive regular artifact: {path}")
    return info


def _read(path: Path) -> bytes:
    size = _regular(path).st_size
    if not 0 < size <= _MAX_RECORD_BYTES:
        raise ReservedRNGStoreError("custody record size is outside the bound")
    with path.open("rb") as handle:
        result = handle.read(_MAX_RECORD_BYTES + 1)
    if len(result) != size:
        raise ReservedRNGStoreError("custody artifact changed while being read")
    return result


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        # Windows publication below uses a no-replace WRITE_THROUGH rename.
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_no_replace(temporary: Path, destination: Path) -> None:
    if os.name == "nt":
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        move = kernel32.MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        # MOVEFILE_WRITE_THROUGH, deliberately NOT REPLACE_EXISTING/COPY_ALLOWED.
        if not move(str(temporary), str(destination), 0x8):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.link(temporary, destination)  # Fails atomically if destination exists.
        temporary.unlink()
        _sync_directory(destination.parent)


def _atomic_immutable(path: Path, encoded: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    # Do not delete a failed/torn temporary: it makes the ambiguous tail visible.
    with temporary.open("xb") as handle:
        written = handle.write(encoded)
        if written != len(encoded):
            raise OSError("short custody record write")
        handle.flush()
        os.fsync(handle.fileno())
    _publish_no_replace(temporary, path)


def _actor(value: Any, identity: str) -> dict[str, Any]:
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int:
        raise ReservedRNGStoreError("sample actor metadata is invalid")
    metadata = ActorSnapshotMetadata.from_payload(value)
    if metadata.continuation_identity_sha256 != identity or metadata.to_payload() != value:
        raise ReservedRNGStoreError("sample actor identity/canonical metadata mismatch")
    return metadata.to_payload()


def _actor_order(previous: dict[str, Any] | None, current: dict[str, Any]) -> None:
    if previous is None:
        return
    if current["actor_revision"] < previous["actor_revision"] or (
        current["actor_revision"] == previous["actor_revision"] and current != previous
    ) or any(current[key] < previous[key] for key in (
        "source_training_updates", "source_transition_id",
    )):
        raise ReservedRNGStoreError("sample actor revision/source regressed or changed in place")


@dataclass(slots=True)
class _VerifiedBlockDecodeCache:
    """One decoded immutable block; every use still rereads its current disk bytes.

    This saves repeated JSON/base64/canonical-hash work for consecutive samples
    from the same block. It is local to a verification call, never a session
    history, and never substitutes cached bytes for current filesystem evidence.
    """

    encoded: bytes | None = None
    block: RNGReservationBlock | None = None


def _load_block(
    root: Path, digest: str, identity: str,
    *, decoded_cache: _VerifiedBlockDecodeCache | None = None,
) -> RNGReservationBlock:
    try:
        # Always recheck exclusive-file metadata and read the current artifact.
        # A block modified/removed/aliased after a cache hit must still fail closed.
        encoded = _read(root / "blocks" / f"{_digest(digest, 'block')}.json")
        block = (
            decoded_cache.block
            if decoded_cache is not None and decoded_cache.block is not None
            and decoded_cache.encoded == encoded
            else RNGReservationBlock.from_bytes(encoded)
        )
    except RNGReservationError as exc:
        raise ReservedRNGStoreError("committed reservation block is invalid") from exc
    if block.block_sha256 != digest or block.identity_sha256 != identity:
        raise ReservedRNGStoreError("committed reservation block identity/hash mismatch")
    _state(block.states[0])
    if decoded_cache is not None:
        decoded_cache.encoded, decoded_cache.block = encoded, block
    return block


def _sample_slot(
    root: Path, sample: dict[str, Any], identity: str,
    *, decoded_cache: _VerifiedBlockDecodeCache | None = None,
) -> RNGReservation:
    block = _load_block(root, sample["block_sha256"], identity, decoded_cache=decoded_cache)
    index = _integer(sample["sample_index"], "sample_index", 1)
    offset = index - block.first_index
    if not 0 <= offset < block.count:
        raise ReservedRNGStoreError("sample index is not inside its committed reservation block")
    slot = RNGReservation(index, block.states[offset], block.states[offset + 1], block.block_sha256)
    if sample["before_state_sha256"] != _state_sha(slot.before_state) or (
        sample["after_state_sha256"] != _state_sha(slot.after_state)
    ):
        raise ReservedRNGStoreError("sample full-state custody mismatch")
    return slot


def _sample_record(root: Path, index: int) -> dict[str, Any]:
    return _decode_record(
        _read(root / "samples" / f"{index:020d}.json"), RESERVED_RNG_SAMPLE_KIND, _SAMPLE_FIELDS,
    )


def _validate_link(sample: dict[str, Any], payload: Any) -> TransitionRecord:
    if not isinstance(payload, dict):
        raise ReservedRNGStoreError("transition binding has no transition payload")
    components = payload.get("reward_components")
    if not isinstance(components, dict):
        raise ReservedRNGStoreError("transition reward component schema is invalid")
    transition = TransitionRecord.from_payload(
        payload, observation_dim=len(sample["observation"]), action_dim=3,
        component_names=tuple(components),
    )
    actor = sample["applied_actor"]
    if (
        canonical_json_bytes(transition.observation) != canonical_json_bytes(sample["observation"])
        or canonical_json_bytes(transition.replay_action) != canonical_json_bytes(sample["action"])
        or transition.policy_revision != actor["actor_revision"]
        or transition.policy_source_training_updates != actor["source_training_updates"]
        or transition.policy_source_transition_id != actor["source_transition_id"]
        or transition.to_payload() != payload
    ):
        raise ReservedRNGStoreError("transition does not match sampled observation/action/actor")
    return transition


@dataclass(frozen=True, slots=True)
class ReservedRNGStoreSnapshot:
    sample_counter: int
    reserved_through_index: int
    transition_id: int
    bytes_used: int
    max_bytes: int
    finalized: bool
    failure: str | None


class ReservedRNGStore:
    """Fresh unique root only. There is intentionally no open/resume-for-write API."""

    root: Path
    _identity: str
    _header: dict[str, Any]
    _session_sha: str
    _lock: threading.RLock
    _max_bytes: int
    _final_reserve: int
    _bytes_used: int
    _failure: str | None
    _finalized: bool
    _sample_counter: int
    _sample_state: bytes
    _sample_sha: str
    _sample_monotonic_ns: int
    _last_actor: dict[str, Any] | None
    _observation_dim: int | None
    _reserved_counter: int
    _reserved_state: bytes
    _block_sha: str
    _block_count: int
    _transition_id: int
    _transition_sha: str
    _link_sha: str
    _bound_sample_index: int
    _collector_session: str | None

    def __init__(self) -> None:
        raise ReservedRNGStoreError("use ReservedRNGStore.create with a fresh unique root")

    @classmethod
    def create(
        cls, root: str | Path, *, identity_sha256: str, initial_state: bytes,
        initial_sample_counter: int, initial_transition_id: int,
        initial_transition_sha256: str, provenance: dict[str, Any], max_bytes: int,
    ) -> ReservedRNGStore:
        identity = _digest(identity_sha256, "identity_sha256")
        initial = _state(initial_state)
        sample_counter = _integer(initial_sample_counter, "initial_sample_counter")
        transition_id = _integer(initial_transition_id, "initial_transition_id")
        transition_sha = _digest(initial_transition_sha256, "initial_transition_sha256")
        budget = _integer(max_bytes, "max_bytes", 1)
        if not isinstance(provenance, dict):
            raise ReservedRNGStoreError("provenance must be a canonical JSON object")
        header = _record(RESERVED_RNG_SESSION_KIND, {
            "session_id": uuid.uuid4().hex, "identity_sha256": identity,
            "initial_state_b64": base64.b64encode(initial).decode("ascii"),
            "initial_sample_counter": sample_counter, "initial_transition_id": transition_id,
            "initial_transition_sha256": transition_sha,
            "provenance": json.loads(canonical_json_bytes(provenance)), "max_bytes": budget,
        })
        encoded = canonical_json_bytes(header)
        reserve = 32768 + 2 * len(initial)
        if len(encoded) > _MAX_RECORD_BYTES or 2 * len(encoded) + reserve > budget:
            raise ReservedRNGStoreError("disk budget cannot admit header and clean-final reserve")
        path = Path(root).absolute()
        _regular(path.parent, directory=True)
        try:
            path.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ReservedRNGStoreError(
                "existing RNG session cannot be reopened for writing"
            ) from exc
        for name in ("blocks", "samples", "links"):
            (path / name).mkdir()
        _sync_directory(path)
        _sync_directory(path.parent)
        instance = object.__new__(cls)
        instance.root = path
        instance._identity = identity
        instance._header = header
        instance._session_sha = header["record_sha256"]
        instance._lock = threading.RLock()
        instance._max_bytes = budget
        instance._final_reserve = reserve
        instance._bytes_used = 0
        instance._failure = None
        instance._finalized = False
        instance._sample_counter = sample_counter
        instance._sample_state = initial
        instance._sample_sha = instance._session_sha
        instance._sample_monotonic_ns = 0
        instance._last_actor = None
        instance._observation_dim = None
        instance._reserved_counter = sample_counter
        instance._reserved_state = initial
        instance._block_sha = _ZERO
        instance._block_count = 0
        instance._transition_id = transition_id
        instance._transition_sha = transition_sha
        instance._link_sha = instance._session_sha
        instance._bound_sample_index = sample_counter
        instance._collector_session = None
        instance._refresh_snapshot()
        instance._write(path / "session.json", encoded)
        return instance

    def _refresh_snapshot(self) -> None:
        self._snapshot = ReservedRNGStoreSnapshot(
            self._sample_counter, self._reserved_counter, self._transition_id,
            self._bytes_used, self._max_bytes, self._finalized, self._failure,
        )

    def snapshot(self) -> ReservedRNGStoreSnapshot:
        """Lock-free cached immutable metrics; no worker I/O lock or filesystem access."""
        return self._snapshot

    def _check_writable(self) -> None:
        if self._failure is not None or self._finalized:
            raise ReservedRNGStoreError("RNG custody store is failed or already finalized")

    def _fail(self, exc: Exception) -> None:
        self._failure = f"{type(exc).__name__}: {exc}"
        self._refresh_snapshot()

    def _write(self, path: Path, encoded: bytes, *, final: bool = False) -> None:
        self._check_writable()
        reserve = 0 if final else self._final_reserve
        if not 0 < len(encoded) <= _MAX_RECORD_BYTES or (
            self._bytes_used + 2 * len(encoded) + reserve > self._max_bytes
        ):
            raise ReservedRNGStoreError("RNG custody disk budget exhausted before write admission")
        _regular(self.root, directory=True)
        _regular(path.parent, directory=True)
        try:
            _atomic_immutable(path, encoded)
        except Exception as exc:
            self._fail(exc)
            raise ReservedRNGStoreError("RNG custody immutable publication failed") from exc
        self._bytes_used += len(encoded)
        self._refresh_snapshot()

    def commit_block(self, block: RNGReservationBlock) -> None:
        with self._lock:
            try:
                self._check_writable()
                block = RNGReservationBlock.from_bytes(block.to_bytes())
                if (
                    block.identity_sha256 != self._identity
                    or block.first_index != self._reserved_counter + 1
                    or block.previous_block_sha256 != self._block_sha
                    or block.states[0] != self._reserved_state
                ):
                    raise ReservedRNGStoreError("reservation block chain is inconsistent")
                _state(block.states[0])
                _integer(block.last_index, "last reserved index", 1)
                self._write(self.root / "blocks" / f"{block.block_sha256}.json", block.to_bytes())
                self._reserved_counter = block.last_index
                self._reserved_state = block.states[-1]
                self._block_sha = block.block_sha256
                self._block_count += 1
                self._refresh_snapshot()
            except Exception as exc:
                self._fail(exc)
                raise

    def append_sample(
        self, *, reservation: RNGReservation, sample_monotonic_ns: int,
        applied_actor: ActorSnapshotMetadata, observation: tuple[float, ...],
        action: tuple[float, float, float],
    ) -> None:
        with self._lock:
            try:
                self._check_writable()
                index = _integer(reservation.index, "sample_index", 1)
                monotonic_ns = _integer(sample_monotonic_ns, "sample_monotonic_ns", 1)
                actor = _actor(applied_actor.to_payload(), self._identity)
                _actor_order(self._last_actor, actor)
                obs = _vector(observation, length=self._observation_dim)
                requested = _action(action)
                sample = _record(RESERVED_RNG_SAMPLE_KIND, {
                    "session_sha256": self._session_sha, "identity_sha256": self._identity,
                    "sample_index": index, "sample_monotonic_ns": monotonic_ns,
                    "block_sha256": _digest(reservation.block_sha256, "block_sha256"),
                    "before_state_sha256": _state_sha(_state(reservation.before_state)),
                    "after_state_sha256": _state_sha(_state(reservation.after_state)),
                    "applied_actor": actor, "observation": list(obs), "action": list(requested),
                    "previous_sample_sha256": self._sample_sha,
                })
                slot = _sample_slot(self.root, sample, self._identity)
                if (
                    index != self._sample_counter + 1
                    or index > self._reserved_counter
                    or reservation != slot or slot.before_state != self._sample_state
                    or monotonic_ns < self._sample_monotonic_ns
                ):
                    raise ReservedRNGStoreError(
                        "sample index/state/timestamp chain is inconsistent"
                    )
                self._write(
                    self.root / "samples" / f"{index:020d}.json", canonical_json_bytes(sample)
                )
                self._sample_counter = index
                self._sample_state = slot.after_state
                self._sample_sha = sample["record_sha256"]
                self._sample_monotonic_ns = monotonic_ns
                self._last_actor = actor
                self._observation_dim = len(obs)
                self._refresh_snapshot()
            except Exception as exc:
                self._fail(exc)
                raise

    def bind_transition(self, sample_index: int, transition: TransitionRecord) -> None:
        with self._lock:
            try:
                self._check_writable()
                index = _integer(sample_index, "sample_index", 1)
                if not self._bound_sample_index < index <= self._sample_counter:
                    raise ReservedRNGStoreError("transition reuses/reorders an unpersisted sample")
                sample = _sample_record(self.root, index)
                transition.verify_content_hash()
                payload = json.loads(canonical_json_bytes(transition.to_payload()))
                checked = _validate_link(sample, payload)
                if (
                    checked.transition_id != self._transition_id + 1
                    or checked.previous_transition_sha256 != self._transition_sha
                    or (self._collector_session is not None
                        and checked.collector_session_id != self._collector_session)
                    or sample["session_sha256"] != self._session_sha
                ):
                    raise ReservedRNGStoreError("transition ID/hash/session chain is inconsistent")
                link = _record(RESERVED_RNG_LINK_KIND, {
                    "session_sha256": self._session_sha, "identity_sha256": self._identity,
                    "sample_index": index, "sample_sha256": sample["record_sha256"],
                    "previous_link_sha256": self._link_sha, "transition": payload,
                })
                self._write(
                    self.root / "links" / f"{checked.transition_id:020d}.json",
                    canonical_json_bytes(link),
                )
                self._transition_id = checked.transition_id
                self._transition_sha = checked.content_sha256
                self._link_sha = link["record_sha256"]
                self._bound_sample_index = index
                self._collector_session = checked.collector_session_id
                self._refresh_snapshot()
            except Exception as exc:
                self._fail(exc)
                raise

    def finalize(
        self, *, sample_counter: int, generator_state: bytes,
        transition_id: int, transition_sha256: str,
    ) -> dict[str, Any]:
        """Call only AFTER neutral controls, worker drain and final checkpoint ACK.

        The caller supplies that acknowledged boundary; this store verifies its
        exact custody chain, not the external controller or learner ACK itself.
        """
        with self._lock:
            try:
                self._check_writable()
                if (
                    _integer(sample_counter, "sample_counter") != self._sample_counter
                    or _state(generator_state) != self._sample_state
                    or _integer(transition_id, "transition_id") != self._transition_id
                    or _digest(transition_sha256, "transition_sha256") != self._transition_sha
                ):
                    raise ReservedRNGStoreError(
                        "final sampled state or acknowledged boundary mismatch"
                    )
                sample_count = sample_counter - self._header["initial_sample_counter"]
                link_count = transition_id - self._header["initial_transition_id"]
                final = _record(RESERVED_RNG_FINAL_KIND, {
                    "session_sha256": self._session_sha, "identity_sha256": self._identity,
                    "sample_counter": sample_counter,
                    "generator_state_b64": base64.b64encode(generator_state).decode("ascii"),
                    "applied_actor": self._last_actor, "sample_count": sample_count,
                    "last_sample_sha256": self._sample_sha, "transition_id": transition_id,
                    "transition_sha256": transition_sha256, "link_count": link_count,
                    "last_link_sha256": self._link_sha,
                    "last_bound_sample_index": self._bound_sample_index,
                    "block_count": self._block_count, "last_block_sha256": self._block_sha,
                    "reserved_through_index": self._reserved_counter,
                    "reserved_state_sha256": _state_sha(self._reserved_state),
                    "unused_reserved_count": self._reserved_counter - sample_counter,
                    "sampled_unlinked_count": sample_count - link_count,
                    "bytes_before_final": self._bytes_used, "completion_semantics": _COMPLETION,
                })
                _verify(self.root, self._identity, candidate=final)
                encoded = canonical_json_bytes(final)
                self._write(self.root / RESERVED_RNG_FINAL_FILENAME, encoded, final=True)
                self._finalized = True
                self._refresh_snapshot()
                return {**final, "final_sha256": hashlib.sha256(encoded).hexdigest(),
                        "final_path": str(self.root / RESERVED_RNG_FINAL_FILENAME)}
            except Exception as exc:
                self._fail(exc)
                raise


def _inventory(root: Path, *, finalized: bool) -> tuple[int, dict[str, int]]:
    _regular(root, directory=True)
    expected = {"session.json", "blocks", "samples", "links"}
    if finalized:
        expected.add(RESERVED_RNG_FINAL_FILENAME)
    if {entry.name for entry in root.iterdir()} != expected:
        raise ReservedRNGStoreError("session inventory has missing/unknown/torn artifacts")
    total = _regular(root / "session.json").st_size
    if finalized:
        total += _regular(root / RESERVED_RNG_FINAL_FILENAME).st_size
    counts = {}
    for directory in ("blocks", "samples", "links"):
        folder = root / directory
        _regular(folder, directory=True)
        count = 0
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name
                valid = (
                    name.endswith(".json") and _DIGEST_PATTERN.fullmatch(name[:-5]) is not None
                    if directory == "blocks" else _INDEX_PATTERN.fullmatch(name) is not None
                )
                if not valid:
                    raise ReservedRNGStoreError("unknown/temporary custody artifact")
                total += _regular(folder / name).st_size
                count += 1
        counts[directory] = count
    return total, counts


def _verify(
    root: Path, identity: str, *, candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    total_bytes, counts = _inventory(root, finalized=candidate is None)
    header = _decode_record(_read(root / "session.json"), RESERVED_RNG_SESSION_KIND, _HEADER_FIELDS)
    if header["identity_sha256"] != identity:
        raise ReservedRNGStoreError("reserved session identity mismatch")
    if not isinstance(header["session_id"], str) or re.fullmatch(
        r"[0-9a-f]{32}", header["session_id"],
    ) is None or not isinstance(header["provenance"], dict):
        raise ReservedRNGStoreError("session identifier/provenance is invalid")
    max_bytes = _integer(header["max_bytes"], "max_bytes", 1)
    if total_bytes > max_bytes:
        raise ReservedRNGStoreError("reserved session exceeds disk budget")
    initial_state = _decode_state(header["initial_state_b64"])
    initial_counter = _integer(header["initial_sample_counter"], "initial_sample_counter")
    initial_transition = _integer(header["initial_transition_id"], "initial_transition_id")
    initial_transition_sha = _digest(header["initial_transition_sha256"], "initial transition")
    final_encoded = (_read(root / RESERVED_RNG_FINAL_FILENAME) if candidate is None
                     else canonical_json_bytes(candidate))
    final = _decode_record(final_encoded, RESERVED_RNG_FINAL_KIND, _FINAL_FIELDS)
    if final["session_sha256"] != header["record_sha256"] or (
        final["identity_sha256"] != identity or final["completion_semantics"] != _COMPLETION
    ):
        raise ReservedRNGStoreError("clean final session/semantics mismatch")
    if final["applied_actor"] is not None:
        _actor(final["applied_actor"], identity)
    for key in (
        "sample_counter", "sample_count", "transition_id", "link_count",
        "last_bound_sample_index", "block_count", "reserved_through_index",
        "unused_reserved_count", "sampled_unlinked_count", "bytes_before_final",
    ):
        _integer(final[key], key)
    if (
        final["sample_count"] != counts["samples"]
        or final["link_count"] != counts["links"] or final["block_count"] != counts["blocks"]
        or final["sample_counter"] != initial_counter + counts["samples"]
        or final["transition_id"] != initial_transition + counts["links"]
        or final["bytes_before_final"] != total_bytes - (
            len(final_encoded) if candidate is None else 0
        )
        or final["sampled_unlinked_count"] != counts["samples"] - counts["links"]
        or final["unused_reserved_count"] != (
            final["reserved_through_index"] - final["sample_counter"]
        )
    ):
        raise ReservedRNGStoreError("clean final counters/inventory are inconsistent")
    # Keep at most one decoded block, independent of the number of samples.
    # Raw block bytes and exclusive-file metadata remain checked on every load.
    decoded_cache = _VerifiedBlockDecodeCache()
    # Walk block chain backwards without retaining the session's states in RAM.
    block_hash = _digest(final["last_block_sha256"], "last block")
    expected_end = final["reserved_through_index"]
    expected_state_sha = _digest(final["reserved_state_sha256"], "reserved state")
    for _ in range(counts["blocks"]):
        block = _load_block(root, block_hash, identity, decoded_cache=decoded_cache)
        if block.last_index != expected_end or _state_sha(block.states[-1]) != expected_state_sha:
            raise ReservedRNGStoreError("reservation block chain state/index mismatch")
        expected_end = block.first_index - 1
        expected_state_sha = _state_sha(block.states[0])
        block_hash = block.previous_block_sha256
    if block_hash != _ZERO or expected_end != initial_counter or (
        expected_state_sha != _state_sha(initial_state)
    ):
        raise ReservedRNGStoreError("reservation block chain does not reach source anchor")
    sample_sha = header["record_sha256"]
    sample_state = initial_state
    last_actor = None
    previous_time = 0
    observation_dim = None
    for index in range(initial_counter + 1, final["sample_counter"] + 1):
        sample = _sample_record(root, index)
        if (sample["session_sha256"] != header["record_sha256"]
            or sample["identity_sha256"] != identity
            or sample["previous_sample_sha256"] != sample_sha
            or sample["sample_index"] != index):
            raise ReservedRNGStoreError("sample session/index/hash chain mismatch")
        actor = _actor(sample["applied_actor"], identity)
        _actor_order(last_actor, actor)
        observation = _vector(sample["observation"], length=observation_dim)
        _action(sample["action"])
        observation_dim = len(observation)
        monotonic_ns = _integer(sample["sample_monotonic_ns"], "sample timestamp", 1)
        slot = _sample_slot(root, sample, identity, decoded_cache=decoded_cache)
        if slot.before_state != sample_state or monotonic_ns < previous_time:
            raise ReservedRNGStoreError("sample RNG state/timestamp chain mismatch")
        sample_state, previous_time = slot.after_state, monotonic_ns
        last_actor, sample_sha = actor, sample["record_sha256"]
    if sample_sha != final["last_sample_sha256"] or sample_state != _decode_state(
        final["generator_state_b64"],
    ) or last_actor != final["applied_actor"]:
        raise ReservedRNGStoreError("clean final does not contain the last sampled RNG/actor state")
    link_sha = header["record_sha256"]
    transition_sha = initial_transition_sha
    bound_index = initial_counter
    collector_session = None
    for transition_id in range(initial_transition + 1, final["transition_id"] + 1):
        link = _decode_record(
            _read(root / "links" / f"{transition_id:020d}.json"),
            RESERVED_RNG_LINK_KIND, _LINK_FIELDS,
        )
        index = _integer(link["sample_index"], "bound sample index", 1)
        if not bound_index < index <= final["sample_counter"]:
            raise ReservedRNGStoreError("transition sample binding was reused or reordered")
        sample = _sample_record(root, index)
        transition = _validate_link(sample, link["transition"])
        if (
            link["session_sha256"] != header["record_sha256"]
            or link["identity_sha256"] != identity or link["previous_link_sha256"] != link_sha
            or link["sample_sha256"] != sample["record_sha256"]
            or transition.transition_id != transition_id
            or transition.previous_transition_sha256 != transition_sha
            or (collector_session is not None
                and transition.collector_session_id != collector_session)
        ):
            raise ReservedRNGStoreError("transition link/record chain mismatch")
        link_sha, transition_sha = link["record_sha256"], transition.content_sha256
        bound_index, collector_session = index, transition.collector_session_id
    if (link_sha != final["last_link_sha256"] or transition_sha != final["transition_sha256"]
        or bound_index != final["last_bound_sample_index"]):
        raise ReservedRNGStoreError("clean final transition boundary mismatch")
    return {**final, "generator_state": sample_state,
            "final_sha256": hashlib.sha256(final_encoded).hexdigest(),
            "final_path": str(root / RESERVED_RNG_FINAL_FILENAME)}


def verify_reserved_rng_session(
    root: str | Path, expected_identity_sha256: str,
) -> dict[str, Any]:
    """Read-only full verification; returns exact final bytes and actor payload.

    Absence of a clean final, any extra/torn artifact, or any broken chain fails
    closed. Success does not authorize automatic resume or imply physical action
    execution. ``applied_actor`` is its canonical metadata payload, or None.
    """
    try:
        return _verify(Path(root), _digest(expected_identity_sha256, "expected identity"))
    except ReservedRNGStoreError:
        raise
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise ReservedRNGStoreError(f"reserved RNG session verification failed: {exc}") from exc
