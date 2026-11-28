"""Fresh physical-v2 grouped custody, preserving logical reserved-RNG v1 hashes.

All writes belong to workers or neutral shutdown. A group is published durably
before its receipt is returned; that receipt is NOT a WAL, network, learner or
physical-controller acknowledgement. The mandatory physical descriptor rejects
accidental historical-v1 decoding. There is deliberately no write-mode reopen.
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import re
import stat
import threading
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.rng_reservation_store import (
    _LINK_FIELDS,
    _SAMPLE_FIELDS,
    RESERVED_RNG_FINAL_FILENAME,
    RESERVED_RNG_FINAL_KIND,
    RESERVED_RNG_LINK_KIND,
    RESERVED_RNG_SAMPLE_KIND,
    RESERVED_RNG_SESSION_KIND,
    ReservedRNGStoreError,
    ReservedRNGStoreSnapshot,
    _action,
    _actor,
    _actor_order,
    _decode_record,
    _digest,
    _integer,
    _record,
    _state,
    _state_sha,
    _validate_link,
    _vector,
)
from tmrl_speedrun.rng_reservations import RNGReservation, RNGReservationBlock

GROUPED_RNG_SCHEMA_VERSION = 2
GROUPED_RNG_STORAGE_KIND = "tmrl_reserved_rng_grouped_storage_v2"
GROUPED_RNG_GROUP_KIND = "tmrl_reserved_rng_commit_group_v2"
GROUPED_RNG_FINAL_KIND = "tmrl_reserved_rng_grouped_clean_final_v2"
GROUPED_RNG_STORAGE_FILENAME = "storage-v2.json"
GROUPED_RNG_FINAL_FILENAME = "grouped-clean-final-v2.json"
GROUPED_RNG_MAX_SAMPLES = 128
GROUPED_RNG_MAX_BINDINGS = 8
GROUPED_RNG_MAX_BYTES = 1024 * 1024
GROUPED_RNG_HASH_DOMAIN = b"tmrl.reserved-rng.grouped.v2\0"
GROUPED_RNG_STORAGE_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "max_samples_per_group",
    "max_bindings_per_group",
    "max_group_bytes",
}
GROUPED_RNG_GROUP_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "group_index",
    "previous_group_sha256",
    "samples",
    "links",
}
GROUPED_RNG_FINAL_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "group_count",
    "last_group_sha256",
    "logical_final_sha256",
    "bytes_before_final",
}
_ZERO = "0" * 64
_MAX_RECORD_BYTES = 4 * 1024 * 1024
_INDEX_PATTERN = re.compile(r"[0-9]{20}\.json\Z")
_COMPLETION = "clean_sample_custody_not_physical_execution_no_automatic_resume_v1"


class GroupedRNGStoreError(ReservedRNGStoreError):
    """Grouped custody is uncertain; preserve all artifacts and stop safely."""


@dataclass(frozen=True, slots=True)
class GroupedSampleInput:
    reservation: RNGReservation
    sample_monotonic_ns: int
    applied_actor: ActorSnapshotMetadata
    observation: tuple[float, ...]
    action: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class GroupedBindingInput:
    sample_index: int
    transition: TransitionRecord


@dataclass(frozen=True, slots=True)
class GroupedCommitReceipt:
    group_index: int
    group_sha256: str
    sample_counter: int
    transition_id: int
    transition_sha256: str
    sample_count: int
    link_count: int


def grouped_record(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Canonical physical-v2 content; never reinterpret a logical-v1 hash."""
    content = {"schema_version": GROUPED_RNG_SCHEMA_VERSION, "kind": kind, **payload}
    return {
        **content,
        "record_sha256": hashlib.sha256(
            GROUPED_RNG_HASH_DOMAIN + canonical_json_bytes(content)
        ).hexdigest(),
    }


def decode_grouped_record(encoded: bytes, kind: str, fields: set[str]) -> dict[str, Any]:
    try:
        payload = json.loads(encoded)
        if not isinstance(payload, dict) or set(payload) != fields | {
            "schema_version",
            "kind",
            "record_sha256",
        }:
            raise ValueError("unexpected physical-v2 record fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 2:
            raise ValueError("unsupported grouped storage schema")
        if payload["kind"] != kind:
            raise ValueError("physical-v2 kind mismatch")
        digest = _digest(payload["record_sha256"], "record_sha256")
        content = {key: value for key, value in payload.items() if key != "record_sha256"}
        expected = hashlib.sha256(GROUPED_RNG_HASH_DOMAIN + canonical_json_bytes(content))
        if digest != expected.hexdigest() or canonical_json_bytes(payload) != encoded:
            raise ValueError("physical-v2 hash/canonical encoding mismatch")
        return payload
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GroupedRNGStoreError(f"invalid {kind} record: {exc}") from exc


def regular_artifact(path: Path, *, directory: bool = False) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise GroupedRNGStoreError(f"grouped path is a symlink/reparse point: {path}")
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid or (not directory and info.st_nlink != 1):
        raise GroupedRNGStoreError(f"grouped path is not an exclusive regular artifact: {path}")
    return info


def read_grouped_artifact(path: Path, *, max_bytes: int = _MAX_RECORD_BYTES) -> bytes:
    size = regular_artifact(path).st_size
    if not 0 < size <= max_bytes:
        raise GroupedRNGStoreError("grouped artifact size is outside the bound")
    with path.open("rb") as handle:
        result = handle.read(max_bytes + 1)
    if len(result) != size:
        raise GroupedRNGStoreError("grouped artifact changed while being read")
    return result


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_immutable(path: Path, encoded: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    # Preserve any failed temporary as incident evidence, not a clean empty tail.
    with temporary.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise OSError("short grouped custody write")
        handle.flush()
        os.fsync(handle.fileno())
    if os.name == "nt":
        from ctypes import wintypes

        move = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
        move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
        move.restype = wintypes.BOOL
        # WRITE_THROUGH; no REPLACE_EXISTING and no cross-volume copy fallback.
        if not move(str(temporary), str(path), 0x8):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        os.link(temporary, path)
        temporary.unlink()
        _sync_directory(path.parent)


def _checked_group(path: Path) -> dict[str, Any]:
    group = decode_grouped_record(
        read_grouped_artifact(path, max_bytes=GROUPED_RNG_MAX_BYTES),
        GROUPED_RNG_GROUP_KIND,
        GROUPED_RNG_GROUP_FIELDS,
    )
    samples, links = group["samples"], group["links"]
    if (
        not isinstance(samples, list)
        or not isinstance(links, list)
        or (
            len(samples) > GROUPED_RNG_MAX_SAMPLES
            or len(links) > GROUPED_RNG_MAX_BINDINGS
            or (not samples and not links)
        )
    ):
        raise GroupedRNGStoreError("commit group row limits are invalid")
    for rows, kind, fields in (
        (samples, RESERVED_RNG_SAMPLE_KIND, _SAMPLE_FIELDS),
        (links, RESERVED_RNG_LINK_KIND, _LINK_FIELDS),
    ):
        for row in rows:
            _decode_record(canonical_json_bytes(row), kind, fields)
    return group


def iter_grouped_groups(root: str | Path) -> Iterator[dict[str, Any]]:
    """Ordered physical records, at most one bounded group decoded at a time.

    This checks physical framing and chain, not full custody or finalization.
    Call the independent session verifier before claiming complete evidence.
    """
    path = Path(root)
    storage = decode_grouped_record(
        read_grouped_artifact(path / GROUPED_RNG_STORAGE_FILENAME),
        GROUPED_RNG_STORAGE_KIND,
        GROUPED_RNG_STORAGE_FIELDS,
    )
    folder = path / "groups"
    regular_artifact(folder, directory=True)
    count = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if _INDEX_PATTERN.fullmatch(entry.name) is None:
                raise GroupedRNGStoreError("unknown/torn physical group artifact")
            regular_artifact(Path(entry.path))
            count += 1
    previous = storage["record_sha256"]
    for index in range(1, count + 1):
        group = _checked_group(folder / f"{index:020d}.json")
        if (
            _integer(group["group_index"], "group_index", 1) != index
            or group["previous_group_sha256"] != previous
            or group["session_sha256"] != storage["session_sha256"]
            or group["identity_sha256"] != storage["identity_sha256"]
        ):
            raise GroupedRNGStoreError("physical group sequence/hash/session mismatch")
        previous = group["record_sha256"]
        yield group


def iter_grouped_records(
    root: str | Path,
    *,
    record_type: Literal["samples", "links"],
) -> Iterator[dict[str, Any]]:
    """Monotone, bounded-memory sample/link cursor for independent audits."""
    if record_type not in ("samples", "links"):
        raise GroupedRNGStoreError("unknown logical grouped record type")
    for group in iter_grouped_groups(root):
        yield from group[record_type]


class GroupedRNGStore:
    """New unique directory only; no automatic crash-tail recovery or resume."""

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
    _group_count: int
    _group_sha: str
    _cursor_group_index: int
    _cursor_group_sha: str
    _cursor_samples: tuple[dict[str, Any], ...]
    _cursor_position: int
    _snapshot: ReservedRNGStoreSnapshot

    def __init__(self) -> None:
        raise GroupedRNGStoreError("use GroupedRNGStore.create with a fresh unique root")

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        identity_sha256: str,
        initial_state: bytes,
        initial_sample_counter: int,
        initial_transition_id: int,
        initial_transition_sha256: str,
        provenance: dict[str, Any],
        max_bytes: int,
    ) -> GroupedRNGStore:
        identity = _digest(identity_sha256, "identity_sha256")
        initial = _state(initial_state)
        sample_counter = _integer(initial_sample_counter, "initial_sample_counter")
        transition_id = _integer(initial_transition_id, "initial_transition_id")
        transition_sha = _digest(initial_transition_sha256, "initial_transition_sha256")
        budget = _integer(max_bytes, "max_bytes", 1)
        if not isinstance(provenance, dict):
            raise GroupedRNGStoreError("provenance must be a canonical JSON object")
        header = _record(
            RESERVED_RNG_SESSION_KIND,
            {
                "session_id": uuid.uuid4().hex,
                "identity_sha256": identity,
                "initial_state_b64": base64.b64encode(initial).decode("ascii"),
                "initial_sample_counter": sample_counter,
                "initial_transition_id": transition_id,
                "initial_transition_sha256": transition_sha,
                "provenance": json.loads(canonical_json_bytes(provenance)),
                "max_bytes": budget,
            },
        )
        storage = grouped_record(
            GROUPED_RNG_STORAGE_KIND,
            {
                "session_sha256": header["record_sha256"],
                "identity_sha256": identity,
                "max_samples_per_group": GROUPED_RNG_MAX_SAMPLES,
                "max_bindings_per_group": GROUPED_RNG_MAX_BINDINGS,
                "max_group_bytes": GROUPED_RNG_MAX_BYTES,
            },
        )
        encoded, physical = canonical_json_bytes(header), canonical_json_bytes(storage)
        reserve = 32768 + 2 * len(initial)
        if (
            len(encoded) > _MAX_RECORD_BYTES
            or 2 * (len(encoded) + len(physical)) + reserve > budget
        ):
            raise GroupedRNGStoreError("disk budget cannot admit header and clean-final reserve")
        path = Path(root).absolute()
        regular_artifact(path.parent, directory=True)
        try:
            path.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise GroupedRNGStoreError(
                "existing RNG session cannot be reopened for writing"
            ) from exc
        for name in ("blocks", "groups"):
            (path / name).mkdir()
        _sync_directory(path)
        _sync_directory(path.parent)
        instance = object.__new__(cls)
        instance.root = path
        instance._identity = identity
        instance._header = header
        instance._session_sha = str(header["record_sha256"])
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
        instance._group_count = 0
        instance._group_sha = str(storage["record_sha256"])
        # A forward binding cursor retains only one <=1MiB group, not row history.
        instance._cursor_group_index = 0
        instance._cursor_group_sha = instance._group_sha
        instance._cursor_samples = ()
        instance._cursor_position = 0
        instance._refresh_snapshot()
        instance._write(path / "session.json", encoded)
        instance._write(path / GROUPED_RNG_STORAGE_FILENAME, physical)
        return instance

    def _refresh_snapshot(self) -> None:
        self._snapshot = ReservedRNGStoreSnapshot(
            self._sample_counter,
            self._reserved_counter,
            self._transition_id,
            self._bytes_used,
            self._max_bytes,
            self._finalized,
            self._failure,
        )

    def snapshot(self) -> ReservedRNGStoreSnapshot:
        """Immutable cached metrics: no filesystem access and no I/O lock."""
        return self._snapshot

    def _check_writable(self) -> None:
        if self._failure is not None or self._finalized:
            raise GroupedRNGStoreError("grouped custody store is failed or already finalized")

    def _fail(self, exc: Exception) -> None:
        if self._failure is None:
            self._failure = f"{type(exc).__name__}: {exc}"
        self._refresh_snapshot()

    def _write(self, path: Path, encoded: bytes, *, final: bool = False) -> None:
        self._check_writable()
        reserve = 0 if final else self._final_reserve
        if not 0 < len(encoded) <= _MAX_RECORD_BYTES or (
            self._bytes_used + 2 * len(encoded) + reserve > self._max_bytes
        ):
            raise GroupedRNGStoreError(
                "grouped custody disk budget exhausted before write admission"
            )
        regular_artifact(self.root, directory=True)
        regular_artifact(path.parent, directory=True)
        try:
            _atomic_immutable(path, encoded)
        except Exception as exc:
            self._fail(exc)
            raise GroupedRNGStoreError("grouped custody immutable publication failed") from exc
        self._bytes_used += len(encoded)
        self._refresh_snapshot()

    def commit_block(self, block: RNGReservationBlock) -> None:
        """Unchanged reservations: a slot is available only after this returns."""
        with self._lock:
            try:
                self._check_writable()
                checked = RNGReservationBlock.from_bytes(block.to_bytes())
                if (
                    checked.identity_sha256 != self._identity
                    or checked.first_index != self._reserved_counter + 1
                    or checked.previous_block_sha256 != self._block_sha
                    or checked.states[0] != self._reserved_state
                ):
                    raise GroupedRNGStoreError("reservation block chain is inconsistent")
                _state(checked.states[0])
                _integer(checked.last_index, "last reserved index", 1)
                self._write(
                    self.root / "blocks" / f"{checked.block_sha256}.json", checked.to_bytes()
                )
                self._reserved_counter = checked.last_index
                self._reserved_state = checked.states[-1]
                self._block_sha = checked.block_sha256
                self._block_count += 1
                self._refresh_snapshot()
            except Exception as exc:
                self._fail(exc)
                raise

    def _sample_forward(self, index: int) -> dict[str, Any]:
        while True:
            if self._cursor_position < len(self._cursor_samples):
                sample = self._cursor_samples[self._cursor_position]
                self._cursor_position += 1
                if sample["sample_index"] == index:
                    return sample
                if sample["sample_index"] > index:
                    raise GroupedRNGStoreError("binding cursor skipped requested sample")
                continue
            if self._cursor_group_index >= self._group_count:
                raise GroupedRNGStoreError("binding has no durable sampled evidence")
            self._cursor_group_index += 1
            group = _checked_group(self.root / "groups" / f"{self._cursor_group_index:020d}.json")
            if (
                group["group_index"] != self._cursor_group_index
                or group["previous_group_sha256"] != self._cursor_group_sha
                or group["session_sha256"] != self._session_sha
                or group["identity_sha256"] != self._identity
            ):
                raise GroupedRNGStoreError("binding cursor group identity mismatch")
            self._cursor_samples = tuple(group["samples"])
            self._cursor_group_sha = group["record_sha256"]
            self._cursor_position = 0

    def commit_group(
        self,
        samples: Sequence[GroupedSampleInput],
        bindings: Sequence[GroupedBindingInput],
    ) -> GroupedCommitReceipt:
        """Validate the complete bounded prefix before one immutable durable write.

        Samples may remain unlinked (rejection/ambiguity), and late links may bind
        earlier groups. Never discard such samples or infer physical execution.
        """
        with self._lock:
            try:
                self._check_writable()
                if not isinstance(samples, Sequence) or not isinstance(bindings, Sequence):
                    raise GroupedRNGStoreError("commit group inputs must be bounded sequences")
                # Detach first: caller-owned lists can mutate and a custom Sequence
                # can disagree between __len__ and iteration. Admit actual rows.
                samples = tuple(islice(iter(samples), GROUPED_RNG_MAX_SAMPLES + 1))
                bindings = tuple(islice(iter(bindings), GROUPED_RNG_MAX_BINDINGS + 1))
                if (
                    len(samples) > GROUPED_RNG_MAX_SAMPLES
                    or len(bindings) > GROUPED_RNG_MAX_BINDINGS
                ):
                    raise GroupedRNGStoreError("commit group exceeds row limits")
                if not samples and not bindings:
                    raise GroupedRNGStoreError("empty commit group is not evidence")
                sample_counter, state = self._sample_counter, self._sample_state
                sample_sha, monotonic_ns = self._sample_sha, self._sample_monotonic_ns
                last_actor, dimension = self._last_actor, self._observation_dim
                sample_rows: list[dict[str, Any]] = []
                block: RNGReservationBlock | None = None
                for item in samples:
                    if not isinstance(item, GroupedSampleInput):
                        raise GroupedRNGStoreError("sample input must be typed custody evidence")
                    reservation = item.reservation
                    if not isinstance(reservation, RNGReservation):
                        raise GroupedRNGStoreError("sample has no typed reservation")
                    index = _integer(reservation.index, "sample_index", 1)
                    time_ns = _integer(item.sample_monotonic_ns, "sample_monotonic_ns", 1)
                    actor = _actor(item.applied_actor.to_payload(), self._identity)
                    _actor_order(last_actor, actor)
                    obs, requested = (
                        _vector(item.observation, length=dimension),
                        _action(item.action),
                    )
                    digest = _digest(reservation.block_sha256, "block_sha256")
                    if block is None or block.block_sha256 != digest:
                        block = RNGReservationBlock.from_bytes(
                            read_grouped_artifact(self.root / "blocks" / f"{digest}.json")
                        )
                    if block.block_sha256 != digest or block.identity_sha256 != self._identity:
                        raise GroupedRNGStoreError("committed reservation identity/hash mismatch")
                    if not block.first_index <= index <= block.last_index:
                        raise GroupedRNGStoreError(
                            "sample lies outside committed reservation block"
                        )
                    offset = index - block.first_index
                    slot = RNGReservation(
                        index, block.states[offset], block.states[offset + 1], digest
                    )
                    if (
                        index != sample_counter + 1
                        or index > self._reserved_counter
                        or (
                            reservation != slot
                            or slot.before_state != state
                            or time_ns < monotonic_ns
                        )
                    ):
                        raise GroupedRNGStoreError(
                            "sample index/state/timestamp chain is inconsistent"
                        )
                    row = _record(
                        RESERVED_RNG_SAMPLE_KIND,
                        {
                            "session_sha256": self._session_sha,
                            "identity_sha256": self._identity,
                            "sample_index": index,
                            "sample_monotonic_ns": time_ns,
                            "block_sha256": digest,
                            "before_state_sha256": _state_sha(slot.before_state),
                            "after_state_sha256": _state_sha(slot.after_state),
                            "applied_actor": actor,
                            "observation": list(obs),
                            "action": list(requested),
                            "previous_sample_sha256": sample_sha,
                        },
                    )
                    sample_rows.append(row)
                    sample_counter, state, sample_sha, monotonic_ns = (
                        index,
                        slot.after_state,
                        row["record_sha256"],
                        time_ns,
                    )
                    last_actor, dimension = actor, len(obs)
                pending = {row["sample_index"]: row for row in sample_rows}
                transition_id, transition_sha = self._transition_id, self._transition_sha
                link_sha, bound_index = self._link_sha, self._bound_sample_index
                collector_session = self._collector_session
                link_rows: list[dict[str, Any]] = []
                for binding in bindings:
                    if not isinstance(binding, GroupedBindingInput):
                        raise GroupedRNGStoreError("binding input must be typed custody evidence")
                    index = _integer(binding.sample_index, "sample_index", 1)
                    if not bound_index < index <= sample_counter:
                        raise GroupedRNGStoreError(
                            "transition reuses/reorders an unpersisted sample"
                        )
                    sample = pending.get(index)
                    if sample is None:
                        sample = self._sample_forward(index)
                    binding.transition.verify_content_hash()
                    payload = json.loads(canonical_json_bytes(binding.transition.to_payload()))
                    checked = _validate_link(sample, payload)
                    if checked.transition_id != transition_id + 1 or (
                        checked.previous_transition_sha256 != transition_sha
                        or (
                            collector_session is not None
                            and checked.collector_session_id != collector_session
                        )
                        or sample["session_sha256"] != self._session_sha
                    ):
                        raise GroupedRNGStoreError(
                            "transition ID/hash/session chain is inconsistent"
                        )
                    row = _record(
                        RESERVED_RNG_LINK_KIND,
                        {
                            "session_sha256": self._session_sha,
                            "identity_sha256": self._identity,
                            "sample_index": index,
                            "sample_sha256": sample["record_sha256"],
                            "previous_link_sha256": link_sha,
                            "transition": payload,
                        },
                    )
                    link_rows.append(row)
                    transition_id, transition_sha, link_sha, bound_index, collector_session = (
                        checked.transition_id,
                        checked.content_sha256,
                        row["record_sha256"],
                        index,
                        checked.collector_session_id,
                    )
                # Validate source causality before publication, with bounded staged
                # cursors only. Prior groups have already passed this same check.
                # A later accepted link cannot justify an earlier sampled actor.
                preceding = self._transition_id
                link_position = 0
                for sample in sample_rows:
                    while (
                        link_position < len(link_rows)
                        and link_rows[link_position]["sample_index"] < sample["sample_index"]
                    ):
                        preceding = link_rows[link_position]["transition"]["transition_id"]
                        link_position += 1
                    if sample["applied_actor"]["source_transition_id"] > preceding:
                        raise GroupedRNGStoreError(
                            "sample actor was trained on a future transition"
                        )
                    if (
                        link_position < len(link_rows)
                        and link_rows[link_position]["sample_index"] == sample["sample_index"]
                    ):
                        preceding = link_rows[link_position]["transition"]["transition_id"]
                        link_position += 1
                group_index = self._group_count + 1
                group = grouped_record(
                    GROUPED_RNG_GROUP_KIND,
                    {
                        "session_sha256": self._session_sha,
                        "identity_sha256": self._identity,
                        "group_index": group_index,
                        "previous_group_sha256": self._group_sha,
                        "samples": sample_rows,
                        "links": link_rows,
                    },
                )
                encoded = canonical_json_bytes(group)
                if len(encoded) > GROUPED_RNG_MAX_BYTES:
                    raise GroupedRNGStoreError("commit group exceeds encoded byte limit")
                self._write(self.root / "groups" / f"{group_index:020d}.json", encoded)
                self._sample_counter, self._sample_state = sample_counter, state
                self._sample_sha, self._sample_monotonic_ns = sample_sha, monotonic_ns
                self._last_actor, self._observation_dim = last_actor, dimension
                self._transition_id, self._transition_sha = transition_id, transition_sha
                self._link_sha, self._bound_sample_index = link_sha, bound_index
                self._collector_session = collector_session
                self._group_count, self._group_sha = group_index, group["record_sha256"]
                self._refresh_snapshot()
                return GroupedCommitReceipt(
                    group_index,
                    self._group_sha,
                    sample_counter,
                    transition_id,
                    transition_sha,
                    len(sample_rows),
                    len(link_rows),
                )
            except Exception as exc:
                self._fail(exc)
                raise

    def finalize(
        self,
        *,
        sample_counter: int,
        generator_state: bytes,
        transition_id: int,
        transition_sha256: str,
    ) -> dict[str, Any]:
        """After neutral, drain and ACK: strictly verify then publish both finals."""
        from tmrl_speedrun.grouped_rng_audit import verify_grouped_rng_candidate

        with self._lock:
            try:
                self._check_writable()
                if _integer(sample_counter, "sample_counter") != self._sample_counter or (
                    _state(generator_state) != self._sample_state
                    or _integer(transition_id, "transition_id") != self._transition_id
                    or _digest(transition_sha256, "transition_sha256") != self._transition_sha
                ):
                    raise GroupedRNGStoreError(
                        "final sampled state or acknowledged boundary mismatch"
                    )
                sample_count = sample_counter - self._header["initial_sample_counter"]
                link_count = transition_id - self._header["initial_transition_id"]
                final = _record(
                    RESERVED_RNG_FINAL_KIND,
                    {
                        "session_sha256": self._session_sha,
                        "identity_sha256": self._identity,
                        "sample_counter": sample_counter,
                        "generator_state_b64": base64.b64encode(generator_state).decode("ascii"),
                        "applied_actor": self._last_actor,
                        "sample_count": sample_count,
                        "last_sample_sha256": self._sample_sha,
                        "transition_id": transition_id,
                        "transition_sha256": transition_sha256,
                        "link_count": link_count,
                        "last_link_sha256": self._link_sha,
                        "last_bound_sample_index": self._bound_sample_index,
                        "block_count": self._block_count,
                        "last_block_sha256": self._block_sha,
                        "reserved_through_index": self._reserved_counter,
                        "reserved_state_sha256": _state_sha(self._reserved_state),
                        "unused_reserved_count": self._reserved_counter - sample_counter,
                        "sampled_unlinked_count": sample_count - link_count,
                        "bytes_before_final": self._bytes_used,
                        "completion_semantics": _COMPLETION,
                    },
                )
                encoded = canonical_json_bytes(final)
                physical = grouped_record(
                    GROUPED_RNG_FINAL_KIND,
                    {
                        "session_sha256": self._session_sha,
                        "identity_sha256": self._identity,
                        "group_count": self._group_count,
                        "last_group_sha256": self._group_sha,
                        "logical_final_sha256": hashlib.sha256(encoded).hexdigest(),
                        "bytes_before_final": self._bytes_used,
                    },
                )
                descriptor = canonical_json_bytes(physical)
                if self._bytes_used + 2 * (len(encoded) + len(descriptor)) > self._max_bytes:
                    raise GroupedRNGStoreError("disk budget cannot admit paired clean finals")
                verified = verify_grouped_rng_candidate(self.root, self._identity, final, physical)
                self._write(self.root / RESERVED_RNG_FINAL_FILENAME, encoded, final=True)
                self._write(self.root / GROUPED_RNG_FINAL_FILENAME, descriptor, final=True)
                self._finalized = True
                self._refresh_snapshot()
                # Publish exactly the independently verified proof; keep tool-facing
                # output JSON-safe without replacing the true final sampled state.
                return {key: value for key, value in verified.items() if key != "generator_state"}
            except Exception as exc:
                self._fail(exc)
                raise
