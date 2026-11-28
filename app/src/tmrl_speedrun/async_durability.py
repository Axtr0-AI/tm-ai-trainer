"""Durable offline state primitives for the future asynchronous learner path.

The Windows collector owns :class:`DurableCollectorSpool`; the learner owns
:class:`DurableLearnerJournal`. Both use immutable generation files selected by an atomic
manifest, fsync each appended transition before acknowledging it, reject corruption in any
complete record, and may discard only an incomplete final record left by a torn write.

This is not yet a network or training integration. The next integration boundary must:

* append to the learner journal before sending ``accepted_through``;
* insert the same ordered record into learner-owned replay and apply the deterministic update
  schedule;
* atomically save a full learner/replay/optimizer/RNG checkpoint, publish its exact watermark,
  then compact the learner journal and expose ``checkpointed_through``;
* retain collector spool records until that checkpointed watermark arrives; and
* load the checkpoint through the existing strict v2 validator before replaying the recovery
  plan. Environment temporal state remains non-resumable and requires a confirmed fresh race.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import re
import struct
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from tmrl_speedrun.async_ipc import (
    MAX_FRAME_BYTES,
    AsyncProtocolError,
    OrderedTransitionLedger,
    SessionHello,
    TransitionAck,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.bounded_transition_audit import (
    MAX_AUDIT_BYTES,
    MAX_AUDIT_FRAME_BYTES,
    MAX_AUDIT_GENERATIONS,
    AuditRetentionPolicy,
    BoundedTransitionAuditError,
    GeometryPreviewLearningTransitionAuditPolicy,
    GroupedPersistenceLearningValidationTransitionAuditPolicy,
    PersistenceLearningValidationTransitionAuditPolicy,
    PersistenceValidationTransitionAuditPolicy,
    ReferencePenaltyLearningTransitionAuditPolicy,
    TargetEntropyLearningTransitionAuditPolicy,
    TargetTruncationLearningTransitionAuditPolicy,
    TargetTruncationMidpointTransitionAuditPolicy,
    audit_retention_limits,
    audit_retention_metadata,
    audit_retention_metadata_filename,
    load_audit_retention_metadata,
)
from tmrl_speedrun.checkpoint import atomic_json
from tmrl_speedrun.critic_lr_validation import CriticLRTransitionAuditPolicy
from tmrl_speedrun.crossq_validation import CrossQTransitionAuditPolicy
from tmrl_speedrun.fixed_source_temperature_validation import (
    FixedSourceTemperatureTransitionAuditPolicy,
)
from tmrl_speedrun.full_state_fixed_source_temperature_validation import (
    FullStateFixedSourceTemperatureTransitionAuditPolicy,
)
from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
    GroupedFullContinuationTransitionAuditPolicy,
)
from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
    GroupedSuccessorLongDoseTransitionAuditPolicy,
)
from tmrl_speedrun.soft_return_pair_validation import SoftReturnPairTransitionAuditPolicy

TRANSITION_LOG_MAGIC = b"TMRL-TRANSITION-LOG-V1\n"
TRANSITION_LOG_MANIFEST = "transition-log-manifest.json"
LEARNER_CHECKPOINT_MANIFEST = "learner-checkpoint-watermark.json"
_OUTER_DIGEST_BYTES = hashlib.sha256().digest_size
_LOG_FILENAME = re.compile(r"^transition-log-([0-9]{12})\.bin$")
_SAFE_CHECKPOINT_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,191}$")

LogKind = Literal["collector_spool", "learner_journal"]


class DurabilityError(AsyncProtocolError):
    """Raised when durable asynchronous state is incomplete, corrupt, or incompatible."""


@contextmanager
def diagnostic_phase(
    diagnostics: dict[str, Any] | None, phase: str,
) -> Iterator[None]:
    """Measure one local phase without changing its result or exception semantics."""

    if diagnostics is None:
        yield
        return
    started = time.perf_counter_ns()
    diagnostics["phase"] = phase
    diagnostics["phase_completed"] = False
    try:
        yield
    except BaseException as exc:
        diagnostics.setdefault("failed_phase", phase)
        diagnostics.setdefault("error_type", type(exc).__name__)
        raise
    else:
        diagnostics["phase_completed"] = True
    finally:
        timings = diagnostics.setdefault("timing_ms", {})
        timings[f"{phase}_ms"] = (time.perf_counter_ns() - started) / 1_000_000.0


def _begin_diagnostics(
    diagnostics: dict[str, Any] | None, *, operation: str, transition_id: int,
) -> None:
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update({
            "schema_version": 1,
            "clock": "perf_counter_ns",
            "operation": operation,
            "transition_id": transition_id,
            "started_perf_counter_ns": time.perf_counter_ns(),
            "completed": False,
            "timing_ms": {},
        })


def _finish_diagnostics(diagnostics: dict[str, Any] | None) -> None:
    if diagnostics is not None:
        finished = time.perf_counter_ns()
        diagnostics["finished_perf_counter_ns"] = finished
        diagnostics["timing_ms"]["total_ms"] = (
            finished - diagnostics["started_perf_counter_ns"]
        ) / 1_000_000.0


def _exact_keys(value: dict[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        details: list[str] = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if unknown:
            details.append(f"unknown={','.join(unknown)}")
        raise DurabilityError(f"{context} fields do not match schema ({'; '.join(details)})")


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DurabilityError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _sha256(value: Any, context: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdefABCDEF" for character in value)
    ):
        raise DurabilityError(f"{context} must be a 64-character SHA-256 hex digest")
    return value.lower()


def _json_constant(value: str) -> None:
    raise DurabilityError(f"non-standard JSON constant {value!r} is forbidden")


def _read_json_object(path: Path, context: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), parse_constant=_json_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise DurabilityError(f"could not read {context}: {exc}") from exc
    if not isinstance(raw, dict):
        raise DurabilityError(f"{context} must be a JSON object")
    return raw


def _fsync_directory(directory: Path) -> None:
    """Fsync a directory where the platform supports directory descriptors.

    POSIX/WSL uses this to persist rename entries. Windows rejects directory fsync through the
    CRT; file contents are still fsynced before ``os.replace`` there.
    """

    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        try:
            os.fsync(descriptor)
        except OSError:
            if os.name != "nt":
                raise
    finally:
        os.close(descriptor)


def _audit_limits(policy: AuditRetentionPolicy | None) -> tuple[int, int]:
    if policy is not None:
        approved = audit_retention_limits(policy)
        if type(policy) is GroupedSuccessorLongDoseTransitionAuditPolicy:
            return approved
    return MAX_AUDIT_BYTES, MAX_AUDIT_GENERATIONS


def _audit_inventory_bytes(
    root: Path, generation: int, *, policy: AuditRetentionPolicy | None = None,
) -> dict[str, int]:
    max_bytes, max_generations = _audit_limits(policy)
    paths = tuple(root.glob("transition-log-*.bin"))
    expected = {f"transition-log-{index:012d}.bin" for index in range(generation + 1)}
    orphan = f"transition-log-{generation + 1:012d}.bin"
    names = {path.name for path in paths}
    if generation >= max_generations or len(paths) > max_generations or (
        not expected <= names or not names <= expected | {orphan}
        or any(path.is_symlink() or not path.is_file() for path in paths)
    ):
        raise DurabilityError(
            "bounded retained generation inventory exceeds limits or is incomplete"
        )
    sizes = {path.name: path.stat().st_size for path in paths}
    if sum(sizes.values()) > max_bytes:
        raise DurabilityError("bounded retained generation bytes exceed limits")
    return sizes


def _frame_bytes(transition: TransitionRecord) -> bytes:
    transition.verify_content_hash()
    body = canonical_json_bytes(transition.to_payload())
    if not body or len(body) > MAX_FRAME_BYTES:
        raise DurabilityError(
            f"transition record has {len(body)} bytes; maximum is {MAX_FRAME_BYTES}"
        )
    return struct.pack(">I", len(body)) + body + hashlib.sha256(body).digest()


def _atomic_write_log(
    path: Path, records: tuple[TransitionRecord, ...],
    *, diagnostics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with diagnostic_phase(diagnostics, "generation_file_open"):
            handle = os.fdopen(descriptor, "wb")
        try:
            with diagnostic_phase(diagnostics, "generation_records_write"):
                handle.write(TRANSITION_LOG_MAGIC)
                for record in records:
                    handle.write(_frame_bytes(record))
            with diagnostic_phase(diagnostics, "generation_file_flush"):
                handle.flush()
            with diagnostic_phase(diagnostics, "generation_file_fsync"):
                os.fsync(handle.fileno())
        finally:
            with diagnostic_phase(diagnostics, "generation_file_close"):
                handle.close()
        with diagnostic_phase(diagnostics, "generation_publish"):
            os.replace(temporary, path)
            _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _append_record(
    path: Path, transition: TransitionRecord, *, diagnostics: dict[str, Any] | None = None,
    audit_available_bytes: int | None = None,
) -> None:
    with diagnostic_phase(diagnostics, "frame_encode"):
        frame = _frame_bytes(transition)
        if audit_available_bytes is not None and (
            len(frame) - 36 > MAX_AUDIT_FRAME_BYTES or len(frame) > audit_available_bytes
        ):
            raise DurabilityError("bounded transition retention frame/total byte limit exceeded")
    try:
        with diagnostic_phase(diagnostics, "file_open"):
            handle = path.open("ab")
        try:
            with diagnostic_phase(diagnostics, "file_write"):
                handle.write(frame)
            with diagnostic_phase(diagnostics, "file_flush"):
                handle.flush()
            with diagnostic_phase(diagnostics, "file_fsync"):
                os.fsync(handle.fileno())
        finally:
            with diagnostic_phase(diagnostics, "file_close"):
                handle.close()
    except OSError as exc:
        raise DurabilityError(f"could not durably append transition: {exc}") from exc


def _repair_torn_tail(path: Path, length: int) -> None:
    try:
        with path.open("r+b") as handle:
            handle.truncate(length)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise DurabilityError(f"could not repair torn transition-log tail: {exc}") from exc


def _read_log(
    path: Path,
    *,
    hello: SessionHello,
    repair_torn_tail: bool,
    audit_retention: AuditRetentionPolicy | None = None,
) -> tuple[tuple[TransitionRecord, ...], bool]:
    try:
        handle = path.open("rb")
    except OSError as exc:
        raise DurabilityError(f"could not open transition log: {exc}") from exc
    records: list[TransitionRecord] = []
    repaired = False
    last_complete_offset = len(TRANSITION_LOG_MAGIC)
    with handle:
        if handle.read(len(TRANSITION_LOG_MAGIC)) != TRANSITION_LOG_MAGIC:
            raise DurabilityError("transition log magic/version mismatch")
        while True:
            header = handle.read(4)
            if not header:
                break
            if len(header) != 4:
                repaired = True
                break
            length = struct.unpack(">I", header)[0]
            if length == 0 or length > MAX_FRAME_BYTES:
                raise DurabilityError(
                    f"invalid transition-log record length {length}; maximum is {MAX_FRAME_BYTES}"
                )
            if audit_retention is not None and (
                length > MAX_AUDIT_FRAME_BYTES or len(records) >= 5000
            ):
                raise DurabilityError("bounded retained record size/count exceeds limits")
            body = handle.read(length)
            if len(body) != length:
                repaired = True
                break
            outer_digest = handle.read(_OUTER_DIGEST_BYTES)
            if len(outer_digest) != _OUTER_DIGEST_BYTES:
                repaired = True
                break
            expected_outer_digest = hashlib.sha256(body).digest()
            if not hmac.compare_digest(outer_digest, expected_outer_digest):
                raise DurabilityError("transition-log outer SHA-256 mismatch")
            try:
                raw = json.loads(body.decode("utf-8"), parse_constant=_json_constant)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DurabilityError(f"transition-log record is invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise DurabilityError("transition-log record root must be an object")
            if canonical_json_bytes(raw) != body:
                raise DurabilityError("transition-log record is not canonical JSON")
            record = TransitionRecord.from_payload(
                raw, observation_dim=hello.observation_dim, action_dim=hello.action_dim,
                component_names=hello.reward_components,
            )
            if audit_retention is not None:
                audit_retention.validate_transition(record, hello)
            records.append(record)
            last_complete_offset = handle.tell()
    if repaired:
        if not repair_torn_tail:
            raise DurabilityError("transition log ends with an incomplete record")
        _repair_torn_tail(path, last_complete_offset)
    return tuple(records), repaired


@dataclass(frozen=True, slots=True)
class TransitionLogManifest:
    kind: LogKind
    hello: SessionHello
    generation: int
    log_filename: str
    base_transition_id: int
    chain_anchor_sha256: str
    checkpointed_through: int

    def __post_init__(self) -> None:
        if self.kind not in {"collector_spool", "learner_journal"}:
            raise DurabilityError("transition log kind is invalid")
        expected_role = "collector" if self.kind == "collector_spool" else "learner"
        if self.hello.role != expected_role:
            raise DurabilityError("transition log kind/hello role mismatch")
        _integer(self.generation, "transition log generation")
        expected_filename = f"transition-log-{self.generation:012d}.bin"
        if (
            self.log_filename != expected_filename
            or _LOG_FILENAME.fullmatch(self.log_filename) is None
        ):
            raise DurabilityError("transition log filename/generation mismatch")
        _integer(self.base_transition_id, "base_transition_id", minimum=1)
        if self.base_transition_id < self.hello.next_transition_id:
            raise DurabilityError("transition log base precedes the lineage starting transition")
        object.__setattr__(
            self,
            "chain_anchor_sha256",
            _sha256(self.chain_anchor_sha256, "transition log chain anchor"),
        )
        _integer(self.checkpointed_through, "checkpointed_through")
        if self.checkpointed_through != self.base_transition_id - 1:
            raise DurabilityError("transition log checkpoint/base watermarks are inconsistent")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": self.kind,
            "hello": self.hello.to_payload(),
            "generation": self.generation,
            "log_filename": self.log_filename,
            "base_transition_id": self.base_transition_id,
            "chain_anchor_sha256": self.chain_anchor_sha256,
            "checkpointed_through": self.checkpointed_through,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> TransitionLogManifest:
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "kind",
                    "hello",
                    "generation",
                    "log_filename",
                    "base_transition_id",
                    "chain_anchor_sha256",
                    "checkpointed_through",
                }
            ),
            "transition log manifest",
        )
        if payload["schema_version"] != 1:
            raise DurabilityError("transition log manifest schema version mismatch")
        raw_kind = payload["kind"]
        if raw_kind not in {"collector_spool", "learner_journal"}:
            raise DurabilityError("transition log kind is invalid")
        raw_hello = payload["hello"]
        if not isinstance(raw_hello, dict):
            raise DurabilityError("transition log hello must be an object")
        filename = payload["log_filename"]
        if not isinstance(filename, str):
            raise DurabilityError("transition log filename must be a string")
        return cls(
            kind=raw_kind,
            hello=SessionHello.from_payload(raw_hello),
            generation=_integer(payload["generation"], "transition log generation"),
            log_filename=filename,
            base_transition_id=_integer(
                payload["base_transition_id"], "base_transition_id", minimum=1
            ),
            chain_anchor_sha256=_sha256(
                payload["chain_anchor_sha256"], "transition log chain anchor"
            ),
            checkpointed_through=_integer(payload["checkpointed_through"], "checkpointed_through"),
        )


class _DurableTransitionLog:
    KIND: ClassVar[LogKind]
    ROLE: ClassVar[Literal["collector", "learner"]]

    def __init__(
        self,
        *,
        root: Path,
        manifest: TransitionLogManifest,
        ledger: OrderedTransitionLedger,
        records: tuple[TransitionRecord, ...],
        recovered_torn_tail: bool,
        audit_retention: AuditRetentionPolicy | None = None,
    ) -> None:
        self.root = root
        self.manifest_path = root / TRANSITION_LOG_MANIFEST
        self.manifest = manifest
        self._ledger = ledger
        self._records = list(records)
        self.recovered_torn_tail = recovered_torn_tail
        self._lock = threading.RLock()
        self._last_ack_diagnostics: dict[str, Any] | None = None
        self._batch_io_failed = False
        self.audit_retention = audit_retention
        try:
            _, self.audit_retention_metadata_sha256 = load_audit_retention_metadata(
                root, policy=audit_retention, hello=manifest.hello,
            )
        except BoundedTransitionAuditError as exc:
            raise DurabilityError(str(exc)) from exc
        self._audit_retired_bytes = 0
        if audit_retention is not None:
            sizes = _audit_inventory_bytes(root, manifest.generation, policy=audit_retention)
            self._audit_retired_bytes = sum(sizes.values()) - sizes[manifest.log_filename]

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        hello: SessionHello,
        chain_anchor_sha256: str,
        audit_retention: AuditRetentionPolicy | None = None,
    ) -> Self:
        if hello.role != cls.ROLE:
            raise DurabilityError(f"{cls.KIND} requires a {cls.ROLE} session hello")
        metadata = None
        if audit_retention is not None:
            try:
                metadata = audit_retention_metadata(audit_retention, hello, chain_anchor_sha256)
            except BoundedTransitionAuditError as exc:
                raise DurabilityError(str(exc)) from exc
        target = Path(root)
        target.mkdir(parents=True, exist_ok=True)
        if any(target.iterdir()):
            raise DurabilityError("durable transition-log directory must start empty")
        generation = 0
        log_filename = f"transition-log-{generation:012d}.bin"
        manifest = TransitionLogManifest(
            kind=cls.KIND,
            hello=hello,
            generation=generation,
            log_filename=log_filename,
            base_transition_id=hello.next_transition_id,
            chain_anchor_sha256=chain_anchor_sha256,
            checkpointed_through=hello.next_transition_id - 1,
        )
        _atomic_write_log(target / log_filename, ())
        atomic_json(target / TRANSITION_LOG_MANIFEST, manifest.to_payload())
        if metadata is not None:
            assert audit_retention is not None
            atomic_json(target / audit_retention_metadata_filename(audit_retention), metadata)
        _fsync_directory(target)
        ledger = OrderedTransitionLedger(
            next_transition_id=manifest.base_transition_id,
            chain_anchor_sha256=manifest.chain_anchor_sha256,
            checkpointed_through=manifest.checkpointed_through,
        )
        return cls(
            root=target,
            manifest=manifest,
            ledger=ledger,
            records=(),
            recovered_torn_tail=False,
            audit_retention=audit_retention,
        )

    @classmethod
    def open(
        cls, root: str | Path, *, repair_torn_tail: bool = True,
        audit_retention: AuditRetentionPolicy | None = None,
    ) -> Self:
        target = Path(root)
        raw_manifest = _read_json_object(
            target / TRANSITION_LOG_MANIFEST, "transition log manifest"
        )
        manifest = TransitionLogManifest.from_payload(raw_manifest)
        if manifest.kind != cls.KIND:
            raise DurabilityError(f"expected {cls.KIND} manifest, observed {manifest.kind}")
        # Admit the explicit immutable policy before any existing torn-tail repair.
        try:
            load_audit_retention_metadata(target, policy=audit_retention, hello=manifest.hello)
        except BoundedTransitionAuditError as exc:
            raise DurabilityError(str(exc)) from exc
        if audit_retention is not None:
            _audit_inventory_bytes(target, manifest.generation, policy=audit_retention)
        if audit_retention is None:
            records, repaired = _read_log(
                target / manifest.log_filename, hello=manifest.hello,
                repair_torn_tail=repair_torn_tail,
            )
        else:
            records, repaired = _read_log(
                target / manifest.log_filename, hello=manifest.hello,
                repair_torn_tail=repair_torn_tail, audit_retention=audit_retention,
            )
        ledger = OrderedTransitionLedger(
            next_transition_id=manifest.base_transition_id,
            chain_anchor_sha256=manifest.chain_anchor_sha256,
            checkpointed_through=manifest.checkpointed_through,
        )
        for record in records:
            if audit_retention is not None:
                audit_retention.validate_transition(record, manifest.hello)
            ledger.accept(record)
        return cls(
            root=target,
            manifest=manifest,
            ledger=ledger,
            records=records,
            recovered_torn_tail=repaired,
            audit_retention=audit_retention,
        )

    @property
    def log_path(self) -> Path:
        return self.root / self.manifest.log_filename

    @property
    def accepted_through(self) -> int:
        return self._ledger.accepted_through

    @property
    def checkpointed_through(self) -> int:
        return self._ledger.checkpointed_through

    @property
    def next_transition_id(self) -> int:
        return self._ledger.next_transition_id

    @property
    def chain_sha256(self) -> str:
        return self._ledger.previous_transition_sha256

    @property
    def pending_count(self) -> int:
        return self._ledger.uncheckpointed_count

    def pending_records(self) -> tuple[TransitionRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def current_hello(self) -> SessionHello:
        return replace(self.manifest.hello, next_transition_id=self.next_transition_id)

    def _record_by_id(self, transition_id: int) -> TransitionRecord | None:
        for record in self._records:
            if record.transition_id == transition_id:
                return record
        return None

    def append(
        self, transition: TransitionRecord, *, diagnostics: dict[str, Any] | None = None,
    ) -> TransitionAck:
        """Fsync a new record before returning its accepted ACK."""

        _begin_diagnostics(diagnostics, operation="append", transition_id=transition.transition_id)
        try:
            with diagnostic_phase(diagnostics, "lock_wait"):
                self._lock.acquire()
            try:
                if self._batch_io_failed:
                    raise DurabilityError("uncertain batch I/O tail forbids further appends")
                if self.audit_retention is not None:
                    try:
                        self.audit_retention.validate_transition(transition, self.manifest.hello)
                    except BoundedTransitionAuditError as exc:
                        raise DurabilityError(str(exc)) from exc
                if diagnostics is not None and self._last_ack_diagnostics is not None:
                    diagnostics["recent_ack"] = copy.deepcopy(self._last_ack_diagnostics)
                if transition.transition_id < self.next_transition_id:
                    with diagnostic_phase(diagnostics, "ledger_accept"):
                        ack = self._ledger.accept(transition)
                    if diagnostics is not None:
                        diagnostics.update({"duplicate": True, "completed": True})
                    return ack
                with diagnostic_phase(diagnostics, "order_validation"):
                    if transition.transition_id > self.next_transition_id:
                        raise DurabilityError(
                            f"transition gap: expected {self.next_transition_id}, "
                            f"observed {transition.transition_id}"
                        )
                    if not hmac.compare_digest(
                        transition.previous_transition_sha256, self.chain_sha256,
                    ):
                        raise DurabilityError("transition predecessor SHA-256 mismatch")
                # _frame_bytes authenticates before any write. The ledger authenticates
                # again after fsync, including mutable reward components; do not remove it.
                if self.audit_retention is not None:
                    if (type(self.audit_retention) in {
                        GeometryPreviewLearningTransitionAuditPolicy,
                        ReferencePenaltyLearningTransitionAuditPolicy,
                        TargetTruncationLearningTransitionAuditPolicy,
                        TargetEntropyLearningTransitionAuditPolicy,
                        TargetTruncationMidpointTransitionAuditPolicy,
                        PersistenceValidationTransitionAuditPolicy,
                        PersistenceLearningValidationTransitionAuditPolicy,
                        GroupedPersistenceLearningValidationTransitionAuditPolicy,
                        GroupedFullContinuationTransitionAuditPolicy,
                        GroupedSuccessorLongDoseTransitionAuditPolicy,
                        SoftReturnPairTransitionAuditPolicy,
                        FixedSourceTemperatureTransitionAuditPolicy,
                        FullStateFixedSourceTemperatureTransitionAuditPolicy,
                        CriticLRTransitionAuditPolicy,
                        CrossQTransitionAuditPolicy,
                    }
                            and len(self._records) >= 5000):
                        window = (str(self.audit_retention.max_new_transitions)
                                  if type(self.audit_retention) in {
                                      SoftReturnPairTransitionAuditPolicy,
                                      FixedSourceTemperatureTransitionAuditPolicy,
                                      FullStateFixedSourceTemperatureTransitionAuditPolicy,
                                      CriticLRTransitionAuditPolicy,
                                      CrossQTransitionAuditPolicy,
                                  } else
                                  "250k" if type(self.audit_retention)
                                  is GroupedSuccessorLongDoseTransitionAuditPolicy else
                                  "5k" if type(self.audit_retention)
                                  is PersistenceValidationTransitionAuditPolicy else
                                  "10k" if type(self.audit_retention)
                                  is TargetTruncationMidpointTransitionAuditPolicy else "25k")
                        raise DurabilityError(
                            f"{window} retained generation reached5000-record bound"
                        )
                    _append_record(
                        self.log_path, transition, diagnostics=diagnostics,
                        audit_available_bytes=(_audit_limits(self.audit_retention)[0]
                                               - self._audit_retired_bytes
                                               - self.log_path.stat().st_size),
                    )
                elif diagnostics is None:
                    _append_record(self.log_path, transition)
                else:
                    _append_record(self.log_path, transition, diagnostics=diagnostics)
                with diagnostic_phase(diagnostics, "ledger_accept"):
                    ack = self._ledger.accept(transition)
                    self._records.append(transition)
                if diagnostics is not None:
                    diagnostics.update({"duplicate": False, "completed": True})
                return ack
            finally:
                self._lock.release()
        finally:
            _finish_diagnostics(diagnostics)

    def append_batch(
        self, transitions: Sequence[TransitionRecord], *,
        diagnostics: dict[str, Any] | None = None,
    ) -> tuple[TransitionAck, ...]:
        """Collector-only bounded group: unchanged frames, one fsync, no partial ACKs.

        The caller commits grouped RNG custody FIRST. This barrier makes the whole
        validated prefix sendable. Failed I/O leaves an uncertain diagnostic tail;
        neither append nor compaction may proceed on this live log afterward.
        """
        if type(self) is not DurableCollectorSpool or not isinstance(transitions, Sequence):
            raise DurabilityError("batch append requires a collector spool and1..8 new records")
        prefix = tuple(islice(transitions, 9))
        if not 1 <= len(prefix) <= 8 or len(transitions) != len(prefix):
            raise DurabilityError("batch append requires a collector spool and1..8 new records")
        _begin_diagnostics(diagnostics, operation="append_batch",
                           transition_id=prefix[0].transition_id)
        try:
            with self._lock:
                if self._batch_io_failed:
                    raise DurabilityError("uncertain batch I/O tail forbids further appends")
                # Detach mutable nested values before prevalidation and file I/O.
                records = tuple(TransitionRecord.from_payload(
                    copy.deepcopy(row.to_payload()),
                    observation_dim=self.manifest.hello.observation_dim,
                    action_dim=self.manifest.hello.action_dim,
                    component_names=self.manifest.hello.reward_components,
                ) for row in prefix)
                staged = copy.deepcopy(self._ledger)
                acknowledgements: list[TransitionAck] = []
                frames: list[bytes] = []
                for record in records:
                    if record.transition_id != staged.next_transition_id:
                        raise DurabilityError("batch requires only new consecutive transitions")
                    if self.audit_retention is not None:
                        try:
                            self.audit_retention.validate_transition(record, self.manifest.hello)
                        except BoundedTransitionAuditError as exc:
                            raise DurabilityError(str(exc)) from exc
                    frame = _frame_bytes(record)
                    if (self.audit_retention is not None
                            and len(frame) - 36 > MAX_AUDIT_FRAME_BYTES):
                        raise DurabilityError("batch retained frame exceeds64KiB bound")
                    frames.append(frame)
                    acknowledgements.append(staged.accept(record))
                encoded = b"".join(frames)
                if len(encoded) > 1024 * 1024:
                    raise DurabilityError("batch WAL bytes exceed1MiB bound")
                if self.audit_retention is not None:
                    if len(self._records) + len(records) > 5000:
                        raise DurabilityError(
                            "retained batch crosses5000-record generation boundary"
                        )
                    if (self._audit_retired_bytes + self.log_path.stat().st_size + len(encoded)
                            > _audit_limits(self.audit_retention)[0]):
                        raise DurabilityError("retained batch exceeds total audit byte bound")
                try:
                    with (diagnostic_phase(diagnostics, "wal_batch_write_fsync"),
                          self.log_path.open("ab") as stream):
                        written = stream.write(encoded)
                        if written != len(encoded):
                            raise OSError("short batch WAL write")
                        stream.flush()
                        os.fsync(stream.fileno())
                except BaseException:
                    self._batch_io_failed = True
                    raise
                # No observable ACK, cache or ledger advance before the complete barrier.
                self._ledger = staged
                self._records.extend(records)
                if diagnostics is not None:
                    diagnostics.update(completed=True, batch_count=len(records),
                                       encoded_bytes=len(encoded), fsync_barriers=1)
                return tuple(acknowledgements)
        finally:
            _finish_diagnostics(diagnostics)

    def _advance_checkpoint(
        self, transition_id: int, *, diagnostics: dict[str, Any] | None = None,
    ) -> bool:
        """Atomically compact through a full learner-checkpoint watermark."""

        with self._lock:
            if self._batch_io_failed:
                raise DurabilityError("uncertain batch I/O tail forbids checkpoint compaction")
            through = _integer(transition_id, "checkpoint transition")
            if through < self.checkpointed_through:
                raise DurabilityError("checkpoint watermark cannot regress")
            if through == self.checkpointed_through:
                return False
            if through > self.accepted_through:
                raise DurabilityError("checkpoint watermark exceeds durable transitions")
            checkpoint_record = self._record_by_id(through)
            if checkpoint_record is None:
                raise DurabilityError("checkpoint transition is outside the retained journal")
            retained = tuple(record for record in self._records if record.transition_id > through)
            generation = self.manifest.generation + 1
            log_filename = f"transition-log-{generation:012d}.bin"
            new_manifest = TransitionLogManifest(
                kind=self.KIND,
                hello=self.manifest.hello,
                generation=generation,
                log_filename=log_filename,
                base_transition_id=through + 1,
                chain_anchor_sha256=checkpoint_record.content_sha256,
                checkpointed_through=through,
            )
            new_log_path = self.root / log_filename
            if self.audit_retention is not None:
                max_bytes, max_generations = _audit_limits(self.audit_retention)
                if generation >= max_generations:
                    raise DurabilityError("bounded retention generation limit exceeded")
                if new_log_path.is_symlink():
                    raise DurabilityError("bounded retention generation is aliased")
                estimated_bytes = len(TRANSITION_LOG_MAGIC) + sum(
                    len(_frame_bytes(record)) for record in retained
                )
                sizes = _audit_inventory_bytes(
                    self.root, self.manifest.generation, policy=self.audit_retention,
                )
                total = sum(size for name, size in sizes.items() if name != log_filename)
                if total + estimated_bytes > max_bytes:
                    raise DurabilityError("bounded retention total byte limit exceeded")
            with diagnostic_phase(diagnostics, "generation_log"):
                _atomic_write_log(new_log_path, retained, diagnostics=diagnostics)
            with diagnostic_phase(diagnostics, "manifest_publish"):
                atomic_json(self.manifest_path, new_manifest.to_payload())
                _fsync_directory(self.root)

            with diagnostic_phase(diagnostics, "retained_ledger"):
                new_ledger = OrderedTransitionLedger(
                    next_transition_id=new_manifest.base_transition_id,
                    chain_anchor_sha256=new_manifest.chain_anchor_sha256,
                    checkpointed_through=new_manifest.checkpointed_through,
                )
                for record in retained:
                    new_ledger.accept(record)
                old_log_path = self.log_path
                if self.audit_retention is not None:
                    # Includes any overwritten unpublished generation only once after commit.
                    self._audit_retired_bytes = sum(
                        (self.root / f"transition-log-{index:012d}.bin").stat().st_size
                        for index in range(generation)
                    )
                self.manifest = new_manifest
                self._ledger = new_ledger
                self._records = list(retained)
            if old_log_path != new_log_path and self.audit_retention is None:
                with suppress(OSError), diagnostic_phase(diagnostics, "old_generation_delete"):
                    old_log_path.unlink(missing_ok=True)
                    _fsync_directory(self.root)
            return True


class DurableCollectorSpool(_DurableTransitionLog):
    """Windows-owned durable resend queue; prune only on ``checkpointed_through``."""

    KIND = "collector_spool"
    ROLE = "collector"

    def acknowledge(self, ack: TransitionAck) -> bool:
        """Validate a learner ACK and compact only its full-checkpoint watermark."""

        diagnostics: dict[str, Any] = {}
        _begin_diagnostics(diagnostics, operation="acknowledge", transition_id=ack.transition_id)
        diagnostics["checkpointed_through"] = ack.checkpointed_through
        try:
            with diagnostic_phase(diagnostics, "lock_wait"):
                self._lock.acquire()
            try:
                with diagnostic_phase(diagnostics, "ack_validation"):
                    if ack.accepted_through > self.accepted_through:
                        raise DurabilityError(
                            "learner ACK accepts transitions not present in spool"
                        )
                    if ack.checkpointed_through < self.checkpointed_through:
                        raise DurabilityError("learner checkpoint ACK watermark regressed")
                    if ack.transition_id < self.checkpointed_through:
                        raise DurabilityError(
                            "learner ACK is older than the retained verification window"
                        )
                    if ack.transition_id == self.checkpointed_through:
                        expected_digest = self.manifest.chain_anchor_sha256
                    else:
                        record = self._record_by_id(ack.transition_id)
                        if record is None:
                            raise DurabilityError("learner ACK transition is not present in spool")
                        expected_digest = record.content_sha256
                    if not hmac.compare_digest(expected_digest, ack.content_sha256):
                        raise DurabilityError("learner ACK transition SHA-256 mismatch")
                    if ack.checkpointed_through > self.accepted_through:
                        raise DurabilityError("learner checkpoint ACK exceeds durable spool")
                changed = False
                if ack.checkpointed_through != self.checkpointed_through:
                    changed = self._advance_checkpoint(
                        ack.checkpointed_through, diagnostics=diagnostics,
                    )
                diagnostics.update({"compacted": changed, "completed": True})
                return changed
            finally:
                self._lock.release()
        finally:
            _finish_diagnostics(diagnostics)
            self._last_ack_diagnostics = diagnostics


class DurableLearnerJournal(_DurableTransitionLog):
    """Learner-owned write-ahead log for replay insertion and update recovery."""

    KIND = "learner_journal"
    ROLE = "learner"

    def commit_checkpoint(self, checkpoint: LearnerCheckpointWatermark) -> bool:
        """Compact only after a validated strict-v2 checkpoint watermark is durable."""

        if not isinstance(checkpoint, LearnerCheckpointWatermark):
            raise DurabilityError("learner journal requires checkpoint watermark metadata")
        if (
            checkpoint.continuation_identity_sha256
            != self.manifest.hello.continuation_identity_sha256
        ):
            raise DurabilityError("learner checkpoint continuation identity mismatch")
        if checkpoint.checkpointed_transition_id == self.checkpointed_through:
            expected_digest = self.manifest.chain_anchor_sha256
        else:
            record = self._record_by_id(checkpoint.checkpointed_transition_id)
            if record is None:
                raise DurabilityError("learner checkpoint transition is absent from journal")
            expected_digest = record.content_sha256
        if not hmac.compare_digest(expected_digest, checkpoint.checkpointed_transition_sha256):
            raise DurabilityError("learner checkpoint transition SHA-256 mismatch")
        return self._advance_checkpoint(checkpoint.checkpointed_transition_id)

    def records_after(
        self,
        *,
        checkpointed_transition_id: int,
        checkpointed_transition_sha256: str,
        continuation_identity_sha256: str,
    ) -> tuple[TransitionRecord, ...]:
        with self._lock:
            transition_id = _integer(checkpointed_transition_id, "recovery checkpoint transition")
            digest = _sha256(checkpointed_transition_sha256, "recovery checkpoint transition")
            identity = _sha256(continuation_identity_sha256, "recovery continuation identity")
            if identity != self.manifest.hello.continuation_identity_sha256:
                raise DurabilityError("recovery continuation identity mismatch")
            if transition_id < self.checkpointed_through:
                raise DurabilityError("journal was compacted beyond the recovery checkpoint")
            if transition_id == self.checkpointed_through:
                expected_digest = self.manifest.chain_anchor_sha256
            else:
                record = self._record_by_id(transition_id)
                if record is None:
                    raise DurabilityError("recovery checkpoint transition is absent from journal")
                expected_digest = record.content_sha256
            if not hmac.compare_digest(expected_digest, digest):
                raise DurabilityError("recovery checkpoint transition SHA-256 mismatch")
            return tuple(record for record in self._records if record.transition_id > transition_id)


@dataclass(frozen=True, slots=True)
class LearnerCheckpointWatermark:
    continuation_identity_sha256: str
    checkpoint_filename: str
    checkpoint_sha256: str
    checkpoint_bytes: int
    checkpointed_transition_id: int
    checkpointed_transition_sha256: str
    environment_steps: int
    training_updates: int
    actor_revision: int
    created_unix_ns: int
    checkpoint_schema_version: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "continuation_identity_sha256",
            _sha256(self.continuation_identity_sha256, "checkpoint continuation identity"),
        )
        if (
            _SAFE_CHECKPOINT_FILENAME.fullmatch(self.checkpoint_filename) is None
            or Path(self.checkpoint_filename).name != self.checkpoint_filename
        ):
            raise DurabilityError("checkpoint filename must be a safe basename")
        object.__setattr__(
            self,
            "checkpoint_sha256",
            _sha256(self.checkpoint_sha256, "learner checkpoint file"),
        )
        _integer(self.checkpoint_bytes, "checkpoint_bytes", minimum=1)
        _integer(self.checkpointed_transition_id, "checkpointed_transition_id")
        object.__setattr__(
            self,
            "checkpointed_transition_sha256",
            _sha256(self.checkpointed_transition_sha256, "checkpointed transition"),
        )
        _integer(self.environment_steps, "environment_steps")
        if self.environment_steps < self.checkpointed_transition_id:
            raise DurabilityError("checkpoint environment steps precede transition watermark")
        _integer(self.training_updates, "training_updates")
        _integer(self.actor_revision, "actor_revision")
        _integer(self.created_unix_ns, "created_unix_ns", minimum=1)
        if self.checkpoint_schema_version != 2:
            raise DurabilityError("learner core checkpoint must use strict schema v2")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "continuation_identity_sha256": self.continuation_identity_sha256,
            "checkpoint_filename": self.checkpoint_filename,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_bytes": self.checkpoint_bytes,
            "checkpointed_transition_id": self.checkpointed_transition_id,
            "checkpointed_transition_sha256": self.checkpointed_transition_sha256,
            "environment_steps": self.environment_steps,
            "training_updates": self.training_updates,
            "actor_revision": self.actor_revision,
            "created_unix_ns": self.created_unix_ns,
            "checkpoint_schema_version": self.checkpoint_schema_version,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> LearnerCheckpointWatermark:
        _exact_keys(
            payload,
            frozenset(
                {
                    "schema_version",
                    "continuation_identity_sha256",
                    "checkpoint_filename",
                    "checkpoint_sha256",
                    "checkpoint_bytes",
                    "checkpointed_transition_id",
                    "checkpointed_transition_sha256",
                    "environment_steps",
                    "training_updates",
                    "actor_revision",
                    "created_unix_ns",
                    "checkpoint_schema_version",
                }
            ),
            "learner checkpoint watermark",
        )
        if payload["schema_version"] != 1:
            raise DurabilityError("learner checkpoint watermark schema mismatch")
        filename = payload["checkpoint_filename"]
        if not isinstance(filename, str):
            raise DurabilityError("checkpoint filename must be a string")
        return cls(
            continuation_identity_sha256=_sha256(
                payload["continuation_identity_sha256"],
                "checkpoint continuation identity",
            ),
            checkpoint_filename=filename,
            checkpoint_sha256=_sha256(payload["checkpoint_sha256"], "learner checkpoint file"),
            checkpoint_bytes=_integer(payload["checkpoint_bytes"], "checkpoint_bytes", minimum=1),
            checkpointed_transition_id=_integer(
                payload["checkpointed_transition_id"], "checkpointed_transition_id"
            ),
            checkpointed_transition_sha256=_sha256(
                payload["checkpointed_transition_sha256"], "checkpointed transition"
            ),
            environment_steps=_integer(payload["environment_steps"], "environment_steps"),
            training_updates=_integer(payload["training_updates"], "training_updates"),
            actor_revision=_integer(payload["actor_revision"], "actor_revision"),
            created_unix_ns=_integer(payload["created_unix_ns"], "created_unix_ns", minimum=1),
            checkpoint_schema_version=_integer(
                payload["checkpoint_schema_version"],
                "checkpoint_schema_version",
                minimum=1,
            ),
        )


def _file_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                total += len(chunk)
                digest.update(chunk)
    except OSError as exc:
        raise DurabilityError(f"could not hash learner checkpoint: {exc}") from exc
    if total <= 0:
        raise DurabilityError("learner checkpoint file is empty")
    return digest.hexdigest(), total


class LearnerCheckpointWatermarkStore:
    """Atomically point recovery at one immutable, already-fsynced strict-v2 checkpoint."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.manifest_path = self.root / LEARNER_CHECKPOINT_MANIFEST

    def publish(
        self,
        checkpoint_path: str | Path,
        *,
        continuation_identity_sha256: str,
        checkpointed_transition_id: int,
        checkpointed_transition_sha256: str,
        environment_steps: int,
        training_updates: int,
        actor_revision: int,
    ) -> LearnerCheckpointWatermark:
        self.root.mkdir(parents=True, exist_ok=True)
        source = Path(checkpoint_path).resolve()
        if source.parent != self.root.resolve():
            raise DurabilityError("learner checkpoint must be directly inside watermark root")
        if _SAFE_CHECKPOINT_FILENAME.fullmatch(source.name) is None:
            raise DurabilityError("checkpoint filename must be a safe basename")
        if not source.is_file():
            raise DurabilityError("learner checkpoint file does not exist")
        try:
            # Match the existing checkpoint module's Windows-safe durability check.
            with source.open("r+b") as handle:
                os.fsync(handle.fileno())
        except OSError as exc:
            raise DurabilityError(f"could not fsync learner checkpoint: {exc}") from exc
        checkpoint_sha256, checkpoint_bytes = _file_sha256(source)
        candidate = LearnerCheckpointWatermark(
            continuation_identity_sha256=continuation_identity_sha256,
            checkpoint_filename=source.name,
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_bytes=checkpoint_bytes,
            checkpointed_transition_id=checkpointed_transition_id,
            checkpointed_transition_sha256=checkpointed_transition_sha256,
            environment_steps=environment_steps,
            training_updates=training_updates,
            actor_revision=actor_revision,
            created_unix_ns=time.time_ns(),
        )
        if self.manifest_path.exists():
            current, _ = self.read_latest(
                expected_identity_sha256=candidate.continuation_identity_sha256
            )
            same_checkpoint = (
                current.checkpoint_filename == candidate.checkpoint_filename
                and current.checkpoint_sha256 == candidate.checkpoint_sha256
                and current.checkpointed_transition_id == candidate.checkpointed_transition_id
                and current.checkpointed_transition_sha256
                == candidate.checkpointed_transition_sha256
                and current.environment_steps == candidate.environment_steps
                and current.training_updates == candidate.training_updates
                and current.actor_revision == candidate.actor_revision
            )
            if same_checkpoint:
                return current
            if candidate.checkpoint_filename == current.checkpoint_filename:
                raise DurabilityError("published checkpoint filename must be immutable")
            if (
                candidate.checkpointed_transition_id < current.checkpointed_transition_id
                or candidate.training_updates < current.training_updates
            ):
                raise DurabilityError("learner checkpoint watermark regressed")
            if candidate.environment_steps < current.environment_steps:
                raise DurabilityError("learner checkpoint environment steps regressed")
            if candidate.actor_revision < current.actor_revision:
                raise DurabilityError("learner checkpoint actor revision regressed")
            if (
                candidate.checkpointed_transition_id == current.checkpointed_transition_id
                and candidate.training_updates == current.training_updates
                and candidate.environment_steps == current.environment_steps
                and candidate.actor_revision == current.actor_revision
            ):
                raise DurabilityError("learner checkpoint watermark did not advance")
        atomic_json(self.manifest_path, candidate.to_payload())
        _fsync_directory(self.root)
        return candidate

    def read_latest(
        self, *, expected_identity_sha256: str
    ) -> tuple[LearnerCheckpointWatermark, Path]:
        raw = _read_json_object(self.manifest_path, "learner checkpoint watermark manifest")
        metadata = LearnerCheckpointWatermark.from_payload(raw)
        expected_identity = _sha256(
            expected_identity_sha256, "expected checkpoint continuation identity"
        )
        if metadata.continuation_identity_sha256 != expected_identity:
            raise DurabilityError("learner checkpoint continuation identity mismatch")
        checkpoint_path = self.root / metadata.checkpoint_filename
        checkpoint_sha256, checkpoint_bytes = _file_sha256(checkpoint_path)
        if checkpoint_bytes != metadata.checkpoint_bytes:
            raise DurabilityError("learner checkpoint byte length mismatch")
        if not hmac.compare_digest(checkpoint_sha256, metadata.checkpoint_sha256):
            raise DurabilityError("learner checkpoint SHA-256 mismatch")
        return metadata, checkpoint_path


@dataclass(frozen=True, slots=True)
class LearnerRecoveryPlan:
    checkpoint: LearnerCheckpointWatermark
    checkpoint_path: Path
    post_checkpoint_transitions: tuple[TransitionRecord, ...]
    journal_accepted_through: int
    journal_chain_sha256: str


def build_learner_recovery_plan(
    journal: DurableLearnerJournal,
    checkpoint_store: LearnerCheckpointWatermarkStore,
    *,
    expected_identity_sha256: str,
) -> LearnerRecoveryPlan:
    """Validate the exact checkpoint/journal join and return ordered records to replay.

    This function never deserializes the PyTorch checkpoint. The future learner process must
    first pass it through the existing strict v2 loader, cross-check its environment/update
    counters with ``checkpoint``, then replay these records and the configured update schedule.
    """

    checkpoint, checkpoint_path = checkpoint_store.read_latest(
        expected_identity_sha256=expected_identity_sha256
    )
    records = journal.records_after(
        checkpointed_transition_id=checkpoint.checkpointed_transition_id,
        checkpointed_transition_sha256=checkpoint.checkpointed_transition_sha256,
        continuation_identity_sha256=checkpoint.continuation_identity_sha256,
    )
    return LearnerRecoveryPlan(
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        post_checkpoint_transitions=records,
        journal_accepted_through=journal.accepted_through,
        journal_chain_sha256=journal.chain_sha256,
    )
