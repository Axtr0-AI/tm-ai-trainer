"""Independent linear verifier for physical-v2, logical-v1 RNG custody.

Only read-only verification is offered. Both immutable final records are needed
for clean custody; neither authorizes crash-tail recovery or physical execution.
The producer is deliberately not imported: its finalize method uses the private
candidate verifier before publishing either member of the final pair.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tmrl_speedrun import reserved_rng_audit as historical_audit
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.distributed_learner import DistributedResumeState
from tmrl_speedrun.rng_reservations import RNGReservationBlock

STORAGE_KIND = "tmrl_reserved_rng_grouped_storage_v2"
GROUP_KIND = "tmrl_reserved_rng_commit_group_v2"
PHYSICAL_FINAL_KIND = "tmrl_reserved_rng_grouped_clean_final_v2"
STORAGE_FILENAME = "storage-v2.json"
PHYSICAL_FINAL_FILENAME = "grouped-clean-final-v2.json"
HASH_DOMAIN = b"tmrl.reserved-rng.grouped.v2\0"
MAX_SAMPLES = 128
MAX_BINDINGS = 8
MAX_GROUP_BYTES = 1024 * 1024
AUDIT_KIND = "tmrl_grouped_rng_final_custody_audit_v2"
_ZERO = "0" * 64
_STORAGE_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "max_samples_per_group",
    "max_bindings_per_group",
    "max_group_bytes",
}
_GROUP_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "group_index",
    "previous_group_sha256",
    "samples",
    "links",
}
_PHYSICAL_FINAL_FIELDS = {
    "session_sha256",
    "identity_sha256",
    "group_count",
    "last_group_sha256",
    "logical_final_sha256",
    "bytes_before_final",
}


class GroupedRNGAuditError(logical.ReservedRNGStoreError):
    """Grouped custody is unproven; retain evidence and never authorize resume."""


def _same(actual: Any, expected: Any, label: str) -> None:
    try:
        historical_audit._same(actual, expected, label)
    except historical_audit.ReservedRNGAuditError as exc:
        raise GroupedRNGAuditError(str(exc)) from exc


def _physical(encoded: bytes, kind: str, fields: set[str]) -> dict[str, Any]:
    payload = json.loads(encoded)
    if not isinstance(payload, dict) or set(payload) != fields | {
        "schema_version",
        "kind",
        "record_sha256",
    }:
        raise GroupedRNGAuditError("physical-v2 record fields mismatch")
    _same(payload["schema_version"], 2, "physical storage schema")
    _same(payload["kind"], kind, "physical record kind")
    digest = logical._digest(payload["record_sha256"], "physical record hash")
    content = {key: value for key, value in payload.items() if key != "record_sha256"}
    _same(
        hashlib.sha256(HASH_DOMAIN + canonical_json_bytes(content)).hexdigest(),
        digest,
        "physical record hash",
    )
    _same(canonical_json_bytes(payload), encoded, "physical canonical bytes")
    return dict(payload)


def _inventory(root: Path, finalized: bool) -> tuple[int, int, int]:
    logical._regular(root, directory=True)
    names = {"session.json", STORAGE_FILENAME, "blocks", "groups"}
    if finalized:
        names |= {logical.RESERVED_RNG_FINAL_FILENAME, PHYSICAL_FINAL_FILENAME}
    # Root has a fixed maximum of six entries; child inventories are streamed.
    if {entry.name for entry in root.iterdir()} != names:
        raise GroupedRNGAuditError("grouped inventory is missing, unknown or torn")
    size = sum(logical._regular(root / name).st_size for name in names - {"blocks", "groups"})
    counts: dict[str, int] = {}
    for folder in ("blocks", "groups"):
        logical._regular(root / folder, directory=True)
        count = 0
        with os.scandir(root / folder) as entries:
            for entry in entries:
                pattern = r"[0-9a-f]{64}\.json" if folder == "blocks" else r"[0-9]{20}\.json"
                if re.fullmatch(pattern, entry.name) is None:
                    raise GroupedRNGAuditError("unknown/temporary grouped artifact")
                size += logical._regular(root / folder / entry.name).st_size
                count += 1
        counts[folder] = count
    return size, counts["blocks"], counts["groups"]


@dataclass(frozen=True, slots=True)
class _Context:
    root: Path
    identity: str
    header: dict[str, Any]
    storage: dict[str, Any]
    final: dict[str, Any]
    physical_final: dict[str, Any]
    final_encoded: bytes
    physical_final_encoded: bytes
    total_bytes: int
    block_count: int
    group_count: int
    finalized: bool


def _context(
    root: Path,
    identity: str,
    candidate: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> _Context:
    size, blocks, groups = _inventory(root, candidate is None)
    header = logical._decode_record(
        logical._read(root / "session.json"),
        logical.RESERVED_RNG_SESSION_KIND,
        logical._HEADER_FIELDS,
    )
    _same(header["identity_sha256"], identity, "grouped session identity")
    if (
        not isinstance(header["session_id"], str)
        or re.fullmatch(
            r"[0-9a-f]{32}",
            header["session_id"],
        )
        is None
        or not isinstance(header["provenance"], dict)
    ):
        raise GroupedRNGAuditError("invalid session identifier/provenance")
    logical._decode_state(header["initial_state_b64"])
    for key in ("initial_sample_counter", "initial_transition_id"):
        logical._integer(header[key], key)
    logical._digest(header["initial_transition_sha256"], "initial transition")
    storage = _physical(logical._read(root / STORAGE_FILENAME), STORAGE_KIND, _STORAGE_FIELDS)
    for key, value in {
        "session_sha256": header["record_sha256"],
        "identity_sha256": identity,
        "max_samples_per_group": MAX_SAMPLES,
        "max_bindings_per_group": MAX_BINDINGS,
        "max_group_bytes": MAX_GROUP_BYTES,
    }.items():
        _same(storage[key], value, "storage " + key)
    final_bytes = (
        logical._read(root / logical.RESERVED_RNG_FINAL_FILENAME)
        if candidate is None
        else canonical_json_bytes(candidate[0])
    )
    physical_bytes = (
        logical._read(root / PHYSICAL_FINAL_FILENAME)
        if candidate is None
        else canonical_json_bytes(candidate[1])
    )
    if not 0 < len(final_bytes) <= logical._MAX_RECORD_BYTES or not (
        0 < len(physical_bytes) <= logical._MAX_RECORD_BYTES
    ):
        raise GroupedRNGAuditError("paired final record size exceeds bound")
    final = logical._decode_record(
        final_bytes, logical.RESERVED_RNG_FINAL_KIND, logical._FINAL_FIELDS
    )
    physical_final = _physical(physical_bytes, PHYSICAL_FINAL_KIND, _PHYSICAL_FINAL_FIELDS)
    before = size - (len(final_bytes) + len(physical_bytes) if candidate is None else 0)
    total = before + len(final_bytes) + len(physical_bytes)
    budget = logical._integer(header["max_bytes"], "max_bytes", 1)
    if total > budget:
        raise GroupedRNGAuditError("grouped session exceeds paired-final disk budget")
    for key, value in {
        "session_sha256": header["record_sha256"],
        "identity_sha256": identity,
        "completion_semantics": logical._COMPLETION,
        "bytes_before_final": before,
    }.items():
        _same(final[key], value, "logical final " + key)
    for key, value in {
        "session_sha256": header["record_sha256"],
        "identity_sha256": identity,
        "group_count": groups,
        "bytes_before_final": before,
        "logical_final_sha256": hashlib.sha256(final_bytes).hexdigest(),
    }.items():
        _same(physical_final[key], value, "physical final " + key)
    for key in (
        "sample_counter",
        "sample_count",
        "transition_id",
        "link_count",
        "last_bound_sample_index",
        "block_count",
        "reserved_through_index",
        "unused_reserved_count",
        "sampled_unlinked_count",
        "bytes_before_final",
    ):
        logical._integer(final[key], key)
    for key in (
        "last_sample_sha256",
        "transition_sha256",
        "last_link_sha256",
        "last_block_sha256",
        "reserved_state_sha256",
    ):
        logical._digest(final[key], key)
    logical._digest(physical_final["last_group_sha256"], "last group")
    logical._integer(physical_final["group_count"], "group_count")
    initial = header["initial_sample_counter"]
    for key, value in {
        "block_count": blocks,
        "sample_counter": initial + final["sample_count"],
        "transition_id": header["initial_transition_id"] + final["link_count"],
        "sampled_unlinked_count": final["sample_count"] - final["link_count"],
        "unused_reserved_count": final["reserved_through_index"] - final["sample_counter"],
    }.items():
        _same(final[key], value, "final counters " + key)
    return _Context(
        root,
        identity,
        header,
        storage,
        final,
        physical_final,
        final_bytes,
        physical_bytes,
        total,
        blocks,
        groups,
        candidate is None,
    )


def _groups(context: _Context) -> Iterator[dict[str, Any]]:
    previous = context.storage["record_sha256"]
    samples = links = 0
    for index in range(1, context.group_count + 1):
        encoded = logical._read(context.root / "groups" / f"{index:020d}.json")
        if len(encoded) > MAX_GROUP_BYTES:
            raise GroupedRNGAuditError("group exceeds encoded byte bound")
        group = _physical(encoded, GROUP_KIND, _GROUP_FIELDS)
        for key, value in {
            "group_index": index,
            "previous_group_sha256": previous,
            "session_sha256": context.header["record_sha256"],
            "identity_sha256": context.identity,
        }.items():
            _same(group[key], value, "commit group " + key)
        if not isinstance(group["samples"], list) or not isinstance(group["links"], list):
            raise GroupedRNGAuditError("group rows must be arrays")
        if (
            len(group["samples"]) > MAX_SAMPLES
            or len(group["links"]) > MAX_BINDINGS
            or not (group["samples"] or group["links"])
        ):
            raise GroupedRNGAuditError("empty/oversize commit group")
        for field, kind, fields in (
            ("samples", logical.RESERVED_RNG_SAMPLE_KIND, logical._SAMPLE_FIELDS),
            ("links", logical.RESERVED_RNG_LINK_KIND, logical._LINK_FIELDS),
        ):
            group[field] = [
                logical._decode_record(canonical_json_bytes(row), kind, fields)
                for row in group[field]
            ]
        samples += len(group["samples"])
        links += len(group["links"])
        previous = group["record_sha256"]
        yield group
    _same(previous, context.physical_final["last_group_sha256"], "final group chain")
    _same(samples, context.final["sample_count"], "group sample count")
    _same(links, context.final["link_count"], "group binding count")


def _records(context: _Context, field: Literal["samples", "links"]) -> Iterator[dict[str, Any]]:
    for group in _groups(context):
        yield from group[field]


def _blocks(context: _Context) -> None:
    digest = context.final["last_block_sha256"]
    end = context.final["reserved_through_index"]
    state_sha = context.final["reserved_state_sha256"]
    for _ in range(context.block_count):
        block = logical._load_block(context.root, digest, context.identity)
        _same(block.last_index, end, "reservation block end")
        _same(logical._state_sha(block.states[-1]), state_sha, "reservation block end state")
        end, state_sha, digest = (
            block.first_index - 1,
            logical._state_sha(block.states[0]),
            block.previous_block_sha256,
        )
    _same(digest, _ZERO, "reservation chain zero anchor")
    _same(end, context.header["initial_sample_counter"], "reservation source index")
    _same(
        state_sha,
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        "reservation source state",
    )


def _scan(context: _Context) -> None:
    """One forward pass: logical hash chains, complete states, exact counters."""
    header, final = context.header, context.final
    sample_index, state = (
        header["initial_sample_counter"],
        logical._decode_state(header["initial_state_b64"]),
    )
    sample_sha, actor, timestamp, width = header["record_sha256"], None, 0, None
    transition_id, transition_sha = (
        header["initial_transition_id"],
        header["initial_transition_sha256"],
    )
    link_sha, bound, session = header["record_sha256"], sample_index, None
    for group in _groups(context):
        # Group-local cache: at most one block. Every group rereads its block,
        # and the full block inventory is independently checked again at end.
        block: RNGReservationBlock | None = None
        for sample in group["samples"]:
            sample_index += 1
            for key, value in {
                "sample_index": sample_index,
                "previous_sample_sha256": sample_sha,
                "session_sha256": header["record_sha256"],
                "identity_sha256": context.identity,
            }.items():
                _same(sample[key], value, "logical sample " + key)
            current_actor = logical._actor(sample["applied_actor"], context.identity)
            logical._actor_order(actor, current_actor)
            observation = logical._vector(sample["observation"], length=width)
            logical._action(sample["action"])
            current_time = logical._integer(sample["sample_monotonic_ns"], "sample time", 1)
            digest = logical._digest(sample["block_sha256"], "sample block")
            if block is None or block.block_sha256 != digest:
                block = logical._load_block(context.root, digest, context.identity)
            offset = sample_index - block.first_index
            if not 0 <= offset < block.count or current_time < timestamp:
                raise GroupedRNGAuditError("sample reservation/timestamp order mismatch")
            _same(block.states[offset], state, "sample full before state")
            _same(sample["before_state_sha256"], logical._state_sha(state), "sample before hash")
            state = block.states[offset + 1]
            _same(sample["after_state_sha256"], logical._state_sha(state), "sample after hash")
            sample_sha, actor, timestamp, width = (
                sample["record_sha256"],
                current_actor,
                current_time,
                len(observation),
            )
        for link in group["links"]:
            index = logical._integer(link["sample_index"], "bound sample", 1)
            if not bound < index <= sample_index:
                raise GroupedRNGAuditError("binding reused/reordered/not-yet-durable sample")
            for key, value in {
                "previous_link_sha256": link_sha,
                "session_sha256": header["record_sha256"],
                "identity_sha256": context.identity,
            }.items():
                _same(link[key], value, "logical link " + key)
            payload = link["transition"]
            if not isinstance(payload, dict) or not isinstance(
                payload.get("reward_components"), dict
            ):
                raise GroupedRNGAuditError("binding lacks transition/component object")
            transition = TransitionRecord.from_payload(
                payload,
                observation_dim=width or 106,
                action_dim=3,
                component_names=tuple(payload["reward_components"]),
            )
            transition_id += 1
            _same(transition.transition_id, transition_id, "bound transition order")
            _same(transition.previous_transition_sha256, transition_sha, "transition predecessor")
            _same(transition.to_payload(), payload, "canonical transition payload")
            if session is not None:
                _same(transition.collector_session_id, session, "collector session")
            link_sha, transition_sha, bound, session = (
                link["record_sha256"],
                transition.content_sha256,
                index,
                transition.collector_session_id,
            )
    for key, value in {
        "sample_counter": sample_index,
        "last_sample_sha256": sample_sha,
        "applied_actor": actor,
        "transition_id": transition_id,
        "transition_sha256": transition_sha,
        "last_link_sha256": link_sha,
        "last_bound_sample_index": bound,
    }.items():
        _same(final[key], value, "verified final " + key)
    _same(logical._decode_state(final["generator_state_b64"]), state, "last actual sampled state")


def _merge(
    context: _Context,
    sample_observer: Callable[[dict[str, Any]], None] | None = None,
    binding_observer: Callable[[dict[str, Any], TransitionRecord], None] | None = None,
) -> None:
    """Two monotone cursors; no per-row lookup or history-sized allocation."""
    links = _records(context, "links")
    link = next(links, None)
    preceding = context.header["initial_transition_id"]
    for sample in _records(context, "samples"):
        if sample["applied_actor"]["source_transition_id"] > preceding:
            raise GroupedRNGAuditError("sample actor was trained on a future transition")
        if sample_observer is not None:
            sample_observer(sample)
        if link is not None and link["sample_index"] == sample["sample_index"]:
            _same(link["sample_sha256"], sample["record_sha256"], "bound logical sample hash")
            transition = logical._validate_link(sample, link["transition"])
            if binding_observer is not None:
                binding_observer(link, transition)
            preceding = transition.transition_id
            link = next(links, None)
        elif link is not None and link["sample_index"] < sample["sample_index"]:
            raise GroupedRNGAuditError("binding references missing sample")
    if link is not None:
        raise GroupedRNGAuditError("binding references nonexistent final sample")


def _verify(
    context: _Context,
    sample_observer: Callable[[dict[str, Any]], None] | None = None,
    binding_observer: Callable[[dict[str, Any], TransitionRecord], None] | None = None,
) -> dict[str, Any]:
    _blocks(context)
    _scan(context)
    _merge(context, sample_observer, binding_observer)
    _blocks(context)  # Detect changed cached block bytes; still O(blocks).
    size, blocks, groups = _inventory(context.root, context.finalized)
    _same(
        (size, blocks, groups),
        (context.total_bytes, context.block_count, context.group_count)
        if context.finalized
        else (context.final["bytes_before_final"], context.block_count, context.group_count),
        "immutable inventory through verification",
    )
    checked_context = _context(
        context.root,
        context.identity,
        None if context.finalized else (context.final, context.physical_final),
    )
    _same(checked_context, context, "immutable source/final anchors through verification")
    return {
        **context.final,
        "generator_state": logical._decode_state(context.final["generator_state_b64"]),
        "final_sha256": hashlib.sha256(context.final_encoded).hexdigest(),
        "final_path": str(context.root / logical.RESERVED_RNG_FINAL_FILENAME),
        "storage_schema_version": 2,
        "storage_kind": STORAGE_KIND,
        "storage_sha256": context.storage["record_sha256"],
        "group_count": context.group_count,
        "last_group_sha256": context.physical_final["last_group_sha256"],
        "physical_final_sha256": hashlib.sha256(context.physical_final_encoded).hexdigest(),
        "physical_final_path": str(context.root / PHYSICAL_FINAL_FILENAME),
    }


def _guard(operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return operation()
    except GroupedRNGAuditError:
        raise
    except (
        logical.ReservedRNGStoreError,
        historical_audit.ReservedRNGAuditError,
        OSError,
        TypeError,
        ValueError,
        KeyError,
    ) as exc:
        raise GroupedRNGAuditError(f"grouped RNG verification failed: {exc}") from exc


def verify_grouped_rng_candidate(
    root: str | Path,
    expected_identity_sha256: str,
    logical_final: dict[str, Any],
    physical_final: dict[str, Any],
) -> dict[str, Any]:
    """Producer-only read-only validation before either final is published."""
    return _guard(
        lambda: _verify(
            _context(
                Path(root),
                logical._digest(expected_identity_sha256, "expected identity"),
                (logical_final, physical_final),
            )
        )
    )


def verify_grouped_rng_session(root: str | Path, expected_identity_sha256: str) -> dict[str, Any]:
    """Strict committed-pair verification, never an automatic resume capability."""
    return _guard(
        lambda: _verify(
            _context(Path(root), logical._digest(expected_identity_sha256, "expected identity"))
        )
    )


def iter_verified_grouped_records(
    root: str | Path,
    expected_identity_sha256: str,
    record_type: Literal["samples", "links"],
) -> Iterator[dict[str, Any]]:
    """Canonical physical/logical records; caller must fully consume the stream.

    This only validates the grouped stream, not full state/causality/checkpoint
    custody. Use verify_grouped_rng_session for the complete clean-final proof.
    """
    if record_type not in {"samples", "links"}:
        raise GroupedRNGAuditError("unknown grouped record type")
    try:
        context = _context(Path(root), logical._digest(expected_identity_sha256, "identity"))
        yield from _records(context, record_type)
    except (logical.ReservedRNGStoreError, OSError, TypeError, ValueError, KeyError) as exc:
        raise GroupedRNGAuditError(f"grouped record stream failed: {exc}") from exc


@dataclass(frozen=True, slots=True)
class GroupedRNGCustodyExpectations(historical_audit.ReservedRNGCustodyExpectations):
    """Explicit physical-v2 pins; historical expectations cannot authorize v2."""

    custody_physical_final_sha256: str
    custody_storage_sha256: str
    initial_training_updates: int | None = None

    def __post_init__(self) -> None:
        historical_audit.ReservedRNGCustodyExpectations.__post_init__(self)
        logical._digest(self.custody_physical_final_sha256, "physical final pin")
        logical._digest(self.custody_storage_sha256, "storage pin")
        if self.initial_training_updates is not None:
            logical._integer(self.initial_training_updates, "initial training updates")
            if self.initial_training_updates > self.final_training_updates:
                raise GroupedRNGAuditError("initial updates exceed final updates")


def audit_grouped_rng_final_custody(
    root: str | Path,
    *,
    expectations: GroupedRNGCustodyExpectations,
    final_checkpoint: DistributedResumeState,
    transitions: Iterable[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
    runtime_summary_path: str | Path,
) -> dict[str, Any]:
    """Bind custody to independently loaded checkpoint, publications and WAL."""
    return _guard(
        lambda: _audit(
            Path(root),
            expectations,
            final_checkpoint,
            transitions,
            actor_history,
            Path(runtime_summary_path),
        )
    )


def _audit(
    root: Path,
    expected: GroupedRNGCustodyExpectations,
    checkpoint: DistributedResumeState,
    transitions: Iterable[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
    runtime_path: Path,
) -> dict[str, Any]:
    if type(expected) is not GroupedRNGCustodyExpectations:
        raise GroupedRNGAuditError("explicit grouped RNG expectations are required")
    logical._regular(checkpoint.source_path)
    core = historical_audit._checkpoint(checkpoint, expected)
    context = _context(root, expected.identity_sha256)
    for key, value in {
        "initial_sample_counter": expected.initial_sample_counter,
        "initial_transition_id": expected.initial_transition_id,
        "initial_transition_sha256": expected.initial_transition_sha256,
    }.items():
        _same(context.header[key], value, "source " + key)
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        expected.initial_generator_state_sha256,
        "source full RNG state",
    )
    _same(
        context.header["provenance"],
        {
            "bundle_sha256": expected.migration_bundle_sha256,
            "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
            "torch_version": historical_audit.TORCH_VERSION,
            "sampler": historical_audit.SAMPLER,
            "observation_dim": 106,
            "legacy_bootstrap_only": True,
        },
        "grouped sampler/source provenance",
    )
    if not isinstance(actor_history, Sequence) or not 0 < len(actor_history) <= 5001:
        raise GroupedRNGAuditError("published actor history must be bounded/nonempty")
    actors: dict[int, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    for actor in actor_history:
        if not isinstance(actor, ActorSnapshotMetadata):
            raise GroupedRNGAuditError("published actor metadata is not independently typed")
        payload = logical._actor(actor.to_payload(), expected.identity_sha256)
        logical._actor_order(previous, payload)
        if (
            actor.actor_revision in actors
            or actor.source_transition_id > expected.final_transition_id
            or (
                actor.source_training_updates > expected.final_training_updates
                or actor.actor_revision > checkpoint.actor_revision
            )
        ):
            raise GroupedRNGAuditError("duplicated/future published actor metadata")
        if (
            expected.initial_training_updates is not None
            and actor.source_transition_id <= expected.initial_transition_id
            and actor.source_training_updates > expected.initial_training_updates
        ):
            raise GroupedRNGAuditError("source-anchor actor claims future training updates")
        actors[actor.actor_revision], previous = payload, payload
    used: set[int] = set()
    rows = iter(transitions)
    last: TransitionRecord | None = None
    bound_digest = hashlib.sha256(b"tmrl.grouped-rng.bound-indices.v2\0")

    def sample_check(sample: dict[str, Any]) -> None:
        revision = sample["applied_actor"]["actor_revision"]
        _same(sample["applied_actor"], actors.get(revision), "sample/published actor")
        _same(len(sample["observation"]), 106, "sample observation width")
        used.add(revision)

    def binding_check(link: dict[str, Any], transition: TransitionRecord) -> None:
        nonlocal last
        external = next(rows, None)
        if not isinstance(external, TransitionRecord):
            raise GroupedRNGAuditError("missing independently authenticated transition")
        external.verify_content_hash()
        _same(external.to_payload(), transition.to_payload(), "independent transition/link")
        _same(external.collector_session_id, expected.run_id, "transition run ID")
        bound_digest.update(canonical_json_bytes(link["sample_index"]) + b"\n")
        last = external

    custody = _verify(context, sample_check, binding_check)
    if next(rows, None) is not None or last is None:
        raise GroupedRNGAuditError("independent transition count mismatch")
    for key, value in {
        "final_sha256": expected.custody_final_sha256,
        "physical_final_sha256": expected.custody_physical_final_sha256,
        "storage_sha256": expected.custody_storage_sha256,
        "sample_counter": expected.final_sample_counter,
        "transition_id": expected.final_transition_id,
    }.items():
        _same(custody[key], value, "pinned custody " + key)
    _same(
        logical._state_sha(custody["generator_state"]),
        expected.final_generator_state_sha256,
        "pinned last actual sampled state",
    )
    _same(checkpoint.transition_sha256, last.content_sha256, "loaded checkpoint transition")
    _same(
        checkpoint.payload["distributed_runtime"]["transition_sha256"],
        last.content_sha256,
        "checkpoint transition",
    )
    for name in ("episodes_started", "episodes_completed", "automatic_resets", "finishes"):
        _same(
            checkpoint.payload["counters"].get(name),
            getattr(last.collector, name),
            "checkpoint collector " + name,
        )
        _same(getattr(checkpoint, name), getattr(last.collector, name), "loaded collector " + name)
    _runtime_summary(runtime_path, expected, custody)
    _same(historical_audit._checkpoint(checkpoint, expected), core, "immutable core through audit")
    _same(
        historical_audit._file_sha(runtime_path),
        expected.runtime_summary_sha256,
        "immutable runtime summary",
    )
    # Recheck small source/final anchors; the three group passes all reach this
    # exact final chain and both block passes authenticate every block.
    _same(_context(root, expected.identity_sha256), context, "immutable custody anchors")
    return {
        "schema_version": 2,
        "kind": AUDIT_KIND,
        "ok": True,
        "identity_sha256": expected.identity_sha256,
        "run_id": expected.run_id,
        "checkpoint_sha256": expected.final_checkpoint_sha256,
        "checkpoint_core_state_sha256": core,
        "custody_final_sha256": custody["final_sha256"],
        "custody_physical_final_sha256": custody["physical_final_sha256"],
        "custody_storage_sha256": custody["storage_sha256"],
        "runtime_summary_sha256": expected.runtime_summary_sha256,
        "transition_id": last.transition_id,
        "transition_sha256": last.content_sha256,
        "transition_count": custody["link_count"],
        "sample_counter": custody["sample_counter"],
        "sample_count": custody["sample_count"],
        "sampled_unlinked_count": custody["sampled_unlinked_count"],
        "unused_reserved_count": custody["unused_reserved_count"],
        "generator_state_sha256": expected.final_generator_state_sha256,
        "generator_state_bytes": len(custody["generator_state"]),
        "initial_training_updates": expected.initial_training_updates,
        "source_anchor_update_bound_verified": expected.initial_training_updates is not None,
        "used_actor_revisions": sorted(used),
        "bound_sample_indices_sha256": bound_digest.hexdigest(),
        "published_actor_history_sha256": hashlib.sha256(
            canonical_json_bytes(list(actors.values()))
        ).hexdigest(),
        "actual_last_sampled_state_verified": True,
        "unused_reservations_counted_as_samples": False,
        "all_authenticated_transitions_linked": True,
        "full_checkpoint_core_state_verified": True,
        "automatic_resume_authorized": False,
        "physical_execution_proven": False,
    }


def _runtime_summary(
    path: Path, expected: GroupedRNGCustodyExpectations, custody: Mapping[str, Any]
) -> None:
    logical._regular(path)
    _same(historical_audit._file_sha(path), expected.runtime_summary_sha256, "runtime summary pin")
    runtime = historical_audit._json(path, canonical=False)
    for key, value in {
        "schema_version": 1,
        "ok": True,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "run_id": expected.run_id,
        "lineage_id": expected.lineage_id,
        "distributed_identity_sha256": expected.identity_sha256,
        "migration_bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
    }.items():
        _same(runtime.get(key), value, "runtime summary " + key)
    final = historical_audit._mapping(runtime.get("reserved_rng_custody"), "published custody")
    for key, value in custody.items():
        if key not in {"generator_state", "final_path", "physical_final_path"}:
            _same(final.get(key), value, "published grouped final " + key)
    policy = historical_audit._mapping(runtime.get("collector_policy"), "runtime policy")
    for key, value in {
        "healthy": True,
        "failure_type": None,
        "sample_count": expected.final_sample_counter,
        "rng_persistence_mode": "grouped_rng_v2",
        "rng_evidence_pending": 0,
        "rng_reservations_ready": 0,
    }.items():
        _same(policy.get(key), value, "runtime policy " + key)
    summary = historical_audit._mapping(runtime.get("summary"), "runtime collection")
    for key, value in {
        "interrupted": False,
        "starting_environment_steps": expected.initial_transition_id,
        "run_environment_steps": expected.final_transition_id - expected.initial_transition_id,
        "environment_steps": expected.final_transition_id,
        "first_transition_id": expected.initial_transition_id + 1,
        "last_transition_id": expected.final_transition_id,
        "last_transition_sha256": custody["transition_sha256"],
    }.items():
        _same(summary.get(key), value, "runtime collection " + key)
    if (
        summary.get("stopped_reason")
        not in {
            "max_environment_steps",
            "max_episodes",
            "operator_graceful_stop",
        }
        or logical._integer(summary.get("environment_closed_monotonic_ns"), "close time") == 0
    ):
        raise GroupedRNGAuditError("runtime successful neutral shutdown is absent")
    for transport in (runtime.get("collector_transport"), summary.get("transport")):
        mapping = historical_audit._mapping(transport, "runtime transport")
        for key, value in {
            "healthy": True,
            "cleanly_stopped": True,
            "connected": False,
            "worker_failure_type": None,
            "persistence_mode": "background_grouped_wal_v2",
            "queue_depth": 0,
            "inflight": 0,
            "volatile_pending": 0,
            "transport_accepted_lag": 0,
            "transport_checkpoint_lag": 0,
            "submitted_through": expected.final_transition_id,
            "spool_accepted_through": expected.final_transition_id,
            "spool_checkpointed_through": expected.final_transition_id,
            "learner_accepted_through": expected.final_transition_id,
        }.items():
            _same(mapping.get(key), value, "runtime transport " + key)
    neutral = historical_audit._mapping(runtime.get("immediate_neutral_proof"), "neutral proof")
    _same(neutral.get("ok"), True, "neutral proof ok")
    if logical._integer(neutral.get("frames"), "neutral frames", 1) < 1:
        raise GroupedRNGAuditError("neutral proof lacks telemetry frames")
    for name in ("max_abs_steer", "max_gas", "max_brake"):
        value = neutral.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 0.001
        ):
            raise GroupedRNGAuditError("neutral proof contains non-neutral controls")
