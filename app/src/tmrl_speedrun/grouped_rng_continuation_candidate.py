"""Prospective, read-only collector RNG continuation preparation.

This module is NOT wired into a collector, launcher or production admission.
It verifies a completed physical-v2 custody pair and small pinned shutdown /
publication records, then exposes immutable bytes from the LAST ACTUAL DRAW.
The source audit, config and final learner checkpoint pins are external
provenance: a separate full-state admission must verify those artifacts.
No state is installed, no source artifact is rewritten, and no execution or
promotion authority follows from a candidate.

This first adapter accepts only the exact ``legacy_bootstrap_only=True``
provenance of the first v8 predecessor. It does not define a successor custody
provenance schema or authorize repeated future generations; those require a
new typed adapter, not relabeling these historical records.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from tmrl_speedrun import grouped_rng_audit as custody
from tmrl_speedrun import reserved_rng_audit as historical
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, canonical_json_bytes

CANDIDATE_KIND = "tmrl_grouped_rng_continuation_candidate_v1"
_DOMAIN = b"tmrl.grouped-rng.continuation-candidate.v1\0"
_MAX_SUMMARY_BYTES = 8 * 1024 * 1024


class GroupedRNGContinuationError(RuntimeError):
    """The prospective boundary is unproven; never install or authorize it."""


def _same(actual: Any, expected: Any, label: str) -> None:
    try:
        historical._same(actual, expected, label)
    except historical.ReservedRNGAuditError as exc:
        raise GroupedRNGContinuationError(str(exc)) from exc


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("source JSON contains a duplicate object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> Any:
    raise ValueError("source JSON contains a non-finite value: " + value)


def _decode_json(encoded: bytes) -> Any:
    # Preserve historical pretty JSON without normalizing contradictory fields
    # or accepting the non-standard NaN / Infinity extensions of json.loads.
    return json.loads(encoded, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


@dataclass(frozen=True, slots=True)
class GroupedRNGContinuationExpectations:
    """Exact caller pins; original bundle parent is NOT the resume checkpoint."""

    identity_sha256: str
    config_sha256: str
    migration_bundle_sha256: str
    original_parent_checkpoint_sha256: str
    source_audit_sha256: str
    source_final_checkpoint_sha256: str
    collector_summary_sha256: str
    publisher_manifest_sha256: str
    custody_final_sha256: str
    custody_physical_final_sha256: str
    custody_storage_sha256: str
    final_transition_id: int
    final_transition_sha256: str
    final_training_updates: int
    final_actor_revision: int
    final_sample_counter: int
    final_generator_state_sha256: str
    last_applied_actor: ActorSnapshotMetadata
    source_run_id: str
    source_lineage_id: str

    def __post_init__(self) -> None:
        try:
            for item in fields(self):
                if item.name.endswith("sha256"):
                    logical._digest(getattr(self, item.name), item.name)
            for name in ("final_transition_id", "final_sample_counter",
                         "final_training_updates", "final_actor_revision"):
                # The next reservation slot must still fit the bounded index schema.
                if logical._integer(getattr(self, name), name) >= 10**20 - 1:
                    raise ValueError("continuation boundary cannot advance its counter")
            if type(self.last_applied_actor) is not ActorSnapshotMetadata:
                raise ValueError("last applied actor must be independently typed metadata")
            _same(self.last_applied_actor.continuation_identity_sha256,
                  self.identity_sha256, "last applied actor identity")
            if self.last_applied_actor.source_transition_id > self.final_transition_id:
                raise ValueError("last applied actor claims a future transition")
            if (self.last_applied_actor.source_training_updates > self.final_training_updates
                    or self.last_applied_actor.actor_revision > self.final_actor_revision):
                raise ValueError("last applied actor exceeds final learner update/revision")
            for name in ("source_run_id", "source_lineage_id"):
                value = getattr(self, name)
                if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", value) is None:
                    raise ValueError("source run/lineage identifier is malformed")
        except (logical.ReservedRNGStoreError, ValueError) as exc:
            raise GroupedRNGContinuationError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class GroupedRNGContinuationCandidate:
    """Immutable custody state, not a runtime capability or checkpoint loader.

    ``last_applied_actor`` in expectations is sampled custody provenance only.
    A future resumed policy must use the verified FULL final learner actor,
    which can be newer; this helper neither selects nor installs a policy.
    """

    expectations: GroupedRNGContinuationExpectations
    source_custody_root: str
    generator_state: bytes
    initial_sample_counter: int
    initial_transition_id: int
    initial_transition_sha256: str
    source_session_sha256: str
    sample_count: int
    sampled_unlinked_count: int
    unused_reserved_count: int
    reserved_through_index: int
    reserved_state_sha256: str
    source_provenance_json: bytes
    published_actor_history_sha256: str

    def __post_init__(self) -> None:
        # This is not a security capability, but immutable replacements must not
        # silently produce a proof claiming a different state than its pins.
        try:
            if type(self.expectations) is not GroupedRNGContinuationExpectations:
                raise ValueError("candidate requires exact immutable expectations")
            logical._state(self.generator_state)
            _same(self.generator_state_sha256, self.expectations.final_generator_state_sha256,
                  "candidate actual-state pin")
            for name in ("initial_sample_counter", "initial_transition_id", "sample_count",
                         "sampled_unlinked_count", "unused_reserved_count",
                         "reserved_through_index"):
                logical._integer(getattr(self, name), name)
            for name in ("initial_transition_sha256", "source_session_sha256",
                         "reserved_state_sha256", "published_actor_history_sha256"):
                logical._digest(getattr(self, name), name)
            _same(self.initial_sample_counter + self.sample_count, self.sample_counter,
                  "candidate all actual draws counted")
            links = self.expectations.final_transition_id - self.initial_transition_id
            if links < 0 or self.sample_count <= 0:
                raise ValueError("candidate requires a completed nonempty sampled generation")
            _same(self.sample_count - links, self.sampled_unlinked_count,
                  "candidate rejected/unlinked draw accounting")
            _same(self.reserved_through_index - self.sample_counter, self.unused_reserved_count,
                  "candidate future reservation accounting")
            if type(self.source_provenance_json) is not bytes:
                raise ValueError("candidate provenance must be immutable canonical bytes")
            _same(canonical_json_bytes(_decode_json(self.source_provenance_json)),
                  self.source_provenance_json, "candidate canonical provenance")
        except (logical.ReservedRNGStoreError, ValueError, TypeError) as exc:
            raise GroupedRNGContinuationError(str(exc)) from exc

    @property
    def sample_counter(self) -> int:
        return self.expectations.final_sample_counter

    @property
    def next_reservation_index(self) -> int:
        return self.sample_counter + 1

    @property
    def generator_state_sha256(self) -> str:
        return hashlib.sha256(self.generator_state).hexdigest()

    def to_payload(self) -> dict[str, Any]:
        """Detached canonical proof content; never a production resume record."""
        expected = self.expectations
        content: dict[str, Any] = {
            "schema_version": 1,
            "kind": CANDIDATE_KIND,
            "diagnostic_only": True,
            "continuation_authorized": False,
            "promotion_authorized": False,
            "physical_execution_authorized": False,
            "runtime_integrated": False,
            "external_source_audit_reverified": False,
            "legacy_bootstrap_used": False,
            "source_custody_root": self.source_custody_root,
            "identity_sha256": expected.identity_sha256,
            "config_sha256": expected.config_sha256,
            "migration_bundle_sha256": expected.migration_bundle_sha256,
            "original_parent_checkpoint_sha256": expected.original_parent_checkpoint_sha256,
            "source_audit_sha256": expected.source_audit_sha256,
            "source_final_checkpoint_sha256": expected.source_final_checkpoint_sha256,
            "collector_summary_sha256": expected.collector_summary_sha256,
            "publisher_manifest_sha256": expected.publisher_manifest_sha256,
            "custody_final_sha256": expected.custody_final_sha256,
            "custody_physical_final_sha256": expected.custody_physical_final_sha256,
            "custody_storage_sha256": expected.custody_storage_sha256,
            "source_run_id": expected.source_run_id,
            "source_lineage_id": expected.source_lineage_id,
            "initial_sample_counter": self.initial_sample_counter,
            "initial_transition_id": self.initial_transition_id,
            "initial_transition_sha256": self.initial_transition_sha256,
            "source_session_sha256": self.source_session_sha256,
            "final_transition_id": expected.final_transition_id,
            "final_transition_sha256": expected.final_transition_sha256,
            "final_training_updates": expected.final_training_updates,
            "final_actor_revision": expected.final_actor_revision,
            "sample_counter": self.sample_counter,
            "next_reservation_index": self.next_reservation_index,
            "sample_count": self.sample_count,
            "sampled_unlinked_count": self.sampled_unlinked_count,
            "unused_reserved_count": self.unused_reserved_count,
            "reserved_through_index": self.reserved_through_index,
            "reserved_state_sha256": self.reserved_state_sha256,
            "unused_reservations_counted_as_samples": False,
            "actual_last_sampled_state_verified": True,
            "generator_state_b64": base64.b64encode(self.generator_state).decode("ascii"),
            "generator_state_sha256": self.generator_state_sha256,
            "last_applied_actor": expected.last_applied_actor.to_payload(),
            "sampled_actor_is_resume_actor": False,
            "source_provenance": _decode_json(self.source_provenance_json),
            "published_actor_history_sha256": self.published_actor_history_sha256,
        }
        return {**content, "candidate_sha256": hashlib.sha256(
            _DOMAIN + canonical_json_bytes(content),
        ).hexdigest()}


def _path(value: Path, *, directory: bool = False) -> Path:
    if type(value) is not type(Path()) or not value.is_absolute() or ".." in value.parts:
        raise GroupedRNGContinuationError("source path must be an absolute concrete Path")
    for parent in reversed(value.parents):
        logical._regular(parent, directory=True)
    logical._regular(value, directory=directory)
    return value


def _read_pinned_json(path: Path, digest: str) -> dict[str, Any]:
    _path(path)
    before = path.stat()
    if not 0 < before.st_size <= _MAX_SUMMARY_BYTES:
        raise GroupedRNGContinuationError("source summary exceeds its byte bound")
    with path.open("rb") as stream:
        encoded = stream.read(_MAX_SUMMARY_BYTES + 1)
    after = path.stat()
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or len(encoded) != before.st_size):
        raise GroupedRNGContinuationError("source summary changed while being read")
    _path(path)
    _same(hashlib.sha256(encoded).hexdigest(), digest, "pinned source JSON hash")
    decoded = _decode_json(encoded)
    if type(decoded) is not dict:
        raise GroupedRNGContinuationError("source summary must be a JSON object")
    return decoded


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if type(value) is not dict:
        raise GroupedRNGContinuationError(label + " must be a JSON object")
    return value


def _collector(
    report: dict[str, Any], expected: GroupedRNGContinuationExpectations,
    verified: Mapping[str, Any],
) -> None:
    for key, value in {
        "schema_version": 1, "ok": True, "pure_rl": True,
        "manual_or_demonstration_data": False, "run_id": expected.source_run_id,
        "lineage_id": expected.source_lineage_id,
        "distributed_identity_sha256": expected.identity_sha256,
        "migration_bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.original_parent_checkpoint_sha256,
    }.items():
        _same(report.get(key), value, "collector " + key)
    final = _mapping(report.get("reserved_rng_custody"), "published grouped custody")
    for key, value in verified.items():
        if key not in {"generator_state", "final_path", "physical_final_path"}:
            _same(final.get(key), value, "published custody " + key)
    policy = _mapping(report.get("collector_policy"), "collector policy")
    for key, value in {
        "healthy": True, "failure_type": None,
        "sample_count": expected.final_sample_counter, "rng_persistence_mode": "grouped_rng_v2",
        "rng_evidence_pending": 0, "rng_reservations_ready": 0,
    }.items():
        _same(policy.get(key), value, "policy " + key)
    summary = _mapping(report.get("summary"), "collection summary")
    _same(summary.get("interrupted"), False, "uninterrupted clean source")
    _same(summary.get("environment_steps"), expected.final_transition_id, "collection boundary")
    _same(summary.get("last_transition_sha256"), expected.final_transition_sha256,
          "collection chain")
    if (summary.get("stopped_reason") not in {
        "max_environment_steps", "max_episodes", "operator_graceful_stop",
    } or logical._integer(summary.get("environment_closed_monotonic_ns"), "close time", 1) < 1):
        raise GroupedRNGContinuationError("source neutral close is unproven")
    _same(_mapping(report.get("immediate_neutral_proof"), "neutral proof").get("ok"),
          True, "source immediate neutral observation")
    for transport in (report.get("collector_transport"), summary.get("transport")):
        mapping = _mapping(transport, "source transport")
        for key, value in {
            "healthy": True, "cleanly_stopped": True, "connected": False,
            "worker_failure_type": None, "persistence_mode": "background_grouped_wal_v2",
            "queue_depth": 0, "inflight": 0, "volatile_pending": 0,
            "transport_accepted_lag": 0, "transport_checkpoint_lag": 0,
            "submitted_through": expected.final_transition_id,
            "spool_accepted_through": expected.final_transition_id,
            "spool_checkpointed_through": expected.final_transition_id,
            "learner_accepted_through": expected.final_transition_id,
        }.items():
            _same(mapping.get(key), value, "clean empty transport " + key)


def _publications(report: dict[str, Any], expected: GroupedRNGContinuationExpectations) -> str:
    for key, value in {
        "schema_version": 1, "status": "clean_stop", "error": None,
        "run_id": expected.source_run_id, "lineage_id": expected.source_lineage_id,
    }.items():
        _same(report.get(key), value, "publisher " + key)
    transport = _mapping(report.get("transport"), "publisher transport")
    for key, value in {
        "clean_stops": 1, "queue_depth": 0, "protocol_failures": 0,
        "accepted_through": expected.final_transition_id,
        "checkpointed_through": expected.final_transition_id,
    }.items():
        _same(transport.get(key), value, "publisher transport " + key)
    learner = _mapping(report.get("learner"), "publisher learner counters")
    for key, value in {
        "environment_steps": expected.final_transition_id,
        "training_updates": expected.final_training_updates,
        "actor_revision": expected.final_actor_revision,
        "checkpointed_transition_id": expected.final_transition_id,
        "checkpointed_transition_sha256": expected.final_transition_sha256,
    }.items():
        _same(learner.get(key), value, "publisher learner " + key)
    stop = _mapping(report.get("stop_checkpoint"), "publisher stop checkpoint")
    _same(stop.get("sha256"), expected.source_final_checkpoint_sha256,
          "external final checkpoint pin in source publisher")
    rows = report.get("actor_publication_history")
    if type(rows) is not list or not 1 <= len(rows) <= 5001:
        raise GroupedRNGContinuationError("publisher actor history must be bounded/nonempty")
    previous: dict[str, Any] | None = None
    matches = 0
    for row in rows:
        payload = _mapping(row, "published actor")
        _same(payload.get("schema_version"), 1, "published actor schema")
        actor = ActorSnapshotMetadata.from_payload(payload)
        canonical = logical._actor(actor.to_payload(), expected.identity_sha256)
        if previous is not None and actor.actor_revision <= previous["actor_revision"]:
            raise GroupedRNGContinuationError("publisher actor revision repeated or regressed")
        logical._actor_order(previous, canonical)
        if (actor.source_transition_id > expected.final_transition_id
                or actor.source_training_updates > expected.final_training_updates
                or actor.actor_revision > expected.final_actor_revision):
            raise GroupedRNGContinuationError("publisher actor claims a future transition")
        matches += int(actor == expected.last_applied_actor)
        previous = canonical
    _same(matches, 1, "last sampled actor in actual publication history")
    return hashlib.sha256(canonical_json_bytes(rows)).hexdigest()


def validate_grouped_rng_continuation_candidate(
    custody_root: Path, collector_summary_path: Path, publisher_manifest_path: Path, *,
    expectations: GroupedRNGContinuationExpectations,
) -> GroupedRNGContinuationCandidate:
    """Verify a committed predecessor; never load the legacy bootstrap or write.

    Full checkpoint/core/actor/RNG admission and a positively fresh physical
    race remain separate requirements. A future new custody generation must
    pin this predecessor pair, use ``generator_state`` and ``sample_counter``,
    and start reservation slots at ``next_reservation_index``. It must not
    reopen this source root, reinstall the sampled actor, or count the unused
    pre-reservation tail as actual draws.

    This adapter is deliberately scoped to the original first-v8 predecessor's
    exact legacy-bootstrap provenance. A later fresh generation needs separate
    typed predecessor provenance/admission; this helper is not an automatic
    multi-generation continuation path.
    """
    try:
        if type(expectations) is not GroupedRNGContinuationExpectations:
            raise GroupedRNGContinuationError("exact prospective expectations are required")
        root = _path(custody_root, directory=True)
        collector = _read_pinned_json(collector_summary_path, expectations.collector_summary_sha256)
        publisher = _read_pinned_json(publisher_manifest_path,
                                      expectations.publisher_manifest_sha256)
        header_bytes = logical._read(root / "session.json")
        header = logical._decode_record(header_bytes, logical.RESERVED_RNG_SESSION_KIND,
                                        logical._HEADER_FIELDS)
        final_anchors = {
            name: logical._read(root / name)
            for name in (logical.RESERVED_RNG_FINAL_FILENAME, custody.PHYSICAL_FINAL_FILENAME,
                         custody.STORAGE_FILENAME)
        }
        verified = custody.verify_grouped_rng_session(root, expectations.identity_sha256)
        for key, value in {
            "storage_schema_version": 2, "storage_kind": custody.STORAGE_KIND,
            "identity_sha256": expectations.identity_sha256,
            "final_sha256": expectations.custody_final_sha256,
            "physical_final_sha256": expectations.custody_physical_final_sha256,
            "storage_sha256": expectations.custody_storage_sha256,
            "transition_id": expectations.final_transition_id,
            "transition_sha256": expectations.final_transition_sha256,
            "sample_counter": expectations.final_sample_counter,
            "applied_actor": expectations.last_applied_actor.to_payload(),
        }.items():
            _same(verified.get(key), value, "pinned predecessor " + key)
        state = logical._state(verified["generator_state"])
        _same(hashlib.sha256(state).hexdigest(), expectations.final_generator_state_sha256,
              "actual last drawn state pin")
        provenance = {
            "bundle_sha256": expectations.migration_bundle_sha256,
            "parent_checkpoint_sha256": expectations.original_parent_checkpoint_sha256,
            "torch_version": historical.TORCH_VERSION, "sampler": historical.SAMPLER,
            "observation_dim": 106, "legacy_bootstrap_only": True,
        }
        _same(header["provenance"], provenance, "original source sampler provenance")
        _collector(collector, expectations, verified)
        history_sha = _publications(publisher, expectations)
        # Recheck external small anchors AFTER independent full-chain verification.
        _same(logical._read(root / "session.json"), header_bytes, "immutable source header")
        for name, encoded in final_anchors.items():
            _same(logical._read(root / name), encoded, "immutable paired source anchor " + name)
        _same(_read_pinned_json(collector_summary_path, expectations.collector_summary_sha256),
              collector, "immutable collector source")
        _same(_read_pinned_json(publisher_manifest_path, expectations.publisher_manifest_sha256),
              publisher, "immutable publication source")
        return GroupedRNGContinuationCandidate(
            expectations=expectations, source_custody_root=str(root), generator_state=state,
            initial_sample_counter=header["initial_sample_counter"],
            initial_transition_id=header["initial_transition_id"],
            initial_transition_sha256=header["initial_transition_sha256"],
            source_session_sha256=header["record_sha256"],
            sample_count=verified["sample_count"],
            sampled_unlinked_count=verified["sampled_unlinked_count"],
            unused_reserved_count=verified["unused_reserved_count"],
            reserved_through_index=verified["reserved_through_index"],
            reserved_state_sha256=verified["reserved_state_sha256"],
            source_provenance_json=canonical_json_bytes(provenance),
            published_actor_history_sha256=history_sha,
        )
    except GroupedRNGContinuationError:
        raise
    except (logical.ReservedRNGStoreError, historical.ReservedRNGAuditError,
            OSError, KeyError, TypeError, ValueError) as exc:
        raise GroupedRNGContinuationError(f"prospective RNG continuation failed: {exc}") from exc
