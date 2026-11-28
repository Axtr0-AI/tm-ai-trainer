"""Read-only, unfinalized grouped-RNG prefix custody for incident diagnostics.

This is NOT a clean-final verifier, collector-summary substitute, checkpoint
loader, or recovery writer. Candidate boundaries exist only in memory so the
unchanged grouped audit kernels can verify every block/sample/link. Their
clean-final record kinds, completion semantics and synthetic final hashes are
never returned or published as historical evidence.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    AsyncProtocolError,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.reserved_rng_audit import SAMPLER, TORCH_VERSION

AUDIT_KIND: Final = "tmrl_grouped_rng_unfinalized_prefix_custody_audit_v1"
MAX_PREFIX_BYTES: Final = 512 * 1024 * 1024
MAX_PREFIX_FILES: Final = 65536
MAX_TRANSITIONS: Final = 25000
_ZERO: Final = "0" * 64


class GroupedRNGPrefixAuditError(grouped.GroupedRNGAuditError):
    """The unfinalized prefix is unproven; never repair or authorize it here."""


@dataclass(frozen=True, slots=True)
class GroupedRNGPrefixExpectations:
    """External identity/source pins and a separately authenticated FULL/WAL boundary."""

    identity_sha256: str
    run_id: str
    lineage_id: str
    migration_bundle_sha256: str
    parent_checkpoint_sha256: str
    initial_transition_id: int
    initial_transition_sha256: str
    initial_training_updates: int
    initial_sample_counter: int
    initial_generator_state_sha256: str
    final_transition_id: int
    final_transition_sha256: str
    final_training_updates: int
    final_sample_counter: int
    session_file_sha256: str
    storage_file_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "identity_sha256",
            "migration_bundle_sha256",
            "parent_checkpoint_sha256",
            "initial_transition_sha256",
            "initial_generator_state_sha256",
            "final_transition_sha256",
            "session_file_sha256",
            "storage_file_sha256",
        ):
            digest = logical._digest(getattr(self, name), name)
            if digest == _ZERO:
                raise GroupedRNGPrefixAuditError("prefix requires nonzero external " + name)
        for name in ("run_id", "lineage_id"):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", value) is None:
                raise GroupedRNGPrefixAuditError("prefix requires a safe external " + name)
        for name in (
            "initial_transition_id",
            "initial_training_updates",
            "initial_sample_counter",
            "final_transition_id",
            "final_training_updates",
            "final_sample_counter",
        ):
            logical._integer(getattr(self, name), name)
        added = self.final_transition_id - self.initial_transition_id
        if (
            not 0 < added <= MAX_TRANSITIONS
            or self.final_training_updates - self.initial_training_updates != added
            or self.final_sample_counter - self.initial_sample_counter < added
        ):
            raise GroupedRNGPrefixAuditError(
                "prefix requires a positive bounded1:1 learning window"
            )


def _snapshot(root: Path) -> tuple[str, int, int]:
    """Bounded content hash state, including every reservation and physical group."""
    size, blocks, groups = grouped._inventory(root, False)
    count = blocks + groups + 2
    if not 0 < size <= MAX_PREFIX_BYTES or count > MAX_PREFIX_FILES:
        raise GroupedRNGPrefixAuditError("prefix inventory exceeds its diagnostic bounds")
    names = ["session.json", grouped.STORAGE_FILENAME]
    for folder in ("blocks", "groups"):
        with os.scandir(root / folder) as entries:
            names.extend(folder + "/" + entry.name for entry in entries)
    digest = hashlib.sha256(b"tmrl.grouped-rng.unfinalized-prefix.inventory.v1\0")
    actual_bytes = 0
    for name in sorted(names):
        encoded = logical._read(root / name)
        actual_bytes += len(encoded)
        digest.update(
            canonical_json_bytes(
                {
                    "relative_path": name,
                    "sha256": hashlib.sha256(encoded).hexdigest(),
                    "bytes": len(encoded),
                }
            )
            + b"\n"
        )
    grouped._same(actual_bytes, size, "prefix snapshot bytes")
    grouped._same(len(names), count, "prefix snapshot files")
    return digest.hexdigest(), size, count


def _candidate_boundary(root: Path, identity: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Derive boundary bookkeeping from existing artifacts; write nothing."""
    size, block_count, group_count = grouped._inventory(root, False)
    if block_count < 1 or group_count < 1:
        raise GroupedRNGPrefixAuditError("prefix requires committed blocks and groups")
    header = logical._decode_record(
        logical._read(root / "session.json"),
        logical.RESERVED_RNG_SESSION_KIND,
        logical._HEADER_FIELDS,
    )
    last_sample = last_link = None
    last_group_sha = None
    for index in range(group_count, 0, -1):
        encoded = logical._read(root / "groups" / f"{index:020d}.json")
        if len(encoded) > grouped.MAX_GROUP_BYTES:
            raise GroupedRNGPrefixAuditError("prefix group exceeds its byte bound")
        group = grouped._physical(encoded, grouped.GROUP_KIND, grouped._GROUP_FIELDS)
        grouped._same(group["group_index"], index, "prefix tail group index")
        if last_group_sha is None:
            last_group_sha = group["record_sha256"]
        for field in ("samples", "links"):
            if type(group[field]) is not list:
                raise GroupedRNGPrefixAuditError("prefix group rows must be arrays")
        if last_sample is None and group["samples"]:
            last_sample = logical._decode_record(
                canonical_json_bytes(group["samples"][-1]),
                logical.RESERVED_RNG_SAMPLE_KIND,
                logical._SAMPLE_FIELDS,
            )
        if last_link is None and group["links"]:
            last_link = logical._decode_record(
                canonical_json_bytes(group["links"][-1]),
                logical.RESERVED_RNG_LINK_KIND,
                logical._LINK_FIELDS,
            )
        if last_sample is not None and last_link is not None:
            break
    if last_sample is None or last_link is None:
        raise GroupedRNGPrefixAuditError("prefix requires actual samples and accepted links")
    slot = logical._sample_slot(root, last_sample, identity)
    tail = None
    with os.scandir(root / "blocks") as entries:
        for entry in entries:
            block = logical._load_block(root, Path(entry.name).stem, identity)
            if tail is None or block.first_index > tail.first_index:
                tail = block
    assert tail is not None
    transition = last_link["transition"]
    if type(transition) is not dict:
        raise GroupedRNGPrefixAuditError("prefix tail lacks a transition object")
    sample_count = last_sample["sample_index"] - header["initial_sample_counter"]
    link_count = transition["transition_id"] - header["initial_transition_id"]
    candidate = logical._record(
        logical.RESERVED_RNG_FINAL_KIND,
        {
            "session_sha256": header["record_sha256"],
            "identity_sha256": identity,
            "sample_counter": last_sample["sample_index"],
            "generator_state_b64": base64.b64encode(slot.after_state).decode("ascii"),
            "applied_actor": last_sample["applied_actor"],
            "sample_count": sample_count,
            "last_sample_sha256": last_sample["record_sha256"],
            "transition_id": transition["transition_id"],
            "transition_sha256": transition["content_sha256"],
            "link_count": link_count,
            "last_link_sha256": last_link["record_sha256"],
            "last_bound_sample_index": last_link["sample_index"],
            "block_count": block_count,
            "last_block_sha256": tail.block_sha256,
            "reserved_through_index": tail.last_index,
            "reserved_state_sha256": logical._state_sha(tail.states[-1]),
            "unused_reserved_count": tail.last_index - last_sample["sample_index"],
            "sampled_unlinked_count": sample_count - link_count,
            "bytes_before_final": size,
            # Internal kernel input only: never published/returned as a historical final.
            "completion_semantics": logical._COMPLETION,
        },
    )
    physical = {
        "schema_version": 2,
        "kind": grouped.PHYSICAL_FINAL_KIND,
        "session_sha256": header["record_sha256"],
        "identity_sha256": identity,
        "group_count": group_count,
        "last_group_sha256": last_group_sha,
        "logical_final_sha256": hashlib.sha256(canonical_json_bytes(candidate)).hexdigest(),
        "bytes_before_final": size,
    }
    physical["record_sha256"] = hashlib.sha256(
        grouped.HASH_DOMAIN + canonical_json_bytes(physical)
    ).hexdigest()
    return candidate, physical


def audit_grouped_rng_prefix_custody(
    root: str | Path,
    *,
    expectations: GroupedRNGPrefixExpectations,
    transitions: Iterable[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
) -> dict[str, Any]:
    """Verify data custody only; caller separately authenticates checkpoint/WAL/producer.

    Does not load a model, draw RNG, actuate, finalize a store, fabricate a
    collector summary, or assert historical/current process or control safety.
    """
    try:
        return _audit(Path(root), expectations, transitions, actor_history)
    except GroupedRNGPrefixAuditError:
        raise
    except (
        grouped.GroupedRNGAuditError,
        logical.ReservedRNGStoreError,
        AsyncProtocolError,
        OSError,
        TypeError,
        ValueError,
        KeyError,
        AttributeError,
    ) as exc:
        raise GroupedRNGPrefixAuditError("unfinalized grouped prefix failed: " + str(exc)) from exc


def _audit(
    root: Path,
    expected: GroupedRNGPrefixExpectations,
    transitions: Iterable[TransitionRecord],
    actor_history: Sequence[ActorSnapshotMetadata],
) -> dict[str, Any]:
    if type(expected) is not GroupedRNGPrefixExpectations:
        raise GroupedRNGPrefixAuditError("explicit unfinalized-prefix expectations are required")
    before = _snapshot(root)
    for name, digest in (
        ("session.json", expected.session_file_sha256),
        (grouped.STORAGE_FILENAME, expected.storage_file_sha256),
    ):
        grouped._same(
            hashlib.sha256(logical._read(root / name)).hexdigest(),
            digest,
            "external prefix anchor " + name,
        )
    candidate = _candidate_boundary(root, expected.identity_sha256)
    context = grouped._context(root, expected.identity_sha256, candidate)
    for key, value in {
        "initial_sample_counter": expected.initial_sample_counter,
        "initial_transition_id": expected.initial_transition_id,
        "initial_transition_sha256": expected.initial_transition_sha256,
    }.items():
        grouped._same(context.header[key], value, "external prefix source " + key)
    grouped._same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        expected.initial_generator_state_sha256,
        "external prefix source RNG",
    )
    grouped._same(
        context.header["provenance"],
        {
            "bundle_sha256": expected.migration_bundle_sha256,
            "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
            "torch_version": TORCH_VERSION,
            "sampler": SAMPLER,
            "observation_dim": 106,
            "legacy_bootstrap_only": True,
        },
        "exact prefix sampler/source provenance",
    )
    if not isinstance(actor_history, Sequence) or not 0 < len(actor_history) <= 5001:
        raise GroupedRNGPrefixAuditError(
            "prefix requires bounded independently sourced actor history"
        )
    actors: dict[int, dict[str, Any]] = {}
    previous = None
    for actor in actor_history:
        if type(actor) is not ActorSnapshotMetadata:
            raise GroupedRNGPrefixAuditError("prefix actor metadata must be independently typed")
        payload = logical._actor(actor.to_payload(), expected.identity_sha256)
        logical._actor_order(previous, payload)
        if (
            actor.actor_revision in actors
            or actor.source_transition_id > expected.final_transition_id
            or actor.source_training_updates > expected.final_training_updates
            or (
                actor.source_transition_id <= expected.initial_transition_id
                and actor.source_training_updates > expected.initial_training_updates
            )
            or (
                actor.source_transition_id >= expected.initial_transition_id
                and actor.source_training_updates - expected.initial_training_updates
                != actor.source_transition_id - expected.initial_transition_id
            )
        ):
            raise GroupedRNGPrefixAuditError("prefix actor history is duplicated or future-sourced")
        actors[actor.actor_revision], previous = payload, payload
    first = actor_history[0]
    grouped._same(
        (first.actor_revision, first.source_transition_id, first.source_training_updates),
        (0, expected.initial_transition_id, expected.initial_training_updates),
        "fresh prefix actor0 source anchor",
    )
    rows = iter(transitions)
    used: set[int] = set()
    linked = 0

    def sample_check(sample: dict[str, Any]) -> None:
        actor = sample["applied_actor"]
        grouped._same(actor, actors.get(actor["actor_revision"]), "prefix sample/published actor")
        grouped._same(len(sample["observation"]), 106, "prefix sample observation width")
        used.add(actor["actor_revision"])

    def binding_check(_link: dict[str, Any], record: TransitionRecord) -> None:
        nonlocal linked
        independent = next(rows, None)
        if type(independent) is not TransitionRecord:
            raise GroupedRNGPrefixAuditError("prefix lacks an independently authenticated WAL row")
        independent.verify_content_hash()
        grouped._same(independent.schema_version, 2, "prefix schema2 transition")
        grouped._same(independent.to_payload(), record.to_payload(), "prefix independent WAL/link")
        grouped._same(record.collector_session_id, expected.run_id, "prefix transition run")
        linked += 1

    verified = grouped._verify(context, sample_check, binding_check)
    if next(rows, None) is not None:
        raise GroupedRNGPrefixAuditError("extra independently authenticated prefix WAL rows")
    for key, value in {
        "sample_counter": expected.final_sample_counter,
        "transition_id": expected.final_transition_id,
        "transition_sha256": expected.final_transition_sha256,
        "link_count": expected.final_transition_id - expected.initial_transition_id,
    }.items():
        grouped._same(verified[key], value, "external prefix boundary " + key)
    grouped._same(linked, verified["link_count"], "all prefix links independently authenticated")
    after = _snapshot(root)
    grouped._same(after, before, "immutable unfinalized prefix content hash state")
    return {
        "schema_version": 1,
        "kind": AUDIT_KIND,
        "ok": True,
        "status": "passed_data_custody_only",
        "diagnostic_only": True,
        "data_integrity_verified": True,
        "unfinalized_prefix": True,
        "historical_clean_final_present": False,
        "historical_clean_shutdown_verified": False,
        "runtime_summary_used": False,
        "in_memory_candidate_bookkeeping_used": True,
        "candidate_final_records_published": False,
        "historical_failed_run_relabelled": False,
        "physical_execution_proven": False,
        "neutral_controls_verified": False,
        "resume_eligible": False,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "automatic_resume_authorized": False,
        "identity_sha256": expected.identity_sha256,
        "run_id": expected.run_id,
        "lineage_id": expected.lineage_id,
        "migration_bundle_sha256": expected.migration_bundle_sha256,
        "parent_checkpoint_sha256": expected.parent_checkpoint_sha256,
        "initial_transition_id": expected.initial_transition_id,
        "initial_transition_sha256": expected.initial_transition_sha256,
        "initial_training_updates": expected.initial_training_updates,
        "final_training_updates": expected.final_training_updates,
        "source_anchor_update_bound_verified": True,
        "checkpoint_loaded_by_helper": False,
        "initial_sample_counter": expected.initial_sample_counter,
        "initial_generator_state_sha256": expected.initial_generator_state_sha256,
        "transition_id": verified["transition_id"],
        "transition_sha256": verified["transition_sha256"],
        "transition_count": linked,
        "sample_counter": verified["sample_counter"],
        "sample_count": verified["sample_count"],
        "sampled_unlinked_count": verified["sampled_unlinked_count"],
        "unused_reserved_count": verified["unused_reserved_count"],
        "generator_state_b64": base64.b64encode(verified["generator_state"]).decode("ascii"),
        "generator_state_sha256": logical._state_sha(verified["generator_state"]),
        "actual_last_sampled_state_verified": True,
        "unused_reservations_counted_as_samples": False,
        "generator_draws_or_policy_actions_recomputed": False,
        "all_authenticated_transitions_linked": True,
        "session_file_sha256": expected.session_file_sha256,
        "storage_file_sha256": expected.storage_file_sha256,
        "storage_record_sha256": context.storage["record_sha256"],
        "last_group_sha256": verified["last_group_sha256"],
        "group_count": verified["group_count"],
        "last_block_sha256": verified["last_block_sha256"],
        "block_count": verified["block_count"],
        "last_sample_sha256": verified["last_sample_sha256"],
        "last_link_sha256": verified["last_link_sha256"],
        "reserved_through_index": verified["reserved_through_index"],
        "last_bound_sample_index": verified["last_bound_sample_index"],
        "used_actor_revisions": sorted(used),
        "published_actor_history_sha256": hashlib.sha256(
            canonical_json_bytes(list(actors.values()))
        ).hexdigest(),
        "inventory_sha256_before": before[0],
        "inventory_sha256_after": after[0],
        "inventory_bytes": before[1],
        "inventory_files": before[2],
        "source_unchanged": True,
    }
