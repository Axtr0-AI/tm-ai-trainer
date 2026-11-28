"""Distinct prospective v9 retention for one admitted FULL6885 25k window.

The explicit admitted continuation mode imports this module. Historical v8 declaration/ranges stay
unchanged. Raw TransitionRecord schema2 and existing WAL/framing/n-step semantics
are reused; only this typed v9 contract accepts the continued source boundary.
This retention policy is not a promotion, infinite-run or shutdown-success gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.reward import REWARD_COMPONENTS

if TYPE_CHECKING:
    from tmrl_speedrun.bounded_transition_audit import BoundedTransitionAudit
    from tmrl_speedrun.qrsac_grouped_collector_continuation import (
        GroupedCollectorContinuationBoundary,
    )
    from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
        AdmittedIncidentContinuation,
    )

AUDIT_METADATA_FILENAME = "bounded-transition-audit-v9.json"
AUDIT_RETENTION_KIND = "bounded_grouped_full_continuation_transition_retention_v9"
AUDIT_KIND = "bounded_grouped_full_continuation_transition_audit_v9"
EVALUATION_GATES = (5000, 10000, 25000)
SOURCE_TRANSITION_ID = 1305477
ENDING_TRANSITION_ID = 1330477
SOURCE_TRAINING_UPDATES = 1305445
SOURCE_CHAIN_SHA256 = "543573a2a763a4df06d77738e76c976165c2eceaf4dc12328f2304a0100a907c"
SOURCE_CHECKPOINT_SHA256 = "6885b1b6f4c6e943487974c9683cead515e7928d1d83f72e70248e2c4093f742"
PARENT_CHECKPOINT_SHA256 = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
IDENTITY_SHA256 = "f91d9e36c40e32e40cefb98f6d26bf9f74952edbbca1b53ceaeb37b5d5f9f74a"
RUN_ID = "tmrl-qrsac-grouped-persistence-learning-validation-v1-pb-grouped25k-20261014"
LINEAGE_ID = "tmrl-qrsac-target-truncation-v1-lineage-v1"
ADMISSION_KIND = "tmrl_qrsac_grouped_incident_bounded_continuation_admission_v1"
MAX_AUDIT_GENERATIONS = 64
MAX_AUDIT_BYTES = 512 * 1024 * 1024
MAX_AUDIT_FRAME_BYTES = 64 * 1024


def _error(message: str) -> ValueError:
    # No eager import cycle: the shared retention module registers this exact
    # new type after defining its historical types.
    from tmrl_speedrun.bounded_transition_audit import BoundedTransitionAuditError

    return BoundedTransitionAuditError(message)


def _admitted_boundary(token: AdmittedIncidentContinuation) -> GroupedCollectorContinuationBoundary:
    # Lazy import avoids a producer/admission cycle. No plain saved JSON or
    # diagnostic incident object can be supplied instead of the sealed token.
    from tmrl_speedrun import qrsac_grouped_incident_continuation_admission as admission

    if type(token) is not admission.AdmittedIncidentContinuation:
        raise _error("v9 requires independently admitted exact token")
    validator = getattr(admission, "validate_admitted_token", None)
    if not callable(validator):
        raise _error("independent sealed token validator is not integrated")
    try:
        content = validator(token)
        boundary = token.collector_boundary
        target = content["target"]
        if (content["kind"] != ADMISSION_KIND
                or target["new_transitions"] != 25000
                or type(target["new_transitions"]) is not int
                or target["evaluation_gate_relative_steps"] != list(EVALUATION_GATES)):
            raise ValueError("v9 admitted target dose/gates mismatch")
        return boundary
    except (ValueError, TypeError, KeyError) as exc:
        raise _error("v9 continuation token is invalid: " + str(exc)) from exc


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedFullContinuationTransitionAuditPolicy:
    """Fixed v9 range only, scoped to an independently admitted continuation."""

    admitted: AdmittedIncidentContinuation
    max_new_transitions: int = 25000
    required_transition_schema_version: int = 2
    observation_dim: int = 106
    _validated_admitted: AdmittedIncidentContinuation = field(init=False, repr=False, compare=False)
    _boundary: GroupedCollectorContinuationBoundary = field(init=False, repr=False, compare=False)

    def _validate_limits(self) -> None:
        for actual, expected in ((self.max_new_transitions, 25000),
                                 (self.required_transition_schema_version, 2),
                                 (self.observation_dim, 106)):
            if type(actual) is not int or actual != expected:
                raise _error("v9 requires exact fixed25000/schema2/106")

    def __post_init__(self) -> None:
        from tmrl_speedrun.qrsac_grouped_collector_continuation import (
            GroupedCollectorContinuationBoundary,
        )

        self._validate_limits()
        # Shared metadata construction deliberately invokes __post_init__ again.
        # The sealed token and resulting boundary are immutable; retain the exact
        # validated object rather than decode/canonicalize its large grant per row.
        if hasattr(self, "_validated_admitted"):
            self._validate_cached_admission()
            return
        boundary = _admitted_boundary(self.admitted)
        if type(boundary) is not GroupedCollectorContinuationBoundary:
            raise _error("v9 admitted boundary has an unknown type")
        for source_actual, source_expected in (
            (boundary.source_transition_id, SOURCE_TRANSITION_ID),
            (boundary.source_training_updates, SOURCE_TRAINING_UPDATES),
            (boundary.source_transition_sha256, SOURCE_CHAIN_SHA256),
            (boundary.source_checkpoint_sha256, SOURCE_CHECKPOINT_SHA256),
            (boundary.identity_sha256, IDENTITY_SHA256),
            (boundary.original_parent_checkpoint_sha256, PARENT_CHECKPOINT_SHA256),
            (boundary.actual_sample_counter, 55022),
            (boundary.source_run_id, RUN_ID), (boundary.target_run_id, RUN_ID),
            (boundary.source_lineage_id, LINEAGE_ID),
        ):
            if type(source_actual) is not type(source_expected) or source_actual != source_expected:
                raise _error("v9 source boundary/pins mismatch")
        object.__setattr__(self, "_validated_admitted", self.admitted)
        object.__setattr__(self, "_boundary", boundary)

    def _validate_cached_admission(self) -> None:
        self._validate_limits()
        if self.admitted is not self._validated_admitted:
            raise _error("v9 token was replaced after immutable admission")

    def to_payload(self) -> dict[str, Any]:
        self._validate_cached_admission()
        boundary = self._boundary
        return {
            "schema_version": 9, "kind": AUDIT_RETENTION_KIND,
            "max_new_transitions": 25000, "required_transition_schema_version": 2,
            "observation_dim": 106, "action_dim": 3,
            "initial_chain_sha256": SOURCE_CHAIN_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": MAX_AUDIT_GENERATIONS, "max_total_bytes": MAX_AUDIT_BYTES,
            "max_frame_bytes": MAX_AUDIT_FRAME_BYTES,
            "continuation_admission_sha256": boundary.source_proof_sha256,
            "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "initial_actual_sample_counter": 55022,
            "legacy_bootstrap_only": False,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        self._validate_cached_admission()
        if type(hello) is not SessionHello:
            raise _error("v9 requires an exact typed session hello")
        for actual, expected in (
            (hello.run_id, RUN_ID), (hello.lineage_id, LINEAGE_ID),
            (hello.continuation_identity_sha256, IDENTITY_SHA256),
            (hello.parent_checkpoint_sha256, PARENT_CHECKPOINT_SHA256),
            (hello.next_transition_id, SOURCE_TRANSITION_ID + 1),
            (hello.observation_dim, 106), (hello.action_dim, 3),
            (hello.checkpoint_schema_version, 2), (hello.learner_schema_version, 1),
            (hello.replay_schema_version, 2), (chain_anchor_sha256, SOURCE_CHAIN_SHA256),
        ):
            if type(actual) is not type(expected) or actual != expected:
                raise _error("v9 hello/range/identity mismatch")
        if tuple(hello.reward_components) != REWARD_COMPONENTS:
            raise _error("v9 reward component schema mismatch")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, SOURCE_CHAIN_SHA256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": SOURCE_TRANSITION_ID + 1,
            "ending_transition_id": ENDING_TRANSITION_ID,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import (
            TargetTruncationLearningTransitionAuditPolicy,
        )

        self.validate_hello(hello, SOURCE_CHAIN_SHA256)
        # Shared validation authenticates hashes, schema2,106/3 vectors, reward
        # components, collector watermark and the25k bound based on THIS hello.
        TargetTruncationLearningTransitionAuditPolicy().validate_transition(record, hello)
        if record.collector_session_id != RUN_ID:
            raise _error("v9 transition is from another collector run")


def verify_grouped_full_continuation_transition_audit(
    root: str | Path, *, admitted: AdmittedIncidentContinuation, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Reuse the full shared WAL verifier with ONLY the exact admitted v9 policy."""
    from tmrl_speedrun.bounded_transition_audit import _verify_transition_audit

    return _verify_transition_audit(
        root, policy=GroupedFullContinuationTransitionAuditPolicy(admitted=admitted),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )
