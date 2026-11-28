"""Distinct authenticated 25k successor window, never a historical v9 relabel."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.reward import REWARD_COMPONENTS

if TYPE_CHECKING:
    from tmrl_speedrun.bounded_transition_audit import AuditRetentionPolicy, BoundedTransitionAudit
    from tmrl_speedrun.qrsac_grouped_collector_continuation import (
        GroupedCollectorContinuationBoundary,
    )
    from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import (
        AdmittedSuccessorContinuation,
        HistoricalSuccessorAuditToken,
    )

AUDIT_METADATA_FILENAME = "bounded-transition-audit-v10.json"
AUDIT_RETENTION_KIND = "bounded_grouped_successor_transition_retention_v10"
AUDIT_KIND = "bounded_grouped_successor_transition_audit_v10"
LONG_DOSE_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v12.json"
LONG_DOSE_AUDIT_RETENTION_KIND = "bounded_grouped_successor_long_dose_transition_retention_v12"
LONG_DOSE_AUDIT_KIND = "bounded_grouped_successor_long_dose_transition_audit_v12"
LONG_DOSE_TRANSITIONS = 250000
LONG_DOSE_GATES = (25000, 50000, 100000, 150000, 200000, 250000)
LONG_DOSE_MAX_BYTES = 2 * 1024 * 1024 * 1024
LONG_DOSE_MAX_GENERATIONS = 256


def _error(message: str) -> ValueError:
    from tmrl_speedrun.bounded_transition_audit import BoundedTransitionAuditError

    return BoundedTransitionAuditError(message)


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedSuccessorTransitionAuditPolicy:
    admitted: AdmittedSuccessorContinuation | HistoricalSuccessorAuditToken
    max_new_transitions: int = 25000
    required_transition_schema_version: int = 2
    observation_dim: int = 106
    _validated_admitted: AdmittedSuccessorContinuation | HistoricalSuccessorAuditToken = field(
        init=False, repr=False, compare=False,
    )
    _boundary: GroupedCollectorContinuationBoundary = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as admission
        from tmrl_speedrun.qrsac_grouped_collector_continuation import (
            GroupedCollectorContinuationBoundary,
        )

        for actual, expected in (
            (self.max_new_transitions, 25000),
            (self.required_transition_schema_version, 2), (self.observation_dim, 106),
        ):
            if type(actual) is not int or actual != expected:
                raise _error("successor requires bounded25000/schema2/106")
        if hasattr(self, "_validated_admitted"):
            self._validate_cached_admission()
            return
        if type(self.admitted) is admission.AdmittedSuccessorContinuation:
            content = admission.validate_admitted_token(self.admitted)
        elif type(self.admitted) is admission.HistoricalSuccessorAuditToken:
            content = admission.validate_historical_audit_token(self.admitted)
        else:
            raise _error("successor requires its exact independently admitted token")
        target = content["target"]
        boundary = self.admitted.collector_boundary
        if (
            content["kind"] != admission.KIND
            or type(target["new_transitions"]) is not int
            or target["new_transitions"] != 25000
            or target["evaluation_gate_relative_steps"] != [5000, 10000, 25000]
            or target["next_transition_id"] != boundary.source_transition_id + 1
            or target["ending_transition_id"] != boundary.source_transition_id + 25000
            or target["ending_training_updates"] != boundary.source_training_updates + 25000
            or type(boundary) is not GroupedCollectorContinuationBoundary
            or boundary.source_proof_kind != admission.KIND
        ):
            raise _error("successor admitted dose/range/gates mismatch")
        object.__setattr__(self, "_validated_admitted", self.admitted)
        object.__setattr__(self, "_boundary", boundary)

    def _validate_cached_admission(self) -> None:
        if self.admitted is not self._validated_admitted:
            raise _error("successor sealed token was replaced after validation")

    def to_payload(self) -> dict[str, Any]:
        self._validate_cached_admission()
        source = self._boundary
        return {
            "schema_version": 10, "kind": AUDIT_RETENTION_KIND,
            "max_new_transitions": 25000, "required_transition_schema_version": 2,
            "observation_dim": 106, "action_dim": 3,
            "initial_chain_sha256": source.source_transition_sha256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64, "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
            "continuation_admission_sha256": source.source_proof_sha256,
            "source_checkpoint_sha256": source.source_checkpoint_sha256,
            "initial_actual_sample_counter": source.actual_sample_counter,
            "legacy_bootstrap_only": False,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        self._validate_cached_admission()
        if type(hello) is not SessionHello:
            raise _error("successor requires an exact typed session hello")
        source = self._boundary
        for actual, expected in (
            (hello.run_id, source.target_run_id), (hello.lineage_id, source.source_lineage_id),
            (hello.continuation_identity_sha256, source.identity_sha256),
            (hello.parent_checkpoint_sha256, source.original_parent_checkpoint_sha256),
            (hello.next_transition_id, source.source_transition_id + 1),
            (hello.observation_dim, 106), (hello.action_dim, 3),
            (hello.checkpoint_schema_version, 2), (hello.learner_schema_version, 1),
            (hello.replay_schema_version, 2),
            (chain_anchor_sha256, source.source_transition_sha256),
        ):
            if type(actual) is not type(expected) or actual != expected:
                raise _error("successor hello/range/identity mismatch")
        if tuple(hello.reward_components) != REWARD_COMPONENTS:
            raise _error("successor reward component schema mismatch")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        source = self._boundary
        self.validate_hello(hello, source.source_transition_sha256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": source.source_transition_id + 1,
            "ending_transition_id": source.source_transition_id + 25000,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import (
            TargetTruncationLearningTransitionAuditPolicy,
        )

        self.validate_hello(hello, self._boundary.source_transition_sha256)
        # The exact existing shared policy checks content hash, schema2, finite
        # dimensions/rewards, collector watermark and THIS hello's 25k range.
        TargetTruncationLearningTransitionAuditPolicy().validate_transition(record, hello)
        if record.collector_session_id != self._boundary.target_run_id:
            raise _error("successor transition belongs to another collector run")


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedSuccessorLongDoseTransitionAuditPolicy(GroupedSuccessorTransitionAuditPolicy):
    """Explicit schema4-admitted 250k custody, never a widened historical v10."""

    max_new_transitions: int = LONG_DOSE_TRANSITIONS

    def __post_init__(self) -> None:
        from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as admission
        from tmrl_speedrun.qrsac_grouped_collector_continuation import (
            GroupedCollectorContinuationBoundary,
        )

        for actual, expected in (
            (self.max_new_transitions, LONG_DOSE_TRANSITIONS),
            (self.required_transition_schema_version, 2), (self.observation_dim, 106),
        ):
            if type(actual) is not int or actual != expected:
                raise _error("long dose requires bounded250000/schema2/106")
        if hasattr(self, "_validated_admitted"):
            self._validate_cached_admission()
            return
        if type(self.admitted) is not admission.AdmittedSuccessorContinuation:
            raise _error("long dose requires its exact independently admitted token")
        content = admission.validate_admitted_token(self.admitted)
        boundary = self.admitted.collector_boundary
        target = content["target"]
        if (
            type(content.get("schema_version")) is not int
            or content["schema_version"] != 4
            or content["kind"] != admission.KIND
            or admission.source_evidence_schema_version(content) not in {2, 3}
            or admission.transition_budget_for_content(content) != LONG_DOSE_TRANSITIONS
            or tuple(admission.evaluation_gates_for_content(content)) != LONG_DOSE_GATES
            or admission.retention_limits_for_content(content)
            != (LONG_DOSE_MAX_BYTES, LONG_DOSE_MAX_GENERATIONS)
            or type(target["new_transitions"]) is not int
            or target["new_transitions"] != LONG_DOSE_TRANSITIONS
            or target["evaluation_gate_relative_steps"] != list(LONG_DOSE_GATES)
            or target["next_transition_id"] != boundary.source_transition_id + 1
            or target["ending_transition_id"]
            != boundary.source_transition_id + LONG_DOSE_TRANSITIONS
            or target["ending_training_updates"]
            != boundary.source_training_updates + LONG_DOSE_TRANSITIONS
            or type(boundary) is not GroupedCollectorContinuationBoundary
            or boundary.source_proof_kind != admission.KIND
            or boundary.grouped_custody_max_total_bytes != 8 * 1024 * 1024 * 1024
            or boundary.bounded_dose_provenance != canonical_json_bytes({
                key: content[key]
                for key in ("schema_version", "source_evidence_schema_version", "long_dose")
            })
        ):
            raise _error("long dose admitted schema/dose/range/gates/retention mismatch")
        object.__setattr__(self, "_validated_admitted", self.admitted)
        object.__setattr__(self, "_boundary", boundary)

    def to_payload(self) -> dict[str, Any]:
        return {
            **GroupedSuccessorTransitionAuditPolicy.to_payload(self),
            "schema_version": 12, "kind": LONG_DOSE_AUDIT_RETENTION_KIND,
            "max_new_transitions": LONG_DOSE_TRANSITIONS,
            "max_generations": LONG_DOSE_MAX_GENERATIONS,
            "max_total_bytes": LONG_DOSE_MAX_BYTES,
            "continuation_admission_schema_version": 4,
        }

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        source = self._boundary
        self.validate_hello(hello, source.source_transition_sha256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": source.source_transition_id + 1,
            "ending_transition_id": source.source_transition_id + LONG_DOSE_TRANSITIONS,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record

        self.validate_hello(hello, self._boundary.source_transition_sha256)
        validate_bounded_transition_record(
            record, hello, max_new_transitions=LONG_DOSE_TRANSITIONS,
            observation_dim=106, required_transition_schema_version=2,
        )
        if record.collector_session_id != self._boundary.target_run_id:
            raise _error("long dose transition belongs to another collector run")


def verify_grouped_successor_long_dose_transition_audit(
    root: str | Path, *, admitted: AdmittedSuccessorContinuation, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Verify v12 under its independent schema4 receipt and exact larger bounds."""
    from tmrl_speedrun.bounded_transition_audit import _verify_transition_audit

    return _verify_transition_audit(
        root, policy=GroupedSuccessorLongDoseTransitionAuditPolicy(admitted=admitted),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_grouped_successor_transition_audit(
    root: str | Path, *, admitted: AdmittedSuccessorContinuation | HistoricalSuccessorAuditToken,
    expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Run the unchanged shared complete WAL proof under this exact new policy."""
    from tmrl_speedrun.bounded_transition_audit import _verify_transition_audit
    from tmrl_speedrun.grouped_continuation_runtime import transition_audit_policy
    from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import (
        HistoricalSuccessorAuditToken,
    )

    policy: AuditRetentionPolicy
    if isinstance(admitted, HistoricalSuccessorAuditToken):
        policy = GroupedSuccessorTransitionAuditPolicy(admitted=admitted)
    else:
        policy = transition_audit_policy(admitted)

    return _verify_transition_audit(
        root, policy=policy,
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )
