"""Read-only proof of one retained 5000-row geometry-preview transition stream.

Retention preserves already-fsynced generation files, not a second action-path journal.
The canonical record hash and authenticated-session source admission are verified by the
existing protocol. This proof does not independently re-decode network HMAC exchanges,
authenticate raw telemetry, or authorize a checkpoint, promotion, or continuation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.critic_lr_validation import (
    CRITIC_LR_METADATA_FILENAME,
    CriticLRTransitionAuditPolicy,
)
from tmrl_speedrun.crossq_validation import CROSSQ_METADATA_FILENAME, CrossQTransitionAuditPolicy
from tmrl_speedrun.fixed_source_temperature_validation import (
    FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME,
    FixedSourceTemperatureTransitionAuditPolicy,
)
from tmrl_speedrun.full_state_fixed_source_temperature_validation import (
    FULL_STATE_FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME,
    FullStateFixedSourceTemperatureTransitionAuditPolicy,
)
from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
    AUDIT_KIND as GROUPED_CONTINUATION_AUDIT_KIND,
)
from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
    AUDIT_METADATA_FILENAME as GROUPED_CONTINUATION_AUDIT_METADATA_FILENAME,
)
from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
    GroupedFullContinuationTransitionAuditPolicy,
)
from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
    AUDIT_KIND as GROUPED_SUCCESSOR_AUDIT_KIND,
)
from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
    AUDIT_METADATA_FILENAME as GROUPED_SUCCESSOR_AUDIT_METADATA_FILENAME,
)
from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
    LONG_DOSE_AUDIT_KIND,
    LONG_DOSE_AUDIT_METADATA_FILENAME,
    LONG_DOSE_MAX_BYTES,
    LONG_DOSE_MAX_GENERATIONS,
    GroupedSuccessorLongDoseTransitionAuditPolicy,
    GroupedSuccessorTransitionAuditPolicy,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.soft_return_pair_validation import (
    SOFT_RETURN_PAIR_METADATA_FILENAME,
    SoftReturnPairTransitionAuditPolicy,
)

AUDIT_METADATA_FILENAME = "bounded-transition-audit.json"
AUDIT_RETENTION_KIND = "bounded_geometry_preview_transition_retention_v1"
LEARNING_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v2.json"
LEARNING_AUDIT_RETENTION_KIND = "bounded_geometry_preview_transition_retention_v2"
GEOMETRY_LEARNING_GATES = (5000, 10000, 25000)
GEOMETRY_LEARNING_SOURCE_SHA256 = (
    "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
)
REFERENCE_PENALTY_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v3.json"
REFERENCE_PENALTY_AUDIT_RETENTION_KIND = "bounded_reference_penalty_transition_retention_v3"
REFERENCE_PENALTY_LEARNING_GATES = (5000, 10000, 25000)
REFERENCE_PENALTY_SOURCE_SHA256 = (
    "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
)
REFERENCE_PENALTY_SOURCE_CHAIN_SHA256 = (
    "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4"
)
TARGET_TRUNCATION_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v4.json"
TARGET_TRUNCATION_AUDIT_RETENTION_KIND = "bounded_target_truncation_transition_retention_v4"
TARGET_TRUNCATION_LEARNING_GATES = (5000, 10000, 25000)
TARGET_TRUNCATION_SOURCE_SHA256 = REFERENCE_PENALTY_SOURCE_SHA256
TARGET_TRUNCATION_SOURCE_CHAIN_SHA256 = REFERENCE_PENALTY_SOURCE_CHAIN_SHA256
TARGET_ENTROPY_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v11.json"
TARGET_ENTROPY_AUDIT_RETENTION_KIND = "bounded_target_entropy_transition_retention_v11"
TARGET_ENTROPY_LEARNING_GATES = (5000, 10000, 25000)
TARGET_ENTROPY_SOURCE_SHA256 = (
    "c78b1ea99599a5ed79cb669627eed820b2d210adc218617adc89ed27a183817a"
)
TARGET_ENTROPY_SOURCE_CHAIN_SHA256 = (
    "2588435bbb74a61df9e7452959dce8b862d31c39b47986cf868f645e332cf392"
)
TARGET_ENTROPY_RUN_PREFIX = "tmrl-qrsac-target-entropy-v1-"
TARGET_ENTROPY_LINEAGE = "tmrl-qrsac-target-entropy-v1-lineage-v1"
TARGET_TRUNCATION_MIDPOINT_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v5.json"
TARGET_TRUNCATION_MIDPOINT_AUDIT_RETENTION_KIND = (
    "bounded_target_truncation_midpoint_transition_retention_v5"
)
TARGET_TRUNCATION_MIDPOINT_GATES = (5000, 10000)
TARGET_TRUNCATION_MIDPOINT_RUN_PREFIX = "tmrl-qrsac-target-truncation-midpoint-v1-"
TARGET_TRUNCATION_MIDPOINT_LINEAGE = "tmrl-qrsac-target-truncation-v1-lineage-v1"
PERSISTENCE_VALIDATION_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v6.json"
PERSISTENCE_VALIDATION_AUDIT_RETENTION_KIND = (
    "bounded_persistence_validation_transition_retention_v6"
)
PERSISTENCE_VALIDATION_GATES = (5000,)
PERSISTENCE_VALIDATION_RUN_PREFIX = "tmrl-qrsac-persistence-validation-v1-"
PERSISTENCE_VALIDATION_LINEAGE = TARGET_TRUNCATION_MIDPOINT_LINEAGE
PERSISTENCE_VALIDATION_SOURCE_SHA256 = TARGET_TRUNCATION_SOURCE_SHA256
PERSISTENCE_VALIDATION_SOURCE_CHAIN_SHA256 = TARGET_TRUNCATION_SOURCE_CHAIN_SHA256
PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v7.json"
PERSISTENCE_LEARNING_VALIDATION_AUDIT_RETENTION_KIND = (
    "bounded_persistence_learning_validation_transition_retention_v7"
)
PERSISTENCE_LEARNING_VALIDATION_GATES = (5000, 10000, 25000)
PERSISTENCE_LEARNING_VALIDATION_RUN_PREFIX = "tmrl-qrsac-persistence-learning-validation-v1-"
PERSISTENCE_LEARNING_VALIDATION_LINEAGE = TARGET_TRUNCATION_MIDPOINT_LINEAGE
GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME = "bounded-transition-audit-v8.json"
GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_RETENTION_KIND = (
    "bounded_grouped_persistence_learning_validation_transition_retention_v8"
)
GROUPED_PERSISTENCE_LEARNING_VALIDATION_GATES = (5000, 10000, 25000)
GROUPED_PERSISTENCE_LEARNING_VALIDATION_RUN_PREFIX = (
    "tmrl-qrsac-grouped-persistence-learning-validation-v1-"
)
GROUPED_PERSISTENCE_LEARNING_VALIDATION_LINEAGE = TARGET_TRUNCATION_MIDPOINT_LINEAGE
ZERO_CHAIN_SHA256 = "0" * 64
MAX_AUDIT_GENERATIONS = 64
MAX_AUDIT_BYTES = 512 * 1024 * 1024
MAX_AUDIT_FRAME_BYTES = 64 * 1024


class BoundedTransitionAuditError(ValueError):
    """Retention admission or the complete bounded evidence is ambiguous/invalid."""


def _same(actual: Any, expected: Any, label: str) -> None:
    if canonical_json_bytes(actual) != canonical_json_bytes(expected):
        raise BoundedTransitionAuditError(f"bounded transition audit {label} mismatch")


def _sha(value: str, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise BoundedTransitionAuditError(f"invalid {label} SHA-256")
    return value


def validate_bounded_transition_record(
    record: TransitionRecord, hello: SessionHello, *, max_new_transitions: int,
    observation_dim: int, required_transition_schema_version: int = 2,
) -> None:
    """Shared record shape/hash validation, with an already-admitted exact window.

    This does not select a retention policy or grant a larger byte budget. Schema2
    is the current finish-authenticated protocol; custody v12 does not change it.
    """
    if (
        type(record) is not TransitionRecord or type(hello) is not SessionHello
        or type(max_new_transitions) is not int or max_new_transitions <= 0
        or type(observation_dim) is not int or observation_dim <= 0
        or type(required_transition_schema_version) is not int
        or required_transition_schema_version != 2
    ):
        raise BoundedTransitionAuditError("bounded transition requires typed schema2 contract")
    record.verify_content_hash()
    if (
        type(record.schema_version) is not int
        or record.schema_version != required_transition_schema_version
        or not hello.next_transition_id <= record.transition_id
        < hello.next_transition_id + max_new_transitions
        or len(record.observation) != observation_dim
        or len(record.next_observation) != observation_dim
        or len(record.replay_action) != 3
        or set(record.reward_components) != set(hello.reward_components)
        or record.collector.environment_steps != record.transition_id
    ):
        raise BoundedTransitionAuditError(
            "retained transition violates admitted window/schema2/dimensions"
        )


@dataclass(frozen=True, slots=True)
class BoundedTransitionAuditPolicy:
    max_new_transitions: int = 5000
    required_transition_schema_version: int = 2
    observation_dim: int = 112

    def __post_init__(self) -> None:
        for value, expected in (
            (self.max_new_transitions, 5000),
            (self.required_transition_schema_version, 2),
            (self.observation_dim, 112),
        ):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError(
                    "only explicit 5000/schema2/112 retention is valid"
                )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": AUDIT_RETENTION_KIND,
            "max_new_transitions": 5000,
            "required_transition_schema_version": 2,
            "observation_dim": 112,
            "action_dim": 3,
            "initial_chain_sha256": ZERO_CHAIN_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": MAX_AUDIT_GENERATIONS,
            "max_total_bytes": MAX_AUDIT_BYTES,
            "max_frame_bytes": MAX_AUDIT_FRAME_BYTES,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        if (
            type(hello) is not SessionHello
            or type(hello.observation_dim) is not int
            or (
                hello.observation_dim != 112
                or type(hello.action_dim) is not int
                or hello.action_dim != 3
                or tuple(hello.reward_components) != REWARD_COMPONENTS
                or chain_anchor_sha256 != ZERO_CHAIN_SHA256
            )
        ):
            raise BoundedTransitionAuditError(
                "retention requires initial112/3/ZERO session admission"
            )

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        # Role is deliberately absent: Windows and WSL declare the identical contract.
        return {
            **self.to_payload(),
            "run_id": hello.run_id,
            "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": hello.next_transition_id,
            "ending_transition_id": hello.next_transition_id + 4999,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        record.verify_content_hash()
        if (
            type(record) is not TransitionRecord
            or type(record.schema_version) is not int
            or (
                record.schema_version != 2
                or not hello.next_transition_id
                <= record.transition_id
                < hello.next_transition_id + 5000
                or len(record.observation) != 112
                or len(record.next_observation) != 112
                or len(record.replay_action) != 3
                or set(record.reward_components) != set(hello.reward_components)
                or record.collector.environment_steps != record.transition_id
            )
        ):
            raise BoundedTransitionAuditError(
                "retained transition violates schema/dimension/5000 bound"
            )


@dataclass(frozen=True, slots=True)
class GeometryPreviewLearningTransitionAuditPolicy:
    """Distinct prospective25k policy; never reinterpret the original5k sidecar."""

    max_new_transitions: int = 25000
    required_transition_schema_version: int = 2
    observation_dim: int = 112

    def __post_init__(self) -> None:
        for value, expected in ((self.max_new_transitions, 25000),
                                (self.required_transition_schema_version, 2),
                                (self.observation_dim, 112)):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError("only fixed25000/schema2/112 retention is valid")

    def to_payload(self) -> dict[str, Any]:
        return {**BoundedTransitionAuditPolicy().to_payload(), "schema_version": 2,
                "kind": LEARNING_AUDIT_RETENTION_KIND, "max_new_transitions": 25000}

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        BoundedTransitionAuditPolicy().validate_hello(hello, chain_anchor_sha256)
        if (hello.parent_checkpoint_sha256 != GEOMETRY_LEARNING_SOURCE_SHA256
                or type(hello.next_transition_id) is not int
                or hello.next_transition_id != 1280478):
            raise BoundedTransitionAuditError("25k retention requires immutable397b/start1280478")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        return {**self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
                "continuation_identity_sha256": hello.continuation_identity_sha256,
                "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
                "starting_transition_id": hello.next_transition_id,
                "ending_transition_id": hello.next_transition_id + 24999,
                "reward_components": list(hello.reward_components)}

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        record.verify_content_hash()
        if (type(record) is not TransitionRecord or type(record.schema_version) is not int
                or record.schema_version != 2
                or not hello.next_transition_id <= record.transition_id
                < hello.next_transition_id + 25000
                or len(record.observation) != 112 or len(record.next_observation) != 112
                or len(record.replay_action) != 3
                or set(record.reward_components) != set(hello.reward_components)
                or record.collector.environment_steps != record.transition_id):
            raise BoundedTransitionAuditError("retained transition violates fixed25k/schema2/112")


@dataclass(frozen=True, slots=True)
class ReferencePenaltyLearningTransitionAuditPolicy:
    """One fixed106/25k window continuing the real397b chain, never a ZERO migration."""

    max_new_transitions: int = 25000
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        for value, expected in ((self.max_new_transitions, 25000),
                                (self.required_transition_schema_version, 2),
                                (self.observation_dim, 106)):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError("only fixed25000/schema2/106 retention is valid")

    def to_payload(self) -> dict[str, Any]:
        return {
            **BoundedTransitionAuditPolicy().to_payload(), "schema_version": 3,
            "kind": REFERENCE_PENALTY_AUDIT_RETENTION_KIND, "max_new_transitions": 25000,
            "observation_dim": 106, "initial_chain_sha256": REFERENCE_PENALTY_SOURCE_CHAIN_SHA256,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        if (type(hello) is not SessionHello or type(hello.observation_dim) is not int
                or hello.observation_dim != 106 or type(hello.action_dim) is not int
                or hello.action_dim != 3 or tuple(hello.reward_components) != REWARD_COMPONENTS
                or type(hello.next_transition_id) is not int or hello.next_transition_id != 1280478
                or hello.parent_checkpoint_sha256 != REFERENCE_PENALTY_SOURCE_SHA256
                or chain_anchor_sha256 != REFERENCE_PENALTY_SOURCE_CHAIN_SHA256):
            raise BoundedTransitionAuditError("reference penalty requires106/397b/start/realchain")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, REFERENCE_PENALTY_SOURCE_CHAIN_SHA256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": hello.next_transition_id,
            "ending_transition_id": hello.next_transition_id + 24999,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        record.verify_content_hash()
        if (type(record) is not TransitionRecord or type(record.schema_version) is not int
                or record.schema_version != 2
                or not hello.next_transition_id <= record.transition_id
                < hello.next_transition_id + 25000
                or len(record.observation) != 106 or len(record.next_observation) != 106
                or len(record.replay_action) != 3
                or set(record.reward_components) != set(hello.reward_components)
                or record.collector.environment_steps != record.transition_id):
            raise BoundedTransitionAuditError("retained transition violates fixed25k/schema2/106")


@dataclass(frozen=True, slots=True)
class TargetTruncationLearningTransitionAuditPolicy:
    """Distinct v4 custody for one fixed106/25k drop-only FULL397b continuation."""

    max_new_transitions: int = 25000
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        for value, expected in ((self.max_new_transitions, 25000),
                                (self.required_transition_schema_version, 2),
                                (self.observation_dim, 106)):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError(
                    "only fixed25000/schema2/106 v4 retention is valid"
                )

    def to_payload(self) -> dict[str, Any]:
        return {
            **BoundedTransitionAuditPolicy().to_payload(), "schema_version": 4,
            "kind": TARGET_TRUNCATION_AUDIT_RETENTION_KIND, "max_new_transitions": 25000,
            "observation_dim": 106, "initial_chain_sha256": TARGET_TRUNCATION_SOURCE_CHAIN_SHA256,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        if (type(hello) is not SessionHello or type(hello.observation_dim) is not int
                or hello.observation_dim != 106 or type(hello.action_dim) is not int
                or hello.action_dim != 3 or tuple(hello.reward_components) != REWARD_COMPONENTS
                or type(hello.next_transition_id) is not int or hello.next_transition_id != 1280478
                or hello.parent_checkpoint_sha256 != TARGET_TRUNCATION_SOURCE_SHA256
                or chain_anchor_sha256 != TARGET_TRUNCATION_SOURCE_CHAIN_SHA256):
            raise BoundedTransitionAuditError("target truncation requires106/397b/start/realchain")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, TARGET_TRUNCATION_SOURCE_CHAIN_SHA256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": hello.next_transition_id,
            "ending_transition_id": hello.next_transition_id + 24999,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        record.verify_content_hash()
        if (type(record) is not TransitionRecord or type(record.schema_version) is not int
                or record.schema_version != 2
                or not hello.next_transition_id <= record.transition_id
                < hello.next_transition_id + 25000
                or len(record.observation) != 106 or len(record.next_observation) != 106
                or len(record.replay_action) != 3
                or set(record.reward_components) != set(hello.reward_components)
                or record.collector.environment_steps != record.transition_id):
            raise BoundedTransitionAuditError(
                "retained transition violates v4 fixed25k/schema2/106"
            )


@dataclass(frozen=True, slots=True)
class TargetEntropyLearningTransitionAuditPolicy(TargetTruncationLearningTransitionAuditPolicy):
    """Distinct prospective v11 evidence for the entropy-only FULLc78 branch."""

    def to_payload(self) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.to_payload(self),
            "schema_version": 11, "kind": TARGET_ENTROPY_AUDIT_RETENTION_KIND,
            "initial_chain_sha256": TARGET_ENTROPY_SOURCE_CHAIN_SHA256,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        if (type(hello) is not SessionHello or type(hello.observation_dim) is not int
                or hello.observation_dim != 106 or type(hello.action_dim) is not int
                or hello.action_dim != 3 or tuple(hello.reward_components) != REWARD_COMPONENTS
                or type(hello.next_transition_id) is not int or hello.next_transition_id != 1323992
                or hello.parent_checkpoint_sha256 != TARGET_ENTROPY_SOURCE_SHA256
                or chain_anchor_sha256 != TARGET_ENTROPY_SOURCE_CHAIN_SHA256):
            raise BoundedTransitionAuditError("target entropy requires106/c78/start/realchain")
        validate_target_entropy_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, TARGET_ENTROPY_SOURCE_CHAIN_SHA256)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": hello.next_transition_id,
            "ending_transition_id": hello.next_transition_id + 24999,
            "reward_components": list(hello.reward_components),
        }


@dataclass(frozen=True, slots=True)
class TargetTruncationMidpointTransitionAuditPolicy(TargetTruncationLearningTransitionAuditPolicy):
    """Separate prospective10k custody; historical25k gates remain evaluation-only."""

    max_new_transitions: int = 10000

    def __post_init__(self) -> None:
        for value, expected in ((self.max_new_transitions, 10000),
                                (self.required_transition_schema_version, 2),
                                (self.observation_dim, 106)):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError(
                    "only fixed10000/schema2/106 v5 retention is valid"
                )

    def to_payload(self) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.to_payload(self),
            "schema_version": 5, "kind": TARGET_TRUNCATION_MIDPOINT_AUDIT_RETENTION_KIND,
            "max_new_transitions": 10000,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_hello(
            self, hello, chain_anchor_sha256,
        )
        validate_target_truncation_midpoint_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.declaration(self, hello),
            "ending_transition_id": hello.next_transition_id + 9999,
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_transition(self, record, hello)
        if record.transition_id >= hello.next_transition_id + 10000:
            raise BoundedTransitionAuditError(
                "retained transition violates v5 fixed10k/schema2/106"
            )


@dataclass(frozen=True, slots=True)
class PersistenceValidationTransitionAuditPolicy(TargetTruncationLearningTransitionAuditPolicy):
    """Fresh5k persistence experiment, never relabel historical10k/25k evidence."""

    max_new_transitions: int = 5000

    def __post_init__(self) -> None:
        for value, expected in ((self.max_new_transitions, 5000),
                                (self.required_transition_schema_version, 2),
                                (self.observation_dim, 106)):
            if type(value) is not int or value != expected:
                raise BoundedTransitionAuditError(
                    "only fixed5000/schema2/106 v6 retention is valid"
                )

    def to_payload(self) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.to_payload(self),
            "schema_version": 6, "kind": PERSISTENCE_VALIDATION_AUDIT_RETENTION_KIND,
            "max_new_transitions": 5000,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_hello(
            self, hello, chain_anchor_sha256,
        )
        validate_persistence_validation_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.declaration(self, hello),
            "ending_transition_id": hello.next_transition_id + 4999,
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_transition(self, record, hello)
        if record.transition_id >= hello.next_transition_id + 5000:
            raise BoundedTransitionAuditError("retained transition violates v6 fixed5k/schema2/106")


@dataclass(frozen=True, slots=True)
class PersistenceLearningValidationTransitionAuditPolicy(
    TargetTruncationLearningTransitionAuditPolicy,
):
    """Distinct fresh25k persistence dose; historical5k custody stays immutable."""

    def to_payload(self) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.to_payload(self),
            "schema_version": 7,
            "kind": PERSISTENCE_LEARNING_VALIDATION_AUDIT_RETENTION_KIND,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_hello(
            self, hello, chain_anchor_sha256,
        )
        validate_persistence_learning_validation_run(hello.run_id, hello.lineage_id)


@dataclass(frozen=True, slots=True)
class GroupedPersistenceLearningValidationTransitionAuditPolicy(
    TargetTruncationLearningTransitionAuditPolicy,
):
    """Explicit v8 physical-grouped custody; v6/v7 evidence is never relabeled."""

    def to_payload(self) -> dict[str, Any]:
        return {
            **TargetTruncationLearningTransitionAuditPolicy.to_payload(self),
            "schema_version": 8,
            "kind": GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_RETENTION_KIND,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        TargetTruncationLearningTransitionAuditPolicy.validate_hello(
            self, hello, chain_anchor_sha256,
        )
        validate_grouped_persistence_learning_validation_run(hello.run_id, hello.lineage_id)


AuditRetentionPolicy = (
    BoundedTransitionAuditPolicy | GeometryPreviewLearningTransitionAuditPolicy
    | ReferencePenaltyLearningTransitionAuditPolicy
    | TargetTruncationLearningTransitionAuditPolicy
    | TargetEntropyLearningTransitionAuditPolicy
    | TargetTruncationMidpointTransitionAuditPolicy
    | PersistenceValidationTransitionAuditPolicy
    | PersistenceLearningValidationTransitionAuditPolicy
    | GroupedPersistenceLearningValidationTransitionAuditPolicy
    | GroupedFullContinuationTransitionAuditPolicy
    | GroupedSuccessorTransitionAuditPolicy
    | GroupedSuccessorLongDoseTransitionAuditPolicy
    | SoftReturnPairTransitionAuditPolicy
    | FixedSourceTemperatureTransitionAuditPolicy
    | FullStateFixedSourceTemperatureTransitionAuditPolicy
    | CriticLRTransitionAuditPolicy
    | CrossQTransitionAuditPolicy
)


def validate_target_entropy_run(run_id: str, lineage_id: str) -> None:
    if (type(run_id) is not str or not run_id.startswith(TARGET_ENTROPY_RUN_PREFIX)
            or len(run_id) <= len(TARGET_ENTROPY_RUN_PREFIX)
            or lineage_id != TARGET_ENTROPY_LINEAGE):
        raise BoundedTransitionAuditError("target entropy requires its fresh run and lineage")


def validate_target_truncation_midpoint_run(run_id: str, lineage_id: str) -> None:
    if (type(run_id) is not str or not run_id.startswith(TARGET_TRUNCATION_MIDPOINT_RUN_PREFIX)
            or len(run_id) <= len(TARGET_TRUNCATION_MIDPOINT_RUN_PREFIX)
            or lineage_id != TARGET_TRUNCATION_MIDPOINT_LINEAGE):
        raise BoundedTransitionAuditError("midpoint requires distinct new run and original lineage")


def validate_persistence_validation_run(run_id: str, lineage_id: str) -> None:
    if (type(run_id) is not str or not run_id.startswith(PERSISTENCE_VALIDATION_RUN_PREFIX)
            or len(run_id) <= len(PERSISTENCE_VALIDATION_RUN_PREFIX)
            or lineage_id != PERSISTENCE_VALIDATION_LINEAGE):
        raise BoundedTransitionAuditError("persistence requires new run and original lineage")


def validate_persistence_learning_validation_run(run_id: str, lineage_id: str) -> None:
    prefix = PERSISTENCE_LEARNING_VALIDATION_RUN_PREFIX
    if (type(run_id) is not str or not run_id.startswith(prefix) or len(run_id) <= len(prefix)
            or lineage_id != PERSISTENCE_LEARNING_VALIDATION_LINEAGE):
        raise BoundedTransitionAuditError(
            "persistence learning requires distinct new run and original lineage"
        )


def validate_grouped_persistence_learning_validation_run(run_id: str, lineage_id: str) -> None:
    prefix = GROUPED_PERSISTENCE_LEARNING_VALIDATION_RUN_PREFIX
    if (type(run_id) is not str or not run_id.startswith(prefix) or len(run_id) <= len(prefix)
            or lineage_id != GROUPED_PERSISTENCE_LEARNING_VALIDATION_LINEAGE):
        raise BoundedTransitionAuditError(
            "grouped persistence learning requires distinct new run and original lineage"
        )


def audit_retention_metadata_filename(policy: AuditRetentionPolicy) -> str:
    if type(policy) is CriticLRTransitionAuditPolicy:
        return CRITIC_LR_METADATA_FILENAME
    if type(policy) is CrossQTransitionAuditPolicy:
        return CROSSQ_METADATA_FILENAME
    if type(policy) is FullStateFixedSourceTemperatureTransitionAuditPolicy:
        return FULL_STATE_FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME
    if type(policy) is FixedSourceTemperatureTransitionAuditPolicy:
        return FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME
    if type(policy) is SoftReturnPairTransitionAuditPolicy:
        return SOFT_RETURN_PAIR_METADATA_FILENAME
    if type(policy) is GroupedSuccessorLongDoseTransitionAuditPolicy:
        return LONG_DOSE_AUDIT_METADATA_FILENAME
    if type(policy) is BoundedTransitionAuditPolicy:
        return AUDIT_METADATA_FILENAME
    if type(policy) is GeometryPreviewLearningTransitionAuditPolicy:
        return LEARNING_AUDIT_METADATA_FILENAME
    if type(policy) is ReferencePenaltyLearningTransitionAuditPolicy:
        return REFERENCE_PENALTY_AUDIT_METADATA_FILENAME
    if type(policy) is TargetTruncationLearningTransitionAuditPolicy:
        return TARGET_TRUNCATION_AUDIT_METADATA_FILENAME
    if type(policy) is TargetEntropyLearningTransitionAuditPolicy:
        return TARGET_ENTROPY_AUDIT_METADATA_FILENAME
    if type(policy) is TargetTruncationMidpointTransitionAuditPolicy:
        return TARGET_TRUNCATION_MIDPOINT_AUDIT_METADATA_FILENAME
    if type(policy) is PersistenceValidationTransitionAuditPolicy:
        return PERSISTENCE_VALIDATION_AUDIT_METADATA_FILENAME
    if type(policy) is PersistenceLearningValidationTransitionAuditPolicy:
        return PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME
    if type(policy) is GroupedPersistenceLearningValidationTransitionAuditPolicy:
        return GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME
    if type(policy) is GroupedFullContinuationTransitionAuditPolicy:
        return GROUPED_CONTINUATION_AUDIT_METADATA_FILENAME
    if type(policy) is GroupedSuccessorTransitionAuditPolicy:
        return GROUPED_SUCCESSOR_AUDIT_METADATA_FILENAME
    raise BoundedTransitionAuditError("retention requires an exact supported typed policy")


def audit_retention_limits(policy: AuditRetentionPolicy) -> tuple[int, int]:
    """Select caps by exact validated policy type, never caller-supplied payload limits."""
    audit_retention_metadata_filename(policy)
    policy.__post_init__()
    if type(policy) is GroupedSuccessorLongDoseTransitionAuditPolicy:
        return LONG_DOSE_MAX_BYTES, LONG_DOSE_MAX_GENERATIONS
    return MAX_AUDIT_BYTES, MAX_AUDIT_GENERATIONS


def audit_retention_metadata(
    policy: AuditRetentionPolicy,
    hello: SessionHello,
    chain_anchor_sha256: str,
) -> dict[str, Any]:
    audit_retention_metadata_filename(policy)
    policy.__post_init__()
    policy.validate_hello(hello, chain_anchor_sha256)
    return {
        "schema_version": policy.to_payload()["schema_version"],
        "kind": policy.to_payload()["kind"],
        "policy": policy.to_payload(),
        "initial_hello": hello.to_payload(),
        "starting_transition_id": hello.next_transition_id,
        "initial_chain_sha256": policy.to_payload()["initial_chain_sha256"],
    }


def _json(raw: bytes) -> dict[str, Any]:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise BoundedTransitionAuditError("duplicate JSON key in retained evidence")
            result[key] = value
        return result

    def number(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise BoundedTransitionAuditError("non-finite JSON number in retained evidence")
        return parsed

    def constant(value: str) -> None:
        raise BoundedTransitionAuditError(f"invalid JSON constant {value}")

    try:
        value = json.loads(
            raw, object_pairs_hook=pairs, parse_float=number, parse_constant=constant
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BoundedTransitionAuditError("retained evidence is invalid JSON") from exc
    if type(value) is not dict:
        raise BoundedTransitionAuditError("retained evidence must be an object")
    return value


def load_audit_retention_metadata(
    root: Path,
    *,
    policy: AuditRetentionPolicy | None,
    hello: SessionHello,
) -> tuple[dict[str, Any] | None, str | None]:
    filenames = (AUDIT_METADATA_FILENAME, LEARNING_AUDIT_METADATA_FILENAME,
                 REFERENCE_PENALTY_AUDIT_METADATA_FILENAME,
                 TARGET_TRUNCATION_AUDIT_METADATA_FILENAME,
                 TARGET_ENTROPY_AUDIT_METADATA_FILENAME,
                 TARGET_TRUNCATION_MIDPOINT_AUDIT_METADATA_FILENAME,
                 PERSISTENCE_VALIDATION_AUDIT_METADATA_FILENAME,
                 PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME,
                 GROUPED_PERSISTENCE_LEARNING_VALIDATION_AUDIT_METADATA_FILENAME,
                 GROUPED_CONTINUATION_AUDIT_METADATA_FILENAME,
                 GROUPED_SUCCESSOR_AUDIT_METADATA_FILENAME,
                 LONG_DOSE_AUDIT_METADATA_FILENAME,
                 SOFT_RETURN_PAIR_METADATA_FILENAME,
                 FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME,
                 CROSSQ_METADATA_FILENAME,
                 FULL_STATE_FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME,
                 CRITIC_LR_METADATA_FILENAME)
    if policy is None:
        if any((root / name).exists() or (root / name).is_symlink() for name in filenames):
            raise BoundedTransitionAuditError(
                "retention metadata requires explicit identical opt-in"
            )
        return None, None
    filename = audit_retention_metadata_filename(policy)
    if any((root / name).exists() or (root / name).is_symlink()
           for name in filenames if name != filename):
        raise BoundedTransitionAuditError("conflicting retention policy sidecar")
    path = root / filename
    if path.is_symlink() or not path.is_file():
        raise BoundedTransitionAuditError("required retention metadata missing or aliased")
    raw = path.read_bytes()
    if len(raw) > MAX_AUDIT_FRAME_BYTES:
        raise BoundedTransitionAuditError("retention metadata exceeds bound")
    actual = _json(raw)
    _same(actual, audit_retention_metadata(
        policy, hello, policy.to_payload()["initial_chain_sha256"],
    ), "initial metadata")
    return actual, hashlib.sha256(raw).hexdigest()


def retention_status_payload(log: Any) -> dict[str, Any]:
    policy = getattr(log, "audit_retention", None)
    if policy is None:
        return {}
    filename = audit_retention_metadata_filename(policy)
    return {
        "bounded_transition_audit": policy.declaration(log.manifest.hello),
        "bounded_transition_audit_metadata": {
            "filename": filename,
            "role": log.manifest.hello.role,
            "sha256": _sha(log.audit_retention_metadata_sha256, "retention metadata"),
        },
    }


def bounded_transition_audit_invocation(
    *,
    config: ProjectConfig,
    retain: bool,
    required_schema: int | None,
    steps: int | None,
    resume: bool,
    conflicting_mode: bool = False,
) -> BoundedTransitionAuditPolicy | None:
    if type(retain) is not bool:
        raise BoundedTransitionAuditError("retention mode must be boolean")
    if not retain:
        if required_schema is not None:
            raise BoundedTransitionAuditError(
                "transition schema requirement needs retention opt-in"
            )
        return None
    if type(steps) is not int or steps != 5000:
        raise BoundedTransitionAuditError("retention is geometry-preview5000/schema2/fresh-only")
    _validate_geometry_retention_config(
        config=config, required_schema=required_schema, resume=resume,
        conflicting_mode=conflicting_mode,
        error_message="retention is geometry-preview5000/schema2/fresh-only",
    )
    return BoundedTransitionAuditPolicy()


def _validate_geometry_retention_config(
    *, config: ProjectConfig, required_schema: int | None, resume: bool, conflicting_mode: bool,
    error_message: str = "retention requires explicit geometry/schema2/fresh admission",
) -> None:
    """Budget-neutral shared admission; never call the historical5k entry for a25k window."""
    if (
        type(required_schema) is not int
        or required_schema != 2
        or (
            resume
            or conflicting_mode
            or config.observation.geometry_preview
            not in {
                "zero_control_v1",
                "geometry_treatment_v1",
            }
            or config.algorithm.name != "qrsac"
            or config.algorithm.device != "cuda:0"
            or config.replay.action_semantics != "requested_command_v2"
            or config.protected_replay is None
            or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
            or config.protected_replay.samples_per_batch != 4
            or config.replay.batch_size != 32
        )
    ):
        raise BoundedTransitionAuditError(error_message)


def geometry_preview_learning_declaration(config: ProjectConfig) -> dict[str, Any]:
    arm = {"zero_control_v1": "zero_control", "geometry_treatment_v1": "geometry_treatment"}
    if config.observation.geometry_preview not in arm:
        raise BoundedTransitionAuditError("geometry learning requires explicit112 arm")
    return {"schema_version": 1, "kind": "qrsac_geometry_preview_learning_validation_v1",
            "mode": "GeometryPreviewLearningValidation", "new_transitions": 25000,
            "additional_evaluation_gate_relative_steps": list(GEOMETRY_LEARNING_GATES),
            "geometry_preview_arm": arm[config.observation.geometry_preview],
            "observation_dim": 112, "required_transition_schema_version": 2,
            "required_recovery_evidence_schema_version": 2,
            "starting_source_kind": "immutable_geometry_preview_migration",
            "actor_freeze_restart": False, "promotion_authorized": False,
            "infinite_authorized": False}


def geometry_preview_learning_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> GeometryPreviewLearningTransitionAuditPolicy:
    if type(steps) is not int or steps != 25000 or retain is not True:
        raise BoundedTransitionAuditError("geometry learning requires fixed25000 and retention")
    _validate_geometry_retention_config(
        config=config, required_schema=required_schema,
        resume=resume, conflicting_mode=conflicting_mode,
    )
    guard = config.policy_guard
    if (config.algorithm.n_step != 5 or config.algorithm.updates_per_env_step != 1.0
            or config.observation.acceleration_timebase != "received_monotonic_v1"
            or config.checkpoint.evaluation_gate_relative_steps != ()
            or guard is None or guard.actor_update_interval != 4
            or guard.actor_freeze_updates != 5000):
        raise BoundedTransitionAuditError("geometry learning requires original QR/freeze/schedule")
    return GeometryPreviewLearningTransitionAuditPolicy()


def reference_penalty_learning_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> ReferencePenaltyLearningTransitionAuditPolicy:
    """New fixed budget admission; no historical5k/geometry entrypoint reinterpretation."""
    guard = config.policy_guard
    if (retain is not True or type(steps) is not int or steps != 25000
            or type(required_schema) is not int or required_schema != 2
            or resume or conflicting_mode or config.observation.geometry_preview != "disabled"
            or config.observation.acceleration_timebase != "received_monotonic_v1"
            or config.algorithm.name != "qrsac" or config.algorithm.device != "cuda:0"
            or config.algorithm.n_step != 5 or config.algorithm.updates_per_env_step != 1.0
            or config.algorithm.hidden_sizes != (64, 64) or config.algorithm.pedal_modes != 4
            or config.algorithm.max_actor_step_kl != 0.001
            or config.replay.action_semantics != "requested_command_v2"
            or config.replay.batch_size != 32 or config.protected_replay is None
            or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
            or config.protected_replay.samples_per_batch != 4
            or config.checkpoint.evaluation_gate_relative_steps != ()
            or guard is None or guard.actor_update_interval != 4
            or guard.actor_freeze_updates != 5000 or guard.kl_coefficient != 0.02):
        raise BoundedTransitionAuditError("reference penalty requires fixed106/25k/schema2 branch")
    return ReferencePenaltyLearningTransitionAuditPolicy()


def reference_penalty_learning_declaration(config: ProjectConfig) -> dict[str, Any]:
    reference_penalty_learning_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=25000, resume=False,
    )
    return {
        "schema_version": 1, "kind": "qrsac_reference_penalty_learning_validation_v1",
        "mode": "ReferencePenaltyLearningValidation", "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": list(REFERENCE_PENALTY_LEARNING_GATES),
        "observation_dim": 106, "reference_kl_coefficient": 0.02,
        "required_transition_schema_version": 2, "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_reference_penalty_migration",
        "actor_freeze_restart": False, "promotion_authorized": False, "infinite_authorized": False,
    }


def target_entropy_learning_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> TargetEntropyLearningTransitionAuditPolicy:
    """Admit exactly one entropy-only25k window, never a resume/infinite mode."""
    guard = config.policy_guard
    if (retain is not True or type(steps) is not int or steps != 25000
            or type(required_schema) is not int or required_schema != 2
            or resume or conflicting_mode or config.observation.geometry_preview != "disabled"
            or config.observation.acceleration_timebase != "received_monotonic_v1"
            or config.algorithm.name != "qrsac" or config.algorithm.device != "cuda:0"
            or config.algorithm.target_entropy != -2.0
            or type(config.algorithm.target_entropy) is not float
            or type(config.algorithm.drop_top_quantiles) is not int
            or config.algorithm.drop_top_quantiles != 0
            or config.algorithm.n_step != 5 or config.algorithm.updates_per_env_step != 1.0
            or config.algorithm.hidden_sizes != (64, 64) or config.algorithm.pedal_modes != 4
            or config.algorithm.hybrid_mode_distribution != "joint_residual_v1"
            or config.algorithm.max_actor_step_kl != 0.001
            or config.replay.action_semantics != "requested_command_v2"
            or config.replay.batch_size != 32 or config.protected_replay is None
            or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
            or config.protected_replay.samples_per_batch != 4
            or config.checkpoint.evaluation_gate_relative_steps != ()
            or guard is None or guard.actor_update_interval != 4
            or guard.actor_freeze_updates != 5000 or guard.kl_coefficient != 0.1):
        raise BoundedTransitionAuditError("target entropy requires fixed106/25k/schema2 branch")
    return TargetEntropyLearningTransitionAuditPolicy()


def target_entropy_learning_declaration(config: ProjectConfig) -> dict[str, Any]:
    target_entropy_learning_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=25000, resume=False,
    )
    return {
        "schema_version": 1, "kind": "qrsac_target_entropy_learning_validation_v1",
        "mode": "TargetEntropyLearningValidation", "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": list(TARGET_ENTROPY_LEARNING_GATES),
        "observation_dim": 106, "target_entropy": -2.0,
        "required_transition_schema_version": 2, "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_target_entropy_migration",
        "actor_freeze_restart": False, "promotion_authorized": False, "infinite_authorized": False,
    }


def target_truncation_learning_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> TargetTruncationLearningTransitionAuditPolicy:
    """Admit only the drop4/original-penalty experiment, not another historical mode."""
    _validate_target_truncation_invocation(
        config=config, retain=retain, required_schema=required_schema, steps=steps,
        resume=resume, conflicting_mode=conflicting_mode, expected_steps=25000,
    )
    return TargetTruncationLearningTransitionAuditPolicy()


def target_truncation_midpoint_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> TargetTruncationMidpointTransitionAuditPolicy:
    """Admit one fresh10k window from the original migration, never a saved eval gate."""
    _validate_target_truncation_invocation(
        config=config, retain=retain, required_schema=required_schema, steps=steps,
        resume=resume, conflicting_mode=conflicting_mode, expected_steps=10000,
    )
    return TargetTruncationMidpointTransitionAuditPolicy()


def _validate_target_truncation_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool, expected_steps: int,
) -> None:
    guard = config.policy_guard
    if (retain is not True or type(steps) is not int or steps != expected_steps
            or type(required_schema) is not int or required_schema != 2
            or resume or conflicting_mode or config.observation.geometry_preview != "disabled"
            or config.observation.acceleration_timebase != "received_monotonic_v1"
            or config.algorithm.name != "qrsac" or config.algorithm.device != "cuda:0"
            or config.algorithm.n_step != 5 or config.algorithm.updates_per_env_step != 1.0
            or config.algorithm.hidden_sizes != (64, 64) or config.algorithm.pedal_modes != 4
            or type(config.algorithm.drop_top_quantiles) is not int
            or config.algorithm.drop_top_quantiles != 4 or config.algorithm.num_quantiles != 32
            or config.algorithm.num_critics != 2 or config.algorithm.max_actor_step_kl != 0.001
            or config.replay.action_semantics != "requested_command_v2"
            or config.replay.batch_size != 32 or config.protected_replay is None
            or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
            or config.protected_replay.samples_per_batch != 4
            or config.checkpoint.evaluation_gate_relative_steps != ()
            or guard is None or guard.actor_update_interval != 4
            or guard.actor_freeze_updates != 5000 or guard.kl_coefficient != 0.1):
        raise BoundedTransitionAuditError(
            f"target truncation requires fixed106/{expected_steps // 1000}k/schema2/drop4"
        )


def persistence_validation_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> PersistenceValidationTransitionAuditPolicy:
    _validate_target_truncation_invocation(
        config=config, retain=retain, required_schema=required_schema, steps=steps,
        resume=resume, conflicting_mode=conflicting_mode, expected_steps=5000,
    )
    return PersistenceValidationTransitionAuditPolicy()


def persistence_validation_declaration(config: ProjectConfig) -> dict[str, Any]:
    persistence_validation_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=5000, resume=False,
    )
    return {
        **_target_truncation_declaration(midpoint=False),
        "kind": "qrsac_persistence_validation_v1", "mode": "PersistenceValidation",
        "new_transitions": 5000,
        "additional_evaluation_gate_relative_steps": list(PERSISTENCE_VALIDATION_GATES),
        "rng_persistence_mode": "reserved_rng_v1",
        "collector_persistence_mode": "background_wal_v1", "background_metrics": True,
    }


def persistence_learning_validation_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> PersistenceLearningValidationTransitionAuditPolicy:
    _validate_target_truncation_invocation(
        config=config, retain=retain, required_schema=required_schema, steps=steps,
        resume=resume, conflicting_mode=conflicting_mode, expected_steps=25000,
    )
    return PersistenceLearningValidationTransitionAuditPolicy()


def persistence_learning_validation_declaration(config: ProjectConfig) -> dict[str, Any]:
    persistence_learning_validation_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=25000, resume=False,
    )
    return {
        **_target_truncation_declaration(midpoint=False),
        "kind": "qrsac_persistence_learning_validation_v1",
        "mode": "PersistenceLearningValidation", "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": list(PERSISTENCE_LEARNING_VALIDATION_GATES),
        "rng_persistence_mode": "reserved_rng_v1",
        "collector_persistence_mode": "background_wal_v1", "background_metrics": True,
    }


def grouped_persistence_learning_validation_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> GroupedPersistenceLearningValidationTransitionAuditPolicy:
    _validate_target_truncation_invocation(
        config=config, retain=retain, required_schema=required_schema, steps=steps,
        resume=resume, conflicting_mode=conflicting_mode, expected_steps=25000,
    )
    return GroupedPersistenceLearningValidationTransitionAuditPolicy()


def grouped_persistence_learning_validation_declaration(config: ProjectConfig) -> dict[str, Any]:
    grouped_persistence_learning_validation_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=25000, resume=False,
    )
    return {
        **_target_truncation_declaration(midpoint=False),
        "kind": "qrsac_grouped_persistence_learning_validation_v1",
        "mode": "GroupedPersistenceLearningValidation", "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps":
            list(GROUPED_PERSISTENCE_LEARNING_VALIDATION_GATES),
        "rng_persistence_mode": "grouped_rng_v2",
        "collector_persistence_mode": "background_grouped_wal_v2", "background_metrics": True,
        "rng_storage_schema_version": 2,
        "max_samples_per_custody_group": 128, "max_bindings_per_custody_group": 8,
        "max_custody_group_bytes": 1048576, "maximum_group_coalescing_s": 0.1,
        "custody_before_wal_before_send": True,
        "paired_clean_final_required": True,
    }


def target_truncation_learning_declaration(config: ProjectConfig) -> dict[str, Any]:
    target_truncation_learning_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=25000, resume=False,
    )
    return _target_truncation_declaration(midpoint=False)


def target_truncation_midpoint_declaration(config: ProjectConfig) -> dict[str, Any]:
    target_truncation_midpoint_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=10000, resume=False,
    )
    return _target_truncation_declaration(midpoint=True)


def _target_truncation_declaration(*, midpoint: bool) -> dict[str, Any]:
    return {
        "schema_version": 1, "kind": "qrsac_target_truncation_learning_validation_v1",
        "mode": "TargetTruncationLearningValidation", "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": list(TARGET_TRUNCATION_LEARNING_GATES),
        "observation_dim": 106, "target_quantiles_to_drop": 4,
        "required_transition_schema_version": 2, "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_target_truncation_migration",
        "actor_freeze_restart": False, "promotion_authorized": False, "infinite_authorized": False,
        **({
            "kind": "qrsac_target_truncation_midpoint_validation_v1",
            "mode": "TargetTruncationMidpointValidation", "new_transitions": 10000,
            "additional_evaluation_gate_relative_steps": list(TARGET_TRUNCATION_MIDPOINT_GATES),
        } if midpoint else {}),
    }


@dataclass(frozen=True, slots=True)
class BoundedTransitionAudit:
    records: tuple[TransitionRecord, ...]
    _report: dict[str, Any]

    @property
    def report(self) -> dict[str, Any]:
        return copy.deepcopy(self._report)


def _file_pin(path: Path, *, max_bytes: int = MAX_AUDIT_BYTES) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise BoundedTransitionAuditError("retained generation missing/aliased")
    size = path.stat().st_size
    if size > max_bytes:
        raise BoundedTransitionAuditError("retained generation exceeds byte bound")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"filename": path.name, "bytes": size, "sha256": digest.hexdigest()}


def _generation_records(
    path: Path, hello: SessionHello
) -> tuple[tuple[TransitionRecord, bytes], ...]:
    from tmrl_speedrun.async_durability import TRANSITION_LOG_MAGIC

    result: list[tuple[TransitionRecord, bytes]] = []
    with path.open("rb") as handle:
        if handle.read(len(TRANSITION_LOG_MAGIC)) != TRANSITION_LOG_MAGIC:
            raise BoundedTransitionAuditError("retained generation magic mismatch")
        while header := handle.read(4):
            if len(header) != 4:
                raise BoundedTransitionAuditError("retained generation has incomplete header")
            length = struct.unpack(">I", header)[0]
            if not 1 <= length <= MAX_AUDIT_FRAME_BYTES or len(result) >= 5000:
                raise BoundedTransitionAuditError("retained record size/count exceeds bound")
            body, digest = handle.read(length), handle.read(32)
            if len(body) != length or len(digest) != 32:
                raise BoundedTransitionAuditError("retained generation has incomplete record")
            if hashlib.sha256(body).digest() != digest:
                raise BoundedTransitionAuditError("retained record outer SHA-256 mismatch")
            payload = _json(body)
            if canonical_json_bytes(payload) != body:
                raise BoundedTransitionAuditError("retained record is not canonical")
            record = TransitionRecord.from_payload(
                payload,
                observation_dim=hello.observation_dim,
                action_dim=hello.action_dim,
                component_names=hello.reward_components,
            )
            record.verify_content_hash()
            result.append((record, body))
    return tuple(result)


def verify_bounded_transition_audit(
    root: str | Path,
    *,
    expected_hello: SessionHello,
    expected_metadata_sha256: str,
    expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=BoundedTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_geometry_preview_learning_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=GeometryPreviewLearningTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_reference_penalty_learning_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=ReferencePenaltyLearningTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_target_entropy_learning_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=TargetEntropyLearningTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_target_truncation_learning_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=TargetTruncationLearningTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_target_truncation_midpoint_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=TargetTruncationMidpointTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_persistence_validation_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=PersistenceValidationTransitionAuditPolicy(), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_persistence_learning_validation_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=PersistenceLearningValidationTransitionAuditPolicy(),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_grouped_persistence_learning_validation_transition_audit(
    root: str | Path, *, expected_hello: SessionHello, expected_metadata_sha256: str,
    expected_final_transition_sha256: str, require_complete: bool = True,
) -> BoundedTransitionAudit:
    return _verify_transition_audit(
        root, policy=GroupedPersistenceLearningValidationTransitionAuditPolicy(),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_soft_return_pair_transition_audit(
    root: str | Path, *, arm: str, steps: int, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Read only the new typed fresh arm, never reinterpret historical sidecars."""
    return _verify_transition_audit(
        root, policy=SoftReturnPairTransitionAuditPolicy(arm, steps),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_fixed_source_temperature_transition_audit(
    root: str | Path, *, steps: int, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Verify schema14 without accepting or translating automatic-arm metadata."""
    return _verify_transition_audit(
        root, policy=FixedSourceTemperatureTransitionAuditPolicy(steps),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_full_state_fixed_source_temperature_transition_audit(
    root: str | Path, *, steps: int, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Verify only schema15 FULL-C78/n5 custody without translating old v14."""
    return _verify_transition_audit(
        root, policy=FullStateFixedSourceTemperatureTransitionAuditPolicy(steps),
        expected_hello=expected_hello, expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_critic_lr_transition_audit(
    root: str | Path, *, steps: int, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Verify only schema17 FULL397b critic-LR evidence; old schemas stay distinct."""
    return _verify_transition_audit(
        root, policy=CriticLRTransitionAuditPolicy(steps), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def verify_crossq_transition_audit(
    root: str | Path, *, steps: int, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool = True,
) -> BoundedTransitionAudit:
    """Verify only new schema16 CrossQ evidence, never relabel historical QR custody."""
    return _verify_transition_audit(
        root, policy=CrossQTransitionAuditPolicy(steps), expected_hello=expected_hello,
        expected_metadata_sha256=expected_metadata_sha256,
        expected_final_transition_sha256=expected_final_transition_sha256,
        require_complete=require_complete,
    )


def _verify_transition_audit(
    root: str | Path, *, policy: AuditRetentionPolicy, expected_hello: SessionHello,
    expected_metadata_sha256: str, expected_final_transition_sha256: str,
    require_complete: bool,
) -> BoundedTransitionAudit:
    """Read only; completeness is mandatory for clean-stop admission, never repair files."""

    from tmrl_speedrun.async_durability import TRANSITION_LOG_MANIFEST, TransitionLogManifest

    if type(require_complete) is not bool:
        raise BoundedTransitionAuditError("completeness mode must be boolean")
    target = Path(root)
    max_bytes, max_generations = audit_retention_limits(policy)
    metadata, digest = load_audit_retention_metadata(target, policy=policy, hello=expected_hello)
    _same(digest, _sha(expected_metadata_sha256, "expected metadata"), "metadata file pin")
    final_digest = _sha(expected_final_transition_sha256, "expected final transition")
    manifest_path = target / TRANSITION_LOG_MANIFEST
    manifest_before = _file_pin(manifest_path, max_bytes=max_bytes)
    manifest = TransitionLogManifest.from_payload(_json(manifest_path.read_bytes()))
    _same(manifest.hello.to_payload(), expected_hello.to_payload(), "manifest original hello")
    _same(
        manifest.kind,
        "collector_spool" if expected_hello.role == "collector" else "learner_journal",
        "manifest role",
    )
    if manifest.generation >= max_generations:
        raise BoundedTransitionAuditError("retained generation count exceeds bound")
    paths = sorted(target.glob("transition-log-*.bin"))
    names = [
        f"transition-log-{generation:012d}.bin" for generation in range(manifest.generation + 1)
    ]
    if [path.name for path in paths] != names:
        raise BoundedTransitionAuditError("retained generation inventory has missing/orphan files")
    before = [_file_pin(path, max_bytes=max_bytes) for path in paths]
    if sum(pin["bytes"] for pin in before) > max_bytes:
        raise BoundedTransitionAuditError("retained generations exceed total byte bound")
    unique: dict[int, tuple[TransitionRecord, bytes]] = {}
    duplicates = 0
    for path in paths:
        generation_records = _generation_records(path, expected_hello)
        previous_record: TransitionRecord | None = None
        for record, body in generation_records:
            policy.validate_transition(record, expected_hello)
            if previous_record is not None and (
                record.transition_id != previous_record.transition_id + 1
                or record.previous_transition_sha256 != previous_record.content_sha256
            ):
                raise BoundedTransitionAuditError("generation record order/chain mismatch")
            previous_record = record
            overlapping = unique.get(record.transition_id)
            if overlapping is not None:
                if overlapping[1] != body:
                    raise BoundedTransitionAuditError(
                        "overlapping generations have divergent record bytes"
                    )
                duplicates += 1
            else:
                unique[record.transition_id] = (record, body)
        if path.name == manifest.log_filename and generation_records and (
            generation_records[0][0].transition_id != manifest.base_transition_id
            or generation_records[0][0].previous_transition_sha256 != manifest.chain_anchor_sha256
        ):
            raise BoundedTransitionAuditError("active generation differs from manifest anchor")
    records = tuple(unique[index][0] for index in sorted(unique))
    if require_complete and len(records) != policy.max_new_transitions:
        raise BoundedTransitionAuditError(
            f"complete retention requires exactly{policy.max_new_transitions} transitions"
        )
    previous = policy.to_payload()["initial_chain_sha256"]
    terminals: list[dict[str, Any]] = []
    terminal_episodes: set[int] = set()
    collector_session_id: str | None = None
    for offset, record in enumerate(records):
        if record.transition_id != expected_hello.next_transition_id + offset or (
            record.previous_transition_sha256 != previous
        ):
            raise BoundedTransitionAuditError("retained full stream has gap/predecessor mismatch")
        previous = record.content_sha256
        if collector_session_id is None:
            collector_session_id = record.collector_session_id
        elif record.collector_session_id != collector_session_id:
            raise BoundedTransitionAuditError(
                "retained collector session changed within the window"
            )
        if record.terminated or record.truncated:
            episode = record.collector.episodes_started
            if episode in terminal_episodes:
                raise BoundedTransitionAuditError("episode has duplicate authoritative terminal")
            terminal_episodes.add(episode)
            terminals.append(
                {
                    "transition_id": record.transition_id,
                    "episode": episode,
                    "reason": record.terminal_reason,
                    "episode_finish_time_ms": record.episode_finish_time_ms,
                }
            )
        if offset:
            prior = records[offset - 1].collector
            current = record.collector
            finish = record.episode_finish_time_ms
            best = (
                prior.best_finish_time_ms
                if finish is None
                else (
                    finish
                    if prior.best_finish_time_ms is None
                    else min(prior.best_finish_time_ms, finish)
                )
            )
            if (
                current.episodes_completed - prior.episodes_completed
                != int(record.terminated or record.truncated)
                or current.finishes - prior.finishes != int(finish is not None)
                or (current.best_finish_time_ms != best)
                or current.episodes_started < prior.episodes_started
                or current.automatic_resets < prior.automatic_resets
                or current.automatic_resets - prior.automatic_resets
                > current.episodes_started - prior.episodes_started
                or current.best_progress_m < prior.best_progress_m
            ):
                raise BoundedTransitionAuditError(
                    "retained episode/finish/run-best progression inconsistent"
                )
    _same(previous, final_digest, "complete stream final digest")
    if require_complete:
        _same(
            manifest.checkpointed_through,
            expected_hello.next_transition_id + policy.max_new_transitions - 1,
            "clean-stop checkpointed end",
        )
        _same(
            manifest.base_transition_id,
            expected_hello.next_transition_id + policy.max_new_transitions,
            "clean-stop empty active base",
        )
        _same(manifest.chain_anchor_sha256, final_digest, "clean-stop anchor")
        if _generation_records(target / manifest.log_filename, expected_hello):
            raise BoundedTransitionAuditError("clean-stop active generation is not drained")
    after = [_file_pin(path, max_bytes=max_bytes) for path in paths]
    if (
        before != after
        or manifest_before != _file_pin(manifest_path, max_bytes=max_bytes)
        or ([path.name for path in sorted(target.glob("transition-log-*.bin"))] != names)
    ):
        raise BoundedTransitionAuditError("retained evidence changed during read-only verification")
    metadata_after, digest_after = load_audit_retention_metadata(
        target,
        policy=policy,
        hello=expected_hello,
    )
    _same(metadata_after, metadata, "metadata before/after")
    _same(digest_after, digest, "metadata physical before/after pin")
    return BoundedTransitionAudit(
        records,
        {
            "schema_version": policy.to_payload()["schema_version"],
            "kind": ("bounded_critic_lr_transition_audit_v17"
                     if type(policy) is CriticLRTransitionAuditPolicy else
                     "bounded_hybrid_crossq_transition_audit_v16"
                     if type(policy) is CrossQTransitionAuditPolicy else
                     "bounded_full_state_fixed_source_temperature_transition_audit_v15"
                     if type(policy) is FullStateFixedSourceTemperatureTransitionAuditPolicy else
                     "bounded_fixed_source_temperature_transition_audit_v14"
                     if type(policy) is FixedSourceTemperatureTransitionAuditPolicy else
                     "bounded_soft_return_pair_transition_audit_v13"
                     if type(policy) is SoftReturnPairTransitionAuditPolicy else
                     LONG_DOSE_AUDIT_KIND
                     if type(policy) is GroupedSuccessorLongDoseTransitionAuditPolicy else
                     GROUPED_SUCCESSOR_AUDIT_KIND
                     if type(policy) is GroupedSuccessorTransitionAuditPolicy else
                     GROUPED_CONTINUATION_AUDIT_KIND
                     if type(policy) is GroupedFullContinuationTransitionAuditPolicy else
                     "bounded_grouped_persistence_learning_validation_transition_audit_v8"
                     if type(policy) is GroupedPersistenceLearningValidationTransitionAuditPolicy
                     else
                     "bounded_persistence_learning_validation_transition_audit_v7"
                     if type(policy) is PersistenceLearningValidationTransitionAuditPolicy else
                     "bounded_persistence_validation_transition_audit_v6"
                     if type(policy) is PersistenceValidationTransitionAuditPolicy else
                     "bounded_target_truncation_midpoint_transition_audit_v5"
                     if type(policy) is TargetTruncationMidpointTransitionAuditPolicy
                     else "bounded_target_entropy_transition_audit_v11"
                     if type(policy) is TargetEntropyLearningTransitionAuditPolicy
                     else "bounded_target_truncation_transition_audit_v4"
                     if type(policy) is TargetTruncationLearningTransitionAuditPolicy
                     else "bounded_reference_penalty_transition_audit_v3"
                     if type(policy) is ReferencePenaltyLearningTransitionAuditPolicy
                     else "bounded_geometry_preview_transition_audit_v1"
                     if type(policy) is BoundedTransitionAuditPolicy
                     else "bounded_geometry_preview_transition_audit_v2"),
            "ok": True,
            "complete": require_complete,
            "declaration": policy.declaration(expected_hello),
            "metadata_sha256": digest,
            "manifest": manifest_before,
            "generations": before,
            "unique_transitions": len(records),
            "byte_identical_overlapping_records": duplicates,
            "final_transition_sha256": previous,
            "terminals": terminals,
            "authentication_scope": "canonical_record_hash_chain_and_protocol_source_session_only",
            "network_hmac_independently_redecoded": False,
            "raw_telemetry_independently_authenticated": False,
        },
    )
