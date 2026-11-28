"""Typed bounded admission for the isolated fresh one-step/five-step pair.

Retention schema13 is new; transition authentication remains schema2. Nothing here
reinterprets a historical continuation or permits an unbounded training window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.reward import REWARD_COMPONENTS

SOFT_RETURN_PAIR_METADATA_FILENAME = "bounded-transition-audit-v13.json"
SOFT_RETURN_PAIR_RETENTION_KIND = "bounded_soft_return_pair_transition_retention_v13"
ALLOWED_STEPS = (5200, 50000)
ZERO_CHAIN_SHA256 = "0" * 64


def _target(config: ProjectConfig) -> tuple[str, dict[str, Any]]:
    # Lazy import avoids a policy/transport/migration import cycle.
    from tmrl_speedrun.qrsac_soft_return_pair_migration import TARGETS

    matches = [(arm, item) for arm, item in TARGETS.items()
               if item["experiment"] == config.experiment.name]
    if len(matches) != 1:
        raise ValueError("soft-return pair requires an explicit isolated arm")
    arm, target = matches[0]
    from tmrl_speedrun.distributed_migration import _file_sha256
    from tmrl_speedrun.training import _continuation_identity

    if (_file_sha256(config.source_path) != target["config_sha256"]
            or _continuation_identity(config, observation_dim=106)["sha256"]
            != target["identity_sha256"]):
        raise ValueError("soft-return pair config bytes or semantic identity changed")
    return arm, target


def evaluation_gates(steps: int) -> tuple[int, ...]:
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError("soft-return pair permits only 5200 or 50000 transitions")
    # Warmup is 32 transitions: env5032 is exactly completed learner update5000.
    return (5000, 5032, 5200) if steps == 5200 else (5000, 5032, 10000, 25000, 50000)


def grouped_custody_max_bytes(steps: int) -> int:
    """Separate RNG-custody budget, not a change to the 512MiB WAL budget."""
    evaluation_gates(steps)
    return (512 if steps == 5200 else 1024) * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SoftReturnPairTransitionAuditPolicy:
    """One exact arm, fresh origin and finite window; no caller-chosen byte caps."""

    arm: str
    max_new_transitions: int = 5200
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        if self.arm not in {"one_step_soft_v1", "endpoint_only_five_step_v1"}:
            raise ValueError("unknown soft-return arm")
        evaluation_gates(self.max_new_transitions)
        if (type(self.required_transition_schema_version) is not int
                or self.required_transition_schema_version != 2
                or type(self.observation_dim) is not int or self.observation_dim != 106):
            raise ValueError("soft-return retention requires schema2/106")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 13, "kind": SOFT_RETURN_PAIR_RETENTION_KIND,
            "arm": self.arm, "max_new_transitions": self.max_new_transitions,
            "required_transition_schema_version": 2, "observation_dim": 106,
            "action_dim": 3, "initial_chain_sha256": ZERO_CHAIN_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64, "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        from tmrl_speedrun.qrsac_soft_return_pair_migration import (
            SOURCE_CHECKPOINT_SHA256,
            TARGETS,
        )

        target = TARGETS[self.arm]
        prefix = target["experiment"] + "-"
        if (type(hello) is not SessionHello or type(hello.next_transition_id) is not int
                or hello.next_transition_id != 1 or chain_anchor_sha256 != ZERO_CHAIN_SHA256
                or type(hello.observation_dim) is not int or hello.observation_dim != 106
                or type(hello.action_dim) is not int or hello.action_dim != 3
                or tuple(hello.reward_components) != REWARD_COMPONENTS
                or hello.parent_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256
                or hello.continuation_identity_sha256 != target["identity_sha256"]
                or hello.lineage_id != target["lineage_id"]
                or not hello.run_id.startswith(prefix) or len(hello.run_id) <= len(prefix)):
            raise ValueError("soft-return retention requires pinned fresh arm/106/3/ZERO/start1")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        return {**self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
                "continuation_identity_sha256": hello.continuation_identity_sha256,
                "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
                "starting_transition_id": 1, "ending_transition_id": self.max_new_transitions,
                "reward_components": list(hello.reward_components)}

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record

        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        validate_bounded_transition_record(
            record, hello, max_new_transitions=self.max_new_transitions,
            observation_dim=106, required_transition_schema_version=2,
        )


def soft_return_pair_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> SoftReturnPairTransitionAuditPolicy:
    if (retain is not True or type(required_schema) is not int or required_schema != 2
            or type(resume) is not bool or resume or type(conflicting_mode) is not bool
            or conflicting_mode or type(steps) is not int):
        raise ValueError("soft-return pair requires explicit fresh finite schema2 retention")
    evaluation_gates(steps)
    arm, _ = _target(config)
    return SoftReturnPairTransitionAuditPolicy(arm=arm, max_new_transitions=steps)


def soft_return_pair_declaration(
    config: ProjectConfig, *, steps: int = 5200,
) -> dict[str, Any]:
    policy = soft_return_pair_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=steps, resume=False,
    )
    return {
        "schema_version": 1, "kind": "qrsac_soft_return_pair_validation_v1",
        "mode": "SoftReturnPairValidation", "arm": policy.arm,
        "new_transitions": steps,
        "additional_evaluation_gate_relative_steps": list(evaluation_gates(steps)),
        "observation_dim": 106, "main_n_step": config.algorithm.n_step,
        "protected_n_step": 1, "protected_samples_per_batch": 4, "batch_size": 32,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_actor_alpha_only_fresh_pair_migration",
        "starting_environment_steps": 0, "starting_training_updates": 0,
        "initial_chain_sha256": ZERO_CHAIN_SHA256,
        "actor_and_alpha_freeze_actual_updates": 5000,
        "grouped_custody_max_total_bytes": grouped_custody_max_bytes(steps),
        "smoke_crosses_unfreeze_but_is_not_a_performance_improvement_claim": steps == 5200,
        "promotion_authorized": False, "infinite_authorized": False,
    }
