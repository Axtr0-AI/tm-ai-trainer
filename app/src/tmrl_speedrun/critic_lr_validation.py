"""Finite FULL397b critic-learning-rate-only custody; historical protocols stay distinct."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.reward import REWARD_COMPONENTS

CRITIC_LR_CASE = "full_state_critic_lr_397b_v1"
CRITIC_LR_METADATA_FILENAME = "bounded-transition-audit-v17.json"
CRITIC_LR_RETENTION_KIND = "bounded_critic_lr_transition_retention_v17"
ALLOWED_STEPS = (50000,)


def evaluation_gates(steps: int = 50000) -> tuple[int, ...]:
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError("critic LR validation permits exactly 50000 transitions")
    return (25000, 50000)


def grouped_custody_max_bytes(steps: int = 50000) -> int:
    evaluation_gates(steps)
    return 1024 * 1024 * 1024


def _target(config: ProjectConfig) -> dict[str, Any]:
    from tmrl_speedrun.distributed_migration import _file_sha256
    from tmrl_speedrun.qrsac_critic_lr_migration import TARGET
    from tmrl_speedrun.training import _continuation_identity

    if (
        config.experiment.name != TARGET["experiment"]
        or _file_sha256(config.source_path) != TARGET["config_sha256"]
        or _continuation_identity(config, observation_dim=106)["sha256"]
        != TARGET["identity_sha256"]
        or config.algorithm.name != "qrsac"
        or config.algorithm.critic_lr != 0.00003
        or config.algorithm.actor_lr != 0.00001
        or config.algorithm.entropy_lr != 0.0003
        or config.algorithm.n_step != 5
        or config.algorithm.updates_per_env_step != 1.0
        or config.algorithm.target_entropy != "auto"
        or config.replay.batch_size != 32
        or config.protected_replay is None
        or config.protected_replay.samples_per_batch != 4
        or config.protected_replay.retention_policy != "legacy_fifo_success_v1"
        or config.temperature_control is not None
        or config.checkpoint.evaluation_gate_relative_steps != ()
        or config.policy_guard is None
        or config.policy_guard.actor_freeze_updates != 5000
        or config.policy_guard.actor_update_interval != 4
        or config.policy_guard.kl_coefficient != 0.1
        or not config.policy_guard.freeze_alpha_with_actor
    ):
        raise ValueError(
            "critic LR validation requires its exact FULL397b n5/automatic-alpha profile"
        )
    return TARGET


def validate_critic_lr_run(run_id: str, lineage_id: str) -> None:
    from tmrl_speedrun.qrsac_critic_lr_migration import TARGET

    prefix = TARGET["experiment"] + "-"
    if (
        type(run_id) is not str
        or not run_id.startswith(prefix)
        or len(run_id) <= len(prefix)
        or type(lineage_id) is not str
        or lineage_id != TARGET["lineage_id"]
        or any(
            not (char.isascii() and (char.isalnum() or char in "-_"))
            for char in run_id[len(prefix) :]
        )
    ):
        raise ValueError("critic LR validation requires its fresh safe run/lineage")


@dataclass(frozen=True, slots=True)
class CriticLRTransitionAuditPolicy:
    max_new_transitions: int = 50000
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        evaluation_gates(self.max_new_transitions)
        if (
            type(self.required_transition_schema_version) is not int
            or self.required_transition_schema_version != 2
            or type(self.observation_dim) is not int
            or self.observation_dim != 106
        ):
            raise ValueError("critic LR retention requires authenticated schema2/106 observations")

    def to_payload(self) -> dict[str, Any]:
        from tmrl_speedrun.qrsac_critic_lr_migration import SOURCE_TRANSITION_SHA256

        return {
            "schema_version": 17,
            "kind": CRITIC_LR_RETENTION_KIND,
            "case": CRITIC_LR_CASE,
            "max_new_transitions": 50000,
            "required_transition_schema_version": 2,
            "observation_dim": 106,
            "action_dim": 3,
            "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64,
            "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        from tmrl_speedrun.qrsac_critic_lr_migration import (
            SOURCE_CHECKPOINT_SHA256,
            SOURCE_ENVIRONMENT_STEPS,
            SOURCE_TRANSITION_SHA256,
            TARGET,
        )

        if (
            type(hello) is not SessionHello
            or type(hello.next_transition_id) is not int
            or hello.next_transition_id != SOURCE_ENVIRONMENT_STEPS + 1
            or chain_anchor_sha256 != SOURCE_TRANSITION_SHA256
            or type(hello.observation_dim) is not int
            or hello.observation_dim != 106
            or type(hello.action_dim) is not int
            or hello.action_dim != 3
            or type(hello.learner_schema_version) is not int
            or hello.learner_schema_version != 1
            or type(hello.checkpoint_schema_version) is not int
            or hello.checkpoint_schema_version != 2
            or type(hello.replay_schema_version) is not int
            or hello.replay_schema_version != 2
            or tuple(hello.reward_components) != REWARD_COMPONENTS
            or hello.parent_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256
            or hello.continuation_identity_sha256 != TARGET["identity_sha256"]
            or hello.lineage_id != TARGET["lineage_id"]
        ):
            raise ValueError(
                "critic LR retention requires exact FULL397b/source-chain/start1280478"
            )
        validate_critic_lr_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        from tmrl_speedrun.qrsac_critic_lr_migration import (
            SOURCE_ENVIRONMENT_STEPS,
            SOURCE_TRANSITION_SHA256,
        )

        self.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        return {
            **self.to_payload(),
            "run_id": hello.run_id,
            "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
            "ending_transition_id": SOURCE_ENVIRONMENT_STEPS + 50000,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record
        from tmrl_speedrun.qrsac_critic_lr_migration import SOURCE_TRANSITION_SHA256

        self.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        validate_bounded_transition_record(
            record,
            hello,
            max_new_transitions=50000,
            observation_dim=106,
            required_transition_schema_version=2,
        )


def critic_lr_transition_audit_invocation(
    *,
    config: ProjectConfig,
    retain: bool,
    required_schema: int | None,
    steps: int | None,
    resume: bool,
    conflicting_mode: bool = False,
) -> CriticLRTransitionAuditPolicy:
    if (
        retain is not True
        or type(required_schema) is not int
        or required_schema != 2
        or type(resume) is not bool
        or resume
        or type(conflicting_mode) is not bool
        or conflicting_mode
        or type(steps) is not int
    ):
        raise ValueError("critic LR requires explicit finite schema2 retention without resume")
    evaluation_gates(steps)
    _target(config)
    return CriticLRTransitionAuditPolicy()


def critic_lr_declaration(config: ProjectConfig, *, steps: int = 50000) -> dict[str, Any]:
    from tmrl_speedrun.qrsac_critic_lr_migration import (
        SOURCE_ENVIRONMENT_STEPS,
        SOURCE_TRAINING_UPDATES,
        SOURCE_TRANSITION_SHA256,
    )

    critic_lr_transition_audit_invocation(
        config=config,
        retain=True,
        required_schema=2,
        steps=steps,
        resume=False,
    )
    return {
        "schema_version": 1,
        "kind": "qrsac_critic_lr_validation_v1",
        "mode": "CriticLRValidation",
        "case": CRITIC_LR_CASE,
        "new_transitions": 50000,
        "additional_evaluation_gate_relative_steps": list(evaluation_gates(steps)),
        "observation_dim": 106,
        "main_n_step": 5,
        "protected_n_step": 5,
        "protected_samples_per_batch": 4,
        "batch_size": 32,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_full_397b_critic_lr_only_migration",
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "starting_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "ending_transition_id": SOURCE_ENVIRONMENT_STEPS + 50000,
        "ending_training_updates": SOURCE_TRAINING_UPDATES + 50000,
        "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
        "source_critic_lr": 0.0003,
        "target_critic_lr": 0.00003,
        "full_learning_state_preserved_except_critic_learning_rate": True,
        "critic_optimizer_moments_and_ages_preserved": True,
        "advanced_rng_streams_preserved": True,
        "completed_actor_freeze_preserved": True,
        "additional_actor_freeze_updates": 0,
        "temperature_control": None,
        "automatic_alpha_updates_preserved": True,
        "original_stop_provenance_preserved": True,
        "old_checkpoint_resume_authority": False,
        "grouped_custody_max_total_bytes": grouped_custody_max_bytes(steps),
        "promotion_authorized": False,
        "infinite_authorized": False,
    }
