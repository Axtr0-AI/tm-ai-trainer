"""Finite, zero-origin CrossQ warm-start custody, distinct from historical QR evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.reward import REWARD_COMPONENTS

CROSSQ_CASE = "hybrid_crossq_warmstart_v1"
CROSSQ_METADATA_FILENAME = "bounded-transition-audit-v16.json"
CROSSQ_RETENTION_KIND = "bounded_hybrid_crossq_transition_retention_v16"
ALLOWED_STEPS = (5500, 50000)
CONFIGURED_GATES = (5000, 10000, 25000, 50000)
WARMUP_STEPS = 256
ACTOR_FREEZE_UPDATES = 5000


def evaluation_gates(steps: int) -> tuple[int, ...]:
    """Additional gates; the immutable configuration's four gates remain active."""
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError("CrossQ validation permits only 5500 or 50000 transitions")
    return (5256, 5500) if steps == 5500 else (50000,)


def expected_updates(environment_steps: int) -> int:
    if type(environment_steps) is not int or environment_steps < 0:
        raise ValueError("CrossQ environment steps must be a nonnegative integer")
    return max(0, environment_steps - WARMUP_STEPS)


def grouped_custody_max_bytes(steps: int) -> int:
    evaluation_gates(steps)
    return 1024 * 1024 * 1024


def _target(config: ProjectConfig) -> dict[str, Any]:
    from tmrl_speedrun.crossq_migration import TARGET
    from tmrl_speedrun.distributed_migration import _file_sha256
    from tmrl_speedrun.training import _continuation_identity

    if (
        config.experiment.name != TARGET["experiment"]
        or _file_sha256(config.source_path) != TARGET["config_sha256"]
        or _continuation_identity(config, observation_dim=106)["sha256"]
        != TARGET["identity_sha256"]
        or config.algorithm.name != "hybrid_crossq_v1"
        or config.algorithm.n_step != 1 or config.algorithm.updates_per_env_step != 1.0
        or config.algorithm.warmup_steps != WARMUP_STEPS
        or config.replay.batch_size != 256
        or config.protected_replay is None
        or config.protected_replay.samples_per_batch != 32
        or config.protected_replay.retention_policy != "fifo_success_v1"
        or config.checkpoint.evaluation_gate_relative_steps != CONFIGURED_GATES
        or config.policy_guard is None
        or config.policy_guard.actor_update_interval != 1
        or config.policy_guard.actor_freeze_updates != ACTOR_FREEZE_UPDATES
        or not config.policy_guard.freeze_alpha_with_actor
        or config.temperature_control is not None
    ):
        raise ValueError("CrossQ validation requires the exact registered warm-start profile")
    return TARGET


def validate_crossq_run(run_id: str, lineage_id: str) -> None:
    from tmrl_speedrun.crossq_migration import TARGET

    prefix = TARGET["experiment"] + "-"
    if (
        type(run_id) is not str or not run_id.startswith(prefix) or len(run_id) <= len(prefix)
        or type(lineage_id) is not str or lineage_id != TARGET["lineage_id"]
        or any(not (char.isascii() and (char.isalnum() or char in "-_"))
               for char in run_id[len(prefix):])
    ):
        raise ValueError("CrossQ validation requires its fresh safe run/lineage")


@dataclass(frozen=True, slots=True)
class CrossQTransitionAuditPolicy:
    max_new_transitions: int
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        evaluation_gates(self.max_new_transitions)
        if (type(self.required_transition_schema_version) is not int
                or self.required_transition_schema_version != 2
                or type(self.observation_dim) is not int or self.observation_dim != 106):
            raise ValueError("CrossQ retention requires authenticated schema2/106 observations")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 16, "kind": CROSSQ_RETENTION_KIND, "case": CROSSQ_CASE,
            "max_new_transitions": self.max_new_transitions,
            "required_transition_schema_version": 2, "observation_dim": 106, "action_dim": 3,
            "initial_chain_sha256": "0" * 64,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64, "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        from tmrl_speedrun.crossq_migration import SOURCE_CHECKPOINT_SHA256, TARGET

        if (
            type(hello) is not SessionHello
            or type(hello.next_transition_id) is not int or hello.next_transition_id != 1
            or chain_anchor_sha256 != "0" * 64
            or type(hello.observation_dim) is not int or hello.observation_dim != 106
            or type(hello.action_dim) is not int or hello.action_dim != 3
            or type(hello.learner_schema_version) is not int or hello.learner_schema_version != 2
            or hello.checkpoint_schema_version != 2 or hello.replay_schema_version != 2
            or tuple(hello.reward_components) != REWARD_COMPONENTS
            or hello.parent_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256
            or hello.continuation_identity_sha256 != TARGET["identity_sha256"]
            or hello.lineage_id != TARGET["lineage_id"]
        ):
            raise ValueError("CrossQ retention requires exact C78/106/3/schema2/fresh ZERO origin")
        validate_crossq_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, "0" * 64)
        return {
            **self.to_payload(), "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": 1, "ending_transition_id": self.max_new_transitions,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record

        self.validate_hello(hello, "0" * 64)
        validate_bounded_transition_record(
            record, hello, max_new_transitions=self.max_new_transitions,
            observation_dim=106, required_transition_schema_version=2,
        )


def crossq_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> CrossQTransitionAuditPolicy:
    if (retain is not True or type(required_schema) is not int or required_schema != 2
            or type(resume) is not bool or resume
            or type(conflicting_mode) is not bool or conflicting_mode or type(steps) is not int):
        raise ValueError("CrossQ requires explicit bounded schema2 retention without resume")
    evaluation_gates(steps)
    _target(config)
    return CrossQTransitionAuditPolicy(steps)


def crossq_declaration(config: ProjectConfig, *, steps: int) -> dict[str, Any]:
    from tmrl_speedrun.crossq_migration import SOURCE_LOG_ALPHA_SHA256

    crossq_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=steps, resume=False,
    )
    additional = evaluation_gates(steps)
    return {
        "schema_version": 1, "kind": "hybrid_crossq_bounded_validation_v1",
        "mode": "CrossQValidation", "case": CROSSQ_CASE, "new_transitions": steps,
        "additional_evaluation_gate_relative_steps": list(additional),
        "configured_evaluation_gate_relative_steps": list(CONFIGURED_GATES),
        "effective_evaluation_gate_relative_steps": sorted(set(CONFIGURED_GATES + additional)),
        "observation_dim": 106, "main_n_step": 1, "protected_n_step": 1,
        "protected_samples_per_batch": 32, "batch_size": 256,
        "protected_sampling": "uniform_episode_then_uniform_row",
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_actor_temperature_only_crossq_migration",
        "starting_environment_steps": 0, "starting_training_updates": 0,
        "starting_transition_id": 1, "ending_transition_id": steps,
        "ending_training_updates": expected_updates(steps), "initial_chain_sha256": "0" * 64,
        "warmup_steps": WARMUP_STEPS, "actor_freeze_updates": ACTOR_FREEZE_UPDATES,
        "freeze_boundary_environment_steps": 5256,
        "first_update_after_freeze_environment_steps": 5257,
        "fixed_policy_delay": 3, "policy_guard_actor_update_interval": 1,
        "target_critic": None, "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "source_actor_reference_and_log_alpha_only": True,
        "all_other_source_learning_state_excluded": True,
        "grouped_custody_max_total_bytes": grouped_custody_max_bytes(steps),
        "official_crossq_reproduction": False, "old_checkpoint_resume_authority": False,
        "promotion_authorized": False, "infinite_authorized": False,
    }
