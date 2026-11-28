"""Finite schema15 retention for the FULL-C78 fixed-source-temperature n5 pilot.

This is a new full-state continuation, not the fresh actor/alpha-only schema14
experiment. Transition authentication remains the unchanged schema2 protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.reward import REWARD_COMPONENTS

FULL_STATE_FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME = "bounded-transition-audit-v15.json"
FULL_STATE_FIXED_SOURCE_TEMPERATURE_RETENTION_KIND = (
    "bounded_full_state_fixed_source_temperature_transition_retention_v15"
)
FULL_STATE_FIXED_SOURCE_TEMPERATURE_CASE = "full_state_fixed_source_temperature_n5_v1"
ALLOWED_STEPS = (50000,)


def _target(config: ProjectConfig) -> dict[str, Any]:
    from tmrl_speedrun.distributed_migration import _file_sha256
    from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import TARGET
    from tmrl_speedrun.training import _continuation_identity

    control = getattr(config, "temperature_control", None)
    if (
        config.experiment.name != TARGET["experiment"]
        or _file_sha256(config.source_path) != TARGET["config_sha256"]
        or _continuation_identity(config, observation_dim=106)["sha256"]
        != TARGET["identity_sha256"]
        or config.algorithm.n_step != 5
        or config.algorithm.updates_per_env_step != 1.0
        or config.replay.batch_size != 32
        or config.protected_replay is None
        or config.protected_replay.samples_per_batch != 4
        or control is None or control.mode != "fixed_source_v1"
    ):
        raise ValueError(
            "full-state fixed-source temperature requires its exact n5 config/identity"
        )
    return TARGET


def evaluation_gates(steps: int = 50000) -> tuple[int, ...]:
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError("full-state fixed-source temperature permits exactly 50000 transitions")
    return (25000, 50000)


def grouped_custody_max_bytes(steps: int = 50000) -> int:
    """Separate finite RNG custody budget; the common WAL cap remains 512MiB."""
    evaluation_gates(steps)
    return 1024 * 1024 * 1024


def validate_full_state_fixed_source_temperature_run(run_id: str, lineage_id: str) -> None:
    """Pure ownership admission; this grants neither resume nor live authority."""
    from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import TARGET

    prefix = TARGET["experiment"] + "-"
    if (
        type(run_id) is not str or not run_id.startswith(prefix) or len(run_id) <= len(prefix)
        or type(lineage_id) is not str or lineage_id != TARGET["lineage_id"]
        or any(not (char.isascii() and (char.isalnum() or char in "-_"))
               for char in run_id[len(prefix):])
    ):
        raise ValueError("full-state fixed-source temperature requires its fresh safe run/lineage")


@dataclass(frozen=True, slots=True)
class FullStateFixedSourceTemperatureTransitionAuditPolicy:
    """One exact full-state n5 window; no caller-selected origin or byte caps."""

    max_new_transitions: int = 50000
    required_transition_schema_version: int = 2
    observation_dim: int = 106

    def __post_init__(self) -> None:
        evaluation_gates(self.max_new_transitions)
        if (
            type(self.required_transition_schema_version) is not int
            or self.required_transition_schema_version != 2
            or type(self.observation_dim) is not int or self.observation_dim != 106
        ):
            raise ValueError("full-state fixed-source temperature retention requires schema2/106")

    def to_payload(self) -> dict[str, Any]:
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
            SOURCE_TRANSITION_SHA256,
        )

        return {
            "schema_version": 15,
            "kind": FULL_STATE_FIXED_SOURCE_TEMPERATURE_RETENTION_KIND,
            "case": FULL_STATE_FIXED_SOURCE_TEMPERATURE_CASE,
            "max_new_transitions": 50000,
            "required_transition_schema_version": 2,
            "observation_dim": 106, "action_dim": 3,
            "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64, "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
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
            or type(hello.observation_dim) is not int or hello.observation_dim != 106
            or type(hello.action_dim) is not int or hello.action_dim != 3
            or tuple(hello.reward_components) != REWARD_COMPONENTS
            or hello.parent_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256
            or hello.continuation_identity_sha256 != TARGET["identity_sha256"]
            or hello.lineage_id != TARGET["lineage_id"]
        ):
            raise ValueError(
                "full-state retention requires pinned C78/n5/106/3/source-chain/start1323992"
            )
        validate_full_state_fixed_source_temperature_run(hello.run_id, hello.lineage_id)

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
            SOURCE_ENVIRONMENT_STEPS,
            SOURCE_TRANSITION_SHA256,
        )

        self.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        return {
            **self.to_payload(),
            "run_id": hello.run_id, "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
            "ending_transition_id": SOURCE_ENVIRONMENT_STEPS + 50000,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record
        from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
            SOURCE_TRANSITION_SHA256,
        )

        self.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        validate_bounded_transition_record(
            record, hello, max_new_transitions=50000, observation_dim=106,
            required_transition_schema_version=2,
        )


def full_state_fixed_source_temperature_transition_audit_invocation(
    *, config: ProjectConfig, retain: bool, required_schema: int | None,
    steps: int | None, resume: bool, conflicting_mode: bool = False,
) -> FullStateFixedSourceTemperatureTransitionAuditPolicy:
    if (
        retain is not True or type(required_schema) is not int or required_schema != 2
        or type(resume) is not bool or resume
        or type(conflicting_mode) is not bool or conflicting_mode
        or type(steps) is not int
    ):
        raise ValueError(
            "full-state fixed-source temperature requires explicit finite schema2 retention"
        )
    evaluation_gates(steps)
    _target(config)
    return FullStateFixedSourceTemperatureTransitionAuditPolicy()


def full_state_fixed_source_temperature_declaration(
    config: ProjectConfig, *, steps: int = 50000,
) -> dict[str, Any]:
    from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
        SOURCE_ENVIRONMENT_STEPS,
        SOURCE_LOG_ALPHA_SHA256,
        SOURCE_TRAINING_UPDATES,
        SOURCE_TRANSITION_SHA256,
    )

    full_state_fixed_source_temperature_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=steps, resume=False,
    )
    return {
        "schema_version": 1,
        "kind": "qrsac_full_state_fixed_source_temperature_validation_v1",
        "mode": "FullStateFixedSourceTemperatureValidation",
        "case": FULL_STATE_FIXED_SOURCE_TEMPERATURE_CASE,
        "new_transitions": 50000,
        "additional_evaluation_gate_relative_steps": list(evaluation_gates(steps)),
        "observation_dim": 106, "main_n_step": 5, "protected_n_step": 5,
        "protected_samples_per_batch": 4, "batch_size": 32,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_full_c78_fixed_source_temperature_migration",
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "starting_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "ending_transition_id": SOURCE_ENVIRONMENT_STEPS + 50000,
        "ending_training_updates": SOURCE_TRAINING_UPDATES + 50000,
        "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
        "full_learning_state_preserved": True,
        "advanced_rng_streams_preserved": True,
        "completed_actor_freeze_preserved": True,
        "additional_actor_freeze_updates": 0,
        "original_unsafe_stop_provenance_preserved": True,
        "old_checkpoint_resume_authority": False,
        "temperature_control": {"mode": "fixed_source_v1"},
        "fixed_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "fixed_source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "populated_alpha_optimizer_state_preserved": True,
        "alpha_optimizer_updates": 0,
        "grouped_custody_max_total_bytes": grouped_custody_max_bytes(steps),
        "promotion_authorized": False, "infinite_authorized": False,
    }
