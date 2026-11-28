"""Explicit finite admission for the isolated fixed-source-temperature pilot.

This is retention schema14, not a reinterpretation of the automatic pair's
schema13. Transition content authentication remains the strict schema2 protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.reward import REWARD_COMPONENTS

FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME = "bounded-transition-audit-v14.json"
FIXED_SOURCE_TEMPERATURE_RETENTION_KIND = (
    "bounded_fixed_source_temperature_transition_retention_v14"
)
FIXED_SOURCE_TEMPERATURE_CASE = "fixed_source_temperature_n1_v1"
ALLOWED_STEPS = (5200, 50000)
ZERO_CHAIN_SHA256 = "0" * 64


def _target(config: ProjectConfig) -> dict[str, Any]:
    from tmrl_speedrun.distributed_migration import _file_sha256
    from tmrl_speedrun.qrsac_fixed_source_temperature_migration import TARGET
    from tmrl_speedrun.training import _continuation_identity

    control = getattr(config, "temperature_control", None)
    if (
        config.experiment.name != TARGET["experiment"]
        or _file_sha256(config.source_path) != TARGET["config_sha256"]
        or _continuation_identity(config, observation_dim=106)["sha256"]
        != TARGET["identity_sha256"]
        or config.algorithm.n_step != 1
        or control is None
        or control.mode != "fixed_source_v1"
    ):
        raise ValueError("fixed-source temperature requires exact isolated config/identity/mode")
    return TARGET


def evaluation_gates(steps: int) -> tuple[int, ...]:
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError("fixed-source temperature permits only 5200 or 50000 transitions")
    return (5000, 5032, 5200) if steps == 5200 else (5000, 5032, 10000, 25000, 50000)


def grouped_custody_max_bytes(steps: int) -> int:
    evaluation_gates(steps)
    return (512 if steps == 5200 else 1024) * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FixedSourceTemperatureTransitionAuditPolicy:
    """Only the registered fresh n1 pilot; caller-selected caps are not accepted."""

    max_new_transitions: int = 5200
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
            raise ValueError("fixed-source temperature retention requires schema2/106")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 14,
            "kind": FIXED_SOURCE_TEMPERATURE_RETENTION_KIND,
            "case": FIXED_SOURCE_TEMPERATURE_CASE,
            "max_new_transitions": self.max_new_transitions,
            "required_transition_schema_version": 2,
            "observation_dim": 106,
            "action_dim": 3,
            "initial_chain_sha256": ZERO_CHAIN_SHA256,
            "retain_already_fsynced_retired_generations": True,
            "max_generations": 64,
            "max_total_bytes": 512 * 1024 * 1024,
            "max_frame_bytes": 64 * 1024,
        }

    def validate_hello(self, hello: SessionHello, chain_anchor_sha256: str) -> None:
        from tmrl_speedrun.qrsac_fixed_source_temperature_migration import (
            SOURCE_CHECKPOINT_SHA256,
            TARGET,
        )

        prefix = TARGET["experiment"] + "-"
        if (
            type(hello) is not SessionHello
            or type(hello.next_transition_id) is not int
            or hello.next_transition_id != 1
            or chain_anchor_sha256 != ZERO_CHAIN_SHA256
            or type(hello.observation_dim) is not int
            or hello.observation_dim != 106
            or type(hello.action_dim) is not int
            or hello.action_dim != 3
            or tuple(hello.reward_components) != REWARD_COMPONENTS
            or hello.parent_checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256
            or hello.continuation_identity_sha256 != TARGET["identity_sha256"]
            or hello.lineage_id != TARGET["lineage_id"]
            or not hello.run_id.startswith(prefix)
            or len(hello.run_id) <= len(prefix)
        ):
            raise ValueError("fixed-source retention requires pinned fresh n1/106/3/ZERO/start1")

    def declaration(self, hello: SessionHello) -> dict[str, Any]:
        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        return {
            **self.to_payload(),
            "run_id": hello.run_id,
            "lineage_id": hello.lineage_id,
            "continuation_identity_sha256": hello.continuation_identity_sha256,
            "parent_checkpoint_sha256": hello.parent_checkpoint_sha256,
            "starting_transition_id": 1,
            "ending_transition_id": self.max_new_transitions,
            "reward_components": list(hello.reward_components),
        }

    def validate_transition(self, record: TransitionRecord, hello: SessionHello) -> None:
        from tmrl_speedrun.bounded_transition_audit import validate_bounded_transition_record

        self.validate_hello(hello, ZERO_CHAIN_SHA256)
        validate_bounded_transition_record(
            record,
            hello,
            max_new_transitions=self.max_new_transitions,
            observation_dim=106,
            required_transition_schema_version=2,
        )


def fixed_source_temperature_transition_audit_invocation(
    *,
    config: ProjectConfig,
    retain: bool,
    required_schema: int | None,
    steps: int | None,
    resume: bool,
    conflicting_mode: bool = False,
) -> FixedSourceTemperatureTransitionAuditPolicy:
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
        raise ValueError(
            "fixed-source temperature requires explicit fresh finite schema2 retention"
        )
    evaluation_gates(steps)
    _target(config)
    return FixedSourceTemperatureTransitionAuditPolicy(max_new_transitions=steps)


def fixed_source_temperature_declaration(
    config: ProjectConfig, *, steps: int = 5200
) -> dict[str, Any]:
    from tmrl_speedrun.qrsac_fixed_source_temperature_migration import SOURCE_LOG_ALPHA_SHA256

    fixed_source_temperature_transition_audit_invocation(
        config=config, retain=True, required_schema=2, steps=steps, resume=False
    )
    return {
        "schema_version": 1,
        "kind": "qrsac_fixed_source_temperature_validation_v1",
        "mode": "FixedSourceTemperatureValidation",
        "case": FIXED_SOURCE_TEMPERATURE_CASE,
        "new_transitions": steps,
        "additional_evaluation_gate_relative_steps": list(evaluation_gates(steps)),
        "observation_dim": 106,
        "main_n_step": 1,
        "protected_n_step": 1,
        "protected_samples_per_batch": 4,
        "batch_size": 32,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_actor_alpha_only_fresh_fixed_temperature_migration",
        "starting_environment_steps": 0,
        "starting_training_updates": 0,
        "initial_chain_sha256": ZERO_CHAIN_SHA256,
        "actor_freeze_actual_updates": 5000,
        "temperature_control": {"mode": "fixed_source_v1"},
        "fixed_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "alpha_optimizer_updates": 0,
        "grouped_custody_max_total_bytes": grouped_custody_max_bytes(steps),
        "smoke_crosses_unfreeze_but_is_not_a_performance_improvement_claim": steps == 5200,
        "promotion_authorized": False,
        "infinite_authorized": False,
    }
