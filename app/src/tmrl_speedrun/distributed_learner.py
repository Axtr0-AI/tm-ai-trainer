"""Single-owner ROCm SAC learner core behind the durable async transport.

This module contains no sockets and no Trackmania/controller code.  A caller must journal a
``TransitionRecord`` before invoking :meth:`DistributedLearnerCore.on_transition`.  The core
then owns replay insertion, ordered SAC updates, GPU action-training RNG, actor publication,
and immutable checkpoint/watermark commits.

The Windows collector remains the authority for episode/lifecycle counters and achievements.
The learner rejects counter regressions and requires global transition IDs to equal the
collector's environment-step counter.  Environment temporal state is never resumed here.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import hmac
import io
import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics
from tmrl_speedrun.async_durability import (
    DurabilityError,
    DurableCollectorSpool,
    DurableLearnerJournal,
    LearnerCheckpointWatermark,
    LearnerCheckpointWatermarkStore,
)
from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    AtomicActorSnapshotStore,
    CollectorWatermark,
    TransitionRecord,
)
from tmrl_speedrun.checkpoint import CheckpointManager
from tmrl_speedrun.config import (
    DEFAULT_PEDAL_MODES,
    LEGACY_ALGORITHM_DEFAULTS,
    ProjectConfig,
    TemperatureControlConfig,
    config_summary,
    normalized_algorithm_config,
)
from tmrl_speedrun.distributed_migration import (
    CRITIC_LR_BRANCH_KIND,
    CROSSQ_BRANCH_KIND,
    HYBRID_PEDAL_BRANCH_KIND,
    LATCHED_CONTROL_BRANCH_KIND,
    PURE_RL_BRANCH_KIND,
    QRSAC_ACTOR_CONTROL_BRANCH_KIND,
    QRSAC_CRITIC_CALIBRATED_BRANCH_KIND,
    QRSAC_EXPLORATION_BRANCH_KIND,
    QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND,
    QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND,
    QRSAC_NSTEP5_BRANCH_KIND,
    QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
    QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
    QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND,
    QRSAC_SPEED_VNEXT_BRANCH_KIND,
    QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
    REFERENCE_PENALTY_BRANCH_KIND,
    SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
    TARGET_ENTROPY_BRANCH_KIND,
    TARGET_TRUNCATION_BRANCH_KIND,
    DistributedMigrationBundle,
    apply_migrated_learner_and_replay,
    load_migration_bundle,
    seed_learner_gpu_rng,
    state_digest,
    validate_migration_bundle,
    validate_migration_target_lineage,
)
from tmrl_speedrun.elite_replay import (
    EXCLUSIVE_PEDALS_ACTION_CONTRACT,
    INDEPENDENT_PEDALS_ACTION_CONTRACT,
    EliteReplayError,
    EpisodeActionContract,
    EpisodeSuccessReplayArchive,
)
from tmrl_speedrun.geometry_preview_learner_runtime import (
    install_geometry_preview_learner_runtime,
    require_geometry_preview_learner_runtime,
)
from tmrl_speedrun.nstep import NStepAccumulator, NStepReplayTransition
from tmrl_speedrun.replay import ReplayBuffer, concatenate_replay_batches
from tmrl_speedrun.training import (
    _actor_parameter_change,
    _continuation_identity,
    _normalized_continuation_config,
)

if TYPE_CHECKING:
    from tmrl_speedrun.qrsac_actor_control_migration import VerifiedReferenceControlFullStart

DISTRIBUTED_RUNTIME_SCHEMA_VERSION = 2
ACTOR_PAYLOAD_SCHEMA_VERSION = 1
ZERO_CHAIN_SHA256 = "0" * 64
ProtectedReplay = ReplayBuffer | EpisodeSuccessReplayArchive


def _protected_episode_action_contract(config: ProjectConfig) -> EpisodeActionContract:
    """Select the replay action contract without reinterpreting historical archives."""

    return (
        INDEPENDENT_PEDALS_ACTION_CONTRACT
        if config.algorithm.name == "hybrid_crossq_v1"
        else EXCLUSIVE_PEDALS_ACTION_CONTRACT
    )

_CHECKPOINT_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "training_source",
        "effective_device",
        "config",
        "continuation_identity",
        "lineage",
        "learner",
        "replay",
        "normalization",
        "environment_state",
        "counters",
        "achievements",
        "status",
        "parameter_change",
        "distributed_runtime",
        "n_step_accumulator",
    }
)
_LEGACY_CHECKPOINT_FIELDS = frozenset(
    field for field in _CHECKPOINT_FIELDS if field != "n_step_accumulator"
)
_COUNTER_FIELDS = frozenset(
    {
        "environment_steps",
        "training_updates",
        "episodes_started",
        "episodes_completed",
        "automatic_resets",
        "finishes",
    }
)
_ACHIEVEMENT_FIELDS = frozenset({"best_progress_m", "best_finish_time_ms"})
_STATUS_FIELDS = frozenset({"stopped_reason", "interrupted"})
_LEARNER_FIELDS = frozenset(
    {
        "schema_version",
        "algorithm",
        "observation_dim",
        "action_dim",
        "seed",
        "updates",
        "config",
        "actor",
        "critic",
        "target_critic",
        "actor_optimizer",
        "critic_optimizer",
        "log_alpha",
        "alpha_optimizer",
        "numpy_random_state",
        "python_random_state",
        "torch_random_state",
    }
)
_REPLAY_FIELDS = frozenset(
    {
        "schema_version",
        "capacity",
        "observation_dim",
        "action_dim",
        "storage_dtype",
        "component_names",
        "position",
        "size",
        "total_inserted",
        "rng_state",
        "data",
    }
)
_PROTECTED_SUCCESS_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "capacity",
        "samples_per_batch",
        "successful_episodes_archived",
        "successful_transitions_archived",
        "retained_episode_lengths",
        "replay",
    }
)
_RUNTIME_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "lineage_id",
        "migration_bundle_sha256",
        "parent_checkpoint_sha256",
        "transition_id",
        "transition_sha256",
        "actor_revision",
        "actor_source_transition_id",
        "actor_source_training_updates",
        "learner_gpu_generator_state",
        "learner_gpu_rng_derivation",
        "collector_action_rng_derivation",
        "bitwise_equivalent_to_synchronous_stream",
        "core_state_sha256",
        "resume_eligible",
        "clean_stop_reason",
        "service_generation",
        "resume_parent_checkpoint_sha256",
        "resume_parent_transition_id",
        "resume_parent_transition_sha256",
        "environment_temporal_state_restored",
        "policy_guard_diagnostics",
    }
)
_RUNTIME_V2_LEGACY_FIELDS = frozenset(
    field for field in _RUNTIME_FIELDS if field != "policy_guard_diagnostics"
)
_RUNTIME_V1_FIELDS = frozenset(
    {
        "schema_version",
        "run_id",
        "lineage_id",
        "migration_bundle_sha256",
        "parent_checkpoint_sha256",
        "transition_id",
        "transition_sha256",
        "actor_revision",
        "actor_source_transition_id",
        "actor_source_training_updates",
        "learner_gpu_generator_state",
        "learner_gpu_rng_derivation",
        "collector_action_rng_derivation",
        "bitwise_equivalent_to_synchronous_stream",
        "core_state_sha256",
    }
)


class DistributedLearnerError(RuntimeError):
    """Raised when the learner/replay/counter lineage would cease to be exact."""


def require_crossq_fresh_start(
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    *,
    chain_anchor_sha256: str = ZERO_CHAIN_SHA256,
    resuming: bool = False,
) -> None:
    """Admit this bounded fresh CrossQ pilot, never reinterpret an old QR lineage."""
    crossq = config.algorithm.name == "hybrid_crossq_v1"
    if crossq != (bundle.kind == CROSSQ_BRANCH_KIND):
        raise DistributedLearnerError("CrossQ algorithm and explicit migration kind must match")
    if not crossq:
        return
    if resuming or chain_anchor_sha256 != ZERO_CHAIN_SHA256:
        raise DistributedLearnerError("CrossQ pilot requires fresh ZERO chain; resume unsupported")
    branch = bundle.provenance.get("branch")
    if (not isinstance(branch, dict)
            or branch.get("initial_transition_sha256") != ZERO_CHAIN_SHA256):
        raise DistributedLearnerError("CrossQ pilot must declare a fresh ZERO transition chain")
    counters = bundle.migrated_checkpoint.get("counters")
    if (not isinstance(counters, dict) or set(counters) != _COUNTER_FIELDS
            or any(type(value) is not int or value != 0 for value in counters.values())):
        raise DistributedLearnerError("CrossQ pilot requires fresh zero counters")


def _verify_crossq_installed_state(
    *, bundle: DistributedMigrationBundle, learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any], protected_state: Mapping[str, Any] | None,
    n_step_state: Mapping[str, Any], diagnostics: PolicyGuardDiagnostics,
) -> None:
    """Before publication prove the new learner retained every fresh bootstrap value."""
    expected = bundle.migrated_checkpoint
    for observed, value, label in (
        (learner_state, expected["learner"], "learner"),
        (replay_state, expected["replay"], "replay"),
        (protected_state, expected["protected_success_replay"], "protected replay"),
        (n_step_state, expected["n_step_accumulator"], "one-step accumulator"),
        (diagnostics.to_state_dict(), PolicyGuardDiagnostics().to_state_dict(), "diagnostics"),
    ):
        if state_digest(observed) != state_digest(value):
            raise DistributedLearnerError("installed CrossQ initial " + label + " differs")


def require_soft_return_pair_fresh_start(
    bundle: DistributedMigrationBundle,
    *,
    chain_anchor_sha256: str = ZERO_CHAIN_SHA256,
    resuming: bool = False,
) -> None:
    """Explicit fresh objective pilots have no inherited chain or executable resume."""

    if bundle.kind not in {
        QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    }:
        return
    label = ("fixed-source temperature" if bundle.kind
             == QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND else "soft-return pair")
    if resuming or chain_anchor_sha256 != ZERO_CHAIN_SHA256:
        raise DistributedLearnerError(
            label + " requires a fresh ZERO transition chain; resume is unsupported"
        )
    branch = bundle.provenance.get("branch")
    if not isinstance(branch, dict) or branch.get("initial_transition_sha256") != ZERO_CHAIN_SHA256:
        raise DistributedLearnerError(
            label + " must declare its fresh ZERO transition chain"
        )
    counters = bundle.migrated_checkpoint.get("counters")
    achievements = bundle.migrated_checkpoint.get("achievements")
    if (
        not isinstance(counters, dict)
        or set(counters) != _COUNTER_FIELDS
        or any(type(value) is not int or value != 0 for value in counters.values())
        or not isinstance(achievements, dict)
        or set(achievements) != _ACHIEVEMENT_FIELDS
        or type(achievements["best_progress_m"]) not in {int, float}
        or achievements["best_progress_m"] != 0
        or achievements["best_finish_time_ms"] is not None
    ):
        raise DistributedLearnerError(
            label + " requires fresh zero counters and achievements"
        )


def _require_temperature_control_branch(
    config: ProjectConfig, bundle: DistributedMigrationBundle,
) -> None:
    """Never silently enable or ignore the fixed-temperature learning objective."""
    control = getattr(config, "temperature_control", None)
    fixed = bundle.kind in {
        QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    }
    if (control is not None) != fixed or (
        control is not None
        and dataclasses.asdict(control) != {"mode": "fixed_source_v1"}
    ):
        raise DistributedLearnerError(
            "fixed-source temperature control and its explicit migration kind must match"
        )


def validate_additional_evaluation_gate_relative_steps(
    steps: tuple[int, ...],
) -> tuple[int, ...]:
    """Validate a bounded runtime-only schedule without changing training identity."""

    if (
        type(steps) is not tuple
        or len(steps) > 16
        or any(type(step) is not int or step <= 0 for step in steps)
        or tuple(sorted(set(steps))) != steps
    ):
        raise DistributedLearnerError(
            "additional evaluation-gate steps must be at most 16 sorted unique positive integers"
        )
    return steps


def _require_finite_sac_metrics(metrics: SACMetrics) -> None:
    """Fail closed if any numeric result from one completed SAC update is non-finite."""

    for field in dataclasses.fields(metrics):
        value = getattr(metrics, field.name)
        if value is None or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise DistributedLearnerError(
                f"SAC update metric {field.name} must be a finite number"
            )


@dataclass(slots=True)
class PolicyGuardDiagnostics:
    """Cumulative, observational policy-guard metrics across learner updates."""

    reference_kl_count: int = 0
    reference_kl_sum: float = 0.0
    reference_kl_max: float | None = None
    reference_kl_cap_violation_count: int = 0
    actor_update_kl_count: int = 0
    actor_update_kl_sum: float = 0.0
    actor_update_kl_max: float | None = None
    weighted_kl_count: int = 0
    weighted_kl_sum: float = 0.0
    weighted_kl_max: float | None = None
    base_actor_loss_count: int = 0
    base_actor_loss_sum: float = 0.0
    base_actor_loss_max: float | None = None
    actor_updates_applied: int = 0
    actor_updates_skipped: int = 0
    actor_step_kl_count: int = 0
    actor_step_kl_sum: float = 0.0
    actor_step_kl_max: float | None = None
    actor_update_rollbacks: int = 0
    # Accepted-step evidence is deliberately separate from attempted-step KL: a
    # rejected candidate may exceed the cap precisely because rollback worked.
    accepted_step_kl_count: int = 0
    accepted_step_kl_sum: float = 0.0
    accepted_step_kl_max: float | None = None
    accepted_evidence_start_applied: int = 0

    @staticmethod
    def _mean(total: float, count: int) -> float | None:
        return None if count == 0 else total / count

    @staticmethod
    def _accumulate(
        count: int,
        total: float,
        current_max: float | None,
        value: float,
    ) -> tuple[int, float, float]:
        return count + 1, total + value, value if current_max is None else max(current_max, value)

    def observe(self, metrics: SACMetrics, *, max_reference_kl: float | None) -> None:
        if metrics.actor_update_applied and metrics.actor_update_rolled_back:
            raise DistributedLearnerError("actor update cannot be both applied and rolled back")
        if metrics.actor_update_applied and metrics.step_kl is not None and (
            not math.isfinite(metrics.step_kl) or metrics.step_kl < 0
        ):
            raise DistributedLearnerError(
                "accepted actor update requires finite nonnegative step KL"
            )
        if metrics.actor_update_applied:
            self.actor_updates_applied += 1
            if metrics.step_kl is None:
                # Optional KL remains supported for historical/unguarded callers.
                # This explicit uncovered count prevents inventing a zero sample.
                self.accepted_evidence_start_applied += 1
        else:
            self.actor_updates_skipped += 1
        if metrics.actor_update_rolled_back:
            self.actor_update_rollbacks += 1

        if metrics.actor_update_applied and metrics.step_kl is not None:
            (
                self.accepted_step_kl_count,
                self.accepted_step_kl_sum,
                self.accepted_step_kl_max,
            ) = self._accumulate(
                self.accepted_step_kl_count,
                self.accepted_step_kl_sum,
                self.accepted_step_kl_max,
                float(metrics.step_kl),
            )

        # A frozen/not-due actor update reports a zero placeholder but did not take an
        # optimizer step.  Only accepted or rolled-back attempts belong in the step-KL
        # distribution.
        if metrics.step_kl is not None and (
            metrics.actor_update_applied or metrics.actor_update_rolled_back
        ):
            actor_step_kl = float(metrics.step_kl)
            (
                self.actor_step_kl_count,
                self.actor_step_kl_sum,
                self.actor_step_kl_max,
            ) = self._accumulate(
                self.actor_step_kl_count,
                self.actor_step_kl_sum,
                self.actor_step_kl_max,
                actor_step_kl,
            )

        if metrics.reference_kl is not None:
            reference_kl = float(metrics.reference_kl)
            (
                self.reference_kl_count,
                self.reference_kl_sum,
                self.reference_kl_max,
            ) = self._accumulate(
                self.reference_kl_count,
                self.reference_kl_sum,
                self.reference_kl_max,
                reference_kl,
            )
            if max_reference_kl is not None and reference_kl >= max_reference_kl:
                self.reference_kl_cap_violation_count += 1
            if metrics.actor_update_applied:
                (
                    self.actor_update_kl_count,
                    self.actor_update_kl_sum,
                    self.actor_update_kl_max,
                ) = self._accumulate(
                    self.actor_update_kl_count,
                    self.actor_update_kl_sum,
                    self.actor_update_kl_max,
                    reference_kl,
                )

        if metrics.weighted_reference_kl is not None:
            weighted_kl = float(metrics.weighted_reference_kl)
            (
                self.weighted_kl_count,
                self.weighted_kl_sum,
                self.weighted_kl_max,
            ) = self._accumulate(
                self.weighted_kl_count,
                self.weighted_kl_sum,
                self.weighted_kl_max,
                weighted_kl,
            )

        if metrics.base_actor_loss is not None:
            base_actor_loss = float(metrics.base_actor_loss)
            (
                self.base_actor_loss_count,
                self.base_actor_loss_sum,
                self.base_actor_loss_max,
            ) = self._accumulate(
                self.base_actor_loss_count,
                self.base_actor_loss_sum,
                self.base_actor_loss_max,
                base_actor_loss,
            )

    def to_state_dict(self) -> dict[str, int | float | None]:
        return {
            "schema_version": 3,
            "reference_kl_count": self.reference_kl_count,
            "reference_kl_sum": self.reference_kl_sum,
            "reference_kl_mean": self._mean(self.reference_kl_sum, self.reference_kl_count),
            "reference_kl_max": self.reference_kl_max,
            "reference_kl_cap_violation_count": self.reference_kl_cap_violation_count,
            "actor_update_kl_count": self.actor_update_kl_count,
            "actor_update_kl_sum": self.actor_update_kl_sum,
            "actor_update_kl_mean": self._mean(
                self.actor_update_kl_sum, self.actor_update_kl_count
            ),
            "actor_update_kl_max": self.actor_update_kl_max,
            "weighted_kl_count": self.weighted_kl_count,
            "weighted_kl_sum": self.weighted_kl_sum,
            "weighted_kl_mean": self._mean(self.weighted_kl_sum, self.weighted_kl_count),
            "weighted_kl_max": self.weighted_kl_max,
            "base_actor_loss_count": self.base_actor_loss_count,
            "base_actor_loss_sum": self.base_actor_loss_sum,
            "base_actor_loss_mean": self._mean(
                self.base_actor_loss_sum, self.base_actor_loss_count
            ),
            "base_actor_loss_max": self.base_actor_loss_max,
            "actor_updates_applied": self.actor_updates_applied,
            "actor_updates_skipped": self.actor_updates_skipped,
            "actor_step_kl_count": self.actor_step_kl_count,
            "actor_step_kl_sum": self.actor_step_kl_sum,
            "actor_step_kl_mean": self._mean(
                self.actor_step_kl_sum, self.actor_step_kl_count
            ),
            "actor_step_kl_max": self.actor_step_kl_max,
            "actor_update_rollbacks": self.actor_update_rollbacks,
            "accepted_step_kl_count": self.accepted_step_kl_count,
            "accepted_step_kl_sum": self.accepted_step_kl_sum,
            "accepted_step_kl_mean": self._mean(
                self.accepted_step_kl_sum, self.accepted_step_kl_count
            ),
            "accepted_step_kl_max": self.accepted_step_kl_max,
            "accepted_evidence_start_applied": self.accepted_evidence_start_applied,
        }

    def to_snapshot_fields(self) -> dict[str, int | float | None]:
        state = self.to_state_dict()
        return {
            "policy_guard_kl_count": state["reference_kl_count"],
            "policy_guard_kl_sum": state["reference_kl_sum"],
            "policy_guard_kl_mean": state["reference_kl_mean"],
            "policy_guard_kl_max": state["reference_kl_max"],
            "policy_guard_kl_cap_violation_count": state[
                "reference_kl_cap_violation_count"
            ],
            "policy_guard_actor_update_kl_count": state["actor_update_kl_count"],
            "policy_guard_actor_update_kl_sum": state["actor_update_kl_sum"],
            "policy_guard_actor_update_kl_mean": state["actor_update_kl_mean"],
            "policy_guard_actor_update_kl_max": state["actor_update_kl_max"],
            "policy_guard_weighted_kl_count": state["weighted_kl_count"],
            "policy_guard_weighted_kl_sum": state["weighted_kl_sum"],
            "policy_guard_weighted_kl_mean": state["weighted_kl_mean"],
            "policy_guard_weighted_kl_max": state["weighted_kl_max"],
            "policy_guard_base_actor_loss_count": state["base_actor_loss_count"],
            "policy_guard_base_actor_loss_sum": state["base_actor_loss_sum"],
            "policy_guard_base_actor_loss_mean": state["base_actor_loss_mean"],
            "policy_guard_base_actor_loss_max": state["base_actor_loss_max"],
            "policy_guard_actor_updates_applied": state["actor_updates_applied"],
            "policy_guard_actor_updates_skipped": state["actor_updates_skipped"],
            "policy_guard_actor_step_kl_count": state["actor_step_kl_count"],
            "policy_guard_actor_step_kl_sum": state["actor_step_kl_sum"],
            "policy_guard_actor_step_kl_mean": state["actor_step_kl_mean"],
            "policy_guard_actor_step_kl_max": state["actor_step_kl_max"],
            "policy_guard_actor_update_rollbacks": state["actor_update_rollbacks"],
            "policy_guard_accepted_step_kl_count": state["accepted_step_kl_count"],
            "policy_guard_accepted_step_kl_sum": state["accepted_step_kl_sum"],
            "policy_guard_accepted_step_kl_mean": state["accepted_step_kl_mean"],
            "policy_guard_accepted_step_kl_max": state["accepted_step_kl_max"],
            "policy_guard_accepted_evidence_start_applied": state[
                "accepted_evidence_start_applied"
            ],
        }

    @classmethod
    def from_state_dict(cls, value: Any) -> PolicyGuardDiagnostics:
        mapping = _mapping(value, "policy-guard diagnostics")
        empty = cls()
        schema_version = _integer(
            mapping.get("schema_version"),
            "policy-guard diagnostics schema",
            minimum=1,
        )
        current_keys = frozenset(empty.to_state_dict())
        accepted_keys = {
            "accepted_step_kl_count", "accepted_step_kl_sum", "accepted_step_kl_mean",
            "accepted_step_kl_max", "accepted_evidence_start_applied",
        }
        version_two_keys = current_keys - accepted_keys
        legacy_keys = version_two_keys - {
            "actor_step_kl_count",
            "actor_step_kl_sum",
            "actor_step_kl_mean",
            "actor_step_kl_max",
            "actor_update_rollbacks",
        }
        if schema_version == 1:
            _exact_keys(mapping, legacy_keys, "policy-guard diagnostics")
            normalized_mapping = dict(mapping)
            normalized_mapping.update(
                {
                    "schema_version": 2,
                    "actor_step_kl_count": 0,
                    "actor_step_kl_sum": 0.0,
                    "actor_step_kl_mean": None,
                    "actor_step_kl_max": None,
                    "actor_update_rollbacks": 0,
                }
            )
            mapping = normalized_mapping
        elif schema_version == 2:
            _exact_keys(mapping, version_two_keys, "policy-guard diagnostics")
        elif schema_version == 3:
            _exact_keys(mapping, current_keys, "policy-guard diagnostics")
        else:
            raise DistributedLearnerError("policy-guard diagnostics schema mismatch")
        if schema_version in {1, 2}:
            # Historical attempted maxima cannot tell us the maximum of accepted
            # steps. Preserve their counters, but start explicit evidence now.
            mapping = dict(mapping)
            mapping.update({
                "schema_version": 3,
                "accepted_step_kl_count": 0,
                "accepted_step_kl_sum": 0.0,
                "accepted_step_kl_mean": None,
                "accepted_step_kl_max": None,
                "accepted_evidence_start_applied": mapping["actor_updates_applied"],
            })

        counts = {
            name: _integer(mapping[name], f"policy-guard diagnostics {name}")
            for name in (
                "reference_kl_count",
                "reference_kl_cap_violation_count",
                "actor_update_kl_count",
                "weighted_kl_count",
                "base_actor_loss_count",
                "actor_updates_applied",
                "actor_updates_skipped",
                "actor_step_kl_count",
                "actor_update_rollbacks",
                "accepted_step_kl_count",
                "accepted_evidence_start_applied",
            )
        }
        sums = {
            name: _finite_float(mapping[name], f"policy-guard diagnostics {name}")
            for name in (
                "reference_kl_sum",
                "actor_update_kl_sum",
                "weighted_kl_sum",
                "base_actor_loss_sum",
                "actor_step_kl_sum",
                "accepted_step_kl_sum",
            )
        }
        maxima = {
            name: (
                None
                if mapping[name] is None
                else _finite_float(mapping[name], f"policy-guard diagnostics {name}")
            )
            for name in (
                "reference_kl_max",
                "actor_update_kl_max",
                "weighted_kl_max",
                "base_actor_loss_max",
                "actor_step_kl_max",
                "accepted_step_kl_max",
            )
        }
        for name in (
            "reference_kl_mean",
            "actor_update_kl_mean",
            "weighted_kl_mean",
            "base_actor_loss_mean",
            "actor_step_kl_mean",
            "accepted_step_kl_mean",
        ):
            if mapping[name] is not None:
                _finite_float(mapping[name], f"policy-guard diagnostics {name}")

        restored = cls(
            reference_kl_count=counts["reference_kl_count"],
            reference_kl_sum=sums["reference_kl_sum"],
            reference_kl_max=maxima["reference_kl_max"],
            reference_kl_cap_violation_count=counts[
                "reference_kl_cap_violation_count"
            ],
            actor_update_kl_count=counts["actor_update_kl_count"],
            actor_update_kl_sum=sums["actor_update_kl_sum"],
            actor_update_kl_max=maxima["actor_update_kl_max"],
            weighted_kl_count=counts["weighted_kl_count"],
            weighted_kl_sum=sums["weighted_kl_sum"],
            weighted_kl_max=maxima["weighted_kl_max"],
            base_actor_loss_count=counts["base_actor_loss_count"],
            base_actor_loss_sum=sums["base_actor_loss_sum"],
            base_actor_loss_max=maxima["base_actor_loss_max"],
            actor_updates_applied=counts["actor_updates_applied"],
            actor_updates_skipped=counts["actor_updates_skipped"],
            actor_step_kl_count=counts["actor_step_kl_count"],
            actor_step_kl_sum=sums["actor_step_kl_sum"],
            actor_step_kl_max=maxima["actor_step_kl_max"],
            actor_update_rollbacks=counts["actor_update_rollbacks"],
            accepted_step_kl_count=counts["accepted_step_kl_count"],
            accepted_step_kl_sum=sums["accepted_step_kl_sum"],
            accepted_step_kl_max=maxima["accepted_step_kl_max"],
            accepted_evidence_start_applied=counts["accepted_evidence_start_applied"],
        )
        total_updates = restored.actor_updates_applied + restored.actor_updates_skipped
        if (
            restored.reference_kl_cap_violation_count > restored.reference_kl_count
            or restored.actor_update_kl_count > restored.actor_updates_applied
            or restored.actor_update_rollbacks > restored.actor_updates_skipped
            or restored.actor_step_kl_count
            > restored.actor_updates_applied + restored.actor_update_rollbacks
            or restored.accepted_evidence_start_applied > restored.actor_updates_applied
            or restored.accepted_step_kl_count
            != restored.actor_updates_applied - restored.accepted_evidence_start_applied
            or restored.accepted_step_kl_count > restored.actor_step_kl_count
            or restored.accepted_step_kl_sum < 0
            or (restored.accepted_step_kl_max is not None and restored.accepted_step_kl_max < 0)
            or any(
                count > total_updates
                for count in (
                    restored.reference_kl_count,
                    restored.weighted_kl_count,
                    restored.base_actor_loss_count,
                )
            )
        ):
            raise DistributedLearnerError("policy-guard diagnostics counts are inconsistent")
        for count, total, maximum in (
            (
                restored.reference_kl_count,
                restored.reference_kl_sum,
                restored.reference_kl_max,
            ),
            (
                restored.actor_update_kl_count,
                restored.actor_update_kl_sum,
                restored.actor_update_kl_max,
            ),
            (
                restored.weighted_kl_count,
                restored.weighted_kl_sum,
                restored.weighted_kl_max,
            ),
            (
                restored.base_actor_loss_count,
                restored.base_actor_loss_sum,
                restored.base_actor_loss_max,
            ),
            (
                restored.actor_step_kl_count,
                restored.actor_step_kl_sum,
                restored.actor_step_kl_max,
            ),
            (
                restored.accepted_step_kl_count,
                restored.accepted_step_kl_sum,
                restored.accepted_step_kl_max,
            ),
        ):
            if count == 0:
                if total != 0.0 or maximum is not None:
                    raise DistributedLearnerError(
                        "empty policy-guard diagnostic aggregate is nonzero"
                    )
            elif maximum is None:
                raise DistributedLearnerError("policy-guard diagnostic maximum is missing")
            elif maximum < total / count and not math.isclose(
                maximum,
                total / count,
                rel_tol=1e-12,
                abs_tol=1e-15,
            ):
                raise DistributedLearnerError("policy-guard diagnostic maximum is invalid")
        if dict(mapping) != restored.to_state_dict():
            raise DistributedLearnerError(
                "policy-guard diagnostic means do not match exact count/sum state"
            )
        return restored


@dataclass(frozen=True, slots=True)
class DistributedLearnerStep:
    transition_id: int
    environment_steps: int
    training_updates: int
    updates_performed: int
    actor_revision: int
    actor_published: bool
    champion_progress_saved: bool
    champion_time_saved: bool
    checkpointed: bool
    evaluation_gate_relative_step: int | None
    update_elapsed_ms: float
    last_metrics: dict[str, float | bool] | None


@dataclass(frozen=True, slots=True)
class DistributedLearnerSnapshot:
    environment_steps: int
    training_updates: int
    replay_size: int
    replay_total_inserted: int
    actor_revision: int
    actor_source_transition_id: int
    actor_source_training_updates: int
    checkpointed_transition_id: int
    checkpointed_transition_sha256: str
    best_progress_m: float
    best_finish_time_ms: int | None
    policy_guard_kl_count: int = 0
    policy_guard_kl_sum: float = 0.0
    policy_guard_kl_mean: float | None = None
    policy_guard_kl_max: float | None = None
    policy_guard_kl_cap_violation_count: int = 0
    policy_guard_actor_update_kl_count: int = 0
    policy_guard_actor_update_kl_sum: float = 0.0
    policy_guard_actor_update_kl_mean: float | None = None
    policy_guard_actor_update_kl_max: float | None = None
    policy_guard_weighted_kl_count: int = 0
    policy_guard_weighted_kl_sum: float = 0.0
    policy_guard_weighted_kl_mean: float | None = None
    policy_guard_weighted_kl_max: float | None = None
    policy_guard_base_actor_loss_count: int = 0
    policy_guard_base_actor_loss_sum: float = 0.0
    policy_guard_base_actor_loss_mean: float | None = None
    policy_guard_base_actor_loss_max: float | None = None
    policy_guard_actor_updates_applied: int = 0
    policy_guard_actor_updates_skipped: int = 0
    policy_guard_actor_step_kl_count: int = 0
    policy_guard_actor_step_kl_sum: float = 0.0
    policy_guard_actor_step_kl_mean: float | None = None
    policy_guard_actor_step_kl_max: float | None = None
    policy_guard_actor_update_rollbacks: int = 0
    policy_guard_accepted_step_kl_count: int = 0
    policy_guard_accepted_step_kl_sum: float = 0.0
    policy_guard_accepted_step_kl_mean: float | None = None
    policy_guard_accepted_step_kl_max: float | None = None
    policy_guard_accepted_evidence_start_applied: int = 0


@dataclass(frozen=True, slots=True)
class EvaluationGateArtifact:
    relative_environment_steps: int
    environment_steps: int
    training_updates: int
    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class DistributedResumeState:
    """Strictly validated clean-stop state from a prior distributed service generation."""

    source_path: Path
    source_sha256: str
    payload: dict[str, Any]
    environment_steps: int
    training_updates: int
    episodes_started: int
    episodes_completed: int
    automatic_resets: int
    finishes: int
    best_progress_m: float
    best_finish_time_ms: int | None
    transition_sha256: str
    actor_revision: int
    actor_source_transition_id: int
    actor_source_training_updates: int
    prior_service_generation: int
    clean_stop_reason: str
    core_state_sha256: str
    source_runtime_schema_version: int
    legacy_v1_attestation_provenance: dict[str, Any] | None
    protected_success_state: dict[str, Any] | None
    policy_guard_diagnostics: PolicyGuardDiagnostics
    # ``None`` identifies a legacy one-step checkpoint whose historical core digest did
    # not include a separate pending-return state.
    n_step_accumulator_state: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class LegacyV1CleanStopAttestation:
    """Explicit immutable evidence required to promote a runtime-v1 proof checkpoint."""

    summary_path: Path
    summary_sha256: str
    watermark_path: Path
    watermark_sha256: str
    collector_spool_manifest_path: Path
    collector_spool_manifest_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DistributedLearnerError(f"{context} must be an object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: frozenset[str], context: str) -> None:
    observed = frozenset(value)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise DistributedLearnerError(
            f"{context} fields do not match schema; missing={missing}, unknown={unknown}"
        )


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DistributedLearnerError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DistributedLearnerError(f"{context} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise DistributedLearnerError(f"{context} must be a finite number")
    return result


def _sha256(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise DistributedLearnerError(f"{context} must be a SHA-256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise DistributedLearnerError(f"{context} must be a SHA-256 digest")
    return normalized


def _core_state_digest(
    learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any],
    generator_state: Any,
    protected_success_state: Mapping[str, Any] | None = None,
    n_step_accumulator_state: Mapping[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "learner": learner_state,
        "replay": replay_state,
        "generator": generator_state,
    }
    if protected_success_state is not None:
        payload["protected_success_replay"] = protected_success_state
    if n_step_accumulator_state is not None:
        payload["n_step_accumulator"] = n_step_accumulator_state
    return state_digest(payload)


def _verify_reference_penalty_installed_state(
    *,
    bundle: DistributedMigrationBundle,
    learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any],
    generator_state: Any,
    protected_state: Mapping[str, Any] | None,
    n_step_state: Mapping[str, Any],
    diagnostics: PolicyGuardDiagnostics,
) -> None:
    """Fail before actor publication if a coefficient-only installation lost state.

    Bundle validation separately proves the pinned inverse migration. This comparison
    proves the factory actually installed that entire admitted learning state, including
    sampler streams and the empty n-step accumulator's active/closed sequence keys.
    """
    if bundle.kind != REFERENCE_PENALTY_BRANCH_KIND:
        raise DistributedLearnerError("reference-penalty installation requires its exact kind")
    source = bundle.migrated_checkpoint
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        dict(learner_state),
        dict(replay_state),
        source_learner_state=source["learner"],
        source_replay_state=source["replay"],
    )
    observed = _core_state_digest(
        observed_learner, observed_replay, generator_state, protected_state, n_step_state
    )
    expected = _core_state_digest(
        source["learner"],
        source["replay"],
        bundle.learner_gpu_rng.reference_cpu_state,
        source["protected_success_replay"],
        source["n_step_accumulator"],
    )
    if not hmac.compare_digest(observed, expected):
        raise DistributedLearnerError(
            "reference-penalty factory did not preserve full learning state"
        )
    if state_digest(diagnostics.to_state_dict()) != state_digest(
        source["distributed_runtime"]["policy_guard_diagnostics"]
    ):
        raise DistributedLearnerError(
            "reference-penalty factory changed inherited guard diagnostics"
        )


def _verify_critic_lr_installed_state(
    *, bundle: DistributedMigrationBundle, learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any], generator_state: Any,
    protected_state: Mapping[str, Any] | None, n_step_state: Mapping[str, Any],
    diagnostics: PolicyGuardDiagnostics,
    installed_temperature_control: TemperatureControlConfig | None,
    installed_target_entropy: float,
) -> None:
    """Bind the installed FULL397b state to the validated LR-only migration."""
    if bundle.kind != CRITIC_LR_BRANCH_KIND:
        raise DistributedLearnerError("critic-LR installation requires its exact kind")
    source = bundle.migrated_checkpoint
    expected_learner = source["learner"]
    optimizer = learner_state.get("critic_optimizer")
    algorithm = learner_state.get("config")
    groups = optimizer.get("param_groups") if isinstance(optimizer, Mapping) else None
    if (
        installed_temperature_control is not None
        or learner_state.get("temperature_control") is not None
        or not isinstance(algorithm, Mapping) or algorithm.get("critic_lr") != 3e-5
        or not isinstance(groups, list) or not groups
        or any(not isinstance(group, dict) or type(group.get("lr")) is not float
               or group["lr"] != 3e-5 for group in groups)
        or type(installed_target_entropy) is not float
        or installed_target_entropy != -1.0 + 0.98 * math.log(float(DEFAULT_PEDAL_MODES))
    ):
        raise DistributedLearnerError("critic-LR actual optimizer/config/automatic alpha differs")
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        dict(learner_state), dict(replay_state), source_learner_state=expected_learner,
        source_replay_state=source["replay"],
    )
    observed = _core_state_digest(
        observed_learner, observed_replay, generator_state, protected_state, n_step_state,
    )
    expected = _core_state_digest(
        expected_learner, source["replay"], bundle.learner_gpu_rng.reference_cpu_state,
        source["protected_success_replay"], source["n_step_accumulator"],
    )
    if not hmac.compare_digest(observed, expected):
        raise DistributedLearnerError("critic-LR factory did not preserve full learning state")
    inherited = PolicyGuardDiagnostics.from_state_dict(
        copy.deepcopy(source["distributed_runtime"]["policy_guard_diagnostics"])
    )
    if state_digest(diagnostics.to_state_dict()) != state_digest(inherited.to_state_dict()):
        raise DistributedLearnerError("critic-LR factory changed inherited guard diagnostics")


def _verify_target_truncation_installed_state(
    *,
    bundle: DistributedMigrationBundle,
    learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any],
    generator_state: Any,
    protected_state: Mapping[str, Any] | None,
    n_step_state: Mapping[str, Any],
    diagnostics: PolicyGuardDiagnostics,
) -> None:
    """Verify the whole admitted drop-only state before the first actor is published."""
    if bundle.kind != TARGET_TRUNCATION_BRANCH_KIND:
        raise DistributedLearnerError("target-truncation installation requires its exact kind")
    source = bundle.migrated_checkpoint
    guard = source["learner"]["policy_guard"]
    if (type(source["learner"]["config"]["drop_top_quantiles"]) is not int
            or source["learner"]["config"]["drop_top_quantiles"] != 4
            or guard["config"]["kl_coefficient"] != 0.1
            or guard["anchor_start_updates"] != 1250445
            or guard["unfreeze_update"] != 1255445):
        raise DistributedLearnerError("target-truncation installation changed the fixed drop/guard")
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        dict(learner_state), dict(replay_state),
        source_learner_state=source["learner"], source_replay_state=source["replay"],
    )
    observed = _core_state_digest(
        observed_learner, observed_replay, generator_state, protected_state, n_step_state,
    )
    expected = _core_state_digest(
        source["learner"], source["replay"], bundle.learner_gpu_rng.reference_cpu_state,
        source["protected_success_replay"], source["n_step_accumulator"],
    )
    if not hmac.compare_digest(observed, expected):
        raise DistributedLearnerError(
            "target-truncation factory did not preserve full learning state"
        )
    if state_digest(diagnostics.to_state_dict()) != state_digest(
        source["distributed_runtime"]["policy_guard_diagnostics"]
    ):
        raise DistributedLearnerError(
            "target-truncation factory changed inherited guard diagnostics"
        )


def _verify_target_entropy_installed_state(
    *, bundle: DistributedMigrationBundle, learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any], generator_state: Any,
    protected_state: Mapping[str, Any] | None, n_step_state: Mapping[str, Any],
    diagnostics: PolicyGuardDiagnostics, installed_target_entropy: float,
) -> None:
    """Prove the complete entropy-only state was installed before actor publication."""
    if bundle.kind != TARGET_ENTROPY_BRANCH_KIND:
        raise DistributedLearnerError("target-entropy installation requires its exact kind")
    source = bundle.migrated_checkpoint
    guard = source["learner"]["policy_guard"]
    algorithm = source["learner"]["config"]
    if (type(installed_target_entropy) is not float or installed_target_entropy != -2.0
            or type(algorithm["target_entropy"]) is not float or algorithm["target_entropy"] != -2.0
            or type(algorithm["drop_top_quantiles"]) is not int
            or algorithm["drop_top_quantiles"] != 0
            or guard["config"]["kl_coefficient"] != 0.1
            or guard["anchor_start_updates"] != 1250445
            or guard["unfreeze_update"] != 1255445):
        raise DistributedLearnerError("target-entropy installation changed fixed entropy/guard")
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        dict(learner_state), dict(replay_state), source_learner_state=source["learner"],
        source_replay_state=source["replay"],
    )
    observed = _core_state_digest(
        observed_learner, observed_replay, generator_state, protected_state, n_step_state,
    )
    expected = _core_state_digest(
        source["learner"], source["replay"], bundle.learner_gpu_rng.reference_cpu_state,
        source["protected_success_replay"], source["n_step_accumulator"],
    )
    if not hmac.compare_digest(observed, expected):
        raise DistributedLearnerError("target-entropy factory did not preserve full learning state")
    if state_digest(diagnostics.to_state_dict()) != state_digest(
        source["distributed_runtime"]["policy_guard_diagnostics"]
    ):
        raise DistributedLearnerError("target-entropy factory changed inherited guard diagnostics")


def _verify_full_state_fixed_source_temperature_installed_state(
    *, bundle: DistributedMigrationBundle, learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any], generator_state: Any,
    protected_state: Mapping[str, Any] | None, n_step_state: Mapping[str, Any],
    diagnostics: PolicyGuardDiagnostics,
    installed_temperature_control: TemperatureControlConfig | None,
    installed_target_entropy: float,
) -> None:
    """Check the distinct FULL-C78 fixed objective before publishing its first actor.

    The migration validator establishes immutable source provenance. This check
    independently binds the actually installed learning state to that validated
    bundle, including populated alpha Adam, inherited diagnostics and n5 boundary.
    """
    from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
        SOURCE_LOG_ALPHA_SHA256,
    )

    if bundle.kind != QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND:
        raise DistributedLearnerError("FULL fixed-temperature installation requires its exact kind")
    source = bundle.migrated_checkpoint
    expected_learner = source["learner"]
    algorithm = expected_learner["config"]
    guard = expected_learner["policy_guard"]
    branch = bundle.provenance.get("branch")
    if (
        type(installed_temperature_control) is not TemperatureControlConfig
        or dataclasses.asdict(installed_temperature_control) != {"mode": "fixed_source_v1"}
        or expected_learner.get("temperature_control") != {"mode": "fixed_source_v1"}
        or type(algorithm["n_step"]) is not int or algorithm["n_step"] != 5
        or algorithm["target_entropy"] != "auto"
        or type(algorithm["drop_top_quantiles"]) is not int
        or algorithm["drop_top_quantiles"] != 0
        or guard["config"]["kl_coefficient"] != 0.1
        or guard["config"]["max_reference_kl"] != 10.0
        or guard["anchor_start_updates"] != 1250445
        or guard["unfreeze_update"] != 1255445
        or type(installed_target_entropy) is not float
        or installed_target_entropy != -1.0 + 0.98 * math.log(float(DEFAULT_PEDAL_MODES))
        or not isinstance(branch, dict)
        or branch.get("temperature_control") != {"mode": "fixed_source_v1"}
        or branch.get("alpha_optimizer_updates_permitted") != 0
        or state_digest(expected_learner["log_alpha"]) != SOURCE_LOG_ALPHA_SHA256
        or branch.get("fixed_source_log_alpha_sha256") != SOURCE_LOG_ALPHA_SHA256
        or branch.get("preserved_source_alpha_optimizer_sha256")
        != state_digest(expected_learner["alpha_optimizer"])
        or not expected_learner["alpha_optimizer"].get("state")
    ):
        raise DistributedLearnerError("FULL fixed-temperature installation changed objective/guard")
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        dict(learner_state), dict(replay_state), source_learner_state=expected_learner,
        source_replay_state=source["replay"],
    )
    observed = _core_state_digest(
        observed_learner, observed_replay, generator_state, protected_state, n_step_state,
    )
    expected = _core_state_digest(
        expected_learner, source["replay"], bundle.learner_gpu_rng.reference_cpu_state,
        source["protected_success_replay"], source["n_step_accumulator"],
    )
    if not hmac.compare_digest(observed, expected):
        raise DistributedLearnerError("FULL fixed-temperature factory did not preserve full state")
    expected_diagnostics = PolicyGuardDiagnostics.from_state_dict(
        copy.deepcopy(source["distributed_runtime"]["policy_guard_diagnostics"])
    )
    if state_digest(diagnostics.to_state_dict()) != state_digest(
        expected_diagnostics.to_state_dict()
    ):
        raise DistributedLearnerError(
            "FULL fixed-temperature factory changed inherited diagnostics"
        )


def _states_matching_checkpoint_schema(
    learner_state: Mapping[str, Any],
    replay_state: Mapping[str, Any],
    *,
    source_learner_state: Mapping[str, Any],
    source_replay_state: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project restored additive defaults back onto the source checkpoint schema.

    This is used only for the immutable core-state verification.  In memory, legacy replay
    rows retain their explicit synthesized one-step horizons.
    """

    learner = copy.deepcopy(dict(learner_state))
    source_config = source_learner_state.get("config")
    learner_config = learner.get("config")
    if isinstance(source_config, Mapping) and isinstance(learner_config, dict):
        for name, default in LEGACY_ALGORITHM_DEFAULTS.items():
            if name not in source_config and learner_config.get(name) == default:
                learner_config.pop(name)
        if (
            "pedal_modes" not in source_config
            and learner_config.get("pedal_modes") == DEFAULT_PEDAL_MODES
        ):
            learner_config.pop("pedal_modes")

    replay = copy.deepcopy(dict(replay_state))
    source_data = source_replay_state.get("data")
    replay_data = replay.get("data")
    if (
        isinstance(source_data, Mapping)
        and "n_steps" not in source_data
        and isinstance(replay_data, dict)
    ):
        replay_data.pop("n_steps", None)
    return learner, replay


def _state_difference_paths(
    expected: Any,
    observed: Any,
    *,
    prefix: str,
    limit: int = 24,
) -> list[str]:
    """Return bounded leaf paths whose canonical checkpoint digests differ."""

    differences: list[str] = []

    def visit(left: Any, right: Any, path: str) -> None:
        if len(differences) >= limit:
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            left_keys = set(left)
            right_keys = set(right)
            for key in sorted(left_keys - right_keys, key=repr):
                differences.append(f"{path}.{key!s} (missing)")
                if len(differences) >= limit:
                    return
            for key in sorted(right_keys - left_keys, key=repr):
                differences.append(f"{path}.{key!s} (unexpected)")
                if len(differences) >= limit:
                    return
            for key in sorted(left_keys & right_keys, key=repr):
                visit(left[key], right[key], f"{path}.{key!s}")
                if len(differences) >= limit:
                    return
            return
        if (
            isinstance(left, (list, tuple))
            and isinstance(right, type(left))
        ):
            if len(left) != len(right):
                differences.append(
                    f"{path} (length {len(left)} != {len(right)})"
                )
                return
            for index, (left_item, right_item) in enumerate(
                zip(left, right, strict=True)
            ):
                visit(left_item, right_item, f"{path}[{index}]")
                if len(differences) >= limit:
                    return
            return
        if state_digest(left) != state_digest(right):
            differences.append(path)

    visit(expected, observed, prefix)
    return differences


def _validate_protected_success_state(
    value: Any,
    *,
    config: ProjectConfig,
    observation_dim: int,
    source_checkpoint_sha256: str,
) -> dict[str, Any] | None:
    protected_config = config.protected_replay
    if protected_config is None:
        if value is not None:
            raise DistributedLearnerError(
                "checkpoint unexpectedly contains protected-success replay state"
            )
        return None
    mapping = _mapping(value, "protected-success replay")
    if protected_config.retention_policy != "legacy_fifo_success_v1":
        archive = EpisodeSuccessReplayArchive(
            protected_config.capacity,
            observation_dim,
            retention_policy=protected_config.retention_policy,
            top_k_episodes=protected_config.top_k_episodes,
            source_checkpoint_sha256=source_checkpoint_sha256,
            samples_per_batch=protected_config.samples_per_batch,
            storage_dtype=config.replay.storage_dtype,
            seed=config.experiment.seed,
            n_step=config.algorithm.n_step,
            gamma=config.algorithm.gamma,
            action_contract=_protected_episode_action_contract(config),
        )
        try:
            archive.load_state_dict(mapping)
        except EliteReplayError as exc:
            raise DistributedLearnerError(
                f"episode-aware protected replay is invalid: {exc}"
            ) from exc
        return copy.deepcopy(dict(mapping))
    _exact_keys(mapping, _PROTECTED_SUCCESS_FIELDS, "protected-success replay")
    if mapping["schema_version"] != 1 or mapping["kind"] != "protected_success_replay":
        raise DistributedLearnerError("protected-success replay schema/kind mismatch")
    if (
        mapping["capacity"] != protected_config.capacity
        or mapping["samples_per_batch"] != protected_config.samples_per_batch
    ):
        raise DistributedLearnerError("protected-success replay configuration drifted")
    episodes = _integer(
        mapping["successful_episodes_archived"], "protected successful episodes"
    )
    transitions = _integer(
        mapping["successful_transitions_archived"], "protected successful transitions"
    )
    raw_lengths = mapping["retained_episode_lengths"]
    if not isinstance(raw_lengths, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in raw_lengths
    ):
        raise DistributedLearnerError("protected retained episode lengths are invalid")
    retained_lengths = [int(value) for value in raw_lengths]
    replay_state = _mapping(mapping["replay"], "protected-success replay buffer")
    _exact_keys(replay_state, _REPLAY_FIELDS, "protected-success replay buffer")
    probe = ReplayBuffer(
        protected_config.capacity,
        observation_dim,
        storage_dtype=config.replay.storage_dtype,
        seed=config.experiment.seed,
    )
    try:
        probe.load_state_dict(copy.deepcopy(dict(replay_state)))
    except ValueError as exc:
        raise DistributedLearnerError(f"protected-success replay is invalid: {exc}") from exc
    if transitions < probe.size or transitions != probe.total_inserted:
        raise DistributedLearnerError("protected-success replay archive counters are inconsistent")
    if sum(retained_lengths) != probe.size:
        raise DistributedLearnerError(
            "protected-success retained episode lengths do not match size"
        )
    if len(retained_lengths) > episodes:
        raise DistributedLearnerError(
            "protected-success retained episode count exceeds archive count"
        )
    if episodes == 0 and transitions != 0:
        raise DistributedLearnerError("protected-success replay has transitions but no episodes")
    return copy.deepcopy(dict(mapping))


def _validate_n_step_accumulator_state(
    value: Any,
    *,
    config: ProjectConfig,
    observation_dim: int,
    action_dim: int,
    component_names: tuple[str, ...],
) -> dict[str, Any] | None:
    """Validate new pending-return state while admitting historical one-step finals."""

    if value is None:
        if config.algorithm.n_step != 1:
            raise DistributedLearnerError(
                "multi-step resume checkpoint has no n-step accumulator state"
            )
        return None
    mapping = _mapping(value, "n-step accumulator")
    try:
        probe = NStepAccumulator(
            n_step=config.algorithm.n_step,
            gamma=config.algorithm.gamma,
            observation_dim=observation_dim,
            action_dim=action_dim,
            component_names=component_names,
        )
        probe.load_state_dict(mapping)
    except ValueError as exc:
        raise DistributedLearnerError(f"n-step accumulator state is invalid: {exc}") from exc
    return copy.deepcopy(dict(mapping))


def _atomic_torch_save(torch: Any, value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(value, temporary)
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _metrics_payload(metrics: SACMetrics | None) -> dict[str, float | bool] | None:
    if metrics is None:
        return None
    return {
        name: value if isinstance(value, bool) else float(value)
        for name, value in dataclasses.asdict(metrics).items()
        if value is not None
    }


def _best_time_progression(previous: int | None, observed: int | None) -> bool:
    if observed is None:
        return previous is None
    if observed <= 0:
        return False
    return previous is None or observed <= previous


def _load_attested_json(path: Path, expected_sha256: str, context: str) -> dict[str, Any]:
    source = path.expanduser().resolve()
    if not source.is_file():
        raise DistributedLearnerError(f"{context} does not exist: {source}")
    expected = _sha256(expected_sha256, context)
    observed_before = _sha256_file(source)
    if not hmac.compare_digest(observed_before, expected):
        raise DistributedLearnerError(f"{context} SHA-256 mismatch")
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DistributedLearnerError(f"could not read {context}: {exc}") from exc
    if _sha256_file(source) != observed_before:
        raise DistributedLearnerError(f"{context} changed while loading")
    if not isinstance(value, dict):
        raise DistributedLearnerError(f"{context} must be an object")
    return value


def _validate_legacy_v1_clean_stop_attestation(
    attestation: LegacyV1CleanStopAttestation,
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    checkpoint_bytes: int,
    run_id: str,
    lineage_id: str,
    identity_sha256: str,
    parent_sha256: str,
    observation_dim: int,
    action_dim: int,
    component_names: tuple[str, ...],
    environment_steps: int,
    training_updates: int,
    actor_revision: int,
    transition_sha256: str,
) -> None:
    """Require three independent durable facts before accepting an old runtime-v1 final."""

    summary = _load_attested_json(
        attestation.summary_path, attestation.summary_sha256, "legacy service summary"
    )
    _exact_keys(
        summary,
        frozenset(
            {
                "schema_version",
                "status",
                "error",
                "run_id",
                "lineage_id",
                "started_unix_ns",
                "ended_unix_ns",
                "learner",
                "transport",
                "latest_checkpoint",
                "latest_step",
            }
        ),
        "legacy service summary",
    )
    if (
        summary["schema_version"] != 1
        or summary["status"] != "clean_stop"
        or summary["error"] is not None
        or summary["run_id"] != run_id
        or summary["lineage_id"] != lineage_id
    ):
        raise DistributedLearnerError("legacy service summary is not the expected clean stop")
    started_ns = _integer(summary["started_unix_ns"], "legacy service start", minimum=1)
    ended_ns = _integer(summary["ended_unix_ns"], "legacy service end", minimum=1)
    if ended_ns < started_ns:
        raise DistributedLearnerError("legacy service summary timestamps regressed")

    watermark_path = attestation.watermark_path.expanduser().resolve()
    if watermark_path.parent != checkpoint_path.parent or watermark_path.name != (
        "learner-checkpoint-watermark.json"
    ):
        raise DistributedLearnerError("legacy watermark is not beside the resume checkpoint")
    watermark_payload = _load_attested_json(
        watermark_path,
        attestation.watermark_sha256,
        "legacy learner checkpoint watermark",
    )
    try:
        watermark = LearnerCheckpointWatermark.from_payload(watermark_payload)
    except (DurabilityError, ValueError) as exc:
        raise DistributedLearnerError(f"legacy learner watermark is invalid: {exc}") from exc
    if summary["latest_checkpoint"] != watermark_payload:
        raise DistributedLearnerError("legacy summary and learner watermark differ")
    if (
        watermark.checkpoint_filename != checkpoint_path.name
        or watermark.checkpoint_sha256 != checkpoint_sha256
        or watermark.checkpoint_bytes != checkpoint_bytes
        or watermark.continuation_identity_sha256 != identity_sha256
        or watermark.checkpointed_transition_id != environment_steps
        or watermark.environment_steps != environment_steps
        or watermark.training_updates != training_updates
        or watermark.actor_revision != actor_revision
        or watermark.checkpointed_transition_sha256 != transition_sha256
    ):
        raise DistributedLearnerError("legacy learner watermark does not attest the checkpoint")

    learner_summary = _mapping(summary["learner"], "legacy learner summary")
    for name, expected in (
        ("environment_steps", environment_steps),
        ("training_updates", training_updates),
        ("replay_total_inserted", environment_steps),
        ("actor_revision", actor_revision),
        ("checkpointed_transition_id", environment_steps),
        ("checkpointed_transition_sha256", transition_sha256),
    ):
        if learner_summary.get(name) != expected:
            raise DistributedLearnerError(f"legacy learner summary {name} mismatch")
    transport_summary = _mapping(summary["transport"], "legacy transport summary")
    if (
        transport_summary.get("accepted_through") != environment_steps
        or transport_summary.get("checkpointed_through") != environment_steps
        or transport_summary.get("queue_depth") != 0
        or _integer(transport_summary.get("clean_stops"), "legacy clean stops", minimum=1) < 1
    ):
        raise DistributedLearnerError("legacy transport summary did not finish durably clean")
    latest_step = _mapping(summary["latest_step"], "legacy latest learner step")
    if (
        latest_step.get("transition_id") != environment_steps
        or latest_step.get("environment_steps") != environment_steps
        or latest_step.get("training_updates") != training_updates
        or latest_step.get("actor_revision") != actor_revision
    ):
        raise DistributedLearnerError("legacy latest step differs from checkpoint state")

    spool_manifest_path = attestation.collector_spool_manifest_path.expanduser().resolve()
    if spool_manifest_path.name != "transition-log-manifest.json":
        raise DistributedLearnerError("legacy collector spool manifest filename is invalid")
    _load_attested_json(
        spool_manifest_path,
        attestation.collector_spool_manifest_sha256,
        "legacy collector spool manifest",
    )
    try:
        spool = DurableCollectorSpool.open(
            spool_manifest_path.parent,
            repair_torn_tail=False,
        )
    except (DurabilityError, OSError, ValueError) as exc:
        raise DistributedLearnerError(f"legacy collector spool is invalid: {exc}") from exc
    if not hmac.compare_digest(
        _sha256_file(spool_manifest_path),
        _sha256(
            attestation.collector_spool_manifest_sha256,
            "legacy collector spool manifest",
        ),
    ):
        raise DistributedLearnerError("legacy collector spool manifest changed while opening")
    hello = spool.current_hello()
    if (
        spool.manifest_path.resolve() != spool_manifest_path
        or spool.pending_count != 0
        or spool.pending_records()
        or spool.accepted_through != environment_steps
        or spool.checkpointed_through != environment_steps
        or spool.chain_sha256 != transition_sha256
        or hello.next_transition_id != environment_steps + 1
        or hello.run_id != run_id
        or hello.lineage_id != lineage_id
        or hello.continuation_identity_sha256 != identity_sha256
        or hello.parent_checkpoint_sha256 != parent_sha256
        or hello.observation_dim != observation_dim
        or hello.action_dim != action_dim
        or tuple(hello.reward_components) != component_names
    ):
        raise DistributedLearnerError("legacy collector spool does not attest a fully clean tail")


def _load_distributed_checkpoint(
    checkpoint: str | Path,
    *,
    expected_checkpoint_sha256: str,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    run_id: str,
    lineage_id: str,
    evaluation_only: bool,
    legacy_v1_attestation: LegacyV1CleanStopAttestation | None = None,
) -> DistributedResumeState:
    """Load one immutable checkpoint under an explicit resume or play-only contract.

    This helper is CPU-only: all tensors are mapped to CPU and no CUDA API is touched.  The
    production factory separately applies the validated state to fresh ROCm learner objects.
    """

    if not run_id or not lineage_id:
        raise DistributedLearnerError("distributed run and lineage identifiers are required")
    _require_temperature_control_branch(config, bundle)
    source = Path(checkpoint).expanduser().resolve()
    if not source.is_file():
        raise DistributedLearnerError(f"distributed resume checkpoint does not exist: {source}")
    expected_checkpoint = _sha256(expected_checkpoint_sha256, "resume checkpoint")
    observed_before = _sha256_file(source)
    if not hmac.compare_digest(observed_before, expected_checkpoint):
        raise DistributedLearnerError("distributed resume checkpoint SHA-256 mismatch")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load a distributed checkpoint") from exc
    try:
        raw = torch.load(source, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedLearnerError(
            f"could not load distributed resume checkpoint {source}: {exc}"
        ) from exc
    observed_after = _sha256_file(source)
    if not hmac.compare_digest(observed_before, observed_after):
        raise DistributedLearnerError("distributed resume checkpoint changed while loading")
    payload = _mapping(raw, "distributed resume checkpoint")
    expected_checkpoint_fields = (
        _CHECKPOINT_FIELDS
        if config.protected_replay is None
        else frozenset((*_CHECKPOINT_FIELDS, "protected_success_replay"))
    )
    legacy_checkpoint_fields = (
        _LEGACY_CHECKPOINT_FIELDS
        if config.protected_replay is None
        else frozenset((*_LEGACY_CHECKPOINT_FIELDS, "protected_success_replay"))
    )
    observed_checkpoint_fields = frozenset(payload)
    if observed_checkpoint_fields == expected_checkpoint_fields:
        raw_n_step_state = payload["n_step_accumulator"]
    elif observed_checkpoint_fields == legacy_checkpoint_fields:
        raw_n_step_state = None
    else:
        _exact_keys(payload, expected_checkpoint_fields, "distributed resume checkpoint")
        raise AssertionError("unreachable distributed checkpoint schema branch")
    if payload["schema_version"] != 2:
        raise DistributedLearnerError("distributed resume checkpoint schema must be v2")
    checkpoint_kind = payload["kind"]
    allowed_kinds = (
        {"distributed_final", "distributed_evaluation_gate"}
        if evaluation_only
        else {"distributed_final"}
    )
    if checkpoint_kind not in allowed_kinds:
        if evaluation_only:
            raise DistributedLearnerError(
                "only distributed_final or distributed_evaluation_gate may be evaluated"
            )
        raise DistributedLearnerError("only a distributed_final checkpoint can be resumed")
    is_evaluation_gate = checkpoint_kind == "distributed_evaluation_gate"
    if (
        payload["training_source"] != "continued_pure_rl_policy"
        or payload["effective_device"] != "cuda:0"
    ):
        raise DistributedLearnerError("distributed resume source/device is incompatible")

    learner_state = _mapping(payload["learner"], "distributed learner state")
    replay_state = _mapping(payload["replay"], "distributed replay state")
    expected_learner_fields = (
        _LEARNER_FIELDS
        if config.policy_guard is None
        else frozenset((*_LEARNER_FIELDS, "policy_guard"))
    )
    if config.temperature_control is not None:
        expected_learner_fields = frozenset((*expected_learner_fields, "temperature_control"))
    is_crossq = config.algorithm.name == "hybrid_crossq_v1"
    if is_crossq != (bundle.kind == CROSSQ_BRANCH_KIND):
        raise DistributedLearnerError("checkpoint CrossQ algorithm/migration kind mismatch")
    if is_crossq:
        expected_learner_fields = frozenset((*expected_learner_fields, "crossq"))
    _exact_keys(learner_state, expected_learner_fields, "distributed learner state")
    if is_crossq and (
        type(learner_state["schema_version"]) is not int or learner_state["schema_version"] != 2
        or learner_state["algorithm"] != "hybrid_crossq_v1"
        or learner_state["target_critic"] is not None
    ):
        raise DistributedLearnerError("CrossQ checkpoint requires schema2 and no target critic")
    if is_crossq:
        from tmrl_speedrun.algorithms.crossq import (
            validate_crossq_critic_state_dict,
            validate_crossq_state_metadata,
        )

        try:
            crossq_counters = validate_crossq_state_metadata(learner_state)
            import torch

            validate_crossq_critic_state_dict(
                learner_state["critic"], critic_updates=crossq_counters["critic_updates"],
                torch=torch,
            )
        except ValueError as exc:
            raise DistributedLearnerError(
                "invalid CrossQ checkpoint metadata: " + str(exc)
            ) from exc
    if config.temperature_control is not None:
        if learner_state["temperature_control"] != dataclasses.asdict(config.temperature_control):
            raise DistributedLearnerError("fixed-source temperature checkpoint mode drifted")
        initial_learner = bundle.migrated_checkpoint["learner"]
        for field in ("log_alpha", "alpha_optimizer"):
            if state_digest(learner_state[field]) != state_digest(initial_learner[field]):
                raise DistributedLearnerError(
                    "fixed-source temperature checkpoint changed " + field
                )
    _exact_keys(replay_state, _REPLAY_FIELDS, "distributed replay state")
    observation_dim = _integer(
        learner_state["observation_dim"], "learner observation_dim", minimum=1
    )
    if learner_state["action_dim"] != 3:
        raise DistributedLearnerError("distributed learner action dimension mismatch")
    protected_success_state = _validate_protected_success_state(
        payload.get("protected_success_replay"),
        config=config,
        observation_dim=observation_dim,
        source_checkpoint_sha256=_sha256(
            expected_parent_sha256, "expected parent checkpoint"
        ),
    )
    raw_component_names = replay_state.get("component_names")
    component_names = (
        tuple(raw_component_names) if isinstance(raw_component_names, (list, tuple)) else ()
    )
    n_step_accumulator_state = _validate_n_step_accumulator_state(
        raw_n_step_state,
        config=config,
        observation_dim=observation_dim,
        action_dim=3,
        component_names=component_names,
    )
    if (
        n_step_accumulator_state is not None
        and n_step_accumulator_state["pending"]
        and not is_evaluation_gate
    ):
        raise DistributedLearnerError(
            "clean-stop distributed checkpoint contains an unflushed n-step tail"
        )
    expected_identity = _continuation_identity(config, observation_dim=observation_dim)
    expected_identity_sha = _sha256(
        expected_distributed_identity_sha256, "expected distributed identity"
    )
    if expected_identity.get("sha256") != expected_identity_sha:
        raise DistributedLearnerError("runtime config/map/schema identity digest mismatch")
    if expected_identity != bundle.distributed_continuation_identity:
        raise DistributedLearnerError("runtime config/map/schema identity differs from migration")
    if payload["continuation_identity"] != expected_identity:
        raise DistributedLearnerError("resume checkpoint exact config/map/schema identity mismatch")
    checkpoint_config = _mapping(payload["config"], "distributed checkpoint config")
    try:
        normalized_config = _normalized_continuation_config(dict(checkpoint_config))
    except ValueError as exc:
        raise DistributedLearnerError(f"distributed checkpoint config is invalid: {exc}") from exc
    if normalized_config != expected_identity.get("config"):
        raise DistributedLearnerError("resume checkpoint configuration identity is invalid")
    raw_learner_config = _mapping(
        learner_state["config"], "distributed learner algorithm configuration"
    )
    normalized_learner_config = normalized_algorithm_config(raw_learner_config)
    if normalized_learner_config != dataclasses.asdict(config.algorithm):
        raise DistributedLearnerError("resume learner algorithm configuration drifted")
    if learner_state["seed"] != config.experiment.seed:
        raise DistributedLearnerError("resume learner seed drifted")
    if (
        replay_state["schema_version"] != 2
        or replay_state["capacity"] != config.replay.capacity
        or replay_state["observation_dim"] != observation_dim
        or replay_state["action_dim"] != 3
        or replay_state["storage_dtype"] != config.replay.storage_dtype
    ):
        raise DistributedLearnerError("resume replay schema/configuration drifted")
    if not isinstance(replay_state["data"], Mapping):
        raise DistributedLearnerError("resume replay transition arrays are missing")

    normalization = {
        "schema_version": 1,
        "kind": "fixed_config",
        "learned_state": None,
    }
    if payload["normalization"] != normalization:
        raise DistributedLearnerError("resume normalization state is incompatible")
    environment_state = _mapping(payload["environment_state"], "environment boundary")
    if environment_state.get("resumable") is not False or dict(
        environment_state
    ) != bundle.migrated_checkpoint.get("environment_state"):
        raise DistributedLearnerError("resume environment boundary metadata drifted")

    counters = _mapping(payload["counters"], "distributed counters")
    achievements = _mapping(payload["achievements"], "distributed achievements")
    status = _mapping(payload["status"], "distributed status")
    _exact_keys(counters, _COUNTER_FIELDS, "distributed counters")
    _exact_keys(achievements, _ACHIEVEMENT_FIELDS, "distributed achievements")
    _exact_keys(status, _STATUS_FIELDS, "distributed status")
    environment_steps = _integer(counters["environment_steps"], "environment steps")
    training_updates = _integer(counters["training_updates"], "training updates")
    episodes_started = _integer(counters["episodes_started"], "episodes started")
    episodes_completed = _integer(counters["episodes_completed"], "episodes completed")
    automatic_resets = _integer(counters["automatic_resets"], "automatic resets")
    finishes = _integer(counters["finishes"], "finishes")
    if episodes_completed > episodes_started or finishes > episodes_completed:
        raise DistributedLearnerError("distributed resume episode counters are inconsistent")
    if learner_state["updates"] != training_updates:
        raise DistributedLearnerError("resume learner update count differs from counters")
    pending_n_step = (
        0 if n_step_accumulator_state is None else len(n_step_accumulator_state["pending"])
    )
    if replay_state["total_inserted"] + pending_n_step != environment_steps:
        raise DistributedLearnerError(
            "resume replay plus pending n-step count differs from environment steps"
        )
    replay_size = _integer(replay_state["size"], "replay size")
    replay_position = _integer(replay_state["position"], "replay position")
    if replay_size > config.replay.capacity:
        raise DistributedLearnerError("resume replay size exceeds capacity")
    if (replay_size < config.replay.capacity and replay_position != replay_size) or (
        replay_size == config.replay.capacity and replay_position >= config.replay.capacity
    ):
        raise DistributedLearnerError("resume replay ring position is inconsistent")
    try:
        best_progress_m = float(achievements["best_progress_m"])
    except (TypeError, ValueError) as exc:
        raise DistributedLearnerError("resume best progress is invalid") from exc
    if not math.isfinite(best_progress_m) or best_progress_m < 0:
        raise DistributedLearnerError("resume best progress is invalid")
    raw_best_time = achievements["best_finish_time_ms"]
    best_finish_time_ms = (
        None
        if raw_best_time is None
        else _integer(raw_best_time, "resume best finish time", minimum=1)
    )
    runtime = _mapping(payload["distributed_runtime"], "distributed runtime")
    runtime_schema = runtime.get("schema_version")
    if runtime_schema == DISTRIBUTED_RUNTIME_SCHEMA_VERSION:
        runtime_fields = frozenset(runtime)
        if runtime_fields == _RUNTIME_FIELDS:
            policy_guard_diagnostics = PolicyGuardDiagnostics.from_state_dict(
                runtime["policy_guard_diagnostics"]
            )
        elif runtime_fields == _RUNTIME_V2_LEGACY_FIELDS:
            policy_guard_diagnostics = PolicyGuardDiagnostics()
        else:
            _exact_keys(runtime, _RUNTIME_FIELDS, "distributed runtime")
            raise AssertionError("unreachable distributed runtime schema branch")
    elif runtime_schema == 1:
        _exact_keys(runtime, _RUNTIME_V1_FIELDS, "legacy distributed runtime")
        policy_guard_diagnostics = PolicyGuardDiagnostics()
        if legacy_v1_attestation is None:
            raise DistributedLearnerError(
                "runtime-v1 resume requires explicit clean-stop summary/watermark/spool attestation"
            )
    else:
        raise DistributedLearnerError("distributed runtime schema mismatch")
    if runtime["run_id"] != run_id or runtime["lineage_id"] != lineage_id:
        raise DistributedLearnerError("distributed resume run/lineage ID mismatch")
    bundle_source = Path(bundle_path).expanduser().resolve()
    bundle_sha256 = _sha256_file(bundle_source)
    if _sha256(runtime["migration_bundle_sha256"], "runtime migration bundle") != bundle_sha256:
        raise DistributedLearnerError("resume migration bundle SHA-256 mismatch")
    expected_parent = _sha256(expected_parent_sha256, "expected parent checkpoint")
    if (
        expected_parent != bundle.provenance["parent_checkpoint_sha256"]
        or _sha256(runtime["parent_checkpoint_sha256"], "runtime parent checkpoint")
        != expected_parent
    ):
        raise DistributedLearnerError("resume original parent checkpoint mismatch")
    if runtime["bitwise_equivalent_to_synchronous_stream"] is not False:
        raise DistributedLearnerError("resume RNG equivalence provenance is invalid")
    transition_id = _integer(runtime["transition_id"], "runtime transition ID")
    if transition_id != environment_steps:
        raise DistributedLearnerError("runtime transition ID differs from counters")
    transition_sha256 = _sha256(runtime["transition_sha256"], "runtime transition")
    actor_revision = _integer(runtime["actor_revision"], "actor revision")
    actor_source_transition_id = _integer(
        runtime["actor_source_transition_id"], "actor source transition"
    )
    actor_source_training_updates = _integer(
        runtime["actor_source_training_updates"], "actor source updates"
    )
    if (
        actor_source_transition_id > transition_id
        or actor_source_training_updates > training_updates
    ):
        raise DistributedLearnerError("resume actor source counters exceed learner state")
    raw_stop_reason = status["stopped_reason"]
    if status["interrupted"] is not False:
        raise DistributedLearnerError("resume checkpoint is interrupted")
    if runtime_schema == DISTRIBUTED_RUNTIME_SCHEMA_VERSION:
        if is_evaluation_gate:
            if raw_stop_reason is not None:
                raise DistributedLearnerError(
                    "evaluation-gate checkpoint unexpectedly has a stop reason"
                )
            stop_reason = "evaluation_gate_snapshot"
            if (
                runtime["resume_eligible"] is not False
                or runtime["clean_stop_reason"] is not None
            ):
                raise DistributedLearnerError(
                    "evaluation-gate checkpoint cannot be resume eligible"
                )
        else:
            if not isinstance(raw_stop_reason, str) or not raw_stop_reason:
                raise DistributedLearnerError("resume checkpoint is not a clean-stop checkpoint")
            stop_reason = raw_stop_reason
            if runtime["resume_eligible"] is not True:
                raise DistributedLearnerError(
                    "distributed checkpoint is not marked resume eligible"
                )
            if runtime["clean_stop_reason"] != stop_reason:
                raise DistributedLearnerError("distributed clean-stop reason mismatch")
        if runtime["environment_temporal_state_restored"] is not False:
            raise DistributedLearnerError(
                "distributed checkpoint claims temporal environment restore"
            )
        service_generation = _integer(runtime["service_generation"], "service generation")
        resume_parent_checkpoint = runtime["resume_parent_checkpoint_sha256"]
        resume_parent_transition = runtime["resume_parent_transition_id"]
        resume_parent_transition_sha = runtime["resume_parent_transition_sha256"]
        if service_generation == 0:
            if any(
                value is not None
                for value in (
                    resume_parent_checkpoint,
                    resume_parent_transition,
                    resume_parent_transition_sha,
                )
            ):
                raise DistributedLearnerError(
                    "first distributed service has resume-parent metadata"
                )
        else:
            _sha256(resume_parent_checkpoint, "resume parent checkpoint")
            parent_transition_id = _integer(resume_parent_transition, "resume parent transition")
            _sha256(resume_parent_transition_sha, "resume parent transition")
            if parent_transition_id > transition_id:
                raise DistributedLearnerError("resume parent transition exceeds current transition")
    else:
        if is_evaluation_gate:
            raise DistributedLearnerError(
                "evaluation-gate checkpoint requires the current runtime schema"
            )
        if raw_stop_reason is not None:
            raise DistributedLearnerError("legacy runtime-v1 status must be the original null form")
        stop_reason = "legacy_v1_attested_clean_stop"
        service_generation = 0
        assert legacy_v1_attestation is not None
        _validate_legacy_v1_clean_stop_attestation(
            legacy_v1_attestation,
            checkpoint_path=source,
            checkpoint_sha256=observed_after,
            checkpoint_bytes=source.stat().st_size,
            run_id=run_id,
            lineage_id=lineage_id,
            identity_sha256=expected_identity_sha,
            parent_sha256=expected_parent,
            observation_dim=observation_dim,
            action_dim=3,
            component_names=tuple(replay_state["component_names"]),
            environment_steps=environment_steps,
            training_updates=training_updates,
            actor_revision=actor_revision,
            transition_sha256=transition_sha256,
        )

    generator_state = runtime["learner_gpu_generator_state"]
    if (
        not isinstance(generator_state, torch.Tensor)
        or generator_state.dtype != torch.uint8
        or generator_state.ndim != 1
        or generator_state.numel() == 0
    ):
        raise DistributedLearnerError("resume learner GPU generator state is invalid")
    if state_digest(runtime["learner_gpu_rng_derivation"]) != state_digest(
        bundle.learner_gpu_rng.to_state_dict()
    ):
        raise DistributedLearnerError("resume learner RNG derivation drifted")
    if state_digest(runtime["collector_action_rng_derivation"]) != state_digest(
        bundle.collector_action_rng.to_state_dict()
    ):
        raise DistributedLearnerError("resume collector RNG derivation drifted")
    core_digest = _sha256(runtime["core_state_sha256"], "distributed core state")
    observed_core_digest = _core_state_digest(
        learner_state,
        replay_state,
        generator_state,
        protected_success_state,
        n_step_accumulator_state,
    )
    if not hmac.compare_digest(core_digest, observed_core_digest):
        raise DistributedLearnerError("distributed resume core-state digest mismatch")

    lineage = _mapping(payload["lineage"], "distributed lineage")
    substrate = _mapping(lineage.get("substrate_migration"), "substrate migration lineage")
    if (
        lineage.get("parent_checkpoint_sha256") != expected_parent
        or substrate.get("kind") != bundle.kind
        or substrate.get("migration_bundle_sha256") != bundle_sha256
        or substrate.get("distributed_continuation_identity_sha256") != expected_identity_sha
        or substrate.get("bitwise_equivalent_to_synchronous_stream") is not False
    ):
        raise DistributedLearnerError("distributed checkpoint lineage pins drifted")
    if "offline_actor_preparation" in lineage:
        _validated_reference_control_lineage(
            lineage["offline_actor_preparation"],
            identity_sha256=expected_identity_sha,
            bundle_sha256=bundle_sha256,
            parent_checkpoint_sha256=expected_parent,
            run_id=run_id,
            lineage_id=lineage_id,
        )
    if runtime_schema == DISTRIBUTED_RUNTIME_SCHEMA_VERSION:
        service_lineage = _mapping(
            lineage.get("distributed_service"), "distributed service lineage"
        )
        _exact_keys(
            service_lineage,
            frozenset(
                {
                    "run_id",
                    "lineage_id",
                    "service_generation",
                    "resume_parent_checkpoint_sha256",
                    "resume_parent_transition_id",
                    "resume_parent_transition_sha256",
                    "resume_source_runtime_schema_version",
                    "legacy_v1_attestation",
                    "environment_temporal_state_restored",
                }
            ),
            "distributed service lineage",
        )
        if service_lineage != {
            "run_id": run_id,
            "lineage_id": lineage_id,
            "service_generation": service_generation,
            "resume_parent_checkpoint_sha256": runtime["resume_parent_checkpoint_sha256"],
            "resume_parent_transition_id": runtime["resume_parent_transition_id"],
            "resume_parent_transition_sha256": runtime["resume_parent_transition_sha256"],
            "resume_source_runtime_schema_version": service_lineage[
                "resume_source_runtime_schema_version"
            ],
            "legacy_v1_attestation": service_lineage["legacy_v1_attestation"],
            "environment_temporal_state_restored": False,
        }:
            raise DistributedLearnerError("distributed service lineage/runtime mismatch")
        source_runtime_schema = service_lineage["resume_source_runtime_schema_version"]
        legacy_lineage_attestation = service_lineage["legacy_v1_attestation"]
        if service_generation == 0:
            if source_runtime_schema is not None or legacy_lineage_attestation is not None:
                raise DistributedLearnerError(
                    "first distributed service cannot have resume-source provenance"
                )
        else:
            if source_runtime_schema not in {1, DISTRIBUTED_RUNTIME_SCHEMA_VERSION}:
                raise DistributedLearnerError("resume-source runtime schema is invalid")
            if source_runtime_schema == 1:
                legacy_mapping = _mapping(
                    legacy_lineage_attestation, "legacy v1 attestation lineage"
                )
                _exact_keys(
                    legacy_mapping,
                    frozenset(
                        {
                            "schema_version",
                            "kind",
                            "summary_path",
                            "summary_sha256",
                            "watermark_path",
                            "watermark_sha256",
                            "collector_spool_manifest_path",
                            "collector_spool_manifest_sha256",
                        }
                    ),
                    "legacy v1 attestation lineage",
                )
                if (
                    legacy_mapping["schema_version"] != 1
                    or legacy_mapping["kind"]
                    != "legacy_runtime_v1_three_artifact_clean_stop_attestation"
                ):
                    raise DistributedLearnerError("legacy v1 attestation lineage kind mismatch")
                for path_field in (
                    "summary_path",
                    "watermark_path",
                    "collector_spool_manifest_path",
                ):
                    if (
                        not isinstance(legacy_mapping[path_field], str)
                        or not legacy_mapping[path_field]
                    ):
                        raise DistributedLearnerError(
                            "legacy v1 attestation lineage path is invalid"
                        )
                for sha_field in (
                    "summary_sha256",
                    "watermark_sha256",
                    "collector_spool_manifest_sha256",
                ):
                    _sha256(legacy_mapping[sha_field], f"legacy lineage {sha_field}")
            elif legacy_lineage_attestation is not None:
                raise DistributedLearnerError(
                    "schema-v2 resume cannot claim a direct legacy-v1 attestation"
                )

    legacy_attestation_provenance = (
        None
        if runtime_schema != 1 or legacy_v1_attestation is None
        else {
            "schema_version": 1,
            "kind": "legacy_runtime_v1_three_artifact_clean_stop_attestation",
            "summary_path": str(legacy_v1_attestation.summary_path.expanduser().resolve()),
            "summary_sha256": _sha256(
                legacy_v1_attestation.summary_sha256, "legacy service summary"
            ),
            "watermark_path": str(legacy_v1_attestation.watermark_path.expanduser().resolve()),
            "watermark_sha256": _sha256(
                legacy_v1_attestation.watermark_sha256,
                "legacy learner checkpoint watermark",
            ),
            "collector_spool_manifest_path": str(
                legacy_v1_attestation.collector_spool_manifest_path.expanduser().resolve()
            ),
            "collector_spool_manifest_sha256": _sha256(
                legacy_v1_attestation.collector_spool_manifest_sha256,
                "legacy collector spool manifest",
            ),
        }
    )
    return DistributedResumeState(
        source_path=source,
        source_sha256=observed_after,
        payload=copy.deepcopy(dict(payload)),
        environment_steps=environment_steps,
        training_updates=training_updates,
        episodes_started=episodes_started,
        episodes_completed=episodes_completed,
        automatic_resets=automatic_resets,
        finishes=finishes,
        best_progress_m=best_progress_m,
        best_finish_time_ms=best_finish_time_ms,
        transition_sha256=transition_sha256,
        actor_revision=actor_revision,
        actor_source_transition_id=actor_source_transition_id,
        actor_source_training_updates=actor_source_training_updates,
        prior_service_generation=service_generation,
        clean_stop_reason=stop_reason,
        core_state_sha256=core_digest,
        source_runtime_schema_version=int(runtime_schema),
        legacy_v1_attestation_provenance=legacy_attestation_provenance,
        protected_success_state=protected_success_state,
        policy_guard_diagnostics=policy_guard_diagnostics,
        n_step_accumulator_state=n_step_accumulator_state,
    )


def load_distributed_resume_checkpoint(
    checkpoint: str | Path,
    *,
    expected_checkpoint_sha256: str,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    run_id: str,
    lineage_id: str,
    legacy_v1_attestation: LegacyV1CleanStopAttestation | None = None,
) -> DistributedResumeState:
    """Validate one immutable clean-stop checkpoint for executable resume."""

    require_crossq_fresh_start(config, bundle, resuming=True)
    if bundle.kind in {
        QRSAC_SOFT_RETURN_PAIR_BRANCH_KIND, QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    }:
        label = ("fixed-source temperature" if bundle.kind
                 == QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND else "soft-return pair")
        raise DistributedLearnerError(label + " branches support fresh bounded starts only")
    return _load_distributed_checkpoint(
        checkpoint,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
        evaluation_only=False,
        legacy_v1_attestation=legacy_v1_attestation,
    )


def load_distributed_evaluation_checkpoint(
    checkpoint: str | Path,
    *,
    expected_checkpoint_sha256: str,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    run_id: str,
    lineage_id: str,
) -> DistributedResumeState:
    """Validate a final or immutable mid-run gate strictly for frozen play-only actor use."""

    return _load_distributed_checkpoint(
        checkpoint,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
        evaluation_only=True,
    )


def apply_distributed_resume_state(
    state: DistributedResumeState,
    *,
    learner: Any,
    replay: Any,
    update_generator: Any,
    protected_replay: ProtectedReplay | None = None,
) -> None:
    """Apply every authoritative learner/replay/GPU-generator value, then digest it again."""

    if (
        state.payload.get("kind") != "distributed_final"
        or state.clean_stop_reason == "evaluation_gate_snapshot"
    ):
        raise DistributedLearnerError(
            "only a validated clean distributed_final state may be applied for resume"
        )
    learner_state = copy.deepcopy(state.payload["learner"])
    replay_state = copy.deepcopy(state.payload["replay"])
    generator_state = state.payload["distributed_runtime"]["learner_gpu_generator_state"].clone()
    try:
        learner.load_state_dict(learner_state)
        replay.load_state_dict(replay_state)
        if state.protected_success_state is not None:
            if protected_replay is None:
                raise DistributedLearnerError(
                    "resume checkpoint requires a protected-success replay buffer"
                )
            protected_state = state.protected_success_state
            if isinstance(protected_replay, EpisodeSuccessReplayArchive):
                protected_replay.load_state_dict(copy.deepcopy(protected_state))
            else:
                protected_replay.load_state_dict(
                    copy.deepcopy(protected_state["replay"])
                )
        elif protected_replay is not None:
            raise DistributedLearnerError(
                "protected-success replay was enabled without checkpoint state"
            )
        update_generator.set_state(generator_state)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise DistributedLearnerError(f"could not apply distributed resume state: {exc}") from exc
    observed_learner, observed_replay = _states_matching_checkpoint_schema(
        learner.state_dict(),
        replay.state_dict(include_data=True),
        source_learner_state=learner_state,
        source_replay_state=replay_state,
    )
    observed = _core_state_digest(
        observed_learner,
        observed_replay,
        update_generator.get_state(),
        state.protected_success_state,
        state.n_step_accumulator_state,
    )
    if not hmac.compare_digest(observed, state.core_state_sha256):
        differing_paths = _state_difference_paths(
            learner_state,
            observed_learner,
            prefix="learner",
        )
        differing_paths.extend(
            _state_difference_paths(
                replay_state,
                observed_replay,
                prefix="replay",
                limit=max(0, 24 - len(differing_paths)),
            )
        )
        differing_paths.extend(
            _state_difference_paths(
                generator_state,
                update_generator.get_state(),
                prefix="generator",
                limit=max(0, 24 - len(differing_paths)),
            )
        )
        detail = ", ".join(differing_paths) or "unresolved component"
        raise DistributedLearnerError(
            "applied distributed state differs from checkpoint digest; "
            f"differing paths: {detail}"
        )
    if learner.updates != state.training_updates:
        raise DistributedLearnerError("applied learner update counter differs from checkpoint")
    pending_n_step = (
        0
        if state.n_step_accumulator_state is None
        else len(state.n_step_accumulator_state["pending"])
    )
    if replay.total_inserted + pending_n_step != state.environment_steps:
        raise DistributedLearnerError(
            "applied replay plus pending n-step count differs from checkpoint"
        )


def _validated_reference_control_lineage(
    value: Any,
    *,
    identity_sha256: str,
    bundle_sha256: str,
    parent_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
) -> dict[str, Any]:
    # Local imports keep the preparation/pilot decoder outside the historical
    # checkpoint path and avoid a preparation -> learner import cycle.
    from tmrl_speedrun.distributed_migration import DistributedMigrationError
    from tmrl_speedrun.qrsac_actor_control_migration import validate_reference_control_lineage

    try:
        return validate_reference_control_lineage(
            value,
            identity_sha256=identity_sha256,
            bundle_sha256=bundle_sha256,
            parent_checkpoint_sha256=parent_checkpoint_sha256,
            run_id=run_id,
            lineage_id=lineage_id,
        )
    except DistributedMigrationError as exc:
        raise DistributedLearnerError(str(exc)) from exc


def _install_reference_control_full_start(
    start: VerifiedReferenceControlFullStart,
    *,
    resume_state: DistributedResumeState | None,
    learner: SACLearner,
    replay: ReplayBuffer,
    update_generator: Any,
    protected_state: dict[str, Any] | None,
    n_step_state: dict[str, Any],
    diagnostics: PolicyGuardDiagnostics,
    identity_sha256: str,
    bundle_sha256: str,
    parent_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
) -> dict[str, Any]:
    """Install the two prepared sections only after exact untouched FULL restore.

    This is an initial-state transform, not a learner update or a new checkpoint
    kind. Both the source and composed core use the unchanged historical digest
    recipe. No publication, transition, RNG draw, guard reset or counter advance
    is possible here.
    """
    from tmrl_speedrun.distributed_migration import DistributedMigrationError
    from tmrl_speedrun.qrsac_actor_control_migration import validate_reference_control_full_start

    if resume_state is None:
        raise DistributedLearnerError("reference-control preparation requires strict FULL resume")
    try:
        validate_reference_control_full_start(start, resume_state)
    except DistributedMigrationError as exc:
        raise DistributedLearnerError(str(exc)) from exc
    provenance = _validated_reference_control_lineage(
        start.lineage_provenance(),
        identity_sha256=identity_sha256,
        bundle_sha256=bundle_sha256,
        parent_checkpoint_sha256=parent_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )

    def observed_core() -> str:
        observed_learner, observed_replay = _states_matching_checkpoint_schema(
            learner.state_dict(),
            replay.state_dict(include_data=True),
            source_learner_state=resume_state.payload["learner"],
            source_replay_state=resume_state.payload["replay"],
        )
        return _core_state_digest(
            observed_learner,
            observed_replay,
            update_generator.get_state(),
            protected_state,
            n_step_state,
        )

    if observed_core() != start.source_core_state_sha256:
        raise DistributedLearnerError("reference-control untouched FULL restore differs")
    diagnostic_digest = state_digest(diagnostics.to_state_dict())
    if diagnostic_digest != state_digest(
        resume_state.payload["distributed_runtime"]["policy_guard_diagnostics"]
    ):
        raise DistributedLearnerError("reference-control inherited guard diagnostics differ")
    learner._restore_actor_update(start.actor_state(), start.actor_optimizer_state())
    if observed_core() != start.initial_core_state_sha256:
        raise DistributedLearnerError("reference-control composed FULL core differs")
    if state_digest(diagnostics.to_state_dict()) != diagnostic_digest:
        raise DistributedLearnerError("reference-control changed inherited guard diagnostics")
    return provenance


class DistributedLearnerCore:
    """Ordered replay/update/checkpoint owner for one distributed continuation run."""

    def __init__(
        self,
        *,
        config: ProjectConfig,
        bundle: DistributedMigrationBundle,
        bundle_path: Path,
        learner: SACLearner,
        replay: ReplayBuffer,
        protected_replay: ProtectedReplay | None = None,
        protected_successful_episodes: int = 0,
        protected_successful_transitions: int = 0,
        protected_retained_episode_lengths: list[int] | None = None,
        update_generator: Any,
        run_id: str,
        lineage_id: str,
        checkpoint_root: Path,
        actor_root: Path,
        chain_anchor_sha256: str = ZERO_CHAIN_SHA256,
        resume_state: DistributedResumeState | None = None,
        additional_evaluation_gate_relative_steps: tuple[int, ...] = (),
        reference_control_full_start: VerifiedReferenceControlFullStart | None = None,
    ) -> None:
        require_crossq_fresh_start(
            config, bundle, chain_anchor_sha256=chain_anchor_sha256,
            resuming=resume_state is not None,
        )
        _require_temperature_control_branch(config, bundle)
        require_soft_return_pair_fresh_start(
            bundle, chain_anchor_sha256=chain_anchor_sha256,
            resuming=resume_state is not None,
        )
        additional_evaluation_gate_relative_steps = (
            validate_additional_evaluation_gate_relative_steps(
                additional_evaluation_gate_relative_steps
            )
        )
        if config.algorithm.device != "cuda:0":
            raise DistributedLearnerError("distributed learner requires algorithm.device=cuda:0")
        if not run_id or not lineage_id:
            raise DistributedLearnerError("distributed run and lineage identifiers are required")
        if config.checkpoint.save_every_env_steps <= 0:
            raise DistributedLearnerError(
                "distributed learner requires a positive checkpoint interval"
            )
        if config.algorithm.policy_sync_interval_updates <= 0:
            raise DistributedLearnerError("policy sync interval must be positive")
        require_geometry_preview_learner_runtime(learner, config)
        if checkpoint_root.exists() and any(checkpoint_root.iterdir()):
            raise DistributedLearnerError("distributed checkpoint root must be absent or empty")
        if actor_root.exists() and any(actor_root.iterdir()):
            raise DistributedLearnerError("distributed actor root must be absent or empty")

        self.config = config
        self._soft_return_pair_status_declaration: dict[str, Any] | None = None
        self.bundle = bundle
        self.bundle_path = bundle_path.resolve()
        self.bundle_sha256 = _sha256_file(self.bundle_path)
        self.learner = learner
        self.replay = replay
        self.n_step_accumulator = NStepAccumulator(
            n_step=config.algorithm.n_step,
            gamma=config.algorithm.gamma,
            observation_dim=replay.observation_dim,
            action_dim=replay.action_dim,
            component_names=tuple(replay.component_names),
        )
        if resume_state is not None and resume_state.n_step_accumulator_state is not None:
            self.n_step_accumulator.load_state_dict(
                copy.deepcopy(resume_state.n_step_accumulator_state)
            )
        elif bundle.kind in {
            REFERENCE_PENALTY_BRANCH_KIND, TARGET_TRUNCATION_BRANCH_KIND, CRITIC_LR_BRANCH_KIND,
            TARGET_ENTROPY_BRANCH_KIND,
            QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            # These exact one-factor branches retain the entire original learning state.
            # Preserve even the empty accumulator's active/closed sequence boundaries.
            validate_migration_bundle(bundle)
            self.n_step_accumulator.load_state_dict(
                copy.deepcopy(bundle.migrated_checkpoint["n_step_accumulator"])
            )
        self.protected_replay = protected_replay
        self.protected_successful_episodes = protected_successful_episodes
        self.protected_successful_transitions = protected_successful_transitions
        self.protected_retained_episode_lengths = list(protected_retained_episode_lengths or [])
        self.policy_guard_diagnostics = (
            PolicyGuardDiagnostics()
            if resume_state is None
            else copy.deepcopy(resume_state.policy_guard_diagnostics)
        )
        if resume_state is None and bundle.kind in {
            REFERENCE_PENALTY_BRANCH_KIND, TARGET_TRUNCATION_BRANCH_KIND, CRITIC_LR_BRANCH_KIND,
            TARGET_ENTROPY_BRANCH_KIND,
            QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            self.policy_guard_diagnostics = PolicyGuardDiagnostics.from_state_dict(
                copy.deepcopy(
                    bundle.migrated_checkpoint["distributed_runtime"]["policy_guard_diagnostics"]
                )
            )
        self._success_candidate: list[TransitionRecord] = []
        # Candidate rows are intentionally not resumed because temporal environment state
        # is not restored. A fresh collector reset (start/reset deltas exactly 1/1) is the
        # only event that can make a new generation eligible for protected replay.
        self._success_candidate_eligible = False
        self.update_generator = update_generator
        self.run_id = run_id
        self.lineage_id = lineage_id
        self.checkpoint_root = checkpoint_root
        self.actor_store = AtomicActorSnapshotStore(actor_root)
        self.checkpoint_store = LearnerCheckpointWatermarkStore(checkpoint_root)
        self.champion_store = CheckpointManager.for_torch(checkpoint_root / "champions")
        self._lock = threading.RLock()
        self.resume_state = resume_state
        self.clean_stop_checkpoint_path: Path | None = None
        self._stop_reason: str | None = None
        self._stop_resume_eligible: bool | None = None

        payload = bundle.migrated_checkpoint if resume_state is None else resume_state.payload
        counters = payload.get("counters")
        achievements = payload.get("achievements")
        if not isinstance(counters, dict) or not isinstance(achievements, dict):
            raise DistributedLearnerError("learner source has no counters or achievements")
        self.environment_steps = self._counter(counters, "environment_steps")
        self.training_updates = self._counter(counters, "training_updates")
        self.episodes_started = self._counter(counters, "episodes_started")
        self.episodes_completed = self._counter(counters, "episodes_completed")
        self.automatic_resets = self._counter(counters, "automatic_resets")
        self.finishes = self._counter(counters, "finishes")
        self.best_progress_m = self._progress(achievements.get("best_progress_m"))
        raw_best_time = achievements.get("best_finish_time_ms")
        self.best_finish_time_ms = (
            None if raw_best_time is None else self._positive_integer(raw_best_time, "best time")
        )
        self.champion_store.seed_champion_thresholds(
            best_progress_m=self.best_progress_m,
            best_time_ms=self.best_finish_time_ms,
        )
        if (
            self.episodes_completed > self.episodes_started
            or self.finishes > self.episodes_completed
        ):
            raise DistributedLearnerError("learner source episode counters are inconsistent")
        if learner.updates != self.training_updates:
            raise DistributedLearnerError("learner update count differs from migrated counters")
        if replay.total_inserted + self.n_step_accumulator.pending_count != self.environment_steps:
            raise DistributedLearnerError(
                "replay plus pending n-step count differs from migrated environment steps"
            )
        if self.config.protected_replay is None:
            if protected_replay is not None:
                raise DistributedLearnerError("protected replay present while feature is disabled")
        else:
            if protected_replay is None:
                raise DistributedLearnerError(
                    "protected replay is required by stable-replay config"
                )
            expected_episode_aware = (
                self.config.protected_replay.retention_policy
                != "legacy_fifo_success_v1"
            )
            if isinstance(protected_replay, EpisodeSuccessReplayArchive):
                if not expected_episode_aware:
                    raise DistributedLearnerError(
                        "protected replay implementation differs from configured "
                        "retention policy"
                    )
                if (
                    protected_replay.retention_policy
                    != self.config.protected_replay.retention_policy
                ):
                    raise DistributedLearnerError("episode retention policy drifted")
            elif expected_episode_aware:
                raise DistributedLearnerError(
                    "protected replay implementation differs from configured retention policy"
                )
            if protected_successful_transitions != protected_replay.total_inserted:
                raise DistributedLearnerError("protected replay transition counter mismatch")
            if protected_successful_episodes < 0 or protected_successful_transitions < 0:
                raise DistributedLearnerError("protected replay counters must be non-negative")
            if sum(self.protected_retained_episode_lengths) != protected_replay.size:
                raise DistributedLearnerError("protected replay retained episode lengths mismatch")

        self.last_transition_id = self.environment_steps
        if resume_state is None:
            self.last_transition_sha256 = self._sha256(chain_anchor_sha256, "chain anchor")
            self.actor_revision = 0
            self.actor_source_transition_id = self.environment_steps
            self.actor_source_training_updates = self.training_updates
            self.service_generation = 0
            self.resume_parent_checkpoint_sha256: str | None = None
            self.resume_parent_transition_id: int | None = None
            self.resume_parent_transition_sha256: str | None = None
            self.resume_source_runtime_schema_version: int | None = None
            self.legacy_v1_attestation_provenance: dict[str, Any] | None = None
        else:
            if chain_anchor_sha256 != ZERO_CHAIN_SHA256:
                raise DistributedLearnerError(
                    "resume transition chain anchor comes only from the validated checkpoint"
                )
            self.last_transition_sha256 = resume_state.transition_sha256
            # The checkpoint actor can be newer than the last snapshot applied by the
            # collector.  Publishing those current weights under the restored revision would
            # violate the revision/content identity invariant.  A service boundary therefore
            # consumes exactly one new revision and sources it from the exact resumed state.
            self.actor_revision = resume_state.actor_revision + 1
            self.actor_source_transition_id = self.environment_steps
            self.actor_source_training_updates = self.training_updates
            self.service_generation = resume_state.prior_service_generation + 1
            self.resume_parent_checkpoint_sha256 = resume_state.source_sha256
            self.resume_parent_transition_id = resume_state.environment_steps
            self.resume_parent_transition_sha256 = resume_state.transition_sha256
            self.resume_source_runtime_schema_version = resume_state.source_runtime_schema_version
            self.legacy_v1_attestation_provenance = copy.deepcopy(
                resume_state.legacy_v1_attestation_provenance
            )
            observed_learner, observed_replay = _states_matching_checkpoint_schema(
                learner.state_dict(),
                replay.state_dict(include_data=True),
                source_learner_state=resume_state.payload["learner"],
                source_replay_state=resume_state.payload["replay"],
            )
            observed_core_digest = _core_state_digest(
                observed_learner,
                observed_replay,
                update_generator.get_state(),
                resume_state.protected_success_state,
                resume_state.n_step_accumulator_state,
            )
            if not hmac.compare_digest(observed_core_digest, resume_state.core_state_sha256):
                raise DistributedLearnerError(
                    "constructed distributed core differs from validated resume state"
                )
        self.offline_actor_preparation: dict[str, Any] | None = None
        if resume_state is not None and "offline_actor_preparation" in payload["lineage"]:
            self.offline_actor_preparation = _validated_reference_control_lineage(
                payload["lineage"]["offline_actor_preparation"],
                identity_sha256=self.continuation_identity_sha256,
                bundle_sha256=self.bundle_sha256,
                parent_checkpoint_sha256=bundle.provenance["parent_checkpoint_sha256"],
                run_id=run_id,
                lineage_id=lineage_id,
            )
        if reference_control_full_start is not None:
            self.offline_actor_preparation = _install_reference_control_full_start(
                reference_control_full_start,
                resume_state=resume_state,
                learner=learner,
                replay=replay,
                update_generator=update_generator,
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
                identity_sha256=self.continuation_identity_sha256,
                bundle_sha256=self.bundle_sha256,
                parent_checkpoint_sha256=bundle.provenance["parent_checkpoint_sha256"],
                run_id=run_id,
                lineage_id=lineage_id,
            )
        if resume_state is None or self.offline_actor_preparation is not None:
            self.initial_actor = learner.actor_state_cpu()
        else:
            original_actor = bundle.migrated_checkpoint.get("learner", {}).get("actor")
            if not isinstance(original_actor, dict):
                raise DistributedLearnerError("migration has no original actor state")
            self.initial_actor = copy.deepcopy(original_actor)
        if resume_state is None and bundle.kind == REFERENCE_PENALTY_BRANCH_KIND:
            _verify_reference_penalty_installed_state(
                bundle=bundle,
                learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                generator_state=update_generator.get_state(),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
            )
        if resume_state is None and bundle.kind == CRITIC_LR_BRANCH_KIND:
            _verify_critic_lr_installed_state(
                bundle=bundle, learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                generator_state=update_generator.get_state(),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
                installed_temperature_control=learner.temperature_control,
                installed_target_entropy=learner.target_entropy,
            )
        if resume_state is None and bundle.kind == TARGET_TRUNCATION_BRANCH_KIND:
            _verify_target_truncation_installed_state(
                bundle=bundle,
                learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                generator_state=update_generator.get_state(),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
            )
        if resume_state is None and bundle.kind == TARGET_ENTROPY_BRANCH_KIND:
            _verify_target_entropy_installed_state(
                bundle=bundle, learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                generator_state=update_generator.get_state(),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
                installed_target_entropy=learner.target_entropy,
            )
        if (resume_state is None
                and bundle.kind == QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND):
            _verify_full_state_fixed_source_temperature_installed_state(
                bundle=bundle, learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                generator_state=update_generator.get_state(),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
                installed_temperature_control=learner.temperature_control,
                installed_target_entropy=learner.target_entropy,
            )
        if resume_state is None and bundle.kind == CROSSQ_BRANCH_KIND:
            _verify_crossq_installed_state(
                bundle=bundle, learner_state=learner.state_dict(),
                replay_state=replay.state_dict(include_data=True),
                protected_state=self._protected_success_payload(),
                n_step_state=self.n_step_accumulator.state_dict(),
                diagnostics=self.policy_guard_diagnostics,
            )
        self.latest_step: DistributedLearnerStep | None = None
        self.latest_checkpoint: LearnerCheckpointWatermark | None = None
        self._latest_actor = self._publish_actor()
        self.evaluation_gate_start_environment_steps = self.environment_steps
        self.evaluation_gate_start_training_updates = self.training_updates
        self.additional_evaluation_gate_relative_steps = additional_evaluation_gate_relative_steps
        self.evaluation_gate_relative_steps = tuple(sorted(set(
            config.checkpoint.evaluation_gate_relative_steps
            + additional_evaluation_gate_relative_steps
        )))
        self.evaluation_gate_artifacts: dict[int, EvaluationGateArtifact] = {}
        self._save_evaluation_gate_if_due()

    @classmethod
    def from_migration(
        cls,
        *,
        config: ProjectConfig,
        migration_bundle_path: str | Path,
        expected_parent_sha256: str,
        expected_distributed_identity_sha256: str,
        run_id: str,
        lineage_id: str,
        checkpoint_root: str | Path,
        actor_root: str | Path,
        chain_anchor_sha256: str = ZERO_CHAIN_SHA256,
        additional_evaluation_gate_relative_steps: tuple[int, ...] = (),
    ) -> DistributedLearnerCore:
        """Create the production ROCm core from the exact one-time migration bundle."""

        validate_additional_evaluation_gate_relative_steps(additional_evaluation_gate_relative_steps)
        if config.algorithm.device != "cuda:0":
            raise DistributedLearnerError("production migration target must be cuda:0")
        source = Path(migration_bundle_path).expanduser().resolve()
        bundle = load_migration_bundle(
            source,
            expected_parent_sha256=expected_parent_sha256,
            expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        )
        observation_dim = int(bundle.migrated_checkpoint["learner"]["observation_dim"])
        observed_identity = _continuation_identity(config, observation_dim=observation_dim)
        if observed_identity != bundle.distributed_continuation_identity:
            raise DistributedLearnerError(
                "runtime config/map/schema identity differs from migration"
            )

        validate_migration_target_lineage(bundle, lineage_id)
        require_crossq_fresh_start(config, bundle, chain_anchor_sha256=chain_anchor_sha256)
        _require_temperature_control_branch(config, bundle)
        require_soft_return_pair_fresh_start(bundle, chain_anchor_sha256=chain_anchor_sha256)

        if bundle.kind == QRSAC_GEOMETRY_PREVIEW_BRANCH_KIND and (
            chain_anchor_sha256 != ZERO_CHAIN_SHA256
        ):
            raise DistributedLearnerError(
                "geometry-preview fresh migration requires the ZERO transition chain"
            )

        learner_arguments: dict[str, Any] = {
            "seed": config.experiment.seed, "policy_guard": config.policy_guard,
        }
        if config.temperature_control is not None:
            learner_arguments["temperature_control"] = config.temperature_control
        learner = SACLearner(
            observation_dim,
            config.algorithm,
            **learner_arguments,
        )
        torch = learner.torch
        if not torch.cuda.is_available():
            raise DistributedLearnerError("ROCm torch.cuda API is unavailable")
        properties = torch.cuda.get_device_properties(0)
        if getattr(properties, "gcnArchName", None) != "gfx1100":
            raise DistributedLearnerError("distributed learner is not on native gfx1100")
        if "7900 XTX" not in torch.cuda.get_device_name(0):
            raise DistributedLearnerError("distributed learner device is not the RX 7900 XTX")

        replay = ReplayBuffer(
            config.replay.capacity,
            observation_dim,
            storage_dtype=config.replay.storage_dtype,
            seed=config.experiment.seed,
        )
        apply_migrated_learner_and_replay(bundle, learner=learner, replay=replay)
        install_geometry_preview_learner_runtime(learner, config)
        protected_replay: ProtectedReplay | None = None
        protected_successful_episodes = 0
        protected_successful_transitions = 0
        protected_retained_episode_lengths: list[int] = []
        if config.protected_replay is not None:
            protected_state = _validate_protected_success_state(
                bundle.migrated_checkpoint.get("protected_success_replay"),
                config=config,
                observation_dim=observation_dim,
                source_checkpoint_sha256=_sha256(
                    bundle.provenance["parent_checkpoint_sha256"],
                    "migration parent checkpoint",
                ),
            )
            assert protected_state is not None
            if config.protected_replay.retention_policy == "legacy_fifo_success_v1":
                protected_replay = ReplayBuffer(
                    config.protected_replay.capacity,
                    observation_dim,
                    storage_dtype=config.replay.storage_dtype,
                    seed=config.experiment.seed,
                )
                protected_replay.load_state_dict(copy.deepcopy(protected_state["replay"]))
                protected_successful_episodes = int(
                    protected_state["successful_episodes_archived"]
                )
                protected_successful_transitions = int(
                    protected_state["successful_transitions_archived"]
                )
                protected_retained_episode_lengths = list(
                    protected_state["retained_episode_lengths"]
                )
            else:
                protected_replay = EpisodeSuccessReplayArchive(
                    config.protected_replay.capacity,
                    observation_dim,
                    retention_policy=config.protected_replay.retention_policy,
                    top_k_episodes=config.protected_replay.top_k_episodes,
                    source_checkpoint_sha256=bundle.provenance[
                        "parent_checkpoint_sha256"
                    ],
                    samples_per_batch=config.protected_replay.samples_per_batch,
                    storage_dtype=config.replay.storage_dtype,
                    seed=config.experiment.seed,
                    n_step=config.algorithm.n_step,
                    gamma=config.algorithm.gamma,
                    action_contract=_protected_episode_action_contract(config),
                )
                protected_replay.load_state_dict(copy.deepcopy(protected_state))
                protected_successful_episodes = (
                    protected_replay.successful_episodes_observed
                )
                protected_successful_transitions = (
                    protected_replay.successful_transitions_observed
                )
                protected_retained_episode_lengths = [
                    item.length for item in protected_replay.retained_metadata
                ]
        generator = torch.Generator(device="cuda:0")
        seed_learner_gpu_rng(bundle, generator)
        torch.cuda.synchronize()
        effective_chain_anchor = chain_anchor_sha256
        if bundle.kind in {
            PURE_RL_BRANCH_KIND,
            LATCHED_CONTROL_BRANCH_KIND,
            HYBRID_PEDAL_BRANCH_KIND,
            SPEED_OBJECTIVE_GUARD_TUNING_BRANCH_KIND,
            QRSAC_NSTEP5_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_BRANCH_KIND,
            QRSAC_NSTEP5_CLEAN_V2_BRANCH_KIND,
            QRSAC_SPEED_VNEXT_BRANCH_KIND,
            QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
            QRSAC_EXPLORATION_BRANCH_KIND,
            QRSAC_INDEPENDENT_PEDALS_BRANCH_KIND,
            QRSAC_CRITIC_CALIBRATED_BRANCH_KIND,
            QRSAC_ACTOR_CONTROL_BRANCH_KIND,
            REFERENCE_PENALTY_BRANCH_KIND,
            CRITIC_LR_BRANCH_KIND,
            TARGET_TRUNCATION_BRANCH_KIND,
            TARGET_ENTROPY_BRANCH_KIND,
            QRSAC_FULL_STATE_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
        }:
            branch = bundle.provenance.get("branch")
            if not isinstance(branch, dict):
                raise DistributedLearnerError("pure-RL branch provenance is missing")
            source_chain = _sha256(branch.get("source_transition_sha256"), "branch chain anchor")
            if chain_anchor_sha256 not in {ZERO_CHAIN_SHA256, source_chain}:
                raise DistributedLearnerError("explicit branch chain anchor differs from source")
            effective_chain_anchor = source_chain
        return cls(
            config=config,
            bundle=bundle,
            bundle_path=source,
            learner=learner,
            replay=replay,
            protected_replay=protected_replay,
            protected_successful_episodes=protected_successful_episodes,
            protected_successful_transitions=protected_successful_transitions,
            protected_retained_episode_lengths=protected_retained_episode_lengths,
            update_generator=generator,
            run_id=run_id,
            lineage_id=lineage_id,
            checkpoint_root=Path(checkpoint_root),
            actor_root=Path(actor_root),
            chain_anchor_sha256=effective_chain_anchor,
            additional_evaluation_gate_relative_steps=additional_evaluation_gate_relative_steps,
        )

    @classmethod
    def from_distributed_checkpoint(
        cls,
        *,
        config: ProjectConfig,
        migration_bundle_path: str | Path,
        expected_parent_sha256: str,
        expected_distributed_identity_sha256: str,
        resume_checkpoint_path: str | Path,
        expected_resume_checkpoint_sha256: str,
        run_id: str,
        lineage_id: str,
        checkpoint_root: str | Path,
        actor_root: str | Path,
        legacy_v1_attestation: LegacyV1CleanStopAttestation | None = None,
        additional_evaluation_gate_relative_steps: tuple[int, ...] = (),
        reference_control_full_start: VerifiedReferenceControlFullStart | None = None,
        reference_control_preparation_path: str | Path | None = None,
        expected_reference_control_preparation_sha256: str | None = None,
    ) -> DistributedLearnerCore:
        """Create a new ROCm service generation from one strict clean-stop checkpoint."""

        if (reference_control_preparation_path is None) != (
            expected_reference_control_preparation_sha256 is None
        ):
            raise DistributedLearnerError("reference-control preparation path/hash must be paired")
        if (
            reference_control_full_start is not None
            and reference_control_preparation_path is not None
        ):
            raise DistributedLearnerError("reference-control object/path are mutually exclusive")
        validate_additional_evaluation_gate_relative_steps(additional_evaluation_gate_relative_steps)
        if config.algorithm.device != "cuda:0":
            raise DistributedLearnerError("production distributed resume target must be cuda:0")
        bundle_source = Path(migration_bundle_path).expanduser().resolve()
        bundle = load_migration_bundle(
            bundle_source,
            expected_parent_sha256=expected_parent_sha256,
            expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        )
        require_crossq_fresh_start(config, bundle, resuming=True)
        require_soft_return_pair_fresh_start(bundle, resuming=True)
        resume_state = load_distributed_resume_checkpoint(
            resume_checkpoint_path,
            expected_checkpoint_sha256=expected_resume_checkpoint_sha256,
            config=config,
            bundle=bundle,
            bundle_path=bundle_source,
            expected_parent_sha256=expected_parent_sha256,
            expected_distributed_identity_sha256=expected_distributed_identity_sha256,
            run_id=run_id,
            lineage_id=lineage_id,
            legacy_v1_attestation=legacy_v1_attestation,
        )
        if reference_control_preparation_path is not None:
            from tmrl_speedrun.distributed_migration import DistributedMigrationError
            from tmrl_speedrun.qrsac_actor_control_migration import (
                compose_reference_control_full_start,
            )

            assert expected_reference_control_preparation_sha256 is not None
            try:
                reference_control_full_start = compose_reference_control_full_start(
                    resume_state,
                    preparation_path=Path(reference_control_preparation_path),
                    expected_preparation_sha256=expected_reference_control_preparation_sha256,
                )
            except DistributedMigrationError as exc:
                raise DistributedLearnerError(str(exc)) from exc
        observation_dim = int(resume_state.payload["learner"]["observation_dim"])
        learner_arguments: dict[str, Any] = {
            "seed": config.experiment.seed, "policy_guard": config.policy_guard,
        }
        if config.temperature_control is not None:
            learner_arguments["temperature_control"] = config.temperature_control
        learner = SACLearner(
            observation_dim,
            config.algorithm,
            **learner_arguments,
        )
        torch = learner.torch
        if not torch.cuda.is_available():
            raise DistributedLearnerError("ROCm torch.cuda API is unavailable")
        properties = torch.cuda.get_device_properties(0)
        if getattr(properties, "gcnArchName", None) != "gfx1100":
            raise DistributedLearnerError("distributed learner is not on native gfx1100")
        if "7900 XTX" not in torch.cuda.get_device_name(0):
            raise DistributedLearnerError("distributed learner device is not the RX 7900 XTX")

        replay = ReplayBuffer(
            config.replay.capacity,
            observation_dim,
            storage_dtype=config.replay.storage_dtype,
            seed=config.experiment.seed,
        )
        protected_replay: ProtectedReplay | None = None
        protected_successful_episodes = 0
        protected_successful_transitions = 0
        protected_retained_episode_lengths: list[int] = []
        if config.protected_replay is not None:
            if resume_state.protected_success_state is None:
                raise DistributedLearnerError(
                    "stable-replay resume checkpoint has no protected-success state"
                )
            if config.protected_replay.retention_policy == "legacy_fifo_success_v1":
                protected_replay = ReplayBuffer(
                    config.protected_replay.capacity,
                    observation_dim,
                    storage_dtype=config.replay.storage_dtype,
                    seed=config.experiment.seed,
                )
                protected_successful_episodes = int(
                    resume_state.protected_success_state[
                        "successful_episodes_archived"
                    ]
                )
                protected_successful_transitions = int(
                    resume_state.protected_success_state[
                        "successful_transitions_archived"
                    ]
                )
                protected_retained_episode_lengths = list(
                    resume_state.protected_success_state[
                        "retained_episode_lengths"
                    ]
                )
            else:
                protected_replay = EpisodeSuccessReplayArchive(
                    config.protected_replay.capacity,
                    observation_dim,
                    retention_policy=config.protected_replay.retention_policy,
                    top_k_episodes=config.protected_replay.top_k_episodes,
                    source_checkpoint_sha256=bundle.provenance[
                        "parent_checkpoint_sha256"
                    ],
                    samples_per_batch=config.protected_replay.samples_per_batch,
                    storage_dtype=config.replay.storage_dtype,
                    seed=config.experiment.seed,
                    n_step=config.algorithm.n_step,
                    gamma=config.algorithm.gamma,
                    action_contract=_protected_episode_action_contract(config),
                )
                protected_replay.load_state_dict(
                    copy.deepcopy(resume_state.protected_success_state)
                )
                protected_successful_episodes = (
                    protected_replay.successful_episodes_observed
                )
                protected_successful_transitions = (
                    protected_replay.successful_transitions_observed
                )
                protected_retained_episode_lengths = [
                    item.length for item in protected_replay.retained_metadata
                ]
        generator = torch.Generator(device="cuda:0")
        apply_distributed_resume_state(
            resume_state,
            learner=learner,
            replay=replay,
            protected_replay=protected_replay,
            update_generator=generator,
        )
        install_geometry_preview_learner_runtime(learner, config)
        torch.cuda.synchronize()
        return cls(
            config=config,
            bundle=bundle,
            bundle_path=bundle_source,
            learner=learner,
            replay=replay,
            protected_replay=protected_replay,
            protected_successful_episodes=protected_successful_episodes,
            protected_successful_transitions=protected_successful_transitions,
            protected_retained_episode_lengths=protected_retained_episode_lengths,
            update_generator=generator,
            run_id=run_id,
            lineage_id=lineage_id,
            checkpoint_root=Path(checkpoint_root),
            actor_root=Path(actor_root),
            resume_state=resume_state,
            additional_evaluation_gate_relative_steps=additional_evaluation_gate_relative_steps,
            reference_control_full_start=reference_control_full_start,
        )

    @staticmethod
    def _counter(value: dict[str, Any], name: str) -> int:
        raw = value.get(name)
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise DistributedLearnerError(f"invalid migrated counter {name}")
        return int(raw)

    @staticmethod
    def _positive_integer(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise DistributedLearnerError(f"{name} must be a positive integer")
        return int(value)

    @staticmethod
    def _progress(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DistributedLearnerError("best progress must be numeric")
        progress = float(value)
        if not math.isfinite(progress) or progress < 0:
            raise DistributedLearnerError("best progress must be finite and non-negative")
        return progress

    @staticmethod
    def _sha256(value: str, name: str) -> str:
        normalized = value.lower()
        if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
            raise DistributedLearnerError(f"{name} must be a SHA-256 digest")
        return normalized

    @property
    def continuation_identity_sha256(self) -> str:
        return str(self.bundle.distributed_continuation_identity["sha256"])

    @property
    def next_transition_id(self) -> int:
        return self.last_transition_id + 1

    @property
    def stop_resume_eligible(self) -> bool | None:
        return self._stop_resume_eligible

    def snapshot(self) -> DistributedLearnerSnapshot:
        with self._lock:
            diagnostics = self.policy_guard_diagnostics
            checkpointed_id = (
                self.environment_steps
                if self.latest_checkpoint is None
                else self.latest_checkpoint.checkpointed_transition_id
            )
            checkpointed_sha = (
                self.last_transition_sha256
                if self.latest_checkpoint is None
                else self.latest_checkpoint.checkpointed_transition_sha256
            )
            return DistributedLearnerSnapshot(
                environment_steps=self.environment_steps,
                training_updates=self.training_updates,
                replay_size=self.replay.size,
                replay_total_inserted=self.replay.total_inserted,
                actor_revision=self.actor_revision,
                actor_source_transition_id=self.actor_source_transition_id,
                actor_source_training_updates=self.actor_source_training_updates,
                checkpointed_transition_id=checkpointed_id,
                checkpointed_transition_sha256=checkpointed_sha,
                best_progress_m=self.best_progress_m,
                best_finish_time_ms=self.best_finish_time_ms,
                policy_guard_kl_count=diagnostics.reference_kl_count,
                policy_guard_kl_sum=diagnostics.reference_kl_sum,
                policy_guard_kl_mean=diagnostics._mean(
                    diagnostics.reference_kl_sum, diagnostics.reference_kl_count
                ),
                policy_guard_kl_max=diagnostics.reference_kl_max,
                policy_guard_kl_cap_violation_count=(
                    diagnostics.reference_kl_cap_violation_count
                ),
                policy_guard_actor_update_kl_count=diagnostics.actor_update_kl_count,
                policy_guard_actor_update_kl_sum=diagnostics.actor_update_kl_sum,
                policy_guard_actor_update_kl_mean=diagnostics._mean(
                    diagnostics.actor_update_kl_sum,
                    diagnostics.actor_update_kl_count,
                ),
                policy_guard_actor_update_kl_max=diagnostics.actor_update_kl_max,
                policy_guard_weighted_kl_count=diagnostics.weighted_kl_count,
                policy_guard_weighted_kl_sum=diagnostics.weighted_kl_sum,
                policy_guard_weighted_kl_mean=diagnostics._mean(
                    diagnostics.weighted_kl_sum, diagnostics.weighted_kl_count
                ),
                policy_guard_weighted_kl_max=diagnostics.weighted_kl_max,
                policy_guard_base_actor_loss_count=diagnostics.base_actor_loss_count,
                policy_guard_base_actor_loss_sum=diagnostics.base_actor_loss_sum,
                policy_guard_base_actor_loss_mean=diagnostics._mean(
                    diagnostics.base_actor_loss_sum,
                    diagnostics.base_actor_loss_count,
                ),
                policy_guard_base_actor_loss_max=diagnostics.base_actor_loss_max,
                policy_guard_actor_updates_applied=diagnostics.actor_updates_applied,
                policy_guard_actor_updates_skipped=diagnostics.actor_updates_skipped,
                policy_guard_actor_step_kl_count=diagnostics.actor_step_kl_count,
                policy_guard_actor_step_kl_sum=diagnostics.actor_step_kl_sum,
                policy_guard_actor_step_kl_mean=diagnostics._mean(
                    diagnostics.actor_step_kl_sum,
                    diagnostics.actor_step_kl_count,
                ),
                policy_guard_actor_step_kl_max=diagnostics.actor_step_kl_max,
                policy_guard_actor_update_rollbacks=diagnostics.actor_update_rollbacks,
                policy_guard_accepted_step_kl_count=diagnostics.accepted_step_kl_count,
                policy_guard_accepted_step_kl_sum=diagnostics.accepted_step_kl_sum,
                policy_guard_accepted_step_kl_mean=diagnostics._mean(
                    diagnostics.accepted_step_kl_sum, diagnostics.accepted_step_kl_count
                ),
                policy_guard_accepted_step_kl_max=diagnostics.accepted_step_kl_max,
                policy_guard_accepted_evidence_start_applied=(
                    diagnostics.accepted_evidence_start_applied
                ),
            )

    def actor_provider(self) -> tuple[ActorSnapshotMetadata, bytes]:
        with self._lock:
            return self._latest_actor

    def _actor_payload(self) -> bytes:
        from tmrl_speedrun.distributed_collector import (
            DistributedCollectorError,
            _geometry_preview_actor_layout,
        )

        preview_layout = None
        # Historical private facades expose only the algorithm/payload interface. They
        # cannot opt into a new layout without an explicit observation configuration.
        if hasattr(self.config, "observation"):
            try:
                preview_layout = _geometry_preview_actor_layout(
                    self.config, observation_dim=self.learner.observation_dim,
                )
            except DistributedCollectorError as exc:
                raise DistributedLearnerError(
                    "portable geometry preview layout admission failed"
                ) from exc
        if preview_layout is not None:
            from tmrl_speedrun.geometry_preview_models import SplitPrefixAffine

            reference_actor = self.learner.reference_actor
            if reference_actor is None:
                raise DistributedLearnerError(
                    "portable geometry preview reference actor is missing"
                )
            target_critic = self.learner.target_critic
            if target_critic is None:
                raise DistributedLearnerError("portable geometry preview target critic is missing")
            try:
                slots = (
                    (self.learner.actor.trunk, "actor", 112),
                    (reference_actor.trunk, "actor", 112),
                    (self.learner.critic.q1, "critic", 117),
                    (self.learner.critic.q2, "critic", 117),
                    (target_critic.q1, "critic", 117),
                    (target_critic.q2, "critic", 117),
                )
                for parent, role, width in slots:
                    first = parent[0]
                    if (
                        type(first) is not SplitPrefixAffine
                        or type(first.role) is not str or first.role != role
                        or type(first.schema_version) is not int or first.schema_version != 1
                        or type(first.in_features) is not int or first.in_features != width
                        or type(first.out_features) is not int or first.out_features != 64
                        or tuple(first.weight.shape) != (64, width)
                        or tuple(first.bias.shape) != (64,)
                        or set(first._parameters) != {"weight", "bias"}
                        or first._buffers or first._modules
                    ):
                        raise DistributedLearnerError(
                            "portable geometry preview requires actual split-prefix models"
                        )
            except (AttributeError, IndexError, TypeError) as exc:
                raise DistributedLearnerError(
                    "portable geometry preview split-prefix models are missing"
                ) from exc
        else:
            # Keep legacy imports/bytes unchanged, but never label a positively known
            # new execution layout as the historical dense schema. Inspect class provenance,
            # not tensor width; import its definition only when that class is present.
            for role_name in ("actor", "reference_actor", "critic", "target_critic"):
                model = getattr(self.learner, role_name, None)
                modules = getattr(model, "modules", None)
                if not callable(modules):
                    continue
                for layer in modules():
                    if any(
                        base.__module__ == "tmrl_speedrun.geometry_preview_models"
                        and base.__name__ == "SplitPrefixAffine"
                        for base in type(layer).__mro__
                    ):
                        from tmrl_speedrun.geometry_preview_models import SplitPrefixAffine

                        if isinstance(layer, SplitPrefixAffine):
                            raise DistributedLearnerError(
                                "disabled geometry preview cannot publish known split-prefix models"
                            )
        payload = {
            "schema_version": ACTOR_PAYLOAD_SCHEMA_VERSION,
            "kind": {
                "sac": "tmrl_sac_actor",
                "hybrid_sac": "tmrl_hybrid_sac_actor",
                "qrsac": "tmrl_qrsac_actor",
                "hybrid_crossq_v1": "tmrl_hybrid_crossq_v1_actor",
            }[self.config.algorithm.name],
            "continuation_identity_sha256": self.continuation_identity_sha256,
            "observation_dim": self.learner.observation_dim,
            "action_dim": self.learner.action_dim,
            "algorithm": dataclasses.asdict(self.config.algorithm),
            "actor_revision": self.actor_revision,
            "source_training_updates": self.training_updates,
            "source_transition_id": self.environment_steps,
            "actor": self.learner.actor_state_cpu(),
        }
        if preview_layout is not None:
            payload["schema_version"] = 2
            payload["kind"] = "tmrl_qrsac_geometry_preview_actor_v1"
            payload["model_layout"] = preview_layout
        buffer = io.BytesIO()
        self.learner.torch.save(payload, buffer)
        return buffer.getvalue()

    def _publish_actor(self) -> tuple[ActorSnapshotMetadata, bytes]:
        payload = self._actor_payload()
        metadata = self.actor_store.publish(
            payload,
            actor_revision=self.actor_revision,
            continuation_identity_sha256=self.continuation_identity_sha256,
            source_training_updates=self.training_updates,
            source_transition_id=self.environment_steps,
        )
        self.actor_source_transition_id = self.environment_steps
        self.actor_source_training_updates = self.training_updates
        return metadata, payload

    def evaluation_gate_diagnostics(self) -> list[dict[str, Any]]:
        return [
            dataclasses.asdict(self.evaluation_gate_artifacts[relative])
            for relative in sorted(self.evaluation_gate_artifacts)
        ]

    def evaluation_gate_schedule_diagnostics(self) -> dict[str, Any]:
        """Describe the opt-in capture plan separately from immutable training config."""

        return {
            "schema_version": 1,
            "kind": "tmrl_additive_full_evaluation_gate_schedule",
            "start_environment_steps": self.evaluation_gate_start_environment_steps,
            "start_training_updates": self.evaluation_gate_start_training_updates,
            "configured_relative_steps": list(
                self.config.checkpoint.evaluation_gate_relative_steps
            ),
            "additional_relative_steps": list(self.additional_evaluation_gate_relative_steps),
            "effective_relative_steps": list(self.evaluation_gate_relative_steps),
            "checkpoint_kind": "distributed_evaluation_gate",
            "full_state": True,
            "resume_eligible": False,
            "training_config_changed": False,
        }

    def _save_evaluation_gate_if_due(self) -> int | None:
        relative = self.environment_steps - self.evaluation_gate_start_environment_steps
        if (
            relative not in self.evaluation_gate_relative_steps
            or relative in self.evaluation_gate_artifacts
        ):
            return None
        filename = (
            f"evaluation-gate-rel-{relative:06d}-"
            f"env-{self.environment_steps:012d}-upd-{self.training_updates:012d}.pt"
        )
        target = self.checkpoint_root / filename
        if target.exists():
            raise DistributedLearnerError("immutable evaluation-gate checkpoint exists")
        _atomic_torch_save(
            self.learner.torch,
            self.checkpoint_payload(kind="distributed_evaluation_gate"),
            target,
        )
        artifact = EvaluationGateArtifact(
            relative_environment_steps=relative,
            environment_steps=self.environment_steps,
            training_updates=self.training_updates,
            path=str(target.resolve()),
            sha256=_sha256_file(target),
            bytes=target.stat().st_size,
        )
        self.evaluation_gate_artifacts[relative] = artifact
        return relative

    def _protected_success_payload(self) -> dict[str, Any] | None:
        if self.protected_replay is None:
            return None
        protected_config = self.config.protected_replay
        if protected_config is None:
            raise DistributedLearnerError("protected replay exists while config is disabled")
        if isinstance(self.protected_replay, EpisodeSuccessReplayArchive):
            return self.protected_replay.state_dict()
        return {
            "schema_version": 1,
            "kind": "protected_success_replay",
            "capacity": protected_config.capacity,
            "samples_per_batch": protected_config.samples_per_batch,
            "successful_episodes_archived": self.protected_successful_episodes,
            "successful_transitions_archived": self.protected_successful_transitions,
            "retained_episode_lengths": list(self.protected_retained_episode_lengths),
            "replay": self.protected_replay.state_dict(include_data=True),
        }

    def _sample_update_batch(self) -> Any:
        protected_config = self.config.protected_replay
        protected = self.protected_replay
        if protected_config is None or protected is None:
            return self.replay.sample(self.config.replay.batch_size)
        if isinstance(protected, EpisodeSuccessReplayArchive):
            if protected.size == 0:
                protected.record_main_only_batch(self.config.replay.batch_size)
                return self.replay.sample(self.config.replay.batch_size)
        elif protected.size < protected_config.samples_per_batch:
            return self.replay.sample(self.config.replay.batch_size)
        protected_count = protected_config.samples_per_batch
        main_count = self.config.replay.batch_size - protected_count
        return concatenate_replay_batches(
            self.replay.sample(main_count),
            (
                protected.sample(
                    protected_count,
                    total_batch_size=self.config.replay.batch_size,
                )
                if isinstance(protected, EpisodeSuccessReplayArchive)
                else protected.sample(protected_count)
            ),
        )

    def _append_success_candidate(self, transition: TransitionRecord) -> None:
        if self.protected_replay is None:
            return
        start_delta = transition.collector.episodes_started - self.episodes_started
        automatic_reset_delta = (
            transition.collector.automatic_resets - self.automatic_resets
        )
        if start_delta > 0:
            # Any generation change invalidates the prior prefix. Only exactly one start
            # authenticated by exactly one automatic fresh-race reset establishes a complete
            # new candidate only on a nonterminal row. A start and finish collapsed onto the
            # same row is ambiguous; same-race rebaselines and aggregated recoveries remain
            # fail-closed until a later verified 1/1 nonterminal fresh reset.
            self._success_candidate.clear()
            self._success_candidate_eligible = (
                start_delta == 1
                and automatic_reset_delta == 1
                and not (transition.terminated or transition.truncated)
            )
        if not self._success_candidate_eligible:
            return
        self._success_candidate.append(copy.deepcopy(transition))

    def _finish_success_candidate(self, transition: TransitionRecord) -> None:
        protected = self.protected_replay
        protected_config = self.config.protected_replay
        if protected is None or protected_config is None:
            return
        if not (transition.terminated or transition.truncated):
            return
        candidate = self._success_candidate
        self._success_candidate = []
        candidate_eligible = self._success_candidate_eligible
        self._success_candidate_eligible = False
        if not candidate_eligible:
            return
        if (
            transition.terminal_reason != "finish"
            or float(transition.reward_components.get("finish", 0.0)) <= 0.0
        ):
            return
        incoming = len(candidate)
        if incoming <= 0:
            raise DistributedLearnerError("finished episode has no protected replay candidate")
        if incoming > protected_config.capacity:
            raise DistributedLearnerError(
                "one finished episode exceeds protected-success replay capacity"
            )

        if isinstance(protected, EpisodeSuccessReplayArchive):
            if transition.episode_finish_time_ms is None:
                raise DistributedLearnerError(
                    "episode-aware replay requires authenticated finish time"
                )
            result = protected.consider_transition_v2_episode(
                transitions=candidate,
            )
            self.protected_successful_episodes = (
                protected.successful_episodes_observed
            )
            self.protected_successful_transitions = (
                protected.successful_transitions_observed
            )
            self.protected_retained_episode_lengths = [
                item.length for item in protected.retained_metadata
            ]
            if result.terminal_transition_id != transition.transition_id:
                raise DistributedLearnerError("protected success diagnostic drifted")
            return

        state = protected.state_dict(include_data=True)
        data = state["data"]
        size = int(state["size"])
        capacity = int(state["capacity"])
        position = int(state["position"])
        if size < capacity:
            indices = np.arange(size, dtype=np.int64)
        else:
            indices = np.concatenate(
                (np.arange(position, capacity), np.arange(0, position))
            ).astype(np.int64, copy=False)
        chronological = {name: np.asarray(value)[indices].copy() for name, value in data.items()}

        lengths = list(self.protected_retained_episode_lengths)
        if sum(lengths) != size:
            raise DistributedLearnerError("protected episode lengths do not match replay size")
        remove = 0
        retained_size = size
        while lengths and retained_size + incoming > capacity:
            retained_size -= lengths.pop(0)
            remove = size - retained_size
        if retained_size + incoming > capacity:
            raise DistributedLearnerError("could not evict whole protected episodes for capacity")

        kept = {name: value[remove:] for name, value in chronological.items()}
        component_names = tuple(protected.component_names)
        incoming_arrays = {
            "observations": np.asarray(
                [item.observation for item in candidate],
                dtype=protected.storage_dtype,
            ),
            "actions": np.asarray(
                [item.replay_action for item in candidate], dtype=np.float32
            ),
            "rewards": np.asarray(
                [item.reward for item in candidate], dtype=np.float32
            ),
            "next_observations": np.asarray(
                [item.next_observation for item in candidate],
                dtype=protected.storage_dtype,
            ),
            "terminated": np.asarray(
                [item.terminated for item in candidate], dtype=np.bool_
            ),
            "truncated": np.asarray(
                [item.truncated for item in candidate], dtype=np.bool_
            ),
            "n_steps": np.ones(incoming, dtype=np.uint8),
            "reward_components": np.asarray(
                [
                    [item.reward_components[name] for name in component_names]
                    for item in candidate
                ],
                dtype=np.float32,
            ),
        }
        merged = {
            name: np.concatenate((kept[name], incoming_arrays[name]), axis=0)
            for name in kept
        }
        new_size = retained_size + incoming
        new_total_inserted = int(state["total_inserted"]) + incoming
        new_state = {
            "schema_version": 2,
            "capacity": capacity,
            "observation_dim": protected.observation_dim,
            "action_dim": protected.action_dim,
            "storage_dtype": protected.storage_dtype.name,
            "component_names": component_names,
            "position": 0 if new_size == capacity else new_size,
            "size": new_size,
            "total_inserted": new_total_inserted,
            "rng_state": copy.deepcopy(state["rng_state"]),
            "data": merged,
        }
        rebuilt = ReplayBuffer(
            capacity,
            protected.observation_dim,
            action_dim=protected.action_dim,
            storage_dtype=protected.storage_dtype.name,
            seed=self.config.experiment.seed,
            component_names=component_names,
        )
        rebuilt.load_state_dict(new_state)
        self.protected_replay = rebuilt
        self.protected_successful_episodes += 1
        self.protected_successful_transitions = new_total_inserted
        self.protected_retained_episode_lengths = [*lengths, incoming]

    def _insert_n_step_rows(self, rows: tuple[NStepReplayTransition, ...]) -> None:
        for row in rows:
            self.replay.add(
                np.asarray(row.observation, dtype=np.float32),
                row.action,
                row.reward,
                np.asarray(row.next_observation, dtype=np.float32),
                row.terminated,
                row.truncated,
                row.reward_components,
                n_steps=row.n_steps,
            )

    def _validate_collector(self, transition: TransitionRecord) -> None:
        watermark = transition.collector
        if watermark.environment_steps != self.last_transition_id + 1:
            raise DistributedLearnerError("collector environment counter is not exactly next")
        for name, previous in (
            ("episodes_started", self.episodes_started),
            ("episodes_completed", self.episodes_completed),
            ("automatic_resets", self.automatic_resets),
            ("finishes", self.finishes),
        ):
            observed = int(getattr(watermark, name))
            if observed < previous:
                raise DistributedLearnerError(f"collector counter {name} regressed")
        if watermark.best_progress_m < self.best_progress_m:
            raise DistributedLearnerError("collector best progress regressed")
        if not _best_time_progression(self.best_finish_time_ms, watermark.best_finish_time_ms):
            raise DistributedLearnerError("collector best finish time regressed or disappeared")
        if transition.schema_version >= 2:
            started_delta = watermark.episodes_started - self.episodes_started
            automatic_reset_delta = watermark.automatic_resets - self.automatic_resets
            if automatic_reset_delta > started_delta:
                raise DistributedLearnerError(
                    "collector automatic-reset delta exceeds episode-start delta"
                )
            current_finish_time = transition.episode_finish_time_ms
            expected_best_finish_time = self.best_finish_time_ms
            if current_finish_time is not None:
                expected_best_finish_time = (
                    current_finish_time
                    if expected_best_finish_time is None
                    else min(expected_best_finish_time, current_finish_time)
                )
            if watermark.best_finish_time_ms != expected_best_finish_time:
                raise DistributedLearnerError(
                    "collector best finish time is not the exact authenticated run-best"
                )
            boundary = transition.terminated or transition.truncated
            completed_delta = watermark.episodes_completed - self.episodes_completed
            if completed_delta != int(boundary):
                raise DistributedLearnerError(
                    "collector completed-episode delta contradicts transition boundary"
                )
            successful_finish = transition.episode_finish_time_ms is not None
            finish_delta = watermark.finishes - self.finishes
            if finish_delta != int(successful_finish):
                raise DistributedLearnerError(
                    "collector finish delta contradicts authenticated finish transition"
                )

    def _apply_collector(self, watermark: CollectorWatermark) -> None:
        self.environment_steps = watermark.environment_steps
        self.episodes_started = watermark.episodes_started
        self.episodes_completed = watermark.episodes_completed
        self.automatic_resets = watermark.automatic_resets
        self.finishes = watermark.finishes
        self.best_progress_m = watermark.best_progress_m
        self.best_finish_time_ms = watermark.best_finish_time_ms

    def on_transition(self, transition: TransitionRecord, journal: DurableLearnerJournal) -> None:
        """Transport callback: consume one newly fsynced transition exactly once."""

        with self._lock:
            transition.verify_content_hash()
            if journal.accepted_through < transition.transition_id:
                raise DistributedLearnerError("transition callback ran before journal durability")
            if journal.accepted_through != transition.transition_id:
                raise DistributedLearnerError("transition callback is not the journal tail")
            if journal.chain_sha256 != transition.content_sha256:
                raise DistributedLearnerError("transition callback differs from journaled content")
            if transition.transition_id != self.next_transition_id:
                raise DistributedLearnerError("learner transition ID is not exactly next")
            if transition.previous_transition_sha256 != self.last_transition_sha256:
                raise DistributedLearnerError("learner transition predecessor mismatch")
            self._validate_collector(transition)
            prior_best_progress_m = self.best_progress_m
            prior_best_finish_time_ms = self.best_finish_time_ms

            self._append_success_candidate(transition)
            self._insert_n_step_rows(self.n_step_accumulator.append(transition))
            self._apply_collector(transition.collector)
            self._finish_success_candidate(transition)
            self.last_transition_id = transition.transition_id
            self.last_transition_sha256 = transition.content_sha256
            if (
                self.replay.total_inserted + self.n_step_accumulator.pending_count
                != self.environment_steps
            ):
                raise DistributedLearnerError(
                    "replay plus pending n-step count diverged from environment steps"
                )

            desired_updates = max(
                0,
                int(
                    (self.environment_steps - self.config.algorithm.warmup_steps)
                    * self.config.algorithm.updates_per_env_step
                ),
            )
            updates_before = self.training_updates
            last_metrics: SACMetrics | None = None
            update_started = time.perf_counter_ns()
            while (
                self.replay.size >= self.config.replay.batch_size
                and self.training_updates < desired_updates
            ):
                last_metrics = self.learner.update(
                    self._sample_update_batch(),
                    generator=self.update_generator,
                )
                _require_finite_sac_metrics(last_metrics)
                guard = self.config.policy_guard
                self.policy_guard_diagnostics.observe(
                    last_metrics,
                    max_reference_kl=(None if guard is None else guard.max_reference_kl),
                )
                self.training_updates += 1
            update_elapsed_ms = (time.perf_counter_ns() - update_started) / 1_000_000.0
            if self.learner.updates != self.training_updates:
                raise DistributedLearnerError("learner and distributed update counters diverged")

            actor_published = False
            if (
                self.training_updates - self.actor_source_training_updates
                >= self.config.algorithm.policy_sync_interval_updates
            ):
                self.actor_revision += 1
                self._latest_actor = self._publish_actor()
                actor_published = True

            # Preserve the validated synchronous runner's completed-episode champion
            # semantics.  These files are observational champions, never recovery
            # watermarks: the durable journal is compacted only by save_checkpoint below.
            champion_progress_saved = False
            champion_time_saved = False
            if transition.terminated or transition.truncated:
                champion_payload: dict[str, Any] | None = None
                if (
                    self.config.checkpoint.protect_best_progress
                    and self.best_progress_m > prior_best_progress_m
                ):
                    champion_payload = self.checkpoint_payload(kind="distributed_champion")
                    champion_progress_saved = (
                        self.champion_store.maybe_save_best_progress(
                            champion_payload,
                            progress_m=self.best_progress_m,
                            environment_steps=self.environment_steps,
                            training_updates=self.training_updates,
                        )
                        is not None
                    )
                if (
                    self.config.checkpoint.protect_best_time
                    and transition.terminal_reason == "finish"
                    and self.best_finish_time_ms is not None
                    and (
                        prior_best_finish_time_ms is None
                        or self.best_finish_time_ms < prior_best_finish_time_ms
                    )
                ):
                    if champion_payload is None:
                        champion_payload = self.checkpoint_payload(kind="distributed_champion")
                    champion_time_saved = (
                        self.champion_store.maybe_save_best_time(
                            champion_payload,
                            finish_time_ms=self.best_finish_time_ms,
                            environment_steps=self.environment_steps,
                            training_updates=self.training_updates,
                        )
                        is not None
                    )

            evaluation_gate_relative_step = self._save_evaluation_gate_if_due()
            checkpointed = False
            if self.environment_steps % self.config.checkpoint.save_every_env_steps == 0:
                self.save_checkpoint(journal=journal, kind="periodic")
                checkpointed = True

            self.latest_step = DistributedLearnerStep(
                transition_id=transition.transition_id,
                environment_steps=self.environment_steps,
                training_updates=self.training_updates,
                updates_performed=self.training_updates - updates_before,
                actor_revision=self.actor_revision,
                actor_published=actor_published,
                champion_progress_saved=champion_progress_saved,
                champion_time_saved=champion_time_saved,
                checkpointed=checkpointed,
                evaluation_gate_relative_step=evaluation_gate_relative_step,
                update_elapsed_ms=update_elapsed_ms,
                last_metrics=_metrics_payload(last_metrics),
            )

    def _lineage(self) -> dict[str, Any]:
        parent_lineage = self.bundle.migrated_checkpoint.get("lineage")
        source_generation = (
            int(parent_lineage.get("generation", 0)) if isinstance(parent_lineage, dict) else 0
        )
        result = {
            "generation": source_generation + 1 + self.service_generation,
            "root_checkpoint_sha256": (
                parent_lineage.get("root_checkpoint_sha256")
                if isinstance(parent_lineage, dict)
                else self.bundle.provenance["parent_checkpoint_sha256"]
            ),
            "parent_checkpoint": self.bundle.provenance["parent_checkpoint_path"],
            "parent_checkpoint_sha256": self.bundle.provenance["parent_checkpoint_sha256"],
            "parent_kind": self.bundle.migrated_checkpoint.get("kind"),
            "parent_training_source": self.bundle.migrated_checkpoint.get("training_source"),
            "parent_counters": copy.deepcopy(self.bundle.migrated_checkpoint.get("counters")),
            "substrate_migration": {
                "kind": self.bundle.kind,
                "migration_bundle": str(self.bundle_path),
                "migration_bundle_sha256": self.bundle_sha256,
                "distributed_continuation_identity_sha256": (self.continuation_identity_sha256),
                "bitwise_equivalent_to_synchronous_stream": False,
            },
            "distributed_service": {
                "run_id": self.run_id,
                "lineage_id": self.lineage_id,
                "service_generation": self.service_generation,
                "resume_parent_checkpoint_sha256": self.resume_parent_checkpoint_sha256,
                "resume_parent_transition_id": self.resume_parent_transition_id,
                "resume_parent_transition_sha256": self.resume_parent_transition_sha256,
                "resume_source_runtime_schema_version": (self.resume_source_runtime_schema_version),
                "legacy_v1_attestation": copy.deepcopy(self.legacy_v1_attestation_provenance),
                "environment_temporal_state_restored": False,
            },
        }
        if self.offline_actor_preparation is not None:
            result["offline_actor_preparation"] = copy.deepcopy(self.offline_actor_preparation)
        return result

    def checkpoint_payload(
        self,
        *,
        kind: str,
        stopped_reason: str | None = None,
        resume_eligible: bool = False,
        interrupted: bool = False,
    ) -> dict[str, Any]:
        if resume_eligible and (kind != "distributed_final" or not stopped_reason or interrupted):
            raise DistributedLearnerError(
                "only a non-interrupted clean distributed_final may be resume eligible"
            )
        change_l1, change_max = _actor_parameter_change(
            self.initial_actor, self.learner.actor_state_cpu()
        )
        learner_state = self.learner.state_dict()
        replay_state = self.replay.state_dict(include_data=True)
        protected_success_state = self._protected_success_payload()
        n_step_accumulator_state = self.n_step_accumulator.state_dict()
        generator_state = self.update_generator.get_state().clone()
        payload: dict[str, Any] = {
            "schema_version": 2,
            "kind": kind,
            "training_source": "continued_pure_rl_policy",
            "effective_device": "cuda:0",
            "config": config_summary(self.config),
            "continuation_identity": copy.deepcopy(self.bundle.distributed_continuation_identity),
            "lineage": self._lineage(),
            "learner": learner_state,
            "replay": replay_state,
            "normalization": {
                "schema_version": 1,
                "kind": "fixed_config",
                "learned_state": None,
            },
            "environment_state": copy.deepcopy(
                self.bundle.migrated_checkpoint["environment_state"]
            ),
            "counters": {
                "environment_steps": self.environment_steps,
                "training_updates": self.training_updates,
                "episodes_started": self.episodes_started,
                "episodes_completed": self.episodes_completed,
                "automatic_resets": self.automatic_resets,
                "finishes": self.finishes,
            },
            "achievements": {
                "best_progress_m": self.best_progress_m,
                "best_finish_time_ms": self.best_finish_time_ms,
            },
            "status": {"stopped_reason": stopped_reason, "interrupted": interrupted},
            "parameter_change": {
                "l1": change_l1,
                "max_abs": change_max,
                "changed": change_l1 > 0.0,
            },
            "distributed_runtime": {
                "schema_version": DISTRIBUTED_RUNTIME_SCHEMA_VERSION,
                "run_id": self.run_id,
                "lineage_id": self.lineage_id,
                "migration_bundle_sha256": self.bundle_sha256,
                "parent_checkpoint_sha256": self.bundle.provenance["parent_checkpoint_sha256"],
                "transition_id": self.last_transition_id,
                "transition_sha256": self.last_transition_sha256,
                "actor_revision": self.actor_revision,
                "actor_source_transition_id": self.actor_source_transition_id,
                "actor_source_training_updates": self.actor_source_training_updates,
                "learner_gpu_generator_state": generator_state,
                "learner_gpu_rng_derivation": self.bundle.learner_gpu_rng.to_state_dict(),
                "collector_action_rng_derivation": (
                    self.bundle.collector_action_rng.to_state_dict()
                ),
                "bitwise_equivalent_to_synchronous_stream": False,
                "core_state_sha256": _core_state_digest(
                    learner_state,
                    replay_state,
                    generator_state,
                    protected_success_state,
                    n_step_accumulator_state,
                ),
                "resume_eligible": resume_eligible,
                "clean_stop_reason": stopped_reason if resume_eligible else None,
                "service_generation": self.service_generation,
                "resume_parent_checkpoint_sha256": self.resume_parent_checkpoint_sha256,
                "resume_parent_transition_id": self.resume_parent_transition_id,
                "resume_parent_transition_sha256": self.resume_parent_transition_sha256,
                "environment_temporal_state_restored": False,
                "policy_guard_diagnostics": (
                    self.policy_guard_diagnostics.to_state_dict()
                ),
            },
        }
        if protected_success_state is not None:
            payload["protected_success_replay"] = protected_success_state
        payload["n_step_accumulator"] = n_step_accumulator_state
        return payload

    def save_checkpoint(
        self,
        *,
        journal: DurableLearnerJournal,
        kind: str = "periodic",
        stopped_reason: str | None = None,
        resume_eligible: bool = False,
        interrupted: bool = False,
    ) -> LearnerCheckpointWatermark:
        """Atomically save full state, publish its watermark, then compact the journal."""

        with self._lock:
            if journal.accepted_through != self.last_transition_id:
                raise DistributedLearnerError(
                    "checkpoint cannot cross an unprocessed or unjournaled transition"
                )
            if journal.chain_sha256 != self.last_transition_sha256:
                raise DistributedLearnerError("checkpoint journal chain differs from learner")
            filename = (
                f"learner-{self.last_transition_id:012d}-{self.training_updates:012d}-{kind}.pt"
            )
            target = self.checkpoint_root / filename
            if target.exists():
                raise DistributedLearnerError("immutable learner checkpoint already exists")
            _atomic_torch_save(
                self.learner.torch,
                self.checkpoint_payload(
                    kind=f"distributed_{kind}",
                    stopped_reason=stopped_reason,
                    resume_eligible=resume_eligible,
                    interrupted=interrupted,
                ),
                target,
            )
            metadata = self.checkpoint_store.publish(
                target,
                continuation_identity_sha256=self.continuation_identity_sha256,
                checkpointed_transition_id=self.last_transition_id,
                checkpointed_transition_sha256=self.last_transition_sha256,
                environment_steps=self.environment_steps,
                training_updates=self.training_updates,
                actor_revision=self.actor_revision,
            )
            journal.commit_checkpoint(metadata)
            self.latest_checkpoint = metadata
            if kind == "periodic":
                keep = self.config.checkpoint.keep_periodic
                periodic = sorted(self.checkpoint_root.glob("*-periodic.pt"))
                for obsolete in periodic[: max(0, len(periodic) - keep)]:
                    if obsolete != target:
                        obsolete.unlink(missing_ok=True)
            return metadata

    def on_stop(
        self,
        reason: str,
        journal: DurableLearnerJournal,
        *,
        resume_eligible: bool = True,
    ) -> None:
        """Transport stop callback: checkpoint every processed record before the stop ACK."""

        with self._lock:
            if not isinstance(reason, str) or not reason:
                raise DistributedLearnerError("stop reason must be non-empty")
            if journal.accepted_through != self.last_transition_id:
                raise DistributedLearnerError(
                    "cannot acknowledge stop with an unprocessed journal transition"
                )
            if journal.chain_sha256 != self.last_transition_sha256:
                raise DistributedLearnerError("stop journal chain differs from learner")
            if self.clean_stop_checkpoint_path is not None:
                if self._stop_resume_eligible is False and resume_eligible:
                    raise DistributedLearnerError(
                        "an interrupted final cannot later become resume eligible"
                    )
                return
            self._insert_n_step_rows(self.n_step_accumulator.flush_interrupted())
            if self.replay.total_inserted != self.environment_steps:
                raise DistributedLearnerError(
                    "shutdown n-step flush did not materialize every environment step"
                )
            if journal.checkpointed_through < self.last_transition_id:
                metadata = self.save_checkpoint(
                    journal=journal,
                    kind="final",
                    stopped_reason=reason,
                    resume_eligible=resume_eligible,
                    interrupted=not resume_eligible,
                )
                target = self.checkpoint_root / metadata.checkpoint_filename
            elif journal.checkpointed_through == self.last_transition_id:
                filename = (
                    f"learner-{self.last_transition_id:012d}-{self.training_updates:012d}-final.pt"
                )
                target = self.checkpoint_root / filename
                if target.exists():
                    raise DistributedLearnerError("immutable learner checkpoint already exists")
                _atomic_torch_save(
                    self.learner.torch,
                    self.checkpoint_payload(
                        kind="distributed_final",
                        stopped_reason=reason,
                        resume_eligible=resume_eligible,
                        interrupted=not resume_eligible,
                    ),
                    target,
                )
            else:
                raise DistributedLearnerError("stop journal checkpoint exceeds learner state")
            self.clean_stop_checkpoint_path = target
            self._stop_reason = reason
            self._stop_resume_eligible = resume_eligible
