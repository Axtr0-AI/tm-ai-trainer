"""Audited temperature/guard branch preserving the already learned speed-vNext core.

This is a new experiment, not a reinterpretation of the historical replay A/B test.
The source is one immutable own-gameplay checkpoint; validation reconstructs that
source and checks its previously audited payload digest even after an attacker
recomputes the migrated bundle's public integrity hashes.
"""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.config import ProjectConfig, config_summary, normalized_algorithm_config
from tmrl_speedrun.distributed_migration import (
    EQUIVALENCE_NOTE,
    RNG_DERIVATION,
    DistributedMigrationBundle,
    DistributedMigrationError,
    _derive_rng_split,
    _file_sha256,
    _sha256,
    _torch,
    _validate_identity,
    _validate_rng_stream,
    state_digest,
)
from tmrl_speedrun.qrsac_replay_ab_migration import (
    _SOURCE_COMPONENT_DIGESTS,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_CONTINUATION_IDENTITY_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

EXPLORATION_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_exploration_v1"
TARGET_EXPERIMENT = "tmrl-qrsac-speed-vnext-exploration-v1"
TARGET_LINEAGE_ID = "tmrl-qrsac-speed-vnext-exploration-v1-lineage-v1"
TARGET_SEED = 20261009
TARGET_CONFIG_SHA256 = "4521268dc283a54621d4e0319d77bb0bab9efc931e6df17af8639ade28e6af02"
TARGET_IDENTITY_SHA256 = "999d5bb9258a5cb3f06b6c47117a272e7f071519fe0ec47d18a47b45c24a6742"
INITIAL_ALPHA = 0.01
TARGET_GUARD = {
    "kind": "reference_kl_v1",
    "actor_freeze_updates": 2000,
    "actor_update_interval": 4,
    "kl_coefficient": 0.01,
    "max_reference_kl": 10.0,
    "freeze_alpha_with_actor": True,
}
_ROOT_REPLACED = frozenset(
    {"kind", "config", "continuation_identity", "lineage", "status", "parameter_change"}
)
_LEARNER_REPLACED = frozenset(
    {
        "config",
        "seed",
        "actor_optimizer",
        "log_alpha",
        "alpha_optimizer",
        "policy_guard",
        "numpy_random_state",
        "python_random_state",
        "torch_random_state",
    }
)
_PROVENANCE_FIELDS = frozenset(
    {
        "parent_checkpoint_path",
        "parent_checkpoint_sha256",
        "parent_checkpoint_schema_version",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "target_config_path",
        "target_config_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
        "source_replaced_state",
    }
)


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DistributedMigrationError(f"exploration {context} must be an object")
    return value


def _target_identity(source: dict[str, Any], target: dict[str, Any]) -> None:
    _validate_identity(source, "exploration source identity")
    _validate_identity(target, "exploration target identity")
    if source["sha256"] != SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("exploration source identity is not the audited source")
    if target["sha256"] != TARGET_IDENTITY_SHA256:
        raise DistributedMigrationError(
            "exploration target identity differs from approved experiment"
        )
    expected = copy.deepcopy(source)
    expected.pop("sha256")
    expected["config"]["experiment"]["seed"] = TARGET_SEED
    expected["config"]["algorithm"]["actor_lr"] = 0.0001
    expected["config"]["algorithm"]["actor_log_probability_semantics"] = "stable_pretanh_v2"
    expected["config"]["policy_guard"] = copy.deepcopy(TARGET_GUARD)
    observed = copy.deepcopy(target)
    observed.pop("sha256")
    if observed != expected:
        raise DistributedMigrationError(
            "exploration target changes settings beyond seed, actor LR, log probability and guard"
        )


def _fresh_optimizer(source: Any, *, learning_rate: float) -> dict[str, Any]:
    optimizer = copy.deepcopy(_mapping(source, "source optimizer"))
    if set(optimizer) != {"state", "param_groups"}:
        raise DistributedMigrationError("exploration optimizer fields are invalid")
    groups = optimizer["param_groups"]
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict):
        raise DistributedMigrationError("exploration optimizer groups are invalid")
    optimizer["state"] = {}
    groups[0]["lr"] = learning_rate
    return optimizer


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replacements = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replacements) != {"root", "learner"}:
        raise DistributedMigrationError("exploration source replacement sections are invalid")
    root = _mapping(replacements["root"], "source root replacements")
    learner = _mapping(replacements["learner"], "source learner replacements")
    if set(root) != _ROOT_REPLACED or set(learner) != _LEARNER_REPLACED:
        raise DistributedMigrationError("exploration source replacement fields are invalid")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(root))
    _mapping(source.get("learner"), "learner").update(copy.deepcopy(learner))
    if state_digest(source) != _SOURCE_COMPONENT_DIGESTS["payload"]:
        raise DistributedMigrationError("exploration reconstructed audited source payload mismatch")
    return source


def _branch_record(source: dict[str, Any], target_identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": EXPLORATION_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "target_lineage_id": TARGET_LINEAGE_ID,
        "source_kind": "distributed_final",
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_CONTINUATION_IDENTITY_SHA256,
        "target_continuation_identity_sha256": target_identity["sha256"],
        "config_changes": {
            "experiment.seed": {"from": source["config"]["experiment"]["seed"], "to": TARGET_SEED},
            "algorithm.actor_lr": {"from": 0.00003, "to": 0.0001},
            "algorithm.actor_log_probability_semantics": {
                "from": "legacy_epsilon_v1",
                "to": "stable_pretanh_v2",
            },
            "policy_guard": {"from": source["config"]["policy_guard"], "to": TARGET_GUARD},
        },
        "temperature_reset": {
            "alpha": INITIAL_ALPHA,
            "source_alpha": float(source["learner"]["log_alpha"].exp().item()),
            "reason": "audited_source_alpha_collapsed_to_7e-11",
        },
        "actor_freeze": {
            "anchor_start_updates": SOURCE_TRAINING_UPDATES,
            "unfreeze_update": SOURCE_TRAINING_UPDATES + 2000,
        },
        "state_preservation": {
            "actor": True,
            "critic": True,
            "target_critic": True,
            "critic_optimizer": True,
            "replay": True,
            "protected_replay": True,
            "n_step_accumulator": True,
            "counters": True,
            "achievements": True,
            "normalization": True,
            "environment_boundary": True,
            "replay_rng": True,
            "actor_optimizer": False,
            "alpha_optimizer": False,
            "log_alpha": False,
            "distributed_rng_streams": False,
            "lineage": False,
        },
    }


def _expected_learner(
    source: dict[str, Any], target_identity: dict[str, Any], learner_rng: Any
) -> dict[str, Any]:
    learner = copy.deepcopy(_mapping(source.get("learner"), "source learner"))
    algorithm = copy.deepcopy(target_identity["config"]["algorithm"])
    learner["config"] = normalized_algorithm_config(algorithm)
    learner["seed"] = TARGET_SEED
    learner["actor_optimizer"] = _fresh_optimizer(learner["actor_optimizer"], learning_rate=0.0001)
    learner["alpha_optimizer"] = _fresh_optimizer(
        learner["alpha_optimizer"], learning_rate=float(algorithm["entropy_lr"])
    )
    learner["log_alpha"] = _torch().tensor(math.log(INITIAL_ALPHA), dtype=_torch().float32)
    learner["policy_guard"] = {
        "schema_version": 1,
        "config": copy.deepcopy(TARGET_GUARD),
        "reference_actor": copy.deepcopy(learner["actor"]),
        "anchor_start_updates": SOURCE_TRAINING_UPDATES,
        "unfreeze_update": SOURCE_TRAINING_UPDATES + 2000,
        "last_kl": 0.0,
    }
    learner["torch_random_state"] = learner_rng.reference_cpu_state.detach().cpu().clone()
    learner["numpy_random_state"] = np.random.RandomState(learner_rng.seed & 0xFFFFFFFF).get_state()
    learner["python_random_state"] = random.Random(learner_rng.seed).getstate()
    return learner


def _new_lineage(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "generation": 0,
        "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "pure_rl": True,
        "exploration_branch": {
            "kind": EXPLORATION_BRANCH_KIND,
            "target_lineage_id": TARGET_LINEAGE_ID,
            "source_transition_sha256": SOURCE_TRANSITION_SHA256,
            "target_continuation_identity_sha256": identity["sha256"],
        },
    }


def validate_qrsac_exploration_bundle(bundle: DistributedMigrationBundle) -> None:
    if bundle.kind != EXPLORATION_BRANCH_KIND or set(bundle.provenance) != _PROVENANCE_FIELDS:
        raise DistributedMigrationError("exploration migration kind/provenance mismatch")
    provenance = bundle.provenance
    if (
        provenance["parent_checkpoint_sha256"] != SOURCE_CHECKPOINT_SHA256
        or provenance["parent_checkpoint_schema_version"] != 2
        or provenance["source_device"] != "cuda:0"
        or provenance["target_device"] != "cuda:0"
        or provenance["rng_derivation"] != RNG_DERIVATION
        or provenance["bitwise_equivalent_to_synchronous_stream"] is not False
        or provenance["equivalence_note"] != EQUIVALENCE_NOTE
    ):
        raise DistributedMigrationError("exploration provenance pins changed")
    if provenance["target_config_sha256"] != TARGET_CONFIG_SHA256:
        raise DistributedMigrationError("exploration target TOML hash differs from the experiment")
    for name in ("parent_checkpoint_path", "target_config_path"):
        if not isinstance(provenance[name], str) or not provenance[name]:
            raise DistributedMigrationError("exploration artifact path is missing")
    _target_identity(bundle.source_continuation_identity, bundle.distributed_continuation_identity)
    source = _source_projection(bundle)
    if source["continuation_identity"] != bundle.source_continuation_identity:
        raise DistributedMigrationError("exploration reconstructed source identity mismatch")
    if (
        _normalized_continuation_config(source["config"])
        != bundle.source_continuation_identity["config"]
    ):
        raise DistributedMigrationError("exploration source config identity mismatch")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256, source["learner"]["torch_random_state"]
    )
    if provenance["parent_torch_rng_sha256"] != parent_rng_sha:
        raise DistributedMigrationError("exploration parent RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    target_identity = bundle.distributed_continuation_identity
    migrated = bundle.migrated_checkpoint
    expected = copy.deepcopy(source)
    expected.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": migrated.get("config"),
            "continuation_identity": copy.deepcopy(target_identity),
            "learner": _expected_learner(source, target_identity, learner_rng),
            "lineage": _new_lineage(target_identity),
            "status": {"stopped_reason": "exploration_tuning_bootstrap", "interrupted": False},
            "parameter_change": {
                "schema_version": 1,
                "kind": EXPLORATION_BRANCH_KIND,
                "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "actor": "exact_source_tensors",
                "critics_and_replay": "exact_source_state",
                "temperature": INITIAL_ALPHA,
            },
        }
    )
    snapshot = _mapping(migrated.get("config"), "target config snapshot")
    if (
        _normalized_continuation_config(snapshot) != target_identity["config"]
        or snapshot.get("experiment", {}).get("name") != TARGET_EXPERIMENT
        or snapshot.get("experiment", {}).get("mode") != "continue"
    ):
        raise DistributedMigrationError("exploration target config snapshot mismatch")
    observed_learner_config = _mapping(
        _mapping(migrated.get("learner"), "migrated learner").get("config"),
        "migrated learner config",
    )
    expected_learner_config = _mapping(expected["learner"]["config"], "expected learner config")
    if "hybrid_mode_distribution" not in observed_learner_config:
        # Historical bundles omitted this one explicit legacy default. Adapt only the
        # reconstructed expectation, never the authenticated historical payload or hashes.
        # All other missing, unknown, or changed fields still fail the exact comparison.
        if expected_learner_config.get("hybrid_mode_distribution") != "legacy_categorical_v1":
            raise DistributedMigrationError("exploration missing non-legacy distribution metadata")
        expected_learner_config.pop("hybrid_mode_distribution")
    if state_digest(migrated) != state_digest(expected):
        raise DistributedMigrationError("exploration migrated state differs beyond allowed resets")
    if provenance["branch"] != _branch_record(source, target_identity):
        raise DistributedMigrationError("exploration branch proof changed")
    expected_integrity = {
        "source_payload_sha256": _SOURCE_COMPONENT_DIGESTS["payload"],
        "migrated_payload_sha256": state_digest(migrated),
        "source_actor_sha256": _SOURCE_COMPONENT_DIGESTS["actor"],
        "migrated_actor_sha256": state_digest(migrated["learner"]["actor"]),
        "source_replay_sha256": _SOURCE_COMPONENT_DIGESTS["replay"],
        "migrated_replay_sha256": state_digest(migrated["replay"]),
    }
    if bundle.integrity != expected_integrity:
        raise DistributedMigrationError("exploration integrity proof mismatch")


def create_qrsac_exploration_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Create a portable branch, preserving all own-gameplay model/replay knowledge."""
    if not trust_exact_source_checkpoint:
        raise DistributedMigrationError("exploration requires trust in the exact SHA-pinned source")
    if _sha256(expected_source_sha256, "exploration source") != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("exploration source is not the audited checkpoint")
    source_path = Path(source_checkpoint).expanduser().resolve()
    source_hash = _file_sha256(source_path)
    if source_hash != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("exploration source checkpoint SHA-256 mismatch")
    source = _torch().load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(source, dict) or state_digest(source) != _SOURCE_COMPONENT_DIGESTS["payload"]:
        raise DistributedMigrationError("exploration source differs from audited own-gameplay data")
    if _file_sha256(source_path) != source_hash:
        raise DistributedMigrationError("exploration source changed while loading")
    source_identity = _mapping(source.get("continuation_identity"), "source identity")
    target_identity = _continuation_identity(target_config, observation_dim=106)
    _target_identity(source_identity, target_identity)
    if (
        target_config.experiment.name != TARGET_EXPERIMENT
        or target_config.experiment.mode != "continue"
    ):
        raise DistributedMigrationError("exploration target experiment name/mode mismatch")
    target_path = target_config.source_path.resolve()
    if _file_sha256(target_path) != TARGET_CONFIG_SHA256:
        raise DistributedMigrationError("exploration target TOML hash differs from the experiment")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        source_hash, source["learner"]["torch_random_state"]
    )
    replaced = {
        "root": {name: copy.deepcopy(source[name]) for name in _ROOT_REPLACED},
        "learner": {name: copy.deepcopy(source["learner"][name]) for name in _LEARNER_REPLACED},
    }
    migrated = copy.deepcopy(source)
    migrated.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": config_summary(target_config),
            "continuation_identity": copy.deepcopy(target_identity),
            "learner": _expected_learner(source, target_identity, learner_rng),
            "lineage": _new_lineage(target_identity),
            "status": {"stopped_reason": "exploration_tuning_bootstrap", "interrupted": False},
            "parameter_change": {
                "schema_version": 1,
                "kind": EXPLORATION_BRANCH_KIND,
                "source_checkpoint_sha256": source_hash,
                "actor": "exact_source_tensors",
                "critics_and_replay": "exact_source_state",
                "temperature": INITIAL_ALPHA,
            },
        }
    )
    bundle = DistributedMigrationBundle(
        kind=EXPLORATION_BRANCH_KIND,
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": source_hash,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "target_config_path": str(target_path),
            "target_config_sha256": _file_sha256(target_path),
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": _branch_record(source, target_identity),
            "source_replaced_state": replaced,
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(target_identity),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": _SOURCE_COMPONENT_DIGESTS["payload"],
            "migrated_payload_sha256": state_digest(migrated),
            "source_actor_sha256": _SOURCE_COMPONENT_DIGESTS["actor"],
            "migrated_actor_sha256": state_digest(migrated["learner"]["actor"]),
            "source_replay_sha256": _SOURCE_COMPONENT_DIGESTS["replay"],
            "migrated_replay_sha256": state_digest(migrated["replay"]),
        },
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_exploration_bundle(bundle)
    if _file_sha256(source_path) != source_hash:
        raise DistributedMigrationError("exploration source changed during migration")
    return bundle
