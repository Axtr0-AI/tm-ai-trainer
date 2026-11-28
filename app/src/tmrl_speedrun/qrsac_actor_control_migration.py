"""Explicit trainable composition of the exact quarantined control preparation.

The parent is the immutable critic-calibrated *migration bundle*, not a fabricated
final checkpoint. Only its actor and actual actor Adam state are replaced. The
original fixed reference, value/temperature state, own-gameplay replay and normal
counters remain exact. Fifty offline actor attempts are attributed separately.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import random
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tmrl_speedrun.actor_control_preparation import (
    EXPECTED_ACTOR_OPTIMIZER_SHA256 as EXPECTED_ACTOR_OPTIMIZER_SHA256,
)
from tmrl_speedrun.actor_control_preparation import (
    EXPECTED_CONTROL_ACTOR_SHA256 as EXPECTED_CONTROL_ACTOR_SHA256,
)
from tmrl_speedrun.actor_control_preparation import (
    EXPECTED_PREPARATION_PAYLOAD_SHA256 as EXPECTED_PREPARATION_PAYLOAD_SHA256,
)
from tmrl_speedrun.actor_control_preparation import (
    load_control_preparation,
    validate_control_preparation,
)
from tmrl_speedrun.config import ProjectConfig, config_summary, normalized_algorithm_config
from tmrl_speedrun.distributed_migration import (
    EQUIVALENCE_NOTE,
    RNG_DERIVATION,
    DistributedMigrationBundle,
    DistributedMigrationError,
    RNGStreamProvenance,
    _derive_rng_split,
    _file_sha256,
    _sha256,
    _torch,
    _validate_identity,
    _validate_rng_stream,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.offline_critic_calibration import _finite
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    CRITIC_CALIBRATED_BRANCH_KIND,
    validate_qrsac_critic_calibrated_bundle,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    SOURCE_CHECKPOINT_SHA256 as ORIGINAL_SUBSTRATE_SHA256,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    SOURCE_ENVIRONMENT_STEPS as SOURCE_ENVIRONMENT_STEPS,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    SOURCE_TRAINING_UPDATES as SOURCE_TRAINING_UPDATES,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    SOURCE_TRANSITION_SHA256 as SOURCE_TRANSITION_SHA256,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    TARGET_CONFIG_SHA256 as SOURCE_CONFIG_SHA256,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    TARGET_GUARD as TARGET_GUARD,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    TARGET_IDENTITY_SHA256 as SOURCE_IDENTITY_SHA256,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

if TYPE_CHECKING:
    from tmrl_speedrun.distributed_learner import DistributedResumeState

ACTOR_CONTROL_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_actor_control_v1"
TARGET_EXPERIMENT = "tmrl-qrsac-speed-vnext-actor-control-v1"
TARGET_LINEAGE_ID = TARGET_EXPERIMENT + "-lineage-v1"
TARGET_SEED = 20261012
TARGET_CONFIG_SHA256 = "2e0ae8cc7395cc4cc451fd451621d37433f9182272969c343816297e9f156718"
TARGET_IDENTITY_SHA256 = "3417ba44c612b4fa950df3cdd559beeb54c696d96740d5ddfeb1a0d7f4ed5068"
TARGET_CONFIG_SNAPSHOT_SHA256 = "472ea541345225174e6cd6e594c9919a9238a469f402794c58710d2c9c467705"
SOURCE_BUNDLE_SHA256 = "8f31789b4f4dbb4890aedf5213f9fb5a500427a6e0a2e9a916345b4c2b522e49"
SOURCE_PAYLOAD_SHA256 = "dc4c5c4a844c47646c3f00517da30fc02f89ac530044c3640795a904142df352"
SOURCE_ENVELOPE_SHA256 = "c5764c525228b22eb5b257fa7d5bf8391c6e10d1f1f315cba80774629d6781af"
SOURCE_REFERENCE_ACTOR_SHA256 = "04baf0bea23f24b98ee42dee3ad83642466da31b5dcfa8bddbe6eb6c3a7d5362"
SOURCE_POLICY_GUARD_SHA256 = "8762f26c15dbd45f96bffdc3011fd88437b35c783ee569db4239f4260226f3ce"
# Exact separately published diagnostic file; it remains quarantined/non-resumable.
PREPARATION_SHA256 = "74f0fd5a77d565107a30addeca4c8f06a01527dcc6847b0174d7e53f79e5545c"
OFFLINE_ACTOR_ATTEMPTS = 50
TARGET_ACTOR_LR = 0.00001
TARGET_MAX_ACTOR_STEP_KL = 0.001
_ROOT_REPLACED = frozenset(
    {"kind", "config", "continuation_identity", "lineage", "status", "parameter_change"}
)
_LEARNER_REPLACED = frozenset(
    {
        "actor",
        "actor_optimizer",
        "config",
        "seed",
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
        "parent_kind",
        "source_device",
        "target_device",
        "rng_derivation",
        "parent_torch_rng_sha256",
        "target_config_path",
        "target_config_sha256",
        "bitwise_equivalent_to_synchronous_stream",
        "equivalence_note",
        "branch",
        "source_bundle_envelope",
        "source_replaced_state",
        "verified_control_preparation",
    }
)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DistributedMigrationError(f"actor-control {label} must be an object")
    return value


def _preparation_file_pin() -> str:
    if PREPARATION_SHA256 is None:
        raise DistributedMigrationError(
            "actor-control exact preparation file is not published/pinned"
        )
    return _sha256(PREPARATION_SHA256, "actor-control preparation file")


def _target_identity(source: dict[str, Any], target: dict[str, Any]) -> None:
    _validate_identity(source, "actor-control source identity")
    _validate_identity(target, "actor-control target identity")
    if source["sha256"] != SOURCE_IDENTITY_SHA256 or target["sha256"] != TARGET_IDENTITY_SHA256:
        raise DistributedMigrationError("actor-control continuation identity pins changed")
    expected = copy.deepcopy(source)
    expected.pop("sha256")
    expected["config"]["experiment"]["seed"] = TARGET_SEED
    expected["config"]["checkpoint"]["evaluation_gate_relative_steps"] = [0, 5000]
    observed = copy.deepcopy(target)
    observed.pop("sha256")
    if state_digest(observed) != state_digest(expected):
        raise DistributedMigrationError("actor-control target changes unapproved settings")


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replaced) != {"root", "learner"}:
        raise DistributedMigrationError("actor-control source replacement sections changed")
    root = _mapping(replaced["root"], "source root replacements")
    learner = _mapping(replaced["learner"], "source learner replacements")
    if set(root) != _ROOT_REPLACED or set(learner) != _LEARNER_REPLACED:
        raise DistributedMigrationError("actor-control source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(root))
    source["learner"].update(copy.deepcopy(learner))
    if state_digest(source) != SOURCE_PAYLOAD_SHA256:
        raise DistributedMigrationError("actor-control reconstructed exact8f317 payload mismatch")
    envelope = _mapping(bundle.provenance.get("source_bundle_envelope"), "source envelope")
    if state_digest(envelope) != SOURCE_ENVELOPE_SHA256:
        raise DistributedMigrationError("actor-control exact8f317 bundle envelope mismatch")
    source_bundle = DistributedMigrationBundle.from_state_dict(
        {**envelope, "migrated_checkpoint": source},
    )
    validate_qrsac_critic_calibrated_bundle(source_bundle)
    if (
        source_bundle.kind != CRITIC_CALIBRATED_BRANCH_KIND
        or source_bundle.distributed_continuation_identity != source["continuation_identity"]
    ):
        raise DistributedMigrationError("actor-control source bundle identity/kind changed")
    return source


def _verified_preparation(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    preparation = _mapping(
        bundle.provenance.get("verified_control_preparation"),
        "verified preparation",
    )
    try:
        validate_control_preparation(preparation)
    except ValueError as exc:
        raise DistributedMigrationError(f"actor-control preparation is not exact: {exc}") from exc
    if state_digest(preparation) != EXPECTED_PREPARATION_PAYLOAD_SHA256:
        raise DistributedMigrationError("actor-control compiled preparation payload mismatch")
    return preparation


def _expected_learner(
    source: dict[str, Any],
    preparation: dict[str, Any],
    identity: dict[str, Any],
    rng: RNGStreamProvenance,
) -> dict[str, Any]:
    learner = copy.deepcopy(_mapping(source["learner"], "source learner"))
    for key in ("actor", "actor_optimizer"):
        learner[key] = copy.deepcopy(preparation[key])
    learner["config"] = normalized_algorithm_config(copy.deepcopy(identity["config"]["algorithm"]))
    learner["seed"] = TARGET_SEED
    learner["torch_random_state"] = rng.reference_cpu_state.detach().cpu().clone()
    learner["numpy_random_state"] = np.random.RandomState(rng.seed & 0xFFFFFFFF).get_state()
    learner["python_random_state"] = random.Random(rng.seed).getstate()
    return learner


def _branch_record(
    source: dict[str, Any],
    preparation: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    guard = source["learner"]["policy_guard"]
    return {
        "schema_version": 1,
        "kind": ACTOR_CONTROL_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "target_lineage_id": TARGET_LINEAGE_ID,
        "source_kind": "migration_bundle",
        "source_bundle_kind": CRITIC_CALIBRATED_BRANCH_KIND,
        "source_bundle_sha256": SOURCE_BUNDLE_SHA256,
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
        "target_continuation_identity_sha256": identity["sha256"],
        "config_adaptation": {
            "experiment.seed": {
                "from": source["config"]["experiment"]["seed"],
                "to": TARGET_SEED,
                "reason": "explicit_new_production_lineage_seed",
            },
            "checkpoint.evaluation_gate_relative_steps": {
                "from": source["config"]["checkpoint"].get("evaluation_gate_relative_steps", []),
                "to": [0, 5000],
                "reason": "immutable_full_initial_and_terminal_policies_for_matched_evaluation",
                "checkpoint_kind": "distributed_evaluation_gate",
                "created_by_normal_learner_core": True,
                "does_not_authorize_resume_or_promotion": True,
                "normal_update_counters_advanced": False,
            },
            "algorithm_reward_replay_and_exploration_settings_changed": False,
        },
        "preparation_sha256": _preparation_file_pin(),
        "preparation_payload_sha256": EXPECTED_PREPARATION_PAYLOAD_SHA256,
        "prepared_actor_sha256": EXPECTED_CONTROL_ACTOR_SHA256,
        "prepared_actor_optimizer_sha256": EXPECTED_ACTOR_OPTIMIZER_SHA256,
        "offline_actor_preparation": {
            "role": "control",
            "attempts": OFFLINE_ACTOR_ATTEMPTS,
            "ledger": copy.deepcopy(preparation["ledger"]),
            "actual_adam_parameter_steps": copy.deepcopy(preparation["optimizer_parameter_steps"]),
            "auxiliary_teacher_loss_coefficient": 0.0,
            "normal_updates_advanced": 0,
            "production_rng_advanced": False,
            "diagnostic_remains_non_resumable": True,
            "diagnostic_does_not_authorize_promotion": True,
        },
        "policy_guard_boundary": {
            "preserved_exactly": True,
            "source_guard_sha256": SOURCE_POLICY_GUARD_SHA256,
            "reference_actor_sha256": SOURCE_REFERENCE_ACTOR_SHA256,
            "reference_is_original04baf_not_prepared_actor": True,
            "anchor_start_updates": guard["anchor_start_updates"],
            "unfreeze_update": guard["unfreeze_update"],
            "additional_actor_freeze_updates": 0,
            "last_kl": guard["last_kl"],
            "last_kl_scope": "preserved_historical_source_measurement_not_prepared_actor_kl",
            "prepared_actor_fixed_reference_kl_claimed_zero": False,
        },
        "guard_diagnostics_scope": {
            "kind": "fresh_new_lineage_guard_v1",
            "source_diagnostics_sha256": state_digest(
                source["distributed_runtime"]["policy_guard_diagnostics"]
            ),
            "historical_diagnostics_preserved_as_source_provenance": True,
            "historical_guard_caps_reinterpreted": False,
            "runtime_diagnostics_reset_for_new_lineage": True,
            "initial_actor_updates_applied": 0,
            "initial_actor_update_rollbacks": 0,
            "initial_accepted_step_kl_count": 0,
            "initial_attempted_step_kl_count": 0,
            "offline_actor_attempts_are_not_live_diagnostics": True,
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "new_step_kl_cap": TARGET_MAX_ACTOR_STEP_KL,
        },
        "rng": {
            "production_derivation_parent": SOURCE_BUNDLE_SHA256,
            "production_parent_torch_state_sha256": state_digest(
                source["learner"]["torch_random_state"]
            ),
            "fresh_named_learner_and_collector_streams": True,
            "fresh_global_learner_streams": True,
            "replay_sampler_rng_preserved_exactly": True,
            "preparation_rng_used_for_production": False,
            "private_preparation_draws_sha256": preparation["private_draws_sha256"],
        },
        "state_preservation": {
            "critic": True,
            "target_critic": True,
            "critic_optimizer": True,
            "log_alpha": True,
            "alpha_optimizer": True,
            "policy_guard": True,
            "replay": True,
            "protected_replay": True,
            "n_step": True,
            "counters": True,
            "achievements": True,
            "normalization": True,
            "environment_boundary": True,
            "actor": False,
            "actor_optimizer": False,
            "lineage": False,
            "source_runtime_retained_as_evidence_not_restored": True,
            "environment_temporal_state_restored": False,
        },
        "promotion_authorized": False,
        "infinite_training_authorized": False,
    }


def _bootstrap(
    source: dict[str, Any],
    preparation: dict[str, Any],
    identity: dict[str, Any],
    rng: RNGStreamProvenance,
    snapshot: dict[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": snapshot,
            "continuation_identity": copy.deepcopy(identity),
            "learner": _expected_learner(source, preparation, identity, rng),
            "lineage": {
                "generation": 0,
                "root_checkpoint_sha256": SOURCE_BUNDLE_SHA256,
                "pure_rl": True,
                "actor_control_branch": {
                    "kind": ACTOR_CONTROL_BRANCH_KIND,
                    "target_lineage_id": TARGET_LINEAGE_ID,
                    "parent_kind": "migration_bundle",
                    "source_transition_sha256": SOURCE_TRANSITION_SHA256,
                    "target_continuation_identity_sha256": identity["sha256"],
                },
            },
            "status": {"stopped_reason": "actor_control_bootstrap", "interrupted": False},
            "parameter_change": {
                "schema_version": 1,
                "kind": ACTOR_CONTROL_BRANCH_KIND,
                "source_bundle_sha256": SOURCE_BUNDLE_SHA256,
                "preparation_sha256": _preparation_file_pin(),
                "offline_actor_attempts": OFFLINE_ACTOR_ATTEMPTS,
                "normal_updates_advanced": 0,
            },
        }
    )
    return target


def _integrity(source: dict[str, Any], target: dict[str, Any]) -> dict[str, str]:
    proof = {
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "source_bundle_envelope_sha256": SOURCE_ENVELOPE_SHA256,
        "preparation_payload_sha256": EXPECTED_PREPARATION_PAYLOAD_SHA256,
        "migrated_payload_sha256": state_digest(target),
        "migrated_learner_sha256": state_digest(target["learner"]),
    }
    for name in (
        "actor",
        "actor_optimizer",
        "critic",
        "target_critic",
        "critic_optimizer",
        "log_alpha",
        "alpha_optimizer",
        "policy_guard",
    ):
        proof[f"source_{name}_sha256"] = state_digest(source["learner"][name])
        proof[f"migrated_{name}_sha256"] = state_digest(target["learner"][name])
    for name in ("replay", "protected_success_replay", "counters", "n_step_accumulator"):
        proof[f"source_{name}_sha256"] = state_digest(source[name])
        proof[f"migrated_{name}_sha256"] = state_digest(target[name])
    return proof


def validate_qrsac_actor_control_bundle(bundle: DistributedMigrationBundle) -> None:
    _preparation_file_pin()
    if bundle.kind != ACTOR_CONTROL_BRANCH_KIND or set(bundle.provenance) != _PROVENANCE_FIELDS:
        raise DistributedMigrationError("actor-control kind/provenance schema mismatch")
    provenance = bundle.provenance
    if (
        provenance["parent_checkpoint_sha256"] != SOURCE_BUNDLE_SHA256
        or type(provenance["parent_checkpoint_schema_version"]) is not int
        or provenance["parent_checkpoint_schema_version"] != 1
        or provenance["parent_kind"] != "migration_bundle"
        or provenance["source_device"] != "cuda:0"
        or provenance["target_device"] != "cuda:0"
        or provenance["rng_derivation"] != RNG_DERIVATION
        or provenance["bitwise_equivalent_to_synchronous_stream"] is not False
        or provenance["equivalence_note"] != EQUIVALENCE_NOTE
        or provenance["target_config_sha256"] != TARGET_CONFIG_SHA256
    ):
        raise DistributedMigrationError("actor-control provenance pins changed")
    for key in ("parent_checkpoint_path", "target_config_path"):
        if not isinstance(provenance[key], str) or not provenance[key]:
            raise DistributedMigrationError("actor-control source/config path missing")
    _target_identity(bundle.source_continuation_identity, bundle.distributed_continuation_identity)
    source = _source_projection(bundle)
    preparation = _verified_preparation(bundle)
    if (
        source["continuation_identity"] != bundle.source_continuation_identity
        or _normalized_continuation_config(source["config"])
        != bundle.source_continuation_identity["config"]
        or state_digest(source["learner"]["policy_guard"]) != SOURCE_POLICY_GUARD_SHA256
    ):
        raise DistributedMigrationError("actor-control exact source identity/guard mismatch")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_BUNDLE_SHA256,
        source["learner"]["torch_random_state"],
    )
    if provenance["parent_torch_rng_sha256"] != parent_rng_sha:
        raise DistributedMigrationError("actor-control source RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    identity = bundle.distributed_continuation_identity
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target config")
    if (
        state_digest(snapshot) != TARGET_CONFIG_SNAPSHOT_SHA256
        or _normalized_continuation_config(snapshot) != identity["config"]
        or snapshot.get("experiment", {}).get("name") != TARGET_EXPERIMENT
        or snapshot.get("experiment", {}).get("mode") != "continue"
    ):
        raise DistributedMigrationError("actor-control target config snapshot mismatch")
    expected = _bootstrap(source, preparation, identity, learner_rng, snapshot)
    if state_digest(bundle.migrated_checkpoint) != state_digest(expected):
        raise DistributedMigrationError("actor-control state exceeds approved composition")
    if state_digest(provenance["branch"]) != state_digest(
        _branch_record(source, preparation, identity)
    ):
        raise DistributedMigrationError("actor-control attribution/transform proof changed")
    if bundle.integrity != _integrity(source, bundle.migrated_checkpoint):
        raise DistributedMigrationError("actor-control integrity proof changed")
    _finite(bundle.migrated_checkpoint)


def create_qrsac_actor_control_migration(
    *,
    source_config_path: str | Path,
    source_bundle_path: str | Path,
    preparation_path: str | Path,
    target_config: ProjectConfig,
    expected_preparation_sha256: str,
    trust_exact_source_bundle: bool = False,
) -> DistributedMigrationBundle:
    if not trust_exact_source_bundle:
        raise DistributedMigrationError(
            "actor-control requires trust in the exact pinned parent pickle"
        )
    preparation_pin = _preparation_file_pin()
    if _sha256(expected_preparation_sha256, "expected preparation") != preparation_pin:
        raise DistributedMigrationError(
            "actor-control preparation file pin differs from compiled pin"
        )
    source_config, source_path, prep_path = (
        Path(source_config_path),
        Path(source_bundle_path),
        Path(preparation_path),
    )
    pins = (
        (source_config, SOURCE_CONFIG_SHA256),
        (source_path, SOURCE_BUNDLE_SHA256),
        (prep_path, preparation_pin),
        (target_config.source_path, TARGET_CONFIG_SHA256),
    )
    if len({path.resolve() for path, _ in pins}) != len(pins):
        raise DistributedMigrationError("actor-control immutable input paths must be distinct")
    torch = _torch()
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    try:
        for path, expected in pins:
            if _file_sha256(path) != expected:
                raise DistributedMigrationError(
                    "actor-control immutable input SHA mismatch before decode"
                )
        parent = load_migration_bundle(
            source_path,
            expected_parent_sha256=ORIGINAL_SUBSTRATE_SHA256,
            expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
        )
        validate_qrsac_critic_calibrated_bundle(parent)
        source = parent.migrated_checkpoint
        envelope = {
            key: value
            for key, value in parent.to_state_dict().items()
            if key != "migrated_checkpoint"
        }
        if (
            state_digest(source) != SOURCE_PAYLOAD_SHA256
            or state_digest(envelope) != SOURCE_ENVELOPE_SHA256
        ):
            raise DistributedMigrationError("actor-control immutable exact8f317 source mismatch")
        preparation = load_control_preparation(prep_path, expected_sha256=preparation_pin)
        identity = _continuation_identity(target_config, observation_dim=106)
        _target_identity(source["continuation_identity"], identity)
        if (
            target_config.experiment.name != TARGET_EXPERIMENT
            or target_config.experiment.mode != "continue"
        ):
            raise DistributedMigrationError("actor-control target name/mode changed")
        parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
            SOURCE_BUNDLE_SHA256,
            source["learner"]["torch_random_state"],
        )
        migrated = _bootstrap(
            source,
            preparation,
            identity,
            learner_rng,
            config_summary(target_config),
        )
        bundle = DistributedMigrationBundle(
            kind=ACTOR_CONTROL_BRANCH_KIND,
            provenance={
                "parent_checkpoint_path": str(source_path.resolve()),
                "parent_checkpoint_sha256": SOURCE_BUNDLE_SHA256,
                "parent_checkpoint_schema_version": 1,
                "parent_kind": "migration_bundle",
                "source_device": "cuda:0",
                "target_device": "cuda:0",
                "rng_derivation": RNG_DERIVATION,
                "parent_torch_rng_sha256": parent_rng_sha,
                "target_config_path": str(target_config.source_path.resolve()),
                "target_config_sha256": TARGET_CONFIG_SHA256,
                "bitwise_equivalent_to_synchronous_stream": False,
                "equivalence_note": EQUIVALENCE_NOTE,
                "branch": _branch_record(source, preparation, identity),
                "source_bundle_envelope": copy.deepcopy(envelope),
                "source_replaced_state": {
                    "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
                    "learner": {
                        key: copy.deepcopy(source["learner"][key]) for key in _LEARNER_REPLACED
                    },
                },
                "verified_control_preparation": copy.deepcopy(preparation),
            },
            source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
            distributed_continuation_identity=identity,
            migrated_checkpoint=migrated,
            integrity=_integrity(source, migrated),
            learner_gpu_rng=learner_rng,
            collector_action_rng=collector_rng,
        )
        validate_qrsac_actor_control_bundle(bundle)
        for path, expected in pins:
            if _file_sha256(path) != expected:
                raise DistributedMigrationError(
                    "actor-control immutable input changed during composition"
                )
        return bundle
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)


# Additive FULL397b start composition. The old migration factory above remains
# pinned to its distinct critic-calibrated source and fresh-lineage recipe.
REFERENCE_CONTROL_PREPARATION_SHA256 = (
    "44b609f78e9bb45dfaaf6cc03985f54e9384ae260d964f920c9074a3be4b1aff"
)
REFERENCE_CONTROL_PREPARATION_PAYLOAD_SHA256 = (
    "431279fecbeaae71310ed5a71b0e3f7b5dfe949e83613e178fcb4d71b64b8e92"
)
REFERENCE_CONTROL_LINEAGE_KIND = "tmrl_qrsac_reference_control_preparation_lineage_v1"
_REFERENCE_START_KEY = secrets.token_bytes(32)


def _reference_lineage() -> dict[str, Any]:
    from tmrl_speedrun import actor_control_preparation as preparation
    from tmrl_speedrun import offline_reference_refresh_pilot as reference

    return {
        "schema_version": 1,
        "kind": REFERENCE_CONTROL_LINEAGE_KIND,
        "case": "reference_retained_own_replay_control",
        "source_checkpoint_sha256": reference.SOURCE_CHECKPOINT_SHA256,
        "source_payload_sha256": reference.SOURCE_PAYLOAD_SHA256,
        "preparation_sha256": REFERENCE_CONTROL_PREPARATION_SHA256,
        "preparation_payload_sha256": REFERENCE_CONTROL_PREPARATION_PAYLOAD_SHA256,
        "control_capsule_sha256": preparation.EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256,
        "source_actor_sha256": reference.SOURCE_ACTOR_SHA256,
        "source_actor_optimizer_sha256": reference.SOURCE_ADAM_SHA256,
        "initial_actor_sha256": preparation.EXPECTED_REFERENCE_CONTROL_ACTOR_SHA256,
        "initial_actor_optimizer_sha256":
            preparation.EXPECTED_REFERENCE_CONTROL_ACTOR_OPTIMIZER_SHA256,
        "reference_actor_sha256": reference.SOURCE_REFERENCE_SHA256,
        "identity_sha256": reference.IDENTITY_SHA256,
        "bundle_sha256": reference.BUNDLE_SHA256,
        "original_parent_checkpoint_sha256": reference.PARENT_SHA256,
        "run_id": reference.RUN_ID,
        "lineage_id": reference.LINEAGE_ID,
        "source_environment_steps": 1280477,
        "source_training_updates": 1280445,
        "original_guard_anchor": 1250445,
        "original_guard_unfreeze": 1255445,
        "offline_updates": {
            "attempted": 50, "accepted": 50, "rolled_back": 0,
            "normal_updates_advanced": 0, "critic_updates": 0,
            "target_updates": 0, "alpha_updates": 0, "production_rng_advanced": False,
        },
        "offline_parameter_change": {
            "scope": "offline_actor_preparation_only",
            "from_actor_sha256": reference.SOURCE_ACTOR_SHA256,
            "to_actor_sha256": preparation.EXPECTED_REFERENCE_CONTROL_ACTOR_SHA256,
            "normal_updates_advanced": 0,
        },
        "online_parameter_change_scope": "current_service_initial_actor",
        "production_rng_preserved": True,
        "source_final_relabelled": False,
        "capsule_resume_authorized": False,
    }


def validate_reference_control_lineage(
    value: Any, *, identity_sha256: str, bundle_sha256: str,
    parent_checkpoint_sha256: str, run_id: str, lineage_id: str,
) -> dict[str, Any]:
    """Validate optional metadata without decoding/reapplying any preparation.

    All historical records without this field retain their original schema and
    hashes. A following genuine final carries this exact origin record, not fifty
    additional updates each time it resumes.
    """
    expected = _reference_lineage()
    if type(value) is not dict or state_digest(value) != state_digest(expected):
        raise DistributedMigrationError("reference-control lineage metadata changed")
    for key, actual in (
        ("identity_sha256", identity_sha256), ("bundle_sha256", bundle_sha256),
        ("original_parent_checkpoint_sha256", parent_checkpoint_sha256),
        ("run_id", run_id), ("lineage_id", lineage_id),
    ):
        if type(actual) is not str or actual != expected[key]:
            raise DistributedMigrationError("reference-control lineage context differs: " + key)
    return copy.deepcopy(expected)


@dataclass(frozen=True, slots=True)
class VerifiedReferenceControlFullStart:
    """Owned/sealed two-section transform of a strictly loaded original FULL397b.

    It is neither a checkpoint nor a production final. Only the factory below
    can provide its process-local seal; callers receive defensive tensor copies.
    """

    source_checkpoint_sha256: str
    source_core_state_sha256: str
    initial_core_state_sha256: str
    initial_actor_sha256: str
    initial_actor_optimizer_sha256: str
    _actor: dict[str, Any] = field(repr=False, compare=False)
    _actor_optimizer: dict[str, Any] = field(repr=False, compare=False)
    _validation_mac: bytes = field(repr=False, compare=False)

    def _body(self) -> dict[str, Any]:
        return {
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "source_core_state_sha256": self.source_core_state_sha256,
            "initial_core_state_sha256": self.initial_core_state_sha256,
            "initial_actor_sha256": self.initial_actor_sha256,
            "initial_actor_optimizer_sha256": self.initial_actor_optimizer_sha256,
            "actor": state_digest(self._actor),
            "actor_optimizer": state_digest(self._actor_optimizer),
        }

    def __post_init__(self) -> None:
        expected = hmac.new(
            _REFERENCE_START_KEY, state_digest(self._body()).encode("ascii"), hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(self._validation_mac, expected):
            raise DistributedMigrationError("reference-control full start is unsealed or changed")
        metadata = _reference_lineage()
        for actual, wanted in (
            (self.source_checkpoint_sha256, metadata["source_checkpoint_sha256"]),
            (self.initial_actor_sha256, metadata["initial_actor_sha256"]),
            (self.initial_actor_optimizer_sha256, metadata["initial_actor_optimizer_sha256"]),
            (state_digest(self._actor), self.initial_actor_sha256),
            (state_digest(self._actor_optimizer), self.initial_actor_optimizer_sha256),
        ):
            if actual != wanted:
                raise DistributedMigrationError("reference-control full start pin differs")
        _sha256(self.source_core_state_sha256, "original source core")
        _sha256(self.initial_core_state_sha256, "prepared initial core")

    def actor_state(self) -> dict[str, Any]:
        self.__post_init__()
        return copy.deepcopy(self._actor)

    def actor_optimizer_state(self) -> dict[str, Any]:
        self.__post_init__()
        return copy.deepcopy(self._actor_optimizer)

    def lineage_provenance(self) -> dict[str, Any]:
        self.__post_init__()
        return _reference_lineage()


def validate_reference_control_full_start(
    start: VerifiedReferenceControlFullStart, source: DistributedResumeState,
) -> None:
    from tmrl_speedrun.distributed_learner import DistributedResumeState

    if (
        type(start) is not VerifiedReferenceControlFullStart
        or type(source) is not DistributedResumeState
    ):
        raise DistributedMigrationError("exact verified reference-control start/source required")
    start.__post_init__()
    if (source.source_sha256 != start.source_checkpoint_sha256
            or source.core_state_sha256 != start.source_core_state_sha256):
        raise DistributedMigrationError("reference-control start belongs to another FULL source")
    if "offline_actor_preparation" in source.payload["lineage"]:
        raise DistributedMigrationError("reference-control preparation cannot be applied twice")
    if state_digest(source.payload) != _reference_lineage()["source_payload_sha256"]:
        raise DistributedMigrationError("reference-control original FULL payload changed")


def compose_reference_control_full_start(
    source: DistributedResumeState, *, preparation_path: Path,
    expected_preparation_sha256: str,
) -> VerifiedReferenceControlFullStart:
    """Compose a trainable initial core; never mutate/relabel the source final.

    No files, learner, controller, RNG draws or migration are created. The caller
    must still restore the original FULL state and prove exact equality BEFORE
    installing these two sections, before its first actor publication.
    """
    from tmrl_speedrun.actor_control_preparation import load_reference_control_preparation
    from tmrl_speedrun.distributed_learner import DistributedResumeState, _core_state_digest
    from tmrl_speedrun.qrsac_reference_penalty_migration import _validate_source

    if type(source) is not DistributedResumeState:
        raise DistributedMigrationError("strict original DistributedResumeState required")
    _validate_source(source.payload)
    if expected_preparation_sha256 != REFERENCE_CONTROL_PREPARATION_SHA256:
        raise DistributedMigrationError("reference-control preparation physical pin differs")
    if "offline_actor_preparation" in source.payload["lineage"]:
        raise DistributedMigrationError("reference-control preparation cannot be applied twice")
    metadata = _reference_lineage()
    if (source.source_sha256 != metadata["source_checkpoint_sha256"]
            or source.environment_steps != metadata["source_environment_steps"]
            or source.training_updates != metadata["source_training_updates"]):
        raise DistributedMigrationError("reference-control requires original FULL397b boundary")
    prepared = load_reference_control_preparation(
        preparation_path, expected_sha256=expected_preparation_sha256,
    )
    if state_digest(prepared) != REFERENCE_CONTROL_PREPARATION_PAYLOAD_SHA256:
        raise DistributedMigrationError("reference-control preparation whole payload differs")
    original = source.payload
    actual_source_core = _core_state_digest(
        original["learner"], original["replay"],
        original["distributed_runtime"]["learner_gpu_generator_state"],
        source.protected_success_state, source.n_step_accumulator_state,
    )
    if actual_source_core != source.core_state_sha256:
        raise DistributedMigrationError("reference-control original core digest differs")
    learner = copy.deepcopy(original["learner"])
    learner["actor"] = copy.deepcopy(prepared["actor"])
    learner["actor_optimizer"] = copy.deepcopy(prepared["actor_optimizer"])
    initial_core = _core_state_digest(
        learner, original["replay"],
        original["distributed_runtime"]["learner_gpu_generator_state"],
        source.protected_success_state, source.n_step_accumulator_state,
    )
    fields: dict[str, Any] = {
        "source_checkpoint_sha256": source.source_sha256,
        "source_core_state_sha256": source.core_state_sha256,
        "initial_core_state_sha256": initial_core,
        "initial_actor_sha256": state_digest(learner["actor"]),
        "initial_actor_optimizer_sha256": state_digest(learner["actor_optimizer"]),
        "_actor": learner["actor"], "_actor_optimizer": learner["actor_optimizer"],
    }
    body = {key: value for key, value in fields.items() if not key.startswith("_")}
    body.update(actor=state_digest(fields["_actor"]),
                actor_optimizer=state_digest(fields["_actor_optimizer"]))
    fields["_validation_mac"] = hmac.new(
        _REFERENCE_START_KEY, state_digest(body).encode("ascii"), hashlib.sha256,
    ).digest()
    result = VerifiedReferenceControlFullStart(**fields)
    validate_reference_control_full_start(result, source)
    return result
