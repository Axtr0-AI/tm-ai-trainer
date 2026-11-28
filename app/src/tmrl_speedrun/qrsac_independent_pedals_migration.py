"""Explicit, authenticated three-physical-mode to independent-pedals migration.

The fixed source is audited own-gameplay checkpoint3444. Its entire payload digest
is compiled into this validator, so recomputing public bundle hashes cannot reseal
tampering. Historical actions/history remain unchanged and must already be binary
and non-overlapping; no historical joint action is relabeled as neutral.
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
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

INDEPENDENT_PEDALS_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_independent_pedals_v1"
TARGET_EXPERIMENT = "tmrl-qrsac-speed-vnext-independent-pedals-v1"
TARGET_LINEAGE_ID = TARGET_EXPERIMENT + "-lineage-v1"
TARGET_SEED = 20261010
TARGET_CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
TARGET_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CHECKPOINT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
SOURCE_CONTINUATION_IDENTITY_SHA256 = (
    "78776523c4b7994a9ea799d203298a30d7ebdff498fe60ddd621a0f1ada6ced3"
)
SOURCE_ENVIRONMENT_STEPS = 1_250_477
SOURCE_TRAINING_UPDATES = 1_250_445
SOURCE_TRANSITION_SHA256 = "1b44bf73cb6cbba309cc62943b2d56fea132c3c8a0cd115810939c6db39642c5"
SOURCE_PAYLOAD_SHA256 = "0cc4f4a88d2bda3f76adce71b9a15d708984924e7ce5150d200a77ba1bbeea6e"
SOURCE_COMPONENT_DIGESTS = {
    "actor": "d6c1b5de832f59daada819eee4d431cfd483281976dd239667b634e49e5d3e85",
    "critic": "9395cb5701576bf2161ab68bc23a4bfea7e8e1f48c02b5145b5f54af49039b4b",
    "target_critic": "1fd0a5d558575d31115fcaac586bbad3306deb7835cd90c4ffd2ec696da55082",
    "critic_optimizer": "95c3538df4a5bedbde09a5f78e82119291d27a1f03a9674d1b1e43cb9a560389",
    "replay": "e74e4ef288e68cc6bf9b05c07e4b28811b8d2d1ff6542c12338ddb1f375c92f1",
    "protected_success_replay": "d578142243be40a6aca3e82c6ed3fca036610954275447ab4d996302e4fdd3c6",
    "n_step_accumulator": "9a59c7e5f0a501b9ce29b5664b07e6c58a5f7a01387ca4c2d0ac39f04b21be51",
}
INITIAL_ALPHA = 0.0001
INITIAL_JOINT_PROBABILITY = 0.05
TARGET_ACTOR_LR = 0.00001
TARGET_MAX_ACTOR_STEP_KL = 0.001
TARGET_GUARD = {
    "kind": "reference_kl_v1",
    "actor_freeze_updates": 5000,
    "actor_update_interval": 4,
    "kl_coefficient": 0.1,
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
        "actor",
        "critic",
        "target_critic",
        "actor_optimizer",
        "critic_optimizer",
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
_CRITIC_PARAMETER_REGISTRATION = tuple(
    f"q{critic}.{layer}.{field}"
    for critic in (1, 2)
    for layer in (0, 2, 4)
    for field in ("weight", "bias")
)


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DistributedMigrationError(f"independent-pedals {context} must be an object")
    return value


def _target_identity(source: dict[str, Any], target: dict[str, Any]) -> None:
    _validate_identity(source, "independent-pedals source identity")
    _validate_identity(target, "independent-pedals target identity")
    if source["sha256"] != SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise DistributedMigrationError("independent-pedals source identity is not audited")
    if target["sha256"] != TARGET_IDENTITY_SHA256:
        raise DistributedMigrationError(
            "independent-pedals target identity differs from experiment"
        )
    expected = copy.deepcopy(source)
    expected.pop("sha256")
    expected["config"]["experiment"]["seed"] = TARGET_SEED
    expected["config"]["action"]["controller_pedal_semantics"] = "independent_pedals_v2"
    algorithm = expected["config"]["algorithm"]
    algorithm.update(
        {
            "actor_lr": TARGET_ACTOR_LR,
            "pedal_modes": 4,
            "hybrid_mode_distribution": "joint_residual_v1",
            "actor_log_probability_semantics": "stable_pretanh_v2",
            "max_actor_step_kl": TARGET_MAX_ACTOR_STEP_KL,
        }
    )
    expected["config"]["policy_guard"] = copy.deepcopy(TARGET_GUARD)
    observed = copy.deepcopy(target)
    observed.pop("sha256")
    if observed != expected:
        raise DistributedMigrationError("independent-pedals target changes unapproved settings")


def _binary_nonoverlap(values: np.ndarray, context: str) -> None:
    if (
        not np.isfinite(values).all()
        or not np.isin(values, (0.0, 1.0)).all()
        or np.any(values[:, 0] + values[:, 1] > 1)
    ):
        raise DistributedMigrationError(f"incompatible historical independent-pedals {context}")


def _compatibility_proof(source: dict[str, Any]) -> dict[str, Any]:
    """Validate the fixed source; preserve raw legacy protected replay as raw one-step."""
    protected = _mapping(source.get("protected_success_replay"), "protected replay")
    if protected.get("schema_version") != 1 or protected.get("samples_per_batch") != 4:
        raise DistributedMigrationError("independent-pedals protected replay schema/rate changed")
    states = {"main": source["replay"], "protected": protected["replay"]}
    counts: dict[str, int] = {}
    for name, state in states.items():
        buffer = ReplayBuffer(state["capacity"], 106, storage_dtype="float32", seed=TARGET_SEED)
        buffer.load_state_dict(copy.deepcopy(state))
        data = state["data"]
        size = state["size"]
        counts[name] = size
        actions = np.asarray(data["actions"])
        if actions.shape != (size, 3) or not np.isfinite(actions).all():
            raise DistributedMigrationError(
                "independent-pedals historical action shape/finite failure"
            )
        _binary_nonoverlap(actions[:, 1:3], f"{name} requested actions")
        for field in ("observations", "next_observations"):
            observations = np.asarray(data[field])
            if observations.shape != (size, 106) or not np.isfinite(observations).all():
                raise DistributedMigrationError(
                    "independent-pedals observation shape/finite failure"
                )
            for gas, brake in ((16, 17), (51, 52), (69, 70), (104, 105)):
                _binary_nonoverlap(observations[:, [gas, brake]], f"{name} {field} history")
        if name == "protected" and not np.all(np.asarray(data["n_steps"]) == 1):
            raise DistributedMigrationError("legacy protected replay must remain raw one-step")
    if counts != {"main": 10000, "protected": 7555}:
        raise DistributedMigrationError("independent-pedals fixed source replay counts changed")
    accumulator = NStepAccumulator(
        n_step=5,
        gamma=0.999,
        observation_dim=106,
        action_dim=3,
        component_names=tuple(source["n_step_accumulator"]["component_names"]),
    )
    accumulator.load_state_dict(source["n_step_accumulator"])
    if source["n_step_accumulator"]["pending"]:
        raise DistributedMigrationError(
            "independent-pedals cannot inherit an unfinished n-step tail"
        )
    return {
        "kind": "binary_nonoverlap_requested_action_and_observed_history_v1",
        "main_rows": counts["main"],
        "protected_rows": counts["protected"],
        "observation_dim": 106,
        "history_length": 2,
        "checked_observation_pedal_pairs": [[16, 17], [51, 52], [69, 70], [104, 105]],
        "historical_actions_rewritten": False,
        "historical_hashes_reinterpreted": False,
        "main_n_step": 5,
        "protected_schema_version": 1,
        "protected_n_step": 1,
        "protected_samples_per_batch": 4,
        "batch_size": 32,
        "pending_n_step_rows": 0,
    }


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replaced) != {"root", "learner"}:
        raise DistributedMigrationError("independent-pedals source replacement sections changed")
    root = _mapping(replaced["root"], "source root replacements")
    learner = _mapping(replaced["learner"], "source learner replacements")
    if set(root) != _ROOT_REPLACED or set(learner) != _LEARNER_REPLACED:
        raise DistributedMigrationError("independent-pedals source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(root))
    source["learner"].update(copy.deepcopy(learner))
    if state_digest(source) != SOURCE_PAYLOAD_SHA256:
        raise DistributedMigrationError("independent-pedals reconstructed audited source mismatch")
    return source


def _expanded_actor(state: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    if set(result) != {
        "trunk.0.weight",
        "trunk.0.bias",
        "trunk.2.weight",
        "trunk.2.bias",
        "steering_head.weight",
        "steering_head.bias",
        "pedal_logits.weight",
        "pedal_logits.bias",
    } or tuple(result["pedal_logits.weight"].shape) != (4, 64):
        raise DistributedMigrationError("independent-pedals source actor architecture changed")
    torch = _torch()
    result["joint_head.weight"] = torch.zeros((1, 64), dtype=result["pedal_logits.weight"].dtype)
    result["joint_head.bias"] = torch.tensor(
        [math.log(INITIAL_JOINT_PROBABILITY / (1 - INITIAL_JOINT_PROBABILITY))],
        dtype=result["pedal_logits.bias"].dtype,
    )
    return result


def _expanded_critic(state: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    for key in ("q1.0.weight", "q2.0.weight"):
        value = result[key]
        if tuple(value.shape) != (64, 110):
            raise DistributedMigrationError("independent-pedals critic input architecture changed")
        # [106 observations, steering, coast, gas, brake] -> append joint. UNKNOWN joint
        # Q initially equals coast Q, not evidence of drift/finish competence.
        result[key] = _torch().cat((value, value[:, 107:108].clone()), dim=1)
    return result


def _fresh_optimizer(state: dict[str, Any], *, lr: float, parameters: int) -> dict[str, Any]:
    result = copy.deepcopy(state)
    if set(result) != {"state", "param_groups"} or len(result["param_groups"]) != 1:
        raise DistributedMigrationError("independent-pedals optimizer schema changed")
    result["state"] = {}
    result["param_groups"][0]["lr"] = lr
    result["param_groups"][0]["params"] = list(range(parameters))
    return result


def _critic_optimizer(state: dict[str, Any], critic: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(state)
    if (
        set(result) != {"state", "param_groups"}
        or len(result["param_groups"]) != 1
        or result["param_groups"][0]["params"] != list(range(len(critic)))
        or set(critic) != set(_CRITIC_PARAMETER_REGISTRATION)
    ):
        raise DistributedMigrationError(
            "independent-pedals critic optimizer parameter mapping changed"
        )
    # Mapping iteration order is not authenticated by state_digest; use the proven
    # nn.Module parameter registration, never attacker-controlled dictionary order.
    registered_ids = dict(
        zip(
            _CRITIC_PARAMETER_REGISTRATION,
            result["param_groups"][0]["params"],
            strict=True,
        )
    )
    for name in ("q1.0.weight", "q2.0.weight"):
        parameter_id = registered_ids[name]
        if parameter_id not in result["state"]:
            raise DistributedMigrationError("expanded critic parameter has no audited Adam state")
        result["state"].pop(parameter_id)
    return result


def _expected_learner(source: dict[str, Any], identity: dict[str, Any], rng: Any) -> dict[str, Any]:
    learner = copy.deepcopy(_mapping(source["learner"], "source learner"))
    actor = _expanded_actor(learner["actor"])
    critic = _expanded_critic(learner["critic"])
    target = _expanded_critic(learner["target_critic"])
    algorithm = identity["config"]["algorithm"]
    learner.update(
        {
            "config": normalized_algorithm_config(copy.deepcopy(algorithm)),
            "seed": TARGET_SEED,
            "actor": actor,
            "critic": critic,
            "target_critic": target,
            "actor_optimizer": _fresh_optimizer(
                learner["actor_optimizer"], lr=TARGET_ACTOR_LR, parameters=len(actor)
            ),
            "critic_optimizer": _critic_optimizer(
                learner["critic_optimizer"], source["learner"]["critic"]
            ),
            "alpha_optimizer": _fresh_optimizer(
                learner["alpha_optimizer"], lr=float(algorithm["entropy_lr"]), parameters=1
            ),
            "log_alpha": _torch().tensor(math.log(INITIAL_ALPHA), dtype=_torch().float32),
            "policy_guard": {
                "schema_version": 1,
                "config": copy.deepcopy(TARGET_GUARD),
                "reference_actor": copy.deepcopy(actor),
                "anchor_start_updates": SOURCE_TRAINING_UPDATES,
                "unfreeze_update": SOURCE_TRAINING_UPDATES + 5000,
                "last_kl": 0.0,
            },
            "torch_random_state": rng.reference_cpu_state.detach().cpu().clone(),
            "numpy_random_state": np.random.RandomState(rng.seed & 0xFFFFFFFF).get_state(),
            "python_random_state": random.Random(rng.seed).getstate(),
        }
    )
    return learner


def _branch_record(source: dict[str, Any], identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": INDEPENDENT_PEDALS_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "target_lineage_id": TARGET_LINEAGE_ID,
        "source_kind": "distributed_final",
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_CONTINUATION_IDENTITY_SHA256,
        "target_continuation_identity_sha256": identity["sha256"],
        "compatibility": _compatibility_proof(source),
        "actor_migration": {
            "base_tensors": "exact_source",
            "new_head": "joint_head",
            "new_weight": "zeros",
            "new_bias": "logit_0.05",
            "joint_probability": INITIAL_JOINT_PROBABILITY,
            "old_conditional_distribution_preserved": True,
            "unconditional_old_mass_scale": 0.95,
        },
        "critic_migration": {
            "expanded_keys": ["q1.0.weight", "q2.0.weight"],
            "source_shape": [64, 110],
            "target_shape": [64, 111],
            "original_columns_preserved": True,
            "joint_column_from": 107,
            "joint_prior": "unknown_coast_like_not_learned_competence",
            "cold_adam_parameter_ids": [0, 6],
            "other_adam_state_preserved": True,
        },
        "temperature_reset": {
            "alpha": INITIAL_ALPHA,
            "source_alpha": float(source["learner"]["log_alpha"].exp().item()),
        },
        "target_entropy_change": {
            "setting": "auto",
            "from": -1 + 0.98 * math.log(3),
            "to": -1 + 0.98 * math.log(4),
            "intentional_new_four_mode_objective": True,
        },
        "actor_freeze": {
            "anchor_start_updates": SOURCE_TRAINING_UPDATES,
            "unfreeze_update": SOURCE_TRAINING_UPDATES + 5000,
        },
        "guard_diagnostics_scope": {
            "kind": "fresh_new_lineage_guard_v1",
            "source_diagnostics_sha256": state_digest(
                source["distributed_runtime"]["policy_guard_diagnostics"],
            ),
            "historical_diagnostics_preserved_as_source_provenance": True,
            "historical_guard_caps_reinterpreted": False,
            "runtime_diagnostics_reset_for_new_lineage": True,
            "initial_actor_updates_applied": 0,
            "initial_actor_update_rollbacks": 0,
            "initial_accepted_step_kl_count": 0,
            "initial_attempted_step_kl_count": 0,
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "new_step_kl_cap": TARGET_MAX_ACTOR_STEP_KL,
        },
        "state_preservation": {
            "replay": True,
            "protected_replay": True,
            "n_step": True,
            "counters": True,
            "achievements": True,
            "normalization": True,
            "environment_boundary": True,
            "replay_rng": True,
            "distributed_rng_streams": False,
            "lineage": False,
            "actor_optimizer": False,
            "alpha_optimizer": False,
        },
    }


def _bootstrap(
    source: dict[str, Any], identity: dict[str, Any], rng: Any, snapshot: dict[str, Any]
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": snapshot,
            "continuation_identity": copy.deepcopy(identity),
            "learner": _expected_learner(source, identity, rng),
            "lineage": {
                "generation": 0,
                "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "pure_rl": True,
                "independent_pedals_branch": {
                    "kind": INDEPENDENT_PEDALS_BRANCH_KIND,
                    "target_lineage_id": TARGET_LINEAGE_ID,
                    "source_transition_sha256": SOURCE_TRANSITION_SHA256,
                    "target_continuation_identity_sha256": identity["sha256"],
                },
            },
            "status": {"stopped_reason": "independent_pedals_bootstrap", "interrupted": False},
            "parameter_change": {
                "schema_version": 1,
                "kind": INDEPENDENT_PEDALS_BRANCH_KIND,
                "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "actor": "base_exact_plus_joint_residual_head_v1",
                "critics": "exact_old_modes_plus_unknown_coast_like_joint_prior",
                "replay": "exact_compatibility_audited_source",
                "temperature": INITIAL_ALPHA,
            },
        }
    )
    return target


def _integrity(source: dict[str, Any], migrated: dict[str, Any]) -> dict[str, str]:
    return {
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "migrated_payload_sha256": state_digest(migrated),
        "source_actor_sha256": state_digest(source["learner"]["actor"]),
        "migrated_actor_sha256": state_digest(migrated["learner"]["actor"]),
        "source_replay_sha256": state_digest(source["replay"]),
        "migrated_replay_sha256": state_digest(migrated["replay"]),
    }


def validate_qrsac_independent_pedals_bundle(bundle: DistributedMigrationBundle) -> None:
    if (
        bundle.kind != INDEPENDENT_PEDALS_BRANCH_KIND
        or set(bundle.provenance) != _PROVENANCE_FIELDS
    ):
        raise DistributedMigrationError("independent-pedals migration kind/provenance mismatch")
    provenance = bundle.provenance
    if (
        provenance["parent_checkpoint_sha256"] != SOURCE_CHECKPOINT_SHA256
        or provenance["parent_checkpoint_schema_version"] != 2
        or provenance["source_device"] != "cuda:0"
        or provenance["target_device"] != "cuda:0"
        or provenance["rng_derivation"] != RNG_DERIVATION
        or provenance["bitwise_equivalent_to_synchronous_stream"] is not False
        or provenance["equivalence_note"] != EQUIVALENCE_NOTE
        or provenance["target_config_sha256"] != TARGET_CONFIG_SHA256
    ):
        raise DistributedMigrationError("independent-pedals provenance pins changed")
    for name in ("parent_checkpoint_path", "target_config_path"):
        if not isinstance(provenance[name], str) or not provenance[name]:
            raise DistributedMigrationError("independent-pedals artifact path missing")
    _target_identity(bundle.source_continuation_identity, bundle.distributed_continuation_identity)
    source = _source_projection(bundle)
    if (
        source["continuation_identity"] != bundle.source_continuation_identity
        or _normalized_continuation_config(source["config"])
        != bundle.source_continuation_identity["config"]
    ):
        raise DistributedMigrationError("independent-pedals source config identity mismatch")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256,
        source["learner"]["torch_random_state"],
    )
    if provenance["parent_torch_rng_sha256"] != parent_rng_sha:
        raise DistributedMigrationError("independent-pedals parent RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    identity = bundle.distributed_continuation_identity
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target config")
    if (
        _normalized_continuation_config(snapshot) != identity["config"]
        or snapshot.get("experiment", {}).get("name") != TARGET_EXPERIMENT
        or snapshot.get("experiment", {}).get("mode") != "continue"
    ):
        raise DistributedMigrationError("independent-pedals target config snapshot mismatch")
    expected = _bootstrap(source, identity, learner_rng, snapshot)
    if state_digest(bundle.migrated_checkpoint) != state_digest(expected):
        raise DistributedMigrationError(
            "independent-pedals migrated state exceeds approved transform"
        )
    if provenance["branch"] != _branch_record(source, identity):
        raise DistributedMigrationError(
            "independent-pedals branch compatibility/transform proof changed"
        )
    if bundle.integrity != _integrity(source, bundle.migrated_checkpoint):
        raise DistributedMigrationError("independent-pedals integrity proof changed")


def create_qrsac_independent_pedals_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    if not trust_exact_source_checkpoint:
        raise DistributedMigrationError(
            "independent-pedals requires trust in the exact pinned source"
        )
    if _sha256(expected_source_sha256, "independent-pedals source") != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("independent-pedals source is not audited checkpoint3444")
    source_path = Path(source_checkpoint).expanduser().resolve()
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("independent-pedals source file SHA-256 mismatch")
    source = _torch().load(source_path, map_location="cpu", weights_only=False)
    if not isinstance(source, dict) or state_digest(source) != SOURCE_PAYLOAD_SHA256:
        raise DistributedMigrationError("independent-pedals source differs from audited payload")
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("independent-pedals source changed while loading")
    identity = _continuation_identity(target_config, observation_dim=106)
    _target_identity(source["continuation_identity"], identity)
    snapshot = config_summary(target_config)
    if (
        target_config.experiment.name != TARGET_EXPERIMENT
        or target_config.experiment.mode != "continue"
        or _file_sha256(target_config.source_path) != TARGET_CONFIG_SHA256
    ):
        raise DistributedMigrationError("independent-pedals target TOML/name/mode changed")
    _compatibility_proof(source)
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256,
        source["learner"]["torch_random_state"],
    )
    migrated = _bootstrap(source, identity, learner_rng, snapshot)
    bundle = DistributedMigrationBundle(
        kind=INDEPENDENT_PEDALS_BRANCH_KIND,
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "target_config_path": str(target_config.source_path.resolve()),
            "target_config_sha256": TARGET_CONFIG_SHA256,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": _branch_record(source, identity),
            "source_replaced_state": {
                "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
                "learner": {
                    key: copy.deepcopy(source["learner"][key]) for key in _LEARNER_REPLACED
                },
            },
        },
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity,
        migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated),
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_independent_pedals_bundle(bundle)
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("independent-pedals source changed during migration")
    return bundle
