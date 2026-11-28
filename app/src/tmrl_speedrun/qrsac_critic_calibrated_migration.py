"""Pinned, separately attributed critic-calibrated own-gameplay lineage.

The quarantined diagnostic is not made resumable. A new production-shaped bundle
admits only its exact audited critic sections, the exact5442 policy, and the exact03
experience substrate. Compiled payload digests prevent public-hash re-sealing.
"""

from __future__ import annotations

import copy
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
    _validate_identity,
    _validate_rng_stream,
    state_digest,
)
from tmrl_speedrun.offline_critic_calibration import (
    IDENTITY_SHA256,
    POLICY_SECTIONS,
    POLICY_SHA256,
    SUBSTRATE_SHA256,
    _finite,
    load_saved_diagnostic,
    load_verified_sources,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

CRITIC_CALIBRATED_BRANCH_KIND = "pure_rl_qrsac_speed_vnext_critic_calibrated_v1"
TARGET_EXPERIMENT = "tmrl-qrsac-speed-vnext-critic-calibrated-v1"
TARGET_LINEAGE_ID = TARGET_EXPERIMENT + "-lineage-v1"
TARGET_SEED = 20261011
TARGET_CONFIG_SHA256 = "33f3a36dc34a0489531c388961848b28035b6d7d5a19f12363cbf762c7ae32da"
TARGET_IDENTITY_SHA256 = "48bb72e4f6050fc85b1ac97ebe338cd215a8794b5e4e0af3bb2cc20595f2a1f9"
TARGET_CONFIG_SNAPSHOT_SHA256 = "aa5473be768e2dd8343dc43271db2202daab28ae7ebc90a317c49b2eb168c821"
SOURCE_CHECKPOINT_SHA256 = SUBSTRATE_SHA256
POLICY_CHECKPOINT_SHA256 = POLICY_SHA256
SOURCE_CONTINUATION_IDENTITY_SHA256 = IDENTITY_SHA256
SOURCE_ENVIRONMENT_STEPS = 1_265_477
SOURCE_TRAINING_UPDATES = 1_265_445
SOURCE_TRANSITION_SHA256 = "9685492dcd6484d3dfb1645804e6d1414bee595d5b5ff3947ef65b17a3a029d1"
SOURCE_PAYLOAD_SHA256 = "ff3157c793387f82e1d0e0494911063b69abe3796c15d400bae997f5d193bb20"
POLICY_PAYLOAD_SHA256 = "aaa35405b14ccdacc5dd90064ad95163adcddbea40f08df7e625d29d872d5fcf"
POLICY_STATE_SHA256 = "b2bebc7d229a5d89e17204b2413640894dbefaab76a44b5d85411a210e2594fe"
DIAGNOSTIC_SHA256 = "da92c4d5d7553fb2bc3fdffda1ff81d06b1b5997e1ab9ce9999bb651c30dcbd7"
DIAGNOSTIC_PAYLOAD_SHA256 = "65e76c3f92c6c60dba23f60d5a959772108ca25aad7a418a0382a01c2dec5040"
OFFLINE_UPDATES = 20_000
TARGET_ACTOR_LR = 0.00001
TARGET_MAX_ACTOR_STEP_KL = 0.001
TARGET_GUARD = {
    "kind": "reference_kl_v1", "actor_freeze_updates": 0, "actor_update_interval": 4,
    "kl_coefficient": 0.1, "max_reference_kl": 10.0, "freeze_alpha_with_actor": True,
}
CRITIC_SECTIONS = ("critic", "target_critic", "critic_optimizer")
_ROOT_REPLACED = frozenset(
    {"kind", "config", "continuation_identity", "lineage", "status", "parameter_change"}
)
_LEARNER_REPLACED = frozenset(
    {"config", "seed", *POLICY_SECTIONS, *CRITIC_SECTIONS,
     "numpy_random_state", "python_random_state", "torch_random_state"}
)
_PROVENANCE_FIELDS = frozenset(
    {"parent_checkpoint_path", "parent_checkpoint_sha256", "parent_checkpoint_schema_version",
     "source_device", "target_device", "rng_derivation", "parent_torch_rng_sha256",
     "target_config_path", "target_config_sha256", "bitwise_equivalent_to_synchronous_stream",
     "equivalence_note", "branch", "source_replaced_state", "audited_policy_state",
     "verified_diagnostic"}
)


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DistributedMigrationError(f"critic-calibrated {label} must be an object")
    return value


def _target_identity(source: dict[str, Any], target: dict[str, Any]) -> None:
    _validate_identity(source, "critic-calibrated source identity")
    _validate_identity(target, "critic-calibrated target identity")
    if (source["sha256"] != SOURCE_CONTINUATION_IDENTITY_SHA256
            or target["sha256"] != TARGET_IDENTITY_SHA256):
        raise DistributedMigrationError("critic-calibrated continuation identity pin mismatch")
    expected = copy.deepcopy(source)
    expected.pop("sha256")
    expected["config"]["experiment"]["seed"] = TARGET_SEED
    expected["config"]["policy_guard"] = copy.deepcopy(TARGET_GUARD)
    observed = copy.deepcopy(target)
    observed.pop("sha256")
    if observed != expected:
        raise DistributedMigrationError("critic-calibrated target changes unapproved settings")


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replaced) != {"root", "learner"}:
        raise DistributedMigrationError("critic-calibrated source replacement sections changed")
    root = _mapping(replaced["root"], "source root replacements")
    learner = _mapping(replaced["learner"], "source learner replacements")
    if set(root) != _ROOT_REPLACED or set(learner) != _LEARNER_REPLACED:
        raise DistributedMigrationError("critic-calibrated source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(root))
    source["learner"].update(copy.deepcopy(learner))
    if state_digest(source) != SOURCE_PAYLOAD_SHA256:
        raise DistributedMigrationError("critic-calibrated reconstructed source03 mismatch")
    return source


def _audited_components(
    bundle: DistributedMigrationBundle,
) -> tuple[dict[str, Any], dict[str, Any]]:
    policy = _mapping(bundle.provenance.get("audited_policy_state"), "audited policy")
    diagnostic = _mapping(bundle.provenance.get("verified_diagnostic"), "verified diagnostic")
    if set(policy) != set(POLICY_SECTIONS) or state_digest(policy) != POLICY_STATE_SHA256:
        raise DistributedMigrationError("critic-calibrated baseline5442 policy mismatch")
    if state_digest(diagnostic) != DIAGNOSTIC_PAYLOAD_SHA256:
        raise DistributedMigrationError("critic-calibrated audited diagnostic payload mismatch")
    if (diagnostic.get("diagnostic_only") is not True
            or diagnostic.get("resume_eligible") is not False
            or diagnostic.get("promotable") is not False or "learner" in diagnostic
            or diagnostic["offline_update_ledger"]["updates"] != OFFLINE_UPDATES):
        raise DistributedMigrationError("critic-calibrated diagnostic quarantine/ledger changed")
    _finite(policy)
    _finite(diagnostic)
    return policy, diagnostic


def _expected_learner(
    source: dict[str, Any], policy: dict[str, Any], diagnostic: dict[str, Any],
    identity: dict[str, Any], rng: Any,
) -> dict[str, Any]:
    learner: dict[str, Any] = copy.deepcopy(source["learner"])
    for key in POLICY_SECTIONS:
        learner[key] = copy.deepcopy(policy[key])
    for key in CRITIC_SECTIONS:
        learner[key] = copy.deepcopy(diagnostic["diagnostic_learner"][key])
    learner["config"] = normalized_algorithm_config(copy.deepcopy(identity["config"]["algorithm"]))
    learner["seed"] = TARGET_SEED
    guard = learner["policy_guard"]
    guard["config"] = copy.deepcopy(TARGET_GUARD)
    guard["anchor_start_updates"] = SOURCE_TRAINING_UPDATES
    guard["unfreeze_update"] = SOURCE_TRAINING_UPDATES
    learner["torch_random_state"] = rng.reference_cpu_state.detach().cpu().clone()
    learner["numpy_random_state"] = np.random.RandomState(rng.seed & 0xFFFFFFFF).get_state()
    learner["python_random_state"] = random.Random(rng.seed).getstate()
    return learner


def _branch_record(
    source: dict[str, Any], policy: dict[str, Any], diagnostic: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1, "kind": CRITIC_CALIBRATED_BRANCH_KIND,
        "pure_rl": True, "manual_or_demonstration_data": False,
        "target_lineage_id": TARGET_LINEAGE_ID, "source_kind": "distributed_final",
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_CONTINUATION_IDENTITY_SHA256,
        "target_continuation_identity_sha256": identity["sha256"],
        "policy_checkpoint_sha256": POLICY_CHECKPOINT_SHA256,
        "policy_payload_sha256": POLICY_PAYLOAD_SHA256,
        "policy_state_sha256": POLICY_STATE_SHA256,
        "diagnostic_sha256": DIAGNOSTIC_SHA256,
        "diagnostic_payload_sha256": DIAGNOSTIC_PAYLOAD_SHA256,
        "policy_sections": list(POLICY_SECTIONS), "critic_sections": list(CRITIC_SECTIONS),
        "offline_critic_calibration": {
            "updates": OFFLINE_UPDATES,
            "ledger": copy.deepcopy(diagnostic["offline_update_ledger"]),
            "sampling": diagnostic["sampling"], "holdout": copy.deepcopy(diagnostic["holdout"]),
            "production_updates_advanced": 0, "actor_updates": 0, "alpha_updates": 0,
            "diagnostic_remains_non_resumable": True, "driving_improvement_proven": False,
        },
        "actor_freeze": {"anchor_start_updates": SOURCE_TRAINING_UPDATES,
                         "unfreeze_update": SOURCE_TRAINING_UPDATES},
        "guard_transform": {
            "source_guard_sha256": state_digest(policy["policy_guard"]),
            "source_guard_verbatim_provenance": "audited_policy_state.policy_guard",
            "source_guard_boundary": {
                key: copy.deepcopy(value) for key, value in policy["policy_guard"].items()
                if key != "reference_actor"
            },
            "reference_actor_preserved_exactly": True, "last_kl_preserved_exactly": True,
            "target_config": copy.deepcopy(TARGET_GUARD),
            "boundary_reset_reason": "previous_freeze_completed_new_lineage_zero_freeze",
        },
        "guard_diagnostics_scope": {
            "kind": "fresh_new_lineage_guard_v1",
            "source_diagnostics_sha256": state_digest(
                source["distributed_runtime"]["policy_guard_diagnostics"]),
            "historical_diagnostics_preserved_as_source_provenance": True,
            "historical_guard_caps_reinterpreted": False,
            "runtime_diagnostics_reset_for_new_lineage": True,
            "initial_actor_updates_applied": 0, "initial_actor_update_rollbacks": 0,
            "initial_accepted_step_kl_count": 0, "initial_attempted_step_kl_count": 0,
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "new_step_kl_cap": TARGET_MAX_ACTOR_STEP_KL,
        },
        "rng": {
            "production_derivation_parent": SOURCE_CHECKPOINT_SHA256,
            "production_parent_torch_state_sha256": state_digest(
                source["learner"]["torch_random_state"]),
            "fresh_named_learner_and_collector_streams": True,
            "fresh_global_learner_streams": True, "replay_sampler_rng_preserved_exactly": True,
            "diagnostic_rng_used_for_production": False,
            "diagnostic_rng_provenance_sha256": state_digest(diagnostic["calibration_rng"]),
        },
        "state_preservation": {
            "replay": True, "protected_replay": True, "n_step": True, "counters": True,
            "achievements": True, "normalization": True, "environment_boundary": True,
            "actor_optimizer": True, "alpha_optimizer": True,
            "source_temporal_state_restored": False, "lineage": False,
        },
    }


def _bootstrap(
    source: dict[str, Any], policy: dict[str, Any], diagnostic: dict[str, Any],
    identity: dict[str, Any], rng: Any, snapshot: dict[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update({
        "kind": "distributed_branch_bootstrap", "config": snapshot,
        "continuation_identity": copy.deepcopy(identity),
        "learner": _expected_learner(source, policy, diagnostic, identity, rng),
        "lineage": {"generation": 0, "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "pure_rl": True, "critic_calibrated_branch": {
                        "kind": CRITIC_CALIBRATED_BRANCH_KIND,
                        "target_lineage_id": TARGET_LINEAGE_ID,
                        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
                        "target_continuation_identity_sha256": identity["sha256"]}},
        "status": {"stopped_reason": "critic_calibrated_bootstrap", "interrupted": False},
        "parameter_change": {"schema_version": 1, "kind": CRITIC_CALIBRATED_BRANCH_KIND,
                             "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                             "policy_checkpoint_sha256": POLICY_CHECKPOINT_SHA256,
                             "diagnostic_sha256": DIAGNOSTIC_SHA256,
                             "offline_updates": OFFLINE_UPDATES,
                             "normal_updates_advanced": 0},
    })
    return target


def _integrity(source: dict[str, Any], target: dict[str, Any]) -> dict[str, str]:
    return {
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "policy_state_sha256": POLICY_STATE_SHA256,
        "diagnostic_payload_sha256": DIAGNOSTIC_PAYLOAD_SHA256,
        "migrated_payload_sha256": state_digest(target),
        "migrated_learner_sha256": state_digest(target["learner"]),
        "source_replay_sha256": state_digest(source["replay"]),
        "migrated_replay_sha256": state_digest(target["replay"]),
        "migrated_actor_sha256": state_digest(target["learner"]["actor"]),
        "migrated_critic_sha256": state_digest(target["learner"]["critic"]),
        "migrated_target_critic_sha256": state_digest(target["learner"]["target_critic"]),
        "migrated_critic_optimizer_sha256": state_digest(target["learner"]["critic_optimizer"]),
    }


def validate_qrsac_critic_calibrated_bundle(bundle: DistributedMigrationBundle) -> None:
    if bundle.kind != CRITIC_CALIBRATED_BRANCH_KIND or set(bundle.provenance) != _PROVENANCE_FIELDS:
        raise DistributedMigrationError("critic-calibrated kind/provenance schema mismatch")
    provenance = bundle.provenance
    if (provenance["parent_checkpoint_sha256"] != SOURCE_CHECKPOINT_SHA256
            or type(provenance["parent_checkpoint_schema_version"]) is not int
            or provenance["parent_checkpoint_schema_version"] != 2
            or provenance["source_device"] != "cuda:0" or provenance["target_device"] != "cuda:0"
            or provenance["rng_derivation"] != RNG_DERIVATION
            or provenance["bitwise_equivalent_to_synchronous_stream"] is not False
            or provenance["equivalence_note"] != EQUIVALENCE_NOTE
            or provenance["target_config_sha256"] != TARGET_CONFIG_SHA256):
        raise DistributedMigrationError("critic-calibrated provenance pins changed")
    for key in ("parent_checkpoint_path", "target_config_path"):
        if not isinstance(provenance[key], str) or not provenance[key]:
            raise DistributedMigrationError("critic-calibrated source/config path missing")
    _target_identity(bundle.source_continuation_identity, bundle.distributed_continuation_identity)
    source = _source_projection(bundle)
    policy, diagnostic = _audited_components(bundle)
    if (source["continuation_identity"] != bundle.source_continuation_identity
            or _normalized_continuation_config(source["config"])
            != bundle.source_continuation_identity["config"]):
        raise DistributedMigrationError("critic-calibrated source config identity mismatch")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256, source["learner"]["torch_random_state"],
    )
    if provenance["parent_torch_rng_sha256"] != parent_rng_sha:
        raise DistributedMigrationError("critic-calibrated source RNG digest mismatch")
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    identity = bundle.distributed_continuation_identity
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target config")
    if (state_digest(snapshot) != TARGET_CONFIG_SNAPSHOT_SHA256
            or _normalized_continuation_config(snapshot) != identity["config"]
            or snapshot.get("experiment", {}).get("name") != TARGET_EXPERIMENT
            or snapshot.get("experiment", {}).get("mode") != "continue"):
        raise DistributedMigrationError("critic-calibrated target config snapshot mismatch")
    expected = _bootstrap(source, policy, diagnostic, identity, learner_rng, snapshot)
    if state_digest(bundle.migrated_checkpoint) != state_digest(expected):
        raise DistributedMigrationError("critic-calibrated state exceeds approved composition")
    if provenance["branch"] != _branch_record(source, policy, diagnostic, identity):
        raise DistributedMigrationError("critic-calibrated attribution/transform proof changed")
    if bundle.integrity != _integrity(source, bundle.migrated_checkpoint):
        raise DistributedMigrationError("critic-calibrated integrity proof changed")
    _finite(bundle.migrated_checkpoint)


def create_qrsac_critic_calibrated_migration(
    *, source_config_path: str | Path, source_bundle_path: str | Path,
    policy_checkpoint: str | Path, source_checkpoint: str | Path,
    diagnostic_path: str | Path, target_config: ProjectConfig,
    trust_exact_source_checkpoints: bool = False,
) -> DistributedMigrationBundle:
    if not trust_exact_source_checkpoints:
        raise DistributedMigrationError(
            "critic-calibrated requires trust in all exact pinned pickles")
    # Preserve exact input-path spelling: the diagnostic intentionally authenticates it.
    sources = load_verified_sources(
        config_path=Path(source_config_path), bundle_path=Path(source_bundle_path),
        policy_path=Path(policy_checkpoint), substrate_path=Path(source_checkpoint),
    )
    diagnostic = load_saved_diagnostic(
        Path(diagnostic_path), expected_sha256=DIAGNOSTIC_SHA256, sources=sources,
    )
    source = sources.substrate
    policy = {key: copy.deepcopy(sources.policy["learner"][key]) for key in POLICY_SECTIONS}
    if (state_digest(source) != SOURCE_PAYLOAD_SHA256
            or state_digest(sources.policy) != POLICY_PAYLOAD_SHA256
            or state_digest(policy) != POLICY_STATE_SHA256
            or state_digest(diagnostic) != DIAGNOSTIC_PAYLOAD_SHA256):
        raise DistributedMigrationError("critic-calibrated exact audited input payload mismatch")
    identity = _continuation_identity(target_config, observation_dim=106)
    _target_identity(source["continuation_identity"], identity)
    if (target_config.experiment.name != TARGET_EXPERIMENT
            or target_config.experiment.mode != "continue"
            or _file_sha256(target_config.source_path) != TARGET_CONFIG_SHA256):
        raise DistributedMigrationError("critic-calibrated target TOML/name/mode changed")
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256, source["learner"]["torch_random_state"],
    )
    migrated = _bootstrap(
        source, policy, diagnostic, identity, learner_rng, config_summary(target_config),
    )
    bundle = DistributedMigrationBundle(
        kind=CRITIC_CALIBRATED_BRANCH_KIND,
        provenance={
            "parent_checkpoint_path": str(Path(source_checkpoint).resolve()),
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "parent_checkpoint_schema_version": 2, "source_device": "cuda:0",
            "target_device": "cuda:0", "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "target_config_path": str(target_config.source_path.resolve()),
            "target_config_sha256": TARGET_CONFIG_SHA256,
            "bitwise_equivalent_to_synchronous_stream": False, "equivalence_note": EQUIVALENCE_NOTE,
            "branch": _branch_record(source, policy, diagnostic, identity),
            "source_replaced_state": {
                "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
                "learner": {
                    key: copy.deepcopy(source["learner"][key]) for key in _LEARNER_REPLACED},
            },
            "audited_policy_state": policy, "verified_diagnostic": diagnostic,
        },
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity, migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated), learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_critic_calibrated_bundle(bundle)
    for path, digest in (*sources.pins, (Path(diagnostic_path), DIAGNOSTIC_SHA256),
                         (target_config.source_path, TARGET_CONFIG_SHA256)):
        if _file_sha256(path) != _sha256(digest, "critic-calibrated immutable input"):
            raise DistributedMigrationError("critic-calibrated input changed during composition")
    return bundle
