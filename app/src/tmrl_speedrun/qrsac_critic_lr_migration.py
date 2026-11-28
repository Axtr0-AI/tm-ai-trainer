"""Pinned FULL397b continuation changing only critic Adam LR, never a fresh reset.

The original source validator and committed RNG custody remain authoritative.
Only ownership metadata, root/learner critic_lr and critic Adam group lr change.
No live, promotion, or indefinite-training authority is granted by this module.
"""

from __future__ import annotations

import copy
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun import qrsac_reference_penalty_migration as source_proof
from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    DistributedMigrationError,
    _file_sha256,
    _sha256,
    _validate_identity,
    _validate_rng_stream,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

BRANCH_KIND = "pure_rl_qrsac_critic_lr_v1"
CASE = "full_state_critic_lr_397b_v1"
SOURCE_CRITIC_LR = 0.0003
TARGET_CRITIC_LR = 0.00003
SOURCE_CHECKPOINT_SHA256 = source_proof.SOURCE_CHECKPOINT_SHA256
SOURCE_PAYLOAD_SHA256 = source_proof.SOURCE_PAYLOAD_SHA256
SOURCE_LEARNER_SHA256 = source_proof.SOURCE_LEARNER_SHA256
SOURCE_ACTOR_SHA256 = source_proof.SOURCE_ACTOR_SHA256
SOURCE_IDENTITY_SHA256 = source_proof.SOURCE_IDENTITY_SHA256
SOURCE_CONFIG_SHA256 = source_proof.SOURCE_CONFIG_SHA256
SOURCE_BUNDLE_SHA256 = source_proof.SOURCE_BUNDLE_SHA256
SOURCE_PARENT_SHA256 = source_proof.SOURCE_PARENT_SHA256
SOURCE_TRANSITION_SHA256 = source_proof.SOURCE_TRANSITION_SHA256
SOURCE_ENVIRONMENT_STEPS = source_proof.SOURCE_ENVIRONMENT_STEPS
SOURCE_TRAINING_UPDATES = source_proof.SOURCE_TRAINING_UPDATES
SOURCE_RUN_ID = source_proof.SOURCE_RUN_ID
SOURCE_LINEAGE_ID = source_proof.SOURCE_LINEAGE_ID
SOURCE_CONFIG_RELATIVE = source_proof.SOURCE_CONFIG_RELATIVE
SOURCE_BUNDLE_RELATIVE = source_proof.SOURCE_BUNDLE_RELATIVE
SOURCE_JOURNAL_RELATIVE = source_proof.SOURCE_JOURNAL_RELATIVE
SOURCE_JOURNAL_SHA256 = source_proof.SOURCE_JOURNAL_SHA256
SOURCE_RECORD_SHA256 = source_proof.SOURCE_RECORD_SHA256
SOURCE_COLLECTOR_STATE_SHA256 = source_proof.SOURCE_COLLECTOR_STATE_SHA256
SOURCE_COLLECTOR_STATE_BYTES = source_proof.SOURCE_COLLECTOR_STATE_BYTES
SOURCE_COLLECTOR_SAMPLES = source_proof.SOURCE_COLLECTOR_SAMPLES
SOURCE_REQUIRED_ACTOR_REVISION = source_proof.SOURCE_REQUIRED_ACTOR_REVISION
SOURCE_APPLIED_ACTOR = source_proof.SOURCE_APPLIED_ACTOR
TARGET = {
    "experiment": "tmrl-qrsac-critic-lr-v1",
    "config_name": "tmrl-train-qrsac-critic-lr-v1.toml",
    "config_sha256": "c8e5b224515d23b89555f25615c7d8bbbe7059f8fbc79c104987f86bf16afa73",
    "identity_sha256": "dc943aa3390aa012a177d1d29ccf8ad2bf0ac2a0a9dc9b97e95366a46c724ea3",
    "lineage_id": "tmrl-qrsac-critic-lr-v1-lineage-v1",
}


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError(f"critic-LR {label} exceeds pinned transform")


def verify_source_collector_rng(*, project_root: str | Path | None = None) -> Any:
    """Delegate the unchanged read-only FULL397b committed-donor proof."""
    return source_proof.verify_source_collector_rng(project_root=project_root)


def _validate_target(
    source: dict[str, Any],
    snapshot: dict[str, Any],
    identity: dict[str, Any],
) -> None:
    _validate_identity(identity, "critic-LR target identity")
    _same(identity["sha256"], TARGET["identity_sha256"], "target identity")
    expected = copy.deepcopy(source["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = TARGET["experiment"]
    expected["checkpoint"]["root"] = "checkpoints/" + TARGET["experiment"]
    expected["metrics"]["root"] = "runs/" + TARGET["experiment"]
    expected["algorithm"]["critic_lr"] = TARGET_CRITIC_LR
    _same(snapshot, expected, "LR-only configuration and ownership")
    expected_identity = copy.deepcopy(source["continuation_identity"])
    expected_identity.pop("sha256")
    expected_identity["config"]["algorithm"]["critic_lr"] = TARGET_CRITIC_LR
    actual_identity = copy.deepcopy(identity)
    actual_identity.pop("sha256")
    _same(actual_identity, expected_identity, "only critic LR semantics")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target config identity")


def _branch(source: dict[str, Any], learner_rng: Any, collector_rng: Any) -> dict[str, Any]:
    branch = source_proof._branch(source, learner_rng, collector_rng)
    branch.update(
        {
            "kind": BRANCH_KIND,
            "case": CASE,
            "target_lineage_id": TARGET["lineage_id"],
            "target_continuation_identity_sha256": TARGET["identity_sha256"],
            "config_changes": {
                "algorithm.critic_lr": {"from": SOURCE_CRITIC_LR, "to": TARGET_CRITIC_LR},
            },
            "critic_optimizer_param_group_lr_change": {
                "from": SOURCE_CRITIC_LR,
                "to": TARGET_CRITIC_LR,
            },
            "critic_optimizer_moments_and_steps_preserved": True,
            "automatic_temperature_control_preserved": True,
        }
    )
    return branch


def _bootstrap(
    source: dict[str, Any],
    snapshot: dict[str, Any],
    identity: dict[str, Any],
    branch: dict[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": copy.deepcopy(snapshot),
            "continuation_identity": copy.deepcopy(identity),
            "lineage": {
                "generation": 0,
                "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "pure_rl": True,
                "critic_lr_branch": copy.deepcopy(branch),
            },
            "status": {"stopped_reason": "critic_lr_bootstrap", "interrupted": False},
            "parameter_change": copy.deepcopy(branch),
        }
    )
    learner = target["learner"]
    _same(learner["config"]["critic_lr"], SOURCE_CRITIC_LR, "original learner LR")
    learner["config"]["critic_lr"] = TARGET_CRITIC_LR
    groups = learner["critic_optimizer"]["param_groups"]
    if type(groups) is not list or not groups:
        raise DistributedMigrationError("critic-LR requires populated Adam groups")
    for group in groups:
        _same(group["lr"], SOURCE_CRITIC_LR, "original critic Adam LR")
        group["lr"] = TARGET_CRITIC_LR
    return target


def _provenance(
    source: dict[str, Any],
    snapshot: dict[str, Any],
    branch: dict[str, Any],
    parent_path: str,
) -> dict[str, Any]:
    result = source_proof._provenance(source, snapshot, branch, parent_path)
    result["target_config_sha256"] = TARGET["config_sha256"]
    result["source_replaced_state"] = {
        "root": {key: copy.deepcopy(source[key]) for key in source_proof._ROOT_REPLACED},
        "learner_config": copy.deepcopy(source["learner"]["config"]),
        "critic_optimizer_param_groups": copy.deepcopy(
            source["learner"]["critic_optimizer"]["param_groups"]
        ),
    }
    return result


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = source_proof._mapping(bundle.provenance["source_replaced_state"], "replacements")
    if set(replaced) != {"root", "learner_config", "critic_optimizer_param_groups"} or (
        set(source_proof._mapping(replaced["root"], "original root")) != source_proof._ROOT_REPLACED
    ):
        raise DistributedMigrationError("critic-LR source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(replaced["root"]))
    source["learner"]["config"] = copy.deepcopy(replaced["learner_config"])
    source["learner"]["critic_optimizer"]["param_groups"] = copy.deepcopy(
        replaced["critic_optimizer_param_groups"]
    )
    source_proof._validate_source(source)
    return source


def validate_qrsac_critic_lr_bundle(bundle: DistributedMigrationBundle) -> None:
    """Reconstruct the pinned source and compare the entire permitted transform."""
    try:
        if type(bundle) is not DistributedMigrationBundle or bundle.kind != BRANCH_KIND:
            raise DistributedMigrationError("critic-LR bundle kind/type mismatch")
        source = _source_projection(bundle)
        _same(
            bundle.source_continuation_identity, source["continuation_identity"], "source identity"
        )
        snapshot = source_proof._mapping(bundle.migrated_checkpoint["config"], "target config")
        _validate_target(source, snapshot, bundle.distributed_continuation_identity)
        if PureWindowsPath(snapshot["source_path"]).name != TARGET["config_name"]:
            raise DistributedMigrationError("critic-LR target config filename changed")
        parent_path = bundle.provenance.get("parent_checkpoint_path")
        if type(parent_path) is not str or not parent_path:
            raise DistributedMigrationError("critic-LR source path missing")
        learner_rng, collector_rng = source_proof._streams(
            source, bundle.collector_action_rng.reference_cpu_state
        )
        _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
        _validate_rng_stream(bundle.collector_action_rng, collector_rng)
        branch = _branch(source, learner_rng, collector_rng)
        _same(bundle.provenance, _provenance(source, snapshot, branch, parent_path), "provenance")
        expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity, branch)
        _same(bundle.migrated_checkpoint, expected, "whole critic-LR-only target")
        _same(bundle.integrity, source_proof._integrity(source, expected), "public integrity")
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError("critic-LR bundle cannot be validated") from exc


def validate_qrsac_critic_lr_initial_state(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    validate_qrsac_critic_lr_bundle(bundle)
    source = _source_projection(bundle)
    learner = bundle.migrated_checkpoint["learner"]
    return {
        "case": CASE,
        "branch_kind": BRANCH_KIND,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_payload_sha256": state_digest(source),
        "source_original_status": copy.deepcopy(source["status"]),
        "source_actor_sha256": state_digest(source["learner"]["actor"]),
        "initial_actor_sha256": state_digest(learner["actor"]),
        "source_critic_lr": SOURCE_CRITIC_LR,
        "target_critic_lr": TARGET_CRITIC_LR,
        "actual_critic_optimizer_group_lrs": [
            group["lr"] for group in learner["critic_optimizer"]["param_groups"]
        ],
        "critic_optimizer_state_sha256": state_digest(learner["critic_optimizer"]["state"]),
        "preserved_alpha_optimizer_sha256": state_digest(learner["alpha_optimizer"]),
        "preserved_log_alpha_sha256": state_digest(learner["log_alpha"]),
        "automatic_temperature_control_preserved": True,
        "original_freeze_anchor": learner["policy_guard"]["anchor_start_updates"],
        "original_unfreeze_update": learner["policy_guard"]["unfreeze_update"],
        "actor_freeze_restarted": False,
        "additional_adaptation_freeze_updates": 0,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
        "preserved_sections_sha256": {
            key: state_digest(source[key])
            for key in (
                "replay",
                "protected_success_replay",
                "n_step_accumulator",
                "counters",
                "achievements",
                "normalization",
                "environment_state",
                "distributed_runtime",
            )
        },
        "learner_gpu_rng_sha256": bundle.learner_gpu_rng.reference_cpu_state_sha256,
        "collector_action_rng_sha256": bundle.collector_action_rng.reference_cpu_state_sha256,
        "live_launch_performed": False,
        "production_admitted": False,
        "promotion_authorized": False,
        "infinite_training_authorized": False,
    }


def create_qrsac_critic_lr_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Strict original FULL397b load and donor proof; no model-file publication."""
    if trust_exact_source_checkpoint is not True or (
        _sha256(expected_source_sha256, "critic-LR source") != SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("critic-LR requires explicit exact FULL397b trust")
    root = Path(__file__).resolve().parents[2]
    source_path = Path(source_checkpoint).expanduser().resolve()
    config_path = target_config.source_path.resolve()
    if config_path.name != TARGET["config_name"]:
        raise DistributedMigrationError("critic-LR target config filename changed")
    pins = {
        source_path: SOURCE_CHECKPOINT_SHA256,
        config_path: TARGET["config_sha256"],
        root / SOURCE_CONFIG_RELATIVE: SOURCE_CONFIG_SHA256,
        root / SOURCE_BUNDLE_RELATIVE: SOURCE_BUNDLE_SHA256,
        root / SOURCE_JOURNAL_RELATIVE: SOURCE_JOURNAL_SHA256,
    }

    def verify_pins() -> None:
        for path, expected in pins.items():
            if _file_sha256(path) != expected:
                raise DistributedMigrationError(f"critic-LR physical pin changed: {path.name}")

    verify_pins()  # Before every trusted source load, including the original bundle.
    original_bundle = load_migration_bundle(
        root / SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
    )
    resumed = load_distributed_resume_checkpoint(
        source_path,
        expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        config=load_config(root / SOURCE_CONFIG_RELATIVE),
        bundle=original_bundle,
        bundle_path=root / SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
        run_id=SOURCE_RUN_ID,
        lineage_id=SOURCE_LINEAGE_ID,
    )
    source = source_proof._mapping(resumed.payload, "original FULL payload")
    source_proof._validate_source(source)
    snapshot = config_summary(target_config)
    identity = _continuation_identity(target_config, observation_dim=106)
    _validate_target(source, snapshot, identity)
    collector_state = source_proof._collector_rng_state(
        root / SOURCE_JOURNAL_RELATIVE, original_bundle
    )
    learner_rng, collector_rng = source_proof._streams(source, collector_state)
    branch = _branch(source, learner_rng, collector_rng)
    migrated = _bootstrap(source, snapshot, identity, branch)
    bundle = DistributedMigrationBundle(
        kind=BRANCH_KIND,
        provenance=_provenance(source, snapshot, branch, str(source_path)),
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity,
        migrated_checkpoint=migrated,
        integrity=source_proof._integrity(source, migrated),
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_critic_lr_bundle(bundle)
    verify_pins()
    return bundle
