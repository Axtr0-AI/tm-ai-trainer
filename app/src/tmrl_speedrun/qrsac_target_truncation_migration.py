"""Pinned FULL-state QR-SAC branch changing only target drop0 to pooled drop4.

No critic/actor/optimizer/reference/replay/RNG reset and no live authority. Four atoms
are dropped from the pooled twin distribution; this is not inherently a lower target.
The exact original-source and donor custody kernels are shared with the prior branch.
"""

from __future__ import annotations

import copy
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun import qrsac_reference_penalty_migration as _source
from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import (
    TARGET_TRUNCATION_BRANCH_KIND as TARGET_TRUNCATION_BRANCH_KIND,
)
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

SOURCE_ACTOR_SHA256 = _source.SOURCE_ACTOR_SHA256
SOURCE_APPLIED_ACTOR = _source.SOURCE_APPLIED_ACTOR
SOURCE_BUNDLE_RELATIVE = _source.SOURCE_BUNDLE_RELATIVE
SOURCE_BUNDLE_SHA256 = _source.SOURCE_BUNDLE_SHA256
SOURCE_CHECKPOINT_SHA256 = _source.SOURCE_CHECKPOINT_SHA256
SOURCE_COLLECTOR_SAMPLES = _source.SOURCE_COLLECTOR_SAMPLES
SOURCE_COLLECTOR_STATE_BYTES = _source.SOURCE_COLLECTOR_STATE_BYTES
SOURCE_COLLECTOR_STATE_SHA256 = _source.SOURCE_COLLECTOR_STATE_SHA256
SOURCE_CONFIG_RELATIVE = _source.SOURCE_CONFIG_RELATIVE
SOURCE_CONFIG_SHA256 = _source.SOURCE_CONFIG_SHA256
SOURCE_ENVIRONMENT_STEPS = _source.SOURCE_ENVIRONMENT_STEPS
SOURCE_IDENTITY_SHA256 = _source.SOURCE_IDENTITY_SHA256
SOURCE_JOURNAL_RELATIVE = _source.SOURCE_JOURNAL_RELATIVE
SOURCE_JOURNAL_SHA256 = _source.SOURCE_JOURNAL_SHA256
SOURCE_LEARNER_SHA256 = _source.SOURCE_LEARNER_SHA256
SOURCE_LINEAGE_ID = _source.SOURCE_LINEAGE_ID
SOURCE_PARENT_SHA256 = _source.SOURCE_PARENT_SHA256
SOURCE_PAYLOAD_SHA256 = _source.SOURCE_PAYLOAD_SHA256
SOURCE_RECORD_SHA256 = _source.SOURCE_RECORD_SHA256
SOURCE_REQUIRED_ACTOR_REVISION = _source.SOURCE_REQUIRED_ACTOR_REVISION
SOURCE_RUN_ID = _source.SOURCE_RUN_ID
SOURCE_TRAINING_UPDATES = _source.SOURCE_TRAINING_UPDATES
SOURCE_TRANSITION_SHA256 = _source.SOURCE_TRANSITION_SHA256
TARGET_EXPERIMENT = "tmrl-qrsac-target-truncation-v1"
TARGET_CONFIG_NAME = "tmrl-train-qrsac-target-truncation-v1.toml"
TARGET_CONFIG_SHA256 = "460a7e34743f5a03a2f7795274298b1034f48f3ec131c97184aea20b4e43f28e"
TARGET_IDENTITY_SHA256 = "f91d9e36c40e32e40cefb98f6d26bf9f74952edbbca1b53ceaeb37b5d5f9f74a"
_ROOT_REPLACED = _source._ROOT_REPLACED
_integrity = _source._integrity
_collector_rng_state = _source._collector_rng_state
_streams = _source._streams
verify_source_collector_rng = _source.verify_source_collector_rng


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError(f"target-truncation {label} exceeds pinned transform")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise DistributedMigrationError(f"target-truncation {label} must be an object")
    return value


def _validate_source(source: dict[str, Any]) -> None:
    # The shared validator pins the entire exact original FULL source, including its
    # original coefficient0.1/reference/optimizers/guard/replay/advanced GPU RNG.
    _source._validate_source(source)
    _same(source["learner"]["config"]["drop_top_quantiles"], 0, "original target selector")


def _validate_target(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any],
) -> None:
    _validate_identity(identity, "target-truncation target identity")
    _same(identity["sha256"], TARGET_IDENTITY_SHA256, "target identity")
    expected = copy.deepcopy(source["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = TARGET_EXPERIMENT
    expected["checkpoint"]["root"] = "checkpoints/" + TARGET_EXPERIMENT
    expected["metrics"]["root"] = "runs/" + TARGET_EXPERIMENT
    expected["algorithm"]["drop_top_quantiles"] = 4
    _same(snapshot, expected, "selector-only configuration/ownership")
    expected_identity = copy.deepcopy(source["continuation_identity"])
    expected_identity.pop("sha256")
    expected_identity["config"]["algorithm"]["drop_top_quantiles"] = 4
    actual_identity = copy.deepcopy(identity)
    actual_identity.pop("sha256")
    _same(actual_identity, expected_identity, "exact target semantics")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target config identity")


def _branch(source: dict[str, Any], learner_rng: Any, collector_rng: Any) -> dict[str, Any]:
    # Common full-state preservation/custody shape, not a coefficient-only branch.
    branch = _source._branch(source, learner_rng, collector_rng)
    branch.update({
        "kind": TARGET_TRUNCATION_BRANCH_KIND,
        "target_lineage_id": TARGET_EXPERIMENT + "-lineage-v1",
        "target_continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "config_changes": {"algorithm.drop_top_quantiles": {"from": 0, "to": 4}},
    })
    return branch


def _bootstrap(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any],
    branch: dict[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update({
        "kind": "distributed_branch_bootstrap",
        "config": copy.deepcopy(snapshot),
        "continuation_identity": copy.deepcopy(identity),
        "lineage": {"generation": 0, "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "pure_rl": True, "target_truncation_branch": copy.deepcopy(branch)},
        "status": {"stopped_reason": "target_truncation_bootstrap", "interrupted": False},
        "parameter_change": copy.deepcopy(branch),
    })
    target["learner"]["config"]["drop_top_quantiles"] = 4
    return target


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance["source_replaced_state"], "source replacements")
    if set(replaced) != {"root", "algorithm_config"} or (
        set(_mapping(replaced["root"], "original root")) != _ROOT_REPLACED
    ):
        raise DistributedMigrationError("target-truncation source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(replaced["root"]))
    source["learner"]["config"] = copy.deepcopy(replaced["algorithm_config"])
    _validate_source(source)
    return source


def _provenance(
    source: dict[str, Any], snapshot: dict[str, Any], branch: dict[str, Any], parent_path: str,
) -> dict[str, Any]:
    provenance = _source._provenance(source, snapshot, branch, parent_path)
    provenance["target_config_sha256"] = TARGET_CONFIG_SHA256
    provenance["source_replaced_state"] = {
        "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
        "algorithm_config": copy.deepcopy(source["learner"]["config"]),
    }
    return provenance


def validate_qrsac_target_truncation_bundle(bundle: DistributedMigrationBundle) -> None:
    try:
        if (type(bundle) is not DistributedMigrationBundle
                or bundle.kind != TARGET_TRUNCATION_BRANCH_KIND):
            raise DistributedMigrationError("target-truncation bundle kind/type mismatch")
        source = _source_projection(bundle)
        _same(bundle.source_continuation_identity,
              source["continuation_identity"], "source identity")
        snapshot = _mapping(bundle.migrated_checkpoint["config"], "target configuration")
        _validate_target(source, snapshot, bundle.distributed_continuation_identity)
        if PureWindowsPath(snapshot["source_path"]).name != TARGET_CONFIG_NAME:
            raise DistributedMigrationError("target-truncation target config filename changed")
        parent_path = bundle.provenance.get("parent_checkpoint_path")
        if type(parent_path) is not str or not parent_path:
            raise DistributedMigrationError("target-truncation source path missing")
        learner_rng, collector_rng = _streams(
            source, bundle.collector_action_rng.reference_cpu_state,
        )
        _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
        _validate_rng_stream(bundle.collector_action_rng, collector_rng)
        branch = _branch(source, learner_rng, collector_rng)
        _same(bundle.provenance, _provenance(source, snapshot, branch, parent_path), "provenance")
        expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity, branch)
        _same(bundle.migrated_checkpoint, expected, "whole selector-only target")
        _same(bundle.integrity, _integrity(source, expected), "public integrity")
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError("target-truncation bundle cannot be validated") from exc


def create_qrsac_target_truncation_migration(
    source_checkpoint: str | Path, *, expected_source_sha256: str,
    target_config: ProjectConfig, trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Strict original FULL397b admission; returns an in-memory bundle, never publishes."""
    if trust_exact_source_checkpoint is not True or (
        _sha256(expected_source_sha256, "target-truncation source") != SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("target-truncation requires explicit exact FULL397b trust")
    root = Path(__file__).resolve().parents[2]
    source_path = Path(source_checkpoint).expanduser().resolve()
    config_path = target_config.source_path.resolve()
    if config_path.name != TARGET_CONFIG_NAME:
        raise DistributedMigrationError("target-truncation target config filename changed")
    pins = {
        source_path: SOURCE_CHECKPOINT_SHA256, config_path: TARGET_CONFIG_SHA256,
        root / SOURCE_CONFIG_RELATIVE: SOURCE_CONFIG_SHA256,
        root / SOURCE_BUNDLE_RELATIVE: SOURCE_BUNDLE_SHA256,
        root / SOURCE_JOURNAL_RELATIVE: SOURCE_JOURNAL_SHA256,
    }

    def verify_pins() -> None:
        for path, expected in pins.items():
            if _file_sha256(path) != expected:
                raise DistributedMigrationError(
                    f"target-truncation physical pin changed: {path.name}",
                )

    verify_pins()  # Before any trusted pickle, including the original bundle.
    original_config = load_config(root / SOURCE_CONFIG_RELATIVE)
    original_bundle = load_migration_bundle(
        root / SOURCE_BUNDLE_RELATIVE, expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
    )
    resumed = load_distributed_resume_checkpoint(
        source_path, expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        config=original_config, bundle=original_bundle, bundle_path=root / SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
        run_id=SOURCE_RUN_ID, lineage_id=SOURCE_LINEAGE_ID,
    )
    source = _mapping(resumed.payload, "original FULL payload")
    _validate_source(source)
    snapshot = config_summary(target_config)
    identity = _continuation_identity(target_config, observation_dim=106)
    _validate_target(source, snapshot, identity)
    collector_state = _collector_rng_state(root / SOURCE_JOURNAL_RELATIVE, original_bundle)
    learner_rng, collector_rng = _streams(source, collector_state)
    branch = _branch(source, learner_rng, collector_rng)
    migrated = _bootstrap(source, snapshot, identity, branch)
    bundle = DistributedMigrationBundle(
        kind=TARGET_TRUNCATION_BRANCH_KIND,
        provenance=_provenance(source, snapshot, branch, str(source_path)),
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity, migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated), learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_target_truncation_bundle(bundle)
    verify_pins()
    return bundle
