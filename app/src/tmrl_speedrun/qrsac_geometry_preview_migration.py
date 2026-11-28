"""Pinned paired geometry-preview branches; old rows are provenance, never new replay.

The complete reconstructed source digest is compiled, not supplied by a bundle.
Public integrity hashes therefore cannot authorize resealed source or target edits.
This module does not publish files, construct controllers, or admit production runs.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, cast

import numpy as np

from tmrl_speedrun.config import (
    AlgorithmConfig,
    ObservationConfig,
    PolicyGuardConfig,
    ProjectConfig,
    config_summary,
    normalized_algorithm_config,
)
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
from tmrl_speedrun.geometry_preview import GeometryPreviewArm, GeometryPreviewSpec
from tmrl_speedrun.geometry_preview_models import (
    STATE_EXPANSION_KIND,
    expand_geometry_preview_learner_state,
    inverse_geometry_preview_learner_state,
    model_layout,
    verify_geometry_preview_state_expansion,
)
from tmrl_speedrun.nstep import NStepAccumulator
from tmrl_speedrun.observation import ObservationBuilder
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

GEOMETRY_PREVIEW_BRANCH_KIND = "pure_rl_qrsac_geometry_preview_v1"
SOURCE_CHECKPOINT_SHA256 = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
SOURCE_PAYLOAD_SHA256 = "37b3086c39d827fbcaf3305372bbb131e45f19b82d40ff489c9a600e78328af9"
SOURCE_LEARNER_SHA256 = "bd2511b76742ea4cc44abe59190d674006f92415f8669b05e41059a15a02570f"
SOURCE_ACTOR_SHA256 = "88d4301952f65cdafefea3b28167ef42c1de86e4770bc7ff5bd4b3a7d2e4ed90"
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_ENVIRONMENT_STEPS = 1_280_477
SOURCE_TRAINING_UPDATES = 1_280_445
SOURCE_TRANSITION_SHA256 = "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4"
TARGET_SEED = 20261010
ZERO_CHAIN_SHA256 = "0" * 64
TARGETS = {
    "zero_control_v1": {
        "arm": "zero_control",
        "experiment": "tmrl-qrsac-geometry-preview-zero-control-v1",
        "config_name": "tmrl-train-qrsac-geometry-preview-zero-control-v1.toml",
        "config_sha256": "b0ec5ae347c7d46445f0f9c000ed5bbea0ee6535f2048d6c5b81cabaf3fcf163",
        "identity_sha256": "16b260b65665787b273b3b64008b6e940150ecbd27297b011b39ab0952a39d73",
    },
    "geometry_treatment_v1": {
        "arm": "geometry_treatment",
        "experiment": "tmrl-qrsac-geometry-preview-geometry-treatment-v1",
        "config_name": "tmrl-train-qrsac-geometry-preview-geometry-treatment-v1.toml",
        "config_sha256": "3dbbfb4cded7e48009bbb3a3bba42ea428d75ba9f915183ff0d7e6645a067bef",
        "identity_sha256": "de7469999ee13363e60de002a3c8699c48d597ec8116257cec154fd64bc49ac8",
    },
}
_ROOT_REPLACED = frozenset(
    {
        "kind",
        "config",
        "continuation_identity",
        "lineage",
        "status",
        "parameter_change",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "distributed_runtime",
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


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise DistributedMigrationError(f"geometry-preview {label} must be an object")
    return value


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError(f"geometry-preview {label} exceeds the pinned transform")


def _target(snapshot: dict[str, Any]) -> dict[str, str]:
    selector = snapshot.get("observation", {}).get("geometry_preview")
    if type(selector) is not str or selector not in TARGETS:
        raise DistributedMigrationError("geometry-preview requires an explicit approved arm")
    return TARGETS[selector]


def _settings(snapshot: dict[str, Any]) -> tuple[AlgorithmConfig, PolicyGuardConfig]:
    try:
        return (
            AlgorithmConfig(**normalized_algorithm_config(snapshot["algorithm"])),
            PolicyGuardConfig(**snapshot["policy_guard"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DistributedMigrationError(
            "geometry-preview algorithm/guard metadata invalid"
        ) from exc


def _spec(snapshot: dict[str, Any]) -> GeometryPreviewSpec:
    observation = copy.deepcopy(snapshot["observation"])
    observation["lookahead_m"] = tuple(observation["lookahead_m"])
    observation["geometry_preview"] = "disabled"
    # Names depend on config, not map points. No synthetic row is inserted into any replay.
    centerline = Centerline(np.asarray([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]), np.zeros(2, np.int64))
    names = ObservationBuilder(ObservationConfig(**observation), centerline).spec.names
    arm = _target(snapshot)["arm"]
    return GeometryPreviewSpec(names, (120.0, 180.0), cast(GeometryPreviewArm, arm))


def _validate_source(source: dict[str, Any]) -> None:
    if state_digest(source) != SOURCE_PAYLOAD_SHA256:
        raise DistributedMigrationError(
            "geometry-preview reconstructed whole audited source changed"
        )
    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_final"
        or source.get("effective_device") != "cuda:0"
    ):
        raise DistributedMigrationError("geometry-preview source must be the clean FULL checkpoint")
    _validate_identity(source["continuation_identity"], "geometry-preview source identity")
    if source["continuation_identity"]["sha256"] != SOURCE_IDENTITY_SHA256:
        raise DistributedMigrationError("geometry-preview source identity is not audited")
    _same(
        _normalized_continuation_config(source["config"]),
        source["continuation_identity"]["config"],
        "source configuration identity",
    )
    learner = source["learner"]
    if state_digest(learner) != SOURCE_LEARNER_SHA256 or (
        state_digest(learner["actor"]) != SOURCE_ACTOR_SHA256
    ):
        raise DistributedMigrationError("geometry-preview source learner/actor differs from audit")
    expected = {
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
    }
    for name, value in expected.items():
        _same(source["counters"][name], value, f"source {name}")
    _same(
        source["distributed_runtime"]["transition_sha256"],
        SOURCE_TRANSITION_SHA256,
        "source transition chain",
    )
    _same(
        source["status"],
        {"stopped_reason": "max_environment_steps", "interrupted": False},
        "source clean-stop status",
    )
    if source["n_step_accumulator"]["pending"]:
        raise DistributedMigrationError("geometry-preview source contains an unflushed n-step tail")


def _validate_target(
    source: dict[str, Any],
    snapshot: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, str]:
    target = _target(snapshot)
    _validate_identity(identity, "geometry-preview target identity")
    if identity["sha256"] != target["identity_sha256"]:
        raise DistributedMigrationError("geometry-preview target identity is not the pinned arm")
    expected_identity = copy.deepcopy(source["continuation_identity"])
    expected_identity.pop("sha256")
    expected_identity["observation_dim"] = 112
    expected_identity["config"]["observation"]["geometry_preview"] = snapshot["observation"][
        "geometry_preview"
    ]
    observed_identity = copy.deepcopy(identity)
    observed_identity.pop("sha256")
    _same(observed_identity, expected_identity, "target identity/configuration")
    expected_snapshot = copy.deepcopy(source["config"])
    expected_snapshot["source_path"] = snapshot["source_path"]
    expected_snapshot["observation"]["geometry_preview"] = snapshot["observation"][
        "geometry_preview"
    ]
    expected_snapshot["experiment"]["name"] = target["experiment"]
    expected_snapshot["checkpoint"]["root"] = "checkpoints/" + target["experiment"]
    expected_snapshot["metrics"]["root"] = "runs/" + target["experiment"]
    _same(snapshot, expected_snapshot, "target snapshot/output ownership")
    if snapshot["experiment"]["seed"] != TARGET_SEED:
        raise DistributedMigrationError("geometry-preview paired sampler seed changed")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target snapshot identity")
    return target


def _fresh_replay(source: dict[str, Any], capacity: int, *, main: bool) -> dict[str, Any]:
    old = source["replay"]
    replay = ReplayBuffer(
        capacity,
        112,
        action_dim=3,
        storage_dtype=old["storage_dtype"],
        seed=TARGET_SEED,
        component_names=tuple(old["component_names"]),
    )
    replay.total_inserted = SOURCE_ENVIRONMENT_STEPS if main else 0
    return replay.state_dict(include_data=True)


def _branch(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any]
) -> dict[str, Any]:
    target = _target(snapshot)
    return {
        "schema_version": 1,
        "kind": GEOMETRY_PREVIEW_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "arm": target["arm"],
        "target_lineage_id": target["experiment"] + "-lineage-v1",
        "source_kind": "distributed_final",
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "initial_transition_chain_sha256": ZERO_CHAIN_SHA256,
        "source_continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
        "target_continuation_identity_sha256": identity["sha256"],
        "model_layout": model_layout(),
        "observation_layout": _spec(snapshot).identity(),
        "source_learner_inverse_exact": True,
        "actor_freeze_restarted": False,
        "additional_adaptation_freeze_updates": 0,
        "original_guard_anchor": source["learner"]["policy_guard"]["anchor_start_updates"],
        "original_guard_unfreeze": source["learner"]["policy_guard"]["unfreeze_update"],
        "process_rng": "exact_source",
        "dedicated_rng": RNG_DERIVATION,
        "old_replay_rows": "source_provenance_only_never_runtime_data",
        "fresh_main_replay": True,
        "fresh_protected_replay": True,
        "fresh_nstep": True,
        "protected_retention_policy": "legacy_fifo_success_v1",
        "protected_samples_per_batch": 4,
        "inherited_episode_counters_are_not_new_finishes": True,
    }


def _bootstrap(
    source: dict[str, Any],
    snapshot: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    algorithm, guard = _settings(source["config"])
    spec = _spec(snapshot)
    expanded = expand_geometry_preview_learner_state(
        source["learner"],
        preview_spec=spec,
        expected_config=algorithm,
        expected_guard=guard,
    )
    verify_geometry_preview_state_expansion(
        source["learner"],
        expanded,
        preview_spec=spec,
        expected_config=algorithm,
        expected_guard=guard,
    )
    target = copy.deepcopy(source)
    branch = _branch(source, snapshot, identity)
    protected = source["protected_success_replay"]
    target.update(
        {
            "kind": "distributed_branch_bootstrap",
            "config": copy.deepcopy(snapshot),
            "continuation_identity": copy.deepcopy(identity),
            "learner": expanded["learner_state"],
            "replay": _fresh_replay(source, source["replay"]["capacity"], main=True),
            "protected_success_replay": {
                "schema_version": 1,
                "kind": "protected_success_replay",
                "capacity": protected["capacity"],
                "samples_per_batch": 4,
                "successful_episodes_archived": 0,
                "successful_transitions_archived": 0,
                "retained_episode_lengths": [],
                "replay": _fresh_replay(source, protected["capacity"], main=False),
            },
            "n_step_accumulator": NStepAccumulator(
                n_step=algorithm.n_step,
                gamma=algorithm.gamma,
                observation_dim=112,
                action_dim=3,
                component_names=tuple(source["replay"]["component_names"]),
            ).state_dict(),
            "lineage": {
                "generation": 0,
                "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "pure_rl": True,
                "geometry_preview_branch": copy.deepcopy(branch),
            },
            "status": {"stopped_reason": "geometry_preview_bootstrap", "interrupted": False},
            "distributed_runtime": {
                "schema_version": 1,
                "kind": "geometry_preview_fresh_runtime_v1",
                "initial_chain_sha256": ZERO_CHAIN_SHA256,
                "source_distributed_streams_reused": False,
            },
            "parameter_change": {
                "schema_version": 1,
                "kind": GEOMETRY_PREVIEW_BRANCH_KIND,
                "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                "model_expansion_kind": STATE_EXPANSION_KIND,
                "model_layout": model_layout(),
                "observation_layout": spec.layout_identity(),
                "actor_critics_targets_optimizers_temperature": (
                    "lossless_initial_zero_column_expansion"
                ),
                "process_rng": "exact_source",
                "replay": "fresh112_no_historical_padding",
            },
        }
    )
    return target


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replaced) != {"root"}:
        raise DistributedMigrationError("geometry-preview source replacement sections changed")
    root = _mapping(replaced["root"], "source replaced root")
    if set(root) != _ROOT_REPLACED:
        raise DistributedMigrationError("geometry-preview source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    algorithm, guard = _settings(root["config"])
    metadata = source["parameter_change"]
    expanded = {
        "schema_version": 1,
        "kind": metadata["model_expansion_kind"],
        "model_layout": metadata["model_layout"],
        "observation_layout": metadata["observation_layout"],
        "learner_state": source["learner"],
    }
    source["learner"] = inverse_geometry_preview_learner_state(
        expanded,
        preview_spec=_spec(source["config"]),
        expected_config=algorithm,
        expected_guard=guard,
    )
    source.update(copy.deepcopy(root))
    _validate_source(source)
    return source


def _integrity(source: dict[str, Any], migrated: dict[str, Any]) -> dict[str, str]:
    return {
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "source_learner_sha256": state_digest(source["learner"]),
        "migrated_payload_sha256": state_digest(migrated),
        "migrated_learner_sha256": state_digest(migrated["learner"]),
        "migrated_replay_sha256": state_digest(migrated["replay"]),
        "migrated_protected_replay_sha256": state_digest(migrated["protected_success_replay"]),
        "migrated_nstep_sha256": state_digest(migrated["n_step_accumulator"]),
    }


def _validate_bundle(bundle: DistributedMigrationBundle) -> None:
    if (
        type(bundle) is not DistributedMigrationBundle
        or bundle.kind != GEOMETRY_PREVIEW_BRANCH_KIND
    ):
        raise DistributedMigrationError("geometry-preview migration kind/type mismatch")
    provenance = bundle.provenance
    if set(provenance) != _PROVENANCE_FIELDS:
        raise DistributedMigrationError("geometry-preview provenance schema mismatch")
    source = _source_projection(bundle)
    _same(bundle.source_continuation_identity, source["continuation_identity"], "source identity")
    snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target config")
    target = _validate_target(source, snapshot, bundle.distributed_continuation_identity)
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256,
        source["learner"]["torch_random_state"],
    )
    _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
    _validate_rng_stream(bundle.collector_action_rng, collector_rng)
    expected_provenance = {
        "parent_checkpoint_path": provenance["parent_checkpoint_path"],
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "parent_checkpoint_schema_version": 2,
        "source_device": "cuda:0",
        "target_device": "cuda:0",
        "rng_derivation": RNG_DERIVATION,
        "parent_torch_rng_sha256": parent_rng_sha,
        "target_config_path": provenance["target_config_path"],
        "target_config_sha256": target["config_sha256"],
        "bitwise_equivalent_to_synchronous_stream": False,
        "equivalence_note": EQUIVALENCE_NOTE,
        "branch": _branch(source, snapshot, bundle.distributed_continuation_identity),
        "source_replaced_state": provenance["source_replaced_state"],
    }
    for name in ("parent_checkpoint_path", "target_config_path"):
        if type(provenance[name]) is not str or not provenance[name]:
            raise DistributedMigrationError("geometry-preview artifact path missing")
    if (
        provenance["target_config_path"].replace("\\", "/").rsplit("/", 1)[-1]
        != (target["config_name"])
    ):
        raise DistributedMigrationError("geometry-preview target config filename changed")
    _same(provenance["target_config_path"], snapshot["source_path"], "target config origin")
    _same(provenance, expected_provenance, "provenance")
    expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity)
    _same(bundle.migrated_checkpoint, expected, "entire migrated payload")
    _same(bundle.integrity, _integrity(source, expected), "public integrity record")


def validate_qrsac_geometry_preview_bundle(bundle: DistributedMigrationBundle) -> None:
    try:
        _validate_bundle(bundle)
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError("geometry-preview bundle cannot be validated") from exc


def create_qrsac_geometry_preview_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    if trust_exact_source_checkpoint is not True:
        raise DistributedMigrationError("geometry-preview requires trust in exact checkpoint397b")
    if _sha256(expected_source_sha256, "geometry-preview source") != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("geometry-preview source is not pinned FULL checkpoint397b")
    source_path = Path(source_checkpoint).expanduser().resolve()
    snapshot = config_summary(target_config)
    target = _target(snapshot)
    config_path = target_config.source_path.resolve()
    if config_path.name != target["config_name"] or (
        _file_sha256(config_path) != target["config_sha256"]
    ):
        raise DistributedMigrationError("geometry-preview target TOML pin mismatch")
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("geometry-preview source file pin mismatch before pickle")
    source = _mapping(_torch().load(source_path, map_location="cpu", weights_only=False), "source")
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256:
        raise DistributedMigrationError("geometry-preview source changed while loading")
    _validate_source(source)
    identity = _continuation_identity(target_config, observation_dim=112)
    _validate_target(source, snapshot, identity)
    parent_rng_sha, learner_rng, collector_rng = _derive_rng_split(
        SOURCE_CHECKPOINT_SHA256,
        source["learner"]["torch_random_state"],
    )
    migrated = _bootstrap(source, snapshot, identity)
    bundle = DistributedMigrationBundle(
        kind=GEOMETRY_PREVIEW_BRANCH_KIND,
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_DERIVATION,
            "parent_torch_rng_sha256": parent_rng_sha,
            "target_config_path": str(config_path),
            "target_config_sha256": target["config_sha256"],
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": _branch(source, snapshot, identity),
            "source_replaced_state": {
                "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
            },
        },
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity,
        migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated),
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_geometry_preview_bundle(bundle)
    if _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256 or (
        _file_sha256(config_path) != target["config_sha256"]
    ):
        raise DistributedMigrationError("geometry-preview source/config changed during migration")
    return bundle
