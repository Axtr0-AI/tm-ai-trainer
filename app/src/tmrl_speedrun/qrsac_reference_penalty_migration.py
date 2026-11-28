"""One pinned FULL-state branch changing only reference-KL weight 0.1 to 0.02.

This creates no files and grants no live/continuation/promotion authority. All old
replay rows and advanced RNG streams remain real runtime state, not reconstructed
padding. Compiled whole-source and committed-collector pins defeat public reseals.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.distributed_collector import CollectorRNGStateStore
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import (
    COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    EQUIVALENCE_NOTE,
    LEARNER_GPU_EXACT_STATE_SEMANTICS,
    RNG_STATE_PRESERVATION,
    DistributedMigrationBundle,
    DistributedMigrationError,
    _file_sha256,
    _preserve_distributed_rng_stream,
    _sha256,
    _torch,
    _torch_rng_bytes,
    _validate_identity,
    _validate_rng_stream,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.distributed_migration import (
    REFERENCE_PENALTY_BRANCH_KIND as REFERENCE_PENALTY_BRANCH_KIND,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

SOURCE_CHECKPOINT_SHA256 = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
SOURCE_PAYLOAD_SHA256 = "37b3086c39d827fbcaf3305372bbb131e45f19b82d40ff489c9a600e78328af9"
SOURCE_LEARNER_SHA256 = "bd2511b76742ea4cc44abe59190d674006f92415f8669b05e41059a15a02570f"
SOURCE_ACTOR_SHA256 = "88d4301952f65cdafefea3b28167ef42c1de86e4770bc7ff5bd4b3a7d2e4ed90"
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
SOURCE_BUNDLE_SHA256 = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
SOURCE_PARENT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
SOURCE_TRANSITION_SHA256 = "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4"
SOURCE_ENVIRONMENT_STEPS = 1_280_477
SOURCE_TRAINING_UPDATES = 1_280_445
SOURCE_RUN_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
SOURCE_LINEAGE_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
SOURCE_CONFIG_RELATIVE = "configs/tmrl-train-qrsac-speed-vnext-independent-pedals-v1.toml"
SOURCE_BUNDLE_RELATIVE = (
    "dist/gpu/qrsac-speed-vnext-independent-pedals-v1/"
    "branch-migration-qrsac-speed-vnext-independent-pedals-v1.pt"
)
SOURCE_JOURNAL_RELATIVE = (
    "dist/gpu/qrsac-speed-vnext-independent-pedals-v1/"
    "service-speed-vnext-independent-pedals-v1-pb-goal-history-window04-20261013/"
    "collector-state/collector-rng/collector-rng-v2.bin"
)
SOURCE_JOURNAL_SHA256 = "05410a4b4ee76590129e61e0da0d45dd1bb9dab0ada3a60675d743209a79a35c"
SOURCE_RECORD_SHA256 = "50767bc651e12be9641cf3b3dd419028543aabd0842878c2bdc60a74c027a818"
SOURCE_COLLECTOR_STATE_SHA256 = "db58545377692d97fe82a6d53982d12bfeb0bf376c789425151461a46e798c4d"
SOURCE_COLLECTOR_STATE_BYTES = 5056
SOURCE_COLLECTOR_SAMPLES = 30022
SOURCE_REQUIRED_ACTOR_REVISION = 249
SOURCE_APPLIED_ACTOR = {
    "schema_version": 1,
    "actor_revision": 1500,
    "source_training_updates": 1280425,
    "source_transition_id": 1280457,
    "continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
    "filename": "actor-000000001500.bin",
    "payload_bytes": 50373,
    "payload_sha256": "39d313a0e777e891426b59776755ee7ca3bc674179aeb14fe018d86250eed547",
    "created_unix_ns": 1791866709041996349,
    "serialization": "torch_actor_state_bytes_v1",
}
TARGET_EXPERIMENT = "tmrl-qrsac-reference-penalty-v1"
TARGET_CONFIG_NAME = "tmrl-train-qrsac-reference-penalty-v1.toml"
TARGET_CONFIG_SHA256 = "265c10c324a37dc7a996479aa415c8f97828e352197eaf132b3624ebaf756386"
TARGET_IDENTITY_SHA256 = "8a4616d224e0cbc836adbe5f50e13a54d2f448428b55535539d468f7dd71356a"
_ROOT_REPLACED = frozenset(
    {
        "kind",
        "config",
        "continuation_identity",
        "lineage",
        "status",
        "parameter_change",
    }
)


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError(f"reference-penalty {label} exceeds pinned transform")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise DistributedMigrationError(f"reference-penalty {label} must be an object")
    return value


def _validate_source(source: dict[str, Any]) -> None:
    _same(state_digest(source), SOURCE_PAYLOAD_SHA256, "whole reconstructed FULL source")
    _same(source["kind"], "distributed_final", "source checkpoint kind")
    _same(source["schema_version"], 2, "source schema")
    _same(source["effective_device"], "cuda:0", "source device")
    _validate_identity(source["continuation_identity"], "reference-penalty source identity")
    _same(source["continuation_identity"]["sha256"], SOURCE_IDENTITY_SHA256, "source identity")
    _same(state_digest(source["learner"]), SOURCE_LEARNER_SHA256, "source learner")
    _same(state_digest(source["learner"]["actor"]), SOURCE_ACTOR_SHA256, "source actor")
    _same(source["learner"]["observation_dim"], 106, "source observation width")
    for name, expected in (
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
    ):
        _same(source["counters"][name], expected, name)
    guard = source["learner"]["policy_guard"]
    _same(guard["config"], source["config"]["policy_guard"], "source guard configuration")
    _same(guard["config"]["kl_coefficient"], 0.1, "original reference penalty")
    _same(guard["anchor_start_updates"], 1250445, "original guard anchor")
    _same(guard["unfreeze_update"], 1255445, "completed original freeze")
    _same(source["n_step_accumulator"]["pending"], [], "clean n-step tail")
    _same(
        source["status"],
        {
            "stopped_reason": "max_environment_steps",
            "interrupted": False,
        },
        "clean stop",
    )
    _same(
        source["distributed_runtime"]["transition_sha256"],
        SOURCE_TRANSITION_SHA256,
        "source transport chain",
    )
    _same(
        _normalized_continuation_config(source["config"]),
        source["continuation_identity"]["config"],
        "source configuration identity",
    )


def _validate_target(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any]
) -> None:
    _validate_identity(identity, "reference-penalty target identity")
    _same(identity["sha256"], TARGET_IDENTITY_SHA256, "target identity")
    expected_snapshot = copy.deepcopy(source["config"])
    expected_snapshot["source_path"] = snapshot["source_path"]
    expected_snapshot["experiment"]["name"] = TARGET_EXPERIMENT
    expected_snapshot["checkpoint"]["root"] = "checkpoints/" + TARGET_EXPERIMENT
    expected_snapshot["metrics"]["root"] = "runs/" + TARGET_EXPERIMENT
    expected_snapshot["policy_guard"]["kl_coefficient"] = 0.02
    _same(snapshot, expected_snapshot, "coefficient-only configuration/ownership")
    expected_identity = copy.deepcopy(source["continuation_identity"])
    expected_identity.pop("sha256")
    expected_identity["config"]["policy_guard"]["kl_coefficient"] = 0.02
    actual_identity = copy.deepcopy(identity)
    actual_identity.pop("sha256")
    _same(actual_identity, expected_identity, "exact target semantics")
    _same(_normalized_continuation_config(snapshot), identity["config"], "target config identity")


def _collector_rng_state(path: Path, source_bundle: DistributedMigrationBundle) -> Any:
    stream = source_bundle.collector_action_rng
    store = CollectorRNGStateStore(
        path.parent,
        bundle_sha256=SOURCE_BUNDLE_SHA256,
        identity_sha256=SOURCE_IDENTITY_SHA256,
        parent_checkpoint_sha256=SOURCE_PARENT_SHA256,
        rng_derivation_sha256=stream.derivation_sha256,
        rng_reference_state_sha256=stream.reference_cpu_state_sha256,
        rng_target_state_semantics=stream.target_state_semantics,
        migration_kind=source_bundle.kind,
        read_only=True,
    )
    generator = _torch().Generator(device="cpu")
    restored = store.restore_into(generator)
    if restored is None:
        raise DistributedMigrationError("reference-penalty collector journal is empty")
    _same(restored.sample_counter, SOURCE_COLLECTOR_SAMPLES, "all policy draws including rejected")
    _same(restored.state_file_sha256, SOURCE_RECORD_SHA256, "committed collector record")
    _same(restored.applied_actor.to_payload(), SOURCE_APPLIED_ACTOR, "actual last drawn actor")
    state = generator.get_state().clone()
    _same(
        hashlib.sha256(_torch_rng_bytes(state)).hexdigest(),
        SOURCE_COLLECTOR_STATE_SHA256,
        "compiled advanced collector RNG",
    )
    _same(len(_torch_rng_bytes(state)), SOURCE_COLLECTOR_STATE_BYTES, "collector state bytes")
    return state


def verify_source_collector_rng(*, project_root: str | Path | None = None) -> Any:
    """Read-only exact donor custody; no sample, rebind, publication, or live admission.

    The returned CPU generator state must be compared with the admitted new bundle's
    collector stream before any new-namespace rebind. Old actor revision1500 is donor
    evidence, not an actor-revision requirement in the target's new identity.
    """
    root = (
        Path(__file__).resolve().parents[2]
        if project_root is None
        else Path(project_root).resolve()
    )
    bundle_path = root / SOURCE_BUNDLE_RELATIVE
    journal_path = root / SOURCE_JOURNAL_RELATIVE

    def pins() -> None:
        for path, expected in (
            (bundle_path, SOURCE_BUNDLE_SHA256),
            (journal_path, SOURCE_JOURNAL_SHA256),
        ):
            if _file_sha256(path) != expected:
                raise DistributedMigrationError("reference-penalty donor physical custody changed")

    pins()
    original_bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
    )
    state = _collector_rng_state(journal_path, original_bundle)
    pins()
    return state


def _streams(source: dict[str, Any], collector_state: Any) -> tuple[Any, Any]:
    runtime = source["distributed_runtime"]
    learner = _preserve_distributed_rng_stream(
        runtime["learner_gpu_rng_derivation"],
        runtime["learner_gpu_generator_state"],
        domain="learner_gpu",
        target_state_semantics=LEARNER_GPU_EXACT_STATE_SEMANTICS,
    )
    collector = _preserve_distributed_rng_stream(
        runtime["collector_action_rng_derivation"],
        collector_state,
        domain="collector_action",
        target_state_semantics=COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    )
    _same(
        collector.reference_cpu_state_sha256,
        SOURCE_COLLECTOR_STATE_SHA256,
        "compiled advanced collector RNG state",
    )
    _same(
        len(_torch_rng_bytes(collector.reference_cpu_state)),
        SOURCE_COLLECTOR_STATE_BYTES,
        "collector RNG byte count",
    )
    return learner, collector


def _branch(source: dict[str, Any], learner_rng: Any, collector_rng: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": REFERENCE_PENALTY_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "target_lineage_id": TARGET_EXPERIMENT + "-lineage-v1",
        "source_kind": "distributed_final",
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "initial_transition_chain_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
        "target_continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "config_changes": {"policy_guard.kl_coefficient": {"from": 0.1, "to": 0.02}},
        "actor_freeze_restarted": False,
        "additional_adaptation_freeze_updates": 0,
        "optimizer_reset": False,
        "fresh_replay": False,
        "fresh_rng_streams": False,
        "source_distributed_runtime_is_historical_custody": True,
        "new_transport_namespace": "target_identity_anchored_at_exact_source_chain",
        "target_initial_actor_revision": 0,
        "donor_actor_revision_is_historical_custody_only": True,
        "original_guard_anchor": source["learner"]["policy_guard"]["anchor_start_updates"],
        "original_guard_unfreeze": source["learner"]["policy_guard"]["unfreeze_update"],
        "rng_preservation": {
            "method": RNG_STATE_PRESERVATION,
            "learner_gpu_state_sha256": learner_rng.reference_cpu_state_sha256,
            "collector_action_state_sha256": collector_rng.reference_cpu_state_sha256,
            "source_migration_bundle_sha256": SOURCE_BUNDLE_SHA256,
            "source_collector_rng_journal_path": SOURCE_JOURNAL_RELATIVE,
            "source_collector_rng_journal_sha256": SOURCE_JOURNAL_SHA256,
            "source_collector_rng_record_sha256": SOURCE_RECORD_SHA256,
            "source_collector_rng_sample_count": SOURCE_COLLECTOR_SAMPLES,
            "source_collector_required_actor_revision": SOURCE_REQUIRED_ACTOR_REVISION,
            "source_collector_applied_actor": copy.deepcopy(SOURCE_APPLIED_ACTOR),
        },
    }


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
                "reference_penalty_branch": copy.deepcopy(branch),
            },
            "status": {"stopped_reason": "reference_penalty_bootstrap", "interrupted": False},
            "parameter_change": copy.deepcopy(branch),
        }
    )
    target["learner"]["policy_guard"]["config"]["kl_coefficient"] = 0.02
    return target


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance["source_replaced_state"], "source replacements")
    if set(replaced) != {"root", "policy_guard_config"} or (
        set(_mapping(replaced["root"], "original root")) != _ROOT_REPLACED
    ):
        raise DistributedMigrationError("reference-penalty source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(replaced["root"]))
    source["learner"]["policy_guard"]["config"] = copy.deepcopy(replaced["policy_guard_config"])
    _validate_source(source)
    return source


def _integrity(source: dict[str, Any], migrated: dict[str, Any]) -> dict[str, str]:
    sections = (
        "learner",
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
        "normalization",
        "environment_state",
        "distributed_runtime",
    )
    return {
        "source_payload_sha256": state_digest(source),
        "migrated_payload_sha256": state_digest(migrated),
        **{f"source_{key}_sha256": state_digest(source[key]) for key in sections},
        **{f"migrated_{key}_sha256": state_digest(migrated[key]) for key in sections},
    }


def _provenance(
    source: dict[str, Any], snapshot: dict[str, Any], branch: dict[str, Any], parent_path: str
) -> dict[str, Any]:
    return {
        "parent_checkpoint_path": parent_path,
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "parent_checkpoint_schema_version": 2,
        "source_device": "cuda:0",
        "target_device": "cuda:0",
        "rng_derivation": RNG_STATE_PRESERVATION,
        "parent_torch_rng_sha256": hashlib.sha256(
            _torch_rng_bytes(source["learner"]["torch_random_state"])
        ).hexdigest(),
        "target_config_path": snapshot["source_path"],
        "target_config_sha256": TARGET_CONFIG_SHA256,
        "bitwise_equivalent_to_synchronous_stream": False,
        "equivalence_note": EQUIVALENCE_NOTE,
        "branch": copy.deepcopy(branch),
        "source_replaced_state": {
            "root": {key: copy.deepcopy(source[key]) for key in _ROOT_REPLACED},
            "policy_guard_config": copy.deepcopy(source["learner"]["policy_guard"]["config"]),
        },
    }


def validate_qrsac_reference_penalty_bundle(bundle: DistributedMigrationBundle) -> None:
    try:
        if (
            type(bundle) is not DistributedMigrationBundle
            or bundle.kind != REFERENCE_PENALTY_BRANCH_KIND
        ):
            raise DistributedMigrationError("reference-penalty bundle kind/type mismatch")
        source = _source_projection(bundle)
        _same(
            bundle.source_continuation_identity, source["continuation_identity"], "source identity"
        )
        snapshot = _mapping(bundle.migrated_checkpoint["config"], "target configuration")
        _validate_target(source, snapshot, bundle.distributed_continuation_identity)
        if PureWindowsPath(snapshot["source_path"]).name != TARGET_CONFIG_NAME:
            raise DistributedMigrationError("reference-penalty target config filename changed")
        parent_path = bundle.provenance.get("parent_checkpoint_path")
        if type(parent_path) is not str or not parent_path:
            raise DistributedMigrationError("reference-penalty source path missing")
        learner_rng, collector_rng = _streams(
            source, bundle.collector_action_rng.reference_cpu_state
        )
        _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
        _validate_rng_stream(bundle.collector_action_rng, collector_rng)
        branch = _branch(source, learner_rng, collector_rng)
        _same(bundle.provenance, _provenance(source, snapshot, branch, parent_path), "provenance")
        expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity, branch)
        _same(bundle.migrated_checkpoint, expected, "whole coefficient-only target")
        _same(bundle.integrity, _integrity(source, expected), "public integrity")
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError("reference-penalty bundle cannot be validated") from exc


def create_qrsac_reference_penalty_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Admit the original FULL source with its original strict loader; no publication."""
    if trust_exact_source_checkpoint is not True or (
        _sha256(expected_source_sha256, "reference-penalty source") != SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("reference-penalty requires explicit exact FULL397b trust")
    root = Path(__file__).resolve().parents[2]
    source_path = Path(source_checkpoint).expanduser().resolve()
    config_path = target_config.source_path.resolve()
    if config_path.name != TARGET_CONFIG_NAME:
        raise DistributedMigrationError("reference-penalty target config filename changed")
    pins = {
        source_path: SOURCE_CHECKPOINT_SHA256,
        config_path: TARGET_CONFIG_SHA256,
        root / SOURCE_CONFIG_RELATIVE: SOURCE_CONFIG_SHA256,
        root / SOURCE_BUNDLE_RELATIVE: SOURCE_BUNDLE_SHA256,
        root / SOURCE_JOURNAL_RELATIVE: SOURCE_JOURNAL_SHA256,
    }

    def verify_pins() -> None:
        for path, expected in pins.items():
            if _file_sha256(path) != expected:
                raise DistributedMigrationError(
                    f"reference-penalty physical pin changed: {path.name}"
                )

    verify_pins()  # Before ANY trusted pickle, including the original migration bundle.
    original_config = load_config(root / SOURCE_CONFIG_RELATIVE)
    original_bundle = load_migration_bundle(
        root / SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
    )
    resumed = load_distributed_resume_checkpoint(
        source_path,
        expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        config=original_config,
        bundle=original_bundle,
        bundle_path=root / SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=SOURCE_IDENTITY_SHA256,
        run_id=SOURCE_RUN_ID,
        lineage_id=SOURCE_LINEAGE_ID,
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
        kind=REFERENCE_PENALTY_BRANCH_KIND,
        provenance=_provenance(source, snapshot, branch, str(source_path)),
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity,
        migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated),
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_reference_penalty_bundle(bundle)
    verify_pins()
    return bundle
