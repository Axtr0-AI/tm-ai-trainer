"""One exact C78 FULL-state n5 branch holding its own temperature fixed.

Historical target-entropy source proofs are reused, not changed or interpreted as
new launch authority. Every learned section and advanced RNG stream is retained.
This module neither publishes files nor authorizes live training or promotion.
"""

from __future__ import annotations

import copy
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun import qrsac_target_entropy_migration as source_proof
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

CASE = "full_state_fixed_source_temperature_n5_v1"
BRANCH_KIND = "pure_rl_qrsac_full_state_fixed_source_temperature_n5_v1"
SOURCE_CHECKPOINT_SHA256 = source_proof.SOURCE_CHECKPOINT_SHA256
SOURCE_CORE_SHA256 = source_proof.SOURCE_CORE_SHA256
SOURCE_PAYLOAD_SHA256 = source_proof.SOURCE_PAYLOAD_SHA256
SOURCE_ACTOR_SHA256 = source_proof.SOURCE_ACTOR_SHA256
SOURCE_ENVIRONMENT_STEPS = source_proof.SOURCE_ENVIRONMENT_STEPS
SOURCE_TRAINING_UPDATES = source_proof.SOURCE_TRAINING_UPDATES
SOURCE_TRANSITION_SHA256 = source_proof.SOURCE_TRANSITION_SHA256
SOURCE_CHAIN_SHA256 = SOURCE_TRANSITION_SHA256
SOURCE_ADMISSION_SHA256 = source_proof.SOURCE_ADMISSION_SHA256
SOURCE_ADMISSION_RELATIVE = source_proof.SOURCE_ADMISSION_RELATIVE
SOURCE_COLLECTOR_SAMPLES = source_proof.SOURCE_COLLECTOR_SAMPLES
SOURCE_RECORD_SHA256 = source_proof.SOURCE_RECORD_SHA256
SOURCE_JOURNAL_SHA256 = source_proof.SOURCE_JOURNAL_SHA256
SOURCE_COLLECTOR_STORAGE_SHA256 = source_proof.SOURCE_COLLECTOR_STORAGE_SHA256
SOURCE_COLLECTOR_STATE_SHA256 = source_proof.SOURCE_COLLECTOR_STATE_SHA256
SOURCE_NEXT_COLLECTOR_SAMPLE_INDEX = source_proof.SOURCE_NEXT_COLLECTOR_SAMPLE_INDEX
SOURCE_LOG_ALPHA_SHA256 = "a14d376c2efe4d51fde4a95be6ca64141c8a8356d8360112b41b4d60000d77c1"
TEMPERATURE_CONTROL = {"mode": "fixed_source_v1"}
TARGET: dict[str, Any] = {
    "case": CASE,
    "experiment": "tmrl-qrsac-full-state-fixed-source-temperature-n5-v1",
    "config_name": "tmrl-train-qrsac-full-state-fixed-source-temperature-n5-v1.toml",
    "config_sha256": "c428bab02a1bf4a47f55e831fd1761a1bf668a332a97c3120bd5d0b88035f0c6",
    "identity_sha256": "1f61dcfc47d06b45971ae9c74c97478fe7e60c9e846e4a011399566c473d04bb",
    "lineage_id": "tmrl-qrsac-full-state-fixed-source-temperature-n5-v1-lineage-v1",
    "n_step": 5,
}


def verify_source_collector_rng(*, project_root: str | Path | None = None) -> Any:
    """Read only the original committed advanced collector stream, without draws."""
    return source_proof.verify_source_collector_rng(project_root=project_root)


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError("FULL fixed-source temperature " + label + " differs")


def _validate_source(source: dict[str, Any]) -> None:
    source_proof._validate_source(source)
    _same(state_digest(source), SOURCE_PAYLOAD_SHA256, "compiled exact FULL source")
    learner = source["learner"]
    if "temperature_control" in learner:
        raise DistributedMigrationError("original FULL source already has temperature override")
    _same(state_digest(learner["log_alpha"]), SOURCE_LOG_ALPHA_SHA256, "exact source alpha")
    guard = learner["policy_guard"]
    _same(guard["anchor_start_updates"], 1250445, "original freeze anchor")
    _same(guard["unfreeze_update"], 1255445, "original unfreeze boundary")
    if guard["unfreeze_update"] > source["counters"]["training_updates"]:
        raise DistributedMigrationError("source actor freeze is not already completed")


def _validate_target(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any],
) -> None:
    _validate_identity(identity, "FULL fixed-source temperature target identity")
    _same(identity["sha256"], TARGET["identity_sha256"], "registered target identity")
    if PureWindowsPath(snapshot["source_path"]).name != TARGET["config_name"]:
        raise DistributedMigrationError("FULL fixed-source temperature config filename changed")
    expected = copy.deepcopy(source["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = TARGET["experiment"]
    expected["checkpoint"]["root"] = "checkpoints/" + TARGET["experiment"]
    expected["metrics"]["root"] = "runs/" + TARGET["experiment"]
    expected["temperature_control"] = dict(TEMPERATURE_CONTROL)
    _same(snapshot, expected, "only fixed-temperature mode and ownership configuration")
    expected_identity = copy.deepcopy(source["continuation_identity"])
    expected_identity["config"]["temperature_control"] = dict(TEMPERATURE_CONTROL)
    expected_identity["sha256"] = identity["sha256"]
    _same(identity, expected_identity, "unchanged n5 observation/reward/learning identity")
    _same(_normalized_continuation_config(snapshot), identity["config"], "normalized target")


def _branch(source: dict[str, Any], learner_rng: Any, collector_rng: Any) -> dict[str, Any]:
    # Reuse the exact historical source/custody/RNG inventory, replacing every
    # target-entropy-specific declaration with this distinct fixed-mode branch.
    result = source_proof._branch(source, learner_rng, collector_rng)
    result.update({
        "kind": BRANCH_KIND, "case": CASE, "n_step": 5,
        "target_lineage_id": TARGET["lineage_id"],
        "target_continuation_identity_sha256": TARGET["identity_sha256"],
        "config_changes": {"temperature_control": {"from": None,
                                                    "to": dict(TEMPERATURE_CONTROL)}},
        "temperature_control": dict(TEMPERATURE_CONTROL),
        "fixed_source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "preserved_source_alpha_optimizer_sha256": state_digest(
            source["learner"]["alpha_optimizer"]
        ),
        "alpha_optimizer_updates_permitted": 0,
        "source_clean_stop_reason": "error:UnsafeInputError",
        "historical_failed_source_relabelled": False,
        "source_FULL_resume_authorized": False,
        "source_completed_freeze_preserved": True,
    })
    result["state_preservation"]["policy_guard"] = True
    return result


def _bootstrap(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any],
    branch: dict[str, Any],
) -> dict[str, Any]:
    target = copy.deepcopy(source)
    target.update({
        "kind": "distributed_branch_bootstrap", "config": copy.deepcopy(snapshot),
        "continuation_identity": copy.deepcopy(identity),
        "lineage": {"generation": 0, "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
                    "pure_rl": True, "full_state_fixed_source_temperature": copy.deepcopy(branch)},
        "status": {"stopped_reason": "full_state_fixed_source_temperature_bootstrap",
                   "interrupted": False},
        "parameter_change": copy.deepcopy(branch),
    })
    target["learner"]["temperature_control"] = dict(TEMPERATURE_CONTROL)
    return target


def _provenance(
    source: dict[str, Any], snapshot: dict[str, Any], branch: dict[str, Any], parent_path: str,
) -> dict[str, Any]:
    result = source_proof._provenance(source, snapshot, branch, parent_path)
    result["target_config_sha256"] = TARGET["config_sha256"]
    # The algorithm/learner configuration is unchanged. Only the root ownership
    # fields are replaced; the sole new learner key is removed on reconstruction.
    del result["source_replaced_state"]["learner_config"]
    return result


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replacements = bundle.provenance["source_replaced_state"]
    if set(replacements) != {"root"} or set(replacements["root"]) != source_proof._ROOT_REPLACED:
        raise DistributedMigrationError("FULL fixed-mode source replacement inventory differs")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(replacements["root"]))
    if "temperature_control" not in source["learner"]:
        raise DistributedMigrationError("FULL fixed-mode learner metadata missing")
    del source["learner"]["temperature_control"]
    _validate_source(source)
    return source


def validate_qrsac_full_state_fixed_source_temperature_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    try:
        if type(bundle) is not DistributedMigrationBundle or bundle.kind != BRANCH_KIND:
            raise DistributedMigrationError("distinct FULL fixed-source temperature kind required")
        source = _source_projection(bundle)
        _same(
            bundle.source_continuation_identity, source["continuation_identity"], "source identity",
        )
        snapshot = bundle.migrated_checkpoint["config"]
        _validate_target(source, snapshot, bundle.distributed_continuation_identity)
        parent_path = bundle.provenance["parent_checkpoint_path"]
        if type(parent_path) is not str or not parent_path:
            raise DistributedMigrationError("original FULL source path missing")
        learner_rng, collector_rng = source_proof._streams(
            source, bundle.collector_action_rng.reference_cpu_state,
        )
        _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
        _validate_rng_stream(bundle.collector_action_rng, collector_rng)
        branch = _branch(source, learner_rng, collector_rng)
        _same(bundle.provenance, _provenance(source, snapshot, branch, parent_path), "provenance")
        expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity, branch)
        _same(bundle.migrated_checkpoint, expected, "entire FULL-mode-only payload")
        _same(bundle.integrity, source_proof._integrity(source, expected), "integrity inventory")
        for name in source_proof._PRESERVED_SECTIONS:
            _same(source[name], expected[name], "preserved " + name)
        for name in source["learner"]:
            _same(source["learner"][name], expected["learner"][name], "preserved learner " + name)
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError(
            "FULL fixed-source temperature bundle cannot validate"
        ) from exc


def validate_qrsac_full_state_fixed_source_temperature_initial_state(
    bundle: DistributedMigrationBundle,
) -> dict[str, Any]:
    validate_qrsac_full_state_fixed_source_temperature_bundle(bundle)
    source = _source_projection(bundle)
    guard = source["learner"]["policy_guard"]
    return {
        "case": CASE, "branch_kind": BRANCH_KIND,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "initial_transition_chain_sha256": SOURCE_TRANSITION_SHA256,
        "fixed_source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "preserved_alpha_optimizer_sha256": state_digest(source["learner"]["alpha_optimizer"]),
        "original_policy_guard_sha256": state_digest(guard),
        "original_freeze_anchor": guard["anchor_start_updates"],
        "original_unfreeze_update": guard["unfreeze_update"],
        "actor_freeze_restarted": False, "additional_adaptation_freeze_updates": 0,
        "all_original_learner_fields_preserved": True,
        "all_original_runtime_replay_rng_counters_preserved": True,
        "source_original_status": copy.deepcopy(source["status"]),
        "source_clean_stop_reason": "error:UnsafeInputError",
        "historical_failed_source_relabelled": False, "source_FULL_resume_authorized": False,
        "diagnostic_only": True, "promotion_authorized": False,
        "infinite_training_authorized": False,
    }


def create_qrsac_full_state_fixed_source_temperature_migration(
    source_admission_path: str | Path, source_checkpoint_path: str | Path, *,
    expected_source_admission_sha256: str, expected_source_checkpoint_sha256: str,
    target_config: ProjectConfig, trust_exact_source_evidence: bool = False,
) -> DistributedMigrationBundle:
    """Strictly read the C78 source prefix and return an unpublished in-memory branch."""
    if trust_exact_source_evidence is not True or (
        _sha256(expected_source_admission_sha256, "FULL source admission")
        != SOURCE_ADMISSION_SHA256
        or _sha256(expected_source_checkpoint_sha256, "FULL source checkpoint")
        != SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("explicit exact C78 source-evidence trust required")
    root = Path(__file__).resolve().parents[2]
    admission = Path(source_admission_path).expanduser().resolve()
    checkpoint = Path(source_checkpoint_path).expanduser().resolve()
    config_path = target_config.source_path.resolve()
    if config_path.name != TARGET["config_name"]:
        raise DistributedMigrationError("registered FULL fixed-mode config filename required")
    fixed = {
        checkpoint: SOURCE_CHECKPOINT_SHA256, config_path: TARGET["config_sha256"],
        root / source_proof.SOURCE_CONFIG_RELATIVE: source_proof.SOURCE_CONFIG_SHA256,
        root / source_proof.SOURCE_BUNDLE_RELATIVE: source_proof.SOURCE_BUNDLE_SHA256,
    }

    def verify() -> dict[str, str]:
        result = {}
        for path, digest in fixed.items():
            if not path.is_file() or path.is_symlink() or _file_sha256(path) != digest:
                raise DistributedMigrationError("FULL fixed-mode physical input pin changed")
            result[str(path)] = digest
        return result

    before = verify()
    evidence = source_proof._load_source_evidence(root, admission)
    original_config = load_config(root / source_proof.SOURCE_CONFIG_RELATIVE)
    original_bundle = load_migration_bundle(
        root / source_proof.SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=source_proof.SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=source_proof.SOURCE_IDENTITY_SHA256,
    )
    resumed = load_distributed_resume_checkpoint(
        checkpoint, expected_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256, config=original_config,
        bundle=original_bundle, bundle_path=root / source_proof.SOURCE_BUNDLE_RELATIVE,
        expected_parent_sha256=source_proof.SOURCE_PARENT_SHA256,
        expected_distributed_identity_sha256=source_proof.SOURCE_IDENTITY_SHA256,
        run_id=source_proof.SOURCE_RUN_ID, lineage_id=source_proof.SOURCE_LINEAGE_ID,
    )
    for actual, expected, label in (
        (resumed.source_sha256, SOURCE_CHECKPOINT_SHA256, "checkpoint"),
        (resumed.core_state_sha256, SOURCE_CORE_SHA256, "core"),
        (resumed.environment_steps, SOURCE_ENVIRONMENT_STEPS, "environment counter"),
        (resumed.training_updates, SOURCE_TRAINING_UPDATES, "update counter"),
        (resumed.transition_sha256, SOURCE_TRANSITION_SHA256, "source chain"),
        (resumed.actor_revision, source_proof.SOURCE_ACTOR_REVISION, "source actor revision"),
        (resumed.prior_service_generation, source_proof.SOURCE_SERVICE_GENERATION,
         "source service"),
        (resumed.clean_stop_reason, "error:UnsafeInputError", "truthful safety-stop reason"),
    ):
        _same(actual, expected, "strict source " + label)
    source = source_proof._mapping(resumed.payload, "strict original FULL payload")
    _validate_source(source)
    snapshot, identity = config_summary(target_config), _continuation_identity(
        target_config, observation_dim=106,
    )
    _validate_target(source, snapshot, identity)
    learner_rng, collector_rng = source_proof._streams(
        source, source_proof._collector_rng_tensor(evidence),
    )
    branch = _branch(source, learner_rng, collector_rng)
    migrated = _bootstrap(source, snapshot, identity, branch)
    bundle = DistributedMigrationBundle(
        kind=BRANCH_KIND, provenance=_provenance(source, snapshot, branch, str(checkpoint)),
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity, migrated_checkpoint=migrated,
        integrity=source_proof._integrity(source, migrated),
        learner_gpu_rng=learner_rng, collector_action_rng=collector_rng,
    )
    validate_qrsac_full_state_fixed_source_temperature_bundle(bundle)
    if verify() != before:
        raise DistributedMigrationError("FULL fixed-mode source inputs changed")
    after = source_proof._load_source_evidence(root, admission)
    if (
        after.file_sha256 != evidence.file_sha256
        or after.producer_runtime_source_sha256 != evidence.producer_runtime_source_sha256
        or after.generator_state_bytes != evidence.generator_state_bytes
        or after.source_record != evidence.source_record
    ):
        raise DistributedMigrationError("FULL fixed-mode historical source evidence changed")
    return bundle
