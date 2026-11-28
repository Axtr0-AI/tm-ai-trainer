"""One fresh n1 pilot with the exact source temperature held fixed.

The small, immutable, fully validated UNTRAINED n1 bundle supplies only copied
fresh initialization. It is embedded as pinned raw bytes: no external template
dependency and no learned source critic/replay/optimizer state is inherited.
"""

from __future__ import annotations

import copy
import hashlib
import io
import stat
from pathlib import Path
from typing import Any

from tmrl_speedrun import qrsac_soft_return_pair_migration as shared
from tmrl_speedrun.config import ProjectConfig, config_summary
from tmrl_speedrun.distributed_migration import (
    EQUIVALENCE_NOTE,
    QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND,
    RNG_DERIVATION,
    DistributedMigrationBundle,
    DistributedMigrationError,
    _file_sha256,
    _torch,
    _validate_identity,
    _validate_rng_stream,
    state_digest,
    validate_migration_bundle,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

CASE = "fixed_source_temperature_n1_v1"
BRANCH_KIND = QRSAC_FIXED_SOURCE_TEMPERATURE_BRANCH_KIND
TARGET: dict[str, Any] = {
    "case": CASE,
    "experiment": "tmrl-qrsac-fixed-source-temperature-n1-v1",
    "config_name": "tmrl-train-qrsac-fixed-source-temperature-n1-v1.toml",
    "config_sha256": "7bfb4b7c9cf6f88f73cb89aeb0d6ca45be58f541686ce64d62796522f900623f",
    "identity_sha256": "9e22753b5909743990e4d4fea79565357fbcce869949768c50da1fbb5b7a1d5d",
    "lineage_id": "tmrl-qrsac-fixed-source-temperature-n1-v1-lineage-v1",
    "n_step": 1,
}
SOURCE_CHECKPOINT_SHA256 = shared.SOURCE_CHECKPOINT_SHA256
SOURCE_ACTOR_SHA256 = shared.SOURCE_ACTOR_SHA256
SOURCE_LOG_ALPHA_SHA256 = shared.SOURCE_LOG_ALPHA_SHA256
SOURCE_CONFIRMATION_SHA256 = shared.SOURCE_CONFIRMATION_SHA256
TEMPLATE_BUNDLE_SHA256 = "cb03afe216ddf03454e11773ba325fa973edbe33bfc6102b39ac01b77e6f22d8"
ZERO_CHAIN_SHA256 = shared.ZERO_CHAIN_SHA256
TEMPERATURE_CONTROL = {"mode": "fixed_source_v1"}
_MAX_TEMPLATE_BYTES = 4 * 1024 * 1024


def _file_pin(path: Path, expected: str) -> None:
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or path.is_symlink()
        or before.st_nlink != 1
        or getattr(before, "st_file_attributes", 0) & 0x400
    ):
        raise DistributedMigrationError("regular non-aliased fixed-temperature input required")
    shared._same(_file_sha256(path), expected, "fixed-temperature input SHA " + str(path))
    after = path.lstat()
    for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_nlink"):
        shared._same(getattr(before, field), getattr(after, field), "unchanged input identity")


def _decode_template(raw: Any) -> DistributedMigrationBundle:
    if type(raw) is not bytes or not 0 < len(raw) <= _MAX_TEMPLATE_BYTES:
        raise DistributedMigrationError("bounded raw untrained template bytes required")
    shared._same(hashlib.sha256(raw).hexdigest(), TEMPLATE_BUNDLE_SHA256, "raw template pin")
    try:
        state = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        template = DistributedMigrationBundle.from_state_dict(shared._mapping(state, "template"))
        validate_migration_bundle(template)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise DistributedMigrationError("untrained template failed complete validation") from exc
    shared._same(template.kind, shared.SOFT_RETURN_PAIR_BRANCH_KIND, "template typed kind")
    shared._same(template.provenance["branch"]["arm"], shared.ONE_STEP_ARM, "untrained n1 arm")
    shared._same(
        template.provenance["parent_checkpoint_sha256"],
        SOURCE_CHECKPOINT_SHA256,
        "template own source",
    )
    shared._same(
        template.integrity["source_actor_sha256"],
        SOURCE_ACTOR_SHA256,
        "template exact source actor",
    )
    shared._same(
        template.integrity["source_log_alpha_sha256"],
        SOURCE_LOG_ALPHA_SHA256,
        "template exact source alpha",
    )
    return template


def _target_snapshot(
    template: DistributedMigrationBundle,
    snapshot: dict[str, Any],
    identity: dict[str, Any],
) -> None:
    _validate_identity(identity, "fixed-temperature target identity")
    shared._same(identity["sha256"], TARGET["identity_sha256"], "registered fixed target identity")
    expected = copy.deepcopy(template.migrated_checkpoint["config"])
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = TARGET["experiment"]
    expected["checkpoint"]["root"] = "checkpoints/" + TARGET["experiment"]
    expected["metrics"]["root"] = "runs/" + TARGET["experiment"]
    expected["temperature_control"] = TEMPERATURE_CONTROL
    shared._same(snapshot, expected, "only fixed temperature and new routing differ")
    expected_identity = copy.deepcopy(template.distributed_continuation_identity)
    expected_identity["config"] = _normalized_continuation_config(snapshot)
    expected_identity["sha256"] = identity["sha256"]
    shared._same(identity, expected_identity, "unchanged n1 map/schema/learning identity")


def _payload(
    template: DistributedMigrationBundle,
    snapshot: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    _target_snapshot(template, snapshot, identity)
    result = copy.deepcopy(template.migrated_checkpoint)
    result["config"] = copy.deepcopy(snapshot)
    result["continuation_identity"] = copy.deepcopy(identity)
    result["learner"]["temperature_control"] = dict(TEMPERATURE_CONTROL)
    result["lineage"] = {
        "generation": 0,
        "root_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "pure_rl": True,
        "fixed_source_temperature": {
            "kind": BRANCH_KIND,
            "case": CASE,
            "target_lineage_id": TARGET["lineage_id"],
        },
    }
    result["status"] = {
        "stopped_reason": "fixed_source_temperature_fresh_actor_bootstrap",
        "interrupted": False,
    }
    result["parameter_change"] = {
        "schema_version": 1,
        "kind": BRANCH_KIND,
        "case": CASE,
        "actor_and_log_alpha_only": True,
        "temperature_control": dict(TEMPERATURE_CONTROL),
    }
    return result


def _branch(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": BRANCH_KIND,
        "case": CASE,
        "n_step": 1,
        "target_lineage_id": TARGET["lineage_id"],
        "target_continuation_identity_sha256": identity["sha256"],
        "initial_transition_sha256": ZERO_CHAIN_SHA256,
        "temperature_control": dict(TEMPERATURE_CONTROL),
        "fixed_source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "source_full_resume_authorized": False,
        "source_failed_status_relabelled": False,
        "copied_initialization_is_untrained_not_learned_critic_inheritance": True,
        "all_other_source_learning_state_excluded": True,
        "policy_guard": {
            "anchor_start_updates": 0,
            "unfreeze_update": 5000,
            "freeze_unit": "actual_completed_learner_updates",
        },
        "protected_replay": {
            "semantics": "raw_one_step",
            "samples_per_batch": 4,
            "batch_size": 32,
            "retention_policy": "legacy_fifo_success_v1",
        },
    }


def _integrity(source: dict[str, Any], payload: dict[str, Any]) -> dict[str, str]:
    return {
        "source_projection_sha256": state_digest(source),
        "source_actor_sha256": SOURCE_ACTOR_SHA256,
        "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "untrained_template_sha256": TEMPLATE_BUNDLE_SHA256,
        "migrated_payload_sha256": state_digest(payload),
    }


def _validate_bundle(bundle: DistributedMigrationBundle) -> None:
    shared._same(bundle.kind, BRANCH_KIND, "fixed-temperature bundle kind")
    provenance = bundle.provenance
    shared._same(
        set(provenance),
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
            "source_confirmation_path",
            "source_confirmation_sha256",
            "bitwise_equivalent_to_synchronous_stream",
            "equivalence_note",
            "source_projection",
            "branch",
            "initial_template_bytes",
            "initial_template_sha256",
        },
        "fixed-temperature provenance inventory",
    )
    for key, expected in {
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "parent_checkpoint_schema_version": 2,
        "source_device": "cuda:0",
        "target_device": "cuda:0",
        "rng_derivation": RNG_DERIVATION,
        "target_config_sha256": TARGET["config_sha256"],
        "source_confirmation_sha256": SOURCE_CONFIRMATION_SHA256,
        "bitwise_equivalent_to_synchronous_stream": False,
        "equivalence_note": EQUIVALENCE_NOTE,
        "initial_template_sha256": TEMPLATE_BUNDLE_SHA256,
    }.items():
        shared._same(provenance[key], expected, "fixed-temperature provenance " + key)
    for key in ("parent_checkpoint_path", "target_config_path", "source_confirmation_path"):
        if type(provenance[key]) is not str or not provenance[key]:
            raise DistributedMigrationError("fixed-temperature artifact path missing")
    template = _decode_template(provenance["initial_template_bytes"])
    shared._same(
        provenance["source_projection"],
        template.provenance["source_projection"],
        "source projection equals completely validated template",
    )
    shared._same(
        bundle.source_continuation_identity,
        template.source_continuation_identity,
        "exact own source identity",
    )
    shared._same(
        provenance["parent_torch_rng_sha256"],
        template.provenance["parent_torch_rng_sha256"],
        "fresh RNG origin",
    )
    _validate_rng_stream(bundle.learner_gpu_rng, template.learner_gpu_rng)
    _validate_rng_stream(bundle.collector_action_rng, template.collector_action_rng)
    snapshot = shared._mapping(bundle.migrated_checkpoint["config"], "fixed target snapshot")
    shared._same(snapshot["source_path"], provenance["target_config_path"], "target config path")
    expected_payload = _payload(template, snapshot, bundle.distributed_continuation_identity)
    shared._same(
        bundle.migrated_checkpoint,
        expected_payload,
        "exact fixed-alpha and copied fresh initialization",
    )
    shared._same(
        provenance["branch"],
        _branch(bundle.distributed_continuation_identity),
        "fixed-temperature branch declaration",
    )
    shared._same(
        bundle.integrity,
        _integrity(provenance["source_projection"], expected_payload),
        "fixed-temperature complete integrity",
    )


def validate_qrsac_fixed_source_temperature_bundle(bundle: DistributedMigrationBundle) -> None:
    """Validate every field without changing caller Python/NumPy/Torch RNG state."""
    with shared._preserve_global_rng():
        _validate_bundle(bundle)


def validate_qrsac_fixed_source_temperature_initial_state(
    bundle: DistributedMigrationBundle,
) -> dict[str, Any]:
    validate_qrsac_fixed_source_temperature_bundle(bundle)
    return {
        "kind": "qrsac_fixed_source_temperature_initial_state_audit_v1",
        "ok": True,
        "case": CASE,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_actor_sha256": SOURCE_ACTOR_SHA256,
        "source_log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "untrained_template_sha256": TEMPLATE_BUNDLE_SHA256,
        "actor_and_log_alpha_exact": True,
        "all_other_source_learning_state_excluded": True,
        "copied_initialization_fully_validated_untrained": True,
        "fresh_critics_targets_three_empty_optimizers_replay_rng_zero_counters_chain": True,
        "actor_freeze_actual_updates": 5000,
        "fixed_alpha_all_updates": True,
        "initial_transition_sha256": ZERO_CHAIN_SHA256,
        "historical_automatic_run_is_not_new_matched_causal_control": True,
        "performance_improvement_claimed": False,
        "promotion_authorized": False,
        "source_full_resume_authorized": False,
        "infinite_training_authorized": False,
    }


def create_qrsac_fixed_source_temperature_migration(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    target_config: ProjectConfig,
    source_confirmation_path: str | Path,
    expected_source_confirmation_sha256: str,
    initial_template_path: str | Path,
    expected_initial_template_sha256: str,
    trust_source_checkpoint: bool = False,
) -> DistributedMigrationBundle:
    """Extract actor/alpha only; copy completely validated, empty fresh initialization."""
    if trust_source_checkpoint is not True:
        raise DistributedMigrationError("explicit exact-SHA source pickle trust required")
    for observed, expected in (
        (expected_source_sha256, SOURCE_CHECKPOINT_SHA256),
        (expected_source_confirmation_sha256, SOURCE_CONFIRMATION_SHA256),
        (expected_initial_template_sha256, TEMPLATE_BUNDLE_SHA256),
    ):
        shared._same(observed, expected, "approved fixed-temperature creator pin")
    source_path = Path(source_checkpoint).expanduser().absolute()
    confirmation_path = Path(source_confirmation_path).expanduser().absolute()
    template_path = Path(initial_template_path).expanduser().absolute()
    config_path = target_config.source_path.expanduser().absolute()
    inputs = (
        (source_path, SOURCE_CHECKPOINT_SHA256),
        (confirmation_path, SOURCE_CONFIRMATION_SHA256),
        (template_path, TEMPLATE_BUNDLE_SHA256),
        (config_path, TARGET["config_sha256"]),
    )
    for path, digest in inputs:
        _file_pin(path, digest)
    with shared._preserve_global_rng():
        template_bytes = template_path.read_bytes()
        template = _decode_template(template_bytes)
        try:
            raw = _torch().load(source_path, map_location="cpu", weights_only=False)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise DistributedMigrationError(
                "could not load trusted fixed-temperature source"
            ) from exc
        raw = shared._mapping(raw, "trusted own source")
        for key, expected_value in {
            "schema_version": 2,
            "kind": "distributed_final",
            "training_source": "continued_pure_rl_policy",
            "effective_device": "cuda:0",
        }.items():
            shared._same(raw.get(key), expected_value, "own source " + key)
        source_learner = shared._mapping(raw["learner"], "source learner")
        source = {
            "config": copy.deepcopy(raw["config"]),
            "learner": {
                key: copy.deepcopy(source_learner[key]) for key in shared._SOURCE_LEARNER_FIELDS
            },
            "environment_steps": raw["counters"]["environment_steps"],
            "training_updates": raw["counters"]["training_updates"],
            "status": copy.deepcopy(raw["status"]),
            "centerline_sha256": raw["continuation_identity"]["centerline_sha256"],
        }
        shared._validate_source_projection(source, raw["continuation_identity"])
        shared._same(
            source,
            template.provenance["source_projection"],
            "actual C78 projection matches pinned untrained template",
        )
        shared._same(
            raw["continuation_identity"],
            template.source_continuation_identity,
            "actual source identity matches template",
        )
        snapshot = config_summary(target_config)
        identity = _continuation_identity(target_config, observation_dim=106)
        payload = _payload(template, snapshot, identity)
        provenance = {
            key: copy.deepcopy(value)
            for key, value in template.provenance.items()
            if key not in {"branch", "target_config_path", "target_config_sha256"}
        }
        provenance.update(
            {
                "parent_checkpoint_path": str(source_path),
                "target_config_path": str(config_path),
                "target_config_sha256": TARGET["config_sha256"],
                "source_confirmation_path": str(confirmation_path),
                "source_projection": source,
                "branch": _branch(identity),
                "initial_template_bytes": template_bytes,
                "initial_template_sha256": TEMPLATE_BUNDLE_SHA256,
            }
        )
        bundle = DistributedMigrationBundle(
            kind=BRANCH_KIND,
            provenance=provenance,
            source_continuation_identity=copy.deepcopy(template.source_continuation_identity),
            distributed_continuation_identity=identity,
            migrated_checkpoint=payload,
            integrity=_integrity(source, payload),
            learner_gpu_rng=template.learner_gpu_rng,
            collector_action_rng=template.collector_action_rng,
        )
        _validate_bundle(bundle)
    for path, digest in inputs:
        _file_pin(path, digest)
    return bundle
