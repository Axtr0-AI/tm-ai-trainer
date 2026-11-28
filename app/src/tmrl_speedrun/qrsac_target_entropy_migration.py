"""Exact c78 FULL-state branch changing only QR-SAC target entropy to -2.0.

The source is the authenticated safety-stop prefix FULL, not its failed outer
supervisor authority and not the slower successor policy.  This module creates
no files and grants no live, promotion, or automatic-resume authority.  Actor,
critics, target critics, every optimizer (including alpha Adam), replay, n-step,
counters, and both already-advanced distributed RNG streams are preserved.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun.config import (
    ProjectConfig,
    config_summary,
    load_config,
    normalized_algorithm_config,
)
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
    TARGET_ENTROPY_BRANCH_KIND as TARGET_ENTROPY_BRANCH_KIND,
)
from tmrl_speedrun.training import _continuation_identity, _normalized_continuation_config

SOURCE_CHECKPOINT_SHA256 = "c78b1ea99599a5ed79cb669627eed820b2d210adc218617adc89ed27a183817a"
SOURCE_CORE_SHA256 = "5aef94ecd956f68010c1fd3fb3ef5f9560693aa5bd5ea41a8af4c34c9b354121"
SOURCE_ACTOR_SHA256 = "ca28223e3795d8550e47e106b955f046ab3dca1bd6071a7739d30dd3da4dac63"
SOURCE_ACTOR_OPTIMIZER_SHA256 = (
    "a4f34b18597c0e3a188a5154792d88fa750cfdf126d6042e17c9aabc60aeb7cc"
)
# Strict public resume-loader payload digest, separately verified from the
# checkpoint-file SHA and learner/replay core SHA.
SOURCE_PAYLOAD_SHA256 = "085a56f9b3a3c7465935cb5c1a716e1218e6ea6ebba3154d687c0b9d1b4994eb"
SOURCE_LEARNER_SHA256 = "343e48563ac3738b1ca94a1ab49ce990fc8e5e5eeea4b8c9693c8cff0740a244"
SOURCE_IDENTITY_SHA256 = "5c9a466a507371969e7aa5667dd289ce6d7551b2486f30f4520c8a7ff3563bb0"
SOURCE_CONFIG_SHA256 = "d46290f6f398efe68aa2951d0d4e14d75bad6bf50f0bafadc7766cc730f37890"
SOURCE_BUNDLE_SHA256 = "58a0d82b08f251b083323d947d9c726d19f2162b6667c719ffc24b45f89e61b9"
SOURCE_PARENT_SHA256 = "3444c3318a86c0d9e876e34e0d2bfbf11c9b8839295b8d5d50a94c577ea27a69"
SOURCE_TRANSITION_SHA256 = "2588435bbb74a61df9e7452959dce8b862d31c39b47986cf868f645e332cf392"
SOURCE_CHAIN_SHA256 = SOURCE_TRANSITION_SHA256
SOURCE_ENVIRONMENT_STEPS = 1_323_991
SOURCE_TRAINING_UPDATES = 1_323_959
SOURCE_ACTOR_REVISION = 3_678
SOURCE_SERVICE_GENERATION = 3
SOURCE_RUN_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-pb-goal-pedals01-20261009"
SOURCE_LINEAGE_ID = "tmrl-qrsac-speed-vnext-independent-pedals-v1-lineage-v1"
SOURCE_PROFILE = "independent_pedals_full397b_v1"
SOURCE_CONFIG_RELATIVE = "configs/tmrl-train-qrsac-speed-vnext-independent-pedals-v1.toml"
SOURCE_BUNDLE_RELATIVE = (
    "dist/gpu/qrsac-speed-vnext-independent-pedals-v1/"
    "branch-migration-qrsac-speed-vnext-independent-pedals-v1.pt"
)
SOURCE_ADMISSION_RELATIVE = (
    "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014/"
    "bounded-full-successor-control50-25k-20261015c.json"
)
SOURCE_ADMISSION_SHA256 = "5aaa6cc72980473c8322addb788d6bedc9eb47908fde2960b644ee355ba52f7b"
SOURCE_ADMISSION_SESSION_TAG = "pb-control50-successor25k-20261015c"
SOURCE_PREFIX_AUDIT_RELATIVE = (
    "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014/"
    "safety-stop-prefix-source-audit-pb-control50-successor25k-20261015b.json"
)
SOURCE_PREFIX_AUDIT_SHA256 = "811bbae4f6360bbee6f92486d1637dc57afdf2227dcf14f41e0c97778bd23d9f"
SOURCE_COLD_RESTORE_RELATIVE = (
    "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014/"
    "safety-stop-prefix-cold-restore-pb-control50-successor25k-20261015b.json"
)
SOURCE_COLD_RESTORE_SHA256 = "53c9c537305bcfbd8959d3116979f9c2876462592aa306a3424b2f6f75932be6"
SOURCE_QUALITY_RELATIVE = (
    "dist/operator/pb-goal-20261009/pb-grouped25k-incident-20261014/"
    "safety-stop-prefix-quality-pb-control50-successor25k-20261015b.json"
)
SOURCE_QUALITY_SHA256 = "6d28d697a41a5de67010c8b97994d3cdb2494c5fac905a1609935e528f531fa3"
SOURCE_SELECTION_RELATIVE = (
    "dist/operator/pb-goal-20261009/source397b-c78-selection-result-20261015.json"
)
SOURCE_SELECTION_SHA256 = "a9cc8e9542207aef762d8056aff919e9726af0b35e0cedb5f535e10a8979fb23"
TARGET_ENTROPY_EVIDENCE_RELATIVE = (
    "dist/operator/pb-goal-20261009/c78-alpha-adam-scalar-check-20261015.json"
)
TARGET_ENTROPY_EVIDENCE_SHA256 = (
    "348c6fd49a777d585a9ace8add5e856e7e161d1b542f082cb38c7457fbf98297"
)
SOURCE_PRODUCER_ARCHIVE_RELATIVE = (
    "dist/operator/runtime-source-archives/"
    "a8b741b753f039c72537eea20e4d6aac55e914bbf0798fad81c08b4af54fb60f"
)
SOURCE_PRODUCER_AUDIT_SHA256 = (
    "a8b741b753f039c72537eea20e4d6aac55e914bbf0798fad81c08b4af54fb60f"
)
SOURCE_PRODUCER_RUNTIME_FILE_COUNT = 143
SOURCE_COLLECTOR_STATE_SHA256 = (
    "036cd0b09e8aad8e4ccc369c9d570797fa202241463b7942774565e34db0a3c0"
)
SOURCE_COLLECTOR_STATE_BYTES = 5056
SOURCE_COLLECTOR_SAMPLES = 73_537
SOURCE_NEXT_COLLECTOR_SAMPLE_INDEX = 73_538
SOURCE_COLLECTOR_SAMPLED_UNLINKED = 1
SOURCE_COLLECTOR_UNUSED_RESERVED = 125
SOURCE_RECORD_SHA256 = "6ccd041a577bf44237d34c3f425e2047e7d3eae7ada42f38ab5e81336b35b101"
SOURCE_JOURNAL_SHA256 = "327c1a3ca11c6c0cd0884477b48f3f17b974a5e05690a8a0bb6c636edd14e634"
SOURCE_COLLECTOR_STORAGE_SHA256 = (
    "1e537769362afd7dc3f274675966e860bab7624a676f783020ad30430a3a0cd7"
)
SOURCE_APPLIED_ACTOR = {
    "schema_version": 1,
    "actor_revision": 3678,
    "source_training_updates": 1323945,
    "source_transition_id": 1323977,
    "continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
    "filename": "actor-000000003678.bin",
    "payload_bytes": 50373,
    "payload_sha256": "9628784dcfbb22392567214765d5277f19cce45399549b1fa5f7b8ebf3d711a0",
    "created_unix_ns": 1792030289017647042,
    "serialization": "torch_actor_state_bytes_v1",
}
SOURCE_COMPONENT_SHA256 = {
    "learner": SOURCE_LEARNER_SHA256,
    "replay": "a1bd3ee284a2c429eee5556bf33ab6112e2e553f57cfdc166052019e601b043e",
    "protected_success_replay": (
        "ac0960df15c830df6fd362c17b1822d25893824c8c8ffb167ee48cf2f50f2f4f"
    ),
    "n_step_accumulator": (
        "9eebcd0376ca9077b6f4303686edcb9587af92432281766b384ddb5fc350aa02"
    ),
    "counters": "7f1eb08ac189768df9359200a31df3f25d55b67f3425b2c96dd8170f28510249",
    "achievements": "cf6e9a257c02ec4232df4fa8a483593739f14cc982e07939776a139fd61aa4bf",
    "lineage": "7d9cc39ca19a4f8dfa68298440b8dbda0664777e0d7145d72a64999abeaf3c70",
    "learner_gpu_generator_state": (
        "85a742c94fa9b50e49ab0c576378d07976783e5be5eb25ff9a42d64f9848af5e"
    ),
}

TARGET_EXPERIMENT = "tmrl-qrsac-target-entropy-v1"
TARGET_LINEAGE_ID = TARGET_EXPERIMENT + "-lineage-v1"
TARGET_CONFIG_NAME = "tmrl-train-qrsac-target-entropy-v1.toml"
TARGET_CONFIG_SHA256 = "ef809d4ad61622c8a7c60ec88138100956ad913cae74a584f51e6f70b2882fd1"
TARGET_IDENTITY_SHA256 = "87cf7ee555cb141f4f81b4561f150d016265d30a2e47e2f5b772ae51c007469e"
TARGET_ENTROPY = -2.0

_ADMISSION_KIND = "tmrl_qrsac_grouped_successor_bounded_continuation_admission_v1"
_PREFIX_AUDIT_KIND = "qrsac_grouped_successor_safety_stop_prefix_source_audit_v1"
_ROOT_REPLACED = frozenset(
    {"kind", "config", "continuation_identity", "lineage", "status", "parameter_change"}
)
_PRESERVED_SECTIONS = (
    "replay",
    "protected_success_replay",
    "n_step_accumulator",
    "counters",
    "achievements",
    "normalization",
    "environment_state",
    "distributed_runtime",
)


@dataclass(frozen=True, slots=True)
class _SourceEvidence:
    source_record: dict[str, Any]
    generator_state_bytes: bytes
    file_sha256: dict[str, str]
    producer_runtime_source_sha256: dict[str, str]


def _same(actual: Any, expected: Any, label: str) -> None:
    if state_digest(actual) != state_digest(expected):
        raise DistributedMigrationError(f"target-entropy {label} differs")


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise DistributedMigrationError(f"target-entropy {label} must be an object")
    return value


def _integer(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise DistributedMigrationError(f"target-entropy {label} must be an exact integer")
    return value


def _read_json(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    expected = _sha256(expected_sha256, label)
    if not path.is_file() or path.is_symlink():
        raise DistributedMigrationError(f"target-entropy {label} is not a regular file")
    before = _file_sha256(path)
    if before != expected:
        raise DistributedMigrationError(f"target-entropy {label} SHA-256 mismatch")
    try:
        raw = path.read_bytes()
        if not 1 <= len(raw) <= 64 * 1024 * 1024:
            raise DistributedMigrationError(f"target-entropy {label} size is invalid")
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DistributedMigrationError(f"target-entropy {label} is unreadable") from exc
    if type(value) is not dict:
        raise DistributedMigrationError(f"target-entropy {label} must contain an object")
    if _file_sha256(path) != before:
        raise DistributedMigrationError(f"target-entropy {label} changed while reading")
    return value


def _evidence_paths(root: Path, admission_path: Path) -> dict[str, tuple[Path, str]]:
    return {
        "source_admission": (admission_path, SOURCE_ADMISSION_SHA256),
        "source_prefix_audit": (root / SOURCE_PREFIX_AUDIT_RELATIVE, SOURCE_PREFIX_AUDIT_SHA256),
        "source_cold_restore": (root / SOURCE_COLD_RESTORE_RELATIVE, SOURCE_COLD_RESTORE_SHA256),
        "source_quality": (root / SOURCE_QUALITY_RELATIVE, SOURCE_QUALITY_SHA256),
        "source_selection": (root / SOURCE_SELECTION_RELATIVE, SOURCE_SELECTION_SHA256),
        "target_entropy_evidence": (
            root / TARGET_ENTROPY_EVIDENCE_RELATIVE,
            TARGET_ENTROPY_EVIDENCE_SHA256,
        ),
        "source_producer_audit": (
            root / SOURCE_PRODUCER_ARCHIVE_RELATIVE / "historical-audit.json",
            SOURCE_PRODUCER_AUDIT_SHA256,
        ),
    }


def _load_source_evidence(root: Path, admission_path: Path) -> _SourceEvidence:
    expected_admission = (root / SOURCE_ADMISSION_RELATIVE).resolve()
    if admission_path.resolve() != expected_admission:
        raise DistributedMigrationError("target-entropy exact source admission path required")
    paths = _evidence_paths(root, admission_path)
    content = {
        name: _read_json(path, digest, name) for name, (path, digest) in paths.items()
    }
    admission = content["source_admission"]
    if (
        admission.get("schema_version") != 3
        or admission.get("kind") != _ADMISSION_KIND
        or admission.get("source_profile") != SOURCE_PROFILE
        or admission.get("initial_preparation") is not None
        or admission.get("bounded_continuation_authorized") is not True
        or _mapping(admission.get("target"), "source admission target").get("session_tag")
        != SOURCE_ADMISSION_SESSION_TAG
    ):
        raise DistributedMigrationError("target-entropy source admission identity changed")
    source = _mapping(admission.get("source"), "source admission record")
    expected_source = {
        "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "core_sha256": SOURCE_CORE_SHA256,
        "actor_sha256": SOURCE_ACTOR_SHA256,
        "actor_optimizer_sha256": SOURCE_ACTOR_OPTIMIZER_SHA256,
        "config_sha256": SOURCE_CONFIG_SHA256,
        "bundle_sha256": SOURCE_BUNDLE_SHA256,
        "original_parent_checkpoint_sha256": SOURCE_PARENT_SHA256,
        "identity_sha256": SOURCE_IDENTITY_SHA256,
        "run_id": SOURCE_RUN_ID,
        "lineage_id": SOURCE_LINEAGE_ID,
        "transition_id": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "transition_sha256": SOURCE_TRANSITION_SHA256,
        "actor_revision": SOURCE_ACTOR_REVISION,
        "service_generation": SOURCE_SERVICE_GENERATION,
        "actual_sample_counter": SOURCE_COLLECTOR_SAMPLES,
        "generator_state_sha256": SOURCE_COLLECTOR_STATE_SHA256,
        "custody_final_sha256": SOURCE_RECORD_SHA256,
        "custody_physical_final_sha256": SOURCE_JOURNAL_SHA256,
        "custody_storage_sha256": SOURCE_COLLECTOR_STORAGE_SHA256,
        "sampled_unlinked_count": SOURCE_COLLECTOR_SAMPLED_UNLINKED,
        "unused_reserved_count": SOURCE_COLLECTOR_UNUSED_RESERVED,
        "unused_reservations_counted_as_actual_draws": False,
        "completed_window": False,
        "automatic_resume_authorized": False,
        "data_integrity_verified": True,
        "historical_neutral_verified": False,
        "historical_failure_preserved": True,
        "historical_failed_run_relabelled": False,
        "source_stop_reason": "error:UnsafeInputError",
        "source_audit_sha256": SOURCE_PREFIX_AUDIT_SHA256,
        "source_audit_kind": _PREFIX_AUDIT_KIND,
        "last_sampled_actor": SOURCE_APPLIED_ACTOR,
        "full_component_sha256": SOURCE_COMPONENT_SHA256,
    }
    for name, wanted in expected_source.items():
        _same(source.get(name), wanted, "source admission " + name)
    try:
        generator_bytes = base64.b64decode(source["generator_state_b64"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise DistributedMigrationError("target-entropy source collector state is invalid") from exc
    if (
        len(generator_bytes) != SOURCE_COLLECTOR_STATE_BYTES
        or hashlib.sha256(generator_bytes).hexdigest() != SOURCE_COLLECTOR_STATE_SHA256
    ):
        raise DistributedMigrationError("target-entropy source collector state changed")

    audit = content["source_prefix_audit"]
    prefix = _mapping(audit.get("prefix"), "source prefix boundary")
    audit_expected = {
        "kind": _PREFIX_AUDIT_KIND,
        "schema_version": 1,
        "ok": True,
        "status": "passed",
        "production_mode": "GroupedSuccessorSafetyStopPrefixSource",
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "automatic_resume_authorized": False,
        "completed_window": False,
        "historical_failed_run_relabelled": False,
        "historical_post_close_artifact_present": False,
        "historical_post_close_neutral_verified": False,
        "fresh_current_neutral_claimed_as_historical": False,
        "final_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "final_core_state_sha256": SOURCE_CORE_SHA256,
        "final_actor_sha256": SOURCE_ACTOR_SHA256,
        "ending_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "ending_training_updates": SOURCE_TRAINING_UPDATES,
    }
    for name, wanted in audit_expected.items():
        _same(audit.get(name), wanted, "source prefix audit " + name)
    prefix_expected = {
        "completed_window": False,
        "final_actual_sample_counter": SOURCE_COLLECTOR_SAMPLES,
        "final_transition_id": SOURCE_ENVIRONMENT_STEPS,
        "final_training_updates": SOURCE_TRAINING_UPDATES,
        "sample_count": 18_515,
        "transition_count": 18_514,
        "link_count": 18_514,
        "sampled_unlinked_count": SOURCE_COLLECTOR_SAMPLED_UNLINKED,
        "unlinked_samples_are_final_tail_only": True,
        "unlinked_tail_sample_index": SOURCE_COLLECTOR_SAMPLES,
        "actual_cursor_not_rewound": True,
    }
    for name, wanted in prefix_expected.items():
        _same(prefix.get(name), wanted, "source prefix " + name)
    checkpoint_evidence = _mapping(
        _mapping(audit.get("evidence"), "source audit evidence").get("checkpoint"),
        "source checkpoint evidence",
    )
    _same(checkpoint_evidence.get("clean_stop_reason"), "error:UnsafeInputError", "clean stop")
    _same(
        checkpoint_evidence.get("full_component_sha256"),
        SOURCE_COMPONENT_SHA256,
        "source component digests",
    )

    cold = content["source_cold_restore"]
    for name, wanted in {
        "kind": "tmrl_quiescent_strict_full_cold_restore_proof_v1",
        "schema_version": 1,
        "ok": True,
        "continuation_authorized": False,
        "new_updates": 0,
        "no_new_preparation": True,
        "checkpoint_sha256_before": SOURCE_CHECKPOINT_SHA256,
        "checkpoint_sha256_after": SOURCE_CHECKPOINT_SHA256,
        "core_state_sha256": SOURCE_CORE_SHA256,
        "actual_restored_core_state_sha256": SOURCE_CORE_SHA256,
        "actor_sha256": SOURCE_ACTOR_SHA256,
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "source_audit_sha256": SOURCE_PREFIX_AUDIT_SHA256,
    }.items():
        _same(cold.get(name), wanted, "cold restore " + name)

    quality = content["source_quality"]
    for name, wanted in {
        "kind": "tmrl_qrsac_safety_stop_prefix_counterbalanced_quality_v1",
        "schema_version": 1,
        "diagnostic_only": True,
        "promotable": False,
        "promotion_authorized": False,
        "continuation_authorized": False,
        "automatic_resume_authorized": False,
        "stable_pointer_mutated": False,
        "champion_pointer_mutated": False,
        "partial_candidate_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
    }.items():
        _same(quality.get(name), wanted, "source quality " + name)
    _same(
        quality.get("eligible_for_new_bounded_diagnostic_continuation"),
        True,
        "source quality eligibility",
    )

    selection = content["source_selection"]
    for name, wanted in {
        "kind": "tmrl_frozen_source_checkpoint_selection_result_v1",
        "schema_version": 1,
        "status": "completed",
        "selected_source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_for_new_isolated_branch_only": True,
        "all16healthy_finishes": True,
        "stable_pointer_mutated": False,
        "candidate_promoted": False,
        "migration_or_training_started": False,
        "goal_achieved": False,
    }.items():
        _same(selection.get(name), wanted, "source selection " + name)

    entropy = content["target_entropy_evidence"]
    for name, wanted in {
        "kind": "tmrl_saved_alpha_adam_readonly_scalar_check_v1",
        "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "checkpoint_file_unchanged": True,
        "new_updates": 0,
        "models_constructed": 0,
        "optimizer_constructions": 0,
        "live_connections": 0,
    }.items():
        _same(entropy.get(name), wanted, "target entropy evidence " + name)

    producer = content["source_producer_audit"]
    for name, wanted in {
        "kind": "qrsac_grouped_successor_continuation_audit_v1",
        "schema_version": 2,
        "admission_sha256": SOURCE_ADMISSION_SHA256,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_profile": SOURCE_PROFILE,
    }.items():
        _same(producer.get(name), wanted, "historical source consumer " + name)
    runtime = _mapping(producer.get("runtime_source_sha256"), "producer runtime closure")
    if len(runtime) != SOURCE_PRODUCER_RUNTIME_FILE_COUNT:
        raise DistributedMigrationError("target-entropy producer runtime closure count changed")
    archive_root = root / SOURCE_PRODUCER_ARCHIVE_RELATIVE
    if not archive_root.is_dir() or archive_root.is_symlink():
        raise DistributedMigrationError("target-entropy historical producer archive is invalid")
    for relative, digest in runtime.items():
        if type(relative) is not str or not relative or "\\" in relative:
            raise DistributedMigrationError("target-entropy historical producer path is invalid")
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise DistributedMigrationError("target-entropy historical producer path escapes")
        path = archive_root / candidate
        if not path.is_file() or path.is_symlink() or _file_sha256(path) != _sha256(
            digest, "historical producer digest"
        ):
            raise DistributedMigrationError(
                "target-entropy historical producer bytes changed: " + relative
            )
    observed = {name: _file_sha256(path) for name, (path, _) in paths.items()}
    if observed != {name: digest for name, (_, digest) in paths.items()}:
        raise DistributedMigrationError("target-entropy source evidence changed while reading")
    return _SourceEvidence(
        source_record=copy.deepcopy(source),
        generator_state_bytes=generator_bytes,
        file_sha256=observed,
        producer_runtime_source_sha256=dict(runtime),
    )


def _collector_rng_tensor(evidence: _SourceEvidence) -> Any:
    torch = _torch()
    state = torch.frombuffer(bytearray(evidence.generator_state_bytes), dtype=torch.uint8).clone()
    probe = torch.Generator(device="cpu")
    try:
        probe.set_state(state.clone())
    except (RuntimeError, TypeError, ValueError) as exc:
        raise DistributedMigrationError("target-entropy collector RNG state is unusable") from exc
    return state


def verify_source_collector_rng(*, project_root: str | Path | None = None) -> Any:
    """Return the authenticated advanced c78 collector state without drawing or writing."""
    root = (
        Path(__file__).resolve().parents[2]
        if project_root is None
        else Path(project_root).expanduser().resolve()
    )
    admission = (root / SOURCE_ADMISSION_RELATIVE).resolve()
    evidence = _load_source_evidence(root, admission)
    result = _collector_rng_tensor(evidence)
    if hashlib.sha256(_torch_rng_bytes(result)).hexdigest() != SOURCE_COLLECTOR_STATE_SHA256:
        raise DistributedMigrationError("target-entropy collector RNG verification changed state")
    return result


def _validate_source(source: dict[str, Any]) -> None:
    if SOURCE_PAYLOAD_SHA256.startswith("__"):
        raise DistributedMigrationError("target-entropy compiled source payload pin is unfinished")
    _same(state_digest(source), SOURCE_PAYLOAD_SHA256, "whole reconstructed c78 FULL source")
    _same(source.get("kind"), "distributed_final", "source checkpoint kind")
    _same(source.get("schema_version"), 2, "source checkpoint schema")
    _same(source.get("effective_device"), "cuda:0", "source device")
    identity = _mapping(source.get("continuation_identity"), "source identity")
    _validate_identity(identity, "target-entropy source identity")
    _same(identity.get("sha256"), SOURCE_IDENTITY_SHA256, "source identity digest")
    _same(state_digest(source.get("learner")), SOURCE_LEARNER_SHA256, "source learner")
    learner = _mapping(source.get("learner"), "source learner")
    _same(state_digest(learner.get("actor")), SOURCE_ACTOR_SHA256, "source actor")
    _same(
        state_digest(learner.get("actor_optimizer")),
        SOURCE_ACTOR_OPTIMIZER_SHA256,
        "source actor optimizer",
    )
    for name, expected in SOURCE_COMPONENT_SHA256.items():
        value = (
            _mapping(source.get("distributed_runtime"), "source runtime").get(
                "learner_gpu_generator_state"
            )
            if name == "learner_gpu_generator_state"
            else source.get(name)
        )
        _same(state_digest(value), expected, "source component " + name)
    counters = _mapping(source.get("counters"), "source counters")
    _same(counters.get("environment_steps"), SOURCE_ENVIRONMENT_STEPS, "source env count")
    _same(counters.get("training_updates"), SOURCE_TRAINING_UPDATES, "source update count")
    runtime = _mapping(source.get("distributed_runtime"), "source runtime")
    _same(runtime.get("transition_sha256"), SOURCE_TRANSITION_SHA256, "source chain")
    _same(runtime.get("core_state_sha256"), SOURCE_CORE_SHA256, "source core")
    _same(runtime.get("service_generation"), SOURCE_SERVICE_GENERATION, "source service")
    _same(learner.get("observation_dim"), 106, "source observation width")
    _same(_mapping(learner.get("config"), "source learner config").get("target_entropy"),
          "auto", "source target entropy")
    _same(_mapping(source.get("n_step_accumulator"), "source n-step").get("pending"), [],
          "source clean n-step tail")
    _same(
        _normalized_continuation_config(_mapping(source.get("config"), "source config")),
        identity.get("config"),
        "source configuration identity",
    )


def _validate_target(
    source: dict[str, Any], snapshot: dict[str, Any], identity: dict[str, Any]
) -> None:
    _validate_identity(identity, "target-entropy target identity")
    _same(identity.get("sha256"), TARGET_IDENTITY_SHA256, "target identity")
    expected = copy.deepcopy(_mapping(source.get("config"), "source configuration"))
    expected["source_path"] = snapshot["source_path"]
    expected["experiment"]["name"] = TARGET_EXPERIMENT
    expected["checkpoint"]["root"] = "checkpoints/" + TARGET_EXPERIMENT
    expected["metrics"]["root"] = "runs/" + TARGET_EXPERIMENT
    expected["algorithm"]["target_entropy"] = TARGET_ENTROPY
    _same(snapshot, expected, "entropy-only configuration/ownership")
    source_identity = copy.deepcopy(_mapping(source["continuation_identity"], "source identity"))
    source_identity.pop("sha256")
    source_identity["config"]["algorithm"]["target_entropy"] = TARGET_ENTROPY
    observed_identity = copy.deepcopy(identity)
    observed_identity.pop("sha256")
    _same(observed_identity, source_identity, "exact target semantics")
    _same(
        _normalized_continuation_config(snapshot),
        identity.get("config"),
        "target config identity",
    )
    expected_learner_config = copy.deepcopy(_mapping(source["learner"]["config"], "learner config"))
    expected_learner_config["target_entropy"] = TARGET_ENTROPY
    _same(
        normalized_algorithm_config(snapshot["algorithm"]),
        expected_learner_config,
        "target learner algorithm configuration",
    )


def _streams(source: dict[str, Any], collector_state: Any) -> tuple[Any, Any]:
    runtime = _mapping(source.get("distributed_runtime"), "source distributed runtime")
    learner = _preserve_distributed_rng_stream(
        _mapping(runtime.get("learner_gpu_rng_derivation"), "learner RNG derivation"),
        runtime.get("learner_gpu_generator_state"),
        domain="learner_gpu",
        target_state_semantics=LEARNER_GPU_EXACT_STATE_SEMANTICS,
    )
    collector = _preserve_distributed_rng_stream(
        _mapping(runtime.get("collector_action_rng_derivation"), "collector RNG derivation"),
        collector_state,
        domain="collector_action",
        target_state_semantics=COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    )
    _same(
        collector.reference_cpu_state_sha256,
        SOURCE_COLLECTOR_STATE_SHA256,
        "advanced collector state",
    )
    _same(
        len(_torch_rng_bytes(collector.reference_cpu_state)),
        SOURCE_COLLECTOR_STATE_BYTES,
        "collector state bytes",
    )
    return learner, collector


def _branch(source: dict[str, Any], learner_rng: Any, collector_rng: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": TARGET_ENTROPY_BRANCH_KIND,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "diagnostic_only": True,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "target_lineage_id": TARGET_LINEAGE_ID,
        "source_kind": "distributed_final",
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_core_state_sha256": SOURCE_CORE_SHA256,
        "source_actor_sha256": SOURCE_ACTOR_SHA256,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "initial_transition_chain_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_IDENTITY_SHA256,
        "target_continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "config_changes": {
            "algorithm.target_entropy": {"from": "auto", "to": TARGET_ENTROPY}
        },
        "actor_freeze_restarted": False,
        "additional_adaptation_freeze_updates": 0,
        "optimizer_reset": False,
        "alpha_reset": False,
        "fresh_replay": False,
        "fresh_rng_streams": False,
        "offline_actor_preparation_reapplied": False,
        "source_admission_reused_as_launch_authority": False,
        "source_distributed_runtime_is_historical_custody": True,
        "new_transport_namespace": "target_identity_anchored_at_exact_source_chain",
        "target_initial_actor_revision": 0,
        "source_evidence": {
            "source_admission_sha256": SOURCE_ADMISSION_SHA256,
            "source_prefix_audit_sha256": SOURCE_PREFIX_AUDIT_SHA256,
            "source_cold_restore_sha256": SOURCE_COLD_RESTORE_SHA256,
            "source_quality_sha256": SOURCE_QUALITY_SHA256,
            "source_selection_sha256": SOURCE_SELECTION_SHA256,
            "target_entropy_evidence_sha256": TARGET_ENTROPY_EVIDENCE_SHA256,
            "source_producer_audit_sha256": SOURCE_PRODUCER_AUDIT_SHA256,
            "historical_failed_supervisor_preserved": True,
            "historical_neutral_verified": False,
            "completed_25000_window_claimed": False,
        },
        "state_preservation": {
            "actor": True,
            "actor_optimizer": True,
            "critic": True,
            "target_critic": True,
            "critic_optimizer": True,
            "log_alpha": True,
            "alpha_optimizer": True,
            "replay": True,
            "protected_replay": True,
            "n_step_accumulator": True,
            "counters": True,
            "achievements": True,
            "normalization": True,
            "environment_boundary": True,
            "replay_rng": True,
            "learner_gpu_rng": True,
            "collector_action_rng": True,
        },
        "rng_preservation": {
            "method": RNG_STATE_PRESERVATION,
            "learner_gpu_state_sha256": learner_rng.reference_cpu_state_sha256,
            "collector_action_state_sha256": collector_rng.reference_cpu_state_sha256,
            "source_admission_sha256": SOURCE_ADMISSION_SHA256,
            "source_audit_sha256": SOURCE_PREFIX_AUDIT_SHA256,
            "source_collector_rng_record_sha256": SOURCE_RECORD_SHA256,
            "source_collector_rng_journal_sha256": SOURCE_JOURNAL_SHA256,
            "source_collector_rng_storage_sha256": SOURCE_COLLECTOR_STORAGE_SHA256,
            "source_collector_rng_sample_count": SOURCE_COLLECTOR_SAMPLES,
            "source_collector_sampled_unlinked_count": SOURCE_COLLECTOR_SAMPLED_UNLINKED,
            "source_collector_unused_reserved_count": SOURCE_COLLECTOR_UNUSED_RESERVED,
            "next_collector_sample_index": SOURCE_NEXT_COLLECTOR_SAMPLE_INDEX,
            "source_collector_applied_actor": copy.deepcopy(SOURCE_APPLIED_ACTOR),
            "unlinked_tail_reinterpreted_as_transition": False,
            "unused_reservations_counted_as_draws": False,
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
                "target_entropy_branch": copy.deepcopy(branch),
            },
            "status": {"stopped_reason": "target_entropy_bootstrap", "interrupted": False},
            "parameter_change": copy.deepcopy(branch),
        }
    )
    target["learner"]["config"]["target_entropy"] = TARGET_ENTROPY
    return target


def _source_projection(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    replaced = _mapping(bundle.provenance.get("source_replaced_state"), "source replacements")
    if set(replaced) != {"root", "learner_config"}:
        raise DistributedMigrationError("target-entropy source replacement sections changed")
    root = _mapping(replaced.get("root"), "source root replacements")
    if set(root) != _ROOT_REPLACED:
        raise DistributedMigrationError("target-entropy source replacement fields changed")
    source = copy.deepcopy(bundle.migrated_checkpoint)
    source.update(copy.deepcopy(root))
    source["learner"]["config"] = copy.deepcopy(
        _mapping(replaced.get("learner_config"), "source learner configuration")
    )
    _validate_source(source)
    return source


def _integrity(source: dict[str, Any], migrated: dict[str, Any]) -> dict[str, str]:
    learner_names = (
        "actor",
        "actor_optimizer",
        "critic",
        "target_critic",
        "critic_optimizer",
        "log_alpha",
        "alpha_optimizer",
        "numpy_random_state",
        "python_random_state",
        "torch_random_state",
        "policy_guard",
    )
    result = {
        "source_payload_sha256": state_digest(source),
        "migrated_payload_sha256": state_digest(migrated),
        "source_learner_sha256": state_digest(source["learner"]),
        "migrated_learner_sha256": state_digest(migrated["learner"]),
        **{f"source_{key}_sha256": state_digest(source[key]) for key in _PRESERVED_SECTIONS},
        **{f"migrated_{key}_sha256": state_digest(migrated[key]) for key in _PRESERVED_SECTIONS},
    }
    for name in learner_names:
        result[f"source_learner_{name}_sha256"] = state_digest(source["learner"][name])
        result[f"migrated_learner_{name}_sha256"] = state_digest(migrated["learner"][name])
    return result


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
            "learner_config": copy.deepcopy(source["learner"]["config"]),
        },
    }


def validate_qrsac_target_entropy_bundle(bundle: DistributedMigrationBundle) -> None:
    try:
        if (
            type(bundle) is not DistributedMigrationBundle
            or bundle.kind != TARGET_ENTROPY_BRANCH_KIND
        ):
            raise DistributedMigrationError("target-entropy bundle kind/type mismatch")
        source = _source_projection(bundle)
        _same(
            bundle.source_continuation_identity,
            source["continuation_identity"],
            "source identity",
        )
        snapshot = _mapping(bundle.migrated_checkpoint.get("config"), "target configuration")
        _validate_target(source, snapshot, bundle.distributed_continuation_identity)
        if PureWindowsPath(snapshot["source_path"]).name != TARGET_CONFIG_NAME:
            raise DistributedMigrationError("target-entropy target config filename changed")
        parent_path = bundle.provenance.get("parent_checkpoint_path")
        if type(parent_path) is not str or not parent_path:
            raise DistributedMigrationError("target-entropy source path missing")
        learner_rng, collector_rng = _streams(
            source, bundle.collector_action_rng.reference_cpu_state
        )
        _validate_rng_stream(bundle.learner_gpu_rng, learner_rng)
        _validate_rng_stream(bundle.collector_action_rng, collector_rng)
        branch = _branch(source, learner_rng, collector_rng)
        _same(bundle.provenance, _provenance(source, snapshot, branch, parent_path), "provenance")
        expected = _bootstrap(source, snapshot, bundle.distributed_continuation_identity, branch)
        _same(bundle.migrated_checkpoint, expected, "whole entropy-only target")
        _same(bundle.integrity, _integrity(source, expected), "public integrity")
        for name in _PRESERVED_SECTIONS:
            _same(source[name], expected[name], "preserved " + name)
        for name in (
            "actor",
            "actor_optimizer",
            "critic",
            "target_critic",
            "critic_optimizer",
            "log_alpha",
            "alpha_optimizer",
            "numpy_random_state",
            "python_random_state",
            "torch_random_state",
            "policy_guard",
        ):
            _same(source["learner"][name], expected["learner"][name], "preserved learner " + name)
    except DistributedMigrationError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DistributedMigrationError("target-entropy bundle cannot be validated") from exc


def create_qrsac_target_entropy_migration(
    source_admission_path: str | Path,
    source_checkpoint_path: str | Path,
    *,
    expected_source_admission_sha256: str,
    expected_source_checkpoint_sha256: str,
    target_config: ProjectConfig,
    trust_exact_source_evidence: bool = False,
) -> DistributedMigrationBundle:
    """Strict c78 admission; return an in-memory bundle and never publish or launch."""
    if trust_exact_source_evidence is not True or (
        _sha256(expected_source_admission_sha256, "target-entropy source admission")
        != SOURCE_ADMISSION_SHA256
        or _sha256(expected_source_checkpoint_sha256, "target-entropy source checkpoint")
        != SOURCE_CHECKPOINT_SHA256
    ):
        raise DistributedMigrationError("target-entropy requires explicit exact c78 source trust")
    root = Path(__file__).resolve().parents[2]
    admission_path = Path(source_admission_path).expanduser().resolve()
    source_path = Path(source_checkpoint_path).expanduser().resolve()
    config_path = target_config.source_path.resolve()
    if config_path.name != TARGET_CONFIG_NAME:
        raise DistributedMigrationError("target-entropy target config filename changed")
    fixed = {
        "source_checkpoint": (source_path, SOURCE_CHECKPOINT_SHA256),
        "target_config": (config_path, TARGET_CONFIG_SHA256),
        "source_config": (root / SOURCE_CONFIG_RELATIVE, SOURCE_CONFIG_SHA256),
        "source_bundle": (root / SOURCE_BUNDLE_RELATIVE, SOURCE_BUNDLE_SHA256),
    }

    def verify_fixed() -> dict[str, str]:
        observed: dict[str, str] = {}
        for name, (path, expected) in fixed.items():
            if not path.is_file() or path.is_symlink():
                raise DistributedMigrationError(f"target-entropy {name} is not a regular file")
            digest = _file_sha256(path)
            if digest != expected:
                raise DistributedMigrationError(f"target-entropy {name} physical pin changed")
            observed[name] = digest
        return observed

    fixed_before = verify_fixed()
    evidence = _load_source_evidence(root, admission_path)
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
    for actual, expected, label in (
        (resumed.source_sha256, SOURCE_CHECKPOINT_SHA256, "strict checkpoint"),
        (resumed.core_state_sha256, SOURCE_CORE_SHA256, "strict core"),
        (resumed.environment_steps, SOURCE_ENVIRONMENT_STEPS, "strict environment counter"),
        (resumed.training_updates, SOURCE_TRAINING_UPDATES, "strict update counter"),
        (resumed.transition_sha256, SOURCE_TRANSITION_SHA256, "strict transition chain"),
        (resumed.actor_revision, SOURCE_ACTOR_REVISION, "strict actor revision"),
        (resumed.prior_service_generation, SOURCE_SERVICE_GENERATION, "strict service generation"),
        (resumed.clean_stop_reason, "error:UnsafeInputError", "truthful safety stop"),
    ):
        _same(actual, expected, label)
    source = _mapping(resumed.payload, "strict c78 FULL payload")
    _validate_source(source)
    snapshot = config_summary(target_config)
    identity = _continuation_identity(target_config, observation_dim=106)
    _validate_target(source, snapshot, identity)
    collector_state = _collector_rng_tensor(evidence)
    learner_rng, collector_rng = _streams(source, collector_state)
    branch = _branch(source, learner_rng, collector_rng)
    migrated = _bootstrap(source, snapshot, identity, branch)
    bundle = DistributedMigrationBundle(
        kind=TARGET_ENTROPY_BRANCH_KIND,
        provenance=_provenance(source, snapshot, branch, str(source_path)),
        source_continuation_identity=copy.deepcopy(source["continuation_identity"]),
        distributed_continuation_identity=identity,
        migrated_checkpoint=migrated,
        integrity=_integrity(source, migrated),
        learner_gpu_rng=learner_rng,
        collector_action_rng=collector_rng,
    )
    validate_qrsac_target_entropy_bundle(bundle)
    if verify_fixed() != fixed_before:
        raise DistributedMigrationError("target-entropy fixed inputs changed during migration")
    after = _load_source_evidence(root, admission_path)
    if (
        after.file_sha256 != evidence.file_sha256
        or after.producer_runtime_source_sha256 != evidence.producer_runtime_source_sha256
        or after.generator_state_bytes != evidence.generator_state_bytes
        or after.source_record != evidence.source_record
    ):
        raise DistributedMigrationError("target-entropy source evidence changed during migration")
    return bundle
