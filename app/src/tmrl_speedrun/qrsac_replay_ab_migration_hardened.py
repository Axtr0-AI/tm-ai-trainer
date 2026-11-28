"""Fail-closed provenance and common-state pins for replay A/B migrations.

The base implementation constructs the paired migration and performs structural replay of
the shared archive.  This layer binds that construction to the exact immutable source files,
canonical archive bytes, RNG streams, and declarations, preventing a self-consistent paired
tamper from passing merely because both arms were changed in the same way.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_migration import (
    COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    LEARNER_GPU_EXACT_STATE_SEMANTICS,
    RNG_STATE_PRESERVATION,
    DistributedMigrationBundle,
    _file_sha256,
    _torch_rng_bytes,
    state_digest,
)
from tmrl_speedrun.elite_replay import elite_state_digest
from tmrl_speedrun.qrsac_replay_ab_migration import (
    CONTROL_ARM,
    SOURCE_COLLECTOR_JOURNAL_SHA256,
    SOURCE_COLLECTOR_RECORD_SHA256,
    SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_COLLECTOR_STATE_BYTES,
    SOURCE_COLLECTOR_STATE_SHA256,
    SOURCE_LEARNER_GPU_STATE_BYTES,
    SOURCE_LEARNER_GPU_STATE_SHA256,
    SOURCE_MAIN_REPLAY_RNG_SHA256,
    SOURCE_MIGRATION_BUNDLE_SHA256,
    SOURCE_PROTECTED_REPLAY_RNG_SHA256,
    TREATMENT_ARM,
    ReplayABArmSpec,
    ReplayABMigrationError,
    ReplayABMigrationPair,
)
from tmrl_speedrun.qrsac_replay_ab_migration_impl import (
    create_qrsac_speed_vnext_replay_ab_pair as _create_pair,
)
from tmrl_speedrun.qrsac_replay_ab_migration_impl import (
    validate_qrsac_speed_vnext_replay_ab_bundle as _validate_bundle,
)
from tmrl_speedrun.qrsac_replay_ab_migration_impl import (
    validate_qrsac_speed_vnext_replay_ab_pair as _validate_pair,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS

SOURCE_CONFIG_SHA256 = (
    "1bf941d4b8a75b30e41293b9775e73b70c93769fd5c687e63bd187fc73aed2aa"
)
SOURCE_MIGRATION_REPORT_SHA256 = (
    "45da4ae1b99ca3caa6627078efa08068c74eb388cd5570ab862504d7c9c74600"
)
SOURCE_CONFIG_RELATIVE_PATH = "configs/tmrl-train-qrsac-speed-vnext.toml"
SOURCE_MIGRATION_REPORT_RELATIVE_PATH = (
    "dist/gpu/qrsac-speed-vnext/branch-migration-qrsac-speed-vnext-report.json"
)
SOURCE_COLLECTOR_JOURNAL_RELATIVE_PATH = (
    "dist/gpu/qrsac-speed-vnext/"
    "windows-collector-speed-vnext-vnext-smoke-20260827-2131-a7c4/"
    "collector-rng/collector-rng-v2.bin"
)
SOURCE_CHECKPOINT_LINUX_PATH = (
    "/home/user/tmrl-runs/qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4/"
    "checkpoints/learner-000001245477-000001245445-final.pt"
)
CONTROL_CONFIG_RELATIVE_PATH = (
    "configs/tmrl-train-qrsac-speed-vnext-fifo-control.toml"
)
TREATMENT_CONFIG_RELATIVE_PATH = (
    "configs/tmrl-train-qrsac-speed-vnext-elite-replay-v1.toml"
)
SOURCE_LEARNER_CPU_TORCH_RNG_SHA256 = (
    "1dc91c5c9666cd76a417a47e8898058c52793a310171f5399bbdaa8877334ae9"
)
SOURCE_LEARNER_CPU_TORCH_RNG_BYTES = 5_056
SOURCE_BEHAVIORAL_CORE_SHA256 = (
    "181b5909af7f24c6edf0e6d93924583ebd1590b4212d0d5dc61be584ed8890ea"
)
CANONICAL_ARCHIVE_INNER_SHA256 = (
    "6e47a7208290d28e8515035a2762990d8cc53fc422c985baddead309c62239fd"
)
CANONICAL_ARCHIVE_FULL_SHA256 = (
    "425a07067691c7569aa80858c4179f1da4870e6dbe921504903ee4f012b0b844"
)
CANONICAL_ARCHIVE_STATE_SHA256 = (
    "f739e293aa5b3f5d7ebc44d75364cc0178d2b9d94b5d11027771a41072cc3477"
)
CANONICAL_ARCHIVE_REPLAY_SHA256 = (
    "31217ba7c24a6b746c422b211c73832eff697b7c8e56b54bcac7b29a14960038"
)
CANONICAL_ARCHIVE_DATA_SHA256 = (
    "1849fd8d56cb5d14a1b23de6bf607b6efe75870673f8ca53b6c6561b5216d800"
)
CANONICAL_ARCHIVE_RAW_EPISODES_SHA256 = (
    "23e7a11af229485c366ea402d3e180f67117566dbbbdd9b9568d93a11ff1f4b4"
)
CANONICAL_SOURCE_MAIN_EQUALITY_SHA256 = (
    "d6545b474438d4160b85987f4581b0eaf9e7ab9791281062579ce57c20b07832"
)
CANONICAL_RAW_EPISODE_SHA256 = (
    "d90fd14afc4f3700a1626806d87168590bb9f4ed8f8494bac812c57ee590c446",
    "25d37783264ae171266082aea84b8173b997dd7a61bfda61a668c435d63a69e1",
    "a043087d090c8633b80f16f9038578ff6666560169ea0a4cf96f11802223d6bd",
)
CANONICAL_DERIVED_EPISODE_SHA256 = (
    "fcf5a68b0e00d59e2f21d0fbfbeb8cfda792e9e62dd8085ba0210604a1322062",
    "58a18ee9a4fe172f62d480383e172fb3430120a7cad5fe1cda863d7c3970d740",
    "5055eb8fc7889dd316f274ee928a7676260f0b08b224d9d2c6358d35a003d5b2",
)
EXPECTED_MAP_UID_FINGERPRINT = 8_943_129
EXPECTED_OBSERVATION_DIM = 106
EXPECTED_ACTION_DIM = 3
EXPECTED_COMPONENT_NAMES = REWARD_COMPONENTS
EXPECTED_TOP_K = 8
EXPECTED_ACTOR_REVISION = 249
EXPECTED_ACTOR_SOURCE_TRANSITION = 1_245_473
EXPECTED_ACTOR_SOURCE_UPDATES = 1_245_441
EXPECTED_LEARNER_SEED = 4_559_460_007_089_800_283
EXPECTED_LEARNER_DERIVATION_SHA256 = (
    "d6bcf0359dd0fb2ad05083340f4bd9425e280250d6c771e78c0940107ab4b2d4"
)
EXPECTED_COLLECTOR_SEED = 6_704_173_101_772_707_861
EXPECTED_COLLECTOR_DERIVATION_SHA256 = (
    "a7f598d1271152141986d5505eaf9c11a1f91712f849049fdf6570c10d455676"
)

_SOURCE_ROOT_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "training_source",
        "effective_device",
        "config",
        "continuation_identity",
        "lineage",
        "learner",
        "replay",
        "normalization",
        "environment_state",
        "counters",
        "achievements",
        "status",
        "parameter_change",
        "distributed_runtime",
        "protected_success_replay",
        "n_step_accumulator",
    }
)
_EXTRA_BRANCH_FIELDS = frozenset(
    {
        "source_config_path",
        "source_config_sha256",
        "source_migration_report_path",
        "source_migration_report_sha256",
    }
)
_RNG_FIELDS = frozenset(
    {
        "method",
        "learner_gpu_state_sha256",
        "collector_action_state_sha256",
        "main_replay_rng_state_sha256",
        "protected_replay_rng_state_sha256",
        "protected_sampler_rng_state_sha256",
        "sampler_rng_provenance",
        "source_migration_bundle_sha256",
        "source_collector_rng_journal_path",
        "source_collector_rng_journal_sha256",
        "source_collector_rng_record_sha256",
        "source_collector_rng_sample_count",
        "source_collector_required_actor_revision",
        "source_collector_applied_actor",
    }
)


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ReplayABMigrationError(f"{context} must be an object")
    return dict(value)


def _branch(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    return _mapping(bundle.provenance.get("branch"), "hardened replay A/B branch")


def _arm(bundle: DistributedMigrationBundle) -> ReplayABArmSpec:
    name = _branch(bundle).get("arm")
    if name == CONTROL_ARM.arm:
        return CONTROL_ARM
    if name == TREATMENT_ARM.arm:
        return TREATMENT_ARM
    raise ReplayABMigrationError("hardened replay A/B arm is invalid")


def _legacy_shape(bundle: DistributedMigrationBundle) -> DistributedMigrationBundle:
    state = copy.deepcopy(bundle.to_state_dict())
    raw_branch = state["provenance"]["branch"]
    for name in _EXTRA_BRANCH_FIELDS:
        raw_branch.pop(name, None)
    return DistributedMigrationBundle.from_state_dict(state)


def _common_config_adaptation() -> dict[str, Any]:
    return {
        "checkpoint.evaluation_gate_relative_steps": {
            "from": [],
            "to": [0, 5_000, 10_000, 25_000],
        },
        "protected_replay.archive_schema": {
            "from": "protected_success_replay_v1",
            "to": "episode_success_replay_v4_n_step",
        },
        "protected_replay.top_k_episodes": {
            "from": "implicit_not_applicable",
            "to": EXPECTED_TOP_K,
        },
    }


def _return_semantics() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "complete_episode_n_step_v1",
        "n_step": 5,
        "gamma": 0.999,
        "component_names": list(REWARD_COMPONENTS),
        "reward_accumulation": "python_float_left_to_right_then_float32",
        "boundary_rule": "complete_episode_no_crossing_terminal_tail",
    }


def _archive_adaptation() -> dict[str, Any]:
    return {
        "source_rows_imported": 3_220,
        "episode_ids": [
            "tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4:1241557",
            "tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4:1242617",
            "tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4:1243697",
        ],
        "chronological_finish_times_ms": [54_550, 53_830, 54_350],
        "chronological_episode_lengths": [1_080, 1_060, 1_080],
        "physical_layout": (
            "chronological_raw_authenticated_plus_derived_n_step_episodes_v1"
        ),
        "history_replay_valid_under": [
            "fifo_success_v1",
            "elite_top_k_success_v1",
        ],
        "archive_state_sha256": CANONICAL_ARCHIVE_FULL_SHA256,
        "archive_schema_version": 4,
        "return_semantics": _return_semantics(),
        "raw_authenticated_episode_content_sha256": list(
            CANONICAL_RAW_EPISODE_SHA256
        ),
        "derived_n_step_episode_content_sha256": list(
            CANONICAL_DERIVED_EPISODE_SHA256
        ),
        "derived_archive_equals_source_main_replay": True,
        "derived_archive_source_main_equality_sha256": (
            CANONICAL_SOURCE_MAIN_EQUALITY_SHA256
        ),
        "legacy_transition_records_rewritten": False,
        "unattested_53450_imported": False,
    }


def _optimizer_reset() -> dict[str, Any]:
    return {
        "actor_optimizer": False,
        "critic_optimizer": False,
        "alpha_optimizer": False,
        "log_alpha_preserved": True,
    }


def _validate_source_paths(branch: Mapping[str, Any]) -> None:
    config_path_raw = branch.get("source_config_path")
    report_path_raw = branch.get("source_migration_report_path")
    if (
        config_path_raw != SOURCE_CONFIG_RELATIVE_PATH
        or report_path_raw != SOURCE_MIGRATION_REPORT_RELATIVE_PATH
        or branch.get("source_config_sha256") != SOURCE_CONFIG_SHA256
        or branch.get("source_migration_report_sha256")
        != SOURCE_MIGRATION_REPORT_SHA256
    ):
        raise ReplayABMigrationError("source config/report provenance mismatch")


def _validate_protocol_identity(bundle: DistributedMigrationBundle) -> None:
    identity = _mapping(
        bundle.distributed_continuation_identity, "hardened target identity"
    )
    config = _mapping(identity.get("config"), "hardened target config")
    progress = _mapping(config.get("progress"), "hardened progress config")
    replay = _mapping(config.get("replay"), "hardened replay config")
    algorithm = _mapping(config.get("algorithm"), "hardened algorithm config")
    protected = _mapping(config.get("protected_replay"), "hardened protected config")
    if (
        progress.get("expected_map_uid_fingerprint")
        != EXPECTED_MAP_UID_FINGERPRINT
        or replay.get("action_semantics") != "requested_command_v2"
        or algorithm.get("pedal_modes") != 3
        or protected.get("capacity") != 20_000
        or protected.get("samples_per_batch") != 4
        or protected.get("top_k_episodes") != EXPECTED_TOP_K
        or identity.get("observation_dim") != EXPECTED_OBSERVATION_DIM
        or identity.get("action_dim") != EXPECTED_ACTION_DIM
    ):
        raise ReplayABMigrationError("target map/action/observation protocol drifted")
    replay_state = _mapping(
        bundle.migrated_checkpoint.get("replay"), "hardened main replay"
    )
    if tuple(replay_state.get("component_names", ())) != EXPECTED_COMPONENT_NAMES:
        raise ReplayABMigrationError("target reward-component schema drifted")


def _validate_archive(bundle: DistributedMigrationBundle) -> None:
    archive = _mapping(
        bundle.migrated_checkpoint.get("protected_success_replay"),
        "hardened episode archive",
    )
    without_integrity = {
        key: value for key, value in archive.items() if key != "integrity_sha256"
    }
    replay = _mapping(archive.get("replay"), "hardened archive replay")
    retained = _mapping(archive.get("retained"), "hardened retained episodes")
    raw_episodes = _mapping(
        archive.get("raw_episodes"), "hardened raw episodes"
    )
    retained_episodes = retained.get("episodes")
    if (
        archive.get("schema_version") != 4
        or archive.get("return_semantics") != _return_semantics()
        or
        archive.get("integrity_sha256") != CANONICAL_ARCHIVE_INNER_SHA256
        or elite_state_digest(without_integrity) != CANONICAL_ARCHIVE_INNER_SHA256
        or elite_state_digest(archive) != CANONICAL_ARCHIVE_FULL_SHA256
        or state_digest(archive) != CANONICAL_ARCHIVE_STATE_SHA256
        or state_digest(replay) != CANONICAL_ARCHIVE_REPLAY_SHA256
        or state_digest(replay.get("data")) != CANONICAL_ARCHIVE_DATA_SHA256
        or state_digest(raw_episodes)
        != CANONICAL_ARCHIVE_RAW_EPISODES_SHA256
        or not isinstance(retained_episodes, list)
        or [
            item.get("raw_episode_content_sha256")
            for item in retained_episodes
            if isinstance(item, Mapping)
        ]
        != list(CANONICAL_RAW_EPISODE_SHA256)
        or [
            item.get("derived_replay_content_sha256")
            for item in retained_episodes
            if isinstance(item, Mapping)
        ]
        != list(CANONICAL_DERIVED_EPISODE_SHA256)
    ):
        raise ReplayABMigrationError("canonical episode archive bytes/digests changed")


def _validate_rng_streams(bundle: DistributedMigrationBundle) -> None:
    expected = (
        (
            bundle.learner_gpu_rng,
            "learner_gpu",
            EXPECTED_LEARNER_SEED,
            EXPECTED_LEARNER_DERIVATION_SHA256,
            SOURCE_LEARNER_GPU_STATE_SHA256,
            SOURCE_LEARNER_GPU_STATE_BYTES,
            LEARNER_GPU_EXACT_STATE_SEMANTICS,
        ),
        (
            bundle.collector_action_rng,
            "collector_action",
            EXPECTED_COLLECTOR_SEED,
            EXPECTED_COLLECTOR_DERIVATION_SHA256,
            SOURCE_COLLECTOR_STATE_SHA256,
            SOURCE_COLLECTOR_STATE_BYTES,
            COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
        ),
    )
    for stream, domain, seed, derivation, digest, size, semantics in expected:
        raw = _torch_rng_bytes(stream.reference_cpu_state)
        if (
            stream.domain != domain
            or stream.seed != seed
            or stream.derivation_sha256 != derivation
            or stream.reference_cpu_state_sha256 != digest
            or hashlib.sha256(raw).hexdigest() != digest
            or len(raw) != size
            or stream.target_state_semantics != semantics
        ):
            raise ReplayABMigrationError(f"exact {domain} RNG stream provenance changed")
    runtime = _mapping(
        bundle.migrated_checkpoint.get("distributed_runtime"),
        "hardened distributed runtime",
    )
    learner_derivation = _mapping(
        runtime.get("learner_gpu_rng_derivation"), "runtime learner RNG derivation"
    )
    collector_derivation = _mapping(
        runtime.get("collector_action_rng_derivation"),
        "runtime collector RNG derivation",
    )
    for observed, domain, seed, derivation in (
        (
            learner_derivation,
            "learner_gpu",
            EXPECTED_LEARNER_SEED,
            EXPECTED_LEARNER_DERIVATION_SHA256,
        ),
        (
            collector_derivation,
            "collector_action",
            EXPECTED_COLLECTOR_SEED,
            EXPECTED_COLLECTOR_DERIVATION_SHA256,
        ),
    ):
        if (
            observed.get("domain") != domain
            or observed.get("seed") != seed
            or observed.get("derivation_sha256") != derivation
        ):
            raise ReplayABMigrationError(f"runtime {domain} derivation metadata changed")


def _validate_rng_declaration(branch: Mapping[str, Any]) -> None:
    rng = _mapping(branch.get("rng_preservation"), "hardened RNG declaration")
    if set(rng) != _RNG_FIELDS:
        raise ReplayABMigrationError("RNG preservation declaration fields drifted")
    applied_actor = _mapping(
        rng.get("source_collector_applied_actor"), "collector applied actor"
    )
    journal_path = rng.get("source_collector_rng_journal_path")
    if (
        rng.get("method") != RNG_STATE_PRESERVATION
        or rng.get("learner_gpu_state_sha256") != SOURCE_LEARNER_GPU_STATE_SHA256
        or rng.get("collector_action_state_sha256") != SOURCE_COLLECTOR_STATE_SHA256
        or rng.get("main_replay_rng_state_sha256") != SOURCE_MAIN_REPLAY_RNG_SHA256
        or rng.get("protected_replay_rng_state_sha256")
        != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or rng.get("protected_sampler_rng_state_sha256")
        != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or rng.get("sampler_rng_provenance")
        != "exact_source_protected_replay_rng_state"
        or rng.get("source_migration_bundle_sha256")
        != SOURCE_MIGRATION_BUNDLE_SHA256
        or rng.get("source_collector_rng_journal_sha256")
        != SOURCE_COLLECTOR_JOURNAL_SHA256
        or rng.get("source_collector_rng_record_sha256")
        != SOURCE_COLLECTOR_RECORD_SHA256
        or rng.get("source_collector_rng_sample_count") != SOURCE_COLLECTOR_SAMPLES
        or rng.get("source_collector_required_actor_revision")
        != SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION
        or journal_path != SOURCE_COLLECTOR_JOURNAL_RELATIVE_PATH
        or applied_actor
        != {
            "schema_version": 1,
            "actor_revision": EXPECTED_ACTOR_REVISION,
            "continuation_identity_sha256": (
                "78776523c4b7994a9ea799d203298a30d7ebdff498fe60ddd621a0f1ada6ced3"
            ),
            "source_training_updates": EXPECTED_ACTOR_SOURCE_UPDATES,
            "source_transition_id": EXPECTED_ACTOR_SOURCE_TRANSITION,
            "payload_sha256": (
                "8654ab313660c3dc42ae86524497de13194d786ffddb0e630412a16e921d00fe"
            ),
            "payload_bytes": 49_485,
            "filename": "actor-000000000249.bin",
            "created_unix_ns": 1_787_880_447_889_703_383,
            "serialization": "torch_actor_state_bytes_v1",
        }
    ):
        raise ReplayABMigrationError("RNG preservation declaration changed")


def _attach_source_provenance(
    bundle: DistributedMigrationBundle,
    *,
    source_config_path: Path,
    source_migration_report_path: Path,
) -> None:
    raw_branch = bundle.provenance.get("branch")
    if not isinstance(raw_branch, dict):
        raise ReplayABMigrationError("replay A/B branch is missing")
    branch = raw_branch
    branch.update(
        {
            "source_config_path": SOURCE_CONFIG_RELATIVE_PATH,
            "source_config_sha256": SOURCE_CONFIG_SHA256,
            "source_migration_report_path": SOURCE_MIGRATION_REPORT_RELATIVE_PATH,
            "source_migration_report_sha256": SOURCE_MIGRATION_REPORT_SHA256,
        }
    )


def create_qrsac_speed_vnext_replay_ab_pair(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    source_config_path: str | Path,
    source_migration_report_path: str | Path,
    source_events_path: str | Path,
    control_config: ProjectConfig,
    treatment_config: ProjectConfig,
    collector_action_rng_state: Any,
    collector_rng_evidence: Mapping[str, Any],
) -> ReplayABMigrationPair:
    """Create both arms and attach exact source config/report provenance."""

    source_config = Path(source_config_path).expanduser().resolve()
    source_report = Path(source_migration_report_path).expanduser().resolve()
    if (
        not source_config.is_file()
        or not source_report.is_file()
        or _file_sha256(source_config) != SOURCE_CONFIG_SHA256
        or _file_sha256(source_report) != SOURCE_MIGRATION_REPORT_SHA256
    ):
        raise ReplayABMigrationError("source config/report is not the immutable smoke evidence")
    pair = _create_pair(
        source_checkpoint,
        expected_source_sha256=expected_source_sha256,
        source_events_path=source_events_path,
        control_config=control_config,
        treatment_config=treatment_config,
        collector_action_rng_state=collector_action_rng_state,
        collector_rng_evidence=collector_rng_evidence,
    )
    _attach_source_provenance(
        pair.control,
        source_config_path=source_config,
        source_migration_report_path=source_report,
    )
    _attach_source_provenance(
        pair.treatment,
        source_config_path=source_config,
        source_migration_report_path=source_report,
    )
    for bundle in (pair.control, pair.treatment):
        branch = bundle.provenance.get("branch")
        if not isinstance(branch, dict):
            raise ReplayABMigrationError("replay A/B branch is missing")
        rng = branch.get("rng_preservation")
        if not isinstance(rng, dict):
            raise ReplayABMigrationError("replay A/B RNG declaration is missing")
        rng["source_collector_rng_journal_path"] = (
            SOURCE_COLLECTOR_JOURNAL_RELATIVE_PATH
        )
    pair.control.provenance["parent_checkpoint_path"] = (
        SOURCE_CHECKPOINT_LINUX_PATH
    )
    pair.treatment.provenance["parent_checkpoint_path"] = (
        SOURCE_CHECKPOINT_LINUX_PATH
    )
    pair.control.provenance["target_config_path"] = (
        CONTROL_CONFIG_RELATIVE_PATH
    )
    pair.treatment.provenance["target_config_path"] = (
        TREATMENT_CONFIG_RELATIVE_PATH
    )
    audit = validate_qrsac_speed_vnext_replay_ab_pair(pair.control, pair.treatment)
    return ReplayABMigrationPair(pair.control, pair.treatment, audit)


def validate_qrsac_speed_vnext_replay_ab_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Validate structural rules plus exact immutable byte/state pins."""

    branch = _branch(bundle)
    if not _EXTRA_BRANCH_FIELDS.issubset(branch):
        raise ReplayABMigrationError("hardened source provenance fields are missing")
    _validate_bundle(_legacy_shape(bundle))
    _validate_source_paths(branch)
    _validate_protocol_identity(bundle)
    checkpoint = bundle.migrated_checkpoint
    arm = _arm(bundle)
    expected_target_config_path = (
        CONTROL_CONFIG_RELATIVE_PATH
        if arm == CONTROL_ARM
        else TREATMENT_CONFIG_RELATIVE_PATH
    )
    learner = _mapping(checkpoint.get("learner"), "hardened learner")
    learner_cpu_rng = _torch_rng_bytes(learner.get("torch_random_state"))
    if (
        set(checkpoint) != _SOURCE_ROOT_FIELDS
        or checkpoint.get("schema_version") != 2
        or checkpoint.get("kind") != "distributed_branch_bootstrap"
        or checkpoint.get("training_source") != "continued_pure_rl_policy"
        or checkpoint.get("effective_device") != "cuda:0"
        or bundle.provenance.get("parent_checkpoint_path")
        != SOURCE_CHECKPOINT_LINUX_PATH
        or bundle.provenance.get("target_config_path")
        != expected_target_config_path
        or bundle.provenance.get("parent_torch_rng_sha256")
        != SOURCE_LEARNER_CPU_TORCH_RNG_SHA256
        or len(learner_cpu_rng) != SOURCE_LEARNER_CPU_TORCH_RNG_BYTES
        or hashlib.sha256(learner_cpu_rng).hexdigest()
        != SOURCE_LEARNER_CPU_TORCH_RNG_SHA256
    ):
        raise ReplayABMigrationError("migrated checkpoint root schema changed")
    integrity = _mapping(bundle.integrity, "hardened bundle integrity")
    if (
        integrity.get("source_behavioral_core_sha256")
        != SOURCE_BEHAVIORAL_CORE_SHA256
        or integrity.get("migrated_episode_archive_sha256")
        != CANONICAL_ARCHIVE_FULL_SHA256
    ):
        raise ReplayABMigrationError("pinned source/archive integrity changed")
    _validate_archive(bundle)
    _validate_rng_streams(bundle)
    _validate_rng_declaration(branch)
    if (
        branch.get("common_config_adaptation") != _common_config_adaptation()
        or branch.get("archive_adaptation") != _archive_adaptation()
        or branch.get("optimizer_reset") != _optimizer_reset()
    ):
        raise ReplayABMigrationError("migration declarations changed")
    if branch.get("retention_policy") != arm.retention_policy:
        raise ReplayABMigrationError("arm retention declaration changed")


def validate_qrsac_speed_vnext_replay_ab_pair(
    control: DistributedMigrationBundle,
    treatment: DistributedMigrationBundle,
) -> dict[str, Any]:
    """Validate both exact arms, then recompute the causal-isolation audit."""

    validate_qrsac_speed_vnext_replay_ab_bundle(control)
    validate_qrsac_speed_vnext_replay_ab_bundle(treatment)
    audit = _validate_pair(_legacy_shape(control), _legacy_shape(treatment))
    control_components = _mapping(
        control.integrity.get("migrated_component_sha256"),
        "control starting components",
    )
    treatment_components = _mapping(
        treatment.integrity.get("migrated_component_sha256"),
        "treatment starting components",
    )
    if control_components != treatment_components:
        raise ReplayABMigrationError("paired starting component digests differ")
    control_counters = _mapping(
        control.migrated_checkpoint.get("counters"),
        "control starting counters",
    )
    treatment_counters = _mapping(
        treatment.migrated_checkpoint.get("counters"),
        "treatment starting counters",
    )
    if control_counters != treatment_counters:
        raise ReplayABMigrationError("paired starting counters differ")
    common_config = copy.deepcopy(
        _mapping(
            control.distributed_continuation_identity.get("config"),
            "control normalized config",
        )
    )
    treatment_config = copy.deepcopy(
        _mapping(
            treatment.distributed_continuation_identity.get("config"),
            "treatment normalized config",
        )
    )
    common_protected = _mapping(
        common_config.get("protected_replay"), "common protected config"
    )
    treatment_protected = _mapping(
        treatment_config.get("protected_replay"),
        "treatment protected config",
    )
    common_protected.pop("retention_policy", None)
    treatment_protected.pop("retention_policy", None)
    common_config["protected_replay"] = common_protected
    treatment_config["protected_replay"] = treatment_protected
    if common_config != treatment_config:
        raise ReplayABMigrationError("paired normalized common config differs")
    hardened = {
        **audit,
        "source_config_sha256": SOURCE_CONFIG_SHA256,
        "source_migration_report_sha256": SOURCE_MIGRATION_REPORT_SHA256,
        "source_behavioral_core_sha256": SOURCE_BEHAVIORAL_CORE_SHA256,
        "canonical_archive_inner_sha256": CANONICAL_ARCHIVE_INNER_SHA256,
        "canonical_archive_full_sha256": CANONICAL_ARCHIVE_FULL_SHA256,
        "canonical_archive_replay_sha256": CANONICAL_ARCHIVE_REPLAY_SHA256,
        "canonical_archive_state_sha256": CANONICAL_ARCHIVE_STATE_SHA256,
        "canonical_archive_data_sha256": CANONICAL_ARCHIVE_DATA_SHA256,
        "canonical_archive_raw_episodes_sha256": (
            CANONICAL_ARCHIVE_RAW_EPISODES_SHA256
        ),
        "common_return_semantics": _return_semantics(),
        "common_raw_episode_content_sha256": list(
            CANONICAL_RAW_EPISODE_SHA256
        ),
        "common_derived_episode_content_sha256": list(
            CANONICAL_DERIVED_EPISODE_SHA256
        ),
        "derived_archive_equals_source_main_replay": True,
        "derived_archive_source_main_equality_sha256": (
            CANONICAL_SOURCE_MAIN_EQUALITY_SHA256
        ),
        "common_starting_component_sha256": control_components,
        "common_starting_counters": control_counters,
        "common_normalized_config_without_retention_sha256": state_digest(
            common_config
        ),
        "common_protected_sampling_contract": {
            "selection": "episode_uniform_then_row_uniform_v1",
            "protected_samples_per_batch": 4,
            "total_batch_size": 32,
            "protected_fraction": 0.125,
            "complete_authenticated_episodes_only": True,
            "physical_initial_archive_identical": True,
        },
        "immutable_source_and_state_pins_verified": True,
    }
    control_digest = control.integrity.get("migrated_behavioral_core_sha256")
    treatment_digest = treatment.integrity.get("migrated_behavioral_core_sha256")
    if (
        not isinstance(control_digest, str)
        or not hmac.compare_digest(control_digest, str(treatment_digest))
        or audit.get("common_behavioral_state_sha256") != control_digest
    ):
        raise ReplayABMigrationError("paired common behavioral digest mismatch")
    if (
        audit.get("canonical_archive_state_sha256")
        != CANONICAL_ARCHIVE_STATE_SHA256
        or audit.get("canonical_archive_data_sha256")
        != CANONICAL_ARCHIVE_DATA_SHA256
        or audit.get("canonical_archive_raw_episodes_sha256")
        != CANONICAL_ARCHIVE_RAW_EPISODES_SHA256
        or audit.get("common_return_semantics") != _return_semantics()
        or audit.get("common_raw_episode_content_sha256")
        != list(CANONICAL_RAW_EPISODE_SHA256)
        or audit.get("common_derived_episode_content_sha256")
        != list(CANONICAL_DERIVED_EPISODE_SHA256)
        or audit.get("derived_archive_equals_source_main_replay") is not True
        or audit.get("derived_archive_source_main_equality_sha256")
        != CANONICAL_SOURCE_MAIN_EQUALITY_SHA256
    ):
        raise ReplayABMigrationError("paired archive-v4 proof fields changed")
    return hardened
