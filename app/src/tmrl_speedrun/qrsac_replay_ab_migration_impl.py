"""Implementation for the paired speed-vNext protected-replay A/B migration.

This module is split from :mod:`qrsac_replay_ab_migration` only so the paired
implementation can be added atomically in working environments where an in-progress
untracked file cannot be reopened by the Windows sandbox helper.  The public module
re-exports these entry points.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np

from tmrl_speedrun.config import ProjectConfig, config_summary
from tmrl_speedrun.distributed_collector import _build_actor
from tmrl_speedrun.distributed_migration import (
    COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    EQUIVALENCE_NOTE,
    LEARNER_GPU_EXACT_STATE_SEMANTICS,
    QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
    RNG_STATE_PRESERVATION,
    DistributedMigrationBundle,
    _file_sha256,
    _preserve_distributed_rng_stream,
    _torch,
    _torch_rng_bytes,
    _validate_identity,
    state_digest,
)
from tmrl_speedrun.elite_replay import (
    ELITE_TOP_K_SUCCESS_POLICY,
    FIFO_SUCCESS_POLICY,
    EpisodeSuccessReplayArchive,
    elite_state_digest,
)
from tmrl_speedrun.qrsac_replay_ab_migration import (
    _ARMS,
    _SOURCE_COMPONENT_DIGESTS,
    CONTROL_ARM,
    CONTROL_CONFIG_SHA256,
    CONTROL_IDENTITY_SHA256,
    LEGACY_FINISHES,
    SOURCE_CHAIN_ANCHOR_SHA256,
    SOURCE_CHECKPOINT_BYTES,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_COLLECTOR_JOURNAL_SHA256,
    SOURCE_COLLECTOR_RECORD_SHA256,
    SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_COLLECTOR_STATE_BYTES,
    SOURCE_COLLECTOR_STATE_SHA256,
    SOURCE_CONTINUATION_IDENTITY_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_EVENTS_BYTES,
    SOURCE_EVENTS_LINES,
    SOURCE_EVENTS_ROLLING_SHA256,
    SOURCE_EVENTS_SHA256,
    SOURCE_LEARNER_GPU_STATE_BYTES,
    SOURCE_LEARNER_GPU_STATE_SHA256,
    SOURCE_LINEAGE_ID,
    SOURCE_MAIN_REPLAY_RNG_SHA256,
    SOURCE_MIGRATION_BUNDLE_SHA256,
    SOURCE_PROTECTED_REPLAY_RNG_SHA256,
    SOURCE_ROOT_CHECKPOINT_SHA256,
    SOURCE_RUN_ID,
    SOURCE_START_ENVIRONMENT_STEPS,
    SOURCE_START_TRAINING_UPDATES,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_LINK_AUDIT_SHA256,
    SOURCE_TRANSITION_SHA256,
    TREATMENT_ARM,
    TREATMENT_CONFIG_SHA256,
    TREATMENT_IDENTITY_SHA256,
    LegacyFinishEvidenceSpec,
    ReplayABArmSpec,
    ReplayABMigrationError,
    ReplayABMigrationPair,
    _json_sha256,
    _mapping,
    _rolling_line_digests,
)
from tmrl_speedrun.qrsac_smoke_audit import (
    SmokeExpectations,
    StepEvidence,
    _read_event_evidence,
)
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.training import (
    _continuation_identity,
    _normalized_continuation_config,
)

_MIGRATED_ROOT_EXCLUSIONS = frozenset({"kind", "config", "continuation_identity"})
_EVALUATION_GATES = [0, 5_000, 10_000, 25_000]
_EXPECTED_OBSERVATION_DIM = 106
_EXPECTED_PROTECTED_CAPACITY = 20_000
_EXPECTED_PROTECTED_SAMPLES = 4
_EXPECTED_TOP_K = 8
_EXPECTED_ARCHIVE_ROWS = 3_220
_EXPECTED_N_STEP = 5
_EXPECTED_GAMMA = 0.999
_EXPECTED_ACTOR_ANCHOR = 1_240_445
_EXPECTED_ACTOR_UNFREEZE = 1_245_445
_EXPECTED_ACTOR_REVISION = 249
_EXPECTED_ACTOR_SOURCE_TRANSITION = 1_245_473
_EXPECTED_ACTOR_SOURCE_UPDATES = 1_245_441

_SOURCE_COMPONENT_PATHS: dict[str, tuple[str, ...]] = {
    "learner": ("learner",),
    "replay": ("replay",),
    "protected_v1": ("protected_success_replay",),
    "n_step": ("n_step_accumulator",),
    "counters": ("counters",),
    "achievements": ("achievements",),
    "normalization": ("normalization",),
    "environment_state": ("environment_state",),
    "lineage": ("lineage",),
    "status": ("status",),
    "parameter_change": ("parameter_change",),
    "distributed_runtime": ("distributed_runtime",),
    "actor": ("learner", "actor"),
    "critic": ("learner", "critic"),
    "target_critic": ("learner", "target_critic"),
    "actor_optimizer": ("learner", "actor_optimizer"),
    "critic_optimizer": ("learner", "critic_optimizer"),
    "alpha_optimizer": ("learner", "alpha_optimizer"),
    "log_alpha": ("learner", "log_alpha"),
    "policy_guard": ("learner", "policy_guard"),
    "numpy_rng": ("learner", "numpy_random_state"),
    "python_rng": ("learner", "python_random_state"),
    "torch_rng": ("learner", "torch_random_state"),
}

_COLLECTOR_EVIDENCE_FIELDS = frozenset(
    {
        "source_migration_bundle_sha256",
        "source_collector_rng_journal_path",
        "source_collector_rng_journal_sha256",
        "source_collector_rng_record_sha256",
        "source_collector_rng_sample_count",
        "source_collector_required_actor_revision",
        "source_collector_applied_actor",
    }
)


def _nested(value: Mapping[str, Any], path: tuple[str, ...], context: str) -> Any:
    current: Any = value
    for name in path:
        if not isinstance(current, Mapping) or name not in current:
            raise ReplayABMigrationError(f"{context} is missing {'.'.join(path)}")
        current = current[name]
    return current


def _same(observed: Any, expected: Any, context: str) -> None:
    if observed != expected:
        raise ReplayABMigrationError(
            f"{context} mismatch: expected {expected!r}, observed {observed!r}"
        )


def _sha256_text(value: Any, context: str) -> str:
    if not isinstance(value, str):
        raise ReplayABMigrationError(f"{context} must be a SHA-256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
        raise ReplayABMigrationError(f"{context} must be a SHA-256 digest")
    return normalized


def _line_sha256(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _canonical_finish_evidence(spec: LegacyFinishEvidenceSpec) -> dict[str, Any]:
    """Return path-independent evidence bound into a legacy time attestation."""

    return {
        "schema_version": 1,
        "kind": "legacy_metrics_event_chain_v1",
        "source_run_id": SOURCE_RUN_ID,
        "source_lineage_id": SOURCE_LINEAGE_ID,
        "source_continuation_identity_sha256": SOURCE_CONTINUATION_IDENTITY_SHA256,
        "events": {
            "sha256": SOURCE_EVENTS_SHA256,
            "bytes": SOURCE_EVENTS_BYTES,
            "records": SOURCE_EVENTS_LINES,
            "rolling_sha256": SOURCE_EVENTS_ROLLING_SHA256,
            "transition_link_audit_sha256": SOURCE_TRANSITION_LINK_AUDIT_SHA256,
        },
        "episode": {
            "episode_number": spec.episode,
            "episode_id": spec.episode_id,
            "start_transition_id": spec.start_transition_id,
            "terminal_transition_id": spec.terminal_transition_id,
            "length": spec.length,
            "finish_time_ms": spec.finish_time_ms,
            "terminal_previous_sha256": spec.terminal_previous_sha256,
            "terminal_transition_sha256": spec.terminal_transition_sha256,
        },
        "environment_record": {
            "line_number": spec.environment_line_number,
            "line_sha256": spec.environment_line_sha256,
            "rolling_sha256": spec.environment_rolling_sha256,
        },
        "episode_summary_record": {
            "line_number": spec.episode_line_number,
            "line_sha256": spec.episode_line_sha256,
            "rolling_sha256": spec.episode_rolling_sha256,
        },
    }


def _expected_finish_evidence() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for spec in LEGACY_FINISHES:
        evidence = _canonical_finish_evidence(spec)
        result.append({**evidence, "evidence_sha256": _json_sha256(evidence)})
    return result


def _arm_config_without_policy(identity: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    config = copy.deepcopy(_mapping(identity.get("config"), "arm identity config"))
    protected = _mapping(config.get("protected_replay"), "arm protected config")
    policy = protected.pop("retention_policy", None)
    if not isinstance(policy, str):
        raise ReplayABMigrationError("arm retention policy is missing")
    config["protected_replay"] = protected
    return config, policy


def _expected_target_config(
    source_identity: Mapping[str, Any], *, retention_policy: str
) -> dict[str, Any]:
    expected = copy.deepcopy(_mapping(source_identity.get("config"), "source identity config"))
    protected = _mapping(expected.get("protected_replay"), "source protected config")
    if "retention_policy" in protected or "top_k_episodes" in protected:
        raise ReplayABMigrationError("smoke source unexpectedly has episode-aware retention fields")
    protected["retention_policy"] = retention_policy
    protected["top_k_episodes"] = _EXPECTED_TOP_K
    expected["protected_replay"] = protected
    checkpoint = _mapping(expected.get("checkpoint"), "source checkpoint config")
    if "evaluation_gate_relative_steps" in checkpoint:
        raise ReplayABMigrationError("smoke source unexpectedly has replay A/B evaluation gates")
    checkpoint["evaluation_gate_relative_steps"] = list(_EVALUATION_GATES)
    expected["checkpoint"] = checkpoint
    return expected


def _validate_target_config(
    config: ProjectConfig,
    *,
    arm: ReplayABArmSpec,
    source_identity: Mapping[str, Any],
) -> dict[str, Any]:
    if config.source_path.resolve().is_file() is not True:
        raise ReplayABMigrationError(f"{arm.arm} config path does not exist")
    observed_config_sha = _file_sha256(config.source_path.resolve())
    if not hmac.compare_digest(observed_config_sha, arm.config_sha256):
        raise ReplayABMigrationError(f"{arm.arm} config SHA-256 mismatch")
    protected = config.protected_replay
    if (
        config.algorithm.name != "qrsac"
        or config.algorithm.device != "cuda:0"
        or config.algorithm.pedal_modes != 3
        or config.replay.action_semantics != "requested_command_v2"
        or protected is None
        or protected.capacity != _EXPECTED_PROTECTED_CAPACITY
        or protected.samples_per_batch != _EXPECTED_PROTECTED_SAMPLES
        or protected.retention_policy != arm.retention_policy
        or protected.top_k_episodes != _EXPECTED_TOP_K
        or list(config.checkpoint.evaluation_gate_relative_steps) != _EVALUATION_GATES
    ):
        raise ReplayABMigrationError(f"{arm.arm} target configuration is not approved")
    identity = _continuation_identity(config, observation_dim=_EXPECTED_OBSERVATION_DIM)
    if identity.get("sha256") != arm.identity_sha256:
        raise ReplayABMigrationError(f"{arm.arm} continuation identity mismatch")
    if identity.get("config") != _expected_target_config(
        source_identity, retention_policy=arm.retention_policy
    ):
        raise ReplayABMigrationError(
            f"{arm.arm} changes more than the common archive gates and retention policy"
        )
    return identity


def _validate_source_checkpoint(source: Mapping[str, Any]) -> None:
    if state_digest(source) != _SOURCE_COMPONENT_DIGESTS["payload"]:
        raise ReplayABMigrationError("smoke-final checkpoint payload digest mismatch")
    for name, path in _SOURCE_COMPONENT_PATHS.items():
        observed = state_digest(_nested(source, path, "smoke-final checkpoint"))
        expected = _SOURCE_COMPONENT_DIGESTS[name]
        if not hmac.compare_digest(observed, expected):
            raise ReplayABMigrationError(f"smoke-final {name} digest mismatch")
    if (
        source.get("schema_version") != 2
        or source.get("kind") != "distributed_final"
        or source.get("training_source") != "continued_pure_rl_policy"
        or source.get("effective_device") != "cuda:0"
    ):
        raise ReplayABMigrationError("source is not the audited distributed pure-RL final")
    identity = _validate_identity(source.get("continuation_identity"), "replay A/B source identity")
    if identity.get("sha256") != SOURCE_CONTINUATION_IDENTITY_SHA256:
        raise ReplayABMigrationError("source continuation identity is not the smoke identity")
    snapshot = _mapping(source.get("config"), "source config snapshot")
    if _normalized_continuation_config(snapshot) != identity.get("config"):
        raise ReplayABMigrationError("source config snapshot contradicts its identity")
    counters = _mapping(source.get("counters"), "source counters")
    learner = _mapping(source.get("learner"), "source learner")
    replay = _mapping(source.get("replay"), "source replay")
    runtime = _mapping(source.get("distributed_runtime"), "source runtime")
    if counters != {
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "episodes_started": 7,
        "episodes_completed": 4,
        "automatic_resets": 5,
        "finishes": 3,
    }:
        raise ReplayABMigrationError("source counters differ from audited smoke-final")
    if (
        learner.get("algorithm") != "qrsac"
        or learner.get("observation_dim") != _EXPECTED_OBSERVATION_DIM
        or learner.get("updates") != SOURCE_TRAINING_UPDATES
        or replay.get("capacity") != 100_000
        or replay.get("size") != 5_000
        or replay.get("position") != 5_000
        or replay.get("total_inserted") != SOURCE_ENVIRONMENT_STEPS
    ):
        raise ReplayABMigrationError("source learner/replay boundary differs from smoke-final")
    if (
        runtime.get("schema_version") != 2
        or runtime.get("run_id") != SOURCE_RUN_ID
        or runtime.get("lineage_id") != SOURCE_LINEAGE_ID
        or runtime.get("migration_bundle_sha256") != SOURCE_MIGRATION_BUNDLE_SHA256
        or runtime.get("parent_checkpoint_sha256") != SOURCE_ROOT_CHECKPOINT_SHA256
        or runtime.get("transition_id") != SOURCE_ENVIRONMENT_STEPS
        or runtime.get("transition_sha256") != SOURCE_TRANSITION_SHA256
        or runtime.get("actor_revision") != _EXPECTED_ACTOR_REVISION
        or runtime.get("actor_source_transition_id") != _EXPECTED_ACTOR_SOURCE_TRANSITION
        or runtime.get("actor_source_training_updates") != _EXPECTED_ACTOR_SOURCE_UPDATES
        or runtime.get("resume_eligible") is not True
        or runtime.get("clean_stop_reason") != "max_environment_steps"
    ):
        raise ReplayABMigrationError("source distributed runtime differs from smoke-final")
    guard = _mapping(learner.get("policy_guard"), "source policy guard")
    if (
        guard.get("anchor_start_updates") != _EXPECTED_ACTOR_ANCHOR
        or guard.get("unfreeze_update") != _EXPECTED_ACTOR_UNFREEZE
        or guard.get("last_kl") != 0.0
        or SOURCE_TRAINING_UPDATES != _EXPECTED_ACTOR_UNFREEZE
    ):
        raise ReplayABMigrationError("source actor-freeze completion is inconsistent")
    diagnostics = _mapping(
        runtime.get("policy_guard_diagnostics"), "source policy guard diagnostics"
    )
    if (
        diagnostics.get("actor_updates_applied") != 0
        or diagnostics.get("actor_updates_skipped") != 5_000
        or diagnostics.get("reference_kl_count") != 5_000
    ):
        raise ReplayABMigrationError("source actor-freeze diagnostics are inconsistent")
    n_step = _mapping(source.get("n_step_accumulator"), "source n-step state")
    if n_step.get("pending") not in ([], ()):
        raise ReplayABMigrationError("source n-step accumulator is not at a clean boundary")
    main_rng = _nested(source, ("replay", "rng_state"), "source main replay RNG")
    protected_rng = _nested(
        source,
        ("protected_success_replay", "replay", "rng_state"),
        "source protected replay RNG",
    )
    if state_digest(main_rng) != SOURCE_MAIN_REPLAY_RNG_SHA256:
        raise ReplayABMigrationError("source main replay RNG state mismatch")
    if state_digest(protected_rng) != SOURCE_PROTECTED_REPLAY_RNG_SHA256:
        raise ReplayABMigrationError("source protected replay RNG state mismatch")


def _parse_selected_record(
    lines: Sequence[bytes],
    *,
    number: int,
    expected_sha256: str,
    expected_rolling_sha256: str,
    rolling: Sequence[str],
) -> dict[str, Any]:
    if number < 1 or number > len(lines):
        raise ReplayABMigrationError("legacy evidence line number is out of bounds")
    raw = lines[number - 1]
    if _line_sha256(raw) != expected_sha256:
        raise ReplayABMigrationError(f"legacy evidence line {number} SHA-256 mismatch")
    if rolling[number - 1] != expected_rolling_sha256:
        raise ReplayABMigrationError(f"legacy evidence line {number} rolling digest mismatch")
    try:
        value = json.loads(raw)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayABMigrationError(f"legacy evidence line {number} is invalid JSON") from exc
    return _mapping(value, f"legacy evidence line {number}")


def _validate_finish_records(
    lines: Sequence[bytes], rolling: Sequence[str], spec: LegacyFinishEvidenceSpec
) -> None:
    environment = _parse_selected_record(
        lines,
        number=spec.environment_line_number,
        expected_sha256=spec.environment_line_sha256,
        expected_rolling_sha256=spec.environment_rolling_sha256,
        rolling=rolling,
    )
    episode = _parse_selected_record(
        lines,
        number=spec.episode_line_number,
        expected_sha256=spec.episode_line_sha256,
        expected_rolling_sha256=spec.episode_rolling_sha256,
        rolling=rolling,
    )
    env_metrics = _mapping(environment.get("metrics"), "finish environment metrics")
    ep_metrics = _mapping(episode.get("metrics"), "finish episode metrics")
    transition = _mapping(env_metrics.get("transition"), "finish transition chain")
    expected_environment = {
        "schema_version": 1,
        "event": "environment_step",
        "step": spec.terminal_transition_id,
        "environment_step": spec.terminal_transition_id,
        "episode": spec.episode,
        "episode_step": spec.length,
        "race_time_ms": spec.finish_time_ms,
        "finished": True,
        "terminated": True,
        "truncated": False,
        "reason": "finish",
        "transition_id": spec.terminal_transition_id,
        "previous_sha256": spec.terminal_previous_sha256,
        "content_sha256": spec.terminal_transition_sha256,
    }
    observed_environment = {
        "schema_version": environment.get("schema_version"),
        "event": environment.get("event"),
        "step": environment.get("step"),
        "environment_step": env_metrics.get("environment_step"),
        "episode": env_metrics.get("episode"),
        "episode_step": env_metrics.get("episode_step"),
        "race_time_ms": env_metrics.get("race_time_ms"),
        "finished": env_metrics.get("finished"),
        "terminated": env_metrics.get("terminated"),
        "truncated": env_metrics.get("truncated"),
        "reason": env_metrics.get("reason"),
        "transition_id": transition.get("transition_id"),
        "previous_sha256": transition.get("previous_sha256"),
        "content_sha256": transition.get("content_sha256"),
    }
    if observed_environment != expected_environment:
        raise ReplayABMigrationError("legacy environment finish attestation mismatch")
    expected_episode = {
        "schema_version": 1,
        "event": "episode",
        "step": spec.terminal_transition_id,
        "episode": spec.episode,
        "steps": spec.length,
        "finish_time_ms": spec.finish_time_ms,
        "terminated": True,
        "truncated": False,
        "reason": "finish",
    }
    observed_episode = {
        "schema_version": episode.get("schema_version"),
        "event": episode.get("event"),
        "step": episode.get("step"),
        "episode": ep_metrics.get("episode"),
        "steps": ep_metrics.get("steps"),
        "finish_time_ms": ep_metrics.get("finish_time_ms"),
        "terminated": ep_metrics.get("terminated"),
        "truncated": ep_metrics.get("truncated"),
        "reason": ep_metrics.get("reason"),
    }
    if observed_episode != expected_episode:
        raise ReplayABMigrationError("legacy episode finish attestation mismatch")


def _source_protected_arrays(source: Mapping[str, Any]) -> dict[str, np.ndarray[Any, Any]]:
    protected = _mapping(source.get("protected_success_replay"), "source protected replay")
    if protected != {
        **{key: protected[key] for key in protected if key == "replay"},
        **{key: protected[key] for key in protected if key != "replay"},
    }:
        raise ReplayABMigrationError("unreachable protected replay mapping failure")
    if (
        protected.get("schema_version") != 1
        or protected.get("kind") != "protected_success_replay"
        or protected.get("capacity") != _EXPECTED_PROTECTED_CAPACITY
        or protected.get("samples_per_batch") != _EXPECTED_PROTECTED_SAMPLES
        or protected.get("successful_episodes_archived") != len(LEGACY_FINISHES)
        or protected.get("successful_transitions_archived") != _EXPECTED_ARCHIVE_ROWS
        or protected.get("retained_episode_lengths") != [item.length for item in LEGACY_FINISHES]
    ):
        raise ReplayABMigrationError("source protected replay metadata mismatch")
    replay = _mapping(protected.get("replay"), "source protected replay buffer")
    if (
        replay.get("schema_version") != 2
        or replay.get("capacity") != _EXPECTED_PROTECTED_CAPACITY
        or replay.get("observation_dim") != _EXPECTED_OBSERVATION_DIM
        or replay.get("action_dim") != 3
        or replay.get("storage_dtype") != "float32"
        or tuple(replay.get("component_names", ())) != REWARD_COMPONENTS
        or replay.get("position") != _EXPECTED_ARCHIVE_ROWS
        or replay.get("size") != _EXPECTED_ARCHIVE_ROWS
        or replay.get("total_inserted") != _EXPECTED_ARCHIVE_ROWS
    ):
        raise ReplayABMigrationError("source protected replay buffer boundary mismatch")
    data = _mapping(replay.get("data"), "source protected transition arrays")
    expected_names = {
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "n_steps",
        "reward_components",
    }
    if set(data) != expected_names:
        raise ReplayABMigrationError("source protected transition fields mismatch")
    arrays = {name: np.asarray(data[name]) for name in expected_names}
    if (
        arrays["observations"].shape != (_EXPECTED_ARCHIVE_ROWS, _EXPECTED_OBSERVATION_DIM)
        or arrays["next_observations"].shape != (_EXPECTED_ARCHIVE_ROWS, _EXPECTED_OBSERVATION_DIM)
        or arrays["actions"].shape != (_EXPECTED_ARCHIVE_ROWS, 3)
        or arrays["rewards"].shape != (_EXPECTED_ARCHIVE_ROWS,)
        or arrays["terminated"].shape != (_EXPECTED_ARCHIVE_ROWS,)
        or arrays["truncated"].shape != (_EXPECTED_ARCHIVE_ROWS,)
        or arrays["n_steps"].shape != (_EXPECTED_ARCHIVE_ROWS,)
        or arrays["reward_components"].shape != (_EXPECTED_ARCHIVE_ROWS, len(REWARD_COMPONENTS))
    ):
        raise ReplayABMigrationError("source protected transition array shape mismatch")
    return arrays


def _crosscheck_protected_rows(
    *,
    source: Mapping[str, Any],
    steps: Sequence[StepEvidence],
    arrays: Mapping[str, np.ndarray[Any, Any]],
) -> None:
    finish_steps = sum(spec.length for spec in LEGACY_FINISHES)
    if finish_steps != _EXPECTED_ARCHIVE_ROWS or len(steps) < finish_steps:
        raise ReplayABMigrationError("smoke evidence does not cover protected rows")
    expected_transition = SOURCE_START_ENVIRONMENT_STEPS + 1
    offset = 0
    for spec in LEGACY_FINISHES:
        episode_steps = list(steps[offset : offset + spec.length])
        if (
            len(episode_steps) != spec.length
            or episode_steps[0].transition_id != spec.start_transition_id
            or episode_steps[-1].transition_id != spec.terminal_transition_id
            or any(step.episode != spec.episode for step in episode_steps)
            or any(
                step.transition_id != expected_transition + offset + index
                for index, step in enumerate(episode_steps)
            )
            or any(step.terminated or step.truncated for step in episode_steps[:-1])
            or episode_steps[-1].terminated is not True
            or episode_steps[-1].truncated is not False
            or episode_steps[-1].reason != "finish"
            or episode_steps[-1].previous_sha256 != spec.terminal_previous_sha256
            or episode_steps[-1].content_sha256 != spec.terminal_transition_sha256
        ):
            raise ReplayABMigrationError("protected episode slice contradicts event chain")
        offset += spec.length
    event_actions = np.asarray(
        [step.replay_action for step in steps[:finish_steps]], dtype=np.float32
    )
    event_rewards = np.asarray([step.reward for step in steps[:finish_steps]], dtype=np.float32)
    event_terminated = np.asarray(
        [step.terminated for step in steps[:finish_steps]], dtype=np.bool_
    )
    event_truncated = np.asarray([step.truncated for step in steps[:finish_steps]], dtype=np.bool_)
    event_components = np.asarray(
        [
            [step.reward_components[name] for name in REWARD_COMPONENTS]
            for step in steps[:finish_steps]
        ],
        dtype=np.float32,
    )
    if not np.array_equal(arrays["actions"], event_actions):
        raise ReplayABMigrationError("protected actions differ from requested-command events")
    if not np.array_equal(arrays["rewards"], event_rewards):
        raise ReplayABMigrationError("protected one-step rewards differ from events")
    if not np.array_equal(arrays["terminated"], event_terminated):
        raise ReplayABMigrationError("protected terminal flags differ from events")
    if not np.array_equal(arrays["truncated"], event_truncated):
        raise ReplayABMigrationError("protected truncation flags differ from events")
    if not np.array_equal(arrays["reward_components"], event_components):
        raise ReplayABMigrationError("protected reward components differ from events")
    if arrays["n_steps"].dtype != np.uint8 or not np.all(arrays["n_steps"] == 1):
        raise ReplayABMigrationError("protected historical transitions are not raw one-step rows")
    main_data = _mapping(
        _nested(source, ("replay", "data"), "source main replay"),
        "source main replay arrays",
    )
    if not np.array_equal(
        np.asarray(main_data.get("observations"))[:finish_steps], arrays["observations"]
    ):
        raise ReplayABMigrationError("protected observations differ from source main replay")
    if not np.array_equal(np.asarray(main_data.get("actions"))[:finish_steps], arrays["actions"]):
        raise ReplayABMigrationError("protected actions differ from source main replay")


def _crosscheck_derived_archive_against_source_main(
    *,
    source: Mapping[str, Any],
    archive_state: Mapping[str, Any],
) -> str:
    """Require every reconstructed n-step row to equal the audited source main replay."""

    source_data = _mapping(
        _nested(source, ("replay", "data"), "source main replay"),
        "source main replay arrays",
    )
    archive_data = _mapping(
        _nested(archive_state, ("replay", "data"), "derived episode archive"),
        "derived episode archive arrays",
    )
    expected_names = {
        "observations",
        "next_observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "n_steps",
        "reward_components",
    }
    if set(source_data) != expected_names or set(archive_data) != expected_names:
        raise ReplayABMigrationError(
            "source-main/archive replay array schema mismatch"
        )
    attested: dict[str, np.ndarray[Any, Any]] = {}
    for name in sorted(expected_names):
        expected = np.ascontiguousarray(
            np.asarray(source_data[name])[:_EXPECTED_ARCHIVE_ROWS]
        )
        observed = np.ascontiguousarray(np.asarray(archive_data[name]))
        if (
            expected.dtype != observed.dtype
            or expected.shape != observed.shape
            or not np.array_equal(expected, observed)
        ):
            raise ReplayABMigrationError(
                f"derived protected replay {name} differs from source main n-step rows"
            )
        attested[name] = expected
    return elite_state_digest(
        {
            "schema_version": 1,
            "kind": "derived_archive_equals_source_main_replay_prefix",
            "rows": _EXPECTED_ARCHIVE_ROWS,
            "n_step": _EXPECTED_N_STEP,
            "gamma": _EXPECTED_GAMMA,
            "arrays": attested,
        }
    )


def _load_archive_under_policy(
    state: Mapping[str, Any], policy: str
) -> EpisodeSuccessReplayArchive:
    archive = EpisodeSuccessReplayArchive(
        _EXPECTED_PROTECTED_CAPACITY,
        _EXPECTED_OBSERVATION_DIM,
        retention_policy=cast(Any, policy),
        top_k_episodes=_EXPECTED_TOP_K,
        source_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        samples_per_batch=_EXPECTED_PROTECTED_SAMPLES,
        storage_dtype="float32",
        seed=20260827,
        component_names=REWARD_COMPONENTS,
        n_step=_EXPECTED_N_STEP,
        gamma=_EXPECTED_GAMMA,
    )
    archive.load_state_dict(copy.deepcopy(dict(state)))
    return archive


def _build_common_archive(
    source: Mapping[str, Any], events_path: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    raw = events_path.read_bytes()
    if (
        len(raw) != SOURCE_EVENTS_BYTES
        or hashlib.sha256(raw).hexdigest() != SOURCE_EVENTS_SHA256
        or not raw.endswith(b"\n")
    ):
        raise ReplayABMigrationError("smoke events bytes are not the immutable evidence")
    lines = raw.splitlines(keepends=True)
    if len(lines) != SOURCE_EVENTS_LINES:
        raise ReplayABMigrationError("smoke events record count mismatch")
    rolling = _rolling_line_digests(lines)
    if not rolling or rolling[-1] != SOURCE_EVENTS_ROLLING_SHA256:
        raise ReplayABMigrationError("smoke events rolling digest mismatch")
    for spec in LEGACY_FINISHES:
        _validate_finish_records(lines, rolling, spec)
    steps, summary = _read_event_evidence(
        events_path,
        expectations=SmokeExpectations(
            run_id=SOURCE_RUN_ID,
            lineage_id=SOURCE_LINEAGE_ID,
            identity_sha256=SOURCE_CONTINUATION_IDENTITY_SHA256,
            parent_sha256=SOURCE_ROOT_CHECKPOINT_SHA256,
            starting_environment_steps=SOURCE_START_ENVIRONMENT_STEPS,
            starting_training_updates=SOURCE_START_TRAINING_UPDATES,
            chain_anchor_sha256=SOURCE_CHAIN_ANCHOR_SHA256,
            new_steps=5_000,
        ),
        replay_action_semantics="requested_command_v2",
    )
    expected_summary = {
        "events": SOURCE_EVENTS_LINES,
        "events_jsonl_bytes": SOURCE_EVENTS_BYTES,
        "events_jsonl_sha256": SOURCE_EVENTS_SHA256,
        "event_record_rolling_sha256": SOURCE_EVENTS_ROLLING_SHA256,
        "environment_steps": 5_000,
        "first_transition_id": SOURCE_START_ENVIRONMENT_STEPS + 1,
        "last_transition_id": SOURCE_ENVIRONMENT_STEPS,
        "chain_anchor_sha256": SOURCE_CHAIN_ANCHOR_SHA256,
        "last_transition_sha256": SOURCE_TRANSITION_SHA256,
        "transition_link_audit_sha256": SOURCE_TRANSITION_LINK_AUDIT_SHA256,
        "replay_action_semantics": "requested_command_v2",
        "replay_action_binding_verified": True,
        "requested_action_events": 5_000,
        "pure_rl": True,
    }
    for key, expected in expected_summary.items():
        _same(summary.get(key), expected, f"smoke event summary {key}")
    if hashlib.sha256(events_path.read_bytes()).hexdigest() != SOURCE_EVENTS_SHA256:
        raise ReplayABMigrationError("smoke events changed during evidence validation")
    arrays = _source_protected_arrays(source)
    _crosscheck_protected_rows(source=source, steps=steps, arrays=arrays)
    archive = EpisodeSuccessReplayArchive(
        _EXPECTED_PROTECTED_CAPACITY,
        _EXPECTED_OBSERVATION_DIM,
        retention_policy=cast(Any, FIFO_SUCCESS_POLICY),
        top_k_episodes=_EXPECTED_TOP_K,
        source_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        samples_per_batch=_EXPECTED_PROTECTED_SAMPLES,
        storage_dtype="float32",
        seed=20260827,
        component_names=REWARD_COMPONENTS,
        n_step=_EXPECTED_N_STEP,
        gamma=_EXPECTED_GAMMA,
    )
    evidence_rows = _expected_finish_evidence()
    offset = 0
    for spec, evidence in zip(LEGACY_FINISHES, evidence_rows, strict=True):
        end = offset + spec.length
        episode_steps = steps[offset:end]
        archive.import_legacy_episode(
            episode_id=spec.episode_id,
            episode_time_ms=spec.finish_time_ms,
            terminal_transition_id=spec.terminal_transition_id,
            terminal_transition_sha256=spec.terminal_transition_sha256,
            time_evidence_sha256=evidence["evidence_sha256"],
            transition_ids=[step.transition_id for step in episode_steps],
            transition_sha256=[step.content_sha256 for step in episode_steps],
            previous_transition_sha256=[
                step.previous_sha256 for step in episode_steps
            ],
            observations=arrays["observations"][offset:end],
            actions=arrays["actions"][offset:end],
            rewards=[step.reward for step in episode_steps],
            next_observations=arrays["next_observations"][offset:end],
            terminated=arrays["terminated"][offset:end],
            truncated=arrays["truncated"][offset:end],
            n_steps=arrays["n_steps"][offset:end],
            reward_components=[
                [step.reward_components[name] for name in REWARD_COMPONENTS]
                for step in episode_steps
            ],
        )
        offset = end
    state = archive.state_dict()
    source_main_equality_sha256 = _crosscheck_derived_archive_against_source_main(
        source=source,
        archive_state=state,
    )
    source_rng = copy.deepcopy(
        _nested(
            source,
            ("protected_success_replay", "replay", "rng_state"),
            "source protected RNG",
        )
    )
    state["replay"]["rng_state"] = copy.deepcopy(source_rng)
    state["sampler_rng_state"] = copy.deepcopy(source_rng)
    state["integrity_sha256"] = elite_state_digest(
        {key: value for key, value in state.items() if key != "integrity_sha256"}
    )
    fifo = _load_archive_under_policy(state, FIFO_SUCCESS_POLICY)
    elite = _load_archive_under_policy(state, ELITE_TOP_K_SUCCESS_POLICY)
    expected_times = [item.finish_time_ms for item in LEGACY_FINISHES]
    expected_ids = [item.episode_id for item in LEGACY_FINISHES]
    expected_lengths = [item.length for item in LEGACY_FINISHES]
    for name, restored in (("FIFO", fifo), ("elite", elite)):
        metadata = restored.retained_metadata
        if (
            [item.episode_id for item in metadata] != expected_ids
            or [item.episode_time_ms for item in metadata] != expected_times
            or [item.length for item in metadata] != expected_lengths
            or restored.size != _EXPECTED_ARCHIVE_ROWS
            or restored.successful_episodes_observed != 3
            or restored.successful_transitions_observed != _EXPECTED_ARCHIVE_ROWS
        ):
            raise ReplayABMigrationError(
                f"common archive is not a valid common prefix under {name} policy"
            )
    return state, evidence_rows, source_main_equality_sha256


def _behavioral_checkpoint_core(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: copy.deepcopy(value)
        for key, value in checkpoint.items()
        if key not in _MIGRATED_ROOT_EXCLUSIONS
    }


def _preserved_component_digests(checkpoint: Mapping[str, Any]) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, path in _SOURCE_COMPONENT_PATHS.items():
        if name in {"protected_v1", "payload"}:
            continue
        result[name] = state_digest(_nested(checkpoint, path, "migrated checkpoint"))
    result["episode_archive"] = state_digest(checkpoint.get("protected_success_replay"))
    return result


def _state_preservation() -> dict[str, Any]:
    return {
        "actor": True,
        "reference_actor": True,
        "critics": True,
        "target_critics": True,
        "actor_optimizer": True,
        "critic_optimizer": True,
        "alpha_optimizer": True,
        "log_alpha": True,
        "main_replay": True,
        "n_step_accumulator": True,
        "counters": True,
        "achievements": True,
        "normalization": True,
        "environment_state": True,
        "checkpoint_lineage": True,
        "status": True,
        "parameter_change": True,
        "distributed_runtime": True,
        "learner_numpy_rng": True,
        "learner_python_rng": True,
        "learner_torch_rng": True,
        "learner_gpu_rng": True,
        "collector_action_rng": True,
        "main_replay_rng": True,
        "protected_replay_rng": True,
        "protected_sampler_rng": True,
        "protected_replay_schema_adapted": "legacy_v1_to_episode_archive_v4_n_step",
    }


def _rng_draw_probe(state: Any) -> dict[str, Any]:
    generator = np.random.default_rng()
    try:
        generator.bit_generator.state = copy.deepcopy(state)
        integers = generator.integers(0, 2**31, size=16, dtype=np.int64)
        uniforms = generator.random(16, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ReplayABMigrationError("replay RNG state cannot produce a probe") from exc
    payload = {
        "integers": integers.tolist(),
        "uniform_float64_hex": [float(value).hex() for value in uniforms],
    }
    return {"next_draws_sha256": _json_sha256(payload), "draw_count": 32}


def _actor_probe(bundle: DistributedMigrationBundle) -> dict[str, Any]:
    torch = _torch()
    checkpoint = bundle.migrated_checkpoint
    learner = _mapping(checkpoint.get("learner"), "actor probe learner")
    identity = _mapping(bundle.distributed_continuation_identity, "actor probe identity")
    config = _mapping(identity.get("config"), "actor probe config")
    algorithm = _mapping(config.get("algorithm"), "actor probe algorithm")
    hidden_raw = algorithm.get("hidden_sizes")
    if not isinstance(hidden_raw, (list, tuple)):
        raise ReplayABMigrationError("actor probe hidden sizes are invalid")
    torch_state = torch.random.get_rng_state().clone()
    try:
        torch.manual_seed(0)
        actor = _build_actor(
            torch,
            observation_dim=_EXPECTED_OBSERVATION_DIM,
            hidden_sizes=tuple(int(value) for value in hidden_raw),
            algorithm_name="qrsac",
            pedal_modes=3,
        )
        actor.load_state_dict(copy.deepcopy(learner["actor"]), strict=True)
        observations = torch.linspace(
            -1.0,
            1.0,
            steps=4 * _EXPECTED_OBSERVATION_DIM,
            dtype=torch.float32,
        ).reshape(4, _EXPECTED_OBSERVATION_DIM)
        with torch.no_grad():
            hidden = actor.trunk(observations)
            steering_mean, _ = actor.steering_head(hidden).chunk(2, dim=-1)
            logits4 = actor.pedal_logits(hidden)
            logits3 = torch.stack(
                (
                    torch.logaddexp(logits4[:, 0], logits4[:, 3]),
                    logits4[:, 1],
                    logits4[:, 2],
                ),
                dim=1,
            )
            deterministic_pedal = torch.argmax(logits3, dim=1, keepdim=True)
            deterministic = torch.cat(
                (
                    torch.tanh(steering_mean),
                    (deterministic_pedal == 1).to(torch.float32),
                    (deterministic_pedal == 2).to(torch.float32),
                ),
                dim=1,
            )
            generator = torch.Generator(device="cpu")
            generator.set_state(
                bundle.collector_action_rng.reference_cpu_state.detach().cpu().clone()
            )
            stochastic = actor.sample(observations, generator=generator)
        return {
            "fixed_observations_sha256": state_digest(observations),
            "distribution_sha256": state_digest(
                {"steering_mean": steering_mean, "projected_pedal_logits": logits3}
            ),
            "deterministic_actions_sha256": state_digest(deterministic),
            "stochastic_actions_sha256": state_digest(stochastic),
            "collector_state_after_probe_sha256": hashlib.sha256(
                _torch_rng_bytes(generator.get_state())
            ).hexdigest(),
        }
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise ReplayABMigrationError("actor equivalence probe failed") from exc
    finally:
        torch.random.set_rng_state(torch_state)


def _arm_bundle(
    *,
    arm: ReplayABArmSpec,
    source_path: Path,
    source: Mapping[str, Any],
    target_config: ProjectConfig,
    target_identity: Mapping[str, Any],
    archive_state: Mapping[str, Any],
    evidence_rows: Sequence[Mapping[str, Any]],
    source_main_equality_sha256: str,
    learner_rng: Any,
    collector_rng: Any,
    collector_evidence: Mapping[str, Any],
) -> DistributedMigrationBundle:
    source_identity = _mapping(source.get("continuation_identity"), "source continuation identity")
    migrated = copy.deepcopy(dict(source))
    migrated["kind"] = "distributed_branch_bootstrap"
    migrated["config"] = config_summary(target_config)
    migrated["continuation_identity"] = copy.deepcopy(dict(target_identity))
    migrated["protected_success_replay"] = copy.deepcopy(dict(archive_state))
    common_core = _behavioral_checkpoint_core(migrated)
    protected_digest = elite_state_digest(archive_state)
    source_protected_rng = _nested(
        source,
        ("protected_success_replay", "replay", "rng_state"),
        "source protected RNG",
    )
    replay_rng = _nested(migrated, ("replay", "rng_state"), "migrated main RNG")
    archive_replay_rng = _nested(
        migrated,
        ("protected_success_replay", "replay", "rng_state"),
        "migrated protected RNG",
    )
    archive_sampler_rng = _nested(
        migrated,
        ("protected_success_replay", "sampler_rng_state"),
        "migrated protected sampler RNG",
    )
    parent_torch_rng_sha = hashlib.sha256(
        _torch_rng_bytes(_nested(source, ("learner", "torch_random_state"), "source torch RNG"))
    ).hexdigest()
    rng_preservation = {
        "method": RNG_STATE_PRESERVATION,
        "learner_gpu_state_sha256": learner_rng.reference_cpu_state_sha256,
        "collector_action_state_sha256": collector_rng.reference_cpu_state_sha256,
        "main_replay_rng_state_sha256": state_digest(replay_rng),
        "protected_replay_rng_state_sha256": state_digest(archive_replay_rng),
        "protected_sampler_rng_state_sha256": state_digest(archive_sampler_rng),
        "sampler_rng_provenance": "exact_source_protected_replay_rng_state",
        **copy.deepcopy(dict(collector_evidence)),
    }
    branch = {
        "schema_version": 1,
        "kind": QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
        "experiment_schema": "paired_common_source_v1",
        "arm": arm.arm,
        "retention_policy": arm.retention_policy,
        "target_lineage_id": arm.lineage_id,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "source_kind": source.get("kind"),
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "source_continuation_identity_sha256": SOURCE_CONTINUATION_IDENTITY_SHA256,
        "source_migration_bundle_sha256": SOURCE_MIGRATION_BUNDLE_SHA256,
        "target_continuation_identity_sha256": arm.identity_sha256,
        "target_config_sha256": arm.config_sha256,
        "common_config_adaptation": {
            "checkpoint.evaluation_gate_relative_steps": {
                "from": [],
                "to": list(_EVALUATION_GATES),
            },
            "protected_replay.archive_schema": {
                "from": "protected_success_replay_v1",
                "to": "episode_success_replay_v4_n_step",
            },
            "protected_replay.top_k_episodes": {
                "from": "implicit_not_applicable",
                "to": _EXPECTED_TOP_K,
            },
        },
        "causal_config_delta": {
            "protected_replay.retention_policy": {
                "from": "legacy_fifo_success_v1",
                "to": arm.retention_policy,
            }
        },
        "legacy_finish_evidence": copy.deepcopy(list(evidence_rows)),
        "archive_adaptation": {
            "source_rows_imported": _EXPECTED_ARCHIVE_ROWS,
            "episode_ids": [item.episode_id for item in LEGACY_FINISHES],
            "chronological_finish_times_ms": [item.finish_time_ms for item in LEGACY_FINISHES],
            "chronological_episode_lengths": [item.length for item in LEGACY_FINISHES],
            "physical_layout": (
                "chronological_raw_authenticated_plus_derived_n_step_episodes_v1"
            ),
            "history_replay_valid_under": [
                FIFO_SUCCESS_POLICY,
                ELITE_TOP_K_SUCCESS_POLICY,
            ],
            "archive_state_sha256": protected_digest,
            "archive_schema_version": EpisodeSuccessReplayArchive.SCHEMA_VERSION,
            "return_semantics": copy.deepcopy(
                archive_state["return_semantics"]
            ),
            "raw_authenticated_episode_content_sha256": [
                item["raw_episode_content_sha256"]
                for item in archive_state["retained"]["episodes"]
            ],
            "derived_n_step_episode_content_sha256": [
                item["derived_replay_content_sha256"]
                for item in archive_state["retained"]["episodes"]
            ],
            "derived_archive_equals_source_main_replay": True,
            "derived_archive_source_main_equality_sha256": (
                source_main_equality_sha256
            ),
            "legacy_transition_records_rewritten": False,
            "unattested_53450_imported": False,
        },
        "actor_freeze": {
            "anchor_start_updates": _EXPECTED_ACTOR_ANCHOR,
            "unfreeze_update": _EXPECTED_ACTOR_UNFREEZE,
            "current_training_updates": SOURCE_TRAINING_UPDATES,
            "completed": True,
            "refrozen": False,
        },
        "optimizer_reset": {
            "actor_optimizer": False,
            "critic_optimizer": False,
            "alpha_optimizer": False,
            "log_alpha_preserved": True,
        },
        "state_preservation": _state_preservation(),
        "rng_preservation": rng_preservation,
    }
    bundle = DistributedMigrationBundle(
        provenance={
            "parent_checkpoint_path": str(source_path),
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "parent_checkpoint_schema_version": 2,
            "source_device": "cuda:0",
            "target_device": "cuda:0",
            "rng_derivation": RNG_STATE_PRESERVATION,
            "parent_torch_rng_sha256": parent_torch_rng_sha,
            "target_config_path": str(target_config.source_path.resolve()),
            "target_config_sha256": arm.config_sha256,
            "bitwise_equivalent_to_synchronous_stream": False,
            "equivalence_note": EQUIVALENCE_NOTE,
            "branch": branch,
        },
        source_continuation_identity=copy.deepcopy(source_identity),
        distributed_continuation_identity=copy.deepcopy(dict(target_identity)),
        migrated_checkpoint=migrated,
        integrity={
            "source_payload_sha256": _SOURCE_COMPONENT_DIGESTS["payload"],
            "migrated_payload_sha256": state_digest(migrated),
            "source_behavioral_core_sha256": state_digest(_behavioral_checkpoint_core(source)),
            "migrated_behavioral_core_sha256": state_digest(common_core),
            "source_protected_v1_sha256": _SOURCE_COMPONENT_DIGESTS["protected_v1"],
            "migrated_episode_archive_sha256": protected_digest,
            "source_component_sha256": copy.deepcopy(_SOURCE_COMPONENT_DIGESTS),
            "migrated_component_sha256": _preserved_component_digests(migrated),
            "learner_gpu_rng_state_sha256": learner_rng.reference_cpu_state_sha256,
            "collector_action_rng_state_sha256": collector_rng.reference_cpu_state_sha256,
            "main_replay_rng_state_sha256": state_digest(replay_rng),
            "protected_replay_rng_state_sha256": state_digest(archive_replay_rng),
            "protected_sampler_rng_state_sha256": state_digest(archive_sampler_rng),
            "source_protected_rng_state_sha256": state_digest(source_protected_rng),
        },
        learner_gpu_rng=copy.deepcopy(learner_rng),
        collector_action_rng=copy.deepcopy(collector_rng),
        kind=QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND,
    )
    return bundle


def create_qrsac_speed_vnext_replay_ab_pair(
    source_checkpoint: str | Path,
    *,
    expected_source_sha256: str,
    source_events_path: str | Path,
    control_config: ProjectConfig,
    treatment_config: ProjectConfig,
    collector_action_rng_state: Any,
    collector_rng_evidence: Mapping[str, Any],
) -> ReplayABMigrationPair:
    """Create both immutable arms together from one exact smoke-final checkpoint."""

    expected_source = _sha256_text(expected_source_sha256, "expected replay A/B source")
    if expected_source != SOURCE_CHECKPOINT_SHA256:
        raise ReplayABMigrationError("expected source is not the audited smoke-final checkpoint")
    source_path = Path(source_checkpoint).expanduser().resolve()
    events_path = Path(source_events_path).expanduser().resolve()
    if (
        not source_path.is_file()
        or source_path.stat().st_size != SOURCE_CHECKPOINT_BYTES
        or _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256
    ):
        raise ReplayABMigrationError("source checkpoint bytes differ from smoke-final")
    if set(collector_rng_evidence) != _COLLECTOR_EVIDENCE_FIELDS:
        raise ReplayABMigrationError("collector RNG evidence fields do not match schema")
    if (
        _sha256_text(
            collector_rng_evidence["source_migration_bundle_sha256"],
            "source migration bundle",
        )
        != SOURCE_MIGRATION_BUNDLE_SHA256
        or _sha256_text(
            collector_rng_evidence["source_collector_rng_journal_sha256"],
            "source collector journal",
        )
        != SOURCE_COLLECTOR_JOURNAL_SHA256
        or _sha256_text(
            collector_rng_evidence["source_collector_rng_record_sha256"],
            "source collector record",
        )
        != SOURCE_COLLECTOR_RECORD_SHA256
        or collector_rng_evidence["source_collector_rng_sample_count"] != SOURCE_COLLECTOR_SAMPLES
        or collector_rng_evidence["source_collector_required_actor_revision"]
        != SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION
    ):
        raise ReplayABMigrationError("collector RNG evidence is not the audited smoke state")
    journal_path = collector_rng_evidence["source_collector_rng_journal_path"]
    if not isinstance(journal_path, str) or not journal_path:
        raise ReplayABMigrationError("source collector journal path is invalid")
    applied_actor = _mapping(
        collector_rng_evidence["source_collector_applied_actor"],
        "source collector applied actor",
    )
    if (
        applied_actor.get("actor_revision") != _EXPECTED_ACTOR_REVISION
        or applied_actor.get("source_transition_id") != _EXPECTED_ACTOR_SOURCE_TRANSITION
        or applied_actor.get("source_training_updates") != _EXPECTED_ACTOR_SOURCE_UPDATES
    ):
        raise ReplayABMigrationError("collector applied actor does not match smoke-final")
    torch = _torch()
    try:
        raw_source = torch.load(source_path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ReplayABMigrationError("could not load smoke-final checkpoint") from exc
    if not isinstance(raw_source, dict):
        raise ReplayABMigrationError("smoke-final checkpoint root must be an object")
    source = copy.deepcopy(raw_source)
    _validate_source_checkpoint(source)
    source_identity = _mapping(source.get("continuation_identity"), "source identity")
    control_identity = _validate_target_config(
        control_config, arm=CONTROL_ARM, source_identity=source_identity
    )
    treatment_identity = _validate_target_config(
        treatment_config, arm=TREATMENT_ARM, source_identity=source_identity
    )
    control_common, control_policy = _arm_config_without_policy(control_identity)
    treatment_common, treatment_policy = _arm_config_without_policy(treatment_identity)
    if (
        control_common != treatment_common
        or control_policy != FIFO_SUCCESS_POLICY
        or treatment_policy != ELITE_TOP_K_SUCCESS_POLICY
    ):
        raise ReplayABMigrationError(
            "arm normalized configs differ beyond protected retention policy"
        )
    (
        archive_state,
        evidence_rows,
        source_main_equality_sha256,
    ) = _build_common_archive(source, events_path)
    runtime = _mapping(source.get("distributed_runtime"), "source runtime")
    learner_derivation = _mapping(
        runtime.get("learner_gpu_rng_derivation"), "source learner RNG derivation"
    )
    collector_derivation = _mapping(
        runtime.get("collector_action_rng_derivation"), "source collector RNG derivation"
    )
    learner_rng = _preserve_distributed_rng_stream(
        learner_derivation,
        runtime.get("learner_gpu_generator_state"),
        domain="learner_gpu",
        target_state_semantics=LEARNER_GPU_EXACT_STATE_SEMANTICS,
    )
    collector_rng = _preserve_distributed_rng_stream(
        collector_derivation,
        collector_action_rng_state,
        domain="collector_action",
        target_state_semantics=COLLECTOR_ACTION_EXACT_STATE_SEMANTICS,
    )
    if (
        learner_rng.reference_cpu_state_sha256 != SOURCE_LEARNER_GPU_STATE_SHA256
        or len(_torch_rng_bytes(learner_rng.reference_cpu_state)) != SOURCE_LEARNER_GPU_STATE_BYTES
        or collector_rng.reference_cpu_state_sha256 != SOURCE_COLLECTOR_STATE_SHA256
        or len(_torch_rng_bytes(collector_rng.reference_cpu_state)) != SOURCE_COLLECTOR_STATE_BYTES
    ):
        raise ReplayABMigrationError("advanced distributed RNG state is not authoritative")
    control = _arm_bundle(
        arm=CONTROL_ARM,
        source_path=source_path,
        source=source,
        target_config=control_config,
        target_identity=control_identity,
        archive_state=archive_state,
        evidence_rows=evidence_rows,
        source_main_equality_sha256=source_main_equality_sha256,
        learner_rng=learner_rng,
        collector_rng=collector_rng,
        collector_evidence=collector_rng_evidence,
    )
    treatment = _arm_bundle(
        arm=TREATMENT_ARM,
        source_path=source_path,
        source=source,
        target_config=treatment_config,
        target_identity=treatment_identity,
        archive_state=archive_state,
        evidence_rows=evidence_rows,
        source_main_equality_sha256=source_main_equality_sha256,
        learner_rng=learner_rng,
        collector_rng=collector_rng,
        collector_evidence=collector_rng_evidence,
    )
    validate_qrsac_speed_vnext_replay_ab_bundle(control)
    validate_qrsac_speed_vnext_replay_ab_bundle(treatment)
    pair_audit = validate_qrsac_speed_vnext_replay_ab_pair(control, treatment)
    if (
        _file_sha256(source_path) != SOURCE_CHECKPOINT_SHA256
        or _file_sha256(events_path) != SOURCE_EVENTS_SHA256
    ):
        raise ReplayABMigrationError("immutable source evidence changed during migration")
    return ReplayABMigrationPair(control, treatment, pair_audit)


def _bundle_arm(bundle: DistributedMigrationBundle) -> ReplayABArmSpec:
    branch = _mapping(bundle.provenance.get("branch"), "replay A/B branch")
    arm_name = branch.get("arm")
    if arm_name not in _ARMS:
        raise ReplayABMigrationError("replay A/B arm name is invalid")
    return _ARMS[cast(Any, arm_name)]


def _validate_archive_state(state: Mapping[str, Any], arm: ReplayABArmSpec) -> None:
    if elite_state_digest(state) != state.get("integrity_sha256"):
        # elite_state_digest(state) includes integrity itself; the canonical persisted digest
        # excludes it. This first check only catches the common accidental self-hash claim.
        without_integrity = {
            key: value for key, value in state.items() if key != "integrity_sha256"
        }
        if elite_state_digest(without_integrity) != state.get("integrity_sha256"):
            raise ReplayABMigrationError("episode archive integrity mismatch")
    for policy in (arm.retention_policy, FIFO_SUCCESS_POLICY, ELITE_TOP_K_SUCCESS_POLICY):
        archive = _load_archive_under_policy(state, policy)
        metadata = archive.retained_metadata
        if (
            [item.episode_id for item in metadata] != [spec.episode_id for spec in LEGACY_FINISHES]
            or [item.episode_time_ms for item in metadata]
            != [spec.finish_time_ms for spec in LEGACY_FINISHES]
            or [item.terminal_transition_id for item in metadata]
            != [spec.terminal_transition_id for spec in LEGACY_FINISHES]
            or [item.length for item in metadata] != [spec.length for spec in LEGACY_FINISHES]
            or any(
                item.time_attestation_kind != "legacy_metrics_event_chain_v1" for item in metadata
            )
            or [item.terminal_transition_sha256 for item in metadata]
            != [spec.terminal_transition_sha256 for spec in LEGACY_FINISHES]
            or [item.time_evidence_sha256 for item in metadata]
            != [row["evidence_sha256"] for row in _expected_finish_evidence()]
        ):
            raise ReplayABMigrationError("episode archive attestation metadata mismatch")
        if (
            archive.successful_episodes_observed != 3
            or archive.successful_transitions_observed != _EXPECTED_ARCHIVE_ROWS
            or archive.size != _EXPECTED_ARCHIVE_ROWS
            or archive.sampling_update_batches != 0
            or archive.protected_samples_drawn != 0
        ):
            raise ReplayABMigrationError("episode archive counters are inconsistent")
    replay_rng = _nested(state, ("replay", "rng_state"), "archive replay RNG")
    sampler_rng = _nested(state, ("sampler_rng_state",), "archive sampler RNG")
    if (
        state_digest(replay_rng) != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or state_digest(sampler_rng) != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or state_digest(replay_rng) != state_digest(sampler_rng)
    ):
        raise ReplayABMigrationError("archive replay/sampler RNG provenance mismatch")


def validate_qrsac_speed_vnext_replay_ab_bundle(
    bundle: DistributedMigrationBundle,
) -> None:
    """Fail closed unless one arm is the exact approved common-source migration."""

    if bundle.kind != QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND:
        raise ReplayABMigrationError("replay A/B bundle kind mismatch")
    arm = _bundle_arm(bundle)
    provenance = bundle.provenance
    expected_provenance = {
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
    }
    if set(provenance) != expected_provenance:
        raise ReplayABMigrationError("replay A/B provenance fields do not match schema")
    if (
        provenance.get("parent_checkpoint_sha256") != SOURCE_CHECKPOINT_SHA256
        or provenance.get("parent_checkpoint_schema_version") != 2
        or provenance.get("source_device") != "cuda:0"
        or provenance.get("target_device") != "cuda:0"
        or provenance.get("rng_derivation") != RNG_STATE_PRESERVATION
        or provenance.get("target_config_sha256") != arm.config_sha256
        or provenance.get("bitwise_equivalent_to_synchronous_stream") is not False
        or provenance.get("equivalence_note") != EQUIVALENCE_NOTE
    ):
        raise ReplayABMigrationError("replay A/B provenance boundary mismatch")
    _sha256_text(provenance.get("parent_torch_rng_sha256"), "parent torch RNG")
    source_identity = _validate_identity(
        bundle.source_continuation_identity, "replay A/B source identity"
    )
    target_identity = _validate_identity(
        bundle.distributed_continuation_identity, "replay A/B target identity"
    )
    if (
        source_identity.get("sha256") != SOURCE_CONTINUATION_IDENTITY_SHA256
        or target_identity.get("sha256") != arm.identity_sha256
        or target_identity.get("config")
        != _expected_target_config(source_identity, retention_policy=arm.retention_policy)
    ):
        raise ReplayABMigrationError("replay A/B continuation identity mismatch")
    branch = _mapping(provenance.get("branch"), "replay A/B branch")
    expected_branch_fields = {
        "schema_version",
        "kind",
        "experiment_schema",
        "arm",
        "retention_policy",
        "target_lineage_id",
        "pure_rl",
        "manual_or_demonstration_data",
        "source_kind",
        "source_environment_steps",
        "source_training_updates",
        "source_transition_sha256",
        "source_continuation_identity_sha256",
        "source_migration_bundle_sha256",
        "target_continuation_identity_sha256",
        "target_config_sha256",
        "common_config_adaptation",
        "causal_config_delta",
        "legacy_finish_evidence",
        "archive_adaptation",
        "actor_freeze",
        "optimizer_reset",
        "state_preservation",
        "rng_preservation",
    }
    if set(branch) != expected_branch_fields:
        raise ReplayABMigrationError("replay A/B branch fields do not match schema")
    if (
        branch.get("schema_version") != 1
        or branch.get("kind") != QRSAC_SPEED_VNEXT_REPLAY_AB_BRANCH_KIND
        or branch.get("experiment_schema") != "paired_common_source_v1"
        or branch.get("arm") != arm.arm
        or branch.get("retention_policy") != arm.retention_policy
        or branch.get("target_lineage_id") != arm.lineage_id
        or branch.get("pure_rl") is not True
        or branch.get("manual_or_demonstration_data") is not False
        or branch.get("source_kind") != "distributed_final"
        or branch.get("source_environment_steps") != SOURCE_ENVIRONMENT_STEPS
        or branch.get("source_training_updates") != SOURCE_TRAINING_UPDATES
        or branch.get("source_transition_sha256") != SOURCE_TRANSITION_SHA256
        or branch.get("source_continuation_identity_sha256") != SOURCE_CONTINUATION_IDENTITY_SHA256
        or branch.get("source_migration_bundle_sha256") != SOURCE_MIGRATION_BUNDLE_SHA256
        or branch.get("target_continuation_identity_sha256") != arm.identity_sha256
        or branch.get("target_config_sha256") != arm.config_sha256
        or branch.get("legacy_finish_evidence") != _expected_finish_evidence()
        or branch.get("state_preservation") != _state_preservation()
    ):
        raise ReplayABMigrationError("replay A/B branch declaration mismatch")
    if branch.get("causal_config_delta") != {
        "protected_replay.retention_policy": {
            "from": "legacy_fifo_success_v1",
            "to": arm.retention_policy,
        }
    }:
        raise ReplayABMigrationError("replay A/B causal config delta is not isolated")
    freeze = _mapping(branch.get("actor_freeze"), "replay A/B actor freeze")
    if freeze != {
        "anchor_start_updates": _EXPECTED_ACTOR_ANCHOR,
        "unfreeze_update": _EXPECTED_ACTOR_UNFREEZE,
        "current_training_updates": SOURCE_TRAINING_UPDATES,
        "completed": True,
        "refrozen": False,
    }:
        raise ReplayABMigrationError("replay A/B actor freeze was not preserved complete")
    checkpoint = bundle.migrated_checkpoint
    if (
        checkpoint.get("kind") != "distributed_branch_bootstrap"
        or checkpoint.get("continuation_identity") != target_identity
        or _normalized_continuation_config(_mapping(checkpoint.get("config"), "migrated config"))
        != target_identity.get("config")
    ):
        raise ReplayABMigrationError("migrated checkpoint target metadata mismatch")
    guard = _mapping(
        _nested(checkpoint, ("learner", "policy_guard"), "migrated policy guard"),
        "migrated policy guard",
    )
    if (
        guard.get("anchor_start_updates") != _EXPECTED_ACTOR_ANCHOR
        or guard.get("unfreeze_update") != _EXPECTED_ACTOR_UNFREEZE
        or _nested(checkpoint, ("learner", "updates"), "migrated learner")
        != SOURCE_TRAINING_UPDATES
    ):
        raise ReplayABMigrationError("migrated checkpoint refroze the actor")
    archive_state = _mapping(checkpoint.get("protected_success_replay"), "migrated episode archive")
    _validate_archive_state(archive_state, arm)
    integrity = _mapping(bundle.integrity, "replay A/B integrity")
    expected_integrity_fields = {
        "source_payload_sha256",
        "migrated_payload_sha256",
        "source_behavioral_core_sha256",
        "migrated_behavioral_core_sha256",
        "source_protected_v1_sha256",
        "migrated_episode_archive_sha256",
        "source_component_sha256",
        "migrated_component_sha256",
        "learner_gpu_rng_state_sha256",
        "collector_action_rng_state_sha256",
        "main_replay_rng_state_sha256",
        "protected_replay_rng_state_sha256",
        "protected_sampler_rng_state_sha256",
        "source_protected_rng_state_sha256",
    }
    if set(integrity) != expected_integrity_fields:
        raise ReplayABMigrationError("replay A/B integrity fields do not match schema")
    if (
        integrity.get("source_payload_sha256") != _SOURCE_COMPONENT_DIGESTS["payload"]
        or integrity.get("migrated_payload_sha256") != state_digest(checkpoint)
        or integrity.get("migrated_behavioral_core_sha256")
        != state_digest(_behavioral_checkpoint_core(checkpoint))
        or integrity.get("source_protected_v1_sha256") != _SOURCE_COMPONENT_DIGESTS["protected_v1"]
        or integrity.get("migrated_episode_archive_sha256") != elite_state_digest(archive_state)
        or integrity.get("source_component_sha256") != _SOURCE_COMPONENT_DIGESTS
        or integrity.get("migrated_component_sha256") != _preserved_component_digests(checkpoint)
    ):
        raise ReplayABMigrationError("replay A/B checkpoint integrity mismatch")
    migrated_components = _mapping(
        integrity.get("migrated_component_sha256"), "migrated components"
    )
    for name, expected in _SOURCE_COMPONENT_DIGESTS.items():
        if name in {"payload", "protected_v1"}:
            continue
        if migrated_components.get(name) != expected:
            raise ReplayABMigrationError(f"replay A/B changed preserved {name} state")
    if (
        bundle.learner_gpu_rng.reference_cpu_state_sha256 != SOURCE_LEARNER_GPU_STATE_SHA256
        or bundle.collector_action_rng.reference_cpu_state_sha256 != SOURCE_COLLECTOR_STATE_SHA256
        or integrity.get("learner_gpu_rng_state_sha256") != SOURCE_LEARNER_GPU_STATE_SHA256
        or integrity.get("collector_action_rng_state_sha256") != SOURCE_COLLECTOR_STATE_SHA256
        or integrity.get("main_replay_rng_state_sha256") != SOURCE_MAIN_REPLAY_RNG_SHA256
        or integrity.get("protected_replay_rng_state_sha256") != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or integrity.get("protected_sampler_rng_state_sha256") != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or integrity.get("source_protected_rng_state_sha256") != SOURCE_PROTECTED_REPLAY_RNG_SHA256
    ):
        raise ReplayABMigrationError("replay A/B RNG integrity mismatch")
    rng = _mapping(branch.get("rng_preservation"), "replay A/B RNG preservation")
    if (
        rng.get("method") != RNG_STATE_PRESERVATION
        or rng.get("learner_gpu_state_sha256") != SOURCE_LEARNER_GPU_STATE_SHA256
        or rng.get("collector_action_state_sha256") != SOURCE_COLLECTOR_STATE_SHA256
        or rng.get("main_replay_rng_state_sha256") != SOURCE_MAIN_REPLAY_RNG_SHA256
        or rng.get("protected_replay_rng_state_sha256") != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or rng.get("protected_sampler_rng_state_sha256") != SOURCE_PROTECTED_REPLAY_RNG_SHA256
        or rng.get("sampler_rng_provenance") != "exact_source_protected_replay_rng_state"
        or rng.get("source_migration_bundle_sha256") != SOURCE_MIGRATION_BUNDLE_SHA256
        or rng.get("source_collector_rng_journal_sha256") != SOURCE_COLLECTOR_JOURNAL_SHA256
        or rng.get("source_collector_rng_record_sha256") != SOURCE_COLLECTOR_RECORD_SHA256
        or rng.get("source_collector_rng_sample_count") != SOURCE_COLLECTOR_SAMPLES
        or rng.get("source_collector_required_actor_revision")
        != SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION
    ):
        raise ReplayABMigrationError("replay A/B RNG provenance mismatch")


def validate_qrsac_speed_vnext_replay_ab_pair(
    control: DistributedMigrationBundle,
    treatment: DistributedMigrationBundle,
) -> dict[str, Any]:
    """Validate causal isolation and return a JSON-safe common-state audit."""

    validate_qrsac_speed_vnext_replay_ab_bundle(control)
    validate_qrsac_speed_vnext_replay_ab_bundle(treatment)
    if _bundle_arm(control) != CONTROL_ARM or _bundle_arm(treatment) != TREATMENT_ARM:
        raise ReplayABMigrationError("paired migrations are not control then treatment")
    control_common, control_policy = _arm_config_without_policy(
        control.distributed_continuation_identity
    )
    treatment_common, treatment_policy = _arm_config_without_policy(
        treatment.distributed_continuation_identity
    )
    if (
        control_common != treatment_common
        or control_policy != FIFO_SUCCESS_POLICY
        or treatment_policy != ELITE_TOP_K_SUCCESS_POLICY
    ):
        raise ReplayABMigrationError("paired normalized configs have an extra causal delta")
    control_core = _behavioral_checkpoint_core(control.migrated_checkpoint)
    treatment_core = _behavioral_checkpoint_core(treatment.migrated_checkpoint)
    common_digest = state_digest(control_core)
    if common_digest != state_digest(treatment_core):
        raise ReplayABMigrationError("paired behavioral checkpoint state differs")
    control_archive = _nested(
        control.migrated_checkpoint,
        ("protected_success_replay",),
        "control archive",
    )
    treatment_archive = _nested(
        treatment.migrated_checkpoint,
        ("protected_success_replay",),
        "treatment archive",
    )
    if elite_state_digest(control_archive) != elite_state_digest(treatment_archive):
        raise ReplayABMigrationError("paired physical archive state differs")
    if state_digest(control.learner_gpu_rng.to_state_dict()) != state_digest(
        treatment.learner_gpu_rng.to_state_dict()
    ):
        raise ReplayABMigrationError("paired learner RNG provenance/state differs")
    if (
        state_digest(control.collector_action_rng.to_state_dict())
        != state_digest(treatment.collector_action_rng.to_state_dict())
    ):
        raise ReplayABMigrationError("paired collector RNG provenance/state differs")
    rng_states = {
        "main_replay": _nested(
            control.migrated_checkpoint,
            ("replay", "rng_state"),
            "pair main replay RNG",
        ),
        "protected_replay": _nested(
            control.migrated_checkpoint,
            ("protected_success_replay", "replay", "rng_state"),
            "pair protected replay RNG",
        ),
        "protected_sampler": _nested(
            control.migrated_checkpoint,
            ("protected_success_replay", "sampler_rng_state"),
            "pair protected sampler RNG",
        ),
    }
    probes = {name: _rng_draw_probe(state) for name, state in rng_states.items()}
    control_actor_probe = _actor_probe(control)
    treatment_actor_probe = _actor_probe(treatment)
    if control_actor_probe != treatment_actor_probe:
        raise ReplayABMigrationError("paired actor outputs differ before retention diverges")
    control_archive_mapping = _mapping(
        control_archive, "control common episode archive"
    )
    control_archive_replay = _mapping(
        control_archive_mapping.get("replay"), "control common archive replay"
    )
    control_archive_retained = _mapping(
        control_archive_mapping.get("retained"), "control retained archive"
    )
    retained_episodes = control_archive_retained.get("episodes")
    if not isinstance(retained_episodes, list) or not all(
        isinstance(item, Mapping) for item in retained_episodes
    ):
        raise ReplayABMigrationError("control retained archive metadata is invalid")
    archive_adaptation = _mapping(
        _mapping(
            control.provenance.get("branch"), "control branch"
        ).get("archive_adaptation"),
        "control archive adaptation",
    )
    return {
        "schema_version": 1,
        "kind": "qrsac_speed_vnext_replay_ab_pair_audit_v1",
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_events_sha256": SOURCE_EVENTS_SHA256,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "control": {
            "arm": CONTROL_ARM.arm,
            "retention_policy": CONTROL_ARM.retention_policy,
            "config_sha256": CONTROL_CONFIG_SHA256,
            "continuation_identity_sha256": CONTROL_IDENTITY_SHA256,
            "lineage_id": CONTROL_ARM.lineage_id,
        },
        "treatment": {
            "arm": TREATMENT_ARM.arm,
            "retention_policy": TREATMENT_ARM.retention_policy,
            "config_sha256": TREATMENT_CONFIG_SHA256,
            "continuation_identity_sha256": TREATMENT_IDENTITY_SHA256,
            "lineage_id": TREATMENT_ARM.lineage_id,
        },
        "only_causal_normalized_config_delta": {
            "protected_replay.retention_policy": {
                "control": FIFO_SUCCESS_POLICY,
                "treatment": ELITE_TOP_K_SUCCESS_POLICY,
            }
        },
        "allowed_noncausal_differences": [
            "experiment/name",
            "checkpoint/root",
            "metrics/root",
            "config/source_path",
            "continuation_identity/sha256",
            "bundle_target_config_path",
            "branch_arm",
            "branch_target_lineage_id",
        ],
        "common_behavioral_state_sha256": common_digest,
        "common_episode_archive_sha256": elite_state_digest(control_archive),
        "canonical_archive_state_sha256": state_digest(control_archive_mapping),
        "canonical_archive_data_sha256": state_digest(
            control_archive_replay.get("data")
        ),
        "canonical_archive_raw_episodes_sha256": state_digest(
            control_archive_mapping.get("raw_episodes")
        ),
        "common_return_semantics": copy.deepcopy(
            control_archive_mapping.get("return_semantics")
        ),
        "common_raw_episode_content_sha256": [
            item["raw_episode_content_sha256"] for item in retained_episodes
        ],
        "common_derived_episode_content_sha256": [
            item["derived_replay_content_sha256"] for item in retained_episodes
        ],
        "derived_archive_equals_source_main_replay": (
            archive_adaptation.get(
                "derived_archive_equals_source_main_replay"
            )
        ),
        "derived_archive_source_main_equality_sha256": (
            archive_adaptation.get(
                "derived_archive_source_main_equality_sha256"
            )
        ),
        "common_learner_gpu_rng_sha256": SOURCE_LEARNER_GPU_STATE_SHA256,
        "common_collector_action_rng_sha256": SOURCE_COLLECTOR_STATE_SHA256,
        "common_main_replay_rng_sha256": SOURCE_MAIN_REPLAY_RNG_SHA256,
        "common_protected_replay_rng_sha256": SOURCE_PROTECTED_REPLAY_RNG_SHA256,
        "common_protected_sampler_rng_sha256": SOURCE_PROTECTED_REPLAY_RNG_SHA256,
        "next_random_draw_probes": probes,
        "actor_probe": control_actor_probe,
        "legacy_finish_times_ms": [spec.finish_time_ms for spec in LEGACY_FINISHES],
        "legacy_terminal_transition_ids": [spec.terminal_transition_id for spec in LEGACY_FINISHES],
        "legacy_53450_imported": False,
        "actor_freeze_completed": True,
        "causal_isolation_verified": True,
    }
