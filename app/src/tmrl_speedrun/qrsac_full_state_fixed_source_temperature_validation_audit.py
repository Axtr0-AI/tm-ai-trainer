"""Read-only, exact50k FULL-C78/n5 fixed-temperature audit.

Historical fresh/n1 and entropy-2 consumers are not modified or reinterpreted.
An audit pass proves bounded custody/learning/safe shutdown, never performance or
permission to promote, resume, or run indefinitely. No native APIs are queried.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import numpy as np

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_soft_return_pair_validation_audit as common
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as primitives
from tmrl_speedrun import reserved_rng_audit as reserved
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.async_durability import LearnerCheckpointWatermark
from tmrl_speedrun.async_ipc import (
    ActorSnapshotMetadata,
    SessionHello,
    TransitionRecord,
    canonical_json_bytes,
)
from tmrl_speedrun.bounded_transition_audit import (
    verify_full_state_fixed_source_temperature_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config, normalized_algorithm_config
from tmrl_speedrun.distributed_learner import (
    DistributedResumeState,
    PolicyGuardDiagnostics,
    _core_state_digest,
    _states_matching_checkpoint_schema,
    _verify_full_state_fixed_source_temperature_installed_state,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.full_state_fixed_source_temperature_validation import (
    FULL_STATE_FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME as METADATA_FILENAME,
)
from tmrl_speedrun.full_state_fixed_source_temperature_validation import (
    FullStateFixedSourceTemperatureTransitionAuditPolicy,
    evaluation_gates,
    full_state_fixed_source_temperature_declaration,
    grouped_custody_max_bytes,
    validate_full_state_fixed_source_temperature_run,
)
from tmrl_speedrun.qrsac_full_state_fixed_source_temperature_migration import (
    BRANCH_KIND,
    CASE,
    SOURCE_ADMISSION_SHA256,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_LOG_ALPHA_SHA256,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET,
    validate_qrsac_full_state_fixed_source_temperature_bundle,
    validate_qrsac_full_state_fixed_source_temperature_initial_state,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import FreshRaceIdentityGate
from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _record_path
from tmrl_speedrun.qrsac_persistence_learning_validation_audit import _audit_immediate_neutral
from tmrl_speedrun.qrsac_soft_return_pair_migration import _preserve_global_rng
from tmrl_speedrun.reward import REWARD_COMPONENTS

AUDIT_KIND = "qrsac_full_state_fixed_source_temperature_whole_validation_audit_v1"
DECLARATION_KEY = "full_state_fixed_source_temperature_validation"
INSTALLED_TARGET_ENTROPY = -1.0 + 0.98 * math.log(4.0)
_same, _pin, _json = common._same, common._pin, common._json
_INITIAL_FIELDS = (
    "learner",
    "replay",
    "protected_success_replay",
    "n_step_accumulator",
    "counters",
    "achievements",
    "normalization",
    "environment_state",
)


@dataclass(frozen=True, slots=True)
class FullStateFixedSourceTemperatureExpectations(shared.SmokeExpectations):
    new_steps: int = 50000

    def __post_init__(self) -> None:
        evaluation_gates(self.new_steps)
        validate_full_state_fixed_source_temperature_run(self.run_id, self.lineage_id)
        for name, expected in {
            "identity_sha256": TARGET["identity_sha256"],
            "parent_sha256": SOURCE_CHECKPOINT_SHA256,
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "chain_anchor_sha256": SOURCE_TRANSITION_SHA256,
        }.items():
            actual = getattr(self, name)
            if type(actual) is not type(expected) or actual != expected:
                raise shared.QRSACSmokeAuditError("FULL fixed expectations " + name)


def _adam_delta(before: Mapping[str, Any], after: Mapping[str, Any], delta: int) -> None:
    """Inherit each populated parameter's own step; never assume a fresh Adam."""
    shared._integer(delta, "Adam update delta")
    _same(after["param_groups"], before["param_groups"], "unchanged Adam parameter groups")
    initial, final = before["state"], after["state"]
    parameters = [p for group in before["param_groups"] for p in group["params"]]
    registered = set(parameters)
    if len(registered) != len(parameters):
        raise shared.QRSACSmokeAuditError("duplicate Adam parameter identity")
    if not initial or set(initial) != registered or set(final) != registered:
        raise shared.QRSACSmokeAuditError("all inherited Adam moments must remain populated")
    for parameter in registered:
        for state in (initial[parameter], final[parameter]):
            shared._tensor_tree_audit(state, "finite populated Adam")
            _same(set(state), {"step", "exp_avg", "exp_avg_sq"}, "complete Adam moments")
        old, new = initial[parameter]["step"], final[parameter]["step"]
        if any(not _torch().is_tensor(x) or x.ndim != 0 for x in (old, new)):
            raise shared.QRSACSmokeAuditError("scalar tensor Adam steps required")
        old_value, new_value = float(old.item()), float(new.item())
        if not math.isfinite(old_value) or old_value < 1 or old_value != int(old_value):
            raise shared.QRSACSmokeAuditError("source Adam is not advanced populated state")
        _same(new_value, old_value + delta, "exact inherited per-parameter Adam increment")


def _fixed_temperature(learner: Mapping[str, Any], initial: Mapping[str, Any]) -> None:
    _same(learner.get("temperature_control"), {"mode": "fixed_source_v1"}, "fixed mode")
    tensor, torch = learner["log_alpha"], _torch()
    if (
        not torch.is_tensor(tensor)
        or tensor.dtype != torch.float32
        or tensor.ndim != 0
        or not bool(torch.isfinite(tensor).item())
    ):
        raise shared.QRSACSmokeAuditError("source log-alpha must remain finite float32 scalar")
    _same(state_digest(tensor), SOURCE_LOG_ALPHA_SHA256, "exact source log-alpha")
    _same(tensor, initial["log_alpha"], "source temperature bitwise unchanged")
    _same(learner["alpha_optimizer"], initial["alpha_optimizer"], "populated alpha Adam unchanged")
    _adam_delta(initial["alpha_optimizer"], learner["alpha_optimizer"], 0)


def _learning(
    payload: Mapping[str, Any],
    initial: Mapping[str, Any],
    relative: int,
) -> dict[str, Any]:
    learner, source = payload["learner"], initial["learner"]
    _same(learner["updates"], SOURCE_TRAINING_UPDATES + relative, "advanced learner update cursor")
    _same(
        normalized_algorithm_config(learner["config"]),
        normalized_algorithm_config(source["config"]),
        "source n5 learning algorithm unchanged",
    )
    for key in ("anchor_start_updates", "unfreeze_update", "reference_actor", "config"):
        _same(learner["policy_guard"][key], source["policy_guard"][key], "inherited guard " + key)
    _same(source["policy_guard"]["anchor_start_updates"], 1250445, "original freeze anchor")
    _same(source["policy_guard"]["unfreeze_update"], 1255445, "completed original freeze")
    diagnostics = PolicyGuardDiagnostics.from_state_dict(
        payload["distributed_runtime"]["policy_guard_diagnostics"]
    )
    start = PolicyGuardDiagnostics.from_state_dict(
        initial["distributed_runtime"]["policy_guard_diagnostics"]
    )
    attempts = shared._actor_updates_in_window(
        starting_updates=SOURCE_TRAINING_UPDATES,
        ending_updates=SOURCE_TRAINING_UPDATES + relative,
        freeze_boundary=1255445,
        interval=4,
    )
    guard = shared._audit_exploration_guard_counters(
        learner=diagnostics.to_snapshot_fields(),
        source=start,
        scheduled_attempts=attempts,
        new_steps=relative,
        maximum_step_kl=0.001,
    )
    accepted = diagnostics.actor_updates_applied - start.actor_updates_applied
    if accepted <= 0:
        raise shared.QRSACSmokeAuditError("FULL fixed pilot did not apply guarded actor updates")
    _adam_delta(source["actor_optimizer"], learner["actor_optimizer"], accepted)
    _adam_delta(source["critic_optimizer"], learner["critic_optimizer"], relative)
    _fixed_temperature(learner, source)
    for key in ("actor", "actor_optimizer", "critic", "critic_optimizer", "target_critic"):
        shared._tensor_tree_audit(learner[key], "finite evolved " + key)
        if state_digest(learner[key]) == state_digest(source[key]):
            raise shared.QRSACSmokeAuditError("FULL fixed learning state did not evolve: " + key)
    if state_digest(payload["distributed_runtime"]["learner_gpu_generator_state"]) == state_digest(
        initial["distributed_runtime"]["learner_gpu_generator_state"]
    ):
        raise shared.QRSACSmokeAuditError("inherited learner RNG never advanced")
    return {
        "new_updates": relative,
        "new_actor_optimizer_steps": accepted,
        "new_critic_optimizer_steps": relative,
        "new_alpha_optimizer_steps": 0,
        "actor_step_kl_guard": guard,
        "alpha_entire_populated_adam_unchanged": True,
        "log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
        "actor_freeze_restarted": False,
        "source_full_state_not_reset": True,
    }


def _checkpoint(
    path: Path,
    digest: str,
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    bundle_sha: str,
    run_id: str,
    relative: int,
    kind: str,
    pins: dict[Path, str],
) -> tuple[dict[str, Any], DistributedResumeState | None]:
    _pin(path, pins, digest)
    env, updates = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
    loaded = None
    with _preserve_global_rng(), shared._project_working_directory(config.source_path):
        if kind == "distributed_initial":
            _same(relative, 0, "initial FULL is source boundary")
            payload = shared._mapping(
                _torch().load(path, map_location="cpu", weights_only=False), "initial FULL"
            )
            _initial_preservation(payload, bundle)
        else:
            loader = (
                load_distributed_resume_checkpoint
                if kind == "distributed_final"
                else load_distributed_evaluation_checkpoint
            )
            loaded = loader(
                path,
                expected_checkpoint_sha256=digest,
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=TARGET["identity_sha256"],
                run_id=run_id,
                lineage_id=TARGET["lineage_id"],
            )
            payload = loaded.payload
        for key, value in {
            "schema_version": 2,
            "kind": kind,
            "training_source": "continued_pure_rl_policy",
            "effective_device": "cuda:0",
        }.items():
            _same(payload.get(key), value, "FULL checkpoint " + key)
        _same(
            payload["continuation_identity"],
            bundle.distributed_continuation_identity,
            "FULL continuation identity",
        )
        _same(payload["counters"]["environment_steps"], env, "FULL environment cursor")
        _same(payload["counters"]["training_updates"], updates, "FULL update cursor")
        learner, runtime = payload["learner"], payload["distributed_runtime"]
        portable = copy.deepcopy(learner)
        portable["config"]["device"] = "cpu"
        model = SACLearner(
            106,
            replace(config.algorithm, device="cpu"),
            seed=config.experiment.seed,
            policy_guard=config.policy_guard,
            temperature_control=config.temperature_control,
        )
        model.load_state_dict(portable)  # Finite model/optimizer/RNG and strict architecture.
        _fixed_temperature(learner, bundle.migrated_checkpoint["learner"])
        for key, value in {
            "schema_version": 2,
            "run_id": run_id,
            "lineage_id": TARGET["lineage_id"],
            "migration_bundle_sha256": bundle_sha,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "transition_id": env,
            "service_generation": 0,
            "resume_parent_checkpoint_sha256": None,
            "resume_parent_transition_id": None,
            "resume_parent_transition_sha256": None,
            "environment_temporal_state_restored": False,
        }.items():
            _same(runtime.get(key), value, "new FULL service " + key)
        for key, derivation in (
            ("learner_gpu_rng_derivation", bundle.learner_gpu_rng),
            ("collector_action_rng_derivation", bundle.collector_action_rng),
        ):
            _same(runtime[key], derivation.to_state_dict(), "preserved RNG provenance " + key)
        _same(
            runtime["core_state_sha256"],
            _core_state_digest(
                learner,
                payload["replay"],
                runtime["learner_gpu_generator_state"],
                payload["protected_success_replay"],
                payload["n_step_accumulator"],
            ),
            "FULL persisted core digest",
        )
        for key in ("normalization", "environment_state"):
            _same(payload[key], bundle.migrated_checkpoint[key], "unchanged FULL " + key)
        for key in ("root_checkpoint_sha256", "parent_checkpoint_sha256"):
            _same(payload["lineage"][key], SOURCE_CHECKPOINT_SHA256, "new lineage " + key)
        _same(
            payload["lineage"]["parent_counters"],
            bundle.migrated_checkpoint["counters"],
            "inherited parent counters",
        )
        _same(
            payload["lineage"]["substrate_migration"]["kind"], BRANCH_KIND, "typed FULL migration"
        )
        if relative == 0:
            for key, value in {
                "transition_sha256": SOURCE_TRANSITION_SHA256,
                "actor_revision": 0,
                "actor_source_transition_id": SOURCE_ENVIRONMENT_STEPS,
                "actor_source_training_updates": SOURCE_TRAINING_UPDATES,
                "resume_eligible": False,
            }.items():
                _same(runtime.get(key), value, "initial inherited " + key)
            _same(
                payload["status"], {"stopped_reason": None, "interrupted": False}, "initial status"
            )
            _verify_full_state_fixed_source_temperature_installed_state(
                bundle=bundle,
                learner_state=learner,
                replay_state=payload["replay"],
                generator_state=runtime["learner_gpu_generator_state"],
                protected_state=payload["protected_success_replay"],
                n_step_state=payload["n_step_accumulator"],
                diagnostics=PolicyGuardDiagnostics.from_state_dict(
                    runtime["policy_guard_diagnostics"]
                ),
                installed_temperature_control=config.temperature_control,
                installed_target_entropy=INSTALLED_TARGET_ENTROPY,
            )
    _pin(path, pins)
    return payload, loaded


def _initial_preservation(
    payload: Mapping[str, Any],
    bundle: DistributedMigrationBundle,
) -> None:
    """Normalize only recognized additive defaults, never state or evidence history."""
    source = bundle.migrated_checkpoint
    source_data = source["replay"].get("data")
    observed_data = payload["replay"].get("data")
    if (
        isinstance(source_data, Mapping)
        and "n_steps" not in source_data
        and isinstance(observed_data, Mapping)
        and "n_steps" in observed_data
    ):
        horizons = observed_data["n_steps"]
        size = shared._integer(source["replay"].get("size"), "legacy occupied replay size")
        if (
            not isinstance(horizons, np.ndarray)
            or horizons.dtype != np.uint8
            or horizons.shape != (size,)
            or not bool(np.all(horizons == 1))
        ):
            raise shared.QRSACSmokeAuditError(
                "only occupied-size uint8 one-step legacy replay defaults may be projected"
            )
    learner, replay = _states_matching_checkpoint_schema(
        payload["learner"],
        payload["replay"],
        source_learner_state=source["learner"],
        source_replay_state=source["replay"],
    )
    _same(learner, source["learner"], "exact initial learner after known additive defaults")
    _same(replay, source["replay"], "exact initial replay after known additive defaults")
    for key in _INITIAL_FIELDS[2:]:
        _same(payload[key], source[key], "preserved initial " + key)
    _same(
        PolicyGuardDiagnostics.from_state_dict(
            payload["distributed_runtime"]["policy_guard_diagnostics"]
        ).to_state_dict(),
        PolicyGuardDiagnostics.from_state_dict(
            source["distributed_runtime"]["policy_guard_diagnostics"]
        ).to_state_dict(),
        "normalized original cumulative guard evidence preserved",
    )


def _initial_watermark(
    ready: Mapping[str, Any],
    root: Path,
    pins: dict[Path, str],
) -> tuple[Path, str]:
    raw = shared._mapping(ready.get("initial_checkpoint"), "FULL initial watermark")
    watermark = LearnerCheckpointWatermark.from_payload(raw)
    _same(raw, watermark.to_payload(), "canonical FULL initial watermark")
    for key, value in {
        "continuation_identity_sha256": TARGET["identity_sha256"],
        "checkpoint_filename": (
            f"learner-{SOURCE_ENVIRONMENT_STEPS:012d}-{SOURCE_TRAINING_UPDATES:012d}-initial.pt"
        ),
        "checkpointed_transition_sha256": SOURCE_TRANSITION_SHA256,
        "checkpointed_transition_id": SOURCE_ENVIRONMENT_STEPS,
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "actor_revision": 0,
    }.items():
        _same(getattr(watermark, key), value, "FULL initial watermark " + key)
    path = root / "checkpoints" / watermark.checkpoint_filename
    _pin(path, pins, watermark.checkpoint_sha256)
    _same(path.stat().st_size, watermark.checkpoint_bytes, "initial FULL size")
    return path, watermark.checkpoint_sha256


def _retained(
    collector_root: Path,
    learner_root: Path,
    collector: Mapping[str, Any],
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    *,
    run_id: str,
    expectations: FullStateFixedSourceTemperatureExpectations,
    final_chain: str,
    pins: dict[Path, str],
) -> tuple[tuple[TransitionRecord, ...], dict[str, Any]]:
    policy, bodies, reports = FullStateFixedSourceTemperatureTransitionAuditPolicy(), [], {}
    for role, root, payloads in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        hello = SessionHello(
            cast(Literal["collector", "learner"], role),
            run_id,
            TARGET["lineage_id"],
            TARGET["identity_sha256"],
            SOURCE_CHECKPOINT_SHA256,
            106,
            3,
            REWARD_COMPONENTS,
            SOURCE_ENVIRONMENT_STEPS + 1,
        )
        metadata_sha = None
        for payload in payloads:
            _same(
                payload.get("bounded_transition_audit"),
                policy.declaration(hello),
                "v15 declaration",
            )
            meta = shared._mapping(payload.get("bounded_transition_audit_metadata"), "v15 metadata")
            _same(set(meta), {"filename", "role", "sha256"}, "v15 metadata fields")
            _same(meta.get("filename"), METADATA_FILENAME, "explicit v15 metadata")
            _same(meta.get("role"), role, "v15 role")
            sha = shared._sha256_text(meta.get("sha256"), "v15 metadata SHA")
            if metadata_sha is not None:
                _same(sha, metadata_sha, "ready/summary same v15 metadata")
            metadata_sha = sha
        assert metadata_sha is not None
        verified = verify_full_state_fixed_source_temperature_transition_audit(
            root,
            steps=50000,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        _pin(root / METADATA_FILENAME, pins, metadata_sha)
        reports[role] = verified.report
        manifest = _json(root / "transition-log-manifest.json", pins)
        reports[role]["clean_tail"] = shared._audit_empty_manifest(
            manifest,
            role=role,
            expectations=expectations,
            final_chain=final_chain,
        )
        for entry in verified.report["generations"]:
            _pin(root / entry["filename"], pins, entry["sha256"])
        bodies.append(verified.records)
    _same(
        [r.to_payload() for r in bodies[0]],
        [r.to_payload() for r in bodies[1]],
        "both complete authenticated v15 streams",
    )
    return bodies[0], reports


def _runtime(
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    collector: Mapping[str, Any],
    loaded: DistributedResumeState,
    config: ProjectConfig,
    expectations: FullStateFixedSourceTemperatureExpectations,
    chain: str,
) -> None:
    for actual, expected in (
        (loaded.environment_steps, expectations.ending_environment_steps),
        (loaded.training_updates, expectations.ending_training_updates),
        (loaded.transition_sha256, chain),
        (loaded.clean_stop_reason, "max_environment_steps"),
        (loaded.prior_service_generation, 0),
    ):
        _same(actual, expected, "strict bounded FULL final")
    for key, value in {
        "checkpoint_filename": loaded.source_path.name,
        "checkpoint_sha256": loaded.source_sha256,
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": chain,
    }.items():
        _same(summary["latest_checkpoint"].get(key), value, "final FULL watermark " + key)
    for key, value in {
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "replay_total_inserted": expectations.ending_environment_steps,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": chain,
    }.items():
        _same(summary["learner"].get(key), value, "actual final learner " + key)
    _same(
        summary["latest_step"].get("transition_id"),
        expectations.ending_environment_steps,
        "last actual transition",
    )
    _same(summary["latest_step"].get("updates_performed"), 1, "no lost updates or warmup reset")
    metrics = summary["latest_step"]["last_metrics"]
    for key in (
        "critic_loss",
        "actor_loss",
        "entropy_alpha_loss",
        "entropy_alpha",
        "policy_entropy",
        "q_mean",
        "target_q_mean",
        "critic_gradient_norm",
        "actor_gradient_norm",
        "base_actor_loss",
        "reference_kl",
        "weighted_reference_kl",
        "quantile_spread",
        "critic_disagreement",
    ):
        shared._finite(metrics.get(key), "actual final finite metric " + key)
    map_identity = shared._mapping(collector.get("map_identity"), "actual training map")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "exact training map fingerprint",
    )
    shared._sha256_text(map_identity.get("map_sha256"), "actual training map SHA")
    if type(map_identity.get("map_uid")) is not str or not map_identity["map_uid"]:
        raise shared.QRSACSmokeAuditError("actual map UID missing")
    _same(summary.get("gpu"), ready.get("gpu"), "one native GPU attestation")


def _timing_interruption_report(
    events_path: Path,
    boundaries: Mapping[str, Any],
) -> dict[str, Any]:
    """Describe already independently proven neutral recovery, not new admission."""
    rows: list[dict[str, Any]] = []
    requested: Mapping[str, Any] | None = None
    for event in shared._EventFileSequence(events_path):
        if event.get("event") != "rebaseline":
            continue
        metrics = event["metrics"]
        if metrics["status"] == "requested":
            if requested is not None:
                raise shared.QRSACSmokeAuditError("overlapping timing markers")
            requested = event
        elif metrics["status"] == "confirmed":
            if requested is None:
                raise shared.QRSACSmokeAuditError("unpaired timing confirmation")
            request_metrics = requested["metrics"]
            request_ns = shared._integer(requested["monotonic_ns"], "timing request", minimum=1)
            confirmed_ns = shared._integer(event["monotonic_ns"], "timing confirmation", minimum=1)
            if confirmed_ns < request_ns:
                raise shared.QRSACSmokeAuditError("negative recovery duration")
            rows.append(
                {
                    "after_transition_id": event["step"],
                    "kind": metrics["kind"],
                    "trigger_reason": metrics["trigger_reason"],
                    "neutral_recovery_request_to_confirmation_ms": (confirmed_ns - request_ns)
                    / 1e6,
                    "observed_latched_action_age_s": request_metrics.get("observed_s"),
                    "transport_pause_duration_s": request_metrics.get("pause_duration_s"),
                    "no_transition_during_recovery": True,
                    "project_restart_sent": False,
                    "fresh_same_race_proof_validated_by_episode_auditor": True,
                }
            )
            requested = None
    if requested is not None:
        raise shared.QRSACSmokeAuditError("unconfirmed timing recovery")
    _same(len(rows), len(boundaries["same_race_rebaselines"]), "all proven timing recoveries")
    return {
        "count": len(rows),
        "recoveries": rows,
        "total_request_to_confirmation_ms": sum(
            row["neutral_recovery_request_to_confirmation_ms"] for row in rows
        ),
        "safe_recovery_is_not_data_corruption": True,
        "driving_time_cost_not_claimed_zero": True,
        "actual_transition_gap_durations_not_inferred_from_action_age": True,
    }


def _process_terminal(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate retained native receipts, not flags, PID queries, or process names."""
    evidence = shared._mapping(
        manifest.get("process_terminal_evidence"), "native terminal receipts"
    )
    names = ("collector", "learner", "relay-windows", "relay-wsl")
    _same(set(evidence), set(names) | {"learner-linux", "relay-wsl-linux"}, "complete actual exits")
    for name in names:
        receipt = shared._mapping(evidence[name], "retained " + name)
        _same(set(receipt), {"spawn", "terminal"}, "receipt envelope")
        spawn, terminal = receipt["spawn"], receipt["terminal"]
        _same(spawn, manifest["children"][name], "exact retained spawn " + name)
        _same(
            set(terminal),
            {
                "pid",
                "creation_filetime_100ns",
                "exit_filetime_100ns",
                "exit_code",
                "same_retained_handle",
                "forced_termination",
            },
            "native terminal fields",
        )
        for key, value in {
            "retained_spawn_handle": True,
            "creation_flags": "CREATE_NO_WINDOW",
        }.items():
            _same(spawn.get(key), value, "owned spawn " + key)
        for key in ("pid", "parent_pid", "creation_filetime_100ns"):
            shared._integer(spawn.get(key), "native spawn " + key, minimum=1)
        for key in ("executable_sha256", "command_line_sha256"):
            shared._sha256_text(spawn.get(key), "spawn " + key)
        if type(spawn.get("executable")) is not str or not spawn["executable"]:
            raise shared.QRSACSmokeAuditError("native executable identity missing")
        for key in ("pid", "creation_filetime_100ns"):
            _same(terminal.get(key), spawn[key], "same retained native identity " + key)
        for key, value in {
            "exit_code": 0,
            "same_retained_handle": True,
            "forced_termination": False,
        }.items():
            _same(terminal.get(key), value, "normal native terminal " + key)
        if (
            shared._integer(terminal.get("exit_filetime_100ns"), "exit clock", minimum=1)
            < spawn["creation_filetime_100ns"]
        ):
            raise shared.QRSACSmokeAuditError("native exit precedes process creation")
    for name, original in (
        ("learner-linux", manifest.get("native_learner_identity")),
        ("relay-wsl-linux", manifest.get("relays", {}).get("relay-wsl", {}).get("native")),
    ):
        row = shared._mapping(evidence[name], "Linux absence receipt")
        _same(
            set(row),
            {"identity", "proc_pid_absence_observed", "observed_unix_ns", "observed_monotonic_ns"},
            "Linux absence receipt fields",
        )
        identity = shared._mapping(row.get("identity"), "original Linux owner")
        _same(identity, original, "original positively verified Linux owner")
        for key in ("pid", "start_ticks"):
            shared._integer(identity.get(key), "Linux owner " + key, minimum=1)
        for key in ("boot_id", "executable", "state"):
            if type(identity.get(key)) is not str or not identity[key]:
                raise shared.QRSACSmokeAuditError("missing Linux owner " + key)
        if (
            type(identity.get("argv")) is not list
            or not identity["argv"]
            or not all(type(x) is str and x for x in identity["argv"])
            or type(identity.get("observed_states")) is not list
            or len(identity["observed_states"]) != 2
        ):
            raise shared.QRSACSmokeAuditError("positive Linux argv/two-state identity absent")
        _same(row.get("proc_pid_absence_observed"), True, "exact native Linux PID absence")
        for key in ("observed_unix_ns", "observed_monotonic_ns"):
            shared._integer(row.get(key), "Linux absence " + key, minimum=1)
    return {
        "all_four_retained_native_exits_normal_zero": True,
        "both_exact_original_linux_owners_observed_absent": True,
        "forced_termination": False,
        "auditor_queried_processes": False,
    }


def _shutdown(
    root: Path,
    *,
    collector: Mapping[str, Any],
    summary: Mapping[str, Any],
    manifest: Mapping[str, Any],
    pins: dict[Path, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from tools.launch_soft_return_pair import verify_neutral_drain

    ack = _json(root / "pre-teardown-neutral-acknowledgment.json", pins)
    post = _json(root / "post-close-neutral-diagnostics.json", pins)
    closed = verify_neutral_drain(summary, ack, post, plan=manifest)
    neutral = _audit_immediate_neutral(
        collector_root=root,
        collector=collector,
        events_path=root / "collector-metrics/events.jsonl",
        pins=pins,
    )
    _same(neutral["environment_closed_monotonic_ns"], closed, "same neutral close")
    safety = _json(root / "windows-runtime-safety.json", pins)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), value, "accepted/cleared keep-awake " + key)
    for key in ("owner_thread_id", "previous_execution_state", "pid"):
        shared._integer(safety.get(key), "keep-awake " + key, minimum=1)
    _same(safety["pid"], manifest["children"]["collector"]["pid"], "owned guard PID")
    fresh = _json(root / "runtime-fresh-race-gate.json", pins)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_full_state_fixed_source_temperature_runtime_fresh_gate_v1",
        "ok": True,
        "before_any_policy_sample": True,
        "extra_reset_sent": False,
        "foreground_forced": False,
        "migration_bundle_sha256": manifest["bundle_sha256"],
        DECLARATION_KEY: manifest[DECLARATION_KEY],
    }.items():
        _same(fresh.get(key), value, "actual physical fresh gate " + key)
    gate_payload = dict(fresh["gate"])
    gate_payload["controls"] = tuple(gate_payload["controls"])
    gate = FreshRaceIdentityGate(**gate_payload)
    gate.validate(prepared_at_ns=0, require_current=False)  # Historical proof, not focus authority.
    for key in ("process_id", "process_creation_filetime_100ns", "trackmania_hwnd"):
        _same(getattr(gate, key), fresh["expected_game_owner"][key], "exact game owner " + key)
    return {
        "immediate_neutral": neutral,
        "retained_processes": _process_terminal(manifest),
        "keep_awake_accepted_and_cleared": True,
        "fresh_physical_start_verified": True,
    }, fresh


def _gates(
    *,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    bundle_sha: str,
    learner_root: Path,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    run_id: str,
    initial: Mapping[str, Any],
    final: Mapping[str, Any],
    pins: dict[Path, str],
) -> list[dict[str, Any]]:
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "start_training_updates": SOURCE_TRAINING_UPDATES,
        "configured_relative_steps": [],
        "additional_relative_steps": [25000, 50000],
        "effective_relative_steps": [25000, 50000],
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    for payload in (ready, summary):
        _same(payload.get("evaluation_gate_schedule"), schedule, "prospective FULL fixed gates")
    rows = summary.get("evaluation_gates")
    if type(rows) is not list or len(rows) != 2:
        raise shared.QRSACSmokeAuditError("both FULL fixed25k/50k gates are required")
    proofs = []
    for relative, row in zip((25000, 50000), rows, strict=True):
        _same(
            set(row),
            {
                "relative_environment_steps",
                "environment_steps",
                "training_updates",
                "path",
                "sha256",
                "bytes",
            },
            "exact FULL gate fields",
        )
        env, upd = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
        for key, value in {
            "relative_environment_steps": relative,
            "environment_steps": env,
            "training_updates": upd,
        }.items():
            _same(row.get(key), value, "FULL gate " + key)
        path = shared._actor_control_gate_path(row["path"], learner_root / "checkpoints")
        _same(path.parent, learner_root / "checkpoints", "owned FULL gate checkpoint directory")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{upd:012d}.pt",
            "FULL gate exact name",
        )
        _same(path.stat().st_size, row["bytes"], "FULL gate bytes")
        payload, _ = _checkpoint(
            path,
            row["sha256"],
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            bundle_sha=bundle_sha,
            run_id=run_id,
            relative=relative,
            kind="distributed_evaluation_gate",
            pins=pins,
        )
        runtime = payload["distributed_runtime"]
        _same(runtime["transition_sha256"], records[relative - 1].content_sha256, "gate full WAL")
        _same(runtime["resume_eligible"], False, "gate not resume authority")
        learning = _learning(payload, initial, relative)
        if relative == 50000:
            for key in ("learner", "counters"):
                _same(payload[key], final[key], "last gate/final same " + key)
            _same(
                runtime["learner_gpu_generator_state"],
                final["distributed_runtime"]["learner_gpu_generator_state"],
                "last gate/final RNG",
            )
        proofs.append({**row, "learning": learning, "resume_eligible": False})
    return proofs


def _custody_context(
    root: Path,
    *,
    bundle: DistributedMigrationBundle,
    bundle_sha: str,
    declaration: Mapping[str, Any],
) -> grouped._Context:
    context = grouped._context(root, TARGET["identity_sha256"])
    for key, value in {
        "initial_sample_counter": SOURCE_COLLECTOR_SAMPLES,
        "initial_transition_id": SOURCE_ENVIRONMENT_STEPS,
        "initial_transition_sha256": SOURCE_TRANSITION_SHA256,
        "max_bytes": grouped_custody_max_bytes(),
    }.items():
        _same(context.header.get(key), value, "inherited grouped custody " + key)
    _same(
        logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
        bundle.collector_action_rng.reference_cpu_state_sha256,
        "inherited collector RNG bytes",
    )
    _same(
        context.header["provenance"],
        {
            "bundle_sha256": bundle_sha,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            "torch_version": "2.9.1+cpu",
            "sampler": "portable_qrsac_joint_residual_v1_batch1_float32_cpu",
            "observation_dim": 106,
            "legacy_bootstrap_only": False,
            DECLARATION_KEY: dict(declaration),
        },
        "exact FULL fixed grouped custody provenance",
    )
    return context


def _custody(
    root: Path,
    *,
    bundle: DistributedMigrationBundle,
    bundle_sha: str,
    collector: Mapping[str, Any],
    summary: Mapping[str, Any],
    records: Sequence[TransitionRecord],
    declaration: Mapping[str, Any],
    fresh: Mapping[str, Any],
    loaded: DistributedResumeState,
    final_sha: str,
    run_id: str,
    collector_summary_sha: str,
) -> dict[str, Any]:
    # Public historical grouped admission intentionally remains legacy-only.
    # Compose its unchanged lower kernels with this explicit new-case header.
    context = _custody_context(root, bundle=bundle, bundle_sha=bundle_sha, declaration=declaration)
    rows = summary.get("actor_publication_history")
    if type(rows) is not list or len(rows) != 2501:
        raise shared.QRSACSmokeAuditError("all source+2500 actual actor publications required")
    history = [ActorSnapshotMetadata.from_payload(row) for row in rows]
    for revision, actor in enumerate(history):
        _same(actor.actor_revision, revision, "contiguous FULL actor publications")
        _same(
            actor.source_training_updates,
            SOURCE_TRAINING_UPDATES + revision * 20,
            "inherited periodic actor update cursor",
        )
    _same(history[0].source_transition_id, SOURCE_ENVIRONMENT_STEPS, "source actor publication")
    published = collector["reserved_rng_custody"]
    state = base64.b64decode(published["generator_state_b64"], validate=True)
    expected = grouped.GroupedRNGCustodyExpectations(
        identity_sha256=TARGET["identity_sha256"],
        run_id=run_id,
        lineage_id=TARGET["lineage_id"],
        migration_bundle_sha256=bundle_sha,
        parent_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        initial_transition_id=SOURCE_ENVIRONMENT_STEPS,
        initial_transition_sha256=SOURCE_TRANSITION_SHA256,
        initial_sample_counter=SOURCE_COLLECTOR_SAMPLES,
        initial_generator_state_sha256=bundle.collector_action_rng.reference_cpu_state_sha256,
        initial_training_updates=SOURCE_TRAINING_UPDATES,
        final_transition_id=SOURCE_ENVIRONMENT_STEPS + 50000,
        final_training_updates=SOURCE_TRAINING_UPDATES + 50000,
        final_sample_counter=shared._integer(
            collector["collector_policy"]["sample_count"], "draws"
        ),
        final_generator_state_sha256=hashlib.sha256(state).hexdigest(),
        final_checkpoint_sha256=final_sha,
        custody_final_sha256=published["final_sha256"],
        custody_physical_final_sha256=published["physical_final_sha256"],
        custody_storage_sha256=published["storage_sha256"],
        runtime_summary_sha256=collector_summary_sha,
    )
    core = reserved._checkpoint(loaded, expected)
    actors, previous = {}, None
    for actor in history:
        item = logical._actor(actor.to_payload(), TARGET["identity_sha256"])
        logical._actor_order(previous, item)
        if (
            actor.actor_revision > loaded.actor_revision
            or actor.source_transition_id > expected.final_transition_id
            or actor.source_training_updates > expected.final_training_updates
        ):
            raise shared.QRSACSmokeAuditError("future FULL fixed actor publication")
        actors[actor.actor_revision], previous = item, item
    cursor, used = iter(records), set()
    bound = hashlib.sha256(b"tmrl.grouped-rng.bound-indices.v2\0")

    def sample(value: dict[str, Any]) -> None:
        revision = value["applied_actor"]["actor_revision"]
        _same(value["applied_actor"], actors.get(revision), "sample exact actual publication")
        _same(len(value["observation"]), 106, "sample rich106 width")
        used.add(revision)
        if value["sample_monotonic_ns"] < max(
            fresh["observed_monotonic_ns"],
            fresh["gate"]["observed_monotonic_ns"],
        ):
            raise shared.QRSACSmokeAuditError("policy sample preceded fresh physical gate")

    def link(value: dict[str, Any], record: TransitionRecord) -> None:
        actual = next(cursor, None)
        if type(actual) is not TransitionRecord:
            raise shared.QRSACSmokeAuditError("custody omitted authenticated FULL transition")
        actual.verify_content_hash()
        _same(actual.to_payload(), record.to_payload(), "custody complete authenticated WAL body")
        _same(actual.collector_session_id, run_id, "custody actual run")
        bound.update(canonical_json_bytes(value["sample_index"]) + b"\n")

    custody = grouped._verify(context, sample, link)
    if next(cursor, None) is not None or len(records) != 50000:
        raise shared.QRSACSmokeAuditError("custody/full50k WAL count mismatch")
    for key, value in {
        "final_sha256": expected.custody_final_sha256,
        "physical_final_sha256": expected.custody_physical_final_sha256,
        "storage_sha256": expected.custody_storage_sha256,
        "sample_counter": expected.final_sample_counter,
        "transition_id": expected.final_transition_id,
        "link_count": 50000,
        "transition_sha256": records[-1].content_sha256,
    }.items():
        _same(custody[key], value, "externally pinned final custody " + key)
    _same(
        logical._state_sha(custody["generator_state"]),
        expected.final_generator_state_sha256,
        "actual final sampled generator state",
    )
    _same(
        loaded.transition_sha256, records[-1].content_sha256, "strict FULL final/authenticated body"
    )
    for key in ("episodes_started", "episodes_completed", "automatic_resets", "finishes"):
        _same(
            loaded.payload["counters"][key], getattr(records[-1].collector, key), "last body " + key
        )
        _same(getattr(loaded, key), getattr(records[-1].collector, key), "strict final " + key)
    grouped._runtime_summary(root.parent / "collector-summary.json", expected, custody)
    _same(reserved._checkpoint(loaded, expected), core, "immutable strict FULL checkpoint core")
    grouped._same(
        grouped._context(root, TARGET["identity_sha256"]), context, "immutable grouped anchors"
    )
    return {
        "kind": "full_state_fixed_source_temperature_grouped_custody_audit_v1",
        "ok": True,
        "source_actual_rng_counter": SOURCE_COLLECTOR_SAMPLES,
        "source_initial_generator_state_sha256": expected.initial_generator_state_sha256,
        "final_generator_state_sha256": expected.final_generator_state_sha256,
        "full_checkpoint_core_state_sha256": core,
        "checkpoint_sha256": final_sha,
        "used_actor_revisions": sorted(used),
        "bound_sample_indices_sha256": bound.hexdigest(),
        "published_actor_history_sha256": hashlib.sha256(
            canonical_json_bytes(list(actors.values()))
        ).hexdigest(),
        "all_authenticated_transitions_linked": True,
        "samples_after_fresh_gate": True,
        "physical_execution_proven": False,
        "automatic_resume_authorized": False,
        **{
            key: value
            for key, value in custody.items()
            if key not in {"generator_state", "generator_state_b64"}
        },
    }


def audit_qrsac_full_state_fixed_source_temperature_validation(
    *,
    config_path: Path,
    bundle_path: Path,
    migration_report_path: Path,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_config_sha256: str,
    expected_bundle_sha256: str,
    expected_migration_report_sha256: str,
    expected_launch_manifest_sha256: str,
    steps: int = 50000,
) -> dict[str, Any]:
    evaluation_gates(steps)
    pins: dict[Path, str] = {}
    (
        config_path,
        bundle_path,
        migration_report_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ) = (
        p.resolve()
        for p in (
            config_path,
            bundle_path,
            migration_report_path,
            collector_root,
            learner_root,
            launch_manifest_path,
        )
    )
    _same(expected_config_sha256, TARGET["config_sha256"], "registered FULL fixed config")
    _pin(config_path, pins, expected_config_sha256)
    _pin(bundle_path, pins, expected_bundle_sha256)
    config = load_config(config_path)
    declaration = full_state_fixed_source_temperature_declaration(config, steps=steps)
    with _preserve_global_rng():
        bundle = load_migration_bundle(
            bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=TARGET["identity_sha256"],
        )
        validate_qrsac_full_state_fixed_source_temperature_bundle(bundle)
        target_proof = validate_qrsac_full_state_fixed_source_temperature_initial_state(bundle)
    _same(bundle.kind, BRANCH_KIND, "exact FULL n5 fixed branch")
    publication = _json(migration_report_path, pins, expected_migration_report_sha256)
    for key, value in {
        "schema_version": 1,
        "kind": "qrsac_full_state_fixed_source_temperature_migration_report_v1",
        "status": "published_reload_verified_not_live_admitted",
        "case": CASE,
        "branch_kind": BRANCH_KIND,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "source_admission_sha256": SOURCE_ADMISSION_SHA256,
        "live_launch_performed": False,
        "production_admitted": False,
        "promotion_authorized": False,
        "infinite_training_authorized": False,
        "historical_failed_source_relabelled": False,
        "source_FULL_resume_authorized": False,
        "proposed_transition_budget": 50000,
        "proposed_evaluation_gate_steps": [25000, 50000],
        "single_candidate_efficacy_pilot": True,
        "historical_automatic_run_is_not_new_matched_causal_control": True,
    }.items():
        _same(publication.get(key), value, "own FULL publication " + key)
    for key, value in {
        "bundle_sha256": expected_bundle_sha256,
        "config_sha256": expected_config_sha256,
        "continuation_identity_sha256": TARGET["identity_sha256"],
        "lineage_id": TARGET["lineage_id"],
        "integrity": bundle.integrity,
        "branch": bundle.provenance["branch"],
    }.items():
        _same(publication["target"].get(key), value, "published FULL target " + key)
    _same(publication.get("target_proof"), target_proof, "public FULL preservation proof")
    manifest = _json(launch_manifest_path, pins, expected_launch_manifest_sha256)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_full_state_fixed_source_temperature_launch_plan_v1",
        "case": CASE,
        "steps": steps,
        "lineage_id": TARGET["lineage_id"],
        "identity_sha256": TARGET["identity_sha256"],
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "bundle_sha256": expected_bundle_sha256,
        DECLARATION_KEY: declaration,
        "migration_report_sha256": expected_migration_report_sha256,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "initial_chain_sha256": SOURCE_TRANSITION_SHA256,
        "target_proof": target_proof,
        "browser_opened": False,
        "resume": False,
        "promotion_authorized": False,
        "infinite_authorized": False,
        "status": "completed_pending_independent_full_state_fixed_source_temperature_audit",
        "error": None,
        "drivers_stopped": True,
        "helpers_stopped": True,
    }.items():
        _same(manifest.get(key), value, "sealed terminal FULL launch " + key)
    run_id = manifest["run_id"]
    expectations = FullStateFixedSourceTemperatureExpectations(
        run_id,
        TARGET["lineage_id"],
        TARGET["identity_sha256"],
        SOURCE_CHECKPOINT_SHA256,
        SOURCE_ENVIRONMENT_STEPS,
        SOURCE_TRAINING_UPDATES,
        SOURCE_TRANSITION_SHA256,
    )
    for label, path in (("collector_root", collector_root), ("learner_root", learner_root)):
        _same(_record_path(manifest[label]).resolve(), path, "owned FULL " + label)
    for label, path in (
        ("config", config_path),
        ("bundle", bundle_path),
        ("migration_report", migration_report_path),
    ):
        _same(_record_path(manifest[label]).resolve(), path, "exact launch input " + label)
        _same(manifest["immutable_input_sha256"].get(str(path)), pins[path], "launch input pin")
    source_archive = common._archive(manifest, launch_manifest_path, pins)
    from tools.launch_soft_return_pair import runtime_paths

    _same(
        sorted(manifest["runtime_source_sha256"]),
        list(runtime_paths(full_state_fixed_source_temperature=True)),
        "exact current producer closure",
    )
    common._terminal_pins(
        manifest, collector_root=collector_root, learner_root=learner_root, pins=pins
    )
    ready = _json(learner_root / "ready.json", pins)
    summary = _json(learner_root / "summary.json", pins)
    collector = _json(collector_root / "collector-summary.json", pins)
    for record in (ready, summary, collector):
        for key, value in {
            "schema_version": 1,
            "run_id": run_id,
            "lineage_id": TARGET["lineage_id"],
            "migration_bundle_sha256": expected_bundle_sha256,
            "resume_checkpoint_sha256": None,
            DECLARATION_KEY: declaration,
        }.items():
            _same(record.get(key), value, "actual FULL producer " + key)
    for record in (ready, collector):
        _same(record.get("parent_checkpoint_sha256"), SOURCE_CHECKPOINT_SHA256, "FULL parent")
    for record in (ready, summary):
        _same(
            record.get("fixed_temperature_state"),
            {
                "log_alpha_sha256": SOURCE_LOG_ALPHA_SHA256,
                "alpha_optimizer_sha256": state_digest(
                    bundle.migrated_checkpoint["learner"]["alpha_optimizer"]
                ),
                "inherited_alpha_optimizer_preserved": True,
                "new_alpha_optimizer_updates": 0,
                "source_alpha": float(
                    _torch().exp(bundle.migrated_checkpoint["learner"]["log_alpha"]).item()
                ),
                "installed_target_entropy": INSTALLED_TARGET_ENTROPY,
            },
            "actual installed fixed source temperature",
        )
    for actual, expected in (
        (ready.get("continuation_identity_sha256"), TARGET["identity_sha256"]),
        (ready.get("status"), "ready"),
        (ready.get("next_transition_id"), SOURCE_ENVIRONMENT_STEPS + 1),
        (summary.get("status"), "clean_stop"),
        (summary.get("error"), None),
        (summary.get("service_generation"), 0),
    ):
        _same(actual, expected, "FULL ready/clean stop")
    initial_path, initial_sha = _initial_watermark(ready, learner_root, pins)
    checkpoint_args: dict[str, Any] = {
        "config": config,
        "bundle": bundle,
        "bundle_path": bundle_path,
        "bundle_sha": expected_bundle_sha256,
        "run_id": run_id,
        "pins": pins,
    }
    initial, _ = _checkpoint(
        initial_path, initial_sha, relative=0, kind="distributed_initial", **checkpoint_args
    )
    final_meta = common._final_checkpoint_metadata(manifest, summary)
    final_path = shared._actor_control_gate_path(final_meta["path"], learner_root / "checkpoints")
    _same(final_path.parent, learner_root / "checkpoints", "owned FULL final checkpoint directory")
    _same(
        final_path.name,
        f"learner-{expectations.ending_environment_steps:012d}-{expectations.ending_training_updates:012d}-final.pt",
        "exact FULL final filename",
    )
    final, loaded = _checkpoint(
        final_path,
        final_meta["sha256"],
        relative=steps,
        kind="distributed_final",
        **checkpoint_args,
    )
    assert loaded is not None
    _same(
        final["status"],
        {"stopped_reason": "max_environment_steps", "interrupted": False},
        "clean final status",
    )
    _same(final["n_step_accumulator"]["pending"], [], "final n5 flush")
    events = collector_root / "collector-metrics/events.jsonl"
    _pin(events, pins)
    event_steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    chain = event_audit["last_transition_sha256"]
    _same(loaded.transition_sha256, chain, "strict final/authenticated chain")
    _runtime(ready, summary, collector, loaded, config, expectations, chain)
    records, retained = _retained(
        collector_root,
        learner_root,
        collector,
        ready,
        summary,
        run_id=run_id,
        expectations=expectations,
        final_chain=chain,
        pins=pins,
    )
    raw = primitives._records(
        records,
        event_steps,
        source_replay=initial["replay"],
        final_replay=final["replay"],
        contract=cast(Any, SimpleNamespace(steps=steps)),
    )
    primitives._finish_custody(records, source=initial, final=final, events_path=events)
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=event_steps,
        source_counters=initial["counters"],
        final_counters=final["counters"],
        required_recovery_evidence_schema_version=2,
    )
    timing = _timing_interruption_report(events, boundaries)
    replay = shared._audit_replay_rows(
        source_replay=initial["replay"],
        final_replay=final["replay"],
        steps=event_steps,
        gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay["retained_source"] = shared._audit_retained_replay(
        source_replay=initial["replay"],
        final_replay=final["replay"],
        new_steps=steps,
    )
    replay["rich_input"] = independent._audit_independent_rich_input_replay(
        source_replay=initial["replay"],
        final_replay=final["replay"],
        steps=event_steps,
        gamma=config.algorithm.gamma,
    )
    replay["protected_fifo"] = independent._audit_independent_protected_replay(
        source_payload=initial,
        final_payload=final,
        steps=event_steps,
        episode_boundary_audit=boundaries,
    )
    collector_proof = shared._audit_collector_summary(
        collector, expectations=expectations, final_chain=chain
    )
    collector_proof["exact_resets"] = shared._audit_exploration_reset_counters(
        source_counters=initial["counters"],
        collector_summary=collector,
        event_audit=event_audit,
    )
    _same(
        final["counters"]["automatic_resets"],
        event_audit["exact_reset_accounting"]["ending_automatic_resets"],
        "final exact resets",
    )
    for key, value in {
        "accepted_through": expectations.ending_environment_steps,
        "checkpointed_through": expectations.ending_environment_steps,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": steps,
        "clean_stops": 1,
    }.items():
        _same(summary["transport"].get(key), value, "FULL drained transport " + key)
    for key, value in (
        PolicyGuardDiagnostics.from_state_dict(
            final["distributed_runtime"]["policy_guard_diagnostics"]
        )
        .to_snapshot_fields()
        .items()
    ):
        _same(summary["learner"].get(key), value, "final guard summary " + key)
    last = summary["latest_step"]
    _same(last.get("training_updates"), expectations.ending_training_updates, "last actual update")
    for key, value in last["last_metrics"].items():
        if type(value) in (int, float):
            shared._finite(value, "last finite metric " + key)
    neutral, fresh = _shutdown(
        collector_root, collector=collector, summary=summary, manifest=manifest, pins=pins
    )
    learning = _learning(final, initial, steps)
    gates = _gates(
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        bundle_sha=expected_bundle_sha256,
        learner_root=learner_root,
        ready=ready,
        summary=summary,
        records=records,
        run_id=run_id,
        initial=initial,
        final=final,
        pins=pins,
    )
    custody = _custody(
        collector_root / "collector-rng-grouped-v2",
        bundle=bundle,
        bundle_sha=expected_bundle_sha256,
        collector=collector,
        summary=summary,
        records=records,
        declaration=declaration,
        fresh=fresh,
        loaded=loaded,
        final_sha=pins[final_path],
        run_id=run_id,
        collector_summary_sha=pins[collector_root / "collector-summary.json"],
    )
    gpu = common._gpu(ready, summary)
    for path in list(pins):
        _pin(path, pins)
    return {
        "schema_version": 1,
        "kind": AUDIT_KIND,
        "case": CASE,
        "ok": True,
        "passed": True,
        "steps": steps,
        "actual_new_updates": steps,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "ending_environment_steps": expectations.ending_environment_steps,
        "ending_training_updates": expectations.ending_training_updates,
        "run_id": run_id,
        "diagnostic_only": True,
        "performance_improvement_claimed": False,
        "promotion_authorized": False,
        "automatic_resume_authorized": False,
        "infinite_training_authorized": False,
        "goal_achieved": False,
        "source_original_unsafe_stop_provenance_preserved": True,
        "historical_failed_source_relabelled": False,
        "source_FULL_resume_authorized": False,
        "final_checkpoint_sha256": pins[final_path],
        "source_runtime_archive": source_archive,
        "authenticated_record_content": raw,
        "events": event_audit,
        "retained_wals": retained,
        "episode_boundaries": boundaries,
        "timing_interruptions": timing,
        "collector": collector_proof,
        "replay": replay,
        "learning": learning,
        "gates": gates,
        "custody": custody,
        "neutral_shutdown": neutral,
        "gpu": gpu,
        "immutable_input_sha256": {str(path): digest for path, digest in pins.items()},
        "fixed_temperature_checkpoint_scope": "initial_all_declared_evaluation_gates_and_final",
        "retained_periodic_checkpoints_individually_loaded": False,
        "fixed_temperature_as_cause_of_performance_proven": False,
    }
