"""Fixed25k entropy-only audit, composed from unchanged authenticated audit kernels.

The c78 FULL is data ancestry, not permission to resume its old grouped lineage.
Passing this audit establishes bounded structural/custody proof, never speed or promotion.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as primitives
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, SessionHello, TransitionRecord
from tmrl_speedrun.bounded_transition_audit import (
    TARGET_ENTROPY_AUDIT_METADATA_FILENAME,
    TargetEntropyLearningTransitionAuditPolicy,
    target_entropy_learning_declaration,
    verify_target_entropy_learning_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_learner import (
    DistributedResumeState,
    PolicyGuardDiagnostics,
    _verify_target_entropy_installed_state,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.grouped_rng_audit import (
    GroupedRNGCustodyExpectations,
    audit_grouped_rng_final_custody,
)
from tmrl_speedrun.qrsac_independent_pedals_migration import TARGET_GUARD
from tmrl_speedrun.qrsac_persistence_learning_validation_audit import _audit_immediate_neutral
from tmrl_speedrun.qrsac_target_entropy_migration import (
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_CONFIG_NAME,
    TARGET_CONFIG_SHA256,
    TARGET_ENTROPY_BRANCH_KIND,
    TARGET_EXPERIMENT,
    TARGET_IDENTITY_SHA256,
    verify_source_collector_rng,
)

AUDIT_KIND: Final = "qrsac_target_entropy_learning_validation_audit_v1"
WINDOW_KIND: Final = "target_entropy_learning_validation_v1"
MODE: Final = "TargetEntropyLearningValidation"
DECLARATION_KEY: Final = "target_entropy_learning_validation"
GATE_STEPS: Final = (5000, 10000, 25000)
BRANCH_RELATIVE: Final = "dist/gpu/qrsac-target-entropy-v1"
AUDIT_MODULE_RELATIVE: Final = "src/tmrl_speedrun/qrsac_target_entropy_learning_validation_audit.py"
AUDIT_TOOL_RELATIVE: Final = "tools/audit_qrsac_target_entropy_learning_validation.py"
REQUIRED_RUNTIME_SOURCES: Final = primitives.REQUIRED_RUNTIME_SOURCES | {
    AUDIT_MODULE_RELATIVE,
    AUDIT_TOOL_RELATIVE,
    "tools/validate_qrsac_target_entropy_learning_preflight.py",
    "src/tmrl_speedrun/qrsac_target_entropy_migration.py",
    "src/tmrl_speedrun/qrsac_persistence_learning_validation_audit.py",
    "src/tmrl_speedrun/qrsac_persistence_validation_audit.py",
    "src/tmrl_speedrun/grouped_rng_audit.py",
    "src/tmrl_speedrun/grouped_rng_store.py",
    "src/tmrl_speedrun/reserved_rng_audit.py",
    "src/tmrl_speedrun/rng_reservation_store.py",
    "src/tmrl_speedrun/rng_reservations.py",
    "src/tmrl_speedrun/async_transport.py",
    "src/tmrl_speedrun/distributed_training.py",
    "src/tmrl_speedrun/metrics.py",
    "src/tmrl_speedrun/training_safety.py",
    "src/tmrl_speedrun/checkpoint.py",
    "src/tmrl_speedrun/geometry_preview_models.py",
}
FOREIGN_DECLARATIONS: Final = primitives.FOREIGN_DECLARATIONS | {
    "target_truncation_learning_validation",
    "target_truncation_midpoint_validation",
    "persistence_validation",
    "persistence_learning_validation",
    "grouped_persistence_learning_validation",
    "grouped_successor_continuation",
    "target_entropy_mode_authorization",
}
_same, _root, _path, _pin, _json = (
    primitives._same,
    primitives._root,
    primitives._path,
    primitives._pin,
    primitives._json,
)
_LEARNED: Final = (
    "actor",
    "actor_optimizer",
    "critic",
    "critic_optimizer",
    "target_critic",
    "log_alpha",
    "alpha_optimizer",
)


@dataclass(frozen=True, slots=True)
class TargetEntropyLearningExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        _assert_expectations(self)


def _assert_expectations(expectations: shared.SmokeExpectations) -> None:
    if type(expectations) is not TargetEntropyLearningExpectations:
        raise shared.QRSACSmokeAuditError("target-entropy requires its exact typed expectations")
    for key, expected in {
        "new_steps": 25000,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "identity_sha256": TARGET_IDENTITY_SHA256,
        "parent_sha256": SOURCE_CHECKPOINT_SHA256,
        "chain_anchor_sha256": SOURCE_TRANSITION_SHA256,
        "lineage_id": TARGET_EXPERIMENT + "-lineage-v1",
    }.items():
        _same(getattr(expectations, key), expected, "target-entropy expectations " + key)
    prefix = TARGET_EXPERIMENT + "-"
    if (
        type(expectations.run_id) is not str
        or not expectations.run_id.startswith(prefix)
        or not expectations.run_id[len(prefix) :]
        or any(
            not (c.isascii() and (c.isalnum() or c in "-_"))
            for c in expectations.run_id[len(prefix) :]
        )
    ):
        raise shared.QRSACSmokeAuditError("target-entropy run must own a fresh safe namespace")


def _algorithm(config: ProjectConfig) -> dict[str, Any]:
    target_entropy_learning_declaration(config)
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("target-entropy guard missing")
    _same(asdict(config.policy_guard), TARGET_GUARD, "unchanged original guard")
    expected = {
        "name": "qrsac",
        "device": "cuda:0",
        "critic_type": "quantile",
        "num_quantiles": 32,
        "num_critics": 2,
        "drop_top_quantiles": 0,
        "quantile_huber_kappa": 1.0,
        "n_step": 5,
        "max_actor_step_kl": 0.001,
        "actor_lr": 0.00001,
        "pedal_modes": 4,
        "hidden_sizes": (64, 64),
        "hybrid_mode_distribution": "joint_residual_v1",
        "actor_log_probability_semantics": "stable_pretanh_v2",
        "updates_per_env_step": 1.0,
        "target_entropy": -2.0,
    }
    for key, value in expected.items():
        _same(getattr(config.algorithm, key), value, "configured algorithm " + key)
    for key, value in {
        "controller_pedal_semantics": "independent_pedals_v2",
        "mutually_exclusive_pedals": False,
        "pedal_mode": "binary",
        "frequency_hz": 20.0,
        "pedal_rate_limit_per_s": 20.0,
    }.items():
        _same(getattr(config.action, key), value, "unchanged action " + key)
    return expected


def _installed_entropy(payload: Mapping[str, Any]) -> None:
    value = payload.get("installed_target_entropy")
    if type(value) is not float or value != -2.0:
        raise shared.QRSACSmokeAuditError("actual installed learner.target_entropy must be -2.0")


def _initial(
    payload: Mapping[str, Any],
    bundle: DistributedMigrationBundle,
    *,
    installed_target_entropy: float,
) -> None:
    _same(payload.get("schema_version"), 2, "initial FULL schema")
    _same(payload.get("kind"), "distributed_initial", "initial FULL kind")
    runtime = shared._mapping(payload.get("distributed_runtime"), "initial runtime")
    for key, value in {
        "service_generation": 0,
        "actor_revision": 0,
        "transition_id": SOURCE_ENVIRONMENT_STEPS,
        "transition_sha256": SOURCE_TRANSITION_SHA256,
        "resume_parent_checkpoint_sha256": None,
    }.items():
        _same(runtime.get(key), value, "fresh initial " + key)
    for key in ("counters", "achievements"):
        _same(
            state_digest(payload.get(key)),
            state_digest(bundle.migrated_checkpoint[key]),
            "source-to-initial inherited " + key,
        )
    _verify_target_entropy_installed_state(
        bundle=bundle,
        learner_state=shared._mapping(payload.get("learner"), "initial learner"),
        replay_state=shared._mapping(payload.get("replay"), "initial replay"),
        generator_state=runtime.get("learner_gpu_generator_state"),
        protected_state=shared._mapping(payload.get("protected_success_replay"), "protected"),
        n_step_state=shared._mapping(payload.get("n_step_accumulator"), "initial n-step"),
        diagnostics=PolicyGuardDiagnostics.from_state_dict(runtime.get("policy_guard_diagnostics")),
        installed_target_entropy=installed_target_entropy,
    )
    for key, stream in (
        ("learner_gpu_rng_derivation", bundle.learner_gpu_rng),
        ("collector_action_rng_derivation", bundle.collector_action_rng),
    ):
        _same(
            state_digest(runtime.get(key)),
            state_digest(stream.to_state_dict()),
            "initial preserved RNG provenance",
        )


def _terminal(
    manifest: Mapping[str, Any],
    expectations: TargetEntropyLearningExpectations,
    declaration: Mapping[str, Any],
    collector_root: Path,
    learner_root: Path,
    bundle_sha: str,
) -> None:
    if FOREIGN_DECLARATIONS & set(manifest):
        raise shared.QRSACSmokeAuditError("old data authorization is not new live authority")
    for key, value in {
        "schema_version": 1,
        "status": "clean_stop_pending_target_entropy_learning_audit",
        "profile": "qrsac_nstep5_targetentropylearningvalidation",
        "algorithm": "qrsac",
        "n_step": 5,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "promotable": False,
        "resume_eligible": False,
        "continuation_authorized": False,
        "unbounded": False,
        "collection_mode": "bounded",
        "steps": 25000,
        "actual_run_steps": 25000,
        "stop_reason": "max_environment_steps",
        "run_id": expectations.run_id,
        "lineage_id": expectations.lineage_id,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "final_environment_steps": expectations.ending_environment_steps,
        "final_training_updates": expectations.ending_training_updates,
        "config_sha256": TARGET_CONFIG_SHA256,
        "bundle_sha256": bundle_sha,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        DECLARATION_KEY: declaration,
    }.items():
        _same(manifest.get(key), value, "terminal " + key)
    _same(
        shared._mapping(manifest.get("resume"), "no resume").get("enabled"),
        False,
        "fresh migration only",
    )
    tag = expectations.run_id[len(TARGET_EXPERIMENT) + 1 :]
    _same(manifest.get("session_tag"), tag, "owned session suffix")
    roots = shared._mapping(manifest.get("roots"), "owned roots")
    for key, actual, expected in (
        (
            "collector_windows",
            collector_root,
            _root() / BRANCH_RELATIVE / ("windows-collector-target-entropy-learning-v1-" + tag),
        ),
        (
            "learner_wsl",
            learner_root,
            Path("/home/user/tmrl-runs/qrsac-target-entropy-learning-v1-" + tag),
        ),
        (
            "service_windows",
            _path(roots.get("service_windows")),
            _root() / BRANCH_RELATIVE / ("service-target-entropy-learning-v1-" + tag),
        ),
    ):
        shared._same(_path(roots.get(key)), actual, "terminal root custody")
        shared._same(actual, expected, "new exact namespace")


def _binding(
    binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    binding_path: Path,
    binding_sha: str,
    bundle_sha: str,
    report_sha: str,
    pins: dict[Path, str],
) -> None:
    from tools import validate_qrsac_target_entropy_learning_preflight as preflight

    root, runtime = _root(), Path(__file__).resolve().parents[2]
    shared._same(
        binding_path,
        root / BRANCH_RELATIVE / "production-binding-learning-validation-v1.json",
        "canonical binding",
    )
    claim = shared._mapping(manifest.get("production_binding"), "external binding custody")
    _same(set(claim), {"path", "sha256"}, "external binding fields")
    shared._same(_path(claim.get("path")), binding_path, "external binding path custody")
    _same(claim.get("sha256"), binding_sha, "external binding SHA custody")
    audit = shared._mapping(binding.get("audit"), "audit binding")
    rows, sync = audit.get("runtime_sources"), manifest.get("code_sync")
    if type(rows) is not list or type(sync) is not list:
        raise shared.QRSACSmokeAuditError("runtime closure must be explicitly bound")
    expected = preflight.binding_template(
        bundle_sha256=bundle_sha,
        report_sha256=report_sha,
        audit_tool_sha256=shared._sha256_text(audit.get("tool_sha256"), "bound audit tool SHA"),
        audit_module_sha256=shared._sha256_text(
            audit.get("module_sha256"), "bound audit module SHA"
        ),
        runtime_sources=rows,
    )
    _same(binding, expected, "exact target-entropy binding (no inherited authority)")
    names: set[str] = set()
    for row in rows:
        name = row["windows_relative"].replace("\\", "/")
        names.add(name)
        matches = [
            entry
            for entry in sync
            if type(entry) is dict
            and str(entry.get("relative_path", "")).replace("\\", "/") == name
        ]
        if len(matches) != 1:
            raise shared.QRSACSmokeAuditError("runtime sync omitted or duplicated dependency")
        _same(set(matches[0]), {"relative_path", "sha256"}, "exact sync fields")
        _same(matches[0]["sha256"], row["sha256"], "bound executing runtime hash")
        _pin(root / name, row["sha256"], pins)
        _pin(runtime / name, row["sha256"], pins)
    if not names >= REQUIRED_RUNTIME_SOURCES:
        raise shared.QRSACSmokeAuditError("target-entropy runtime closure incomplete")
    for prefix, name in (("tool", AUDIT_TOOL_RELATIVE), ("module", AUDIT_MODULE_RELATIVE)):
        _same(audit[prefix + "_sha256"], pins[root / name], "executing audit entrypoint")


def _gates(
    *,
    config: ProjectConfig,
    config_path: Path,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    expectations: TargetEntropyLearningExpectations,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    final: Mapping[str, Any],
    checkpoint_root: Path,
    pins: dict[Path, str],
) -> dict[str, Any]:
    value: Any
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "start_training_updates": SOURCE_TRAINING_UPDATES,
        "configured_relative_steps": [],
        "additional_relative_steps": list(GATE_STEPS),
        "effective_relative_steps": list(GATE_STEPS),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    for payload in (ready, summary):
        _same(payload.get("evaluation_gate_schedule"), schedule, "genuine additive full gates")
    gates = summary.get("evaluation_gates")
    if type(gates) is not list or len(gates) != 3:
        raise shared.QRSACSmokeAuditError("target-entropy requires all three actual FULL gates")
    source, proof = bundle.migrated_checkpoint, []
    for relative, raw in zip(GATE_STEPS, gates, strict=True):
        gate = shared._mapping(raw, "full gate")
        _same(
            set(gate),
            {
                "relative_environment_steps",
                "environment_steps",
                "training_updates",
                "path",
                "sha256",
                "bytes",
            },
            "gate inventory",
        )
        env, upd = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
        for key, value in {
            "relative_environment_steps": relative,
            "environment_steps": env,
            "training_updates": upd,
        }.items():
            _same(gate.get(key), value, "gate actual boundary")
        path = _path(gate.get("path"))
        shared._same(path.parent, checkpoint_root, "owned gate")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{upd:012d}.pt",
            "actual gate filename",
        )
        _same(
            path.stat().st_size,
            shared._integer(gate.get("bytes"), "gate bytes", minimum=1),
            "full gate bytes",
        )
        _pin(path, gate.get("sha256"), pins)
        with shared._project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path,
                expected_checkpoint_sha256=pins[path],
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        for actual, value in (
            (loaded.environment_steps, env),
            (loaded.training_updates, upd),
            (loaded.transition_sha256, steps[relative - 1].content_sha256),
            (loaded.prior_service_generation, 0),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot"),
        ):
            _same(actual, value, "strict gate identity/counters")
        payload = loaded.payload
        _same(payload.get("kind"), "distributed_evaluation_gate", "genuine nonresumable gate")
        _same(payload.get("schema_version"), 2, "gate schema")
        _same(payload["distributed_runtime"].get("resume_eligible"), False, "nonresumable gate")
        _learning_state(payload, source, config)
        attempts = _guard_audit(payload, source, relative)
        if relative == 25000:
            for key in ("learner", "counters"):
                _same(state_digest(payload[key]), state_digest(final[key]), "final gate equality")
            _same(
                state_digest(payload["distributed_runtime"]["learner_gpu_generator_state"]),
                state_digest(final["distributed_runtime"]["learner_gpu_generator_state"]),
                "final gate exact GPU update RNG",
            )
        proof.append({**gate, "actor_attempt_audit": attempts, "resume_eligible": False})
    return {
        "relative_steps": list(GATE_STEPS),
        "gates": proof,
        "full_learner_counters_update_rng_match_final": True,
        "replay_nstep_core_clean_tail_equality_claimed": False,
    }


def _guard_audit(
    payload: Mapping[str, Any],
    source: Mapping[str, Any],
    new_steps: int,
) -> dict[str, Any]:
    return shared._audit_exploration_guard_counters(
        learner=PolicyGuardDiagnostics.from_state_dict(
            payload["distributed_runtime"]["policy_guard_diagnostics"]
        ).to_snapshot_fields(),
        source=PolicyGuardDiagnostics.from_state_dict(
            source["distributed_runtime"]["policy_guard_diagnostics"]
        ),
        scheduled_attempts=new_steps // 4,
        new_steps=new_steps,
        maximum_step_kl=0.001,
    )


def _learning_state(
    payload: Mapping[str, Any],
    source: Mapping[str, Any],
    config: ProjectConfig,
) -> None:
    learner = shared._mapping(payload.get("learner"), "FULL learner")
    _same(learner.get("algorithm"), "qrsac", "QR-SAC full learner")
    for key, value in _algorithm(config).items():
        _same(learner["config"].get(key), value, "installed final algorithm " + key)
    for key in _LEARNED:
        shared._tensor_tree_audit(learner.get(key), "finite learned " + key)
        if state_digest(learner.get(key)) == state_digest(source["learner"].get(key)):
            raise shared.QRSACSmokeAuditError("state did not learn: " + key)
    for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        _same(
            state_digest(learner["policy_guard"].get(key)),
            state_digest(source["learner"]["policy_guard"].get(key)),
            "unchanged fixed guard",
        )


def _runtime(
    *,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    collector: Mapping[str, Any],
    loaded: DistributedResumeState,
    expectations: TargetEntropyLearningExpectations,
    source: Mapping[str, Any],
    config: ProjectConfig,
    final_chain: str,
) -> dict[str, Any]:
    for payload in (ready, summary):
        _installed_entropy(payload)
        for key, value in {
            "schema_version": 1,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "resume_checkpoint_sha256": None,
        }.items():
            _same(payload.get(key), value, "fresh actual learner " + key)
    for key, value in {
        "status": "ready",
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
    }.items():
        _same(ready.get(key), value, "ready " + key)
    _same(summary.get("status"), "clean_stop", "clean learner")
    _same(summary.get("error"), None, "no learner failure")
    _same(
        shared._mapping(summary.get("stop_checkpoint"), "stop FULL").get("resume_eligible"),
        True,
        "full final format eligibility is not continuation permission",
    )
    latest_checkpoint = shared._mapping(summary.get("latest_checkpoint"), "latest FULL watermark")
    for key, value in {
        "checkpoint_filename": loaded.source_path.name,
        "checkpoint_sha256": loaded.source_sha256,
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": final_chain,
    }.items():
        _same(latest_checkpoint.get(key), value, "latest FULL watermark " + key)
    for actual, value in (
        (loaded.environment_steps, expectations.ending_environment_steps),
        (loaded.training_updates, expectations.ending_training_updates),
        (loaded.transition_sha256, final_chain),
        (loaded.clean_stop_reason, "max_environment_steps"),
        (loaded.prior_service_generation, 0),
    ):
        _same(actual, value, "fresh bounded final")
    learner = shared._mapping(summary.get("learner"), "learner counters")
    for key, value in {
        "environment_steps": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "replay_total_inserted": expectations.ending_environment_steps,
        "checkpointed_transition_id": expectations.ending_environment_steps,
        "checkpointed_transition_sha256": final_chain,
        **loaded.policy_guard_diagnostics.to_snapshot_fields(),
    }.items():
        _same(learner.get(key), value, "final checkpoint/summary " + key)
    transport = shared._mapping(summary.get("transport"), "learner transport")
    for key, value in {
        "accepted_through": expectations.ending_environment_steps,
        "checkpointed_through": expectations.ending_environment_steps,
        "queue_depth": 0,
        "protocol_failures": 0,
        "retryable_disconnects": 0,
        "transitions_received": 25000,
        "clean_stops": 1,
    }.items():
        _same(transport.get(key), value, "learner transport " + key)
    latest = shared._mapping(summary.get("latest_step"), "latest actual learner step")
    for key, value in {
        "transition_id": expectations.ending_environment_steps,
        "training_updates": expectations.ending_training_updates,
        "updates_performed": 1,
    }.items():
        _same(latest.get(key), value, "latest step " + key)
    metrics = shared._mapping(latest.get("last_metrics"), "latest finite metrics")
    finite = {
        key: shared._finite(metrics.get(key), key)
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
        )
    }
    if any(finite[key] < 0 for key in ("critic_loss", "quantile_spread", "critic_disagreement")):
        raise shared.QRSACSmokeAuditError("negative QR-SAC loss/spread/disagreement")
    if (expectations.ending_training_updates - 1 - 1255445) % 4 == 0:
        pair = (metrics.get("actor_update_applied"), metrics.get("actor_update_rolled_back"))
        if pair not in {(True, False), (False, True)}:
            raise shared.QRSACSmokeAuditError("actual actor-step flags contradictory")
        step_kl = shared._finite(metrics.get("step_kl"), "actual step KL")
        if step_kl < 0 or (step_kl > 0.001) != pair[1]:
            raise shared.QRSACSmokeAuditError("actual actor-step KL rollback mismatch")
    else:
        _same(metrics.get("actor_update_applied"), False, "scheduled actor skip")
        _same(metrics.get("actor_update_rolled_back"), False, "scheduled rollback skip")
        shared._audit_frozen_actor_step_kl(metrics.get("step_kl"))
    _same(summary.get("gpu"), ready.get("gpu"), "actual GPU custody")
    _learning_state(loaded.payload, source, config)
    return {
        "gpu": shared._audit_gpu(shared._mapping(ready.get("gpu"), "GPU")),
        "learner": {
            "finite_latest_metrics": finite,
            "actor_attempt_audit": _guard_audit(loaded.payload, source, 25000),
            "configured_target_entropy": -2.0,
            "installed_target_entropy": -2.0,
            "actor_freeze_restarted": False,
        },
        "collector": shared._audit_collector_summary(
            collector, expectations=expectations, final_chain=final_chain
        ),
    }


def _retained(
    collector_root: Path,
    learner_root: Path,
    collector: Mapping[str, Any],
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    expectations: TargetEntropyLearningExpectations,
    final_chain: str,
    pins: dict[Path, str],
) -> tuple[tuple[TransitionRecord, ...], dict[str, Any]]:
    policy, bodies, reports = TargetEntropyLearningTransitionAuditPolicy(), [], {}
    for role, journal, payloads in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        manifest = journal / "transition-log-manifest.json"
        _pin(manifest, shared.file_sha256(manifest), pins)
        hello = SessionHello.from_payload(_json(manifest)["hello"])
        for key, value in {
            "role": role,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        }.items():
            _same(getattr(hello, key), value, "typed retained hello")
        policy.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        metadata_sha = None
        for payload in payloads:
            _same(
                payload.get("bounded_transition_audit"),
                policy.declaration(hello),
                "exact whole retention declaration",
            )
            metadata = shared._mapping(payload.get("bounded_transition_audit_metadata"), "metadata")
            _same(set(metadata), {"filename", "role", "sha256"}, "retention metadata keys")
            _same(metadata.get("filename"), TARGET_ENTROPY_AUDIT_METADATA_FILENAME, "retention v11")
            _same(metadata.get("role"), role, "retention role")
            digest = shared._sha256_text(metadata.get("sha256"), "retained metadata SHA")
            if metadata_sha is not None:
                _same(digest, metadata_sha, "unchanged metadata")
            metadata_sha = digest
        assert metadata_sha is not None
        verified = verify_target_entropy_learning_transition_audit(
            journal,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        bodies.append(verified.records)
        reports[role] = verified.report
        reports[role]["clean_tail"] = shared._audit_empty_manifest(
            _json(manifest), role=role, expectations=expectations, final_chain=final_chain
        )
        _pin(journal / TARGET_ENTROPY_AUDIT_METADATA_FILENAME, metadata_sha, pins)
        for entry in verified.report["generations"]:
            _pin(journal / entry["filename"], entry["sha256"], pins)
    _same(
        [r.to_payload() for r in bodies[0]],
        [r.to_payload() for r in bodies[1]],
        "two complete authenticated streams identical",
    )
    return bodies[0], reports


def audit_qrsac_target_entropy_learning_validation(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    production_binding_path: Path,
    expected_binding_sha256: str,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    expectations: TargetEntropyLearningExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    from tools import validate_qrsac_target_entropy_learning_preflight as preflight

    _assert_expectations(expectations)
    _same(required_transition_schema_version, 2, "explicit transition2")
    _same(required_recovery_evidence_schema_version, 2, "explicit recovery2")
    _same(expected_config_sha256, TARGET_CONFIG_SHA256, "compiled target config")
    (
        config_path,
        bundle_path,
        migration_report_path,
        production_binding_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ) = (
        p.expanduser().resolve()
        for p in (
            config_path,
            bundle_path,
            migration_report_path,
            production_binding_path,
            collector_root,
            learner_root,
            launch_manifest_path,
        )
    )
    pins: dict[Path, str] = {}
    for path, digest in (
        (config_path, expected_config_sha256),
        (bundle_path, expected_bundle_sha256),
        (migration_report_path, expected_migration_report_sha256),
        (production_binding_path, expected_binding_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        preflight._sha(digest)
        _pin(path, digest, pins)
    preflight.validate_preflight(
        mode=MODE,
        config_path=config_path,
        bundle_path=bundle_path,
        report_path=migration_report_path,
        expected_bundle_sha256=expected_bundle_sha256,
        expected_report_sha256=expected_migration_report_sha256,
        lineage_id=expectations.lineage_id,
    )
    _pin(preflight.SOURCE_PATH, SOURCE_CHECKPOINT_SHA256, pins)
    config = load_config(config_path)
    _same(config_path.name, TARGET_CONFIG_NAME, "exact new config filename")
    _algorithm(config)
    declaration = target_entropy_learning_declaration(config)
    manifest, binding = _json(launch_manifest_path), _json(production_binding_path)
    _terminal(
        manifest, expectations, declaration, collector_root, learner_root, expected_bundle_sha256
    )
    _binding(
        binding,
        manifest,
        binding_path=production_binding_path,
        binding_sha=expected_binding_sha256,
        bundle_sha=expected_bundle_sha256,
        report_sha=expected_migration_report_sha256,
        pins=pins,
    )
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    _same(bundle.kind, TARGET_ENTROPY_BRANCH_KIND, "exact new entropy branch")
    source = bundle.migrated_checkpoint
    evidence = shared._mapping(manifest.get("terminal_evidence"), "external terminal evidence")
    _same(
        set(evidence),
        {
            "collector_summary_path",
            "collector_summary_sha256",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
            "learner_ready_path_wsl",
            "learner_ready_sha256",
        },
        "terminal inventory",
    )
    summaries: dict[str, dict[str, Any]] = {}
    for role, path, path_key, sha_key in (
        (
            "collector",
            collector_root / "collector-summary.json",
            "collector_summary_path",
            "collector_summary_sha256",
        ),
        (
            "learner",
            learner_root / "summary.json",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
        ),
        ("ready", learner_root / "ready.json", "learner_ready_path_wsl", "learner_ready_sha256"),
    ):
        shared._same(_path(evidence.get(path_key)), path, "owned terminal evidence")
        _pin(path, evidence.get(sha_key), pins)
        payload = _json(path)
        if FOREIGN_DECLARATIONS & set(payload):
            raise shared.QRSACSmokeAuditError("foreign live authority declaration")
        _same(payload.get(DECLARATION_KEY), declaration, "actual exact entropy mode")
        summaries[role] = payload
    ready, summary, collector = (summaries[r] for r in ("ready", "learner", "collector"))
    checkpoint_root = learner_root / "checkpoints"
    watermark = shared._mapping(ready.get("initial_checkpoint"), "initial watermark")
    for key, value in {
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "checkpointed_transition_sha256": SOURCE_TRANSITION_SHA256,
    }.items():
        _same(watermark.get(key), value, "initial watermark custody")
    initial_path = checkpoint_root / str(watermark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoint_root or not initial_path.name.endswith("-initial.pt"):
        raise shared.QRSACSmokeAuditError("initial FULL not in owned checkpoint root")
    _pin(initial_path, watermark.get("checkpoint_sha256"), pins)
    _initial(
        shared._mapping(
            _torch().load(initial_path, map_location="cpu", weights_only=False), "initial FULL"
        ),
        bundle,
        installed_target_entropy=ready["installed_target_entropy"],
    )
    events = collector_root / "collector-metrics/events.jsonl"
    _pin(events, shared.file_sha256(events), pins)
    steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    final_chain = str(event_audit["last_transition_sha256"])
    stop = shared._mapping(summary.get("stop_checkpoint"), "final FULL")
    final_path = _path(stop.get("path"))
    if final_path.parent != checkpoint_root or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final FULL not in owned checkpoint root")
    _pin(final_path, stop.get("sha256"), pins)
    terminal_stop = shared._mapping(manifest.get("stop_checkpoint"), "terminal final")
    shared._same(_path(terminal_stop.get("path_wsl")), final_path, "terminal final path")
    _same(terminal_stop.get("sha256"), pins[final_path], "terminal final SHA")
    with shared._project_working_directory(config_path):
        loaded = load_distributed_resume_checkpoint(
            final_path,
            expected_checkpoint_sha256=pins[final_path],
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
        )
    final = loaded.payload
    base = _runtime(
        ready=ready,
        summary=summary,
        collector=collector,
        loaded=loaded,
        expectations=expectations,
        source=source,
        config=config,
        final_chain=final_chain,
    )
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=steps,
        source_counters=source["counters"],
        final_counters=final["counters"],
        required_recovery_evidence_schema_version=2,
    )
    records, retained = _retained(
        collector_root, learner_root, collector, ready, summary, expectations, final_chain, pins
    )
    raw = primitives._records(
        records,
        steps,
        source_replay=source["replay"],
        final_replay=final["replay"],
        contract=cast(Any, SimpleNamespace(steps=25000)),
    )
    primitives._finish_custody(records, source=source, final=final, events_path=events)
    replay = shared._audit_replay_rows(
        source_replay=source["replay"],
        final_replay=final["replay"],
        steps=steps,
        gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay["retained_source_state"] = shared._audit_retained_replay(
        source_replay=source["replay"], final_replay=final["replay"], new_steps=25000
    )
    replay["independent_pedal_telemetry_binding"] = (
        independent._audit_independent_rich_input_replay(
            source_replay=source["replay"],
            final_replay=final["replay"],
            steps=steps,
            gamma=config.algorithm.gamma,
        )
    )
    replay["protected_raw_fifo_proof"] = independent._audit_independent_protected_replay(
        source_payload=source, final_payload=final, steps=steps, episode_boundary_audit=boundaries
    )
    _same(final["n_step_accumulator"].get("pending"), [], "clean n-step final drain")
    _same(
        final["counters"].get("automatic_resets"),
        event_audit["exact_reset_accounting"]["ending_automatic_resets"],
        "exact final resets",
    )
    base["collector"]["exact_reset_accounting"] = shared._audit_exploration_reset_counters(
        source_counters=source["counters"], collector_summary=collector, event_audit=event_audit
    )
    base["collector"]["independent_pedal_evidence"] = independent._audit_independent_pedal_evidence(
        steps
    )
    map_identity = shared._mapping(collector.get("map_identity"), "actual map")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "map identity",
    )
    shared._sha256_text(map_identity.get("map_sha256"), "actual map SHA")
    if type(map_identity.get("map_uid")) is not str or not map_identity["map_uid"]:
        raise shared.QRSACSmokeAuditError("map UID missing")
    rows = summary.get("actor_publication_history")
    if type(rows) is not list or not 1 <= len(rows) <= 5001:
        raise shared.QRSACSmokeAuditError("bounded actual actor history missing")
    history = [
        ActorSnapshotMetadata.from_payload(shared._mapping(row, "actor metadata")) for row in rows
    ]
    _same(history[0].actor_revision, 0, "fresh actor revision zero")
    _same(history[0].source_transition_id, SOURCE_ENVIRONMENT_STEPS, "initial actor source cursor")
    published = shared._mapping(collector.get("reserved_rng_custody"), "grouped final")
    state = base64.b64decode(published["generator_state_b64"], validate=True)
    rng = audit_grouped_rng_final_custody(
        collector_root / "collector-rng-grouped-v2",
        expectations=GroupedRNGCustodyExpectations(
            identity_sha256=TARGET_IDENTITY_SHA256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
            migration_bundle_sha256=expected_bundle_sha256,
            parent_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
            initial_transition_id=SOURCE_ENVIRONMENT_STEPS,
            initial_transition_sha256=SOURCE_TRANSITION_SHA256,
            initial_sample_counter=SOURCE_COLLECTOR_SAMPLES,
            initial_generator_state_sha256=bundle.collector_action_rng.reference_cpu_state_sha256,
            initial_training_updates=SOURCE_TRAINING_UPDATES,
            final_transition_id=expectations.ending_environment_steps,
            final_training_updates=expectations.ending_training_updates,
            final_sample_counter=shared._integer(
                collector["collector_policy"].get("sample_count"), "actual draw cursor"
            ),
            final_generator_state_sha256=hashlib.sha256(state).hexdigest(),
            final_checkpoint_sha256=pins[final_path],
            custody_final_sha256=shared._sha256_text(
                published.get("final_sha256"), "RNG final SHA"
            ),
            custody_physical_final_sha256=shared._sha256_text(
                published.get("physical_final_sha256"), "RNG physical final SHA"
            ),
            custody_storage_sha256=shared._sha256_text(
                published.get("storage_sha256"), "RNG storage SHA"
            ),
            runtime_summary_sha256=pins[collector_root / "collector-summary.json"],
        ),
        final_checkpoint=loaded,
        transitions=records,
        actor_history=history,
        runtime_summary_path=collector_root / "collector-summary.json",
    )
    gates = _gates(
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=expectations,
        ready=ready,
        summary=summary,
        steps=steps,
        final=final,
        checkpoint_root=checkpoint_root,
        pins=pins,
    )
    neutral = _audit_immediate_neutral(
        collector_root=collector_root, collector=collector, events_path=events, pins=pins
    )
    safety_path = collector_root / "windows-runtime-safety.json"
    _pin(safety_path, shared.file_sha256(safety_path), pins)
    safety = _json(safety_path)
    for key, value in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), value, "cleared keep-awake " + key)
    shared._integer(safety.get("owner_thread_id"), "owner thread", minimum=1)
    shared._integer(safety.get("previous_execution_state"), "successful keep-awake", minimum=1)
    _same(
        shared._mapping(safety.get("unattended_preflight"), "blockers").get("ok"),
        True,
        "unattended preflight",
    )
    _same(safety["unattended_preflight"].get("blockers"), [], "no blockers")
    verify_source_collector_rng(project_root=_root())
    for path, digest in pins.items():
        _pin(path, digest, {})
    base.update(
        {
            "schema_version": 1,
            "ok": True,
            "status": "passed",
            "kind": AUDIT_KIND,
            "window_kind": WINDOW_KIND,
            "production_mode": MODE,
            "pure_rl": True,
            "manual_or_demonstration_data": False,
            "nonpromotable": True,
            "continuation_authorized": False,
            "automatic_resume_authorized": False,
            "promotion_authorized": False,
            "policy_speed_improvement_claimed": False,
            "required_transition_schema_version": 2,
            "required_recovery_evidence_schema_version": 2,
            DECLARATION_KEY: declaration,
            "initial_full_learning_state_preserved": True,
            "source_collector_sample_cursor": SOURCE_COLLECTOR_SAMPLES,
            "next_new_collector_sample_index": SOURCE_COLLECTOR_SAMPLES + 1,
            "historical_unlinked_draw_counted_as_new": False,
            "old_grouped_lineage_resumed": False,
            "episode_boundaries": boundaries,
            "retained_transition_audit": retained,
            "authenticated_record_content": raw,
            "event_and_transition_chain": dict(event_audit),
            "replay": replay,
            "collector_rng": rng,
            "immediate_neutral": neutral,
            "keep_awake": {"activated_successfully": True, "cleared": True},
            "identity": {
                "run_id": expectations.run_id,
                "lineage_id": expectations.lineage_id,
                "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
                "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
            },
            "counters": {
                "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
                "starting_training_updates": SOURCE_TRAINING_UPDATES,
                "ending_environment_steps": expectations.ending_environment_steps,
                "ending_training_updates": expectations.ending_training_updates,
                "environment_steps_added": 25000,
                "training_updates_added": 25000,
            },
            "checkpoints": {
                "final_path": str(final_path),
                "final_sha256": pins[final_path],
                "evaluation_gates": gates,
                "strict_production_resume_load": True,
                "resume_core_state_sha256": loaded.core_state_sha256,
                "checkpoint_not_authorized_for_continuation_or_promotion": True,
            },
            "immutable_inputs": {
                str(p): {"sha256_before": h, "sha256_after": h, "unchanged": True}
                for p, h in pins.items()
            },
        }
    )
    return base
