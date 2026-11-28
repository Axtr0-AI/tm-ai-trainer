"""Strict isolated 25k geometry learning validation; never a smoke reinterpretation.

Existing 5k APIs, evidence and bindings are untouched. Both arms start only from the
published immutable bootstraps. The whole retained schema-2 stream, original completed
guard and actual full evaluation snapshots are mandatory. No continuation is authorized.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord
from tmrl_speedrun.bounded_transition_audit import (
    LEARNING_AUDIT_METADATA_FILENAME,
    GeometryPreviewLearningTransitionAuditPolicy,
    verify_geometry_preview_learning_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_collector import CollectorRNGStateStore
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import _torch, load_migration_bundle, state_digest
from tmrl_speedrun.geometry_preview_models import model_layout
from tmrl_speedrun.qrsac_geometry_preview_migration import (
    GEOMETRY_PREVIEW_BRANCH_KIND,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    TARGETS,
    ZERO_CHAIN_SHA256,
    validate_qrsac_geometry_preview_bundle,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    PAIR_REPORT_SHA256 as PAIR_REPORT_SHA256,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    PUBLISHED_BUNDLES as PUBLISHED_BUNDLES,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    REQUIRED_RUNTIME_SOURCES as SMOKE_RUNTIME_SOURCES,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _canonical_project_root as _canonical_project_root,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _hello as _hello,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _json as _json,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _load_initial_checkpoint as _load_initial_checkpoint,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _path as _path,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _pin as _pin,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _runtime_safety as _runtime_safety,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _same as _same,
)
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import (
    _watermarks_and_finish_events as _watermarks_and_finish_events,
)

GEOMETRY_PREVIEW_LEARNING_VALIDATION_AUDIT_KIND = (
    "qrsac_geometry_preview_learning_validation_audit_v1"
)
GATE_STEPS = (5000, 10000, 25000)
REQUIRED_RUNTIME_SOURCES = frozenset(
    (SMOKE_RUNTIME_SOURCES - {"tools/audit_qrsac_geometry_preview_live_smoke.py"})
    | {
        "src/tmrl_speedrun/qrsac_geometry_preview_learning_validation_audit.py",
        "tools/audit_qrsac_geometry_preview_learning_validation.py",
    }
)


@dataclass(frozen=True, slots=True)
class GeometryPreviewLearningExpectations(shared.SmokeExpectations):
    """A distinct fixed contract; historical SmokeExpectations still rejects 25k."""

    new_steps: int = 25000

    def __post_init__(self) -> None:
        if type(self.new_steps) is not int or self.new_steps != 25000:
            raise ValueError("geometry learning validation requires exactly25000")
        for name in ("run_id", "lineage_id"):
            value = getattr(self, name)
            if type(value) is not str or not value.strip():
                raise ValueError("geometry learning run/lineage must be nonempty")
        for name in ("identity_sha256", "parent_sha256", "chain_anchor_sha256"):
            shared._sha256_text(getattr(self, name), "geometry learning " + name)
        for name in ("starting_environment_steps", "starting_training_updates"):
            shared._integer(getattr(self, name), "geometry learning " + name)


def geometry_preview_learning_validation_declaration(arm: str) -> dict[str, Any]:
    if arm not in PUBLISHED_BUNDLES:
        raise shared.QRSACSmokeAuditError("unknown geometry-preview arm")
    return {
        "schema_version": 1,
        "kind": "qrsac_geometry_preview_learning_validation_v1",
        "mode": "GeometryPreviewLearningValidation",
        "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": list(GATE_STEPS),
        "geometry_preview_arm": arm,
        "observation_dim": 112,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_geometry_preview_migration",
        "actor_freeze_restart": False,
        "promotion_authorized": False,
        "infinite_authorized": False,
    }


def _expectations(
    expectations: GeometryPreviewLearningExpectations,
    config: ProjectConfig,
    config_sha: str,
) -> tuple[str, dict[str, str]]:
    selector = config.observation.geometry_preview
    if selector not in TARGETS:
        raise shared.QRSACSmokeAuditError(
            "geometry validation needs an authenticated enabled selector"
        )
    target = TARGETS[selector]
    expected: Any
    for value, expected, label in (
        (
            type(expectations),
            GeometryPreviewLearningExpectations,
            "exact validation expectations type",
        ),
        (expectations.new_steps, 25000, "25000-row budget"),
        (expectations.starting_environment_steps, SOURCE_ENVIRONMENT_STEPS, "source env"),
        (expectations.starting_training_updates, SOURCE_TRAINING_UPDATES, "source updates"),
        (expectations.parent_sha256, SOURCE_CHECKPOINT_SHA256, "full397b parent"),
        (expectations.chain_anchor_sha256, ZERO_CHAIN_SHA256, "fresh ZERO chain"),
        (config_sha, target["config_sha256"], "pinned arm config"),
        (expectations.identity_sha256, target["identity_sha256"], "new112 identity"),
        (expectations.lineage_id, target["experiment"] + "-lineage-v1", "new112 lineage"),
    ):
        shared._same(value, expected, label)
    independent._audit_independent_algorithm(config)
    for name, expected in {
        "name": "qrsac",
        "device": "cuda:0",
        "critic_type": "quantile",
        "num_quantiles": 32,
        "num_critics": 2,
        "n_step": 5,
        "hidden_sizes": (64, 64),
        "drop_top_quantiles": 0,
        "quantile_huber_kappa": 1.0,
        "warmup_steps": 32,
        "updates_per_env_step": 1.0,
    }.items():
        shared._same(getattr(config.algorithm, name), expected, f"geometry algorithm {name}")
    shared._same(config.replay.batch_size, 32, "geometry batch32")
    return target["arm"], target


def _binding(
    binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    binding_path: Path,
    binding_sha: str,
    config_path: Path,
    config_sha: str,
    bundle_path: Path,
    bundle_sha: str,
    report_path: Path,
    expectations: GeometryPreviewLearningExpectations,
    arm: str,
    pins: dict[Path, str],
) -> None:
    _same(binding.get("schema_version"), 1, "binding schema")
    _same(binding.get("kind"), "tmrl_qrsac_nstep5_production_binding", "binding kind")
    root = _canonical_project_root()
    runtime_root = Path(__file__).resolve().parents[2]
    expected_name = f"production-binding-{arm.replace('_', '-')}-learning-validation-v1.json"
    shared._same(
        binding_path,
        root / "dist/gpu/qrsac-geometry-preview-v1" / expected_name,
        "canonical externally pinned geometry binding",
    )
    claimed = shared._mapping(manifest.get("production_binding"), "terminal binding")
    _same(set(claimed), {"path", "sha256"}, "terminal binding exact fields")
    shared._same(_path(claimed["path"]), binding_path, "terminal physical binding path")
    _same(claimed["sha256"], binding_sha, "terminal externally trusted binding SHA")
    for key, path, sha in (
        ("config", config_path, config_sha),
        ("bundle", bundle_path, bundle_sha),
        ("report", report_path, PAIR_REPORT_SHA256),
    ):
        entry = shared._mapping(binding.get(key), f"binding {key}")
        _same(entry.get("sha256"), sha, f"binding {key} SHA")
        original_path = root / str(entry.get("windows_relative", "")).replace("\\", "/")
        _pin(original_path, sha, pins)
        if path != original_path:
            shared._same(_path(entry.get("wsl")), path, f"binding {key} exact WSL copy path")
    source = shared._mapping(binding.get("source"), "binding original source")
    for key, expected in (
        ("checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
        ("transition_sha256", ZERO_CHAIN_SHA256),
        ("next_transition_id", SOURCE_ENVIRONMENT_STEPS + 1),
    ):
        _same(source.get(key), expected, f"binding source {key}")
    target = shared._mapping(binding.get("target"), "binding target")
    for key, expected in (
        ("algorithm", "qrsac"),
        ("n_step", 5),
        ("actor_payload_kind", "tmrl_qrsac_geometry_preview_actor_v1"),
        ("actor_freeze_until_update", 1255445),
        ("continuation_identity_sha256", expectations.identity_sha256),
        ("migration_kind", GEOMETRY_PREVIEW_BRANCH_KIND),
        ("physical_pedal_modes", 4),
        ("observation_dim", 112),
        ("geometry_preview_arm", arm),
        ("geometry_preview_mode", "GeometryPreviewLearningValidation"),
        ("clean_reset", False),
        ("replay_action_semantics", "requested_command_v2"),
    ):
        _same(target.get(key), expected, f"binding target {key}")
    _same(
        shared._mapping(binding.get("run"), "binding run").get("lineage_id"),
        expectations.lineage_id,
        "binding new lineage",
    )
    audit = shared._mapping(binding.get("audit"), "binding audit")
    _same(
        audit.get("output_kind"),
        GEOMETRY_PREVIEW_LEARNING_VALIDATION_AUDIT_KIND,
        "binding audit kind",
    )
    sources = audit.get("runtime_sources")
    sync = manifest.get("code_sync")
    if not isinstance(sources, list) or not isinstance(sync, list):
        raise shared.QRSACSmokeAuditError("binding-authorized runtime closure is missing")
    names: set[str] = set()
    for raw in sources:
        row = shared._mapping(raw, "binding runtime source")
        _same(set(row), {"windows_relative", "sha256"}, "runtime source fields")
        relative = row["windows_relative"]
        if not isinstance(relative, str) or ".." in relative.replace("\\", "/").split("/"):
            raise shared.QRSACSmokeAuditError("runtime source relative path invalid")
        normalized = relative.replace("\\", "/")
        if normalized in names or Path(normalized).is_absolute() or ":" in normalized:
            raise shared.QRSACSmokeAuditError("duplicate/nonrelative runtime source")
        names.add(normalized)
        matching = [
            entry
            for entry in sync
            if isinstance(entry, dict)
            and str(entry.get("relative_path", "")).replace("\\", "/") == normalized
        ]
        if len(matching) != 1:
            raise shared.QRSACSmokeAuditError("runtime source missing/duplicated in code_sync")
        _same(set(matching[0]), {"relative_path", "sha256"}, "code_sync row fields")
        _same(matching[0]["sha256"], row["sha256"], "trusted runtime code_sync SHA")
        _pin(root / normalized, row["sha256"], pins)
        _pin(runtime_root / normalized, row["sha256"], pins)
    if not names >= REQUIRED_RUNTIME_SOURCES:
        raise shared.QRSACSmokeAuditError("geometry runtime closure omits required dependencies")
    for prefix, expected_relative in (
        ("module", "src/tmrl_speedrun/qrsac_geometry_preview_learning_validation_audit.py"),
        ("tool", "tools/audit_qrsac_geometry_preview_learning_validation.py"),
    ):
        _same(
            str(audit.get(prefix + "_windows_relative", "")).replace("\\", "/"),
            expected_relative,
            "bound audit entrypoint",
        )
        _same(
            audit.get(prefix + "_sha256"),
            pins[root / expected_relative],
            "bound audit entrypoint physical SHA",
        )


def _terminal(
    manifest: Mapping[str, Any],
    *,
    expectations: GeometryPreviewLearningExpectations,
    arm: str,
    config_sha: str,
    bundle_sha: str,
    collector_root: Path,
    learner_root: Path,
) -> None:
    forbidden = {
        "continuation_authorization",
        "audit_runtime_compatibility",
        "learning_dose_probe",
        "long_learning_validation",
        "geometry_preview_smoke",
    }
    if forbidden & set(manifest):
        raise shared.QRSACSmokeAuditError(
            "geometry validation cannot reuse historical authorization"
        )
    for key, expected in {
        "schema_version": 1,
        "status": "clean_stop_pending_geometry_preview_learning_audit",
        "profile": "qrsac_nstep5_geometrypreviewlearningvalidation",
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
        "source_transition_sha256": ZERO_CHAIN_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "final_environment_steps": expectations.ending_environment_steps,
        "final_training_updates": expectations.ending_training_updates,
        "config_sha256": config_sha,
        "bundle_sha256": bundle_sha,
        "continuation_identity_sha256": expectations.identity_sha256,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "geometry_preview_learning_validation": geometry_preview_learning_validation_declaration(
            arm
        ),
    }.items():
        _same(manifest.get(key), expected, f"terminal geometry {key}")
    resume = shared._mapping(manifest.get("resume"), "geometry no-resume")
    _same(resume.get("enabled"), False, "geometry fresh migration only")
    roots = shared._mapping(manifest.get("roots"), "geometry roots")
    shared._same(_path(roots.get("collector_windows")), collector_root, "exact collector root")
    shared._same(_path(roots.get("learner_wsl")), learner_root, "exact learner root")
    tag = manifest.get("session_tag")
    if (
        not isinstance(tag, str)
        or not tag
        or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in tag
        )
    ):
        raise shared.QRSACSmokeAuditError("geometry session tag invalid")
    stem = arm.replace("_", "-")
    expected_root = _canonical_project_root() / "dist/gpu/qrsac-geometry-preview-v1"
    shared._same(
        collector_root,
        expected_root / f"windows-collector-geometry-preview-{stem}-learning-v1-{tag}",
        "isolated geometry collector ownership",
    )
    shared._same(
        _path(roots.get("service_windows")),
        expected_root / f"service-geometry-preview-{stem}-learning-v1-{tag}",
        "service ownership",
    )
    shared._same(
        learner_root,
        Path(f"/home/user/tmrl-runs/qrsac-geometry-preview-{stem}-learning-v1-{tag}"),
        "isolated geometry learner ownership",
    )


def _retention_marker(payload: Mapping[str, Any], hello: SessionHello) -> str:
    _same(
        payload.get("bounded_transition_audit"),
        GeometryPreviewLearningTransitionAuditPolicy().declaration(hello),
        "mandatory identical bounded transition declaration",
    )
    metadata = shared._mapping(payload.get("bounded_transition_audit_metadata"), "retention pin")
    _same(set(metadata), {"filename", "role", "sha256"}, "retention metadata keys")
    _same(metadata["filename"], LEARNING_AUDIT_METADATA_FILENAME, "retention metadata filename")
    _same(metadata["role"], hello.role, "retention metadata role")
    return shared._sha256_text(metadata["sha256"], "retention metadata SHA")


def _collector_learning_declaration(payload: Mapping[str, Any], *, arm: str) -> None:
    if set(payload) & {
        "geometry_preview_smoke",
        "long_learning_validation",
        "learning_dose_probe",
        "continuation_authorization",
    }:
        raise shared.QRSACSmokeAuditError("collector contains a foreign validation mode")
    _same(
        payload.get("geometry_preview_learning_validation"),
        geometry_preview_learning_validation_declaration(arm),
        "collector exact isolated learning validation declaration",
    )


def _records(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    *,
    arm: str,
    final_replay: Mapping[str, Any],
    source_replay: Mapping[str, Any],
) -> dict[str, Any]:
    if len(records) != 25000 or len(steps) != 25000:
        raise shared.QRSACSmokeAuditError("geometry full bodies/events must both contain25000")
    nonzero = 0
    finish_times: list[int] = []
    for offset, (record, step) in enumerate(zip(records, steps, strict=True)):
        for value, expected, label in (
            (record.transition_id, step.transition_id, "id"),
            (record.previous_transition_sha256, step.previous_sha256, "predecessor"),
            (record.content_sha256, step.content_sha256, "canonical content hash"),
            (record.collector.episodes_started, step.episode, "episode"),
            (record.replay_action, step.replay_action, "requested replay action"),
            (record.reward, step.reward, "reward"),
            (record.reward_components, step.reward_components, "components"),
            (record.terminated, step.terminated, "terminated"),
            (record.truncated, step.truncated, "truncated"),
            (record.terminal_reason, step.reason, "reason"),
        ):
            shared._same(value, expected, f"retained body vs event {label}")
        _same(record.schema_version, 2, "mandatory retained schema2")
        if len(record.observation) != 112 or len(record.next_observation) != 112:
            raise shared.QRSACSmokeAuditError("retained geometry body has wrong dimensions")
        for values, expected, label in (
            (record.next_observation[68:71], step.rich_input, "current rich input"),
            (record.next_observation[103:106], step.executed_action, "current executed input"),
        ):
            if expected is None or not np.allclose(values, expected, rtol=1e-6, atol=1e-6):
                raise shared.QRSACSmokeAuditError(f"authenticated112 observation {label} mismatch")
        if offset and steps[offset - 1].episode == step.episode:
            previous = steps[offset - 1]
            for values, expected in (
                (record.observation[68:71], previous.rich_input),
                (record.observation[103:106], previous.executed_action),
                (record.next_observation[15:18], previous.rich_input),
                (record.next_observation[50:53], previous.executed_action),
            ):
                if expected is None or not np.allclose(values, expected, rtol=1e-6, atol=1e-6):
                    raise shared.QRSACSmokeAuditError("authenticated112 history input mismatch")
        for observation in (record.observation, record.next_observation):
            tail = np.asarray(observation[106:], dtype=np.float32)
            if not np.isfinite(tail).all() or np.any(np.abs(tail) > 5):
                raise shared.QRSACSmokeAuditError("geometry tail is nonfinite/outside codec bounds")
            nonzero += int(bool(np.any(tail != 0)))
            if arm == "zero_control" and np.any(tail != 0):
                raise shared.QRSACSmokeAuditError("zero-control retained body has nonzero tail")
        if record.episode_finish_time_ms is not None:
            finish_times.append(record.episode_finish_time_ms)
    if arm == "geometry_treatment" and not nonzero:
        raise shared.QRSACSmokeAuditError("geometry treatment never exposed any actual tail")
    if not finish_times:
        raise shared.QRSACSmokeAuditError(
            "end-to-end validation requires a successful current-time finish"
        )
    data = shared._mapping(final_replay.get("data"), "final112 replay arrays")
    indices = shared._new_replay_indices(source_replay, 25000)
    horizons = list(shared._expected_n_step_rows(steps, gamma=1.0, n_step=5))
    for offset, (index, expected_horizon) in enumerate(zip(indices, horizons, strict=True)):
        end = offset + expected_horizon[3] - 1
        for name, observation in (
            ("observations", records[offset].observation),
            ("next_observations", records[end].next_observation),
        ):
            array = np.asarray(data[name])
            if array.dtype != np.float32 or array.shape != (25000, 112):
                raise shared.QRSACSmokeAuditError("final112 replay dtype/occupied shape mismatch")
            if not np.array_equal(array[index], np.asarray(observation, dtype=np.float32)):
                raise shared.QRSACSmokeAuditError(
                    "n-step observations differ from retained full bodies"
                )
    return {
        "full_records": 25000,
        "required_schema_version": 2,
        "observation_dim": 112,
        "tail_observations_nonzero": nonzero,
        "authoritative_current_episode_finish_times_ms": finish_times,
        "run_best_not_used_as_terminal_time": True,
        "nstep_observations_bound_to_retained_bodies": True,
        "raw_geometry_independently_recomputed": False,
    }


def _evaluation_gates(
    *,
    config_path: Path,
    config: ProjectConfig,
    bundle: Any,
    bundle_path: Path,
    expectations: GeometryPreviewLearningExpectations,
    checkpoint_root: Path,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    initial_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    source_guard: Mapping[str, Any],
    pins: dict[Path, str],
    arm: str,
) -> dict[str, Any]:
    """Authenticate real full-state 5k/10k/25k snapshots, not actor-only exports."""
    expected: Any
    observed: Any
    _same(
        list(config.checkpoint.evaluation_gate_relative_steps), [], "unchanged config gate recipe"
    )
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
    for role, payload in (("ready", ready), ("summary", summary)):
        if set(payload) & {
            "geometry_preview_smoke",
            "long_learning_validation",
            "learning_dose_probe",
            "continuation_authorization",
        }:
            raise shared.QRSACSmokeAuditError("evaluation gates declare another training contract")
        _same(
            payload.get("evaluation_gate_schedule"), schedule, role + " exact evaluation schedule"
        )
        _same(
            payload.get("geometry_preview_learning_validation"),
            geometry_preview_learning_validation_declaration(arm),
            role + " exact isolated learning validation declaration",
        )
    gates = summary.get("evaluation_gates")
    if not isinstance(gates, list) or len(gates) != 3 or len(steps) != 25000:
        raise shared.QRSACSmokeAuditError(
            "geometry learning requires all three gates and25000 rows"
        )
    source_diag = PolicyGuardDiagnostics.from_state_dict(
        initial_payload["distributed_runtime"]["policy_guard_diagnostics"]
    )
    proofs: list[dict[str, Any]] = []
    for relative, raw in zip(GATE_STEPS, gates, strict=True):
        gate = shared._mapping(raw, "geometry evaluation gate")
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
            "full evaluation gate metadata keys",
        )
        env, updates = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
        for name, expected in (
            ("relative_environment_steps", relative),
            ("environment_steps", env),
            ("training_updates", updates),
        ):
            _same(gate.get(name), expected, "actual evaluation gate " + name)
        path = _path(gate.get("path"))
        if path.parent != checkpoint_root:
            raise shared.QRSACSmokeAuditError("evaluation gate is outside owned checkpoint root")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "exact genuine evaluation gate filename",
        )
        _same(
            path.stat().st_size,
            shared._integer(gate["bytes"], "gate bytes", minimum=1),
            "genuine gate physical bytes",
        )
        _pin(path, gate["sha256"], pins)
        with shared._project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path,
                expected_checkpoint_sha256=pins[path],
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=expectations.identity_sha256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        chain = steps[relative - 1].content_sha256
        for observed, expected, label in (
            (loaded.source_path, path, "path"),
            (loaded.source_sha256, pins[path], "SHA"),
            (loaded.environment_steps, env, "environment steps"),
            (loaded.training_updates, updates, "training updates"),
            (loaded.transition_sha256, chain, "authenticated transition chain"),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot", "evaluation-only kind"),
            (loaded.prior_service_generation, 0, "fresh source service generation"),
        ):
            shared._same(observed, expected, "strict gate " + label)
        payload = shared._mapping(loaded.payload, "full gate payload")
        _same(payload.get("schema_version"), 2, "full gate schema")
        _same(payload.get("kind"), "distributed_evaluation_gate", "full gate kind")
        runtime = shared._mapping(payload.get("distributed_runtime"), "full gate runtime")
        _same(runtime.get("resume_eligible"), False, "gate is not a resume source")
        guard = shared._mapping(
            shared._mapping(payload.get("learner"), "gate learner").get("policy_guard"),
            "gate original guard",
        )
        for name in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            shared._same(
                state_digest(guard.get(name)),
                state_digest(source_guard.get(name)),
                "gate unchanged inherited guard " + name,
            )
        due = shared._actor_updates_in_window(
            starting_updates=SOURCE_TRAINING_UPDATES,
            ending_updates=updates,
            freeze_boundary=1255445,
            interval=4,
        )
        _same(due, relative // 4, "gate original completed freeze scheduled actor attempts")
        diagnostics = PolicyGuardDiagnostics.from_state_dict(
            runtime.get("policy_guard_diagnostics")
        )
        attempts = shared._audit_exploration_guard_counters(
            learner=diagnostics.to_snapshot_fields(),
            source=source_diag,
            scheduled_attempts=due,
            new_steps=relative,
            maximum_step_kl=config.algorithm.max_actor_step_kl or 0.0,
        )
        if relative == 25000:
            for name in ("learner", "counters"):
                shared._same(
                    state_digest(payload.get(name)),
                    state_digest(final_payload.get(name)),
                    "final evaluation gate exact final " + name,
                )
            final_runtime = shared._mapping(
                final_payload.get("distributed_runtime"), "final runtime"
            )
            shared._same(
                state_digest(runtime.get("learner_gpu_generator_state")),
                state_digest(final_runtime.get("learner_gpu_generator_state")),
                "final evaluation gate exact final private update RNG",
            )
        proofs.append(
            {
                **gate,
                "transition_sha256": chain,
                "full_state": True,
                "resume_eligible": False,
                "strict_play_only_loader": True,
                "actor_attempt_audit": attempts,
            }
        )
    return {
        "kind": "qrsac_geometry_preview_full_evaluation_gates_v1",
        "schema_version": 1,
        "relative_steps": list(GATE_STEPS),
        "gates": proofs,
        "final_gate_entire_learner_counters_and_update_rng_match_final": True,
        "replay_nstep_core_clean_tail_equality_claimed": False,
    }


def audit_qrsac_geometry_preview_learning_validation(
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
    expectations: GeometryPreviewLearningExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    """All gates are mandatory; no historical/default/partial-evidence fallback."""
    expected: Any
    value: Any
    _same(required_transition_schema_version, 2, "explicit schema2 transition admission")
    _same(required_recovery_evidence_schema_version, 2, "explicit schema2 recovery admission")
    paths = [
        config_path,
        bundle_path,
        migration_report_path,
        production_binding_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ]
    (
        config_path,
        bundle_path,
        migration_report_path,
        production_binding_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ) = [path.expanduser().resolve() for path in paths]
    pins: dict[Path, str] = {}
    for path, sha in (
        (config_path, expected_config_sha256),
        (bundle_path, expected_bundle_sha256),
        (migration_report_path, expected_migration_report_sha256),
        (production_binding_path, expected_binding_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        _pin(path, sha, pins)
    config = load_config(config_path)
    arm, target = _expectations(expectations, config, expected_config_sha256)
    _same(expected_bundle_sha256, PUBLISHED_BUNDLES[arm], "published immutable arm bundle")
    _same(expected_migration_report_sha256, PAIR_REPORT_SHA256, "published immutable pair report")
    _same(config_path.name, target["config_name"], "authenticated config filename")
    manifest, binding = _json(launch_manifest_path), _json(production_binding_path)
    _terminal(
        manifest,
        expectations=expectations,
        arm=arm,
        config_sha=expected_config_sha256,
        bundle_sha=expected_bundle_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
    )
    _binding(
        binding,
        manifest,
        binding_path=production_binding_path,
        binding_sha=expected_binding_sha256,
        config_path=config_path,
        config_sha=expected_config_sha256,
        bundle_path=bundle_path,
        bundle_sha=expected_bundle_sha256,
        report_path=migration_report_path,
        expectations=expectations,
        arm=arm,
        pins=pins,
    )
    report = _json(migration_report_path)
    _same(report.get("kind"), "qrsac_geometry_preview_migration_pair_report_v1", "pair report kind")
    _same(report.get("source_checkpoint_sha256"), SOURCE_CHECKPOINT_SHA256, "pair parent397b")
    source_path = _path(report.get("source_path"))
    _pin(source_path, SOURCE_CHECKPOINT_SHA256, pins)
    for other_arm, digest in PUBLISHED_BUNDLES.items():
        sibling = bundle_path.parent / (
            f"branch-migration-qrsac-geometry-preview-{other_arm.replace('_', '-')}-v1.pt"
        )
        _pin(sibling, digest, pins)
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=expectations.identity_sha256,
    )
    validate_qrsac_geometry_preview_bundle(bundle)
    migrated = shared._mapping(bundle.migrated_checkpoint, "validated112 migration")
    source_replay = shared._mapping(migrated.get("replay"), "fresh112 replay")
    for name, expected in (
        ("size", 0),
        ("position", 0),
        ("total_inserted", SOURCE_ENVIRONMENT_STEPS),
    ):
        _same(source_replay.get(name), expected, f"fresh replay {name}")
    source_learner = shared._mapping(migrated.get("learner"), "expanded inherited learner")
    source_guard = shared._mapping(source_learner.get("policy_guard"), "original complete guard")
    _same(source_guard.get("anchor_start_updates"), 1250445, "original freeze anchor")
    _same(source_guard.get("unfreeze_update"), 1255445, "completed original freeze boundary")
    events_path = collector_root / "collector-metrics/events.jsonl"
    _pin(events_path, shared.file_sha256(events_path), pins)
    steps, event_audit = shared._read_event_evidence(
        events_path,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    if not event_audit["automatic_reset_cycles"]:
        raise shared.QRSACSmokeAuditError(
            "end-to-end validation did not prove automatic finish recovery"
        )
    final_chain = str(event_audit["last_transition_sha256"])
    loaded_json: dict[str, dict[str, Any]] = {}
    for name, path in (
        ("collector", collector_root / "collector-summary.json"),
        ("ready", learner_root / "ready.json"),
        ("learner", learner_root / "summary.json"),
        ("safety", collector_root / "windows-runtime-safety.json"),
    ):
        _pin(path, shared.file_sha256(path), pins)
        loaded_json[name] = _json(path)
    collector, ready, summary = (loaded_json[name] for name in ("collector", "ready", "learner"))
    evidence = shared._mapping(manifest.get("terminal_evidence"), "terminal summary pins")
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
        "terminal evidence exact fields",
    )
    for path_field, sha_field, path in (
        (
            "collector_summary_path",
            "collector_summary_sha256",
            collector_root / "collector-summary.json",
        ),
        ("learner_summary_path_wsl", "learner_summary_sha256", learner_root / "summary.json"),
        ("learner_ready_path_wsl", "learner_ready_sha256", learner_root / "ready.json"),
    ):
        shared._same(_path(evidence.get(path_field)), path, "terminal evidence path")
        _same(evidence.get(sha_field), pins[path], "terminal physical evidence SHA")
    _collector_learning_declaration(collector, arm=arm)
    collector_audit = shared._audit_collector_summary(
        collector,
        expectations=expectations,
        final_chain=final_chain,
    )
    _same(collector.get("resume_checkpoint_sha256"), None, "no inherited validation collector")
    shared._same(
        _path(collector.get("collector_state_root")), collector_root, "fresh collector state"
    )
    map_identity = shared._mapping(collector.get("map_identity"), "map identity")
    _same(
        map_identity.get("map_uid_fingerprint"),
        config.progress.expected_map_uid_fingerprint,
        "expected training map fingerprint",
    )
    shared._sha256_text(map_identity.get("map_sha256"), "actual map hash")
    for payload, context in ((ready, "ready"), (summary, "summary")):
        for key, expected in (
            ("schema_version", 1),
            ("run_id", expectations.run_id),
            ("lineage_id", expectations.lineage_id),
            ("service_generation", 0),
            ("resume_checkpoint_sha256", None),
            ("environment_temporal_state_restored", False),
        ):
            _same(payload.get(key), expected, f"learner {context} {key}")
    _same(ready.get("status"), "ready", "learner readiness")
    _same(ready.get("continuation_identity_sha256"), expectations.identity_sha256, "ready identity")
    _same(ready.get("parent_checkpoint_sha256"), SOURCE_CHECKPOINT_SHA256, "ready parent")
    _same(ready.get("next_transition_id"), SOURCE_ENVIRONMENT_STEPS + 1, "ready first transition")
    _same(summary.get("status"), "clean_stop", "learner cleanstop")
    _same(summary.get("error"), None, "learner no error")
    learner = shared._mapping(summary.get("learner"), "learner counters")
    for key, expected in (
        ("environment_steps", expectations.ending_environment_steps),
        ("training_updates", expectations.ending_training_updates),
        ("replay_total_inserted", expectations.ending_environment_steps),
        ("checkpointed_transition_id", expectations.ending_environment_steps),
        ("checkpointed_transition_sha256", final_chain),
    ):
        _same(learner.get(key), expected, f"ending learner {key}")
    transport = shared._mapping(summary.get("transport"), "learner transport")
    for key, expected in (
        ("accepted_through", expectations.ending_environment_steps),
        ("checkpointed_through", expectations.ending_environment_steps),
        ("queue_depth", 0),
        ("protocol_failures", 0),
        ("retryable_disconnects", 0),
        ("transitions_received", 25000),
        ("clean_stops", 1),
    ):
        _same(transport.get(key), expected, f"learner transport {key}")
    _same(summary.get("gpu"), ready.get("gpu"), "GPU attestation before/after")
    gpu = shared._audit_gpu(shared._mapping(ready.get("gpu"), "ready GPU"))
    # The initial checkpoint directly proves actual startup installed the entire bundle,
    # rather than merely publishing a configuration-only split-layout declaration.
    initial = shared._mapping(ready.get("initial_checkpoint"), "initial watermark")
    checkpoint_root = learner_root / "checkpoints"
    initial_path = checkpoint_root / str(initial.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoint_root or not initial_path.name.endswith("-initial.pt"):
        raise shared.QRSACSmokeAuditError("initial checkpoint ownership invalid")
    _pin(initial_path, initial.get("checkpoint_sha256"), pins)
    initial_payload = _load_initial_checkpoint(
        initial_path,
        expected_sha256=pins[initial_path],
    )
    initial_runtime = shared._mapping(initial_payload.get("distributed_runtime"), "initial runtime")
    for key, expected in (
        ("service_generation", 0),
        ("transition_sha256", ZERO_CHAIN_SHA256),
        ("transition_id", SOURCE_ENVIRONMENT_STEPS),
        ("resume_parent_checkpoint_sha256", None),
        ("resume_parent_transition_id", None),
        ("resume_parent_transition_sha256", None),
    ):
        _same(initial_runtime.get(key), expected, f"actual initial runtime {key}")
    for key, stream in (
        ("learner_gpu_rng_derivation", bundle.learner_gpu_rng),
        ("collector_action_rng_derivation", bundle.collector_action_rng),
    ):
        shared._same(
            state_digest(initial_runtime.get(key)),
            state_digest(stream.to_state_dict()),
            "new dedicated stream provenance, never source runtime stream",
        )
    for name in ("learner", "replay", "protected_success_replay", "n_step_accumulator"):
        shared._same(
            state_digest(initial_payload.get(name)),
            state_digest(migrated.get(name)),
            f"actual initial checkpoint exact fresh112 {name}",
        )
    for key, expected in (
        ("environment_steps", SOURCE_ENVIRONMENT_STEPS),
        ("training_updates", SOURCE_TRAINING_UPDATES),
        ("checkpointed_transition_sha256", ZERO_CHAIN_SHA256),
    ):
        _same(initial.get(key), expected, f"initial watermark {key}")
    final = shared._mapping(summary.get("stop_checkpoint"), "final checkpoint")
    final_path = _path(final.get("path"))
    if final_path.parent != checkpoint_root or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final checkpoint ownership invalid")
    _same(final.get("resume_eligible"), True, "underlying clean full checkpoint")
    _pin(final_path, final.get("sha256"), pins)
    stop = shared._mapping(manifest.get("stop_checkpoint"), "terminal final checkpoint")
    shared._same(_path(stop.get("path_wsl")), final_path, "terminal final path")
    _same(stop.get("sha256"), pins[final_path], "terminal final SHA")
    with shared._project_working_directory(config_path):
        resume = load_distributed_resume_checkpoint(
            final_path,
            expected_checkpoint_sha256=pins[final_path],
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=expectations.identity_sha256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
        )
    for value, expected, label in (
        (resume.environment_steps, expectations.ending_environment_steps, "env"),
        (resume.training_updates, expectations.ending_training_updates, "updates"),
        (resume.transition_sha256, final_chain, "chain"),
        (resume.prior_service_generation, 0, "generation"),
        (resume.clean_stop_reason, "max_environment_steps", "clean reason"),
    ):
        shared._same(value, expected, f"strict full checkpoint {label}")
    final_payload = shared._mapping(resume.payload, "final full state")
    final_learner = shared._mapping(final_payload.get("learner"), "final learner state")
    final_guard = shared._mapping(final_learner.get("policy_guard"), "final guard")
    for name in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        shared._same(
            state_digest(final_guard.get(name)),
            state_digest(source_guard.get(name)),
            f"unchanged original guard {name}",
        )
    for name in (
        "actor",
        "actor_optimizer",
        "critic",
        "critic_optimizer",
        "target_critic",
        "log_alpha",
        "alpha_optimizer",
    ):
        shared._tensor_tree_audit(final_learner.get(name), f"final finite {name}")
        if state_digest(final_learner.get(name)) == state_digest(source_learner.get(name)):
            raise shared.QRSACSmokeAuditError(f"unfrozen geometry learner {name} did not change")
    source_diag = PolicyGuardDiagnostics.from_state_dict(
        initial_runtime.get("policy_guard_diagnostics"),
    )
    shared._same(
        source_diag.to_state_dict(),
        PolicyGuardDiagnostics().to_state_dict(),
        "fresh geometry runtime diagnostics start at zero, not inherited",
    )
    scheduled = shared._actor_updates_in_window(
        starting_updates=SOURCE_TRAINING_UPDATES,
        ending_updates=expectations.ending_training_updates,
        freeze_boundary=1255445,
        interval=4,
    )
    _same(scheduled, 6250, "original completed freeze6250 scheduled actor attempts")
    attempts = shared._audit_exploration_guard_counters(
        learner=learner,
        source=source_diag,
        scheduled_attempts=scheduled,
        new_steps=25000,
        maximum_step_kl=config.algorithm.max_actor_step_kl or 0.0,
    )
    for name, value in resume.policy_guard_diagnostics.to_snapshot_fields().items():
        shared._same(learner.get(name), value, f"checkpoint actual guard diagnostic {name}")
    latest = shared._mapping(summary.get("latest_step"), "final learner callback")
    for name, expected in (
        ("transition_id", expectations.ending_environment_steps),
        ("environment_steps", expectations.ending_environment_steps),
        ("training_updates", expectations.ending_training_updates),
        ("updates_performed", 1),
    ):
        _same(latest.get(name), expected, f"final eligible callback {name}")
    metrics = shared._mapping(latest.get("last_metrics"), "final QR-SAC metrics")
    for name in (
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
        shared._finite(metrics.get(name), f"final finite QR-SAC {name}")
    if resume.n_step_accumulator_state is None:
        raise shared.QRSACSmokeAuditError("final nstep state missing")
    _same(resume.n_step_accumulator_state.get("pending"), [], "final nstep flushed")
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events_path,
        steps=steps,
        source_counters=migrated["counters"],
        final_counters=final_payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    complete_bodies: list[tuple[TransitionRecord, ...]] = []
    retained_reports: dict[str, Any] = {}
    for role, root, payloads in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        durable_path = root / "transition-log-manifest.json"
        _pin(durable_path, shared.file_sha256(durable_path), pins)
        durable = _json(durable_path)
        shared._audit_empty_manifest(
            durable, role=role, expectations=expectations, final_chain=final_chain
        )
        hello = _hello(durable.get("hello"), role=role, expectations=expectations)
        metadata_sha = _retention_marker(payloads[0], hello)
        for payload in payloads[1:]:
            _same(_retention_marker(payload, hello), metadata_sha, "retention metadata unchanged")
        retained = verify_geometry_preview_learning_transition_audit(
            root,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        complete_bodies.append(retained.records)
        retained_reports[role] = retained.report
        _pin(root / LEARNING_AUDIT_METADATA_FILENAME, metadata_sha, pins)
        for entry in retained.report["generations"]:
            _pin(root / entry["filename"], entry["sha256"], pins)
    _same(
        [record.to_payload() for record in complete_bodies[0]],
        [record.to_payload() for record in complete_bodies[1]],
        "collector/learner full record bytes",
    )
    _watermarks_and_finish_events(
        complete_bodies[0], source=migrated, final=final_payload, events_path=events_path
    )
    replay = shared._mapping(final_payload.get("replay"), "final fresh replay")
    replay_audit = shared._audit_replay_rows(
        source_replay=source_replay,
        final_replay=replay,
        steps=steps,
        gamma=config.algorithm.gamma,
        replay_action_semantics="requested_command_v2",
    )
    replay_audit["fresh_origin"] = shared._audit_retained_replay(
        source_replay=source_replay,
        final_replay=replay,
        new_steps=25000,
    )
    raw_audit = _records(
        complete_bodies[0], steps, arm=arm, final_replay=replay, source_replay=source_replay
    )
    replay_audit["protected"] = independent._audit_independent_protected_replay(
        source_payload=migrated,
        final_payload=final_payload,
        steps=steps,
        episode_boundary_audit=boundaries,
    )
    gate_proof = _evaluation_gates(
        config_path=config_path,
        config=config,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=expectations,
        checkpoint_root=checkpoint_root,
        ready=ready,
        summary=summary,
        initial_payload=initial_payload,
        final_payload=final_payload,
        steps=steps,
        source_guard=source_guard,
        pins=pins,
        arm=arm,
    )
    # RNG inspection is read-only and validates both committed slots/provenance. Rejected
    # actions may burn samples; they must not be rolled back or made into transitions.
    stream = bundle.collector_action_rng
    store = CollectorRNGStateStore(
        collector_root / "collector-rng",
        bundle_sha256=expected_bundle_sha256,
        identity_sha256=expectations.identity_sha256,
        parent_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        rng_derivation_sha256=stream.derivation_sha256,
        rng_reference_state_sha256=stream.reference_cpu_state_sha256,
        rng_target_state_semantics=stream.target_state_semantics,
        migration_kind=GEOMETRY_PREVIEW_BRANCH_KIND,
        read_only=True,
    )
    restored = store.restore_into(_torch().Generator(device="cpu"))
    if restored is None or restored.sample_counter < 25000:
        raise shared.QRSACSmokeAuditError("collector RNG lacks durable25000 sampled actions")
    _same(
        restored.sample_counter,
        shared._mapping(collector.get("collector_policy"), "policy samples").get("sample_count"),
        "RNG committed sample count matches collector",
    )
    for path in store.root.iterdir():
        _pin(path, shared.file_sha256(path), pins)
    for path, sha in pins.items():
        _pin(path, sha, {})
    return {
        "schema_version": 1,
        "kind": GEOMETRY_PREVIEW_LEARNING_VALIDATION_AUDIT_KIND,
        "ok": True,
        "status": "passed",
        "production_mode": "GeometryPreviewLearningValidation",
        "nonpromotable": True,
        "continuation_authorized": False,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "geometry_preview_learning_validation": geometry_preview_learning_validation_declaration(
            arm
        ),
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "counters": {
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "ending_environment_steps": expectations.ending_environment_steps,
            "ending_training_updates": expectations.ending_training_updates,
            "environment_steps_added": 25000,
            "training_updates_added": 25000,
        },
        "identity": {
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": expectations.identity_sha256,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        },
        "event_and_transition_chain": event_audit,
        "collector": collector_audit,
        "episode_boundaries": boundaries,
        "retained_transition_audit": retained_reports,
        "authenticated_record_content": raw_audit,
        "replay": replay_audit,
        "learner": {
            "actor_attempt_audit": attempts,
            "actor_sha256": state_digest(final_learner["actor"]),
            "source_actor_sha256": state_digest(source_learner["actor"]),
            "critic_sha256": state_digest(final_learner["critic"]),
            "target_critic_sha256": state_digest(final_learner["target_critic"]),
            "actor_freeze_restarted": False,
            "original_guard_anchor": 1250445,
            "original_guard_unfreeze": 1255445,
            "fresh_replay_initial_update_catchup_permitted": True,
            "no_every_callback_one_update_claim": True,
            "initial_full_state_installed_exactly": True,
            "model_layout": model_layout(),
        },
        "gpu": gpu,
        "keep_awake": _runtime_safety(loaded_json["safety"]),
        "collector_rng": asdict(restored),
        "checkpoints": {
            "final_path": str(final_path),
            "final_sha256": pins[final_path],
            "strict_full_state_load": True,
            "evaluation_gates": gate_proof,
            "checkpoint_not_authorized_for_continuation_or_promotion": True,
        },
        "immutable_inputs": {
            str(path): {"sha256_before": sha, "sha256_after": sha, "unchanged": True}
            for path, sha in pins.items()
        },
    }
