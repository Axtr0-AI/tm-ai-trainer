"""Strict, read-only audit of a fresh 112-feature, 5000-transition geometry arm.

This is a new contract, not an override of historical smoke/continuation admission.
Full retained protocol records are verified in both durable logs. Their source session
and canonical hashes are checked; network HMACs and raw telemetry are not re-decoded.
A passed smoke is diagnostic only and cannot authorize a checkpoint or another run.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.bounded_transition_audit import (
    AUDIT_METADATA_FILENAME,
    BoundedTransitionAuditPolicy,
    verify_bounded_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_collector import CollectorRNGStateStore
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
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
from tmrl_speedrun.reward import REWARD_COMPONENTS

GEOMETRY_PREVIEW_SMOKE_AUDIT_KIND = "qrsac_geometry_preview_smoke_audit_v1"
PAIR_REPORT_SHA256 = "18c068885da1b47d5baca45155db1f455304bc30fc2be4f7102dcfd7d31e6455"
PUBLISHED_BUNDLES = {
    "zero_control": "f95d77da6e872180f8a010e9aeecf17660783dce97cf33b7ec050bae5d31cc30",
    "geometry_treatment": "817e59aee3d1bd116639305255d5c2e990195318e9872dfcdbc5d1a61b4a4d7c",
}
# Every executing producer/consumer dependency is authorized by the external binding
# hash, not by a self-reported code_sync row. Extra rows must still verify physically.
REQUIRED_RUNTIME_SOURCES = frozenset(
    {
        "src/tmrl_speedrun/async_ipc.py",
        "src/tmrl_speedrun/async_durability.py",
        "src/tmrl_speedrun/bounded_transition_audit.py",
        "src/tmrl_speedrun/control/windows.py",
        "src/tmrl_speedrun/windows_session_safety.py",
        "src/tmrl_speedrun/algorithms/sac.py",
        "src/tmrl_speedrun/protocol.py",
        "src/tmrl_speedrun/types.py",
        "src/tmrl_speedrun/reward.py",
        "src/tmrl_speedrun/config.py",
        "src/tmrl_speedrun/environment.py",
        "src/tmrl_speedrun/bridge/pump.py",
        "src/tmrl_speedrun/progress.py",
        "src/tmrl_speedrun/observation.py",
        "src/tmrl_speedrun/observation_factory.py",
        "src/tmrl_speedrun/geometry_preview_observation.py",
        "src/tmrl_speedrun/replay.py",
        "src/tmrl_speedrun/nstep.py",
        "src/tmrl_speedrun/distributed_collector.py",
        "src/tmrl_speedrun/distributed_learner.py",
        "src/tmrl_speedrun/distributed_migration.py",
        "src/tmrl_speedrun/geometry_preview.py",
        "src/tmrl_speedrun/geometry_preview_models.py",
        "src/tmrl_speedrun/geometry_preview_learner_runtime.py",
        "src/tmrl_speedrun/qrsac_geometry_preview_migration.py",
        "src/tmrl_speedrun/qrsac_geometry_preview_smoke_audit.py",
        "src/tmrl_speedrun/qrsac_smoke_audit.py",
        "src/tmrl_speedrun/qrsac_independent_pedals_smoke_audit.py",
        "tools/run_windows_distributed_collector.py",
        "tools/run_wsl_distributed_learner.py",
        "tools/audit_qrsac_geometry_preview_live_smoke.py",
    }
)


def geometry_preview_smoke_declaration(arm: str) -> dict[str, Any]:
    if arm not in PUBLISHED_BUNDLES:
        raise shared.QRSACSmokeAuditError("unknown geometry-preview arm")
    return {
        "schema_version": 1,
        "kind": "qrsac_geometry_preview_live_smoke_v1",
        "mode": "GeometryPreviewSmoke",
        "new_transitions": 5000,
        "geometry_preview_arm": arm,
        "observation_dim": 112,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "starting_source_kind": "immutable_geometry_preview_migration",
        "actor_freeze_restart": False,
        "promotion_authorized": False,
        "infinite_authorized": False,
    }


def _json(path: Path) -> dict[str, Any]:
    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        output: dict[str, Any] = {}
        for name, value in rows:
            if name in output:
                raise shared.QRSACSmokeAuditError("duplicate JSON key in geometry evidence")
            output[name] = value
        return output

    try:
        return shared._mapping(
            json.loads(
                path.read_bytes(),
                object_pairs_hook=pairs,
                parse_constant=shared._reject_json_constant,
            ),
            str(path),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise shared.QRSACSmokeAuditError(f"invalid geometry evidence {path}: {exc}") from exc


def _same(actual: Any, expected: Any, label: str) -> None:
    # Unlike Python equality, this distinguishes true from 1 and preserves float types.
    if isinstance(actual, set) and isinstance(expected, set):
        shared._same(actual, expected, label)
        return
    shared._same(canonical_json_bytes(actual), canonical_json_bytes(expected), label)


def _path(raw: Any) -> Path:
    if not isinstance(raw, str) or not raw:
        raise shared.QRSACSmokeAuditError("geometry evidence path is missing")
    normalized = raw.replace("\\", "/")
    if os.name != "nt" and len(normalized) >= 3 and normalized[1:3] == ":/":
        if normalized[0].lower() != "c":
            raise shared.QRSACSmokeAuditError(
                "geometry NTFS evidence must use the verified C: mount"
            )
        return Path("/mnt/c", normalized[3:]).resolve()
    return shared._resolve_report_evidence_path(raw).expanduser().resolve()


def _canonical_project_root() -> Path:
    # Windows and /mnt/c name the same published NTFS artifacts. Runtime sources
    # and the execution config may be separate exact-hash-pinned WSL sync copies.
    return Path(
        "C:/Projects/Trackmania-RL" if os.name == "nt" else "/mnt/c/Projects/Trackmania-RL"
    ).resolve()


def _pin(path: Path, sha: Any, pins: dict[Path, str]) -> None:
    sha = shared._sha256_text(sha, f"geometry input {path}")
    if path.is_symlink() or not path.is_file():
        raise shared.QRSACSmokeAuditError(f"geometry input is missing/aliased: {path}")
    shared._same(shared.file_sha256(path), sha, f"geometry physical input {path}")
    if path in pins and pins[path] != sha:
        raise shared.QRSACSmokeAuditError("contradictory geometry input pins")
    pins[path] = sha


def _expectations(
    expectations: shared.SmokeExpectations,
    config: ProjectConfig,
    config_sha: str,
) -> tuple[str, dict[str, str]]:
    selector = config.observation.geometry_preview
    if selector not in TARGETS:
        raise shared.QRSACSmokeAuditError("geometry smoke needs an authenticated enabled selector")
    target = TARGETS[selector]
    expected: Any
    for value, expected, label in (
        (type(expectations), shared.SmokeExpectations, "exact smoke expectations type"),
        (expectations.new_steps, 5000, "5000-row budget"),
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
    expectations: shared.SmokeExpectations,
    arm: str,
    pins: dict[Path, str],
) -> None:
    _same(binding.get("schema_version"), 1, "binding schema")
    _same(binding.get("kind"), "tmrl_qrsac_nstep5_production_binding", "binding kind")
    root = _canonical_project_root()
    runtime_root = Path(__file__).resolve().parents[2]
    expected_name = f"production-binding-{arm.replace('_', '-')}-v1.json"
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
    _same(audit.get("output_kind"), GEOMETRY_PREVIEW_SMOKE_AUDIT_KIND, "binding audit kind")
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
        ("module", "src/tmrl_speedrun/qrsac_geometry_preview_smoke_audit.py"),
        ("tool", "tools/audit_qrsac_geometry_preview_live_smoke.py"),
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
    expectations: shared.SmokeExpectations,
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
    }
    if forbidden & set(manifest):
        raise shared.QRSACSmokeAuditError("geometry smoke cannot reuse historical authorization")
    for key, expected in {
        "schema_version": 1,
        "status": "clean_stop_pending_geometry_preview_audit",
        "profile": "qrsac_nstep5_geometrypreviewsmoke",
        "algorithm": "qrsac",
        "n_step": 5,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "promotable": False,
        "resume_eligible": False,
        "continuation_authorized": False,
        "unbounded": False,
        "collection_mode": "bounded",
        "steps": 5000,
        "actual_run_steps": 5000,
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
        "geometry_preview_smoke": geometry_preview_smoke_declaration(arm),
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
        expected_root / f"windows-collector-geometry-preview-{stem}-v1-{tag}",
        "isolated geometry collector ownership",
    )
    shared._same(
        _path(roots.get("service_windows")),
        expected_root / f"service-geometry-preview-{stem}-v1-{tag}",
        "service ownership",
    )
    shared._same(
        learner_root,
        Path(f"/home/user/tmrl-runs/qrsac-geometry-preview-{stem}-v1-{tag}"),
        "isolated geometry learner ownership",
    )


def _hello(raw: Any, *, role: str, expectations: shared.SmokeExpectations) -> SessionHello:
    hello = SessionHello.from_payload(shared._mapping(raw, "retention original hello"))
    for value, expected, label in (
        (hello.role, role, "role"),
        (hello.run_id, expectations.run_id, "run"),
        (hello.lineage_id, expectations.lineage_id, "lineage"),
        (hello.continuation_identity_sha256, expectations.identity_sha256, "identity"),
        (hello.parent_checkpoint_sha256, SOURCE_CHECKPOINT_SHA256, "parent397b"),
        (hello.observation_dim, 112, "observation112"),
        (hello.action_dim, 3, "action3"),
        (hello.next_transition_id, SOURCE_ENVIRONMENT_STEPS + 1, "initial nextid"),
        (tuple(hello.reward_components), REWARD_COMPONENTS, "reward components"),
    ):
        shared._same(value, expected, f"retention hello {label}")
    return hello


def _retention_marker(payload: Mapping[str, Any], hello: SessionHello) -> str:
    _same(
        payload.get("bounded_transition_audit"),
        BoundedTransitionAuditPolicy().declaration(hello),
        "mandatory identical bounded transition declaration",
    )
    metadata = shared._mapping(payload.get("bounded_transition_audit_metadata"), "retention pin")
    _same(set(metadata), {"filename", "role", "sha256"}, "retention metadata keys")
    _same(metadata["filename"], AUDIT_METADATA_FILENAME, "retention metadata filename")
    _same(metadata["role"], hello.role, "retention metadata role")
    return shared._sha256_text(metadata["sha256"], "retention metadata SHA")


def _records(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    *,
    arm: str,
    final_replay: Mapping[str, Any],
    source_replay: Mapping[str, Any],
) -> dict[str, Any]:
    if len(records) != 5000 or len(steps) != 5000:
        raise shared.QRSACSmokeAuditError("geometry full bodies/events must both contain5000")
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
            "end-to-end smoke requires a successful current-time finish"
        )
    data = shared._mapping(final_replay.get("data"), "final112 replay arrays")
    indices = shared._new_replay_indices(source_replay, 5000)
    horizons = list(shared._expected_n_step_rows(steps, gamma=1.0, n_step=5))
    for offset, (index, expected_horizon) in enumerate(zip(indices, horizons, strict=True)):
        end = offset + expected_horizon[3] - 1
        for name, observation in (
            ("observations", records[offset].observation),
            ("next_observations", records[end].next_observation),
        ):
            array = np.asarray(data[name])
            if array.dtype != np.float32 or array.shape != (5000, 112):
                raise shared.QRSACSmokeAuditError("final112 replay dtype/occupied shape mismatch")
            if not np.array_equal(array[index], np.asarray(observation, dtype=np.float32)):
                raise shared.QRSACSmokeAuditError(
                    "n-step observations differ from retained full bodies"
                )
    return {
        "full_records": 5000,
        "required_schema_version": 2,
        "observation_dim": 112,
        "tail_observations_nonzero": nonzero,
        "authoritative_current_episode_finish_times_ms": finish_times,
        "run_best_not_used_as_terminal_time": True,
        "nstep_observations_bound_to_retained_bodies": True,
        "raw_geometry_independently_recomputed": False,
    }


def _watermarks_and_finish_events(
    records: Sequence[TransitionRecord],
    *,
    source: Mapping[str, Any],
    final: Mapping[str, Any],
    events_path: Path,
) -> None:
    """Inherited counters are not new finishes; terminal times are current episode evidence."""
    first, last = records[0], records[-1]
    for name, increment in (
        ("environment_steps", 1),
        ("episodes_started", 1),
        ("automatic_resets", 1),
        ("episodes_completed", int(first.terminated or first.truncated)),
        ("finishes", int(first.episode_finish_time_ms is not None)),
    ):
        _same(
            getattr(first.collector, name),
            source["counters"][name] + increment,
            f"first authenticated watermark inherited {name}",
        )
        _same(
            getattr(last.collector, name),
            final["counters"][name],
            f"final authenticated watermark {name}",
        )
    source_best = source["achievements"]["best_finish_time_ms"]
    if first.episode_finish_time_ms is not None:
        source_best = (
            first.episode_finish_time_ms
            if source_best is None
            else min(source_best, first.episode_finish_time_ms)
        )
    _same(first.collector.best_finish_time_ms, source_best, "first inherited run-best progression")
    _same(
        last.collector.best_finish_time_ms,
        final["achievements"]["best_finish_time_ms"],
        "last authenticated run-best",
    )
    episode_events: dict[int, Mapping[str, Any]] = {}
    for raw in events_path.read_bytes().splitlines():
        event = shared._mapping(
            json.loads(raw, parse_constant=shared._reject_json_constant), "finish-time event"
        )
        if event.get("event") == "episode":
            step = shared._integer(event.get("step"), "finish-time event id", minimum=1)
            if step in episode_events:
                raise shared.QRSACSmokeAuditError("duplicate authoritative episode event")
            episode_events[step] = shared._mapping(event.get("metrics"), "episode current time")
    finish_recovered = False
    for record in records:
        if record.terminated or record.truncated:
            metrics = episode_events.get(record.transition_id)
            if metrics is None:
                raise shared.QRSACSmokeAuditError("terminal body lacks its current episode event")
            _same(
                metrics.get("finish_time_ms"),
                record.episode_finish_time_ms,
                "authenticated terminal current time equals its episode event, not run-best",
            )
            finish_recovered |= record.episode_finish_time_ms is not None and record is not last
    if not finish_recovered:
        raise shared.QRSACSmokeAuditError(
            "smoke did not prove a finish followed by automatic recovery"
        )


def _runtime_safety(payload: Mapping[str, Any]) -> dict[str, Any]:
    for name, expected in (
        ("schema_version", 1),
        ("kind", "tmrl_windows_runtime_safety"),
        ("status", "cleared"),
        ("error", None),
        ("keep_awake_active", False),
        ("requested_flags", 0x80000003),
        ("clear_flags", 0x80000000),
    ):
        _same(payload.get(name), expected, f"keep-awake {name}")
    shared._integer(payload.get("owner_thread_id"), "keep-awake owner thread", minimum=1)
    shared._integer(
        payload.get("previous_execution_state"), "successful keep-awake call", minimum=1
    )
    preflight = shared._mapping(payload.get("unattended_preflight"), "session preflight")
    _same(preflight.get("ok"), True, "session blockers preflight")
    _same(preflight.get("blockers"), [], "session blockers")
    return {
        "activated_successfully": True,
        "cleared": True,
        "same_thread_clear_enforced_by_pinned_runtime": True,
    }


def _load_initial_checkpoint(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Trusted full pickle only after external terminal→ready→owned checkpoint pinning.

    Full checkpoints contain NumPy RNG/replay state, so the historical strict full
    loader's weights_only=False boundary is required. This helper does not admit
    unpinned paths and rechecks physical bytes after loading.
    """
    pins: dict[Path, str] = {}
    _pin(path, expected_sha256, pins)
    payload = shared._mapping(
        _torch().load(path, map_location="cpu", weights_only=False), "initial full payload"
    )
    _pin(path, expected_sha256, {})
    return payload


def audit_qrsac_geometry_preview_smoke(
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
    expectations: shared.SmokeExpectations,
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
            "end-to-end smoke did not prove automatic finish recovery"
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
    collector_audit = shared._audit_collector_summary(
        collector,
        expectations=expectations,
        final_chain=final_chain,
    )
    _same(collector.get("resume_checkpoint_sha256"), None, "no inherited smoke collector")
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
        ("transitions_received", 5000),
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
    _same(scheduled, 1250, "original completed freeze1250 scheduled actor attempts")
    attempts = shared._audit_exploration_guard_counters(
        learner=learner,
        source=source_diag,
        scheduled_attempts=scheduled,
        new_steps=5000,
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
        retained = verify_bounded_transition_audit(
            root,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        complete_bodies.append(retained.records)
        retained_reports[role] = retained.report
        _pin(root / AUDIT_METADATA_FILENAME, metadata_sha, pins)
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
        new_steps=5000,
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
    if restored is None or restored.sample_counter < 5000:
        raise shared.QRSACSmokeAuditError("collector RNG lacks durable5000 sampled actions")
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
        "kind": GEOMETRY_PREVIEW_SMOKE_AUDIT_KIND,
        "ok": True,
        "status": "passed",
        "production_mode": "GeometryPreviewSmoke",
        "nonpromotable": True,
        "continuation_authorized": False,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "geometry_preview_smoke": geometry_preview_smoke_declaration(arm),
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        "counters": {
            "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
            "starting_training_updates": SOURCE_TRAINING_UPDATES,
            "ending_environment_steps": expectations.ending_environment_steps,
            "ending_training_updates": expectations.ending_training_updates,
            "environment_steps_added": 5000,
            "training_updates_added": 5000,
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
            "smoke_checkpoint_not_authorized_for_paired25k": True,
        },
        "immutable_inputs": {
            str(path): {"sha256_before": sha, "sha256_after": sha, "unchanged": True}
            for path, sha in pins.items()
        },
    }
