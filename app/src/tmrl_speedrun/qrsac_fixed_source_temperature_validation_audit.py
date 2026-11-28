"""Read-only whole-window audit of the explicitly typed fixed-temperature pilot.

The automatic-temperature auditor and its pinned historical consumers are not
modified. Shared protocol, replay, source-archive and neutral helpers are reused
directly; no saved evidence or imported module globals are rewritten.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from tmrl_speedrun import grouped_rng_audit as grouped
from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_soft_return_pair_validation_audit as common
from tmrl_speedrun import rng_reservation_store as logical
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.async_durability import LearnerCheckpointWatermark
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, SessionHello, TransitionRecord
from tmrl_speedrun.bounded_transition_audit import (
    verify_fixed_source_temperature_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config, normalized_algorithm_config
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    _core_state_digest,
    load_distributed_evaluation_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.fixed_source_temperature_validation import (
    FIXED_SOURCE_TEMPERATURE_CASE,
    FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME,
    evaluation_gates,
    fixed_source_temperature_declaration,
    grouped_custody_max_bytes,
)
from tmrl_speedrun.qrsac_fixed_source_temperature_migration import (
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_LOG_ALPHA_SHA256,
    TARGET,
    validate_qrsac_fixed_source_temperature_bundle,
    validate_qrsac_fixed_source_temperature_initial_state,
)
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import FreshRaceIdentityGate
from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _record_path
from tmrl_speedrun.qrsac_soft_return_pair_migration import ZERO_CHAIN_SHA256, _preserve_global_rng
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tools.audit_qrsac_soft_return_pair_validation_watermark_v2 import _adam_steps_v2

AUDIT_KIND = "qrsac_fixed_source_temperature_whole_validation_audit_v1"
DECLARATION_KEY = "fixed_source_temperature_validation"
_same, _pin, _json = common._same, common._pin, common._json
_INITIAL_FIELDS = (
    "learner", "replay", "protected_success_replay", "n_step_accumulator",
    "counters", "achievements", "normalization", "environment_state",
)


def _fixed_temperature(learner: Mapping[str, Any], initial: Mapping[str, Any]) -> None:
    """Every gate/final binds the exact source tensor, not a rounded alpha scalar."""
    _same(learner.get("temperature_control"), {"mode": "fixed_source_v1"}, "fixed mode")
    tensor = learner["log_alpha"]
    torch = _torch()
    if (
        not torch.is_tensor(tensor) or tensor.dtype != torch.float32 or tensor.ndim != 0
        or not bool(torch.isfinite(tensor).item())
    ):
        raise shared.QRSACSmokeAuditError("fixed source log-alpha must be a finite float32 scalar")
    _same(state_digest(tensor), SOURCE_LOG_ALPHA_SHA256, "exact source log-alpha tensor SHA")
    _same(tensor, initial["log_alpha"], "temperature unchanged from immutable migration")
    _same(
        learner["alpha_optimizer"], initial["alpha_optimizer"],
        "entire fixed alpha Adam remains initial",
    )
    _adam_steps_v2(learner["alpha_optimizer"], 0, "fixed alpha_optimizer")


def _checkpoint(
    path: Path, digest: str, *, config: ProjectConfig, bundle: DistributedMigrationBundle,
    bundle_path: Path, bundle_sha: str, run_id: str, env: int, updates: int,
    kind: str, pins: dict[Path, str],
) -> dict[str, Any]:
    _pin(path, pins, digest)
    with _preserve_global_rng():
        if env:
            payload = load_distributed_evaluation_checkpoint(
                path, expected_checkpoint_sha256=digest, config=config, bundle=bundle,
                bundle_path=bundle_path, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=TARGET["identity_sha256"],
                run_id=run_id, lineage_id=TARGET["lineage_id"],
            ).payload
        else:
            payload = shared._mapping(
                _torch().load(path, map_location="cpu", weights_only=False), "fresh initial"
            )
            for key in _INITIAL_FIELDS:
                _same(payload[key], bundle.migrated_checkpoint[key], "exact fresh initial " + key)
        for key, value in {
            "schema_version": 2, "kind": kind,
            "training_source": "continued_pure_rl_policy", "effective_device": "cuda:0",
        }.items():
            _same(payload.get(key), value, "fixed checkpoint " + key)
        _same(payload["continuation_identity"], bundle.distributed_continuation_identity,
              "fixed checkpoint identity")
        _same(payload["counters"]["environment_steps"], env, "fixed checkpoint environment")
        _same(payload["counters"]["training_updates"], updates, "fixed checkpoint updates")
        learner = shared._mapping(payload["learner"], "fixed checkpoint learner")
        _same(learner["updates"], updates, "fixed learner updates")
        _same(normalized_algorithm_config(learner["config"]),
              normalized_algorithm_config(bundle.migrated_checkpoint["learner"]["config"]),
              "unchanged fixed learning algorithm")
        portable = copy.deepcopy(learner)
        portable["config"]["device"] = "cpu"
        model = SACLearner(
            106, replace(config.algorithm, device="cpu"), seed=config.experiment.seed,
            policy_guard=config.policy_guard, temperature_control=config.temperature_control,
        )
        model.load_state_dict(portable)  # Strict finite tensors, registered optimizers and RNG.
        _fixed_temperature(learner, bundle.migrated_checkpoint["learner"])
        runtime = shared._mapping(payload["distributed_runtime"], "fixed runtime")
        for key, value in {
            "schema_version": 2, "run_id": run_id, "lineage_id": TARGET["lineage_id"],
            "migration_bundle_sha256": bundle_sha,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256, "transition_id": env,
            "service_generation": 0, "resume_parent_checkpoint_sha256": None,
            "resume_parent_transition_id": None, "resume_parent_transition_sha256": None,
            "environment_temporal_state_restored": False,
        }.items():
            _same(runtime.get(key), value, "fresh fixed runtime " + key)
        if env == 0:
            _same(runtime["transition_sha256"], ZERO_CHAIN_SHA256, "initial ZERO chain")
            for key in ("actor_revision", "actor_source_transition_id",
                        "actor_source_training_updates"):
                _same(runtime[key], 0, "initial publication " + key)
            _same(runtime["resume_eligible"], False, "initial checkpoint not resume eligible")
            _same(payload["status"], {"stopped_reason": None, "interrupted": False},
                  "fresh initial status")
        for key in ("root_checkpoint_sha256", "parent_checkpoint_sha256"):
            _same(payload["lineage"][key], SOURCE_CHECKPOINT_SHA256, "fixed lineage " + key)
        _same(payload["lineage"]["parent_counters"], bundle.migrated_checkpoint["counters"],
              "ZERO parent counters")
        _same(payload["lineage"]["generation"], 1, "new first-service lineage")
        _same(payload["lineage"]["substrate_migration"]["kind"], bundle.kind,
              "fixed typed lineage migration")
        for key, derivation in (
            ("learner_gpu_rng_derivation", bundle.learner_gpu_rng),
            ("collector_action_rng_derivation", bundle.collector_action_rng),
        ):
            _same(runtime[key], derivation.to_state_dict(), "fresh RNG split " + key)
        generator = runtime["learner_gpu_generator_state"]
        torch = _torch()
        if (not torch.is_tensor(generator) or generator.dtype != torch.uint8
                or generator.ndim != 1 or generator.numel() == 0):
            raise shared.QRSACSmokeAuditError("backend-native learner RNG missing")
        _same(runtime["core_state_sha256"], _core_state_digest(
            learner, payload["replay"], generator, payload["protected_success_replay"],
            payload["n_step_accumulator"],
        ), "fixed full core digest")
        for key in ("normalization", "environment_state"):
            _same(payload[key], bundle.migrated_checkpoint[key], "fresh fixed " + key)
    _pin(path, pins)
    return payload


def _learning(
    initial: Mapping[str, Any], final: Mapping[str, Any], bundle: DistributedMigrationBundle,
    summary: Mapping[str, Any], *, expected_updates: int,
) -> dict[str, Any]:
    for key in _INITIAL_FIELDS:
        _same(initial[key], bundle.migrated_checkpoint[key], "fresh initial " + key)
    for key in ("anchor_start_updates", "unfreeze_update", "reference_actor", "config"):
        _same(final["learner"]["policy_guard"][key], initial["learner"]["policy_guard"][key],
              "unchanged freeze/reference " + key)
    _same(initial["learner"]["policy_guard"]["anchor_start_updates"], 0, "fresh freeze anchor")
    _same(initial["learner"]["policy_guard"]["unfreeze_update"], 5000, "actual actor freeze")
    diagnostics = PolicyGuardDiagnostics.from_state_dict(
        final["distributed_runtime"]["policy_guard_diagnostics"]
    )
    start = PolicyGuardDiagnostics.from_state_dict(
        initial["distributed_runtime"]["policy_guard_diagnostics"]
    )
    _same(start.to_state_dict(), PolicyGuardDiagnostics().to_state_dict(), "fresh diagnostics")
    metrics = shared._mapping(summary.get("learner"), "fixed final metrics")
    for key, value in diagnostics.to_snapshot_fields().items():
        _same(metrics.get(key), value, "fixed summary guard " + key)
    attempts = shared._actor_updates_in_window(
        starting_updates=0, ending_updates=expected_updates, freeze_boundary=5000, interval=4
    )
    guard = shared._audit_exploration_guard_counters(
        learner=metrics, source=start, scheduled_attempts=attempts,
        new_steps=expected_updates, maximum_step_kl=0.001,
    )
    accepted = diagnostics.actor_updates_applied
    if accepted <= 0:
        raise shared.QRSACSmokeAuditError("bounded pilot did not prove post-freeze actor learning")
    for key, count in (("actor_optimizer", accepted), ("critic_optimizer", expected_updates)):
        _same(final["learner"][key]["param_groups"], initial["learner"][key]["param_groups"],
              "unchanged optimizer settings " + key)
        _adam_steps_v2(final["learner"][key], count, key)
    _fixed_temperature(final["learner"], initial["learner"])
    _same(final["learner"]["updates"], expected_updates, "fixed actual updates")
    if state_digest(initial["distributed_runtime"]["learner_gpu_generator_state"]) == state_digest(
        final["distributed_runtime"]["learner_gpu_generator_state"]
    ):
        raise shared.QRSACSmokeAuditError("fixed learner GPU RNG never advanced")
    last = shared._mapping(summary.get("latest_step"), "last fixed learner step")
    _same(last.get("training_updates"), expected_updates, "last actual update")
    for key, value in shared._mapping(last.get("last_metrics"), "last fixed metrics").items():
        if type(value) in {int, float}:
            shared._finite(value, "fixed last metric " + key)
    return {
        "initial_full_learning_state_exact": True, "source_actor_alpha_only": True,
        "all_other_initial_learning_state_fresh": True, "actual_updates": expected_updates,
        "freeze_anchor": 0, "unfreeze_actual_update": 5000,
        "actor_optimizer_steps": accepted, "critic_optimizer_steps": expected_updates,
        "alpha_optimizer_steps": 0, "alpha_optimizer_entire_state_exact_initial": True,
        "log_alpha_exact_source_sha256": SOURCE_LOG_ALPHA_SHA256,
        "actor_step_kl_guard": guard, "backend_rng_split_pins_verified": True,
        "initial_gpu_backend_seed_instantiation_attested_by_pinned_producer": True,
    }


def _gates(
    *, config: ProjectConfig, bundle: DistributedMigrationBundle, bundle_path: Path,
    bundle_sha: str, learner_root: Path, ready: Mapping[str, Any], summary: Mapping[str, Any],
    records: Sequence[TransitionRecord], run_id: str, steps: int, pins: dict[Path, str],
) -> list[dict[str, Any]]:
    schedule = evaluation_gates(steps)
    declared = {
        "schema_version": 1, "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": 0, "start_training_updates": 0,
        "configured_relative_steps": [], "additional_relative_steps": list(schedule),
        "effective_relative_steps": list(schedule),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True, "resume_eligible": False, "training_config_changed": False,
    }
    for record in (ready, summary):
        _same(record.get("evaluation_gate_schedule"), declared, "prospective fixed gate schedule")
    rows = summary.get("evaluation_gates")
    if type(rows) is not list or len(rows) != len(schedule):
        raise shared.QRSACSmokeAuditError("all fixed-temperature full-state gates required")
    proof = []
    for env, row in zip(schedule, rows, strict=True):
        updates = env - 32
        filename = f"evaluation-gate-rel-{env:06d}-env-{env:012d}-upd-{updates:012d}.pt"
        _same(PurePosixPath(row["path"]).name, filename, "fixed gate filename")
        for key, value in {"relative_environment_steps": env, "environment_steps": env,
                           "training_updates": updates}.items():
            _same(row.get(key), value, "fixed gate " + key)
        path = learner_root / "checkpoints" / filename
        _same(path.stat().st_size, row["bytes"], "fixed gate bytes")
        payload = _checkpoint(
            path, row["sha256"], config=config, bundle=bundle, bundle_path=bundle_path,
            bundle_sha=bundle_sha, run_id=run_id, env=env, updates=updates,
            kind="distributed_evaluation_gate", pins=pins,
        )
        runtime = payload["distributed_runtime"]
        _same(runtime["transition_sha256"], records[env - 1].content_sha256, "fixed gate WAL")
        _same(runtime["resume_eligible"], False, "fixed gate not resume authority")
        diagnostics = PolicyGuardDiagnostics.from_state_dict(runtime["policy_guard_diagnostics"])
        if updates <= 5000:
            for field in ("actor", "log_alpha", "actor_optimizer", "alpha_optimizer"):
                _same(payload["learner"][field], bundle.migrated_checkpoint["learner"][field],
                      "actual actor freeze-through-update5000 " + field)
            _same(diagnostics.actor_updates_applied, 0, "no early accepted actor update")
            _same(diagnostics.actor_update_rollbacks, 0, "no early attempted actor update")
        _adam_steps_v2(payload["learner"]["actor_optimizer"], diagnostics.actor_updates_applied,
                       "gate actor_optimizer")
        _adam_steps_v2(payload["learner"]["critic_optimizer"], updates, "gate critic_optimizer")
        proof.append({
            "environment_steps": env, "actual_updates": updates, "sha256": row["sha256"],
            "actor_exact_initial": updates <= 5000, "alpha_exact_source": True,
            "alpha_optimizer_empty": True, "resume_eligible": False,
        })
    return proof


def _shutdown(
    root: Path, *, collector: Mapping[str, Any], summary: Mapping[str, Any],
    manifest: Mapping[str, Any], pins: dict[Path, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from tools.launch_soft_return_pair import verify_neutral_drain

    ack = _json(root / "pre-teardown-neutral-acknowledgment.json", pins)
    post = _json(root / "post-close-neutral-diagnostics.json", pins)
    proof = _json(root / "immediate-neutral-proof.json", pins)
    safety = _json(root / "windows-runtime-safety.json", pins)
    fresh = _json(root / "runtime-fresh-race-gate.json", pins)
    closed = verify_neutral_drain(summary, ack, post, plan=manifest)
    _same(collector["summary"]["environment_closed_monotonic_ns"], closed, "actual neutral close")
    _same(collector["immediate_neutral_proof"], proof, "same prompt neutral proof")
    for key, value in {
        "ok": True, "frames": 8, "environment_closed_monotonic_ns": closed,
        "diagnostics_sha256": pins[root / "post-close-neutral-diagnostics.json"],
        "max_abs_steer": 0.0, "max_gas": 0.0, "max_brake": 0.0,
    }.items():
        _same(proof.get(key), value, "fixed neutral proof " + key)
    for key, value in {
        "schema_version": 1, "kind": "tmrl_windows_runtime_safety", "status": "cleared",
        "error": None, "keep_awake_active": False, "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), value, "fixed keep-awake " + key)
    for key in ("owner_thread_id", "previous_execution_state", "pid"):
        shared._integer(safety.get(key), "fixed keep-awake " + key, minimum=1)
    _same(safety["pid"], manifest["children"]["collector"]["pid"], "owned fixed guard")
    for key, value in {
        "schema_version": 1, "kind": "tmrl_fixed_source_temperature_runtime_fresh_gate_v1",
        "ok": True, "before_any_policy_sample": True, "extra_reset_sent": False,
        "foreground_forced": False, "migration_bundle_sha256": manifest["bundle_sha256"],
        DECLARATION_KEY: manifest[DECLARATION_KEY],
    }.items():
        _same(fresh.get(key), value, "physical fixed start " + key)
    gate_payload = dict(fresh["gate"])
    gate_payload["controls"] = tuple(gate_payload["controls"])
    gate = FreshRaceIdentityGate(**gate_payload)
    gate.validate(prepared_at_ns=0, require_current=False)  # Historical, never focus authority.
    for key in ("process_id", "process_creation_filetime_100ns", "trackmania_hwnd"):
        _same(getattr(gate, key), fresh["expected_game_owner"][key], "exact game owner " + key)
    with (root / "collector-metrics/events.jsonl").open("rb") as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 65536))
        end = shared._mapping(json.loads(stream.read().splitlines()[-1]), "fixed run_end")
    _same(end.get("event"), "run_end", "last durable fixed event")
    for key, value in {
        "environment_closed_monotonic_ns": closed, "environment_closed_before_transport_stop": True,
        "transport_stopped": True, "transport_stop_timeout_s": 600.0,
    }.items():
        _same(end["metrics"].get(key), value, "fixed neutral-before-drain " + key)
    if not closed <= proof["published_monotonic_ns"] <= end["monotonic_ns"]:
        raise shared.QRSACSmokeAuditError("fixed prompt neutral proof preceded by persistence")
    return {
        "owned_ack_recomputed": True, "unfiltered_first_eight_postclose_verified": True,
        "keep_awake_request_accepted_and_cleared": True, "neutral_before_custody_drain": True,
        "fresh_physical_start_verified": True,
    }, fresh


def _custody(
    root: Path, *, bundle: DistributedMigrationBundle, bundle_sha: str,
    collector: Mapping[str, Any], summary: Mapping[str, Any],
    records: Sequence[TransitionRecord], declaration: Mapping[str, Any],
    fresh_gate: Mapping[str, Any], steps: int,
) -> dict[str, Any]:
    context = grouped._context(root, TARGET["identity_sha256"])
    for key, value in {
        "initial_sample_counter": 0, "initial_transition_id": 0,
        "initial_transition_sha256": ZERO_CHAIN_SHA256,
        "max_bytes": grouped_custody_max_bytes(steps),
    }.items():
        _same(context.header.get(key), value, "fresh fixed RNG " + key)
    _same(logical._state_sha(logical._decode_state(context.header["initial_state_b64"])),
          bundle.collector_action_rng.reference_cpu_state_sha256, "fresh fixed collector RNG")
    expected_provenance = {
        "bundle_sha256": bundle_sha, "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "torch_version": "2.9.1+cpu",
        "sampler": "portable_qrsac_joint_residual_v1_batch1_float32_cpu",
        "observation_dim": 106, "legacy_bootstrap_only": False, DECLARATION_KEY: dict(declaration),
    }
    _same(context.header["provenance"], expected_provenance, "exact fixed custody provenance")
    history = summary.get("actor_publication_history")
    if type(history) is not list or len(history) != 1 + (steps - 32) // 20:
        raise shared.QRSACSmokeAuditError("bounded fixed actor publication history required")
    actors: dict[int, dict[str, Any]] = {}
    previous: dict[str, Any] | None = None
    for raw in history:
        metadata = ActorSnapshotMetadata.from_payload(raw)
        actor = logical._actor(metadata.to_payload(), TARGET["identity_sha256"])
        logical._actor_order(previous, actor)
        _same(metadata.actor_revision, len(actors), "contiguous fixed actor revisions")
        _same(metadata.source_training_updates, metadata.actor_revision * 20,
              "periodic fixed publication")
        if metadata.source_transition_id > steps or metadata.source_training_updates > steps - 32:
            raise shared.QRSACSmokeAuditError("future fixed actor publication")
        if metadata.actor_revision == 0:
            _same(metadata.source_transition_id, 0, "fresh fixed actor0")
        actors[metadata.actor_revision], previous = actor, actor
    cursor, used = iter(records), set()

    def sample(value: dict[str, Any]) -> None:
        revision = value["applied_actor"]["actor_revision"]
        _same(value["applied_actor"], actors.get(revision), "sample fixed publication")
        _same(len(value["observation"]), 106, "fixed sample rich106")
        if value["sample_monotonic_ns"] < max(
            fresh_gate["observed_monotonic_ns"], fresh_gate["gate"]["observed_monotonic_ns"]
        ):
            raise shared.QRSACSmokeAuditError("fixed sample preceded physical fresh gate")
        used.add(revision)

    def link(_value: dict[str, Any], record: TransitionRecord) -> None:
        actual = next(cursor, None)
        if actual is None:
            raise shared.QRSACSmokeAuditError("extra fixed custody transition")
        _same(record.to_payload(), actual.to_payload(), "fixed custody/full WAL body")

    final = grouped._verify(context, sample, link)
    if next(cursor, None) is not None:
        raise shared.QRSACSmokeAuditError("fixed custody omitted authenticated transition")
    for key, value in {"link_count": steps, "transition_id": steps,
                       "transition_sha256": records[-1].content_sha256}.items():
        _same(final[key], value, "final fixed custody " + key)
    for key, value in final.items():
        if key not in {"generator_state", "final_path", "physical_final_path"}:
            _same(collector["reserved_rng_custody"].get(key), value, "published custody " + key)
    for key, value in {
        "healthy": True, "failure_type": None, "sample_count": final["sample_counter"],
        "rng_persistence_mode": "grouped_rng_v2", "rng_evidence_pending": 0,
        "rng_reservations_ready": 0,
    }.items():
        _same(collector["collector_policy"].get(key), value, "fixed sampled policy " + key)
    return {key: value for key, value in final.items()
            if key not in {"generator_state", "generator_state_b64"}} | {
        "all_raw_transitions_linked": True, "used_actor_revisions": sorted(used),
        "source_actual_rng_counter": 0, "fresh_actor0_publication_verified": True,
        "physical_game_action_execution_claimed": False,
    }


def _initial_watermark(
    ready: Mapping[str, Any], learner_root: Path, pins: dict[Path, str]
) -> tuple[Path, str]:
    raw = shared._mapping(ready.get("initial_checkpoint"), "fixed initial typed watermark")
    watermark = LearnerCheckpointWatermark.from_payload(raw)
    _same(raw, watermark.to_payload(), "unmodified initial typed watermark")
    for actual, expected, label in (
        (watermark.continuation_identity_sha256, TARGET["identity_sha256"], "identity"),
        (watermark.checkpoint_filename, "learner-000000000000-000000000000-initial.pt", "name"),
        (watermark.checkpointed_transition_sha256, ZERO_CHAIN_SHA256, "ZERO chain"),
        (watermark.checkpointed_transition_id, 0, "transition"),
        (watermark.environment_steps, 0, "environment"),
        (watermark.training_updates, 0, "updates"), (watermark.actor_revision, 0, "revision"),
    ):
        _same(actual, expected, "fixed initial watermark " + label)
    path = learner_root / "checkpoints" / watermark.checkpoint_filename
    _pin(path, pins, watermark.checkpoint_sha256)
    _same(path.stat().st_size, watermark.checkpoint_bytes, "fixed initial bytes")
    _pin(path, pins, watermark.checkpoint_sha256)
    return path, watermark.checkpoint_sha256


def audit_qrsac_fixed_source_temperature_validation(
    *, config_path: Path, bundle_path: Path, migration_report_path: Path,
    collector_root: Path, learner_root: Path, launch_manifest_path: Path,
    expected_config_sha256: str, expected_bundle_sha256: str,
    expected_migration_report_sha256: str, expected_launch_manifest_sha256: str,
    steps: int = 5200,
) -> dict[str, Any]:
    evaluation_gates(steps)
    pins: dict[Path, str] = {}
    _same(expected_config_sha256, TARGET["config_sha256"], "registered fixed config")
    _pin(config_path, pins, expected_config_sha256)
    _pin(bundle_path, pins, expected_bundle_sha256)
    config = load_config(config_path)
    declaration = fixed_source_temperature_declaration(config, steps=steps)
    with _preserve_global_rng():
        bundle = load_migration_bundle(
            bundle_path, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=TARGET["identity_sha256"],
        )
        validate_qrsac_fixed_source_temperature_bundle(bundle)
        target_proof = validate_qrsac_fixed_source_temperature_initial_state(bundle)
    publication = _json(migration_report_path, pins, expected_migration_report_sha256)
    _same(publication.get("kind"), "qrsac_fixed_source_temperature_migration_report_v1",
          "fixed migration report kind")
    for key, value in {
        "bundle_sha256": expected_bundle_sha256, "config_sha256": expected_config_sha256,
        "continuation_identity_sha256": TARGET["identity_sha256"],
        "lineage_id": TARGET["lineage_id"], "integrity": bundle.integrity,
        "branch": bundle.provenance["branch"],
    }.items():
        _same(publication["target"].get(key), value, "fixed published target " + key)
    _same(publication.get("target_proof"), target_proof, "published fresh fixed proof")
    manifest = _json(launch_manifest_path, pins, expected_launch_manifest_sha256)
    for key, value in {
        "schema_version": 1, "kind": "tmrl_fresh_fixed_source_temperature_launch_plan_v1",
        "case": FIXED_SOURCE_TEMPERATURE_CASE, "steps": steps,
        "lineage_id": TARGET["lineage_id"], "identity_sha256": TARGET["identity_sha256"],
        "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "bundle_sha256": expected_bundle_sha256, DECLARATION_KEY: declaration,
        "browser_opened": False, "resume": False, "promotion_authorized": False,
        "infinite_authorized": False,
        "status": "completed_pending_independent_fixed_source_temperature_audit",
        "error": None, "drivers_stopped": True, "helpers_stopped": True,
    }.items():
        _same(manifest.get(key), value, "terminal fixed launch " + key)
    run_id = manifest["run_id"]
    prefix = TARGET["experiment"] + "-"
    if type(run_id) is not str or not run_id.startswith(prefix) or len(run_id) <= len(prefix):
        raise shared.QRSACSmokeAuditError("fresh fixed run identity required")
    for label, path in (("collector_root", collector_root), ("learner_root", learner_root)):
        _same(_record_path(manifest[label]).resolve(), path.resolve(), "owned fixed " + label)
    # Same raw byte/archive format; the explicit new consumer dependencies are additional.
    source_archive = common._archive(manifest, launch_manifest_path, pins)
    for name in (
        "src/tmrl_speedrun/fixed_source_temperature_validation.py",
        "src/tmrl_speedrun/qrsac_fixed_source_temperature_migration.py",
        "src/tmrl_speedrun/qrsac_fixed_source_temperature_validation_audit.py",
        "tools/audit_qrsac_fixed_source_temperature_validation.py",
        "tools/audit_qrsac_soft_return_pair_validation_watermark_v2.py",
        "configs/" + TARGET["config_name"],
    ):
        if name not in manifest["runtime_source_sha256"]:
            raise shared.QRSACSmokeAuditError(
                "fixed audit dependency absent from raw archive: " + name
            )
    common._terminal_pins(manifest, collector_root=collector_root,
                          learner_root=learner_root, pins=pins)
    ready = _json(learner_root / "ready.json", pins)
    summary = _json(learner_root / "summary.json", pins)
    collector = _json(collector_root / "collector-summary.json", pins)
    for record in (ready, summary, collector):
        for key, value in {
            "schema_version": 1, "run_id": run_id, "lineage_id": TARGET["lineage_id"],
            "migration_bundle_sha256": expected_bundle_sha256,
            "resume_checkpoint_sha256": None, DECLARATION_KEY: declaration,
        }.items():
            _same(record.get(key), value, "fixed producer " + key)
    for record in (ready, collector):
        _same(record.get("parent_checkpoint_sha256"), SOURCE_CHECKPOINT_SHA256, "fixed parent")
    for actual, expected, label in (
        (ready.get("continuation_identity_sha256"), TARGET["identity_sha256"], "ready identity"),
        (ready.get("status"), "ready", "ready status"),
        (ready.get("next_transition_id"), 1, "fresh transition1"),
        (summary.get("status"), "clean_stop", "clean stop"),
        (summary.get("error"), None, "learner error"),
        (summary.get("service_generation"), 0, "service generation"),
    ):
        _same(actual, expected, "fixed " + label)
    initial_path, initial_sha = _initial_watermark(ready, learner_root, pins)
    checkpoint_args: dict[str, Any] = {
        "config": config, "bundle": bundle, "bundle_path": bundle_path,
        "bundle_sha": expected_bundle_sha256, "run_id": run_id, "pins": pins,
    }
    initial = _checkpoint(initial_path, initial_sha, env=0, updates=0,
                          kind="distributed_initial", **checkpoint_args)
    updates = steps - 32
    final_meta = common._final_checkpoint_metadata(manifest, summary)
    final_path = learner_root / "checkpoints" / f"learner-{steps:012d}-{updates:012d}-final.pt"
    _same(PurePosixPath(final_meta["path"]).name, final_path.name, "fixed final filename")
    final = _checkpoint(final_path, final_meta["sha256"], env=steps, updates=updates,
                        kind="distributed_final", **checkpoint_args)
    _same(final["status"], {"stopped_reason": "max_environment_steps", "interrupted": False},
          "fixed final clean status")
    _same(final["n_step_accumulator"]["pending"], [], "fixed final n-step flush")
    expectations = common.SoftReturnExpectations(
        run_id, TARGET["lineage_id"], TARGET["identity_sha256"], SOURCE_CHECKPOINT_SHA256,
        0, 0, ZERO_CHAIN_SHA256, steps,
    )
    events_path = collector_root / "collector-metrics/events.jsonl"
    _pin(events_path, pins)
    event_steps, event_audit = shared._read_event_evidence(
        events_path, expectations=expectations, replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True, require_rich_input=True,
    )
    final_chain = event_audit["last_transition_sha256"]
    retained = {}
    for role, root in (("collector", collector_root / "spool"),
                       ("learner", learner_root / "journal")):
        hello = SessionHello(
            cast(Literal["collector", "learner"], role), run_id, TARGET["lineage_id"],
            TARGET["identity_sha256"], SOURCE_CHECKPOINT_SHA256, 106, 3, REWARD_COMPONENTS, 1,
        )
        retained[role] = verify_fixed_source_temperature_transition_audit(
            root, steps=steps, expected_hello=hello,
            expected_metadata_sha256=_pin(root / FIXED_SOURCE_TEMPERATURE_METADATA_FILENAME, pins),
            expected_final_transition_sha256=final_chain, require_complete=True,
        )
    records = retained["collector"].records
    _same([row.to_payload() for row in records],
          [row.to_payload() for row in retained["learner"].records], "exact fixed WAL bodies")
    authenticated = common._authenticated_records(records, event_steps, final, run_id=run_id)
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events_path, steps=event_steps, source_counters=initial["counters"],
        final_counters=final["counters"], required_recovery_evidence_schema_version=2,
    )
    _same(boundaries["same_race_rebaselines"], [], "uninterrupted fixed validation")
    if not boundaries["eligible_finish_episode_ids"] or not any(
        row.terminal_reason == "finish" and row.transition_id < steps for row in records
    ):
        raise shared.QRSACSmokeAuditError(
            "fixed window did not prove finish and automatic recovery"
        )
    episode_times = {
        event["step"]: event["metrics"].get("finish_time_ms")
        for event in shared._EventFileSequence(events_path) if event.get("event") == "episode"
    }
    for terminal in records:
        if terminal.terminated or terminal.truncated:
            _same(episode_times[terminal.transition_id], terminal.episode_finish_time_ms,
                  "authenticated fixed current episode time")
    collector_proof = shared._audit_collector_summary(
        collector, expectations=expectations, final_chain=final_chain
    )
    for key, value in {
        "accepted_through": steps, "checkpointed_through": steps, "queue_depth": 0,
        "protocol_failures": 0, "retryable_disconnects": 0, "transitions_received": steps,
        "clean_stops": 1,
    }.items():
        _same(summary["transport"].get(key), value, "fixed drained transport " + key)
    neutral, fresh = _shutdown(collector_root, collector=collector, summary=summary,
                              manifest=manifest, pins=pins)
    replay = common._audit_replay(
        records, event_steps, initial=initial, final=final, horizon=1,
        gamma=config.algorithm.gamma,
        eligible_episode_ids=boundaries["eligible_finish_episode_ids"],
    )
    learning = _learning(initial, final, bundle, summary, expected_updates=updates)
    gates = _gates(config=config, bundle=bundle, bundle_path=bundle_path,
                   bundle_sha=expected_bundle_sha256, learner_root=learner_root,
                   ready=ready, summary=summary, records=records, run_id=run_id,
                   steps=steps, pins=pins)
    custody = _custody(collector_root / "collector-rng-grouped-v2", bundle=bundle,
                       bundle_sha=expected_bundle_sha256, collector=collector, summary=summary,
                       records=records, declaration=declaration, fresh_gate=fresh, steps=steps)
    gpu = common._gpu(ready, summary)
    for path in list(pins):
        _pin(path, pins)
    return {
        "schema_version": 1, "kind": AUDIT_KIND, "ok": True, "passed": True,
        "case": FIXED_SOURCE_TEMPERATURE_CASE, "steps": steps, "actual_updates": updates,
        "run_id": run_id, "diagnostic_only": True, "performance_improvement_claimed": False,
        "promotion_authorized": False, "automatic_resume_authorized": False,
        "infinite_training_authorized": False, "goal_achieved": False,
        "final_checkpoint_sha256": pins[final_path], "source_runtime_archive": source_archive,
        "authenticated_record_content": authenticated, "events": event_audit,
        "retained_wals": {role: value.report for role, value in retained.items()},
        "episode_boundaries": boundaries, "collector": collector_proof, "replay": replay,
        "learning": learning, "gates": gates, "custody": custody, "neutral_shutdown": neutral,
        "gpu": gpu, "immutable_input_sha256": {str(path): digest for path, digest in pins.items()},
        "automatic_temperature_historical_consumer_modified": False,
        "fixed_temperature_as_cause_of_performance_proven": False,
        "fixed_temperature_checkpoint_scope": "initial_all_declared_evaluation_gates_and_final",
        "retained_periodic_checkpoints_individually_loaded": False,
    }
