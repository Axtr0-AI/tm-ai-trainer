"""Fail-closed audit adapter for the explicit independent-pedals own-gameplay branch.

Historical three/four-mode smoke contracts remain unchanged. The initial window is
critic calibration only; a passed smoke never promotes a policy or starts training.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.protocol import ProtocolError, validate_frame
from tmrl_speedrun.qrsac_independent_pedals_migration import (
    INDEPENDENT_PEDALS_BRANCH_KIND,
    INITIAL_ALPHA,
    INITIAL_JOINT_PROBABILITY,
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_ACTOR_LR,
    TARGET_CONFIG_SHA256,
    TARGET_GUARD,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
    TARGET_MAX_ACTOR_STEP_KL,
    validate_qrsac_independent_pedals_bundle,
)
from tmrl_speedrun.types import RacePhase, TelemetryFrame

INDEPENDENT_PEDALS_SMOKE_AUDIT_KIND = "qrsac_independent_pedals_production_live_smoke_audit"


def _audit_independent_algorithm(config: ProjectConfig) -> dict[str, Any]:
    for name, value in (
        ("controller_pedal_semantics", "independent_pedals_v2"),
        ("mutually_exclusive_pedals", False),
        ("pedal_mode", "binary"),
        ("frequency_hz", 20.0),
        ("pedal_rate_limit_per_s", 20.0),
    ):
        shared._same(getattr(config.action, name), value, f"independent-pedals action {name}")
    shared._same(config.replay.action_semantics, "requested_command_v2", "independent replay")
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("independent-pedals policy guard is missing")
    shared._same(asdict(config.policy_guard), TARGET_GUARD, "independent-pedals policy guard")
    expected = {
        "pedal_modes": 4,
        "hybrid_mode_distribution": "joint_residual_v1",
        "actor_lr": TARGET_ACTOR_LR,
        "max_actor_step_kl": TARGET_MAX_ACTOR_STEP_KL,
        "actor_log_probability_semantics": "stable_pretanh_v2",
    }
    for name, expected_value in expected.items():
        shared._same(
            getattr(config.algorithm, name), expected_value, f"independent algorithm {name}"
        )
    return expected


def _audit_independent_report(
    report: Mapping[str, Any],
    *,
    bundle: DistributedMigrationBundle,
    config_sha256: str,
    bundle_sha256: str,
    expectations: shared.SmokeExpectations,
) -> None:
    """Check the deep transform proof, never claim all critic/optimizer tensors exact."""
    validate_qrsac_independent_pedals_bundle(bundle)
    if set(report) & {
        "actor_preserved_exactly",
        "critics_and_targets_preserved_exactly",
        "critic_optimizer_preserved_exactly",
    }:
        raise shared.QRSACSmokeAuditError("independent report contains misleading legacy claims")
    for name, value in (
        ("schema_version", 1),
        ("kind", INDEPENDENT_PEDALS_BRANCH_KIND),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("source_checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
        ("target_config_sha256", config_sha256),
        ("target_continuation_identity_sha256", expectations.identity_sha256.lower()),
        ("target_lineage_id", expectations.lineage_id),
        ("bundle_sha256", bundle_sha256),
        ("initial_alpha", INITIAL_ALPHA),
        ("actor_old_tensors_preserved_exactly", True),
        ("actor_joint_initial_probability", INITIAL_JOINT_PROBABILITY),
        ("deterministic_actor_actions_preserved", True),
        ("critics_old_action_values_preserved", True),
        ("critics_joint_prior", "coast_column_copy_unknown_prior"),
        ("critic_optimizer_reset_parameter_names", ["q1.0.weight", "q2.0.weight"]),
        ("critic_optimizer_other_state_preserved_exactly", True),
        ("main_and_protected_replay_preserved_exactly", True),
        ("branch", bundle.provenance["branch"]),
        ("integrity", bundle.integrity),
        ("source_unchanged", True),
        ("live_launch_performed", False),
    ):
        if isinstance(value, bool):
            shared._boolean(report.get(name), f"independent migration report {name}")
        shared._same(report.get(name), value, f"independent-pedals migration report {name}")
    replay = shared._mapping(bundle.migrated_checkpoint.get("replay"), "independent initial replay")
    shared._same(replay.get("size"), 10000, "independent retained replay size")
    shared._same(replay.get("position"), 10000, "independent retained replay position")
    branch = shared._mapping(bundle.provenance["branch"], "independent transform proof")
    actor = shared._mapping(branch.get("actor_migration"), "independent actor proof")
    shared._same(actor.get("base_tensors"), "exact_source", "old actor tensor preservation")
    shared._same(actor.get("joint_probability"), INITIAL_JOINT_PROBABILITY, "initial joint mass")
    shared._same(
        actor.get("old_conditional_distribution_preserved"), True, "old conditional policy"
    )
    critic = shared._mapping(branch.get("critic_migration"), "independent critic proof")
    for name, value in (
        ("expanded_keys", ["q1.0.weight", "q2.0.weight"]),
        ("source_shape", [64, 110]),
        ("target_shape", [64, 111]),
        ("original_columns_preserved", True),
        ("joint_column_from", 107),
        ("joint_prior", "unknown_coast_like_not_learned_competence"),
        ("cold_adam_parameter_ids", [0, 6]),
        ("other_adam_state_preserved", True),
    ):
        shared._same(critic.get(name), value, f"independent critic transform {name}")


def _audit_independent_pedal_evidence(steps: Sequence[shared.StepEvidence]) -> dict[str, Any]:
    """Prove actual rich telemetry saw joint pedals, not just requested command bits."""
    if not steps:
        raise shared.QRSACSmokeAuditError("independent-pedals smoke has no control evidence")
    requested_joint = executed_joint = observed_joint = correlated_joint = 0
    unconfirmed_joint_ids: list[int] = []
    observed_without_command = 0
    bursts: list[int] = []
    burst = 0
    for step in steps:
        if step.requested_action is None or step.rich_input is None:
            raise shared.QRSACSmokeAuditError("independent-pedals rich/requested input is missing")
        for action, context in (
            (step.requested_action, "requested"),
            (step.executed_action, "executed"),
        ):
            if (
                not -1 <= action[0] <= 1
                or action[1] not in {0.0, 1.0}
                or action[2] not in {0.0, 1.0}
            ):
                raise shared.QRSACSmokeAuditError(
                    f"independent {context} action is not finite binary"
                )
        gas, brake = step.rich_input[1:]
        if not (0 <= gas <= 1 and 0 <= brake <= 1):
            raise shared.QRSACSmokeAuditError("independent game-observed pedals are outside [0,1]")
        requested = step.requested_action[1:] == (1.0, 1.0)
        executed = step.executed_action[1:] == (1.0, 1.0)
        observed = gas >= 0.95 and brake >= 0.95
        if step.requested_action[1:] != step.executed_action[1:]:
            raise shared.QRSACSmokeAuditError(
                "independent binary command was collapsed before actuation"
            )
        requested_joint += int(requested)
        executed_joint += int(executed)
        observed_joint += int(observed)
        correlated_joint += int(requested and executed and observed)
        if requested and executed and not observed:
            unconfirmed_joint_ids.append(step.transition_id)
        observed_without_command += int(observed and not (requested and executed))
        if requested:
            burst += 1
        elif burst:
            bursts.append(burst)
            burst = 0
        if (step.terminated or step.truncated) and burst:
            bursts.append(burst)
            burst = 0
    if burst:
        bursts.append(burst)
    if not requested_joint or not executed_joint or not correlated_joint:
        raise shared.QRSACSmokeAuditError(
            "no authenticated-window joint command reached game telemetry"
        )
    return {
        "requested_joint_rows": requested_joint,
        "executed_joint_rows": executed_joint,
        "game_observed_joint_rows": observed_joint,
        "same_step_requested_executed_and_observed_joint_rows": correlated_joint,
        "joint_command_rows_without_same_step_rich_confirmation": len(unconfirmed_joint_ids),
        "unconfirmed_same_step_joint_transition_ids": unconfirmed_joint_ids,
        "game_observed_joint_without_same_step_joint_command_rows": observed_without_command,
        "every_joint_command_instantaneously_verified": not unconfirmed_joint_ids,
        "requested_joint_fraction": requested_joint / len(steps),
        "joint_burst_rows": bursts,
        "maximum_joint_burst_nominal_s": max(bursts) / 20.0,
        "independent_pedals_reached_game": True,
        "learned_drift_competence_claimed": False,
    }


def _audit_independent_learning_state(
    *,
    final_learner: Mapping[str, Any],
    source_learner: Mapping[str, Any],
    migrated_learner: Mapping[str, Any],
    scheduled_attempts: int,
    resumed: bool,
) -> dict[str, Any]:
    reference = shared._mapping(
        shared._mapping(final_learner.get("policy_guard"), "independent final guard").get(
            "reference_actor"
        ),
        "independent fixed reference actor",
    )
    shared._same(
        state_digest(reference),
        state_digest(migrated_learner.get("actor")),
        "independent immutable initial reference actor",
    )
    if not resumed:
        shared._same(scheduled_attempts, 0, "initial 5000 actor attempts")
    if not scheduled_attempts:
        for name in ("actor", "actor_optimizer", "log_alpha", "alpha_optimizer"):
            shared._same(
                state_digest(final_learner.get(name)),
                state_digest(source_learner.get(name)),
                f"independent frozen {name}",
            )
    if state_digest(final_learner.get("critic_optimizer")) == state_digest(
        source_learner.get("critic_optimizer")
    ):
        raise shared.QRSACSmokeAuditError("independent critic optimizer did not learn")
    shared._tensor_tree_audit(
        final_learner.get("critic_optimizer"), "independent final critic Adam"
    )
    return {
        "initial_5000_freeze_verified": not resumed,
        "actor_and_alpha_frozen": scheduled_attempts == 0,
        "fixed_reference_actor_unchanged": True,
        "critic_optimizer_changed": True,
        "policy_speed_improvement_claimed": False,
    }


def _audit_independent_rich_input_replay(
    *,
    source_replay: Mapping[str, Any],
    final_replay: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    gamma: float,
) -> dict[str, Any]:
    """Bind rich-input claims to strict-checkpoint rows without crossing n-step/race tails."""
    data = shared._mapping(final_replay.get("data"), "independent final replay arrays")
    observations = np.asarray(data.get("observations"))
    next_observations = np.asarray(data.get("next_observations"))
    if (
        observations.ndim != 2
        or next_observations.shape != observations.shape
        or observations.shape[1] != 106
    ):
        raise shared.QRSACSmokeAuditError("independent replay observation schema changed")
    indices = shared._new_replay_indices(source_replay, len(steps))
    expected_rows = list(shared._expected_n_step_rows(steps, gamma=gamma, n_step=5))
    compared: set[int] = set()

    def check(actual: Any, expected: Any, context: str) -> None:
        values = np.asarray(actual, dtype=np.float64)
        if (
            values.shape != (3,)
            or not np.isfinite(values).all()
            or not np.allclose(values, expected, rtol=1e-6, atol=1e-6)
        ):
            raise shared.QRSACSmokeAuditError(
                f"independent replay rich-input/history {context} mismatch"
            )

    for offset, (physical, expected) in enumerate(zip(indices, expected_rows, strict=True)):
        horizon = expected[3]
        end_offset = offset + horizon - 1
        end = steps[end_offset]
        if end.rich_input is None:
            raise shared.QRSACSmokeAuditError("independent rich-input replay binding is missing")
        try:
            current = observations[physical]
            following = next_observations[physical]
        except IndexError as exc:
            raise shared.QRSACSmokeAuditError(
                "independent replay row is outside valid data"
            ) from exc
        check(
            following[68:71], end.rich_input, f"transition {end.transition_id} next current input"
        )
        check(
            following[103:106], end.executed_action, f"transition {end.transition_id} next action"
        )
        compared.add(end.transition_id)
        if offset and steps[offset - 1].episode == steps[offset].episode:
            previous = steps[offset - 1]
            check(
                current[68:71],
                previous.rich_input,
                f"transition {previous.transition_id} current input",
            )
            check(
                current[103:106],
                previous.executed_action,
                f"transition {previous.transition_id} current action",
            )
            compared.add(previous.transition_id)
        if end_offset and steps[end_offset - 1].episode == end.episode:
            previous_end = steps[end_offset - 1]
            check(
                following[15:18],
                previous_end.rich_input,
                f"transition {previous_end.transition_id} next older input",
            )
            check(
                following[50:53],
                previous_end.executed_action,
                f"transition {previous_end.transition_id} next older action",
            )
            compared.add(previous_end.transition_id)
    if compared != {step.transition_id for step in steps}:
        raise shared.QRSACSmokeAuditError(
            "not every rich-input event is bound to strict replay data"
        )
    return {
        "rich_input_events_bound_to_checkpoint_replay": len(compared),
        "n_step_horizon_and_episode_boundaries_preserved": True,
        "current_and_historical_action_channels_verified": True,
    }


def _audit_independent_episode_boundaries(
    *,
    events_path: Path,
    steps: Sequence[shared.StepEvidence],
    source_counters: Mapping[str, Any],
    final_counters: Mapping[str, Any],
    required_recovery_evidence_schema_version: int | None = None,
) -> dict[str, Any]:
    """Reconstruct completeness from durable event evidence, not absent wire payloads."""
    try:
        records = shared._EventFileSequence(events_path)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise shared.QRSACSmokeAuditError(f"could not read episode boundary events: {exc}") from exc
    return _audit_independent_episode_event_records(
        events=records,
        steps=steps,
        source_counters=source_counters,
        final_counters=final_counters,
        required_recovery_evidence_schema_version=required_recovery_evidence_schema_version,
    )


def _history_frame(raw: Any) -> TelemetryFrame:
    """Decode the exact full-frame evidence without coercing booleans or missing fields."""
    value = shared._mapping(raw, "same-race history frame")
    shared._same(set(value), {field.name for field in fields(TelemetryFrame)}, "history frame keys")
    integers = (
        "sequence", "plugin_time_ms", "session_id", "race_time_ms", "gear",
        "wheels_contact_count", "wheels_skidding_count", "checkpoint_count", "lap",
        "respawns", "race_state", "start_time_ms", "end_time_ms", "lap_time_ms",
        "skidding_duration_ms", "flying_duration_ms", "spawn_status", "map_uid_fingerprint",
        "received_monotonic_ns", "receive_generation",
    )
    for name in integers:
        minimum = -2**31 if name in {"gear", "end_time_ms", "lap_time_ms"} else 0
        shared._integer(value[name], f"history frame {name}", minimum=minimum)
    for name in ("sequence", "plugin_time_ms", "session_id"):
        if value[name] > 0xFFFFFFFF:
            raise shared.QRSACSmokeAuditError(f"history frame {name} exceeds wire range")
    for name in (
        "valid", "finished", "is_touching_ground", "is_in_air", "is_in_water", "is_in_offzone",
    ):
        shared._boolean(value[name], f"history frame {name}")
    for name in ("position", "velocity", "left", "up", "forward"):
        vector = value[name]
        if not isinstance(vector, (list, tuple)) or len(vector) != 3:
            raise shared.QRSACSmokeAuditError(f"history frame {name} is not a full vector")
        value[name] = tuple(_history_finite(item, f"history {name}") for item in vector)
    for name in (
        "speed_mps", "distance_m", "input_steer", "input_gas", "input_brake", "engine_rpm",
        "skidding_distance_m", "flying_distance_m",
    ):
        _history_finite(value[name], f"history frame {name}")
    frame = TelemetryFrame(**value)
    try:
        validate_frame(frame)
    except ProtocolError as exc:
        raise shared.QRSACSmokeAuditError(f"invalid history frame: {exc}") from exc
    if (
        frame.protocol != "v1" or not frame.valid or frame.finished
        or frame.race_phase is not RacePhase.ACTIVE or frame.is_in_offzone
    ):
        raise shared.QRSACSmokeAuditError("history contains unsafe rich active lifecycle")
    return frame


def _history_finite(value: Any, context: str) -> float:
    try:
        return shared._finite(value, context)
    except OverflowError as exc:
        raise shared.QRSACSmokeAuditError(f"{context} must be finite") from exc


def _history_anchor(frame: TelemetryFrame, role: str) -> dict[str, Any]:
    names = (
        "protocol", "sequence", "received_monotonic_ns", "valid", "session_id",
        "map_uid_fingerprint", "race_time_ms", "start_time_ms", "end_time_ms",
        "checkpoint_count", "respawns", "finished", "race_state", "spawn_status",
        "receive_generation",
    )
    return {
        "role": role, "race_phase": frame.race_phase.name.lower(),
        **{name: getattr(frame, name) for name in names},
    }


def _audit_same_race_history(
    raw: Any, *, previous: Mapping[str, Any], current: Mapping[str, Any],
    previous_metrics: Mapping[str, Any], metrics: Mapping[str, Any],
    request_monotonic_ns: int, confirmation_monotonic_ns: int,
) -> None:
    """Validate reported packet/projection continuity, not authentication or map geometry.

    The unkeyed checksum binds this diagnostic's canonical JSON only. The arrays are
    checked for bounded, internally consistent local projections; no nearest-centerline
    recomputation is claimed here because this evidence does not supply a centerline.
    """
    proof = shared._mapping(raw, "same-race history continuity")
    expected_keys = {
        "schema_version", "kind", "complete_observed_slice", "transition_accepted",
        "project_restart_sent", "capacity", "max_span_s", "max_gap_s", "max_forward_jump_m",
        "max_backward_jump_m", "max_lateral_distance_m", "physical_speed_ceiling_mps",
        "producer_clock_quantum_ms", "neutral_requested_monotonic_ns", "neutral_control_tolerance",
        "trusted_arc_length_m", "trusted_max_arc_length_m", "final_arc_length_m",
        "final_max_arc_length_m", "frame_count", "frames", "projected_arc_lengths_m",
        "projected_max_arc_lengths_m", "projected_lateral_distances_m", "content_sha256",
    }
    shared._same(set(proof), expected_keys, "history continuity keys")
    for name, expected in (
        ("schema_version", 1), ("capacity", 2048), ("producer_clock_quantum_ms", 1),
    ):
        shared._same(shared._integer(proof[name], f"history {name}"), expected, f"history {name}")
    shared._same(proof["kind"], "tmrl_same_race_history_continuity_v1", "history kind")
    for name, expected in (
        ("complete_observed_slice", True), ("transition_accepted", False),
        ("project_restart_sent", False),
    ):
        shared._same(shared._boolean(proof[name], f"history {name}"), expected, f"history {name}")
    bounds: dict[str, float] = {}
    for name, limit in (
        ("max_span_s", 3.0), ("max_gap_s", 0.25), ("max_forward_jump_m", 25.0),
        ("max_backward_jump_m", 8.0), ("max_lateral_distance_m", 30.0),
    ):
        bound = _history_finite(proof[name], f"history {name}")
        if not 0 < bound <= limit:
            raise shared.QRSACSmokeAuditError(f"history {name} exceeds approved bound")
        bounds[name] = bound
    for name, expected_number in (
        ("physical_speed_ceiling_mps", 500.0), ("neutral_control_tolerance", 0.001),
    ):
        shared._same(_history_finite(proof[name], f"history {name}"), expected_number, name)
    count = shared._integer(proof["frame_count"], "history frame count", minimum=2)
    raw_frames = proof["frames"]
    if count > 2048 or not isinstance(raw_frames, list) or len(raw_frames) != count:
        raise shared.QRSACSmokeAuditError("history frame count/capacity mismatch")
    frames = [_history_frame(frame) for frame in raw_frames]
    shared._same(_history_anchor(frames[0], "baseline"), dict(previous), "history baseline anchor")
    shared._same(_history_anchor(frames[-1], "observed"), dict(current), "history observed anchor")
    neutral_ns = shared._integer(proof["neutral_requested_monotonic_ns"], "history neutral time")
    if not (
        frames[0].received_monotonic_ns <= neutral_ns < frames[-1].received_monotonic_ns
        and request_monotonic_ns <= neutral_ns <= confirmation_monotonic_ns
    ):
        raise shared.QRSACSmokeAuditError("history endpoint is not after its neutral request")
    if any(abs(value) > 0.001 for value in (
        frames[-1].input_steer, frames[-1].input_gas, frames[-1].input_brake,
    )):
        raise shared.QRSACSmokeAuditError("history endpoint is not observed neutral")
    if not (
        0 < frames[-1].received_monotonic_ns - frames[0].received_monotonic_ns
        <= int(bounds["max_span_s"] * 1e9)
        and 0 < frames[-1].race_time_ms - frames[0].race_time_ms
        <= bounds["max_span_s"] * 1000
        and 0 <= frames[-1].plugin_time_ms - frames[0].plugin_time_ms
        <= bounds["max_span_s"] * 1000
    ):
        raise shared.QRSACSmokeAuditError("history exceeds its evidence span")
    identity_names = (
        "session_id", "map_uid_fingerprint", "receive_generation", "start_time_ms",
        "respawns", "lap",
    )
    for index, frame in enumerate(frames):
        if any(getattr(frame, name) != getattr(frames[0], name) for name in identity_names):
            raise shared.QRSACSmokeAuditError("history race identity changed")
        if index == 0:
            continue
        preceding = frames[index - 1]
        received_delta = frame.received_monotonic_ns - preceding.received_monotonic_ns
        plugin_delta = frame.plugin_time_ms - preceding.plugin_time_ms
        race_delta = frame.race_time_ms - preceding.race_time_ms
        if (
            frame.sequence != preceding.sequence + 1
            or not 0 <= received_delta <= int(bounds["max_gap_s"] * 1e9)
            or not 0 <= plugin_delta <= bounds["max_gap_s"] * 1000
            or not 0 <= race_delta <= bounds["max_gap_s"] * 1000
            or frame.checkpoint_count < preceding.checkpoint_count
        ):
            raise shared.QRSACSmokeAuditError("history has a sequence, clock or checkpoint gap")
        displacement = float(np.linalg.norm(
            np.asarray(frame.position) - np.asarray(preceding.position),
        ))
        if not np.isfinite(displacement) or displacement > 500.0 * (
            max(plugin_delta, race_delta) + 1
        ) / 1000.0:
            raise shared.QRSACSmokeAuditError("history has implausible motion")
    arrays: dict[str, list[float]] = {}
    for name in (
        "projected_arc_lengths_m", "projected_max_arc_lengths_m", "projected_lateral_distances_m",
    ):
        values = proof[name]
        if not isinstance(values, list) or len(values) != count:
            raise shared.QRSACSmokeAuditError(f"history {name} length mismatch")
        arrays[name] = [_history_finite(value, f"history {name}") for value in values]
    arcs, maxima, laterals = (arrays[name] for name in (
        "projected_arc_lengths_m", "projected_max_arc_lengths_m", "projected_lateral_distances_m",
    ))
    for name, expected_projection in (
        ("trusted_arc_length_m", arcs[0]), ("trusted_max_arc_length_m", maxima[0]),
        ("final_arc_length_m", arcs[-1]), ("final_max_arc_length_m", maxima[-1]),
    ):
        shared._same(_history_finite(proof[name], f"history {name}"), expected_projection, name)
    shared._same(arcs[0], _history_finite(previous_metrics.get("progress_m"), "prior progress"),
                 "history trusted progress")
    shared._same(arcs[-1], _history_finite(metrics.get("progress_m"), "current progress"),
                 "history final progress")
    for index, (arc, maximum, lateral) in enumerate(zip(arcs, maxima, laterals, strict=True)):
        if arc < 0 or maximum < arc or not 0 <= lateral <= bounds["max_lateral_distance_m"]:
            raise shared.QRSACSmokeAuditError("history projection is invalid or off track")
        if index and (
            not -bounds["max_backward_jump_m"] <= arc - arcs[index - 1]
            <= bounds["max_forward_jump_m"]
            or maximum != max(maxima[index - 1], arc)
        ):
            raise shared.QRSACSmokeAuditError("history local projection continuity failed")
    digest = proof["content_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(
        char not in "0123456789abcdef" for char in digest
    ):
        raise shared.QRSACSmokeAuditError("history checksum is not a lowercase SHA-256")
    content = {key: value for key, value in proof.items() if key != "content_sha256"}
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    shared._same(hashlib.sha256(encoded.encode("utf-8")).hexdigest(), digest, "history checksum")


def _validate_required_recovery_evidence_schema_version(value: int | None) -> None:
    if value is not None and (type(value) is not int or value != 2):
        raise shared.QRSACSmokeAuditError("required recovery evidence schema must be integer 2")


def _require_same_race_recovery_proof(
    metrics: Mapping[str, Any], *, required_recovery_evidence_schema_version: int | None = None,
) -> dict[str, Any] | None:
    """Apply a prospective minimum without assigning a new version to old records."""
    _validate_required_recovery_evidence_schema_version(required_recovery_evidence_schema_version)
    if "same_race_rebaseline" not in metrics:
        if required_recovery_evidence_schema_version is not None:
            raise shared.QRSACSmokeAuditError("required same-race recovery proof is missing")
        return None
    proof = shared._mapping(metrics["same_race_rebaseline"], "fresh same-race recovery proof")
    schema = shared._integer(proof.get("schema_version"), "fresh recovery schema_version")
    if schema not in (1, 2):
        raise shared.QRSACSmokeAuditError("unsupported fresh recovery evidence schema")
    if required_recovery_evidence_schema_version is not None:
        shared._same(schema, required_recovery_evidence_schema_version, "required recovery schema")
    if schema == 2 and "history_continuity" not in proof:
        raise shared.QRSACSmokeAuditError("schema-2 same-race recovery requires history continuity")
    return proof


def _audit_fresh_same_race_evidence(
    metrics: Mapping[str, Any],
    *,
    previous_metrics: Mapping[str, Any],
    marker_kind: str,
    race_start: int | None,
    request_monotonic_ns: int,
    confirmation_monotonic_ns: int,
    required_recovery_evidence_schema_version: int | None = None,
) -> bool:
    """Validate additive concrete recovery proof when present; never relabel old traces."""
    proof = _require_same_race_recovery_proof(
        metrics,
        required_recovery_evidence_schema_version=required_recovery_evidence_schema_version,
    )
    if proof is None:
        return False
    for name, expected in (
        ("kind", "tmrl_same_race_rebaseline"),
        ("transition_accepted", False),
        ("project_restart_sent", False),
        ("neutral_requested", True),
        (
            "source",
            "control_watchdog"
            if marker_kind == "same_race_control_rebaseline"
            else "transport_backpressure",
        ),
        (
            "reason_code",
            "latched_action_refresh_timeout"
            if marker_kind == "same_race_control_rebaseline"
            else "soft_backpressure_pause",
        ),
    ):
        observed = proof.get(name)
        if isinstance(expected, bool):
            observed = shared._boolean(observed, f"fresh recovery {name}")
        elif isinstance(expected, int):
            observed = shared._integer(observed, f"fresh recovery {name}")
        shared._same(observed, expected, f"fresh recovery {name}")
    previous = shared._mapping(proof.get("previous"), "fresh recovery previous frame")
    current = shared._mapping(proof.get("current"), "fresh recovery current frame")
    binding = shared._mapping(proof.get("binding"), "fresh recovery binding")
    for frame in (previous, current):
        for name, expected in (("valid", True), ("finished", False), ("race_phase", "active")):
            observed = frame.get(name)
            if isinstance(expected, bool):
                observed = shared._boolean(observed, f"fresh recovery frame {name}")
            shared._same(observed, expected, f"fresh recovery frame {name}")
        for name in (
            "sequence",
            "received_monotonic_ns",
            "session_id",
            "map_uid_fingerprint",
            "receive_generation",
            "race_time_ms",
            "start_time_ms",
            "respawns",
            "checkpoint_count",
        ):
            shared._integer(frame.get(name), f"fresh recovery frame {name}")
    for name in ("sequence", "race_time_ms", "session_id", "map_uid_fingerprint", "respawns"):
        shared._same(previous[name], previous_metrics.get(name), f"fresh previous frame {name}")
    for name in ("sequence", "race_time_ms", "start_time_ms"):
        shared._same(current[name], metrics.get(name), f"fresh confirmed frame {name}")
    for name in (
        "session_id",
        "map_uid_fingerprint",
        "receive_generation",
        "start_time_ms",
        "respawns",
    ):
        shared._same(current[name], previous[name], f"fresh unchanged race {name}")
    for name in ("sequence", "received_monotonic_ns", "race_time_ms"):
        if current[name] <= previous[name]:
            raise shared.QRSACSmokeAuditError(f"fresh recovery frame {name} did not advance")
    if (
        previous["received_monotonic_ns"] > request_monotonic_ns
        or current["received_monotonic_ns"] > confirmation_monotonic_ns
    ):
        raise shared.QRSACSmokeAuditError("fresh recovery frame lies after its durable marker")
    if current["checkpoint_count"] < previous["checkpoint_count"]:
        raise shared.QRSACSmokeAuditError("fresh recovery checkpoint count regressed")
    shared._same(current["start_time_ms"], race_start, "fresh recovery known race generation")
    for name, expected in (
        ("session_id", current["session_id"]),
        ("map_fingerprint", current["map_uid_fingerprint"]),
        ("telemetry_generation", current["receive_generation"]),
        ("start_time_ms", current["start_time_ms"]),
    ):
        shared._same(binding.get(name), expected, f"fresh recovery binding {name}")
    shared._integer(binding.get("episode_id"), "fresh recovery binding episode", minimum=1)
    shared._same(
        metrics.get("evidence"),
        [
            "same_session",
            "same_map",
            "same_telemetry_generation",
            "same_race_start",
            "active_timer_progressed",
            "checkpoint_nondecreasing",
            "respawns_unchanged",
        ],
        "fresh recovery evidence",
    )
    shared._same(
        metrics.get("trace"),
        [{**previous, "role": "baseline"}, {**current, "role": "observed"}],
        "fresh concrete recovery trace",
    )
    for name in ("evidence", "trace"):
        shared._same(proof.get(name), metrics.get(name), f"fresh recovery nested {name}")
    if "history_continuity" in proof:
        _audit_same_race_history(
            proof["history_continuity"], previous=previous, current=current,
            previous_metrics=previous_metrics, metrics=metrics,
            request_monotonic_ns=request_monotonic_ns,
            confirmation_monotonic_ns=confirmation_monotonic_ns,
        )
    return True


def _audit_independent_episode_event_records(
    *,
    events: Sequence[Mapping[str, Any]],
    steps: Sequence[shared.StepEvidence],
    source_counters: Mapping[str, Any],
    final_counters: Mapping[str, Any],
    required_recovery_evidence_schema_version: int | None = None,
) -> dict[str, Any]:
    """Mirror the learner's exact 1-start/1-reset admission rule independently.

    Clean-stop journals prune full transition payloads. These markers are therefore durable
    collector evidence cross-checked with checkpoint counters and replay, not a claim to have
    re-decoded authenticated CollectorWatermarks. In particular, a rebaseline's inherited
    reset trace is never used as fresh evidence of same-race recovery.
    """
    _validate_required_recovery_evidence_schema_version(required_recovery_evidence_schema_version)
    if not steps:
        raise shared.QRSACSmokeAuditError("episode completeness requires accepted steps")
    counters = {
        name: shared._integer(source_counters.get(name), f"source episode counter {name}")
        for name in (
            "environment_steps",
            "episodes_started",
            "episodes_completed",
            "automatic_resets",
            "finishes",
        )
    }
    current_episode = counters["episodes_started"]
    current_step = counters["environment_steps"]
    episode_rows = 0
    offset = 0
    pending: dict[str, Any] | None = None
    awaiting: dict[str, Any] | None = None
    last: shared.StepEvidence | None = None
    last_metrics: dict[str, Any] | None = None
    race_start: int | None = None
    groups: list[dict[str, Any]] = []
    recoveries: list[dict[str, Any]] = []
    reset_cycles = 0
    deadlines: list[int] = []
    for event in events:
        event_name = event.get("event")
        if event_name == "foreground_ambiguity":
            raise shared.QRSACSmokeAuditError(
                "foreground ambiguity needs separately proven episode-boundary evidence"
            )
        if event_name not in {"environment_step", "reset", "rebaseline"}:
            continue
        metrics = shared._mapping(event.get("metrics"), "episode boundary metrics")
        event_step = shared._integer(event.get("step"), "episode boundary event step")
        if event_name != "environment_step":
            shared._same(event_step, current_step, "marker preceding accepted transition")
            status = metrics.get("status")
            kind = metrics.get("kind")
            trigger = metrics.get("trigger_reason")
            episode = shared._integer(metrics.get("episode"), "marker episode", minimum=1)
            expected_episode = current_episode + 1
            shared._same(episode, expected_episode, "marker next logical episode")
            if status == "requested":
                if pending is not None or awaiting is not None:
                    raise shared.QRSACSmokeAuditError("duplicate or overlapping episode marker")
                if event_name == "reset":
                    expected_kind = "distributed_continue_initial" if last is None else "automatic"
                    expected_trigger = "run_start" if last is None else last.reason
                    shared._same(kind, expected_kind, "fresh reset kind")
                    shared._same(trigger, expected_trigger, "fresh reset trigger")
                    if last is not None and not (last.terminated or last.truncated):
                        raise shared.QRSACSmokeAuditError("fresh reset lacks terminal boundary")
                else:
                    allowed = {
                        "same_race_control_rebaseline": "latched_action_refresh_timeout",
                        "same_race_transport_rebaseline": "soft_backpressure_pause",
                    }
                    if not isinstance(kind, str) or allowed.get(kind) != trigger:
                        raise shared.QRSACSmokeAuditError("unknown same-race rebaseline marker")
                    if last is None or last.terminated or last.truncated:
                        raise shared.QRSACSmokeAuditError(
                            "rebaseline lacks active preceding segment"
                        )
                    shared._same(
                        shared._boolean(metrics.get("project_restart_sent"), "rebaseline restart"),
                        False,
                        "rebaseline restart",
                    )
                    if kind == "same_race_control_rebaseline":
                        shared._same(
                            shared._boolean(
                                metrics.get("transition_accepted"), "timeout admission"
                            ),
                            False,
                            "timeout admission",
                        )
                        timeout = shared._finite(metrics.get("timeout_s"), "watchdog timeout")
                        observed = shared._finite(
                            metrics.get("observed_s"), "watchdog observed age"
                        )
                        if not 0.0 < timeout < observed:
                            raise shared.QRSACSmokeAuditError(
                                "watchdog rebaseline lacks real timeout"
                            )
                    elif shared._finite(metrics.get("pause_duration_s"), "transport pause") <= 0:
                        raise shared.QRSACSmokeAuditError("transport rebaseline lacks real pause")
                pending = {
                    "event": event_name,
                    "kind": kind,
                    "trigger_reason": trigger,
                    "episode": episode,
                    "step": event_step,
                    "request_metrics": metrics,
                    "request_monotonic_ns": shared._integer(
                        event.get("monotonic_ns"),
                        "marker request monotonic",
                        minimum=1,
                    ),
                    "requested_at": event.get("wall_time_utc"),
                }
            elif status == "confirmed":
                if pending is None:
                    raise shared.QRSACSmokeAuditError("duplicate or unpaired marker confirmation")
                for name, value in (
                    ("event", event_name),
                    ("kind", kind),
                    ("trigger_reason", trigger),
                    ("episode", episode),
                    ("step", event_step),
                ):
                    shared._same(pending[name], value, f"paired marker {name}")
                confirmation_ns = shared._integer(
                    event.get("monotonic_ns"),
                    "marker confirmation monotonic",
                    minimum=1,
                )
                if confirmation_ns < pending["request_monotonic_ns"]:
                    raise shared.QRSACSmokeAuditError("marker confirmation precedes request")
                sequence = shared._integer(metrics.get("sequence"), "marker sequence", minimum=1)
                timer = shared._integer(metrics.get("race_time_ms"), "marker race time")
                start = shared._integer(metrics.get("start_time_ms"), "marker race generation")
                shared._finite(metrics.get("progress_m"), "marker progress")
                if event_name == "reset":
                    evidence = metrics.get("evidence")
                    if not isinstance(evidence, list) or not evidence:
                        raise shared.QRSACSmokeAuditError("fresh reset lacks safety evidence")
                    if race_start is not None and start <= race_start:
                        raise shared.QRSACSmokeAuditError(
                            "fresh reset did not advance race generation"
                        )
                    race_start = start
                    reset_cycles += 1
                    counters["automatic_resets"] += 1
                else:
                    assert last_metrics is not None
                    shared._same(start, race_start, "same-race rebaseline generation")
                    if sequence <= shared._integer(last_metrics.get("sequence"), "prior sequence"):
                        raise shared.QRSACSmokeAuditError(
                            "rebaseline telemetry sequence is not fresh"
                        )
                    if timer <= shared._integer(
                        last_metrics.get("race_time_ms"), "prior race time"
                    ):
                        raise shared.QRSACSmokeAuditError("rebaseline timer did not progress")
                    shared._same(
                        shared._boolean(metrics.get("project_restart_sent"), "confirmed restart"),
                        False,
                        "confirmed restart",
                    )
                    reset_status = shared._mapping(
                        metrics.get("reset_status"), "rebaseline reset status"
                    )
                    shared._same(
                        reset_status.get("last_reset_result"),
                        "same_race_rebaselined_without_restart",
                        "same-race reset result",
                    )
                    shared._same(
                        reset_status.get("unexpected_mid_lap_reset_count"), 0, "unexpected reset"
                    )
                    if kind == "same_race_control_rebaseline":
                        for name in ("timeout_s", "observed_s"):
                            shared._same(
                                metrics.get(name), pending["request_metrics"].get(name), name
                            )
                        watchdog = shared._mapping(
                            metrics.get("watchdog_status"), "rebaseline watchdog"
                        )
                        for name, value in (
                            ("neutral_applied", True),
                            ("project_restart_sent", False),
                            ("status", "same_race_rebaselined"),
                            ("failure_type", "RecoverableLatchedWatchdogTimeout"),
                        ):
                            observed_value = watchdog.get(name)
                            if isinstance(value, bool):
                                observed_value = shared._boolean(
                                    observed_value,
                                    f"rebaseline watchdog {name}",
                                )
                            shared._same(observed_value, value, f"rebaseline watchdog {name}")
                    trace = metrics.get("trace")
                    stale_trace = (
                        isinstance(trace, list)
                        and bool(trace)
                        and isinstance(trace[-1], Mapping)
                        and isinstance(trace[-1].get("received_monotonic_ns"), int)
                        and trace[-1]["received_monotonic_ns"] < pending["request_monotonic_ns"]
                    )
                    fresh_evidence = _audit_fresh_same_race_evidence(
                        metrics,
                        previous_metrics=last_metrics,
                        marker_kind=str(kind),
                        race_start=race_start,
                        request_monotonic_ns=pending["request_monotonic_ns"],
                        confirmation_monotonic_ns=confirmation_ns,
                        required_recovery_evidence_schema_version=(
                            required_recovery_evidence_schema_version
                        ),
                    )
                    recoveries.append(
                        {
                            "episode": episode,
                            "preceding_episode": current_episode,
                            "after_transition_id": event_step,
                            "kind": kind,
                            "trigger_reason": trigger,
                            "requested_at": pending["requested_at"],
                            "confirmed_at": event.get("wall_time_utc"),
                            "race_time_ms": timer,
                            "progress_m": metrics["progress_m"],
                            "timeout_s": metrics.get("timeout_s"),
                            "observed_s": metrics.get("observed_s"),
                            "project_restart_sent": False,
                            "neutral_applied": (
                                True if kind == "same_race_control_rebaseline" else None
                            ),
                            "inherited_reset_trace_used_as_fresh_evidence": False,
                            "stale_prior_reset_trace_present": stale_trace,
                            "fresh_rebaseline_trace_proven": fresh_evidence,
                        }
                    )
                awaiting = {**pending, "confirmation": metrics}
                pending = None
            else:
                raise shared.QRSACSmokeAuditError("unknown episode marker status")
            continue

        if pending is not None:
            raise shared.QRSACSmokeAuditError("accepted transition precedes marker confirmation")
        if offset >= len(steps):
            raise shared.QRSACSmokeAuditError("extra accepted boundary event")
        step = steps[offset]
        shared._same(event_step, step.transition_id, "ordered accepted boundary event")
        shared._same(event_step, current_step + 1, "consecutive boundary transition")
        shared._same(metrics.get("episode"), step.episode, "boundary event logical episode")
        if awaiting is not None:
            current_episode += 1
            counters["episodes_started"] += 1
            episode_rows = 0
            confirmation = awaiting["confirmation"]
            if (
                shared._integer(metrics.get("sequence"), "next sequence")
                <= confirmation["sequence"]
            ):
                raise shared.QRSACSmokeAuditError("post-marker telemetry sequence did not advance")
            if (
                shared._integer(metrics.get("race_time_ms"), "next race time")
                < confirmation["race_time_ms"]
            ):
                raise shared.QRSACSmokeAuditError("post-marker timer regressed")
            if awaiting["event"] == "rebaseline":
                assert last_metrics is not None
                for name in ("session_id", "map_uid_fingerprint", "respawns"):
                    shared._same(metrics.get(name), last_metrics.get(name), f"same-race {name}")
                shared._same(metrics.get("race_phase"), "active", "post-rebaseline race phase")
            groups.append(
                {
                    "episode": current_episode,
                    "first_transition_id": event_step,
                    "rows": 0,
                    "complete_start": (
                        awaiting["event"] == "reset" and not (step.terminated or step.truncated)
                    ),
                    "start_kind": awaiting["kind"],
                }
            )
            awaiting = None
        elif last is None or step.episode != current_episode or last.terminated or last.truncated:
            raise shared.QRSACSmokeAuditError("logical episode change lacks paired boundary marker")
        shared._same(step.episode, current_episode, "exact next episode generation")
        episode_rows += 1
        shared._same(metrics.get("episode_step"), episode_rows, "episode segment row counter")
        groups[-1].update(rows=episode_rows, last_transition_id=event_step, reason=step.reason)
        if step.terminated or step.truncated:
            counters["episodes_completed"] += 1
            if step.reason == "finish":
                if not step.terminated or step.truncated:
                    raise shared.QRSACSmokeAuditError("invalid finished boundary")
                counters["finishes"] += 1
        missed = shared._integer(metrics.get("missed_deadlines"), "missed control deadlines")
        if deadlines and missed < deadlines[-1]:
            raise shared.QRSACSmokeAuditError("control deadline diagnostics regressed")
        deadlines.append(missed)
        current_step = event_step
        offset += 1
        last = step
        last_metrics = metrics
    if pending is not None or awaiting is not None:
        raise shared.QRSACSmokeAuditError("incomplete or unused episode boundary marker")
    shared._same(offset, len(steps), "episode boundary accepted count")
    counters["environment_steps"] = current_step
    run_ends = [event for event in events if event.get("event") == "run_end"]
    shared._same(len(run_ends), 1, "episode boundary run_end count")
    end_metrics = shared._mapping(run_ends[0].get("metrics"), "episode boundary run_end")
    for name, expected in counters.items():
        shared._same(
            shared._integer(final_counters.get(name), f"final episode counter {name}"),
            expected,
            f"checkpoint episode counter {name}",
        )
        shared._same(end_metrics.get(name), expected, f"run_end episode counter {name}")
    eligible = [
        group for group in groups if group["reason"] == "finish" and group["complete_start"]
    ]
    excluded = [
        group for group in groups if group["reason"] == "finish" and not group["complete_start"]
    ]
    return {
        "eligibility_basis": "ordered_collector_markers_and_checkpoint_archive_v1",
        "authenticated_watermark_payloads_redecoded": False,
        "eligible_finish_episode_ids": [group["episode"] for group in eligible],
        "excluded_finished_segments": excluded,
        "unfinished_or_interrupted_segments": [
            group for group in groups if group["reason"] is None
        ],
        "paired_fresh_reset_cycles": reset_cycles,
        "same_race_rebaselines": recoveries,
        "missed_deadlines_final": deadlines[-1],
        "missed_deadlines_increase_during_steps": deadlines[-1] - deadlines[0],
        "stale_rebaseline_trace_not_used": True,
        "checkpoint_episode_counters_verified": True,
    }


def _audit_independent_protected_replay(
    *,
    source_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    episode_boundary_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Prove unchanged schema-1 FIFO episodes and raw one-step new finish rows."""
    source = shared._mapping(
        source_payload.get("protected_success_replay"), "source protected archive"
    )
    final = shared._mapping(
        final_payload.get("protected_success_replay"), "final protected archive"
    )
    for name, expected in (
        ("schema_version", 1),
        ("kind", "protected_success_replay"),
        ("samples_per_batch", 4),
    ):
        shared._same(source.get(name), expected, f"source protected {name}")
        shared._same(final.get(name), expected, f"final protected {name}")
    before = shared._mapping(source.get("replay"), "source protected rows")
    after = shared._mapping(final.get("replay"), "final protected rows")
    capacity = shared._integer(before.get("capacity"), "protected capacity", minimum=1)
    shared._same(after.get("capacity"), capacity, "protected unchanged capacity")
    lengths = list(source["retained_episode_lengths"])
    groups: list[list[tuple[int, shared.StepEvidence]]] = []
    for offset, step in enumerate(steps):
        if not groups or groups[-1][-1][1].episode != step.episode:
            groups.append([])
        groups[-1].append((offset, step))
    eligible_ids = episode_boundary_audit.get("eligible_finish_episode_ids")
    if (
        not isinstance(eligible_ids, list)
        or any(isinstance(value, bool) or not isinstance(value, int) for value in eligible_ids)
        or len(set(eligible_ids)) != len(eligible_ids)
    ):
        raise shared.QRSACSmokeAuditError("protected episode eligibility proof is invalid")
    all_finished = [group for group in groups if group[-1][1].reason == "finish"]
    successful = [group for group in all_finished if group[0][1].episode in eligible_ids]
    shared._same(
        [group[0][1].episode for group in successful],
        eligible_ids,
        "protected eligible finish groups",
    )
    for group in successful:
        if not group[-1][1].terminated or group[-1][1].truncated or len(group) > capacity:
            raise shared.QRSACSmokeAuditError(
                "invalid finish episode cannot qualify for protected replay"
            )
    added = sum(map(len, successful))
    shared._same(
        final.get("successful_episodes_archived"),
        source["successful_episodes_archived"] + len(successful),
        "protected finish count",
    )
    shared._same(
        final.get("successful_transitions_archived"),
        source["successful_transitions_archived"] + added,
        "protected finish rows",
    )
    retained: list[tuple[str, Any]] = [("source", length) for length in lengths]
    for group in successful:
        while (
            retained
            and sum(item[1] if item[0] == "source" else len(item[1]) for item in retained)
            + len(group)
            > capacity
        ):
            retained.pop(0)
        retained.append(("new", group))
    expected_lengths = [item[1] if item[0] == "source" else len(item[1]) for item in retained]
    shared._same(
        final.get("retained_episode_lengths"), expected_lengths, "complete FIFO episode lengths"
    )
    shared._same(after.get("size"), sum(expected_lengths), "protected final raw size")
    shared._same(
        after.get("total_inserted"), before["total_inserted"] + added, "protected inserted total"
    )
    old_data = shared._mapping(before.get("data"), "protected source data")
    new_data = shared._mapping(after.get("data"), "protected final data")
    shared._same(set(new_data), set(old_data), "protected array fields")
    if not np.all(np.asarray(new_data.get("n_steps")) == 1):
        raise shared.QRSACSmokeAuditError(
            "protected raw one-step history was fabricated as n-step data"
        )
    old_size = shared._integer(before.get("size"), "source protected size")
    old_position = shared._integer(before.get("position"), "source protected position")
    old_indices = (
        list(range(old_size))
        if old_size < capacity
        else list(range(old_position, capacity)) + list(range(old_position))
    )
    preserved = sum(item[1] for item in retained if item[0] == "source")
    for name, value in old_data.items():
        old_rows = np.asarray(value)[old_indices]
        if not np.array_equal(
            old_rows[old_size - preserved :], np.asarray(new_data[name])[:preserved]
        ):
            raise shared.QRSACSmokeAuditError(f"protected historical FIFO {name} rows changed")
    main_source = shared._mapping(source_payload.get("replay"), "source main replay")
    main_data = shared._mapping(
        shared._mapping(final_payload.get("replay"), "final main replay").get("data"),
        "final main arrays",
    )
    main_indices = shared._new_replay_indices(main_source, len(steps))
    component_names = tuple(after["component_names"])
    row = preserved
    for kind, group in retained:
        if kind != "new":
            continue
        for offset, step in group:
            following_offset = offset + 1
            expected_next = (
                np.asarray(main_data["observations"])[main_indices[following_offset]]
                if following_offset < len(steps) and steps[following_offset].episode == step.episode
                else np.asarray(main_data["next_observations"])[main_indices[offset]]
            )
            expected_raw_fields = {
                "observations": np.asarray(main_data["observations"])[main_indices[offset]],
                "next_observations": expected_next,
                "actions": np.asarray(step.replay_action),
                "rewards": step.reward,
                "terminated": step.terminated,
                "truncated": step.truncated,
                "n_steps": 1,
                "reward_components": np.asarray(
                    [step.reward_components[name] for name in component_names]
                ),
            }
            for name, value in expected_raw_fields.items():
                if not np.allclose(np.asarray(new_data[name])[row], value, rtol=1e-6, atol=1e-6):
                    raise shared.QRSACSmokeAuditError(f"protected finish raw {name} row mismatch")
            row += 1
    shared._same(row, after["size"], "protected retained raw row accounting")
    return {
        "schema_version_preserved": 1,
        "protected_n_step_preserved": 1,
        "complete_fifo_episode_retention_proven": True,
        "new_finish_episodes": len(successful),
        "game_finished_segments": len(all_finished),
        "incomplete_finished_segments_excluded": len(all_finished) - len(successful),
        "new_raw_finish_rows": added,
        "historical_rows_preserved": preserved,
        "historical_hashes_or_terminal_times_reinterpreted": False,
        "protected_samples_per_batch": 4,
        "batch_size": 32,
    }


def audit_qrsac_independent_pedals_smoke(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: shared.SmokeExpectations,
    collector_state_root: Path | None = None,
    starting_checkpoint_path: Path | None = None,
    expected_starting_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    if (
        expected_config_sha256 != TARGET_CONFIG_SHA256
        or expectations.identity_sha256 != TARGET_IDENTITY_SHA256
        or expectations.parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expectations.lineage_id != TARGET_LINEAGE_ID
        or expectations.new_steps != 5000
    ):
        raise shared.QRSACSmokeAuditError(
            "independent-pedals bounded-smoke identity contract mismatch"
        )
    if (starting_checkpoint_path is None) != (expected_starting_checkpoint_sha256 is None):
        raise shared.QRSACSmokeAuditError("independent resume checkpoint/SHA-256 require pairing")
    if starting_checkpoint_path is None:
        if (
            expectations.starting_environment_steps != SOURCE_ENVIRONMENT_STEPS
            or expectations.starting_training_updates != SOURCE_TRAINING_UPDATES
            or expectations.chain_anchor_sha256 != SOURCE_TRANSITION_SHA256
        ):
            raise shared.QRSACSmokeAuditError("independent bundle-start boundary mismatch")
    elif (
        expectations.starting_environment_steps < SOURCE_ENVIRONMENT_STEPS + 5000
        or expectations.starting_training_updates < SOURCE_TRAINING_UPDATES + 5000
        or expectations.starting_environment_steps - expectations.starting_training_updates
        != SOURCE_ENVIRONMENT_STEPS - SOURCE_TRAINING_UPDATES
    ):
        raise shared.QRSACSmokeAuditError("independent audited-resume boundary mismatch")
    if "expected_branch_kind" not in inspect.signature(shared.audit_qrsac_live_smoke).parameters:
        raise shared.QRSACSmokeAuditError(
            "shared auditor has no explicit independent-pedals support"
        )
    shared._same(
        shared.file_sha256(bundle_path), expected_bundle_sha256, "independent immutable bundle"
    )
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    validate_qrsac_independent_pedals_bundle(bundle)
    audit: Callable[..., dict[str, Any]] = shared.audit_qrsac_live_smoke
    report = audit(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        expectations=expectations,
        collector_state_root=collector_state_root,
        starting_checkpoint_path=starting_checkpoint_path,
        expected_starting_checkpoint_sha256=expected_starting_checkpoint_sha256,
        expected_branch_kind=INDEPENDENT_PEDALS_BRANCH_KIND,
    )
    if report.get("kind") != INDEPENDENT_PEDALS_SMOKE_AUDIT_KIND or report.get("ok") is not True:
        raise shared.QRSACSmokeAuditError("shared auditor returned a different experiment contract")
    return report
