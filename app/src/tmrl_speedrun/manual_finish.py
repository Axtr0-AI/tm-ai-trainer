"""Fail-closed offline audit for a human-driven rich-telemetry finish capture.

This module intentionally has no bridge, controller, replay, learner, or policy-payload
dependencies.  It consumes a completed JSONL capture, executes the production one-shot finish
reward calculation, and reports lifecycle evidence without treating human driving as an RL
transition.  Its optional best-time manager-path probe is confined to ``dist/live`` and writes
only explicitly non-training JSON metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, NoReturn

from tmrl_speedrun.checkpoint import CheckpointManager
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.episode import RestartConfirmation, RestartSessionChanged
from tmrl_speedrun.progress import Projection
from tmrl_speedrun.protocol import ProtocolError, validate_frame
from tmrl_speedrun.reward import RewardCalculator
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame

_UINT32_MASK = (1 << 32) - 1
_MAX_CAPTURE_FRAMES = 1_000_000
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SHADOW_ALLOWED_ROOT = (_PROJECT_ROOT / "dist" / "live").resolve()


class ManualFinishAuditError(RuntimeError):
    """The capture cannot prove the complete manual-finish lifecycle."""


def _fail(message: str) -> NoReturn:
    raise ManualFinishAuditError(message)


def _required(record: dict[str, Any], name: str, context: str) -> Any:
    if name not in record:
        _fail(f"{context}: missing required field {name!r}")
    return record[name]


def _integer(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{context}: expected an integer")
    return int(value)


def _number(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{context}: expected a number")
    result = float(value)
    if not math.isfinite(result):
        _fail(f"{context}: expected a finite number")
    return result


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        _fail(f"{context}: expected a boolean")
    return value


def _vector(value: Any, context: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        _fail(f"{context}: expected a three-number JSON array")
    return (
        _number(value[0], f"{context}[0]"),
        _number(value[1], f"{context}[1]"),
        _number(value[2], f"{context}[2]"),
    )


def _frame_from_record(record: Any, line_number: int) -> TelemetryFrame:
    context = f"capture.jsonl:{line_number}"
    if not isinstance(record, dict):
        _fail(f"{context}: each line must contain a JSON object")
    protocol = _required(record, "protocol", context)
    if protocol != "v1":
        _fail(f"{context}.protocol: manual finish validation requires rich v1")

    frame = TelemetryFrame(
        protocol="v1",
        sequence=_integer(_required(record, "sequence", context), f"{context}.sequence"),
        plugin_time_ms=_integer(
            _required(record, "plugin_time_ms", context), f"{context}.plugin_time_ms"
        ),
        session_id=_integer(
            _required(record, "session_id", context), f"{context}.session_id"
        ),
        valid=_boolean(_required(record, "valid", context), f"{context}.valid"),
        race_time_ms=_integer(
            _required(record, "race_time_ms", context), f"{context}.race_time_ms"
        ),
        position=_vector(_required(record, "position", context), f"{context}.position"),
        velocity=_vector(_required(record, "velocity", context), f"{context}.velocity"),
        left=_vector(_required(record, "left", context), f"{context}.left"),
        up=_vector(_required(record, "up", context), f"{context}.up"),
        forward=_vector(_required(record, "forward", context), f"{context}.forward"),
        speed_mps=_number(
            _required(record, "speed_mps", context), f"{context}.speed_mps"
        ),
        distance_m=_number(
            _required(record, "distance_m", context), f"{context}.distance_m"
        ),
        input_steer=_number(
            _required(record, "input_steer", context), f"{context}.input_steer"
        ),
        input_gas=_number(
            _required(record, "input_gas", context), f"{context}.input_gas"
        ),
        input_brake=_number(
            _required(record, "input_brake", context), f"{context}.input_brake"
        ),
        engine_rpm=_number(
            _required(record, "engine_rpm", context), f"{context}.engine_rpm"
        ),
        gear=_integer(_required(record, "gear", context), f"{context}.gear"),
        wheels_contact_count=_integer(
            _required(record, "wheels_contact_count", context),
            f"{context}.wheels_contact_count",
        ),
        wheels_skidding_count=_integer(
            _required(record, "wheels_skidding_count", context),
            f"{context}.wheels_skidding_count",
        ),
        checkpoint_count=_integer(
            _required(record, "checkpoint_count", context), f"{context}.checkpoint_count"
        ),
        lap=_integer(_required(record, "lap", context), f"{context}.lap"),
        respawns=_integer(_required(record, "respawns", context), f"{context}.respawns"),
        finished=_boolean(
            _required(record, "finished", context), f"{context}.finished"
        ),
        race_state=_integer(
            _required(record, "race_state", context), f"{context}.race_state"
        ),
        is_touching_ground=_boolean(
            _required(record, "is_touching_ground", context),
            f"{context}.is_touching_ground",
        ),
        is_in_air=_boolean(
            _required(record, "is_in_air", context), f"{context}.is_in_air"
        ),
        is_in_water=_boolean(
            _required(record, "is_in_water", context), f"{context}.is_in_water"
        ),
        is_in_offzone=_boolean(
            _required(record, "is_in_offzone", context), f"{context}.is_in_offzone"
        ),
        start_time_ms=_integer(
            _required(record, "start_time_ms", context), f"{context}.start_time_ms"
        ),
        end_time_ms=_integer(
            _required(record, "end_time_ms", context), f"{context}.end_time_ms"
        ),
        lap_time_ms=_integer(
            _required(record, "lap_time_ms", context), f"{context}.lap_time_ms"
        ),
        skidding_duration_ms=_integer(
            _required(record, "skidding_duration_ms", context),
            f"{context}.skidding_duration_ms",
        ),
        skidding_distance_m=_number(
            _required(record, "skidding_distance_m", context),
            f"{context}.skidding_distance_m",
        ),
        flying_duration_ms=_integer(
            _required(record, "flying_duration_ms", context),
            f"{context}.flying_duration_ms",
        ),
        flying_distance_m=_number(
            _required(record, "flying_distance_m", context),
            f"{context}.flying_distance_m",
        ),
        spawn_status=_integer(
            _required(record, "spawn_status", context), f"{context}.spawn_status"
        ),
        map_uid_fingerprint=_integer(
            _required(record, "map_uid_fingerprint", context),
            f"{context}.map_uid_fingerprint",
        ),
        received_monotonic_ns=_integer(
            _required(record, "received_monotonic_ns", context),
            f"{context}.received_monotonic_ns",
        ),
    )
    if not 0 <= frame.sequence <= _UINT32_MASK:
        _fail(f"{context}.sequence: expected uint32")
    if not 0 <= frame.plugin_time_ms <= _UINT32_MASK:
        _fail(f"{context}.plugin_time_ms: expected uint32")
    if not 0 <= frame.session_id <= _UINT32_MASK:
        _fail(f"{context}.session_id: expected uint32")
    if frame.received_monotonic_ns <= 0:
        _fail(f"{context}.received_monotonic_ns: expected a positive monotonic timestamp")
    try:
        validate_frame(frame)
    except ProtocolError as exc:
        _fail(f"{context}: invalid rich telemetry: {exc}")

    claimed_phase = record.get("race_phase")
    if claimed_phase is not None and claimed_phase != frame.race_phase.name.lower():
        _fail(f"{context}.race_phase: disagrees with independently derived lifecycle")
    claimed_speed_kph = record.get("speed_kph")
    if claimed_speed_kph is not None and not math.isclose(
        _number(claimed_speed_kph, f"{context}.speed_kph"),
        frame.speed_mps * 3.6,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        _fail(f"{context}.speed_kph: disagrees with speed_mps")
    return frame


def _load_capture(path: Path) -> list[TelemetryFrame]:
    frames: list[TelemetryFrame] = []

    def reject_constant(value: str) -> NoReturn:
        _fail(f"capture JSON contains forbidden non-finite constant {value}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                if not raw_line.strip():
                    _fail(f"capture.jsonl:{line_number}: blank lines are not allowed")
                if len(frames) >= _MAX_CAPTURE_FRAMES:
                    _fail(f"capture exceeds the {_MAX_CAPTURE_FRAMES}-frame safety bound")
                try:
                    record = json.loads(raw_line, parse_constant=reject_constant)
                except json.JSONDecodeError as exc:
                    _fail(f"capture.jsonl:{line_number}: invalid JSON: {exc.msg}")
                frames.append(_frame_from_record(record, line_number))
    except OSError as exc:
        _fail(f"could not read capture {path}: {exc}")
    if len(frames) < 8:
        _fail("capture has too few frames to prove start, finish, and restart")
    return frames


def _validate_stream(frames: list[TelemetryFrame], expected_fingerprint: int) -> tuple[int, int]:
    if expected_fingerprint == 0:
        _fail("expected map UID fingerprint must be nonzero for identity-safe validation")
    valid_indices = [index for index, frame in enumerate(frames) if frame.valid]
    if not valid_indices:
        _fail("capture contains no valid rich telemetry")
    identity_index = valid_indices[0]
    identity = frames[identity_index]
    if identity.map_uid_fingerprint != expected_fingerprint:
        _fail(
            "first valid frame map fingerprint does not match the exact configured map: "
            f"{identity.map_uid_fingerprint} != {expected_fingerprint}"
        )

    previous = frames[0]
    receive_time_increases = 0
    for index, frame in enumerate(frames):
        if frame.session_id != identity.session_id:
            _fail(f"capture.jsonl:{index + 1}: bridge/map session changed during capture")
        if frame.valid and frame.map_uid_fingerprint != expected_fingerprint:
            _fail(f"capture.jsonl:{index + 1}: map fingerprint changed during capture")
        if index:
            sequence_delta = (frame.sequence - previous.sequence) & _UINT32_MASK
            if sequence_delta != 1:
                _fail(
                    f"capture.jsonl:{index + 1}: telemetry sequence is not contiguous "
                    f"({previous.sequence} -> {frame.sequence})"
                )
            if frame.received_monotonic_ns < previous.received_monotonic_ns:
                _fail(
                    f"capture.jsonl:{index + 1}: receive timestamp regressed"
                )
            receive_time_increases += int(
                frame.received_monotonic_ns > previous.received_monotonic_ns
            )
        previous = frame
    if receive_time_increases == 0:
        _fail("receive timestamp never increased across the capture")
    return identity_index, identity.session_id


def _confirm_restart(
    frames: list[TelemetryFrame], baseline_index: int, *, start_window_ms: int, label: str
) -> tuple[int, tuple[str, ...], bool]:
    try:
        confirmation = RestartConfirmation(
            frames[baseline_index], start_window_ms=start_window_ms
        )
        for index in range(baseline_index + 1, len(frames)):
            if confirmation.observe(frames[index]) is not None:
                required = {
                    "active_timer_progressed",
                    "effective_spawned",
                    "start_time_advanced",
                }
                if not required.issubset(confirmation.evidence):
                    _fail(f"{label} restart lacks required lifecycle evidence")
                return index, confirmation.evidence, confirmation.transition_seen
    except (RestartSessionChanged, ValueError) as exc:
        _fail(f"{label} restart confirmation failed: {exc}")
    _fail(f"capture ended before {label} fresh-race confirmation")


def _confirm_countdown_start(
    frames: list[TelemetryFrame], baseline_index: int, *, start_window_ms: int
) -> tuple[int, int, tuple[str, ...]]:
    """Prove a fresh race when capture began after the new StartTime was assigned."""

    baseline = frames[baseline_index]
    if baseline.race_phase is not RacePhase.COUNTDOWN:
        _fail("countdown confirmation requires a valid countdown baseline")
    start_time_ms = baseline.start_time_ms
    countdown_indices: list[int] = []
    first_active_index: int | None = None
    active_candidate: TelemetryFrame | None = None
    for index in range(baseline_index, len(frames)):
        frame = frames[index]
        if not frame.valid:
            continue
        if frame.start_time_ms != start_time_ms:
            _fail("StartTime changed while confirming the captured fresh countdown")
        if first_active_index is None:
            if frame.race_phase is RacePhase.COUNTDOWN:
                if countdown_indices and frame.race_time_ms < frames[
                    countdown_indices[-1]
                ].race_time_ms:
                    _fail("countdown timer regressed while confirming the fresh start")
                countdown_indices.append(index)
                continue
            if frame.race_phase is not RacePhase.ACTIVE:
                _fail("captured countdown entered an ambiguous lifecycle before active play")
            if len(countdown_indices) < 2:
                _fail("captured fresh start requires at least two valid countdown frames")
            if frame.race_time_ms > start_window_ms:
                _fail("first active frame falls outside the fresh-start timer window")
            first_active_index = index
            active_candidate = frame
            continue
        if frame.race_phase is not RacePhase.ACTIVE:
            _fail("fresh race left active play before its timer progression was confirmed")
        if frame.race_time_ms > start_window_ms:
            _fail("fresh active confirmation falls outside the start timer window")
        assert active_candidate is not None
        if frame.race_time_ms > active_candidate.race_time_ms:
            return (
                first_active_index,
                index,
                ("active_timer_progressed", "countdown_captured", "effective_spawned"),
            )
    _fail("capture ended before countdown-to-active fresh-race confirmation")


def _stationary_projection(checkpoint: int) -> Projection:
    return Projection(
        segment_index=0,
        segment_fraction=0.0,
        arc_length_m=0.0,
        progress_fraction=0.0,
        delta_m=0.0,
        max_arc_length_m=0.0,
        point=(0.0, 0.0, 0.0),
        tangent=(1.0, 0.0, 0.0),
        lateral_distance_m=0.0,
        signed_lateral_m=0.0,
        vertical_offset_m=0.0,
        off_track=False,
        jump_rejected=False,
        checkpoint=checkpoint,
    )


def _finish_reward_audit(
    config: ProjectConfig, first: TelemetryFrame, second: TelemetryFrame
) -> dict[str, Any]:
    calculator = RewardCalculator(config.reward)
    calculator.reset(
        initial_arc_m=0.0,
        checkpoint_count=first.checkpoint_count,
        respawns=first.respawns,
    )
    projection = _stationary_projection(first.checkpoint_count)
    first_reward = calculator.step(first, projection, Action.neutral(), 0.0)
    second_reward = calculator.step(second, projection, Action.neutral(), 0.0)
    expected = config.reward.finish
    if not math.isclose(first_reward.components["finish"], expected):
        _fail("production RewardCalculator did not emit the configured finish reward")
    if not math.isclose(first_reward.total, expected):
        _fail("isolated production finish reward contains an unexpected extra component")
    if not math.isclose(second_reward.components["finish"], 0.0):
        _fail("production RewardCalculator emitted the finish bonus more than once")
    return {
        "calculator": "tmrl_speedrun.reward.RewardCalculator",
        "configured_finish_reward": expected,
        "first_finished_frame_total": first_reward.total,
        "first_finished_frame_components": first_reward.components,
        "second_finished_frame_finish_component": second_reward.components["finish"],
        "one_shot_gate_validated": True,
        "replay_transition_created": False,
    }


def _best_time_preview(path: Path | None, finish_time_ms: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "candidate_finish_time_ms": finish_time_ms,
        "candidate_source": "manual_validation_only",
        "policy_checkpoint_write_performed": False,
        "reason": (
            "A human finish must not be attributed to an AI policy; this is a read-only "
            "evaluation of the production best-time comparison rule."
        ),
    }
    if path is None:
        result.update(
            {
                "manifest": None,
                "current_best_time_ms": None,
                "would_replace_current_best": None,
                "comparison_rule_validated": False,
            }
        )
        return result
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"could not read checkpoint manifest {path}: {exc}")
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        _fail("checkpoint manifest must be a schema_version 1 JSON object")
    current = data.get("best_time_ms")
    if current is not None:
        current = _integer(current, "checkpoint manifest best_time_ms")
        if current <= 0:
            _fail("checkpoint manifest best_time_ms must be positive or null")
    result.update(
        {
            "manifest": str(path.resolve()),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest().upper(),
            "current_best_time_ms": current,
            "would_replace_current_best": current is None or finish_time_ms < current,
            "comparison_rule": "candidate > 0 and candidate < current best",
            "comparison_rule_validated": True,
        }
    )
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _shadow_best_time_checkpoint(
    root: Path | None,
    *,
    capture_sha256: str,
    finish_time_ms: int,
    finish_time_source: str,
) -> dict[str, Any]:
    if root is None:
        return {
            "enabled": False,
            "manager_path_validated": False,
            "policy_checkpoint_write_performed": False,
        }
    resolved = root.expanduser().resolve()
    if resolved == _SHADOW_ALLOWED_ROOT or not resolved.is_relative_to(
        _SHADOW_ALLOWED_ROOT
    ):
        _fail(
            "shadow checkpoint root must be a dedicated child of the repository's dist/live"
        )
    if resolved.exists():
        if not resolved.is_dir():
            _fail("shadow checkpoint root exists and is not a directory")
        try:
            if any(resolved.iterdir()):
                _fail("shadow checkpoint root must be absent or empty")
        except OSError as exc:
            _fail(f"could not inspect shadow checkpoint root {resolved}: {exc}")

    payload = {
        "manual_validation": True,
        "non_training": True,
        "capture_sha256": capture_sha256,
        "finish_time_ms": finish_time_ms,
        "finish_time_source": finish_time_source,
    }

    def serialize_json(value: Any, path: Path) -> None:
        path.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    try:
        manager = CheckpointManager(
            resolved,
            serializer=serialize_json,
            suffix=".json",
        )
        champion = manager.maybe_save_best_time(
            payload,
            finish_time_ms=finish_time_ms,
            environment_steps=0,
            training_updates=0,
        )
        if champion is None or not champion.is_file():
            _fail("isolated CheckpointManager did not create the first best-time champion")
        equal = manager.maybe_save_best_time(
            payload,
            finish_time_ms=finish_time_ms,
            environment_steps=0,
            training_updates=0,
        )
        worse = manager.maybe_save_best_time(
            payload,
            finish_time_ms=finish_time_ms + 1,
            environment_steps=0,
            training_updates=0,
        )
        if equal is not None or worse is not None:
            _fail("isolated CheckpointManager replaced its champion with a non-better time")
        manifest_path = resolved / "manifest.json"
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        _fail(f"isolated shadow best-time checkpoint validation failed: {exc}")
    if not isinstance(manifest_data, dict):
        _fail("isolated shadow checkpoint manifest is not a JSON object")
    if manifest_data.get("best_time_ms") != finish_time_ms:
        _fail("isolated shadow manifest did not retain the manual validation time")
    records = manifest_data.get("records")
    if not isinstance(records, list) or len(records) != 1:
        _fail("isolated shadow manifest must contain exactly one champion record")
    record = records[0]
    if not isinstance(record, dict) or record.get("kind") != "best_time":
        _fail("isolated shadow manifest lacks its best_time champion record")
    saved_payload = json.loads(champion.read_text(encoding="utf-8"))
    if saved_payload != payload:
        _fail("isolated shadow champion payload differs from the allowed metadata")
    return {
        "enabled": True,
        "kind": "isolated_non_training_manager_path_validation",
        "root": str(resolved),
        "allowed_root": str(_SHADOW_ALLOWED_ROOT),
        "manager": "tmrl_speedrun.checkpoint.CheckpointManager",
        "serializer": "json",
        "champion": str(champion.resolve()),
        "champion_sha256": _sha256(champion),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
        "champion_finish_time_ms": finish_time_ms,
        "first_save_succeeded": True,
        "equal_time_rejected": True,
        "worse_time_rejected": True,
        "manager_path_validated": True,
        "payload_fields": sorted(payload),
        "environment_steps": 0,
        "training_updates": 0,
        "learner_state_present": False,
        "replay_state_present": False,
        "actions_or_trajectory_present": False,
        "policy_checkpoint_write_performed": False,
        "ai_checkpoint_root_accessed": False,
    }


def audit_manual_finish_capture(
    capture_path: str | Path,
    config: ProjectConfig,
    *,
    checkpoint_manifest: str | Path | None = None,
    shadow_checkpoint_root: str | Path | None = None,
    start_window_ms: int = 2500,
    minimum_active_frames: int = 10,
    required_finished_frames: int = 2,
    post_restart_neutral_frames: int = 3,
    neutral_tolerance: float = 0.02,
    finish_clock_tolerance_ms: int = 2000,
    max_results_ui_drift_ms: int = 60_000,
) -> dict[str, Any]:
    """Audit a completed manual finish capture without creating training state."""

    if config.bridge.protocol != "v1":
        _fail("manual finish audit requires a rich v1 configuration")
    if config.progress.expected_map_uid_fingerprint == 0:
        _fail("manual finish audit requires an exact nonzero configured map fingerprint")
    if not config.checkpoint.protect_best_time:
        _fail("configured best-time checkpoint protection is disabled")
    if start_window_ms <= 0 or minimum_active_frames < 2:
        _fail("invalid fresh-start audit bounds")
    if required_finished_frames < 2:
        _fail("at least two finished frames are required to prove a stable finish")
    if post_restart_neutral_frames < 2:
        _fail("at least two post-restart neutral frames are required")
    if not 0 <= neutral_tolerance <= 0.1:
        _fail("neutral tolerance must be in [0, 0.1]")
    if finish_clock_tolerance_ms < 0:
        _fail("finish clock tolerance must be non-negative")
    if max_results_ui_drift_ms < 0:
        _fail("results UI timer drift bound must be non-negative")

    capture = Path(capture_path).expanduser().resolve()
    manifest = (
        Path(checkpoint_manifest).expanduser().resolve()
        if checkpoint_manifest is not None
        else None
    )
    shadow_root = (
        Path(shadow_checkpoint_root) if shadow_checkpoint_root is not None else None
    )
    frames = _load_capture(capture)
    capture_sha256 = _sha256(capture)
    baseline_index, session_id = _validate_stream(
        frames, config.progress.expected_map_uid_fingerprint
    )
    baseline = frames[baseline_index]
    if baseline.race_phase not in {
        RacePhase.ACTIVE,
        RacePhase.COUNTDOWN,
        RacePhase.FINISHED,
    }:
        _fail(
            "capture must begin with a valid countdown, active, or finished lifecycle"
        )
    if baseline.race_phase is RacePhase.COUNTDOWN:
        race_start_index, fresh_index, fresh_evidence = _confirm_countdown_start(
            frames, baseline_index, start_window_ms=start_window_ms
        )
        fresh_transition = True
        fresh_start_mode = "countdown_captured"
        start_time_advanced_before_drive = False
    else:
        fresh_index, fresh_evidence, fresh_transition = _confirm_restart(
            frames,
            baseline_index,
            start_window_ms=start_window_ms,
            label="pre-drive",
        )
        fresh_start_mode = "restart_confirmed_from_prior_race"
        start_time_advanced_before_drive = True
        fresh_frame = frames[fresh_index]
        race_start_indices = [
            index
            for index in range(baseline_index + 1, fresh_index + 1)
            if frames[index].valid
            and frames[index].race_phase is RacePhase.ACTIVE
            and frames[index].start_time_ms == fresh_frame.start_time_ms
        ]
        if not race_start_indices:
            _fail("fresh race confirmation lacks its first active frame")
        race_start_index = race_start_indices[0]
    fresh_frame = frames[fresh_index]
    race_start_time_ms = fresh_frame.start_time_ms

    finish_index: int | None = None
    active_indices: list[int] = []
    previous_active: TelemetryFrame | None = None
    initial_respawns = frames[race_start_index].respawns
    previous_checkpoint = frames[race_start_index].checkpoint_count
    for index in range(race_start_index, len(frames)):
        frame = frames[index]
        if not frame.valid:
            continue
        if frame.start_time_ms != race_start_time_ms:
            _fail("race restarted or changed before a finish was observed")
        if frame.finished:
            finish_index = index
            break
        if frame.race_phase is not RacePhase.ACTIVE:
            _fail("valid lifecycle left active play before the finish boundary")
        if frame.respawns != initial_respawns:
            _fail("respawn counter changed during the clean manual finish attempt")
        if frame.checkpoint_count < previous_checkpoint:
            _fail("checkpoint count regressed during the manual finish attempt")
        if previous_active is not None and frame.race_time_ms < previous_active.race_time_ms:
            _fail("active race timer regressed during the manual finish attempt")
        previous_checkpoint = frame.checkpoint_count
        previous_active = frame
        active_indices.append(index)
    if finish_index is None:
        _fail("capture contains no finish boundary for the fresh manual race")
    if len(active_indices) < minimum_active_frames:
        _fail(
            f"manual race has only {len(active_indices)} active frames; "
            f"at least {minimum_active_frames} are required"
        )
    first_finish = frames[finish_index]
    if first_finish.race_state != 11 or first_finish.race_phase is not RacePhase.FINISHED:
        _fail("finish flag is not corroborated by Trackmania's Finish UI sequence")
    if first_finish.start_time_ms != race_start_time_ms:
        _fail("finish belongs to a different race start")
    if first_finish.respawns != initial_respawns:
        _fail("respawn counter changed at the finish boundary")
    if first_finish.checkpoint_count < previous_checkpoint:
        _fail("checkpoint count regressed at the finish boundary")

    finish_indices: list[int] = []
    for index in range(finish_index, len(frames)):
        frame = frames[index]
        # Stable here means consecutive rich frames agree on the terminal lifecycle and race
        # identity. The derived race timer can continue advancing for several seconds while
        # Trackmania displays results, even though the first finish boundary is authoritative.
        if not frame.valid:
            break
        if frame.start_time_ms != race_start_time_ms or not frame.finished:
            break
        if frame.race_state != 11:
            _fail("a finished frame lacks the Finish UI sequence")
        finish_indices.append(index)
    if len(finish_indices) < required_finished_frames:
        _fail(
            f"finish was stable for only {len(finish_indices)} rich frames; "
            f"at least {required_finished_frames} are required"
        )
    # This is the exact lightweight equivalent of training._finish_time_ms and runs at the
    # same first-finish episode boundary. Current local TM2020 leaves EndTime at -1 while its
    # derived timer continues briefly on the results UI, so later finished frames must not
    # replace the time selected at the boundary.
    final_race_time_ms = (
        first_finish.end_time_ms
        if first_finish.end_time_ms > 0
        else first_finish.race_time_ms
    )
    if final_race_time_ms <= 0:
        _fail("finished telemetry did not provide a positive final race time")
    finish_time_source = (
        "end_time_ms"
        if first_finish.end_time_ms > 0
        else "first_finished_frame_race_time_ms"
    )
    previous_finished_race_time = first_finish.race_time_ms
    for index in finish_indices[1:]:
        frame = frames[index]
        if frame.race_time_ms < previous_finished_race_time:
            _fail("race timer regressed across consecutive finished frames")
        if (
            first_finish.end_time_ms > 0
            and frame.end_time_ms > 0
            and frame.end_time_ms != first_finish.end_time_ms
        ):
            _fail("positive EndTime changed across consecutive finished frames")
        previous_finished_race_time = frame.race_time_ms
    results_ui_drift_ms = previous_finished_race_time - first_finish.race_time_ms
    if results_ui_drift_ms > max_results_ui_drift_ms:
        _fail(
            "results UI race timer advanced beyond the configured post-finish drift bound"
        )
    if (
        finish_time_source == "end_time_ms"
        and abs(first_finish.race_time_ms - final_race_time_ms)
        > finish_clock_tolerance_ms
    ):
        _fail(
            "official EndTime and the independently progressed race timer disagree by more "
            f"than {finish_clock_tolerance_ms} ms"
        )
    reward = _finish_reward_audit(
        config, first_finish, frames[finish_indices[1]]
    )

    post_restart_index, post_evidence, post_transition = _confirm_restart(
        frames,
        finish_index,
        start_window_ms=start_window_ms,
        label="post-finish",
    )
    post_frame = frames[post_restart_index]
    post_neutral: list[TelemetryFrame] = []
    for frame in frames[post_restart_index:]:
        if (
            frame.valid
            and frame.race_phase is RacePhase.ACTIVE
            and frame.start_time_ms == post_frame.start_time_ms
        ):
            post_neutral.append(frame)
            if len(post_neutral) == post_restart_neutral_frames:
                break
    if len(post_neutral) < post_restart_neutral_frames:
        _fail("capture ended before the required post-restart neutral window")
    for frame in post_neutral:
        if (
            abs(frame.input_steer) > neutral_tolerance
            or abs(frame.input_gas) > neutral_tolerance
            or abs(frame.input_brake) > neutral_tolerance
        ):
            _fail("accepted game input was non-neutral in the post-restart neutral window")

    active_frames = [frames[index] for index in active_indices]
    max_input = max(
        max(abs(frame.input_steer), abs(frame.input_gas), abs(frame.input_brake))
        for frame in active_frames
    )
    max_speed_mps = max(frame.speed_mps for frame in active_frames)
    if max_input < 0.2 or max_speed_mps < 2.0:
        _fail("active trace lacks corroborating accepted input or vehicle motion")

    result = {
        "schema_version": 1,
        "ok": True,
        "audit_kind": "read_only_manual_finish_validation",
        "capture": {
            "path": str(capture),
            "sha256": capture_sha256,
            "frames": len(frames),
            "sequence_start": frames[0].sequence,
            "sequence_end": frames[-1].sequence,
            "sequence_contiguous": True,
        },
        "identity": {
            "protocol": "v1",
            "session_id": session_id,
            "map_uid_fingerprint": config.progress.expected_map_uid_fingerprint,
            "same_session_and_map_throughout": True,
        },
        "fresh_manual_race": {
            "capture_baseline_line": baseline_index + 1,
            "fresh_start_mode": fresh_start_mode,
            "start_time_advanced_before_drive": start_time_advanced_before_drive,
            "first_active_line": race_start_index + 1,
            "confirmed_line": fresh_index + 1,
            "start_time_ms": race_start_time_ms,
            "confirmation_evidence": list(fresh_evidence),
            "transition_seen": fresh_transition,
            "active_frames_before_finish": len(active_frames),
            "first_active_race_time_ms": active_frames[0].race_time_ms,
            "last_active_race_time_ms": active_frames[-1].race_time_ms,
            "max_speed_mps": max_speed_mps,
            "max_accepted_input_magnitude": max_input,
            "driver_source": "human_asserted; telemetry proves accepted input, not its device",
        },
        "finish": {
            "detected": True,
            "first_finished_line": finish_index + 1,
            "stable_finished_frames": len(finish_indices),
            "finished_flag": True,
            "race_state": first_finish.race_state,
            "race_phase": first_finish.race_phase.name.lower(),
            "final_race_time_ms": final_race_time_ms,
            "finish_time_source": finish_time_source,
            "raw_end_time_ms": first_finish.end_time_ms,
            "progressed_race_time_ms_at_detection": first_finish.race_time_ms,
            "last_consecutive_finished_race_time_ms": previous_finished_race_time,
            "results_ui_race_time_drift_ms": results_ui_drift_ms,
            "results_ui_race_time_drift_bound_ms": max_results_ui_drift_ms,
            "clock_difference_ms": first_finish.race_time_ms - final_race_time_ms,
            "checkpoint_count": first_finish.checkpoint_count,
            "respawns": first_finish.respawns,
        },
        "finish_reward": reward,
        "best_time_checkpoint": _best_time_preview(manifest, final_race_time_ms),
        "shadow_best_time_checkpoint": _shadow_best_time_checkpoint(
            shadow_root,
            capture_sha256=capture_sha256,
            finish_time_ms=final_race_time_ms,
            finish_time_source=finish_time_source,
        ),
        "post_finish_restart": {
            "restart_origin": "external_to_read_only_capture",
            "confirmed_line": post_restart_index + 1,
            "new_start_time_ms": post_frame.start_time_ms,
            "start_time_advanced": post_frame.start_time_ms > first_finish.start_time_ms,
            "confirmation_evidence": list(post_evidence),
            "transition_seen": post_transition,
            "neutral_frames": len(post_neutral),
            "neutral_tolerance": neutral_tolerance,
            "accepted_game_input_neutral": True,
        },
        "data_isolation": {
            "capture_input_opened_read_only": True,
            "bridge_connections": 0,
            "controller_commands": 0,
            "replay_transitions_created": 0,
            "training_samples_created": 0,
            "behavior_cloning_samples_created": 0,
            "imitation_learning_samples_created": 0,
            "policy_updates": 0,
            "policy_checkpoint_writes": 0,
            "only_output_is_validation_metadata": True,
        },
    }
    return result
