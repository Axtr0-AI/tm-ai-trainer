"""PyCharm- and command-line-friendly entry points for setup, diagnostics, and smoke training."""

from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.bridge.client import LegacyTmrlClient, SocketTelemetryClient
from tmrl_speedrun.bridge.pump import TelemetryPump
from tmrl_speedrun.config import ConfigError, ProjectConfig, config_summary, load_config
from tmrl_speedrun.control.base import Controller
from tmrl_speedrun.control.windows import (
    UnsafeInputError,
    VGamepadActuator,
    VGamepadController,
    WindowsActuator,
    WindowsKeyboardController,
    is_trackmania_foreground,
)
from tmrl_speedrun.environment import MockResearchEnvironment, RealtimeTrackmaniaEnvironment
from tmrl_speedrun.episode import RestartConfirmation
from tmrl_speedrun.geometry_build import build_tmrl_train_artifacts
from tmrl_speedrun.hardware import (
    benchmark_torch,
    collect_hardware_info,
    format_hardware_report,
)
from tmrl_speedrun.progress import (
    Centerline,
    OrderedProgressTracker,
    validate_live_map_binding,
)
from tmrl_speedrun.protocol import decode_v1_packet, encode_v1_packet
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.reset_coordinator import (
    ResetBinding,
    ResetCoordinator,
    ResetCoordinatorError,
    RespawnProbeRequest,
)
from tmrl_speedrun.training import (
    LiveTrainingSummary,
    run_live_sac_training,
    run_mock_training,
)
from tmrl_speedrun.training_safety import (
    require_bounded_training_window,
    require_cpu_live_profile_supported,
)
from tmrl_speedrun.types import Action, RacePhase, TelemetryFrame

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str)


def _load(args: argparse.Namespace) -> ProjectConfig:
    return load_config(args.config)


def _new_diagnostic_reset_audit_path(
    output_arg: str | None,
    *,
    operation: str,
) -> Path:
    """Return a unique persistent reset audit path for one live diagnostic run."""

    if not operation or any(character in operation for character in "\\/:"):
        raise ValueError("diagnostic operation must be a simple nonempty name")
    token = f"{time.time_ns()}-{time.monotonic_ns()}"
    if output_arg:
        output = Path(output_arg).resolve()
        candidate = output.with_name(
            f"{output.stem}.{operation}-reset-events-{token}.jsonl"
        )
    else:
        candidate = (
            _PROJECT_ROOT
            / "dist"
            / "diagnostics"
            / operation
            / f"{operation}-{token}"
            / "reset-events.jsonl"
        )
    if candidate.exists():
        raise RuntimeError("generated diagnostic reset audit path already exists")
    return candidate


def _client(config: ProjectConfig) -> SocketTelemetryClient | LegacyTmrlClient:
    if config.bridge.protocol == "v1":
        return SocketTelemetryClient(
            config.bridge.host,
            config.bridge.port,
            connect_timeout_s=config.bridge.connect_timeout_s,
            read_timeout_s=config.bridge.read_timeout_s,
        )
    if config.bridge.protocol == "legacy_tmrl":
        return LegacyTmrlClient(
            config.bridge.host,
            config.bridge.port,
            connect_timeout_s=config.bridge.connect_timeout_s,
            read_timeout_s=config.bridge.read_timeout_s,
        )
    raise ValueError("mock protocol has no TCP telemetry client")


def command_config_check(args: argparse.Namespace) -> int:
    config = _load(args)
    centerline = Centerline.from_csv(config.progress.centerline_path)
    result = {
        "ok": True,
        "config": config_summary(config),
        "centerline": {
            "path": str(Path(config.progress.centerline_path).resolve()),
            "points": len(centerline.points),
            "segments": centerline.segment_count,
            "length_m": centerline.total_length_m,
            "checkpoint_labels": centerline.checkpoint_count,
        },
        "replay_estimated_bytes": ReplayBuffer.estimate_bytes(
            config.replay.capacity,
            MockResearchEnvironment(config, centerline).observation_dim,
            observation_bytes=2 if config.replay.storage_dtype == "float16" else 4,
        ),
    }
    print(_json(result))
    return 0


def command_hardware(args: argparse.Namespace) -> int:
    report = collect_hardware_info()
    print(_json(report) if args.json else format_hardware_report(report))
    return 0


def command_gpu_benchmark(args: argparse.Namespace) -> int:
    report = benchmark_torch(
        device=args.device,
        duration_s=args.seconds,
        warmup_s=args.warmup,
        observation_dim=args.observation_dim,
        hidden_sizes=tuple(args.hidden_sizes),
        training_batch_size=args.batch_size,
    )
    formatted = format_hardware_report(
        {"benchmark": report, "hardware": collect_hardware_info()}
    )
    print(_json(report) if args.json else formatted)
    return 0 if report.get("ok") else 2


def command_protocol_self_test(_args: argparse.Namespace) -> int:
    from tmrl_speedrun.bridge.mock import MockTrackmania

    original = MockTrackmania(seed=42).step(Action(0.25, 0.8, 0.0))
    decoded = decode_v1_packet(encode_v1_packet(original))
    errors = []
    for name in ("sequence", "session_id", "race_time_ms", "gear", "checkpoint_count"):
        if getattr(original, name) != getattr(decoded, name):
            errors.append(name)
    for name in ("position", "velocity", "forward"):
        if not np.allclose(getattr(original, name), getattr(decoded, name), atol=1e-5):
            errors.append(name)
    print(_json({"ok": not errors, "mismatches": errors, "decoded": decoded.as_dict()}))
    return 0 if not errors else 2


def command_telemetry_test(args: argparse.Namespace) -> int:
    config = _load(args)
    client = _client(config)
    output = Path(args.output) if args.output else None
    handle = output.open("w", encoding="utf-8") if output else None
    valid = 0
    invalid = 0
    started = time.perf_counter()
    try:
        client.connect()
        while valid + invalid < args.frames and time.perf_counter() - started < args.seconds:
            frame = client.read()
            if frame.valid:
                valid += 1
            else:
                invalid += 1
            record = frame.as_dict()
            if handle:
                handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            if args.verbose or valid + invalid == 1:
                print(_json(record))
    finally:
        client.close()
        if handle:
            handle.close()
    elapsed = time.perf_counter() - started
    summary = {
        "ok": valid > 0 or (args.allow_heartbeat and invalid > 0),
        "protocol": config.bridge.protocol,
        "endpoint": f"{config.bridge.host}:{config.bridge.port}",
        "valid_frames": valid,
        "heartbeat_frames": invalid,
        "elapsed_s": elapsed,
        "frames_per_s": (valid + invalid) / elapsed if elapsed else 0.0,
        "stream_stats": asdict(client.stats),
        "capture": str(output.resolve()) if output else None,
    }
    print(_json(summary))
    return 0 if summary["ok"] else 2


def command_progress_diagnostic(args: argparse.Namespace) -> int:
    config = _load(args)
    centerline = Centerline.from_csv(config.progress.centerline_path)
    tracker = OrderedProgressTracker(centerline, config.progress)
    samples = max(2, args.samples)
    arcs = np.linspace(0.0, centerline.total_length_m, samples)
    previous = -1.0
    failures: list[dict[str, Any]] = []
    rows = []
    for arc in arcs:
        point, _, checkpoint = centerline.sample(float(arc))
        # Small deterministic displacement ensures projection is not only tested at exact nodes.
        displaced = point + np.asarray((0.25, 0.1, -0.15))
        position = (
            float(displaced[0]),
            float(displaced[1]),
            float(displaced[2]),
        )
        projection = tracker.update(position, checkpoint)
        if projection.arc_length_m + 1e-6 < previous:
            failures.append({"arc": float(arc), "projected": projection.arc_length_m})
        previous = projection.arc_length_m
        rows.append(
            {
                "expected_m": float(arc),
                "projected_m": projection.arc_length_m,
                "error_m": projection.arc_length_m - float(arc),
                "segment": projection.segment_index,
                "checkpoint": projection.checkpoint,
                "off_track": projection.off_track,
            }
        )
    result = {
        "ok": not failures,
        "centerline_length_m": centerline.total_length_m,
        "failures": failures,
        "samples": rows if args.verbose else rows[:3] + rows[-3:],
    }
    print(_json(result))
    return 0 if result["ok"] else 2


def command_map_geometry_build(args: argparse.Namespace) -> int:
    result = build_tmrl_train_artifacts(
        args.construction,
        args.map,
        args.output,
        args.diagnostic_output,
        spacing_m=args.spacing,
    )
    result["artifacts"] = {
        "centerline": str(Path(args.output).resolve()),
        "diagnostic": str(Path(args.diagnostic_output).resolve()),
    }
    print(_json(result))
    return 0


def command_mock_rollout(args: argparse.Namespace) -> int:
    config = _load(args)
    environment = MockResearchEnvironment(config)
    rng = np.random.default_rng(config.experiment.seed)
    reset = environment.reset()
    totals: dict[str, float] = {}
    total_reward = 0.0
    episodes = 1
    max_progress = reset.projection.arc_length_m
    for _ in range(args.steps):
        # Diagnostic random actions are not a driving policy and never enter serious training.
        action = Action(float(rng.uniform(-1, 1)), float(rng.uniform()), float(rng.uniform()))
        result = environment.step(action)
        total_reward += result.reward
        max_progress = max(max_progress, result.projection.max_arc_length_m)
        for name, value in result.reward_components.items():
            totals[name] = totals.get(name, 0.0) + value
        if result.terminated or result.truncated:
            environment.reset()
            episodes += 1
    print(
        _json(
            {
                "ok": True,
                "steps": args.steps,
                "episodes": episodes,
                "observation_dim": environment.observation_dim,
                "total_reward": total_reward,
                "reward_components": totals,
                "max_progress_m": max_progress,
            }
        )
    )
    return 0


def command_mock_train(args: argparse.Namespace) -> int:
    config = _load(args)
    summary = run_mock_training(
        config,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        replay_capacity=args.replay_capacity,
    )
    result = asdict(summary)
    result["ok"] = summary.training_updates > 0 and summary.actor_parameter_change_l1 > 0
    print(_json(result))
    return 0 if result["ok"] else 2


def _require_live_ack(args: argparse.Namespace) -> None:
    if not args.live or not args.local_private_only:
        raise ValueError(
            "live input requires both --live and --local-private-only; focus a local Trackmania map"
        )


_DEFAULT_CONTROLLER_STEERING_LEVEL = 0.35
_DEFAULT_CONTROLLER_PEDAL_LEVEL = 0.35
_INPUT_ACTIVATION_MIN = 0.03
_BRAKE_ACTIVATION_MIN = 0.5
_FOREGROUND_POLL_INTERVAL_S = 0.05
_RESPAWN_CAPTURE_MAX_FRAMES = 512

_KEYBOARD_DIAGNOSTIC_PATTERN = (
    Action(0.0, 1.0, 0.0),
    Action(-1.0, 0.0, 0.0),
    Action(1.0, 0.0, 0.0),
    Action(0.0, 0.0, 1.0),
    Action.neutral(),
)


def _controller_diagnostic_pattern(
    steering_level: float,
    pedal_level: float,
    *,
    independent_pedals: bool = False,
) -> tuple[Action, ...]:
    pattern: tuple[Action, ...] = (
        Action(-steering_level, 0.0, 0.0),
        Action.neutral(),
        Action(steering_level, 0.0, 0.0),
        Action.neutral(),
        Action(0.0, pedal_level, 0.0),
        Action.neutral(),
        Action(0.0, 0.0, pedal_level),
        Action.neutral(),
    )
    if independent_pedals:
        pattern += (Action(0.0, pedal_level, pedal_level), Action.neutral())
    return pattern


def _require_loopback_telemetry(
    config: ProjectConfig, *, operation: str = "controller-test"
) -> None:
    host = config.bridge.host.strip().lower()
    if host == "localhost":
        return
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = False
    if not is_loopback:
        raise ValueError(
            f"{operation} requires a loopback telemetry host for local/private operation"
        )


def _telemetry_input(frame: TelemetryFrame) -> dict[str, float]:
    return {
        "steering": float(frame.input_steer),
        "throttle": float(frame.input_gas),
        "brake": float(frame.input_brake),
    }


def _telemetry_matches_action(
    frame: TelemetryFrame,
    expected: Action,
    tolerance: float,
) -> bool:
    # Trackmania applies its own controller deadzones and response curve before exposing input
    # telemetry, so an exact comparison with the XInput value sent by vgamepad is not meaningful.
    # A diagnostic acknowledgement proves direction/activation on the requested channel and
    # independently requires every non-requested channel to remain neutral.
    # The strict active comparison keeps the active and neutral bands disjoint, including at
    # the tolerance boundary, so a queued neutral frame cannot acknowledge the next pulse.
    activation_threshold = max(_INPUT_ACTIVATION_MIN, tolerance)
    if expected.steering < 0.0:
        steering_ok = frame.input_steer < -activation_threshold
    elif expected.steering > 0.0:
        steering_ok = frame.input_steer > activation_threshold
    else:
        steering_ok = abs(frame.input_steer) <= tolerance

    if expected.throttle > 0.0:
        throttle_ok = frame.input_gas > activation_threshold
    else:
        throttle_ok = abs(frame.input_gas) <= tolerance

    if expected.brake > 0.0:
        # Both supported bridges encode Trackmania's InputIsBraking state as a float in the
        # wire format. It is an activation bit, not the analog XInput trigger magnitude.
        brake_ok = frame.input_brake >= _BRAKE_ACTIVATION_MIN
    else:
        brake_ok = abs(frame.input_brake) <= tolerance
    return steering_ok and throttle_ok and brake_ok


def _wait_for_telemetry_action(
    client: SocketTelemetryClient | LegacyTmrlClient,
    expected: Action,
    *,
    timeout_s: float,
    tolerance: float,
    read_poll_s: float = _FOREGROUND_POLL_INTERVAL_S,
    foreground_check: Callable[[], bool] | None = None,
    on_focus_loss: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[TelemetryFrame, int, float]:
    started = clock()
    deadline = started + timeout_s
    frames_seen = 0
    last_frame: TelemetryFrame | None = None
    while True:
        remaining = deadline - clock()
        if remaining <= 0.0:
            break
        _abort_if_focus_lost(foreground_check, on_focus_loss)
        client.set_read_timeout(min(read_poll_s, remaining))
        try:
            frame = client.read()
        except TimeoutError:
            continue
        _abort_if_focus_lost(foreground_check, on_focus_loss)
        if not frame.valid:
            continue
        frames_seen += 1
        last_frame = frame
        observed_at = clock()
        if observed_at >= deadline:
            break
        if _telemetry_matches_action(frame, expected, tolerance):
            return frame, frames_seen, observed_at - started

    expected_values = {
        "steering": expected.steering,
        "throttle": expected.throttle,
        "brake": expected.brake,
    }
    observed = _telemetry_input(last_frame) if last_frame is not None else None
    raise TimeoutError(
        f"telemetry did not observe action {expected_values} within {timeout_s:.3f}s; "
        f"last observed input was {observed}"
    )


def _observe_neutral_settle(
    client: SocketTelemetryClient | LegacyTmrlClient,
    *,
    duration_s: float,
    tolerance: float,
    read_poll_s: float = _FOREGROUND_POLL_INTERVAL_S,
    foreground_check: Callable[[], bool] | None = None,
    on_focus_loss: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> TelemetryFrame:
    """Require continuously neutral valid telemetry during a post-connect settle window."""

    deadline = clock() + duration_s
    last_frame: TelemetryFrame | None = None
    while True:
        remaining = deadline - clock()
        if remaining <= 0.0:
            break
        _abort_if_focus_lost(foreground_check, on_focus_loss)
        client.set_read_timeout(min(read_poll_s, remaining))
        try:
            frame = client.read()
        except TimeoutError:
            continue
        _abort_if_focus_lost(foreground_check, on_focus_loss)
        if not frame.valid:
            continue
        if not _telemetry_matches_action(frame, Action.neutral(), tolerance):
            raise RuntimeError(
                "controller was not neutral during post-connect settle; "
                f"observed input was {_telemetry_input(frame)}"
            )
        last_frame = frame

    if last_frame is None:
        raise TimeoutError(
            "post-connect neutral settle completed without a valid telemetry frame"
        )
    return last_frame


def _abort_if_focus_lost(
    foreground_check: Callable[[], bool] | None,
    on_focus_loss: Callable[[], None] | None,
) -> None:
    if foreground_check is None or foreground_check():
        return
    if on_focus_loss is not None:
        on_focus_loss()
    raise UnsafeInputError(
        "aborting controller-test because Trackmania lost foreground focus"
    )


def _hold_with_foreground_guard(
    duration_s: float,
    *,
    foreground_check: Callable[[], bool],
    on_focus_loss: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], None] | None = None,
) -> None:
    deadline = clock() + duration_s
    sleep = sleeper or time.sleep
    while True:
        _abort_if_focus_lost(foreground_check, on_focus_loss)
        remaining = deadline - clock()
        if remaining <= 0.0:
            return
        sleep(min(_FOREGROUND_POLL_INTERVAL_S, remaining))


def _neutralize_and_close(device: Any) -> None:
    try:
        device.neutral()
    finally:
        device.close()


def _connect_with_retry(
    client: SocketTelemetryClient | LegacyTmrlClient,
    *,
    timeout_s: float,
) -> None:
    """Keep a pre-created controller neutral while Trackmania/Openplanet starts."""

    deadline = time.monotonic() + timeout_s
    last_error: OSError | None = None
    while True:
        try:
            client.connect()
            return
        except OSError as exc:
            last_error = exc
            client.close()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            assert last_error is not None
            raise last_error
        time.sleep(min(0.25, remaining))


def command_controller_test(args: argparse.Namespace) -> int:
    _require_live_ack(args)
    config = _load(args)
    _require_loopback_telemetry(config)
    if config.bridge.protocol not in {"v1", "legacy_tmrl"}:
        raise ValueError("controller-test requires v1 or legacy_tmrl live telemetry")
    if not config.action.require_trackmania_foreground:
        raise ValueError(
            "controller-test requires action.require_trackmania_foreground=true"
        )

    hold_seconds = float(args.hold_seconds)
    settle_seconds = float(getattr(args, "settle_seconds", 1.0))
    startup_timeout_s = float(getattr(args, "startup_timeout", 2.0))
    timeout_s = float(getattr(args, "timeout", 1.0))
    tolerance = float(getattr(args, "tolerance", 0.08))
    steering_level = float(
        getattr(args, "steering_level", _DEFAULT_CONTROLLER_STEERING_LEVEL)
    )
    pedal_level = float(
        getattr(args, "pedal_level", _DEFAULT_CONTROLLER_PEDAL_LEVEL)
    )
    backend = str(getattr(args, "backend", "vgamepad"))
    if backend not in {"vgamepad", "keyboard"}:
        raise ValueError("--backend must be vgamepad or keyboard")
    if not 0.0 <= hold_seconds <= 2.0:
        raise ValueError("--hold-seconds must be in [0, 2]")
    if not 0.0 <= settle_seconds <= 5.0:
        raise ValueError("--settle-seconds must be in [0, 5]")
    if not 0.05 <= startup_timeout_s <= 300.0:
        raise ValueError("--startup-timeout must be in [0.05, 300]")
    if not 0.05 <= timeout_s <= 2.0:
        raise ValueError("--timeout must be in [0.05, 2]")
    if not 0.001 <= tolerance <= 0.25:
        raise ValueError("--tolerance must be in [0.001, 0.25]")
    if not 0.2 <= steering_level <= 1.0:
        raise ValueError("--steering-level must be in [0.2, 1.0]")
    if not 0.2 <= pedal_level <= 1.0:
        raise ValueError("--pedal-level must be in [0.2, 1.0]")

    client = _client(config)
    # Short, dynamically shortened reads bound focus-loss response time and cannot outlive an
    # acknowledgement deadline. The clients retain partial TCP packets across poll timeouts.
    read_poll_s = min(
        client.read_timeout_s,
        timeout_s,
        _FOREGROUND_POLL_INTERVAL_S,
    )
    client.set_read_timeout(read_poll_s)
    controller: Controller | None = None
    actuator: WindowsActuator | None = None
    baseline: TelemetryFrame | None = None
    acknowledgements: list[dict[str, Any]] = []
    try:
        if backend == "vgamepad":
            controller = VGamepadController(
                require_trackmania_foreground=config.action.require_trackmania_foreground,
                pedal_semantics=config.action.controller_pedal_semantics,
            )
            actuator = VGamepadActuator(
                controller,
                restart_key=config.action.restart_key,
                restart_hold_ms=config.action.restart_hold_ms,
                require_trackmania_foreground=config.action.require_trackmania_foreground,
            )
            pattern = _controller_diagnostic_pattern(
                steering_level,
                pedal_level,
                independent_pedals=(
                    config.action.controller_pedal_semantics == "independent_pedals_v2"
                ),
            )
        else:
            controller = WindowsKeyboardController(
                require_trackmania_foreground=config.action.require_trackmania_foreground,
                pedal_semantics=config.action.controller_pedal_semantics,
            )
            actuator = WindowsActuator(
                controller,
                restart_key=config.action.restart_key,
                restart_hold_ms=config.action.restart_hold_ms,
                require_trackmania_foreground=config.action.require_trackmania_foreground,
            )
            pattern = _KEYBOARD_DIAGNOSTIC_PATTERN
            if config.action.controller_pedal_semantics == "independent_pedals_v2":
                pattern += (Action(0.0, 1.0, 1.0), Action.neutral())
        _connect_with_retry(client, timeout_s=startup_timeout_s)
        focus_check = is_trackmania_foreground
        on_focus_loss = actuator.neutral
        baseline, _, _ = _wait_for_telemetry_action(
            client,
            Action.neutral(),
            timeout_s=startup_timeout_s,
            tolerance=tolerance,
            read_poll_s=read_poll_s,
            foreground_check=focus_check,
            on_focus_loss=on_focus_loss,
        )
        if settle_seconds:
            baseline = _observe_neutral_settle(
                client,
                duration_s=settle_seconds,
                tolerance=tolerance,
                read_poll_s=read_poll_s,
                foreground_check=focus_check,
                on_focus_loss=on_focus_loss,
            )
        map_identity = None
        if config.bridge.protocol == "v1":
            centerline = Centerline.from_csv(config.progress.centerline_path)
            map_identity = validate_live_map_binding(
                config.progress,
                centerline,
                baseline.map_uid_fingerprint,
            )
        for action in pattern:
            actuator.apply(action)
            observed, frames_seen, latency_s = _wait_for_telemetry_action(
                client,
                action,
                timeout_s=timeout_s,
                tolerance=tolerance,
                read_poll_s=read_poll_s,
                foreground_check=focus_check,
                on_focus_loss=on_focus_loss,
            )
            acknowledgements.append(
                {
                    "expected": {
                        "steering": action.steering,
                        "throttle": action.throttle,
                        "brake": action.brake,
                    },
                    "observed": _telemetry_input(observed),
                    "sequence": observed.sequence,
                    "latency_ms": latency_s * 1000.0,
                    "frames_examined": frames_seen,
                }
            )
            if hold_seconds:
                _hold_with_foreground_guard(
                    hold_seconds,
                    foreground_check=focus_check,
                    on_focus_loss=on_focus_loss,
                )
    finally:
        try:
            if actuator is not None:
                _neutralize_and_close(actuator)
            elif controller is not None:
                _neutralize_and_close(controller)
        finally:
            client.close()
    assert baseline is not None  # successful completion necessarily observed the neutral preflight
    print(
        _json(
            {
                "ok": True,
                "backend": backend,
                "protocol": config.bridge.protocol,
                "endpoint": f"{config.bridge.host}:{config.bridge.port}",
                "levels": {
                    "steering": steering_level if backend == "vgamepad" else 1.0,
                    "pedal": pedal_level if backend == "vgamepad" else 1.0,
                },
                "baseline": _telemetry_input(baseline),
                "map_identity": asdict(map_identity) if map_identity is not None else None,
                "patterns": len(acknowledgements),
                "acknowledgements": acknowledgements,
                "neutralized": True,
            }
        )
    )
    return 0


class _FirstRestartSuppressionActuator:
    """Diagnostic-only actuator that safely suppresses exactly request one.

    The suppressed call still neutralizes and executes the delegate's exact foreground guard.
    Every later call uses the unmodified production restart path. This wrapper is constructed
    only by the explicitly acknowledged ``reset-test`` retry probe.
    """

    def __init__(self, delegate: WindowsActuator) -> None:
        self._delegate = delegate
        self._restart_requests: list[dict[str, Any]] = []

    @property
    def restart_requests(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self._restart_requests]

    @property
    def finish_results_key(self) -> str:
        return self._delegate.finish_results_key

    def apply(self, action: Action) -> None:
        self._delegate.apply(action)

    def neutral(self) -> None:
        self._delegate.neutral()

    def ensure_safe(self) -> None:
        self._delegate.ensure_safe()

    def request_restart(self) -> None:
        request_number = len(self._restart_requests) + 1
        record: dict[str, Any] = {
            "request": request_number,
            "status": "pending",
            "delivered": False,
            "suppressed": False,
            "failure_type": None,
            "failure_message": None,
        }
        self._restart_requests.append(record)
        try:
            if request_number == 1:
                self._delegate.neutral()
                self._delegate.ensure_safe()
                record["status"] = "intentionally_suppressed_after_safety_check"
                record["suppressed"] = True
                return
            self._delegate.request_restart()
            record["status"] = "delivered"
            record["delivered"] = True
        except BaseException as exc:
            record["status"] = (
                "safety_rejected" if request_number == 1 else "delivery_failed"
            )
            record["failure_type"] = type(exc).__name__
            record["failure_message"] = str(exc)
            raise

    def request_finish_results_fallback(self) -> None:
        self._delegate.request_finish_results_fallback()

    def close(self) -> None:
        self._delegate.close()


def _wait_for_post_reset_neutral(
    pump: TelemetryPump,
    environment: RealtimeTrackmaniaEnvironment,
    confirmed: TelemetryFrame,
    *,
    timeout_s: float,
    tolerance: float = 0.08,
) -> TelemetryFrame:
    """Capture a later rich neutral frame while continuously enforcing focus safety."""

    environment.neutral()
    deadline = time.monotonic() + timeout_s
    after_ns = confirmed.received_monotonic_ns
    last_frame: TelemetryFrame | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        environment.ensure_safe()
        try:
            frame = pump.wait_for_frame(
                after_received_ns=after_ns,
                valid_only=True,
                timeout_s=min(_FOREGROUND_POLL_INTERVAL_S, remaining),
            )
        except TimeoutError:
            continue
        environment.ensure_safe()
        after_ns = frame.received_monotonic_ns
        last_frame = frame
        if frame.session_id != confirmed.session_id:
            raise RuntimeError("bridge session changed during post-reset neutral capture")
        if frame.map_uid_fingerprint != confirmed.map_uid_fingerprint:
            raise RuntimeError("map changed during post-reset neutral capture")
        if _telemetry_matches_action(frame, Action.neutral(), tolerance):
            return frame

    observed = _telemetry_input(last_frame) if last_frame is not None else None
    raise TimeoutError(
        "post-reset rich telemetry did not confirm a neutral controller within "
        f"{timeout_s:.3f}s; last observed input was {observed}"
    )


def command_reset_test(args: argparse.Namespace) -> int:
    _require_live_ack(args)
    config = _load(args)
    _require_loopback_telemetry(config, operation="reset-test")
    if config.bridge.protocol != "v1":
        raise ValueError("reset-test requires rich v1 telemetry for confirmed lifecycle resets")
    if not config.action.require_trackmania_foreground:
        raise ValueError("reset-test requires action.require_trackmania_foreground=true")
    cycles = int(args.cycles)
    if not 1 <= cycles <= 100:
        raise ValueError("--cycles must be in [1, 100]")
    timeout_s = float(args.timeout)
    if not 0.1 <= timeout_s <= 120.0:
        raise ValueError("--timeout must be in [0.1, 120]")
    prove_retry = bool(getattr(args, "prove_retry_second_send", False))
    acknowledge_suppression = bool(
        getattr(args, "acknowledge_first_restart_suppression", False)
    )
    if prove_retry != acknowledge_suppression:
        raise ValueError(
            "the retry fault-injection probe requires both --prove-retry-second-send and "
            "--acknowledge-first-restart-suppression"
        )
    if prove_retry and cycles != 1:
        raise ValueError("the retry fault-injection probe requires --cycles 1")
    if prove_retry and not getattr(args, "output", None):
        raise ValueError("the retry fault-injection probe requires --output")
    reset_audit_path = _new_diagnostic_reset_audit_path(
        getattr(args, "output", None),
        operation="reset-test",
    )
    client = _client(config)
    pump = TelemetryPump(client, reconnect_delay_s=config.bridge.reconnect_delay_s)
    controller: VGamepadController | None = None
    environment: RealtimeTrackmaniaEnvironment | None = None
    try:
        controller = VGamepadController(
            require_trackmania_foreground=config.action.require_trackmania_foreground,
            pedal_semantics=config.action.controller_pedal_semantics,
        )
        physical_actuator = WindowsActuator(
            controller,
            restart_key=config.action.restart_key,
            restart_hold_ms=config.action.restart_hold_ms,
            require_trackmania_foreground=config.action.require_trackmania_foreground,
        )
        retry_probe_actuator = (
            _FirstRestartSuppressionActuator(physical_actuator) if prove_retry else None
        )
        actuator = retry_probe_actuator or physical_actuator
        environment = RealtimeTrackmaniaEnvironment(
            config,
            pump,
            actuator,
            reset_audit_path=reset_audit_path,
        )
        before = environment.reset(perform_restart=False, timeout_s=timeout_s)
        map_identity = validate_live_map_binding(
            config.progress,
            environment.centerline,
            before.frame.map_uid_fingerprint,
        )
        if prove_retry and (
            before.frame.finished or before.frame.race_phase.name.lower() != "active"
        ):
            raise RuntimeError(
                "the retry fault-injection probe must start from a valid active-race frame; "
                "it does not automate or claim to reproduce the finished-results UI"
            )
        current = before
        cycle_records: list[dict[str, Any]] = []
        post_reset_neutral: dict[str, Any] | None = None
        retry_probe_result: dict[str, Any] | None = None
        for cycle in range(1, cycles + 1):
            after = environment.reset(
                perform_restart=True,
                timeout_s=timeout_s,
                restart_intent="reset_test",
            )
            reset_attempts = list(environment.last_reset_attempts)
            if prove_retry:
                statuses = [attempt.get("status") for attempt in reset_attempts]
                if statuses != ["confirmation_timeout", "confirmed"]:
                    raise RuntimeError(
                        "retry probe did not exercise exactly one timed-out request followed "
                        f"by one confirmed request; observed statuses were {statuses}"
                    )
                assert retry_probe_actuator is not None
                actuator_requests = retry_probe_actuator.restart_requests
                if (
                    len(actuator_requests) != 2
                    or not actuator_requests[0]["suppressed"]
                    or actuator_requests[0]["delivered"]
                    or not actuator_requests[1]["delivered"]
                ):
                    raise RuntimeError(
                        "retry probe actuator did not suppress only request one and deliver "
                        "request two"
                    )
                neutral_frame = _wait_for_post_reset_neutral(
                    pump,
                    environment,
                    after.frame,
                    timeout_s=min(timeout_s, 2.0),
                )
                post_reset_neutral = {
                    "confirmed": True,
                    "sequence": neutral_frame.sequence,
                    "received_monotonic_ns": neutral_frame.received_monotonic_ns,
                    "input": _telemetry_input(neutral_frame),
                    "frame": neutral_frame.as_dict(),
                }
                first_trace = reset_attempts[0].get("trace", [])
                invalid_v1_heartbeats = sum(
                    1
                    for record in first_trace
                    if record.get("protocol") == "v1" and record.get("valid") is False
                )
                retry_probe_result = {
                    "enabled": True,
                    "fault_injection": "suppress_only_restart_request_1",
                    "actuator_requests": actuator_requests,
                    "invalid_v1_heartbeats_observed_during_attempt_1": (
                        invalid_v1_heartbeats
                    ),
                    "invalid_v1_retry_gate_observed": invalid_v1_heartbeats > 0,
                    "started_from_active_race": True,
                    "finished_results_ui_reproduced": False,
                    "scope": (
                        "proves the production second-send control flow from an active race; "
                        "it does not reproduce or claim the finished-results UI. Invalid v1 "
                        "packets, if any, are reported separately without inferring UI state"
                    ),
                }
            cycle_records.append(
                {
                    "cycle": cycle,
                    "map_uid_fingerprint": after.frame.map_uid_fingerprint,
                    "before_sequence": current.frame.sequence,
                    "after_sequence": after.frame.sequence,
                    "before_race_time_ms": current.frame.race_time_ms,
                    "after_race_time_ms": after.frame.race_time_ms,
                    "before_start_time_ms": current.frame.start_time_ms,
                    "after_start_time_ms": after.frame.start_time_ms,
                    "before_race_phase": current.frame.race_phase.name.lower(),
                    "after_race_phase": after.frame.race_phase.name.lower(),
                    "before_checkpoint_count": current.frame.checkpoint_count,
                    "after_checkpoint_count": after.frame.checkpoint_count,
                    "before_respawns": current.frame.respawns,
                    "after_respawns": after.frame.respawns,
                    "reset_evidence": list(environment.last_reset_evidence),
                    "reset_trace": list(environment.last_reset_trace),
                    "reset_attempts": reset_attempts,
                }
            )
            current = after
        result = {
            "ok": True,
            "cycles_requested": cycles,
            "cycles_confirmed": len(cycle_records),
            "cycles": cycle_records,
            "map_uid_fingerprint": after.frame.map_uid_fingerprint,
            "map_identity": asdict(map_identity),
            "before_race_time_ms": before.frame.race_time_ms,
            "after_race_time_ms": after.frame.race_time_ms,
            "before_sequence": before.frame.sequence,
            "after_sequence": after.frame.sequence,
            "before_start_time_ms": before.frame.start_time_ms,
            "after_start_time_ms": after.frame.start_time_ms,
            "before_race_phase": before.frame.race_phase.name.lower(),
            "after_race_phase": after.frame.race_phase.name.lower(),
            "before_checkpoint_count": before.frame.checkpoint_count,
            "after_checkpoint_count": after.frame.checkpoint_count,
            "before_respawns": before.frame.respawns,
            "after_respawns": after.frame.respawns,
            "reset_evidence": list(environment.last_reset_evidence),
            "reset_trace": list(environment.last_reset_trace),
            "position": after.frame.position,
            "diagnostic_only": True,
            "training_or_replay_writes": False,
            "retry_second_send_probe": retry_probe_result,
            "post_reset_neutral": post_reset_neutral,
            "reset_audit_path": str(reset_audit_path),
        }
    finally:
        if environment is not None:
            environment.close()
        elif controller is not None:
            try:
                controller.close()
            finally:
                client.close()
        else:
            client.close()
    output_arg = getattr(args, "output", None)
    if output_arg:
        output = Path(output_arg).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        result["artifact"] = str(output)
        output.write_text(_json(result) + "\n", encoding="utf-8")
        print(
            _json(
                {
                    "ok": result["ok"],
                    "artifact": str(output),
                    "cycles_requested": result["cycles_requested"],
                    "cycles_confirmed": result["cycles_confirmed"],
                    "map_uid_fingerprint": result["map_uid_fingerprint"],
                    "reset_audit_path": result["reset_audit_path"],
                }
            )
        )
    else:
        print(_json(result))
    return 0


@dataclass(frozen=True, slots=True)
class _BackspaceProbeResult:
    frame: TelemetryFrame
    trace: list[dict[str, Any]]
    reset_confirmation_evidence: tuple[str, ...]
    classification: str
    respawn_applicable: bool
    reset_confirmation_accepted: bool


def _capture_confirmed_respawn(
    pump: TelemetryPump,
    actuator: WindowsActuator,
    baseline: TelemetryFrame,
    *,
    reset_coordinator: ResetCoordinator,
    probe_request: RespawnProbeRequest,
    timeout_s: float,
    max_frames: int,
    respawn_applicable: bool = True,
) -> _BackspaceProbeResult:
    """Classify one Backspace using the map's checkpoint topology.

    With intermediate checkpoints, the command is accepted only after the counter advances by
    exactly one and a later active frame advances the timer without changing StartTime. On a
    checkpointless map, Trackmania treats Backspace before the first checkpoint as give-up, so
    acceptance instead requires ``RestartConfirmation`` to prove a genuine new-race lifecycle.
    Both paths fail closed on bridge-session or map-identity drift.
    """

    if baseline.protocol != "v1" or not baseline.valid:
        raise ValueError("respawn confirmation requires a valid rich v1 baseline")
    if baseline.map_uid_fingerprint == 0:
        raise ValueError("respawn confirmation requires a nonzero map UID fingerprint")
    if timeout_s <= 0.0:
        raise ValueError("respawn timeout must be positive")
    if max_frames < 2:
        raise ValueError("respawn capture requires at least two frames")
    if (
        probe_request.binding.session_id != baseline.session_id
        or probe_request.binding.map_fingerprint != baseline.map_uid_fingerprint
        or probe_request.binding.start_time_ms != baseline.start_time_ms
        or probe_request.baseline_respawns != baseline.respawns
        or probe_request.respawn_applicable is not respawn_applicable
    ):
        raise ValueError("respawn probe request does not match its telemetry baseline")

    def current_binding(frame: TelemetryFrame) -> ResetBinding:
        snapshot = pump.latest_with_generation
        generation = frame.receive_generation
        if (
            type(generation) is not int
            or generation <= 0
            or not snapshot.frame_is_current
            or generation != snapshot.connection_generation
        ):
            raise ResetCoordinatorError(
                "frame receive generation does not match the current telemetry connection"
            )
        return ResetBinding(
            session_id=frame.session_id,
            map_fingerprint=frame.map_uid_fingerprint,
            episode_id=probe_request.binding.episode_id,
            telemetry_generation=generation,
            start_time_ms=frame.start_time_ms,
        )

    restart_confirmation = RestartConfirmation(baseline)
    trace: list[dict[str, Any]] = []
    increment_frame: TelemetryFrame | None = None
    after_received_ns = baseline.received_monotonic_ns
    deadline = time.monotonic() + timeout_s

    command = reset_coordinator.begin_respawn_probe(probe_request)
    try:
        # Keep the shared gamepad neutral, re-run the exact foreground safety gate, then
        # re-read telemetry at the physical-input boundary.  The baseline may have been
        # current when the probe was requested but become stale while the foreground gate
        # ran; never let that race put Backspace into a loading, finished, or newer race.
        actuator.neutral()
        actuator.ensure_safe()

        latest = getattr(pump, "latest", None)
        if not isinstance(latest, TelemetryFrame):
            raise ResetCoordinatorError(
                "latest telemetry is unavailable immediately before diagnostic Backspace"
            )
        latest_binding = current_binding(latest)
        if latest_binding != probe_request.binding:
            raise ResetCoordinatorError(
                "respawn probe identity became stale before diagnostic Backspace"
            )
        same_active_lifecycle = (
            latest.protocol == "v1"
            and latest.valid
            and latest.race_phase is RacePhase.ACTIVE
            and not latest.finished
            and latest.sequence >= baseline.sequence
            and latest.received_monotonic_ns >= baseline.received_monotonic_ns
            and latest.race_time_ms >= baseline.race_time_ms
            and latest.respawns == baseline.respawns
        )
        if not same_active_lifecycle:
            raise ResetCoordinatorError(
                "respawn probe lifecycle changed before diagnostic Backspace"
            )

        # Authorization is durable and immediately precedes the only physical input.
        reset_coordinator.authorize_respawn_probe(
            command,
            current_binding=latest_binding,
        )
        actuator.request_restart()
        reset_coordinator.record_respawn_probe_sent(command)

        while len(trace) < max_frames:
            actuator.ensure_safe()
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            try:
                frame = pump.wait_for_frame(
                    after_received_ns=after_received_ns,
                    valid_only=False,
                    timeout_s=min(remaining, _FOREGROUND_POLL_INTERVAL_S),
                )
            except TimeoutError:
                continue
            after_received_ns = frame.received_monotonic_ns

            if frame.session_id != baseline.session_id:
                raise RuntimeError("bridge/map session changed during the respawn probe")
            generation = getattr(pump, "connection_count", None)
            if generation != probe_request.binding.telemetry_generation:
                raise ResetCoordinatorError(
                    "telemetry connection generation changed during the respawn probe"
                )
            if frame.valid:
                if frame.map_uid_fingerprint != baseline.map_uid_fingerprint:
                    raise RuntimeError("map UID fingerprint changed during the respawn probe")
                reset_coordinator.validate_respawn_probe_binding(
                    command,
                    current_binding=current_binding(frame),
                )
            if (
                respawn_applicable
                and frame.valid
                and frame.start_time_ms != baseline.start_time_ms
            ):
                raise RuntimeError(
                    "StartTime changed during the respawn probe; observed a race restart, "
                    "not a same-race respawn"
                )
            if (
                respawn_applicable
                and frame.valid
                and frame.respawns > baseline.respawns + 1
            ):
                raise RuntimeError(
                    "respawn counter advanced more than once after one Backspace command"
                )
            if (
                not respawn_applicable
                and frame.valid
                and frame.start_time_ms < baseline.start_time_ms
            ):
                raise RuntimeError(
                    "StartTime regressed during the checkpointless Backspace probe"
                )

            accepted_restart = restart_confirmation.observe(frame)
            record = frame.as_dict()
            record["restart_confirmation_accepted"] = accepted_restart is not None
            trace.append(record)
            if accepted_restart is not None and respawn_applicable:
                raise RuntimeError("ResetConfirmation incorrectly accepted respawn telemetry")

            if accepted_restart is not None:
                required_evidence = {
                    "start_time_advanced",
                    "active_timer_progressed",
                    "effective_spawned",
                }
                if not required_evidence.issubset(restart_confirmation.evidence):
                    missing = sorted(required_evidence - set(restart_confirmation.evidence))
                    raise RuntimeError(
                        "checkpointless Backspace lacked genuine new-race evidence: "
                        + ", ".join(missing)
                    )
                classification = "restart_before_first_checkpoint"
                reset_coordinator.confirm_respawn_probe(
                    command,
                    observed_start_time_ms=accepted_restart.start_time_ms,
                    observed_respawns=accepted_restart.respawns,
                    classification=classification,
                )
                return _BackspaceProbeResult(
                    frame=accepted_restart,
                    trace=trace,
                    reset_confirmation_evidence=restart_confirmation.evidence,
                    classification=classification,
                    respawn_applicable=False,
                    reset_confirmation_accepted=True,
                )

            if not frame.valid or frame.respawns != baseline.respawns + 1:
                continue
            if increment_frame is None:
                increment_frame = frame
                continue
            stable_active = (
                frame.race_phase.name.lower() == "active"
                and frame.sequence != increment_frame.sequence
                and frame.respawns == increment_frame.respawns
                and frame.start_time_ms == increment_frame.start_time_ms
                and frame.race_time_ms > increment_frame.race_time_ms
            )
            if stable_active:
                reset_coordinator.confirm_respawn_probe(
                    command,
                    observed_start_time_ms=frame.start_time_ms,
                    observed_respawns=frame.respawns,
                    classification="respawn",
                )
                return _BackspaceProbeResult(
                    frame=frame,
                    trace=trace,
                    reset_confirmation_evidence=restart_confirmation.evidence,
                    classification="respawn",
                    respawn_applicable=True,
                    reset_confirmation_accepted=False,
                )

        evidence = ", ".join(restart_confirmation.evidence) or "none"
        if len(trace) >= max_frames:
            detail = f"capture reached its {max_frames}-frame bound"
        else:
            detail = f"capture reached its {timeout_s:.3f}s timeout"
        expected = (
            "one counter increment and a later same-race active timer frame"
            if respawn_applicable
            else "a genuine new-race lifecycle before the first checkpoint"
        )
        raise TimeoutError(
            f"Backspace was not confirmed by {expected}; {detail}; "
            f"reset markers: {evidence}"
        )
    except BaseException as exc:
        if reset_coordinator.active_respawn_probe is command:
            reset_coordinator.fail_respawn_probe(
                command,
                result="respawn_probe_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        raise


def command_respawn_test(args: argparse.Namespace) -> int:
    """Classify Backspace by map topology, then prove Delete starts a fresh race."""

    _require_live_ack(args)
    config = _load(args)
    _require_loopback_telemetry(config, operation="respawn-test")
    if config.bridge.protocol != "v1":
        raise ValueError("respawn-test requires rich v1 telemetry")
    if not config.action.require_trackmania_foreground:
        raise ValueError("respawn-test requires action.require_trackmania_foreground=true")
    if config.action.restart_key.casefold() != "delete":
        raise ValueError("respawn-test requires action.restart_key='delete'")
    timeout_s = float(args.timeout)
    if not 0.1 <= timeout_s <= 120.0:
        raise ValueError("--timeout must be in [0.1, 120]")
    max_frames = int(args.max_frames)
    if not 2 <= max_frames <= 4096:
        raise ValueError("--max-frames must be in [2, 4096]")
    reset_audit_path = _new_diagnostic_reset_audit_path(
        getattr(args, "output", None),
        operation="respawn-test",
    )

    client = _client(config)
    pump = TelemetryPump(client, reconnect_delay_s=config.bridge.reconnect_delay_s)
    controller: VGamepadController | None = None
    environment: RealtimeTrackmaniaEnvironment | None = None
    try:
        controller = VGamepadController(
            require_trackmania_foreground=config.action.require_trackmania_foreground,
            pedal_semantics=config.action.controller_pedal_semantics,
        )
        restart_actuator = WindowsActuator(
            controller,
            restart_key=config.action.restart_key,
            restart_hold_ms=config.action.restart_hold_ms,
            require_trackmania_foreground=config.action.require_trackmania_foreground,
        )
        respawn_actuator = WindowsActuator(
            controller,
            restart_key="backspace",
            restart_hold_ms=config.action.restart_hold_ms,
            require_trackmania_foreground=config.action.require_trackmania_foreground,
        )
        environment = RealtimeTrackmaniaEnvironment(
            config,
            pump,
            restart_actuator,
            reset_audit_path=reset_audit_path,
        )
        before = environment.reset(perform_restart=False, timeout_s=timeout_s)
        map_identity = validate_live_map_binding(
            config.progress,
            environment.centerline,
            before.frame.map_uid_fingerprint,
        )

        respawn_applicable = environment.centerline.checkpoint_count > 0
        probe_request = RespawnProbeRequest(
            binding=environment._reset_binding(before.frame),
            source="respawn_diagnostic",
            reason_code=(
                "checkpoint_respawn_probe"
                if respawn_applicable
                else "checkpointless_backspace_probe"
            ),
            race_state=before.frame.race_state,
            progress_m=float(environment.pipeline.progress.arc_length_m),
            speed_kmh=float(before.frame.speed_mps * 3.6),
            baseline_respawns=before.frame.respawns,
            respawn_applicable=respawn_applicable,
        )
        backspace_probe = _capture_confirmed_respawn(
            pump,
            respawn_actuator,
            before.frame,
            reset_coordinator=environment.reset_coordinator,
            probe_request=probe_request,
            timeout_s=timeout_s,
            max_frames=max_frames,
            respawn_applicable=respawn_applicable,
        )
        post_probe_baseline: TelemetryFrame | None = None
        if not backspace_probe.respawn_applicable:
            # Backspace is a real race restart on a checkpointless map. Adopt that
            # lifecycle before asking the environment for its separate configured Delete.
            adopted = environment.reset(perform_restart=False, timeout_s=timeout_s)
            post_probe_baseline = adopted.frame
            if (
                adopted.frame.session_id != backspace_probe.frame.session_id
                or adopted.frame.map_uid_fingerprint
                != backspace_probe.frame.map_uid_fingerprint
                or adopted.frame.start_time_ms != backspace_probe.frame.start_time_ms
            ):
                raise RuntimeError(
                    "checkpointless Backspace lifecycle changed before Delete confirmation"
                )
        fresh = environment.reset(
            perform_restart=True,
            timeout_s=timeout_s,
            restart_intent="respawn_test",
        )
        if fresh.frame.session_id != before.frame.session_id:
            raise RuntimeError("bridge/map session changed during the fresh-race confirmation")
        if fresh.frame.map_uid_fingerprint != before.frame.map_uid_fingerprint:
            raise RuntimeError("map UID fingerprint changed during the fresh-race confirmation")
        if fresh.frame.start_time_ms <= backspace_probe.frame.start_time_ms:
            raise RuntimeError("configured Delete restart did not advance StartTime")

        result: dict[str, Any] = {
            "ok": True,
            "protocol": config.bridge.protocol,
            "endpoint": f"{config.bridge.host}:{config.bridge.port}",
            "map_identity": asdict(map_identity),
            "respawn": {
                "command_key": "backspace",
                "classification": backspace_probe.classification,
                "respawn_applicable": backspace_probe.respawn_applicable,
                "checkpoint_labels": environment.centerline.checkpoint_count,
                "baseline": before.frame.as_dict(),
                "confirmed": backspace_probe.frame.as_dict(),
                "frames_captured": len(backspace_probe.trace),
                "trace": backspace_probe.trace,
                "same_session": (
                    backspace_probe.frame.session_id == before.frame.session_id
                ),
                "same_map": (
                    backspace_probe.frame.map_uid_fingerprint
                    == before.frame.map_uid_fingerprint
                ),
                "same_start_time": (
                    backspace_probe.frame.start_time_ms == before.frame.start_time_ms
                ),
                "respawn_delta": backspace_probe.frame.respawns - before.frame.respawns,
                "reset_confirmation_accepted": (
                    backspace_probe.reset_confirmation_accepted
                ),
                "new_race_lifecycle_confirmed": (
                    backspace_probe.reset_confirmation_accepted
                ),
                "reset_confirmation_evidence": list(
                    backspace_probe.reset_confirmation_evidence
                ),
                "post_probe_baseline": (
                    None
                    if post_probe_baseline is None
                    else post_probe_baseline.as_dict()
                ),
            },
            "fresh_restart": {
                "command_key": config.action.restart_key,
                "confirmed": fresh.frame.as_dict(),
                "start_time_advanced": (
                    fresh.frame.start_time_ms > backspace_probe.frame.start_time_ms
                ),
                "reset_evidence": list(environment.last_reset_evidence),
                "reset_trace": list(environment.last_reset_trace),
            },
            "neutralized": True,
            "reset_audit_path": str(reset_audit_path),
        }
    finally:
        try:
            if environment is not None:
                environment.close()
            elif controller is not None:
                controller.close()
        finally:
            client.close()

    output_arg = getattr(args, "output", None)
    if output_arg:
        output = Path(output_arg).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        result["artifact"] = str(output)
        output.write_text(_json(result) + "\n", encoding="utf-8")
        print(
            _json(
                {
                    "ok": result["ok"],
                    "artifact": str(output),
                    "map_uid_fingerprint": before.frame.map_uid_fingerprint,
                    "backspace_classification": result["respawn"]["classification"],
                    "respawn_applicable": result["respawn"]["respawn_applicable"],
                    "respawn_delta": result["respawn"]["respawn_delta"],
                    "start_time_advanced": result["fresh_restart"][
                        "start_time_advanced"
                    ],
                    "reset_audit_path": result["reset_audit_path"],
                }
            )
        )
    else:
        print(_json(result))
    return 0


def _live_training_succeeded(summary: LiveTrainingSummary) -> bool:
    return (
        summary.stopped_reason in {"max_environment_steps", "max_episodes"}
        and summary.training_updates > 0
        and summary.actor_parameters_changed
    )


def require_safe_checkpoint(path: Path) -> None:
    """Refuse a checkpoint that does not load with the restricted loader (safe_load.py).

    The live trainer reads its resume file with full pickle (training.py, which is kept as
    it is), and a pickle can run code the moment it is opened. A file this trainer saved
    holds only data and loads here; anything else is refused before the controller, the
    game or the file's own contents are touched.
    """

    from tmrl_speedrun.safe_load import load_state

    source = path.expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"--resume-checkpoint {path} is not a file")
    try:
        load_state(source)
    except Exception as exc:  # torch raises many kinds for a refused or broken file
        raise ValueError(
            f"--resume-checkpoint {path} does not load as plain saved data "
            f"({type(exc).__name__}: {exc}); only a checkpoint this trainer wrote is taken"
        ) from None


def command_live_train(args: argparse.Namespace) -> int:
    """Run explicitly acknowledged bounded fresh or exact-state continued live SAC."""

    _require_live_ack(args)
    config = _load(args)
    require_cpu_live_profile_supported(config)
    _require_loopback_telemetry(config, operation="live-train")
    if config.bridge.protocol != "v1":
        raise ValueError("live-train requires rich v1 telemetry for confirmed lifecycle resets")
    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    if config.experiment.mode not in {"fresh", "continue"}:
        raise ValueError("live-train requires experiment.mode='fresh' or 'continue'")
    if config.experiment.mode == "fresh" and resume_checkpoint is not None:
        raise ValueError("fresh live-train must not use --resume-checkpoint")
    if config.experiment.mode == "continue" and resume_checkpoint is None:
        raise ValueError("continue live-train requires --resume-checkpoint")
    if config.experiment.mode == "continue" and not config.replay.save_on_checkpoint:
        raise ValueError("continue live-train requires replay.save_on_checkpoint=true")
    if not config.action.require_trackmania_foreground:
        raise ValueError("live-train requires action.require_trackmania_foreground=true")
    if resume_checkpoint is not None:
        require_safe_checkpoint(Path(resume_checkpoint))

    steps = int(args.steps)
    episodes = int(args.episodes) if args.episodes is not None else None
    reset_timeout_s = float(args.reset_timeout)
    if steps <= 0:
        raise ValueError("--steps must be positive")
    require_bounded_training_window(steps)
    if episodes is not None and episodes <= 0:
        raise ValueError("--episodes must be positive when provided")
    if not 0.1 <= reset_timeout_s <= 120.0:
        raise ValueError("--reset-timeout must be in [0.1, 120]")
    if config.experiment.mode == "fresh":
        possible_updates = int(
            max(0, steps - config.algorithm.warmup_steps)
            * config.algorithm.updates_per_env_step
        )
        if steps < config.replay.batch_size or possible_updates < 1:
            raise ValueError(
                "--steps is too small to permit an optimizer update with the configured "
                "warmup_steps, updates_per_env_step, and replay batch_size"
            )

    client = _client(config)
    pump = TelemetryPump(client, reconnect_delay_s=config.bridge.reconnect_delay_s)
    reset_audit_path = _new_diagnostic_reset_audit_path(
        None,
        operation="live-train",
    )
    controller: VGamepadController | None = None
    environment: RealtimeTrackmaniaEnvironment | None = None
    try:
        controller = VGamepadController(
            require_trackmania_foreground=config.action.require_trackmania_foreground,
            pedal_semantics=config.action.controller_pedal_semantics,
        )
        actuator = VGamepadActuator(
            controller,
            restart_key=config.action.restart_key,
            restart_hold_ms=config.action.restart_hold_ms,
            require_trackmania_foreground=config.action.require_trackmania_foreground,
        )
        environment = RealtimeTrackmaniaEnvironment(
            config,
            pump,
            actuator,
            reset_audit_path=reset_audit_path,
        )
        passive_baseline = environment.reset(
            perform_restart=False,
            timeout_s=reset_timeout_s,
        )
        map_identity = validate_live_map_binding(
            config.progress,
            environment.centerline,
            passive_baseline.frame.map_uid_fingerprint,
        )
    except BaseException:
        # Construction can fail after ViGEm has attached but before the environment owns it.
        try:
            if environment is not None:
                environment.close()
            elif controller is not None:
                controller.close()
        finally:
            client.close()
        raise

    summary = run_live_sac_training(
        config,
        environment,
        max_environment_steps=steps,
        max_episodes=episodes,
        reset_timeout_s=reset_timeout_s,
        resume_checkpoint=resume_checkpoint,
    )
    result = asdict(summary)
    result["ok"] = _live_training_succeeded(summary)
    result["fresh_random_policy"] = config.experiment.mode == "fresh"
    result["continued_policy"] = config.experiment.mode == "continue"
    result["effective_device"] = "cpu"
    result["map_identity"] = asdict(map_identity)
    result["reset_audit_path"] = str(reset_audit_path)
    result["neutralization_attempted"] = True
    print(_json(result))
    if summary.interrupted:
        return 130
    return 0 if result["ok"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tmrl-speedrun")
    parser.set_defaults(function=None)
    sub = parser.add_subparsers(dest="command")

    config_check = sub.add_parser("config-check", help="validate configuration and centerline")
    config_check.add_argument("--config", default="configs/default.toml")
    config_check.set_defaults(function=command_config_check)

    hardware = sub.add_parser("hardware", help="inspect host and installed ML backends")
    hardware.add_argument("--json", action="store_true")
    hardware.set_defaults(function=command_hardware)

    gpu = sub.add_parser("gpu-benchmark", help="verify forward/backward/Adam and benchmark")
    gpu.add_argument("--device", default="auto")
    gpu.add_argument("--seconds", type=float, default=1.0)
    gpu.add_argument("--warmup", type=float, default=0.25)
    gpu.add_argument("--observation-dim", type=int, default=128)
    gpu.add_argument("--hidden-sizes", type=int, nargs="+", default=[256, 256])
    gpu.add_argument("--batch-size", type=int, default=256)
    gpu.add_argument("--json", action="store_true")
    gpu.set_defaults(function=command_gpu_benchmark)

    protocol = sub.add_parser("protocol-self-test", help="round-trip the v1 binary schema")
    protocol.set_defaults(function=command_protocol_self_test)

    telemetry = sub.add_parser("telemetry-test", help="read-only live Openplanet diagnostic")
    telemetry.add_argument("--config", default="configs/default.toml")
    telemetry.add_argument("--frames", type=int, default=100)
    telemetry.add_argument("--seconds", type=float, default=10.0)
    telemetry.add_argument("--output")
    telemetry.add_argument("--verbose", action="store_true")
    telemetry.add_argument("--allow-heartbeat", action="store_true")
    telemetry.set_defaults(function=command_telemetry_test)

    progress = sub.add_parser("progress-diagnostic", help="verify ordered centerline projection")
    progress.add_argument("--config", default="configs/default.toml")
    progress.add_argument("--samples", type=int, default=100)
    progress.add_argument("--verbose", action="store_true")
    progress.set_defaults(function=command_progress_diagnostic)

    geometry = sub.add_parser(
        "map-geometry-build",
        help="build the SHA-bound TMRL-TRAIN centerline from RootMap construction",
    )
    geometry.add_argument("--construction", required=True)
    geometry.add_argument("--map", required=True)
    geometry.add_argument("--output", required=True)
    geometry.add_argument("--diagnostic-output", required=True)
    geometry.add_argument("--spacing", type=float, default=4.0)
    geometry.set_defaults(function=command_map_geometry_build)

    rollout = sub.add_parser("mock-rollout", help="exercise observation/reward/episode pipeline")
    rollout.add_argument("--config", default="configs/default.toml")
    rollout.add_argument("--steps", type=int, default=500)
    rollout.set_defaults(function=command_mock_rollout)

    train = sub.add_parser("mock-train", help="prove replay causes SAC parameter updates")
    train.add_argument("--config", default="configs/default.toml")
    train.add_argument("--steps", type=int, default=500)
    train.add_argument("--warmup-steps", type=int, default=64)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--replay-capacity", type=int, default=4096)
    train.set_defaults(function=command_mock_train)

    controller = sub.add_parser(
        "controller-test", help="telemetry-confirmed, foreground-guarded live input pattern"
    )
    controller.add_argument("--config", default="configs/default.toml")
    controller.add_argument(
        "--backend", choices=("vgamepad", "keyboard"), default="vgamepad"
    )
    controller.add_argument("--hold-seconds", type=float, default=0.5)
    controller.add_argument(
        "--steering-level",
        type=float,
        default=_DEFAULT_CONTROLLER_STEERING_LEVEL,
        help="absolute normalized XInput steering level for each direction, in [0.2, 1.0]",
    )
    controller.add_argument(
        "--pedal-level",
        type=float,
        default=_DEFAULT_CONTROLLER_PEDAL_LEVEL,
        help="normalized XInput level used for throttle and brake, in [0.2, 1.0]",
    )
    controller.add_argument(
        "--settle-seconds",
        type=float,
        default=1.0,
        help=(
            "seconds of continuously neutral telemetry required after connecting and "
            "before the first diagnostic input"
        ),
    )
    controller.add_argument(
        "--startup-timeout",
        type=float,
        default=2.0,
        help="seconds to hold the controller neutral while the game/plugin/map becomes ready",
    )
    controller.add_argument("--timeout", type=float, default=1.0)
    controller.add_argument(
        "--tolerance",
        type=float,
        default=0.08,
        help="maximum telemetry magnitude considered neutral on non-requested channels",
    )
    controller.add_argument("--live", action="store_true")
    controller.add_argument("--local-private-only", action="store_true")
    controller.set_defaults(function=command_controller_test)

    reset = sub.add_parser("reset-test", help="telemetry-confirmed live race restart")
    reset.add_argument("--config", default="configs/default.toml")
    reset.add_argument("--timeout", type=float, default=10.0)
    reset.add_argument("--cycles", type=int, default=1)
    reset.add_argument("--output")
    reset.add_argument(
        "--prove-retry-second-send",
        action="store_true",
        help=(
            "diagnostic fault injection: suppress restart request 1 after normal safety "
            "checks so the production bounded retry must deliver request 2"
        ),
    )
    reset.add_argument(
        "--acknowledge-first-restart-suppression",
        action="store_true",
        help="second explicit acknowledgement required by --prove-retry-second-send",
    )
    reset.add_argument("--live", action="store_true")
    reset.add_argument("--local-private-only", action="store_true")
    reset.set_defaults(function=command_reset_test)

    respawn = sub.add_parser(
        "respawn-test",
        help="classify Backspace by checkpoint topology, then confirm a Delete restart",
    )
    respawn.add_argument("--config", default="configs/default.toml")
    respawn.add_argument("--timeout", type=float, default=10.0)
    respawn.add_argument(
        "--max-frames",
        type=int,
        default=_RESPAWN_CAPTURE_MAX_FRAMES,
        help="hard bound on rich telemetry frames captured after Backspace",
    )
    respawn.add_argument("--output")
    respawn.add_argument("--live", action="store_true")
    respawn.add_argument("--local-private-only", action="store_true")
    respawn.set_defaults(function=command_respawn_test)

    live_train = sub.add_parser(
        "live-train",
        help="run bounded fresh/continued CPU SAC with confirmed automatic race resets",
    )
    live_train.add_argument("--config", default="configs/default.toml")
    live_train.add_argument(
        "--steps",
        type=int,
        required=True,
        help="live transition budget (additional transitions in continue mode)",
    )
    live_train.add_argument(
        "--episodes",
        type=int,
        help="optional maximum number of completed episodes",
    )
    live_train.add_argument("--reset-timeout", type=float, default=10.0)
    live_train.add_argument(
        "--resume-checkpoint",
        help="explicit full-state v2 checkpoint; required only with experiment.mode='continue'",
    )
    live_train.add_argument("--live", action="store_true")
    live_train.add_argument("--local-private-only", action="store_true")
    live_train.set_defaults(function=command_live_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.function is None:
        parser.print_help()
        return 0
    try:
        return int(args.function(args))
    except (ConfigError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
