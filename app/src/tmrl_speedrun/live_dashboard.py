"""Lightweight localhost dashboard for live distributed Trackmania training.

The dashboard is deliberately read-only: it tails collector JSONL metrics and the
learner's atomically-published ``live.json`` status.  It never opens Trackmania,
changes controller state, or talks to the training transport.
"""

from __future__ import annotations

# The dashboard is embedded as deliberately minified HTML/CSS/JS below.
# ruff: noqa: E501, RUF001
import csv
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

DASHBOARD_SCHEMA_VERSION = 1
_DEFAULT_TAIL_BYTES = 16 * 1024 * 1024


def windows_runtime_safety_claim_matches(claim: object, observed_claim: object) -> bool:
    """Bind a display-only live attestation to the current independently read claim."""

    if not isinstance(claim, dict) or not isinstance(observed_claim, dict):
        return False
    kind = claim.get("kind")
    if not isinstance(kind, str) or kind not in {
        "tmrl_operator_active_session", "tmrl_operator_play_best_session",
    }:
        return False
    for evidence in (claim, observed_claim):
        if (
            type(evidence.get("schema_version")) is not int
            or evidence.get("schema_version") != 1 or evidence.get("kind") != kind
            or evidence.get("status") != "running"
        ):
            return False
    tag_key = "session_tag" if kind == "tmrl_operator_active_session" else "play_tag"
    for key in (tag_key, "ownership_token"):
        value = claim.get(key)
        if not isinstance(value, str) or not value or observed_claim.get(key) != value:
            return False
    windows_paths = ("service_root", "collector_root", "launch_manifest") if (
        kind == "tmrl_operator_active_session"
    ) else ("output_root",)
    for key in windows_paths:
        value = claim.get(key)
        observed = observed_claim.get(key)
        if not isinstance(value, str) or not isinstance(observed, str):
            return False
        normalized = value.replace("\\", "/").rstrip("/").casefold()
        if not normalized or normalized != observed.replace("\\", "/").rstrip("/").casefold():
            return False
    if kind == "tmrl_operator_active_session":
        learner_root = claim.get("learner_root_wsl")
        if (
            not isinstance(learner_root, str) or not learner_root
            or observed_claim.get("learner_root_wsl") != learner_root
        ):
            return False
    for key in ("controller_pid", "launcher_pid"):
        required = key == "controller_pid" and kind == "tmrl_operator_play_best_session"
        if required or key in claim or key in observed_claim:
            value = claim.get(key)
            if (
                type(value) is not int or value <= 0
                or type(observed_claim.get(key)) is not int or observed_claim.get(key) != value
            ):
                return False
    return True


def resolve_windows_runtime_safety_owner(
    operator: object, manifest: object, ready: object,
    *, session_verified: bool, collector_root: str,
) -> int | None:
    """Resolve an owner from independently bound session evidence, never the guard."""

    if (
        session_verified is not True or not isinstance(operator, dict)
        or not collector_root.replace("\\", "/").rstrip("/")
    ):
        return None
    if (
        operator.get("status") != "running" or type(operator.get("schema_version")) is not int
        or operator.get("schema_version") != 1
    ):
        return None

    def path_matches(value: object) -> bool:
        return isinstance(value, str) and bool(value) and (
            value.replace("\\", "/").rstrip("/").casefold()
            == collector_root.replace("\\", "/").rstrip("/").casefold()
        )

    if operator.get("kind") == "tmrl_operator_play_best_session":
        if not path_matches(operator.get("output_root")):
            return None
        pid = operator.get("controller_pid")
        return pid if type(pid) is int and pid > 0 else None
    if (
        operator.get("kind") != "tmrl_operator_active_session"
        or not isinstance(manifest, dict) or not isinstance(ready, dict)
        or type(ready.get("schema_version")) is not int or ready.get("schema_version") != 1
        or ready.get("status") != "ready"
        or type(manifest.get("schema_version")) is not int or manifest.get("schema_version") != 1
        or manifest.get("status") not in {
            "armed_waiting_for_foreground", "collector_released_waiting_for_durable_run_start",
            "collector_running",
        }
        or not path_matches(operator.get("collector_root"))
    ):
        return None
    session = operator.get("session_tag")
    if not isinstance(session, str) or not session or manifest.get("session_tag") != session:
        return None
    roots = manifest.get("roots")
    if not isinstance(roots, dict) or not path_matches(roots.get("collector_windows")):
        return None
    learner_root = operator.get("learner_root_wsl")
    if not isinstance(learner_root, str) or not learner_root or roots.get("learner_wsl") != learner_root:
        return None
    for key in ("run_id", "lineage_id", "continuation_identity_sha256"):
        identity = ready.get(key)
        if not isinstance(identity, str) or not identity or manifest.get(key) != identity:
            return None
    pids = manifest.get("pids")
    pid = pids.get("collector_windows") if isinstance(pids, dict) else None
    return pid if type(pid) is int and pid > 0 else None


def classify_windows_runtime_safety(
    safety: object, *, expected_owner_pid: int | None,
) -> dict[str, Any]:
    """Display reported safety evidence without probing or changing launch policy."""

    runtime = safety if isinstance(safety, dict) else {}
    owner_thread_id = runtime.get("owner_thread_id")
    previous_state = runtime.get("previous_execution_state")
    confirmed = bool(
        type(expected_owner_pid) is int and expected_owner_pid > 0
        and type(runtime.get("schema_version")) is int and runtime.get("schema_version") == 1
        and runtime.get("kind") == "tmrl_windows_runtime_safety"
        and runtime.get("status") == "active" and runtime.get("keep_awake_active") is True
        and type(runtime.get("pid")) is int and runtime.get("pid") == expected_owner_pid
        and type(owner_thread_id) is int and owner_thread_id > 0
        and type(runtime.get("requested_flags")) is int
        and runtime.get("requested_flags") == 0x80000003
        and type(previous_state) is int and previous_state > 0 and runtime.get("error") is None
    )
    display: dict[str, Any] = {
        "schema_version": 1, "guard_confirmed": confirmed,
        "keep_awake_value": "ACTIVE" if confirmed else "UNVERIFIED",
        "keep_awake_tone": "good" if confirmed else "warn",
        "keep_awake_detail": "display + system request confirmed" if confirmed
                             else "active request/current controller owner not confirmed",
        "unattended_state": "unverified", "unattended_tone": "warn",
        "unattended_value": "UNVERIFIED", "unattended_detail": "preflight evidence unavailable",
    }

    def result(state: str, value: str, detail: str) -> dict[str, Any]:
        display.update({
            "unattended_state": state, "unattended_value": value,
            "unattended_tone": "bad" if state == "blocked" else "good" if state == "pass" else "warn",
            "unattended_detail": detail,
        })
        return display

    preflight = runtime.get("unattended_preflight")
    if not isinstance(preflight, dict):
        return display
    blockers = preflight.get("blockers")
    if not isinstance(blockers, list) or not all(isinstance(item, str) and item for item in blockers):
        return result("unverified", "UNVERIFIED", "preflight blocker evidence is malformed")
    saver = preflight.get("screen_saver")
    saver = saver if isinstance(saver, dict) else {}
    hard = [item for item in blockers if item != "screen saver is enabled"]
    if saver.get("requires_sign_in") is True and saver.get("enabled") is True:
        hard.append("screen saver requires sign-in")
    if preflight.get("dynamic_lock_enabled") is True:
        hard.append("Dynamic Lock is enabled")
    for key, label in (
        ("plugged_in_display_timeout_s", "plugged-in display timeout"),
        ("plugged_in_sleep_timeout_s", "plugged-in sleep timeout"),
    ):
        seconds = preflight.get(key)
        if type(seconds) is int and seconds > 0:
            hard.append(f"{label} is {seconds}s")
    if hard:
        return result("blocked", "BLOCKED — " + "; ".join(dict.fromkeys(hard)),
                      "reported blocker is not covered by the keep-awake request")
    if (
        type(preflight.get("schema_version")) is not int or preflight.get("schema_version") != 1
        or preflight.get("supported") is not True
        or type(preflight.get("powercfg_exit_code")) is not int
        or preflight.get("powercfg_exit_code") != 0
        or type(preflight.get("plugged_in_display_timeout_s")) is not int
        or preflight.get("plugged_in_display_timeout_s") != 0
        or type(preflight.get("plugged_in_sleep_timeout_s")) is not int
        or preflight.get("plugged_in_sleep_timeout_s") != 0
        or type(saver.get("enabled")) is not bool or type(saver.get("requires_sign_in")) is not bool
        or type(preflight.get("dynamic_lock_enabled")) is not bool
        or saver.get("requires_sign_in") is True
        or type(preflight.get("ok")) is not bool or preflight.get("ok") != (not blockers)
        or saver.get("enabled") != ("screen saver is enabled" in blockers)
    ):
        return result("unverified", "UNVERIFIED", "preflight data missing or contradictory; snapshot only")
    if not confirmed:
        return result("unverified", "UNVERIFIED", "current controller's active keep-awake request not confirmed")
    if blockers:
        return result("blocked", "BLOCKED — " + "; ".join(blockers),
                      "screen savers are not prevented by the keep-awake request; "
                      "foreground safety remains enforced")
    return result("pass", "PASS — reported settings",
                  "active display/system request confirmed; not a registry-wide safety guarantee")


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _mtime_age_s(path: Path) -> float | None:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


def _path_exists(path: Path) -> bool:
    """Treat transient local/UNC filesystem failures as unavailable telemetry."""

    try:
        return path.exists()
    except OSError:
        return False


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _int(value: Any) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


ProcessLiveness = Literal["running", "dead", "unknown"]


def process_id_liveness(value: object) -> ProcessLiveness:
    """Classify a PID without signaling it on Windows.

    On Windows, ``signal.CTRL_C_EVENT`` has the numeric value zero. CPython therefore
    implements ``os.kill(pid, 0)`` with ``GenerateConsoleCtrlEvent`` rather than the
    harmless Unix existence probe. Querying a limited process handle is read-only and
    cannot broadcast a console event to the caller's process group.
    """

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return "dead"
    if os.name == "nt":
        import ctypes

        process_query_limited_information = 0x1000
        still_active = 259
        error_invalid_parameter = 87
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = (
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        )
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(
            process_query_limited_information,
            0,
            value,
        )
        if not handle:
            # Preserve uncertainty explicitly: displays require positive proof, while the
            # operator treats unknown ownership as occupied and will not replace or kill it.
            return (
                "dead"
                if ctypes.get_last_error() == error_invalid_parameter
                else "unknown"
            )
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return "unknown"
            return "running" if exit_code.value == still_active else "dead"
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(value, 0)
    except ProcessLookupError:
        return "dead"
    except (PermissionError, OSError):
        return "unknown"
    return "running"


def process_id_exists(value: object) -> bool:
    """Require positive read-only proof that a process is still running."""

    return process_id_liveness(value) == "running"


@dataclass(frozen=True, slots=True)
class TrackGeometry:
    points: tuple[tuple[float, float], ...]
    length_m: float | None

    def payload(self) -> dict[str, Any]:
        return {
            "points": [[x, z] for x, z in self.points],
            "length_m": self.length_m,
        }


def load_track_geometry(path: Path | None, *, max_points: int = 1600) -> TrackGeometry:
    if path is None or not path.exists():
        return TrackGeometry(points=(), length_m=None)
    raw: list[tuple[float, float, float]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            for row in reader:
                if len(row) < 3:
                    continue
                try:
                    x = float(row[0])
                    y = float(row[1])
                    z = float(row[2])
                except ValueError:
                    continue
                if all(math.isfinite(value) for value in (x, y, z)):
                    raw.append((x, y, z))
    except OSError:
        return TrackGeometry(points=(), length_m=None)
    if not raw:
        return TrackGeometry(points=(), length_m=None)
    length = 0.0
    for previous, current in pairwise(raw):
        length += math.dist(previous, current)
    stride = max(1, math.ceil(len(raw) / max_points))
    sampled = [(point[0], point[2]) for point in raw[::stride]]
    if sampled[-1] != (raw[-1][0], raw[-1][2]):
        sampled.append((raw[-1][0], raw[-1][2]))
    return TrackGeometry(points=tuple(sampled), length_m=length)


class CollectorTail:
    """Incrementally tail a possibly-large collector ``events.jsonl`` file."""

    def __init__(
        self,
        path: Path,
        *,
        history_points: int = 600,
        recent_episodes: int = 120,
        tail_bytes: int = _DEFAULT_TAIL_BYTES,
    ) -> None:
        self.path = path
        self.history: deque[dict[str, Any]] = deque(maxlen=history_points)
        self.episodes: deque[dict[str, Any]] = deque(maxlen=recent_episodes)
        self.best_times: deque[dict[str, Any]] = deque(maxlen=200)
        self.latest_step: dict[str, Any] | None = None
        self.latest_event: dict[str, Any] | None = None
        self.run_start: dict[str, Any] | None = None
        self.run_end: dict[str, Any] | None = None
        self._offset = 0
        self._initialized = False
        self._tail_bytes = tail_bytes
        self._identity: tuple[int, int] | None = None
        self._last_history_step: int | None = None
        self._best_time_seen_ms: int | None = None
        self._lock = threading.Lock()

    def _reset(self) -> None:
        self.history.clear()
        self.episodes.clear()
        self.best_times.clear()
        self.latest_step = None
        self.latest_event = None
        self.run_start = None
        self.run_end = None
        self._offset = 0
        self._initialized = False
        self._last_history_step = None
        self._best_time_seen_ms = None

    def _consume(self, record: dict[str, Any]) -> None:
        event = record.get("event")
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            return
        self.latest_event = record
        if event == "run_start":
            self.run_start = metrics
            return
        if event == "run_end":
            self.run_end = metrics
            return
        if event == "episode":
            item = {
                "episode": metrics.get("episode"),
                "step": record.get("step"),
                "steps": metrics.get("steps"),
                "duration_s": metrics.get("duration_s"),
                "reward": metrics.get("reward"),
                "max_progress_m": metrics.get("max_progress_m"),
                "checkpoint_count": metrics.get("checkpoint_count"),
                "reason": metrics.get("reason"),
                "finish_time_ms": metrics.get("finish_time_ms"),
                "rolling_episode_reward_100": metrics.get("rolling_episode_reward_100"),
                "reward_components": metrics.get("reward_components"),
            }
            self.episodes.append(item)
            finish_ms = _int(metrics.get("finish_time_ms"))
            if finish_ms is not None and (
                self._best_time_seen_ms is None or finish_ms < self._best_time_seen_ms
            ):
                self._best_time_seen_ms = finish_ms
                self.best_times.append(
                    {
                        "step": record.get("step"),
                        "episode": metrics.get("episode"),
                        "finish_time_ms": finish_ms,
                    }
                )
            return
        if event != "environment_step":
            return
        self.latest_step = metrics
        step = _int(metrics.get("environment_step")) or _int(record.get("step"))
        # 4 Hz chart sampling from a 20 Hz environment, while keeping terminal/boundary points.
        should_append = (
            step is None
            or self._last_history_step is None
            or step - self._last_history_step >= 5
            or bool(metrics.get("terminated"))
            or bool(metrics.get("truncated"))
        )
        if not should_append:
            return
        self._last_history_step = step
        action = _mapping(metrics.get("requested_action"))
        rich = _mapping(metrics.get("rich_input"))
        transport = _mapping(metrics.get("transport"))
        projection = _mapping(metrics.get("projection"))
        position = _mapping(metrics.get("position"))
        policy = _mapping(metrics.get("policy"))
        self.history.append(
            {
                "step": step,
                "race_time_ms": metrics.get("race_time_ms"),
                "progress_m": metrics.get("progress_m"),
                "max_progress_m": metrics.get("max_progress_m"),
                "speed_mps": metrics.get("speed_mps"),
                "step_reward": metrics.get("step_reward"),
                "episode_reward": metrics.get("episode_reward"),
                "rolling_episode_reward_100": metrics.get("rolling_episode_reward_100"),
                "steering": action.get("steering"),
                "throttle": action.get("throttle"),
                "brake": action.get("brake"),
                "input_steer": rich.get("input_steer"),
                "input_gas": rich.get("input_gas"),
                "input_brake": rich.get("input_brake"),
                "lateral_distance_m": projection.get("lateral_distance_m"),
                "x": position.get("x"),
                "z": position.get("z"),
                "actor_revision": policy.get("actor_revision"),
                "queue_depth": transport.get("queue_depth"),
            }
        )

    def update(self) -> None:
        with self._lock:
            try:
                stat = self.path.stat()
            except OSError:
                return
            identity = (getattr(stat, "st_ino", 0), stat.st_dev)
            if self._identity is not None and self._identity != identity:
                self._reset()
            self._identity = identity
            if stat.st_size < self._offset:
                self._reset()
            try:
                with self.path.open("rb") as handle:
                    if not self._initialized:
                        start = max(0, stat.st_size - self._tail_bytes)
                        handle.seek(start)
                        if start:
                            handle.readline()  # discard a partial first JSON line
                        self._offset = handle.tell()
                        self._initialized = True
                    else:
                        handle.seek(self._offset)
                    for raw in handle:
                        try:
                            record = json.loads(raw.decode("utf-8"))
                        except (UnicodeDecodeError, ValueError):
                            continue
                        if isinstance(record, dict):
                            self._consume(record)
                    self._offset = handle.tell()
            except OSError:
                return

    def payload(self) -> dict[str, Any]:
        self.update()
        with self._lock:
            return {
                "path": str(self.path),
                "age_s": _mtime_age_s(self.path),
                "latest_step": self.latest_step,
                "latest_event": self.latest_event,
                "run_start": self.run_start,
                "run_end": self.run_end,
                "history": list(self.history),
                "episodes": list(self.episodes),
                "best_times": list(self.best_times),
            }


class DashboardState:
    def __init__(
        self,
        *,
        collector_events: Path,
        learner_root: Path,
        config_path: Path | None,
        project_root: Path,
        operator_state_path: Path | None = None,
    ) -> None:
        self.collector = CollectorTail(collector_events)
        self.learner_root = learner_root
        self.config_path = config_path
        self.project_root = project_root
        self.operator_state_path = operator_state_path
        self.track = load_track_geometry(self._centerline_path())
        self._started = time.monotonic()
        # Collector telemetry is local Windows data and can be read at the 20 Hz
        # environment rate. Learner live.json sits across the WSL UNC boundary, so
        # cache it briefly to keep the dashboard smooth without hammering WSL.
        self._learner_cache: dict[str, Any] | None = None
        self._learner_cache_monotonic = 0.0
        self._learner_cache_age_s: float | None = None
        self._learner_cache_attempted = False
        self._learner_refresh_in_progress = False
        self._ready_cache: dict[str, Any] | None = None
        self._ready_cache_monotonic = 0.0
        self._ready_cache_attempted = False
        self._ready_refresh_in_progress = False
        self._runtime_cache_lock = threading.Lock()

    def _centerline_path(self) -> Path | None:
        if self.config_path is None or not self.config_path.exists():
            return None
        try:
            lines = self.config_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        in_progress = False
        for raw in lines:
            stripped = raw.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_progress = stripped == "[progress]"
                continue
            if not in_progress or not stripped.startswith("centerline_path"):
                continue
            _, _, value = stripped.partition("=")
            relative = value.strip().strip('"').strip("'")
            if not relative:
                return None
            path = Path(relative)
            return path if path.is_absolute() else (self.project_root / path).resolve()
        return None

    def _config_metadata(self) -> dict[str, Any]:
        if self.config_path is None:
            return {}
        try:
            text = self.config_path.read_text(encoding="utf-8")
        except OSError:
            return {}
        metadata: dict[str, Any] = {"path": str(self.config_path)}
        section = ""
        for raw in text.splitlines():
            stripped = raw.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1]
                continue
            if "=" not in stripped or stripped.startswith("#"):
                continue
            key, value = (part.strip() for part in stripped.split("=", 1))
            value = value.strip('"').strip("'")
            if section == "experiment" and key == "name":
                metadata["experiment_name"] = value
            elif section == "action" and key == "frequency_hz":
                metadata["frequency_hz"] = _number_from_text(value)
            elif section == "action" and key == "control_semantics":
                metadata["control_semantics"] = value
            elif section == "action" and key == "hold_watchdog_timeout_s":
                metadata["hold_watchdog_timeout_s"] = _number_from_text(value)
            elif section == "algorithm" and key == "name":
                metadata["algorithm_name"] = value
            elif section == "algorithm" and key in {
                "n_step",
                "num_quantiles",
                "num_critics",
                "drop_top_quantiles",
            }:
                metadata[key] = _int_from_text(value)
            elif section == "algorithm" and key in {
                "quantile_huber_kappa",
                "max_actor_step_kl",
            }:
                metadata[key] = _number_from_text(value)
            elif section == "algorithm" and key == "critic_type":
                metadata["critic_type"] = value
            elif section == "policy_guard" and key == "max_reference_kl":
                metadata["max_reference_kl"] = _number_from_text(value)
            elif section == "bridge" and key == "port":
                metadata["bridge_port"] = _int_from_text(value)
            elif section == "progress" and key == "expected_map_uid_fingerprint":
                metadata["expected_map_uid_fingerprint"] = _int_from_text(value)
            elif section == "replay" and key == "capacity":
                metadata["replay_capacity"] = _int_from_text(value)
            elif section == "protected_replay" and key == "capacity":
                metadata["protected_replay_capacity"] = _int_from_text(value)
            elif section == "protected_replay" and key == "samples_per_batch":
                metadata["protected_samples_per_batch"] = _int_from_text(value)
            elif section == "episode" and key == "timeout_s":
                metadata["episode_timeout_s"] = _number_from_text(value)
            elif section == "reward":
                reward_keys = {
                    "progress_per_m",
                    "new_max_progress_per_m",
                    "checkpoint",
                    "finish",
                    "time_per_s",
                    "backward_per_m",
                    "off_track_per_s",
                    "stuck",
                    "invalid_reset",
                    "control_jerk",
                }
                if key in reward_keys:
                    metadata[f"reward_{key}"] = _number_from_text(value)
        return metadata

    def _cached_learner(self, now: float) -> tuple[dict[str, Any] | None, float | None]:
        """Refresh the WSL learner once per interval, including negative results.

        ``ThreadingHTTPServer`` may still be finishing an earlier request after a browser-side
        timeout.  Claiming the refresh under a lock prevents those request threads from piling
        up on a slow or temporarily unavailable UNC path.  Callers that arrive while a refresh
        is in flight receive the last cached value immediately.
        """

        with self._runtime_cache_lock:
            refresh = not self._learner_refresh_in_progress and (
                not self._learner_cache_attempted
                or now - self._learner_cache_monotonic >= 0.25
            )
            if refresh:
                self._learner_refresh_in_progress = True
                self._learner_cache_attempted = True
            cached = self._learner_cache
            cached_age = self._learner_cache_age_s
        if not refresh:
            return cached, cached_age

        learner = _read_json(self.learner_root / "live.json")
        if learner is None:
            learner = _read_json(self.learner_root / "summary.json")
        live_path = self.learner_root / "live.json"
        learner_age = _mtime_age_s(live_path) if _path_exists(live_path) else None
        with self._runtime_cache_lock:
            self._learner_cache = learner
            self._learner_cache_age_s = learner_age
            self._learner_cache_monotonic = time.monotonic()
            self._learner_refresh_in_progress = False
        return learner, learner_age

    def _cached_ready(self, now: float) -> dict[str, Any] | None:
        """Refresh ready.json without retrying every poll when the UNC path is absent."""

        with self._runtime_cache_lock:
            refresh = not self._ready_refresh_in_progress and (
                not self._ready_cache_attempted or now - self._ready_cache_monotonic >= 1.0
            )
            if refresh:
                self._ready_refresh_in_progress = True
                self._ready_cache_attempted = True
            cached = self._ready_cache
        if not refresh:
            return cached

        ready = _read_json(self.learner_root / "ready.json")
        with self._runtime_cache_lock:
            self._ready_cache = ready
            self._ready_cache_monotonic = time.monotonic()
            self._ready_refresh_in_progress = False
        return ready

    @staticmethod
    def _path_text(value: object) -> str:
        return str(value).replace("\\", "/").rstrip("/").casefold()

    def _operator_binding_reasons(
        self,
        operator: dict[str, Any] | None,
        ready: dict[str, Any] | None,
    ) -> list[str]:
        """Bind an operator claim to the exact roots served by this dashboard."""

        if operator is None:
            return []
        kind = operator.get("kind")
        session_tag = operator.get("session_tag")
        if kind not in {
            "tmrl_operator_active_session",
            "tmrl_operator_play_best_session",
        }:
            return ["operator claim kind is not recognized"]
        if not isinstance(session_tag, str) or not session_tag:
            return ["operator claim has no session tag"]

        reasons: list[str] = []
        if kind == "tmrl_operator_active_session":
            claimed_collector = operator.get("collector_root")
            if isinstance(claimed_collector, str) and (
                self._path_text(self.collector.path.parent.parent)
                != self._path_text(claimed_collector)
            ):
                reasons.append("dashboard collector root differs from operator claim")
            claimed_learner = operator.get("learner_root_wsl")
            if isinstance(claimed_learner, str) and not self._path_text(
                self.learner_root
            ).endswith(self._path_text(claimed_learner)):
                reasons.append("dashboard learner root differs from operator claim")
            if operator.get("profile") == "qrsac-production" and isinstance(ready, dict):
                manifest_path = operator.get("launch_manifest")
                if not isinstance(manifest_path, str) or not manifest_path:
                    reasons.append("operator claim has no production launch manifest")
                else:
                    manifest = _read_json(Path(manifest_path))
                    if manifest is None:
                        reasons.append("production launch manifest is unavailable")
                    else:
                        if manifest.get("session_tag") != session_tag:
                            reasons.append(
                                "production launch manifest differs from operator session"
                            )
                        expected_run_id = manifest.get("run_id")
                        if not isinstance(expected_run_id, str) or not expected_run_id:
                            reasons.append("production launch manifest has no run ID")
                        elif ready.get("run_id") != expected_run_id:
                            reasons.append(
                                "learner run ID differs from production launch manifest"
                            )
        else:
            claimed_output = operator.get("output_root")
            if isinstance(claimed_output, str):
                expected = self._path_text(claimed_output)
                if self._path_text(self.collector.path.parent) != expected:
                    reasons.append("dashboard play log root differs from operator claim")
                if self._path_text(self.learner_root) != expected:
                    reasons.append("dashboard play state root differs from operator claim")
        return reasons

    def payload(self) -> dict[str, Any]:
        collector = self.collector.payload()
        collector_root = self.collector.path.parent.parent
        runtime_safety_path = collector_root / "windows-runtime-safety.json"
        windows_runtime_safety = (
            _read_json(runtime_safety_path)
            if _path_exists(runtime_safety_path)
            else None
        )
        operator = (
            None
            if self.operator_state_path is None
            else _read_json(self.operator_state_path)
        )
        now = time.monotonic()
        learner, learner_age = self._cached_learner(now)
        ready = self._cached_ready(now)
        run_start = collector.get("run_start")
        play_active = bool(
            isinstance(operator, dict)
            and operator.get("kind") == "tmrl_operator_play_best_session"
            and operator.get("status") == "running"
            and process_id_exists(operator.get("controller_pid"))
        )
        binding_reasons = self._operator_binding_reasons(operator, ready)
        if isinstance(ready, dict) and isinstance(learner, dict):
            for key in ("run_id", "lineage_id", "continuation_identity_sha256"):
                if ready.get(key) != learner.get(key):
                    binding_reasons.append(f"learner {key} differs from ready attestation")
        if isinstance(ready, dict) and isinstance(run_start, dict):
            initial_checkpoint = ready.get("initial_checkpoint")
            starting_steps = run_start.get("starting_environment_steps")
            if not isinstance(initial_checkpoint, dict):
                binding_reasons.append("ready attestation has no initial checkpoint")
            else:
                checkpoint_steps = initial_checkpoint.get("environment_steps")
                if (
                    type(checkpoint_steps) is not int or checkpoint_steps < 0
                    or type(starting_steps) is not int or starting_steps < 0
                ):
                    binding_reasons.append("collector or learner start boundary is invalid")
                elif checkpoint_steps != starting_steps:
                    binding_reasons.append("collector start differs from learner checkpoint")
        binding_observed = play_active or (
            isinstance(ready, dict) and isinstance(run_start, dict)
        )
        collector_age = collector.get("age_s")
        latest = collector.get("latest_step")
        latest_step_id = _int(latest.get("environment_step")) if isinstance(latest, dict) else None
        learner_step_id = None
        if isinstance(learner, dict):
            snap = learner.get("learner")
            if isinstance(snap, dict):
                learner_step_id = _int(snap.get("environment_steps"))
        if binding_reasons:
            status = "identity_error"
        elif isinstance(collector.get("run_end"), dict):
            status = "stopped"
        elif play_active or (
            collector_age is not None
            and collector_age < 2.5
            and isinstance(run_start, dict)
            and isinstance(latest, dict)
        ):
            status = "live"
        elif ready and ready.get("status") == "ready":
            status = "waiting"
        else:
            status = "offline"
        launch_manifest = None
        manifest_path = operator.get("launch_manifest") if isinstance(operator, dict) else None
        if isinstance(manifest_path, str) and manifest_path:
            launch_manifest = _read_json(Path(manifest_path))
        owner_root = self.collector.path.parent if (
            isinstance(operator, dict)
            and operator.get("kind") == "tmrl_operator_play_best_session"
        ) else collector_root
        safety_owner = resolve_windows_runtime_safety_owner(
            operator, launch_manifest, ready,
            session_verified=binding_observed and not binding_reasons and status == "live",
            collector_root=str(owner_root),
        )
        safety_display = classify_windows_runtime_safety(
            windows_runtime_safety, expected_owner_pid=safety_owner,
        )
        return {
            "schema_version": DASHBOARD_SCHEMA_VERSION,
            "generated_unix_ms": int(time.time() * 1000),
            "dashboard_uptime_s": time.monotonic() - self._started,
            "status": status,
            "collector": collector,
            "windows_runtime_safety": windows_runtime_safety,
            "windows_runtime_safety_display": safety_display,
            "learner": learner,
            "learner_live_age_s": learner_age,
            "ready": ready,
            "operator": operator,
            "session_binding": {
                "observed": binding_observed,
                "ok": binding_observed and not binding_reasons,
                "reasons": binding_reasons,
            },
            "config": self._config_metadata(),
            "track": self.track.payload(),
            "sync": {
                "collector_environment_step": latest_step_id,
                "learner_environment_step": learner_step_id,
                "step_lag": (
                    None
                    if latest_step_id is None or learner_step_id is None
                    else latest_step_id - learner_step_id
                ),
            },
        }


def _number_from_text(value: str) -> float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _int_from_text(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TMRL Live</title>
<style>
:root{color-scheme:dark;--bg:#090d13;--panel:#101722;--panel2:#131c29;--border:#233044;--text:#ecf3ff;--muted:#8492a6;--good:#45e09f;--warn:#ffcb66;--bad:#ff6b7a;--cyan:#68d8ff;--blue:#809cff;--purple:#c08cff}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--text);font:14px/1.35 Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;overflow-x:hidden}
header{position:sticky;top:0;z-index:5;background:rgba(9,13,19,.94);backdrop-filter:blur(10px);border-bottom:1px solid var(--border);padding:14px 20px;display:flex;gap:14px;align-items:center;justify-content:space-between}
.brand{display:flex;align-items:center;gap:12px;min-width:0}.logo{flex:0 0 auto;width:34px;height:34px;border-radius:10px;background:linear-gradient(145deg,#68d8ff,#805cff);box-shadow:0 0 30px rgba(104,216,255,.18)}.title-row{display:flex;align-items:center;gap:8px;min-width:0}.mode-badge{min-width:0;max-width:28rem;padding:2px 7px;border:1px solid var(--border);border-radius:999px;color:var(--warn);font-size:9px;line-height:1.35;font-weight:850;letter-spacing:.06em;text-transform:uppercase;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.mode-badge.good{color:var(--good);border-color:rgba(69,224,159,.45)}.mode-badge.warn{color:var(--warn);border-color:rgba(255,203,102,.45)}
.title{font-weight:800;font-size:18px;letter-spacing:.2px}.subtitle{font-size:12px;color:var(--muted)}
.status-block{display:grid;justify-items:end;gap:3px;min-width:0;max-width:68%}.status{display:flex;gap:9px;align-items:center;justify-content:flex-end;font-weight:700;text-transform:uppercase;font-size:12px;letter-spacing:.08em;min-width:0}.dot{flex:0 0 auto;width:9px;height:9px;border-radius:50%;background:var(--muted)}.live .dot{background:var(--good);box-shadow:0 0 12px var(--good)}.starting .dot{background:var(--warn)}.reconnecting .dot{background:var(--warn);animation:pulse 1s ease-in-out infinite}.stopped .dot{background:var(--muted)}.offline .dot{background:var(--bad)}@keyframes pulse{50%{opacity:.35}}
.connection-meta{display:flex;justify-content:flex-end;gap:4px 12px;flex-wrap:wrap;color:var(--muted);font-size:10px;line-height:1.25;min-width:0}.connection-meta span{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:30rem}.connection-meta .poll-error{color:var(--warn)}
main{padding:16px 18px 36px;max-width:1800px;margin:auto}.grid{display:grid;gap:12px}.kpis{grid-template-columns:repeat(8,minmax(125px,1fr))}.layout{grid-template-columns:minmax(420px,1.35fr) minmax(360px,1fr);margin-top:12px}.charts{grid-template-columns:repeat(2,minmax(300px,1fr));margin-top:12px}.bottom{grid-template-columns:1.1fr .9fr .9fr;margin-top:12px}
.card{background:linear-gradient(180deg,var(--panel2),var(--panel));border:1px solid var(--border);border-radius:13px;box-shadow:0 8px 28px rgba(0,0,0,.18);overflow:hidden}.pad{padding:14px}.kpi{padding:12px 13px;min-height:86px}.kpi .label,.section-title{color:var(--muted);font-size:11px;font-weight:800;letter-spacing:.08em;text-transform:uppercase}.kpi .value{font-size:23px;font-weight:850;margin-top:6px;white-space:nowrap}.kpi .small{font-size:11px;color:var(--muted);margin-top:3px}.accent{color:var(--cyan)}.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.section-head{padding:12px 14px;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between}.section-head b{font-size:14px}.section-head span{color:var(--muted);font-size:11px}
canvas{display:block;width:100%;height:100%}.track-wrap{height:420px;position:relative}.track-overlay{position:absolute;left:14px;top:12px;display:flex;gap:7px;flex-wrap:wrap}.pill{background:rgba(9,13,19,.78);border:1px solid var(--border);border-radius:999px;padding:5px 9px;font-size:11px;color:var(--muted)}.pill b{color:var(--text)}
.controls{display:grid;grid-template-columns:1fr;gap:12px}.gauge-row{display:grid;grid-template-columns:82px 1fr 62px;gap:9px;align-items:center}.gauge-label{font-size:12px;color:var(--muted)}.bar{height:12px;border-radius:999px;background:#081019;border:1px solid #25364b;overflow:hidden;position:relative}.fill{height:100%;width:0;background:linear-gradient(90deg,#68d8ff,#809cff);transition:width .08s linear}.fill.brake{background:linear-gradient(90deg,#ffcb66,#ff6b7a)}.steerbar .center{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#506078}.steerfill{position:absolute;top:0;height:100%;background:linear-gradient(90deg,#c08cff,#68d8ff)}.num{text-align:right;font-variant-numeric:tabular-nums;font-size:12px}
.dual-title{display:flex;justify-content:space-between;color:var(--muted);font-size:10px;margin-bottom:5px}.mini-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:12px}.mini{padding:9px 10px;border:1px solid var(--border);border-radius:9px;background:#0b121c}.mini span{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.05em}.mini b{display:block;font-size:16px;margin-top:3px;font-variant-numeric:tabular-nums}
.chart{height:210px}.legend{display:flex;gap:12px;color:var(--muted);font-size:11px}.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px;background:var(--cyan)}.legend i.b{background:var(--purple)}
.table-wrap{max-height:330px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px}th,td{padding:8px 9px;border-bottom:1px solid #1c2838;text-align:right;font-variant-numeric:tabular-nums}th{position:sticky;top:0;background:#111925;color:var(--muted);font-size:10px;text-transform:uppercase}th:first-child,td:first-child{text-align:left}.reason{font-weight:700}.reason.finish{color:var(--good)}
.reward-list{display:grid;gap:7px}.reward-line{display:grid;grid-template-columns:120px 1fr 70px;gap:8px;align-items:center}.rbar{height:7px;background:#081019;border-radius:8px;overflow:hidden}.rfill{height:100%;background:var(--cyan);transition:width .08s linear}.rfill.neg{background:#ff8d66}
.system-card .system-scroll{max-height:330px;overflow-y:auto;overflow-x:hidden;scrollbar-gutter:stable}.health-sections{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}.health-section{min-width:0}.health-section h3{margin:0 0 5px;color:var(--cyan);font-size:10px;line-height:1.4;font-weight:850;letter-spacing:.09em;text-transform:uppercase}.metric-list{display:grid;gap:2px}.metric-row{display:grid;grid-template-columns:minmax(108px,.8fr) minmax(0,1.2fr) auto;gap:8px;align-items:center;min-height:25px;padding:3px 0;border-bottom:1px solid rgba(35,48,68,.55);font-size:11px;line-height:1.35}.metric-label{color:var(--muted);min-width:0}.metric-value{min-width:0;text-align:right;font-weight:750;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.metric-badge{justify-self:end;min-width:0;border:1px solid var(--border);border-radius:999px;padding:1px 5px;color:var(--muted);font-size:9px;line-height:1.3;text-transform:uppercase;white-space:nowrap}.metric-badge:empty{display:none}.metric-badge.good{border-color:rgba(69,224,159,.45)}.metric-badge.warn{border-color:rgba(255,203,102,.45)}.metric-badge.bad{border-color:rgba(255,107,122,.45)}
.steerfill{transition:width .07s linear,left .07s linear}.progressbar{height:8px;background:#081019;border:1px solid #213047;border-radius:999px;overflow:hidden;margin-top:5px}.progressbar>div{height:100%;background:linear-gradient(90deg,#68d8ff,#45e09f);width:0;transition:width .08s linear}.footer-note{color:var(--muted);font-size:11px;padding-top:10px}
@media(max-width:1300px){.kpis{grid-template-columns:repeat(4,1fr)}.layout,.bottom{grid-template-columns:1fr}.charts{grid-template-columns:1fr 1fr}}@media(max-width:760px){.kpis{grid-template-columns:repeat(2,1fr)}.charts{grid-template-columns:1fr}.track-wrap{height:320px}header{padding:10px 12px;align-items:flex-start}.status-block{max-width:58%}.connection-meta{display:grid;justify-items:end;gap:2px}.layout{grid-template-columns:1fr}main{padding:10px}.health-sections{grid-template-columns:1fr}.metric-row{grid-template-columns:minmax(100px,.8fr) minmax(0,1.2fr) auto}}
/* Compact second-monitor layout: keep the whole dashboard visible at common 1080p-ish browser heights. */
@media (min-width:1400px){
 /* Desktop/second-monitor mode: the four major rows own the viewport. Dynamic
    telemetry can update text, but it can never make a card grow or push another
    section off-screen. */
 html,body{height:100%;overflow:hidden}
 body{font-size:14px;line-height:1.24}
 header{height:52px;padding:8px 16px;gap:10px}
 .brand{gap:10px}.logo{width:31px;height:31px;border-radius:9px}.title{font-size:18px}.subtitle{font-size:11px}.status{font-size:11px;gap:7px}.dot{width:8px;height:8px}.connection-meta{font-size:9px;gap:2px 9px}
 main{height:calc(100vh - 52px);padding:8px 10px 9px;max-width:none;display:grid;grid-template-rows:74px minmax(0,2.05fr) minmax(0,.92fr) minmax(0,1.02fr);gap:8px;overflow:hidden}
 main>.grid{min-height:0;height:100%;gap:8px}.layout,.charts,.bottom{margin-top:0;min-height:0}
 .card{border-radius:11px;min-height:0;height:100%;overflow:hidden}.kpi{padding:8px 11px 10px;min-height:0;height:74px;display:flex;flex-direction:column;min-width:0}.kpi .label{font-size:10px;line-height:1.05;flex:0 0 auto}.kpi .value{font-size:22px;line-height:1.02;margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0;flex:0 0 auto}.kpi .small{font-size:10px;line-height:1.05;margin-top:auto;padding-top:4px;padding-bottom:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}.kpi .progressbar{margin-top:auto;margin-bottom:1px;flex:0 0 6px}.progressbar{height:6px;margin-top:4px}
 .section-head{height:34px;padding:7px 11px;flex:0 0 34px}.section-head b{font-size:13px}.section-head span{font-size:10px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:55%}
 .layout{grid-template-columns:minmax(0,1.35fr) minmax(0,1fr)}.layout>.card{display:flex;flex-direction:column}.track-wrap{height:auto;min-height:0;flex:1 1 auto;position:relative}.track-overlay{left:10px;top:9px;gap:5px}.pill{padding:4px 7px;font-size:10px}
 .layout .pad{min-height:0;overflow:hidden;flex:1 1 auto;padding:9px}.controls{gap:7px}.dual-title{font-size:10px;margin-bottom:4px}.gauge-row{grid-template-columns:74px 1fr 60px;gap:7px}.gauge-label,.num{font-size:11px}.bar{height:10px}
 .mini-grid{grid-template-columns:repeat(5,minmax(0,1fr));gap:6px;margin-top:7px}.mini{padding:6px 7px;border-radius:8px;min-width:0;overflow:hidden}.mini span{font-size:9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.mini b{font-size:14px;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 .charts{grid-template-columns:repeat(4,minmax(0,1fr))}.charts>.card{display:flex;flex-direction:column}.chart{height:auto;min-height:0;flex:1 1 auto}.legend{gap:7px;font-size:10px}.legend i{width:8px;height:8px;margin-right:4px}
 .bottom{grid-template-columns:1.15fr .95fr .95fr}.bottom>.card{height:100%;min-height:0;display:flex;flex-direction:column}.table-wrap{max-height:none;min-height:0;overflow:auto;flex:1 1 auto}table{font-size:11px;table-layout:fixed}th,td{padding:5px 6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}th{font-size:9px}
 .reward-list{gap:3px;min-height:0}.reward-line{font-size:11px;min-height:0;grid-template-columns:100px 1fr 58px;gap:6px}.rbar{height:6px}.bottom .pad{padding:6px 9px;min-height:0;overflow:hidden;flex:1 1 auto}.system-card .system-scroll{max-height:none;overflow-y:auto;overflow-x:hidden}.health-sections{display:grid;grid-template-columns:1fr;gap:8px}.health-section h3{font-size:9px;line-height:1.3;margin-bottom:2px}.metric-list{gap:0}.metric-row{grid-template-columns:minmax(98px,.8fr) minmax(0,1.2fr) auto;gap:6px;min-height:22px;padding:2px 0;font-size:10px;line-height:1.3}.metric-badge{font-size:8px;padding:1px 4px}.footer-note{display:none}
}
</style>
</head>
<body>
<header><div class="brand"><div class="logo"></div><div><div class="title-row"><div class="title">TMRL Live</div><span id="modeBadge" class="mode-badge">STARTING</span></div><div class="subtitle" id="experiment">Trackmania pure-RL dashboard</div></div></div><div class="status-block"><div id="status" class="status starting"><span class="dot"></span><span id="statusText">STARTING</span></div><div class="connection-meta" aria-live="polite"><span id="connectionDetail">Waiting for dashboard server</span><span id="lastSuccess">Last success —</span><span id="age">Data age —</span><span id="sessionBinding">Session —</span><span id="pollError" class="poll-error"></span></div></div></header>
<main>
<div class="grid kpis">
  <div class="card kpi"><div class="label">Observed training best</div><div class="value good" id="bestLap">—</div><div class="small" id="bestLapDelta">training only · not evaluation champion</div></div>
  <div class="card kpi"><div class="label">Current lap</div><div class="value" id="currentLap">—</div><div class="small" id="racePhase">—</div></div>
  <div class="card kpi"><div class="label"><span>Progress</span><span id="progressPct" style="float:right;color:#8aa0bd;font-weight:700">—%</span></div><div class="value accent" id="progress">—</div><div class="progressbar"><div id="progressFill"></div></div></div>
  <div class="card kpi"><div class="label">Speed</div><div class="value" id="speed">—</div><div class="small" id="lateral">lateral —</div></div>
  <div class="card kpi"><div class="label">Environment</div><div class="value" id="envSteps">—</div><div class="small" id="episode">episode —</div></div>
  <div class="card kpi"><div class="label">Updates</div><div class="value" id="updates">—</div><div class="small" id="actorRev">actor —</div></div>
  <div class="card kpi"><div class="label">Finishes</div><div class="value good" id="finishes">—</div><div class="small" id="finishRate">rate —</div></div>
  <div class="card kpi"><div class="label">Replay</div><div class="value" id="replay">—</div><div class="small" id="protectedReplay">protected —</div></div>
</div>

<div class="grid layout">
 <section class="card"><div class="section-head"><b>Live track</b><span id="trackStatus">position / centerline</span></div><div class="track-wrap"><canvas id="track"></canvas><div class="track-overlay"><div class="pill">CP <b id="checkpoint">—</b></div><div class="pill">Max <b id="maxProgress">—</b></div><div class="pill">Reward <b id="stepReward">—</b></div><div class="pill">Policy lag <b id="policyLag">—</b></div></div></div></section>
 <section class="card"><div class="section-head"><b>Controls + learner</b><span id="controlSemantics">—</span></div><div class="pad controls">
   <div><div class="dual-title"><span>POLICY REQUEST</span><span>GAME INPUT</span></div>
   <div class="gauge-row"><div class="gauge-label">Steering</div><div class="bar steerbar"><span class="center"></span><span class="steerfill" id="steerFill"></span></div><div class="num"><span id="steer">—</span> / <span id="inputSteer">—</span></div></div>
   <div class="gauge-row"><div class="gauge-label">Throttle</div><div class="bar"><div class="fill" id="gasFill"></div></div><div class="num"><span id="gas">—</span> / <span id="inputGas">—</span></div></div>
   <div class="gauge-row"><div class="gauge-label">Brake</div><div class="bar"><div class="fill brake" id="brakeFill"></div></div><div class="num"><span id="brake">—</span> / <span id="inputBrake">—</span></div></div></div>
   <div class="mini-grid">
    <div class="mini"><span>Actor loss</span><b id="actorLoss">—</b></div><div class="mini"><span>Critic loss</span><b id="criticLoss">—</b></div>
    <div class="mini"><span>Entropy α</span><b id="alpha">—</b></div><div class="mini"><span>Policy entropy</span><b id="entropy">—</b></div>
    <div class="mini"><span>Q mean</span><b id="qMean">—</b></div><div class="mini"><span>Target Q</span><b id="targetQ">—</b></div>
    <div class="mini"><span>Actor grad</span><b id="actorGrad">—</b></div><div class="mini"><span>Critic grad</span><b id="criticGrad">—</b></div>
    <div class="mini"><span>Update time</span><b id="updateMs">—</b></div><div class="mini"><span>Sync lag</span><b id="syncLag">—</b></div>
    <div class="mini"><span>Quantile spread</span><b id="quantileSpread">—</b></div><div class="mini"><span>Critic disagreement</span><b id="criticDisagreement">—</b></div>
    <div class="mini"><span>Actor step KL</span><b id="actorStepKl">—</b></div><div class="mini"><span>KL rollbacks</span><b id="actorRollbacks">—</b></div>
   </div>
 </div></section>
</div>

<div class="grid charts">
 <section class="card"><div class="section-head"><b>Progress</b><div class="legend"><span><i></i>current</span><span><i class="b"></i>episode max</span></div></div><div class="chart"><canvas id="progressChart"></canvas></div></section>
 <section class="card"><div class="section-head"><b>Speed</b><span>km/h</span></div><div class="chart"><canvas id="speedChart"></canvas></div></section>
 <section class="card"><div class="section-head"><b>Episode return</b><span>current shaping return / rolling 100</span></div><div class="chart"><canvas id="rewardChart"></canvas></div></section>
 <section class="card"><div class="section-head"><b>Observed training best progression</b><span>training laps · not evaluation champions</span></div><div class="chart"><canvas id="bestChart"></canvas></div></section>
</div>

<div class="grid bottom">
 <section class="card"><div class="section-head"><b>Recent episodes</b><span id="episodeSummary">—</span></div><div class="table-wrap"><table><thead><tr><th>Episode</th><th>Result</th><th>Max m</th><th>Lap</th><th>Shaping return</th><th>Steps</th></tr></thead><tbody id="episodeRows"></tbody></table></div></section>
 <section class="card"><div class="section-head"><b>Shaping components</b><span id="rewardScaleLabel">fixed reward-point scale</span></div><div class="pad reward-list" id="rewards"></div></section>
 <section class="card system-card"><div class="section-head"><b>System status</b><span>read-only · display only</span></div><div class="pad system-scroll" id="health"><div class="health-sections"><section class="health-section"><h3>Transport</h3><div class="metric-list" id="transportHealth"></div></section><section class="health-section"><h3>Safety and lifecycle</h3><div class="metric-list" id="safetyHealth"></div></section><section class="health-section"><h3>Model and checkpoints</h3><div class="metric-list" id="modelHealth"></div></section><section class="health-section"><h3>Hardware</h3><div class="metric-list" id="hardwareHealth"></div></section></div></div><div class="pad footer-note">Keep Trackmania foreground while training. Dashboard and network failures are display-only and never send controls or request a reset.</div></section>
</div>
</main>
<script>
const $=id=>document.getElementById(id); let state=null; let smoothCar=null,targetCar=null,lastTrack=null,lastTrackLatest=null,lastTrackFrame=0;
const POLL_RECONNECT_MISSES=2,POLL_OFFLINE_MISSES=6,POLL_TIMEOUT_MS=1800;
const connection={nextRequestId:0,appliedRequestId:0,misses:0,lastSuccessUnixMs:null,lastPayload:null,lastServerState:'STARTING',lastError:'',sessionId:null,dataAgeAtSuccess:null,timer:null,loopActive:false,stopped:false};
const fmt=(v,d=2)=>Number.isFinite(Number(v))?Number(v).toFixed(d):'—';
const intfmt=v=>Number.isFinite(Number(v))?Math.round(Number(v)).toLocaleString():'—';
const ms=v=>Number.isFinite(Number(v))?(Number(v)/1000).toFixed(3)+' s':'—';
const pct=v=>Number.isFinite(Number(v))?(Number(v)*100).toFixed(1)+'%':'—';
const firstValue=(...values)=>values.find(v=>v!==undefined&&v!==null&&v!=='');
function resizeCanvas(c){const r=c.getBoundingClientRect(),d=devicePixelRatio||1,w=Math.max(1,Math.floor(r.width*d)),h=Math.max(1,Math.floor(r.height*d));if(c.width!==w||c.height!==h){c.width=w;c.height=h;}return {ctx:c.getContext('2d'),w,h,d};}
function lineChart(id,series,opts={}){const c=$(id),{ctx,w,h}=resizeCanvas(c);ctx.clearRect(0,0,w,h);const pad={l:48,r:12,t:14,b:28};const W=w-pad.l-pad.r,H=h-pad.t-pad.b;ctx.strokeStyle='#243249';ctx.lineWidth=1;for(let i=0;i<5;i++){let y=pad.t+H*i/4;ctx.beginPath();ctx.moveTo(pad.l,y);ctx.lineTo(w-pad.r,y);ctx.stroke();}
 let vals=[];for(const s of series) for(const p of s.data) if(Number.isFinite(p)) vals.push(p);let lo=opts.min??Math.min(...vals,0),hi=opts.max??Math.max(...vals,1);if(!Number.isFinite(lo)||!Number.isFinite(hi)||lo===hi){lo=0;hi=1} const n=Math.max(...series.map(s=>s.data.length),2);
 ctx.fillStyle='#75859b';ctx.font=`${10*(devicePixelRatio||1)}px system-ui`;ctx.textAlign='right';for(let i=0;i<5;i++){let val=hi-(hi-lo)*i/4;ctx.fillText(opts.format?opts.format(val):val.toFixed(1),pad.l-7,pad.t+H*i/4+3*(devicePixelRatio||1));}
 const colors=['#68d8ff','#c08cff','#45e09f','#ffcb66'];series.forEach((s,si)=>{ctx.strokeStyle=s.color||colors[si%colors.length];ctx.lineWidth=2*(devicePixelRatio||1);ctx.beginPath();let begun=false;s.data.forEach((v,i)=>{if(!Number.isFinite(v))return;let x=pad.l+W*(i/Math.max(1,n-1)),y=pad.t+H*(1-(v-lo)/(hi-lo));if(!begun){ctx.moveTo(x,y);begun=true}else ctx.lineTo(x,y)});ctx.stroke();});}
function drawTrack(track,latest){const c=$('track'),{ctx,w,h}=resizeCanvas(c);ctx.clearRect(0,0,w,h);ctx.fillStyle='#0b111a';ctx.fillRect(0,0,w,h);let pts=(track&&track.points)||[];if(!pts.length){ctx.fillStyle='#75859b';ctx.font=`${14*(devicePixelRatio||1)}px system-ui`;ctx.textAlign='center';ctx.fillText('Centerline unavailable — live telemetry still active',w/2,h/2);return;}
// The centerline is ordered start -> finish by the progress system.  Render it in
// driver-relative coordinates instead of arbitrary world X/Z: start direction is
// always up-screen. Trackmania's X/Z handedness means the cross-product below
// is already screen-left, so do not negate it (negating it mirrors the course).
let p0=pts[0],headingPoint=pts[Math.min(pts.length-1,6)];for(let i=1;i<pts.length;i++){let dx=pts[i][0]-p0[0],dz=pts[i][1]-p0[1];if(Math.hypot(dx,dz)>=20){headingPoint=pts[i];break;}}let hdx=headingPoint[0]-p0[0],hdz=headingPoint[1]-p0[1],hn=Math.hypot(hdx,hdz)||1,hx=hdx/hn,hz=hdz/hn;const local=p=>{let dx=p[0]-p0[0],dz=p[1]-p0[1],forward=dx*hx+dz*hz,left=hx*dz-hz*dx;return[left,forward]};let localPts=pts.map(local),car=null;if(latest&&latest.position&&Number.isFinite(latest.position.x)&&Number.isFinite(latest.position.z))car=local([latest.position.x,latest.position.z]);let xs=localPts.map(p=>p[0]),ys=localPts.map(p=>p[1]);if(car){xs.push(car[0]);ys.push(car[1])}let minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys),spanX=Math.max(1,maxX-minX),spanY=Math.max(1,maxY-minY),pad=34*(devicePixelRatio||1),scale=Math.min((w-2*pad)/spanX,(h-2*pad)/spanY);const tx=x=>w/2+(x-(minX+maxX)/2)*scale,ty=y=>h/2-(y-(minY+maxY)/2)*scale;ctx.strokeStyle='#31415a';ctx.lineWidth=7*(devicePixelRatio||1);ctx.lineJoin='round';ctx.lineCap='round';ctx.beginPath();localPts.forEach((p,i)=>i?ctx.lineTo(tx(p[0]),ty(p[1])):ctx.moveTo(tx(p[0]),ty(p[1])));ctx.stroke();ctx.strokeStyle='#68d8ff';ctx.lineWidth=2*(devicePixelRatio||1);ctx.stroke();
// Make course direction unambiguous.
let sx=tx(localPts[0][0]),sy=ty(localPts[0][1]),ex=tx(localPts[localPts.length-1][0]),ey=ty(localPts[localPts.length-1][1]);ctx.fillStyle='#68d8ff';ctx.beginPath();ctx.arc(sx,5*(devicePixelRatio||1)+sy,4*(devicePixelRatio||1),0,Math.PI*2);ctx.fill();ctx.font=`${10*(devicePixelRatio||1)}px system-ui`;ctx.textAlign='left';ctx.textBaseline='middle';ctx.fillText('START',sx+7*(devicePixelRatio||1),sy);ctx.fillStyle='#c08cff';ctx.beginPath();ctx.arc(ex,ey,4*(devicePixelRatio||1),0,Math.PI*2);ctx.fill();ctx.fillText('FINISH',ex+7*(devicePixelRatio||1),ey);
if(car){let x=tx(car[0]),y=ty(car[1]);ctx.fillStyle='#45e09f';ctx.beginPath();ctx.arc(x,y,7*(devicePixelRatio||1),0,Math.PI*2);ctx.fill();ctx.strokeStyle='#ecf3ff';ctx.lineWidth=2*(devicePixelRatio||1);ctx.stroke();}}
function setTrackTarget(track,latest){lastTrack=track;lastTrackLatest=latest;let p=latest&&latest.position;if(!p||!Number.isFinite(Number(p.x))||!Number.isFinite(Number(p.z)))return;let next={x:Number(p.x),z:Number(p.z)};if(!smoothCar||Math.hypot(next.x-smoothCar.x,next.z-smoothCar.z)>80)smoothCar={...next};targetCar=next;}
function animateTrack(ts){if(lastTrack&&ts-lastTrackFrame>=33){lastTrackFrame=ts;if(smoothCar&&targetCar){smoothCar.x+=(targetCar.x-smoothCar.x)*0.42;smoothCar.z+=(targetCar.z-smoothCar.z)*0.42;}let latest=lastTrackLatest||{};if(smoothCar)latest={...latest,position:{...(latest.position||{}),x:smoothCar.x,z:smoothCar.z}};drawTrack(lastTrack,latest);}requestAnimationFrame(animateTrack);}
function steerGauge(v){v=Math.max(-1,Math.min(1,Number(v)||0));let el=$('steerFill');if(v>=0){el.style.left='50%';el.style.width=(v*50)+'%'}else{el.style.left=(50+v*50)+'%';el.style.width=(-v*50)+'%'}}
function setMetric(sectionId,label,value,cls='',badge=''){let row=document.createElement('div'),labelNode=document.createElement('span'),valueNode=document.createElement('b'),badgeNode=document.createElement('span'),text=value==null||value===''?'N/A':String(value);row.className='metric-row';labelNode.className='metric-label';labelNode.textContent=label;valueNode.className='metric-value '+cls;valueNode.textContent=text;valueNode.title=text;badgeNode.className='metric-badge '+cls;badgeNode.textContent=badge;row.append(labelNode,valueNode,badgeNode);$(sectionId).appendChild(row)}
function clearMetrics(){['transportHealth','safetyHealth','modelHealth','hardwareHealth'].forEach(id=>$(id).replaceChildren())}
function render(s){state=s;let c=s.collector||{},m=c.latest_step||{},l=s.learner||{},snap=l.learner||{},ls=l.latest_step||{},lm=ls.last_metrics||{},cfg=s.config||{},track=s.track||{},tr=m.transport||{},policy=m.policy||{},ready=s.ready||{},gpu=l.gpu||ready.gpu||{},binding=s.session_binding||{},op=s.operator||{},roles=op.checkpoint_roles||{};
 let lapAudit=op.lap_time_audit||{},trainingLap=lapAudit.training_observed||{},eligibleLap=lapAudit.eligible_evaluation_champion||{},performanceGate=op.performance_gate||{},operation=op.operation||{},learning=op.learning||{},replayState=op.replay||{},loadedChampion=op.champion||op.current_loaded_play_model,runEnd=c.run_end||{},terminalAudit=runEnd.failure_reset_audit||{},terminalReset=terminalAudit.reset_status||null,reset=m.reset_status||m.reset_lifecycle||m.last_reset||terminalReset||op.reset_status||op.last_reset||{},watchdog=m.watchdog_status||terminalAudit.watchdog_status||op.watchdog_status||{},winSafety=s.windows_runtime_safety||{};
 let operationLabel=operation.kind==='play_best'?`PLAY ONLY · ${String(operation.mode||'play').replaceAll('_',' ')}`:operation.kind==='training'?`TRAINING · ${String(operation.mode||'').toUpperCase()}`:'IDLE',modeLabel=operation.kind==='play_best'?`PLAY ONLY — LEARNING DISABLED`:operation.kind==='training'?`${operationLabel} — LEARNING ENABLED`:'IDLE — NO CONTROLLER';$('modeBadge').textContent=modeLabel;$('modeBadge').className='mode-badge '+(operation.kind==='training'?'good':operation.kind==='play_best'?'warn':'');$('modeBadge').title=modeLabel;
 $('experiment').textContent=(cfg.experiment_name||l.run_id||'Trackmania RL')+' · '+(cfg.control_semantics||'control');
 $('bestLap').textContent=ms(firstValue(trainingLap.time_ms,snap.best_finish_time_ms));$('currentLap').textContent=ms(m.race_time_ms);$('racePhase').textContent=(m.race_phase||'—').replaceAll('_',' ');let len=track.length_m||snap.best_progress_m||3000;let progressPct=Math.max(0,Math.min(100,(Number(m.progress_m)||0)/Math.max(1,len)*100));$('progress').textContent=fmt(m.progress_m,0)+' m';$('progressPct').textContent=fmt(progressPct,1)+'%';$('progressFill').style.width=progressPct+'%';$('speed').textContent=fmt((Number(m.speed_mps)||0)*3.6,0)+' km/h';$('lateral').textContent='lateral '+fmt(m.projection&&m.projection.lateral_distance_m,1)+' m';$('envSteps').textContent=intfmt(snap.environment_steps||m.environment_step);$('episode').textContent='episode '+intfmt(m.episode);$('updates').textContent=intfmt(snap.training_updates||m.training_updates);$('actorRev').textContent='actor r'+intfmt(snap.actor_revision||policy.actor_revision);$('finishes').textContent=intfmt(m.finishes);$('finishRate').textContent='cumulative '+pct(m.finish_rate);$('replay').textContent=intfmt(snap.replay_size)+' / '+intfmt(cfg.replay_capacity);let ps=l.protected_success||{};$('protectedReplay').textContent='protected '+intfmt(ps.size)+' / '+intfmt(ps.capacity||cfg.protected_replay_capacity);$('checkpoint').textContent=intfmt(m.checkpoint_count);$('maxProgress').textContent=fmt(m.max_progress_m,0)+' m';$('stepReward').textContent=fmt(m.step_reward,3);$('policyLag').textContent=(Number(m.environment_step)-Number(policy.source_transition_id)||0)+' steps';$('controlSemantics').textContent=(cfg.control_semantics||'—')+(cfg.hold_watchdog_timeout_s?' · safety timeout '+Math.round(cfg.hold_watchdog_timeout_s*1000)+' ms':'');
 let a=m.requested_action||{},ri=m.rich_input||{},hybrid=['hybrid_sac','qrsac'].includes(cfg.algorithm_name);$('steer').textContent=fmt(a.steering,2);$('inputSteer').textContent=fmt(ri.input_steer,2);$('gas').textContent=hybrid?(Number(a.throttle)>=0.5?'ON':'OFF'):fmt(a.throttle,2);$('inputGas').textContent=hybrid?(Number(ri.input_gas)>=0.5?'ON':'OFF'):fmt(ri.input_gas,2);$('brake').textContent=hybrid?(Number(a.brake)>=0.5?'ON':'OFF'):fmt(a.brake,2);$('inputBrake').textContent=hybrid?(Number(ri.input_brake)>=0.5?'ON':'OFF'):fmt(ri.input_brake,2);steerGauge(a.steering);$('gasFill').style.width=Math.max(0,Math.min(100,(Number(a.throttle)||0)*100))+'%';$('brakeFill').style.width=Math.max(0,Math.min(100,(Number(a.brake)||0)*100))+'%';
 [['actorLoss','actor_loss'],['criticLoss','critic_loss'],['alpha','entropy_alpha'],['entropy','policy_entropy'],['qMean','q_mean'],['targetQ','target_q_mean'],['actorGrad','actor_gradient_norm'],['criticGrad','critic_gradient_norm'],['quantileSpread','quantile_spread'],['criticDisagreement','critic_disagreement'],['actorStepKl','step_kl']].forEach(([id,k])=>$(id).textContent=fmt(lm[k],4));$('actorRollbacks').textContent=intfmt(snap.policy_guard_actor_update_rollbacks);$('updateMs').textContent=fmt(ls.update_elapsed_ms,2)+' ms';$('syncLag').textContent=s.sync&&s.sync.step_lag!=null?s.sync.step_lag+' steps':'—';
 setTrackTarget(track,m);let hist=c.history||[];let nowMs=performance.now();if(!window._lastChartMs||nowMs-window._lastChartMs>=200){window._lastChartMs=nowMs;lineChart('progressChart',[{data:hist.map(x=>Number(x.progress_m)),color:'#68d8ff'},{data:hist.map(x=>Number(x.max_progress_m)),color:'#c08cff'}],{min:0,max:len,format:v=>Math.round(v)});lineChart('speedChart',[{data:hist.map(x=>Number(x.speed_mps)*3.6)}],{min:0,format:v=>Math.round(v)});lineChart('rewardChart',[{data:hist.map(x=>Number(x.episode_reward)),color:'#68d8ff'},{data:hist.map(x=>Number(x.rolling_episode_reward_100)),color:'#c08cff'}],{min:0,format:v=>v.toFixed(0)});let bt=(c.best_times||[]).map(x=>Number(x.finish_time_ms)/1000);lineChart('bestChart',[{data:bt,color:'#45e09f'}],{format:v=>v.toFixed(1)});}
 let eps=(c.episodes||[]).slice(-18).reverse();$('episodeRows').innerHTML=eps.map(e=>`<tr><td>${intfmt(e.episode)}</td><td class="reason ${e.reason==='finish'?'finish':''}">${e.reason||'—'}</td><td>${fmt(e.max_progress_m,0)}</td><td>${e.finish_time_ms?ms(e.finish_time_ms):'—'}</td><td>${fmt(e.reward,2)}</td><td>${intfmt(e.steps)}</td></tr>`).join('');let last100=(c.episodes||[]).slice(-100),fin=last100.filter(e=>e.reason==='finish').length;$('episodeSummary').textContent=last100.length?`${fin}/${last100.length} recent finishes`:'waiting for episodes';
 let rc=m.episode_reward_components||{};$('rewards').innerHTML='';let progressScale=Math.abs(Number(cfg.reward_progress_per_m)||0.05)*Math.max(1,len),finishScale=Math.abs(Number(cfg.reward_finish)||100),rewardScale=Math.max(1,progressScale,finishScale);$('rewardScaleLabel').textContent='magnitude on ±'+fmt(rewardScale,0)+' reward-point scale';Object.entries(rc).forEach(([k,v])=>{let row=document.createElement('div');row.className='reward-line';let n=Number(v)||0,width=Math.min(100,Math.abs(n)/rewardScale*100),klass=n<0?'rfill neg':'rfill';row.innerHTML=`<span>${k}</span><div class="rbar"><div class="${klass}" style="width:${width}%"></div></div><b>${fmt(v,2)}</b>`;$('rewards').appendChild(row)});
  const checkpointText=value=>{if(!value)return'N/A';if(typeof value==='string')return value;return value.path||value.checkpoint||value.source||'N/A'},roleText=name=>checkpointText(roles[name]);
  clearMetrics();let liveGood=c.age_s!=null&&c.age_s<2.5,learnerGood=s.learner_live_age_s!=null&&s.learner_live_age_s<2.5,fatalMessage=firstValue(runEnd.failure_message,terminalAudit.failure_message),fatalType=firstValue(runEnd.failure_type,terminalAudit.failure_type),fatalDetail=fatalMessage?`${fatalType||'Failure'}: ${fatalMessage}`:'';
 setMetric('transportHealth','Collector telemetry',c.age_s==null?'missing':fmt(c.age_s,2)+' s old',liveGood?'good':'warn',liveGood?'live':'stale');
 setMetric('transportHealth','Learner telemetry',s.learner_live_age_s==null?'summary / ready':fmt(s.learner_live_age_s,1)+' s old',learnerGood?'good':'warn',learnerGood?'live':'waiting');
 setMetric('transportHealth','Replay writer',l.manual_or_demonstration_data===false?'pure RL · '+intfmt(snap.replay_total_inserted):'disabled / unknown',l.manual_or_demonstration_data===false?'good':'warn',l.manual_or_demonstration_data===false?'pure RL':'check');
 setMetric('transportHealth','Send rate',fmt(tr.send_rate_per_s,2)+' /s');
 setMetric('transportHealth','Queue / inflight',intfmt(tr.queue_depth)+' / '+intfmt(tr.inflight),(Number(tr.queue_depth)||0)===0?'good':'warn',(Number(tr.queue_depth)||0)===0?'clear':'queued');
 setMetric('transportHealth','Checkpoint lag',intfmt(tr.transport_checkpoint_lag||0)+' steps',(Number(tr.transport_checkpoint_lag)||0)===0?'good':'warn');
 setMetric('transportHealth','Reconnects',intfmt(tr.reconnects||0),(Number(tr.reconnects)||0)===0?'good':'warn');
 setMetric('transportHealth','Backpressure',tr.soft_backpressure?'ACTIVE':'clear',tr.soft_backpressure?'bad':'good',tr.soft_backpressure?'active':'clear');
 setMetric('safetyHealth','Session binding',binding.observed?(binding.ok?'verified':(binding.reasons||[]).join('; ')):'waiting',binding.ok?'good':(binding.observed?'bad':'warn'),binding.ok?'verified':(binding.observed?'error':'waiting'));
 setMetric('safetyHealth','Bridge / map',m.map_uid_fingerprint?`${cfg.bridge_port||8477} · ${intfmt(m.map_uid_fingerprint)}`:'N/A',m.map_uid_fingerprint===cfg.expected_map_uid_fingerprint?'good':'warn');
 setMetric('safetyHealth','Race lifecycle',m.race_phase||'N/A',m.race_phase==='active'?'good':'warn');
  setMetric('safetyHealth','Last reset reason',firstValue(m.last_reset_reason,reset.last_reset_reason,reset.reason_code,reset.reason),'');
  setMetric('safetyHealth','Reset source',firstValue(m.reset_source,reset.reset_source,reset.source),'');
  setMetric('safetyHealth','Reset command ID',firstValue(m.reset_command_id,reset.reset_command_id,reset.command_id),'');
  setMetric('safetyHealth','Reset episode',firstValue(m.reset_episode,reset.episode_reset_occurred_in,reset.episode_id),'');
  setMetric('safetyHealth','Time since reset',Number.isFinite(Number(firstValue(m.time_since_last_reset_s,reset.time_since_last_reset_s,reset.age_s)))?fmt(firstValue(m.time_since_last_reset_s,reset.time_since_last_reset_s,reset.age_s),1)+' s':'N/A');
  setMetric('safetyHealth','Unexpected mid-lap resets',intfmt(firstValue(m.unexpected_mid_lap_reset_count,reset.unexpected_mid_lap_reset_count,0)),Number(firstValue(m.unexpected_mid_lap_reset_count,reset.unexpected_mid_lap_reset_count,0))===0?'good':'bad');
  setMetric('safetyHealth','Watchdog',firstValue(watchdog.status,watchdog.failure_message,'clear'),watchdog.project_restart_sent?'bad':'good',watchdog.project_restart_sent?'restart sent':'no restart');
  let safetyDisplay=s.windows_runtime_safety_display||{};
  setMetric('safetyHealth','Windows keep-awake',firstValue(safetyDisplay.keep_awake_value,'UNVERIFIED'),firstValue(safetyDisplay.keep_awake_tone,'warn'),firstValue(safetyDisplay.keep_awake_detail,'current controller owner not confirmed'));
  setMetric('safetyHealth','Unattended preflight',firstValue(safetyDisplay.unattended_value,'UNVERIFIED'),firstValue(safetyDisplay.unattended_tone,'warn'),firstValue(safetyDisplay.unattended_detail,'reported evidence unavailable'));
  setMetric('safetyHealth','Run outcome',fatalDetail?'FAILED CLOSED':(c.run_end?firstValue(runEnd.stopped_reason,'stopped'):'active'),fatalDetail?'bad':(c.run_end?'warn':'good'),fatalDetail?'action required':(c.run_end?'stopped':'running'));
  if(fatalDetail)setMetric('safetyHealth','Action required','Controls are neutral. Inspect the terminal and reset-events.jsonl before restarting. '+fatalDetail,'bad','failed closed');
  setMetric('modelHealth','Operation',operationLabel,operation.kind==='play_best'?'warn':(operation.kind==='training'?'good':''),operation.kind==='play_best'?'learning disabled':(learning.enabled?'learning':'idle'));
  setMetric('modelHealth','Replay writes',replayState.writes===true?'ENABLED':replayState.writes===false?'DISABLED':'N/A',replayState.writes===false&&operation.kind==='play_best'?'good':(replayState.writes===true?'good':''));
  setMetric('modelHealth','Algorithm',`${cfg.algorithm_name||'N/A'} · ${cfg.critic_type||'N/A'} · n=${cfg.n_step??'N/A'} · q=${cfg.num_quantiles??'N/A'}`,cfg.algorithm_name==='qrsac'?'good':'',cfg.algorithm_name==='qrsac'?'QR-SAC':'');
  setMetric('modelHealth','Fastest observed training lap',ms(firstValue(trainingLap.time_ms,snap.best_finish_time_ms)),trainingLap.evaluation_eligible===false?'warn':'good',trainingLap.evaluation_eligible===false?'training only':'observed');
  setMetric('modelHealth','Observed-lap eligibility',firstValue(trainingLap.label,lapAudit.operator_note,'N/A'),trainingLap.evaluation_eligible===false?'warn':'',trainingLap.evaluation_eligible===false?'not playable':'');
  setMetric('modelHealth','Fastest eligible evaluation champion',eligibleLap.time_ms?`${ms(eligibleLap.time_ms)} · ${roleText('evaluation_champion')}`:roleText('evaluation_champion'),'good','playable');
  setMetric('modelHealth','Current loaded play model',checkpointText(loadedChampion));
 setMetric('modelHealth','Latest checkpoint',roleText('latest'));
 setMetric('modelHealth','Checkpoint watermark',snap.checkpointed_transition_id==null?'N/A':intfmt(snap.checkpointed_transition_id));
 setMetric('modelHealth','Last stable training checkpoint',roleText('last_stable'));
 setMetric('modelHealth','Rollback checkpoint',roleText('rollback'));
 setMetric('modelHealth','Deterministic performance gate',firstValue(performanceGate.status,'NOT RUN'),performanceGate.status==='candidate_eligible_for_explicit_promotion'?'good':(performanceGate.status?'bad':'warn'),performanceGate.status?'stable pointer unchanged':'promotion blocked');
 setMetric('hardwareHealth','GPU',gpu.silent_cpu_fallback===false?`${gpu.device_name||'GPU'} · ${gpu.architecture||'N/A'}`:'N/A',gpu.silent_cpu_fallback===false?'good':'warn',gpu.silent_cpu_fallback===false?'verified':'check');
 setMetric('hardwareHealth','Learner device',firstValue(gpu.probe_device,Array.isArray(gpu.parameter_devices)?gpu.parameter_devices.join(', '):gpu.parameter_devices,l.effective_learner_device));
 setMetric('hardwareHealth','Actor device',firstValue((c.run_start||{}).effective_actor_device,m.effective_actor_device,'CPU inference'));
 setMetric('hardwareHealth','Control semantics',cfg.control_semantics||'N/A',String(cfg.control_semantics||'').startsWith('latched_')?'good':'');
 setMetric('hardwareHealth','Safety timeout',cfg.hold_watchdog_timeout_s?Math.round(cfg.hold_watchdog_timeout_s*1000)+' ms':'N/A');
}
function sessionFor(payload){let op=payload&&payload.operator||{},learner=payload&&payload.learner||{},ready=payload&&payload.ready||{};return firstValue(op.session_tag,learner.run_id,ready.run_id,null)}
function classifyPayload(payload){let serverState=String(payload.status||'offline').toLowerCase(),collector=payload.collector||{},runEnd=collector.run_end||{},age=Number(collector.age_s),session=sessionFor(payload),staleOldSession=Boolean(session&&collector.run_start&&(collector.run_end||Number.isFinite(age)&&age>=2.5)),fatal=firstValue(runEnd.failure_message,runEnd.failure_type);if(serverState==='live')return{state:'LIVE',detail:'server reachable · active session',staleOldSession:false};if(fatal)return{state:'STOPPED',detail:'run failed closed · controls neutral · inspect terminal and reset log',staleOldSession:true};if(serverState==='stopped'||collector.run_end)return{state:'STOPPED',detail:'run stopped normally · final data retained',staleOldSession:true};if(serverState==='waiting')return{state:'STARTING',detail:'server reachable · waiting for run start',staleOldSession:false};if(serverState==='identity_error')return{state:'OFFLINE',detail:'server reachable · session binding error',staleOldSession:false};if(staleOldSession)return{state:'STOPPED',detail:'stale page · old-session snapshot only',staleOldSession:true};if(Number(payload.dashboard_uptime_s)<20)return{state:'STARTING',detail:'server reachable · waiting for session',staleOldSession:false};return{state:'OFFLINE',detail:'server reachable · no active session',staleOldSession:false}}
function refreshConnectionMeta(nowMs=Date.now()){if(connection.lastSuccessUnixMs==null){$('lastSuccess').textContent='Last success —';$('age').textContent='Data age —'}else{$('lastSuccess').textContent='Last success '+new Date(connection.lastSuccessUnixMs).toLocaleTimeString();let base=Number(connection.dataAgeAtSuccess),age=Number.isFinite(base)?base+Math.max(0,(nowMs-connection.lastSuccessUnixMs)/1000):Math.max(0,(nowMs-connection.lastSuccessUnixMs)/1000);$('age').textContent='Data age '+fmt(age,1)+' s'}let payload=connection.lastPayload||{},binding=payload.session_binding||{},bindingText=binding.observed?(binding.ok?'verified':'mismatch'):'unverified',session=connection.sessionId||'unbound';$('sessionBinding').textContent='Session '+session+' · '+bindingText;$('sessionBinding').title=$('sessionBinding').textContent;$('pollError').textContent=connection.lastError}
function showConnection(publicState,detail){connection.lastServerState=publicState;$('status').className='status '+publicState.toLowerCase();$('statusText').textContent=publicState;$('connectionDetail').textContent=detail;$('connectionDetail').title=detail;refreshConnectionMeta()}
function acceptSuccess(requestId,payload,nowMs=Date.now()){if(requestId<=connection.appliedRequestId)return false;connection.appliedRequestId=requestId;connection.misses=0;connection.lastError='';connection.lastSuccessUnixMs=nowMs;connection.lastPayload=payload;connection.sessionId=sessionFor(payload);let collector=payload.collector||{},serverAge=Number(collector.age_s);connection.dataAgeAtSuccess=Number.isFinite(serverAge)?serverAge:null;render(payload);let classified=classifyPayload(payload);showConnection(classified.state,classified.detail);return true}
function friendlyPollError(error){return error&&error.name==='AbortError'?'Poll timed out':'Dashboard server unreachable'}
function acceptFailure(requestId,error){if(requestId<=connection.appliedRequestId)return false;connection.appliedRequestId=requestId;connection.misses+=1;connection.lastError=friendlyPollError(error);if(connection.misses>=POLL_OFFLINE_MISSES){showConnection('OFFLINE',connection.sessionId?'server unreachable · stale old-session data retained':'dashboard server unreachable')}else if(connection.misses>=POLL_RECONNECT_MISSES){showConnection('RECONNECTING','temporary polling interruption · retry '+connection.misses+'/'+POLL_OFFLINE_MISSES)}else{let retained=connection.lastSuccessUnixMs==null?'STARTING':connection.lastServerState;showConnection(retained,'transient poll miss · retry 1/'+POLL_RECONNECT_MISSES)}return true}
async function pollOnce(fetcher){let requestId=++connection.nextRequestId,controller=new AbortController(),timeoutId=setTimeout(()=>controller.abort(),POLL_TIMEOUT_MS),delay=500;try{let request=fetcher||((url,options)=>window.fetch(url,options)),response=await request('/api/state',{cache:'no-store',signal:controller.signal});if(!response.ok)throw new Error('HTTP '+response.status);let payload=await response.json();if(!payload||typeof payload!=='object'||payload.schema_version!==1)throw new Error('invalid dashboard payload');acceptSuccess(requestId,payload);delay=payload.status==='live'?150:500}catch(error){acceptFailure(requestId,error);delay=connection.misses>=POLL_RECONNECT_MISSES?750:350}finally{clearTimeout(timeoutId)}return delay}
async function pollLoop(){if(connection.loopActive||connection.stopped)return;connection.loopActive=true;let delay=500;try{delay=await pollOnce()}finally{connection.loopActive=false;if(!connection.stopped)connection.timer=setTimeout(pollLoop,delay)}}
function stopPolling(){connection.stopped=true;if(connection.timer!=null)clearTimeout(connection.timer)}
window.__tmrlDashboardTest=Object.freeze({snapshot:()=>({...connection,lastPayload:connection.lastPayload}),acceptSuccess,acceptFailure,classifyPayload,pollOnce,stopPolling,constants:{reconnectMisses:POLL_RECONNECT_MISSES,offlineMisses:POLL_OFFLINE_MISSES},visualTargets:[[1732,864],[1920,1080],[1366,768]]});
window.addEventListener('resize',()=>state&&render(state));window.addEventListener('beforeunload',stopPolling);setInterval(()=>refreshConnectionMeta(),250);requestAnimationFrame(animateTrack);showConnection('STARTING','waiting for first dashboard response');pollLoop();
</script>
</body></html>"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "TMRLDashboard/1"

    def log_message(self, format: str, *args: object) -> None:
        return

    @property
    def dashboard_state(self) -> DashboardState:
        return self.server.dashboard_state  # type: ignore[attr-defined,no-any-return]

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/wait-dashboard.html"}:
            self._send(_DASHBOARD_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/state":
            body = json.dumps(
                self.dashboard_state.payload(),
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            self._send(body, "application/json; charset=utf-8")
            return
        if parsed.path == "/healthz":
            self._send(b'{"ok":true}', "application/json; charset=utf-8")
            return
        self._send(b"not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)


def create_dashboard_server(
    *,
    collector_events: Path,
    learner_root: Path,
    config_path: Path | None,
    project_root: Path,
    operator_state_path: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create, but do not start, a read-only loopback dashboard server."""

    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("dashboard must bind to loopback only")
    state = DashboardState(
        collector_events=collector_events,
        learner_root=learner_root,
        config_path=config_path,
        project_root=project_root,
        operator_state_path=operator_state_path,
    )
    server = ThreadingHTTPServer((host, port), _Handler)
    server.dashboard_state = state  # type: ignore[attr-defined]
    return server


def serve_dashboard(
    *,
    collector_events: Path,
    learner_root: Path,
    config_path: Path | None,
    project_root: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    server = create_dashboard_server(
        collector_events=collector_events,
        learner_root=learner_root,
        config_path=config_path,
        project_root=project_root,
        host=host,
        port=port,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()
