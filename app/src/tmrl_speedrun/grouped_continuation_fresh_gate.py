"""Query-only post-reset physical gate using the collector's existing telemetry pump.

No controller, socket, key, focus, model, replay or reset operation is created.
The caller has already performed the existing guarded owned-neutral restart.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tmrl_speedrun.bridge.pump import TelemetryPump
from tmrl_speedrun.environment import RealtimeTrackmaniaEnvironment, ResetResult
from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import FreshRaceIdentityGate
from tmrl_speedrun.types import RacePhase, TelemetryFrame
from tmrl_speedrun.windows_session_safety import (
    ForegroundSnapshot,
    _interactive_screen_saver_context,
    capture_foreground_snapshot,
)


def native_game_identity(pid: int, expected_created: int) -> dict[str, Any]:
    if os.name != "nt" or type(pid) is not int or pid <= 0:
        raise RuntimeError("native Trackmania query requires a positive Windows PID")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, arguments, result in (
        ("OpenProcess", [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32], ctypes.c_void_p),
        ("CloseHandle", [ctypes.c_void_p], ctypes.c_int),
        ("GetProcessId", [ctypes.c_void_p], ctypes.c_uint32),
        ("GetExitCodeProcess", [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int),
        ("GetProcessTimes", [ctypes.c_void_p] * 5, ctypes.c_int),
        (
            "QueryFullProcessImageNameW",
            [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_wchar_p, ctypes.c_void_p],
            ctypes.c_int,
        ),
    ):
        method = getattr(kernel, name)
        method.argtypes, method.restype = arguments, result
    handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY only, no terminate rights.
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:

        def read() -> tuple[int, int, int, int]:
            created, exited, system, user = (ctypes.c_uint64() for _ in range(4))
            code = ctypes.c_uint32()
            if not kernel.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(system),
                ctypes.byref(user),
            ) or (not kernel.GetExitCodeProcess(handle, ctypes.byref(code))):
                raise ctypes.WinError(ctypes.get_last_error())
            return int(kernel.GetProcessId(handle)), created.value, exited.value, code.value

        before = read()
        if before != (pid, expected_created, 0, 259):
            raise RuntimeError("retained Trackmania PID/birth/liveness differs from admission")
        size = ctypes.c_uint32(32768)
        image = ctypes.create_unicode_buffer(size.value)
        if not kernel.QueryFullProcessImageNameW(handle, 0, image, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        if Path(image.value).name.casefold() != "trackmania.exe" or read() != before:
            raise RuntimeError("Trackmania executable/kernel owner identity changed")
        return {
            "pid": pid,
            "creation_filetime_100ns": expected_created,
            "executable": image.value,
            "retained_query_only_handle": True,
        }
    finally:
        kernel.CloseHandle(handle)


def verified_bridge_version(pid: int) -> str:
    """Installed source equality, logged load, and actual game-owned rich listener.

    The bridge wire has no producer-version field. Do not infer a version from
    arbitrary rich frames or fabricate one when the existing load evidence is absent.
    This is a local runtime compatibility check, not cryptographic score authority.
    """
    from tools.grouped_persistence_benchmark_child import listener_owners

    root = Path(__file__).resolve().parents[2]
    installed = Path(os.environ["USERPROFILE"]) / "OpenplanetNext"
    plugin = installed / "Plugins/TMRLSpeedrunBridge"
    for name in ("Main.as", "info.toml"):
        current, expected = plugin / name, root / "openplanet/TMRLSpeedrunBridge" / name
        if (
            current.is_symlink()
            or expected.is_symlink()
            or (
                hashlib.sha256(current.read_bytes()).digest()
                != hashlib.sha256(expected.read_bytes()).digest()
            )
        ):
            raise RuntimeError("installed bridge differs from the pinned repository producer")
    info = tomllib.loads((plugin / "info.toml").read_text(encoding="utf-8"))
    version = info["meta"]["version"]
    log_path = installed / "Openplanet.log"
    if log_path.is_symlink() or not 0 < log_path.stat().st_size <= 4 * 1024 * 1024:
        raise RuntimeError("current Openplanet load evidence is unavailable")
    log = log_path.read_text(encoding="utf-8", errors="strict")
    events = re.findall(r"(Loaded|Unloaded) plugin 'TMRLSpeedrunBridge'([^\r\n]*)", log)
    if version != "0.1.4" or not events or events[-1] != ("Loaded", " (version 0.1.4)"):
        raise RuntimeError("current bridge v0.1.4 load evidence is absent or superseded")
    if listener_owners(8477) != [("127.0.0.1", pid)]:
        raise RuntimeError("rich bridge listener is not owned by admitted Trackmania")
    return str(version)


def gate_from_evidence(
    frames: Sequence[TelemetryFrame],
    *,
    reset: ResetResult,
    start_point: Sequence[float],
    snapshot: ForegroundSnapshot,
    native: Mapping[str, Any],
    window_station: str,
    thread_desktop: str,
    bridge_version: str,
    observed_ns: int,
) -> FreshRaceIdentityGate:
    """Pure exact evidence validation; fake unit tests call this without Windows."""
    if (
        len(frames) < 8
        or len(start_point) != 3
        or any(not math.isfinite(value) for value in start_point)
    ):
        raise RuntimeError("eight current ordered neutral frames and map-derived start required")
    first, last = frames[0], frames[-1]
    if first.receive_generation != reset.frame.receive_generation or (
        first.sequence < reset.frame.sequence
    ):
        raise RuntimeError("fresh evidence is not after the verified reset in SAME generation")
    for index, frame in enumerate(frames):
        if type(frame) is not TelemetryFrame:
            raise RuntimeError("fresh gate requires immutable decoded rich packets")
        for name in (
            "sequence",
            "plugin_time_ms",
            "session_id",
            "race_time_ms",
            "start_time_ms",
            "receive_generation",
            "received_monotonic_ns",
            "map_uid_fingerprint",
            "spawn_status",
            "race_state",
            "lap",
            "respawns",
        ):
            if type(getattr(frame, name)) is not int or getattr(frame, name) < 0:
                raise RuntimeError("fresh rich integer field is malformed: " + name)
        if (
            type(frame.valid) is not bool
            or type(frame.finished) is not bool
            or (
                type(frame.position) is not tuple
                or any(type(value) not in {float, int} for value in frame.position)
            )
            or any(
                type(value) not in {float, int}
                for value in (
                    frame.input_steer,
                    frame.input_gas,
                    frame.input_brake,
                    frame.speed_mps,
                )
            )
        ):
            raise RuntimeError("fresh rich validity/control/position field types are malformed")
        if (
            type(frame) is not TelemetryFrame
            or frame.protocol != "v1"
            or not frame.valid
            or frame.finished
            or frame.race_phase != RacePhase.ACTIVE
            or frame.map_uid_fingerprint != 8943129
            or frame.spawn_status != 2
            or frame.session_id != reset.frame.session_id
            or frame.start_time_ms != reset.frame.start_time_ms
            or frame.receive_generation != first.receive_generation
            or frame.receive_generation <= 0
            or frame.lap != reset.frame.lap
            or frame.respawns != reset.frame.respawns
            or not 0 < frame.race_time_ms <= 2500
            or any(
                not math.isfinite(value) or value != 0
                for value in (frame.input_steer, frame.input_gas, frame.input_brake)
            )
            or len(frame.position) != 3
            or any(not math.isfinite(value) for value in frame.position)
            or math.dist(frame.position, start_point) > 10.0
            or not math.isfinite(frame.speed_mps)
            or not 0 <= frame.speed_mps <= 1.0
        ):
            raise RuntimeError("current fresh race/neutral/starting-region evidence failed")
        if index and (
            frame.sequence != frames[index - 1].sequence + 1
            or frame.plugin_time_ms < frames[index - 1].plugin_time_ms
            # Python 3.12 Windows monotonic uses GetTickCount64 (15.625ms).
            # Several ordered 4ms packets legitimately share one receipt tick.
            # Require no clock reversal, exact sequences, and positive total
            # producer/receipt spans below; do not fabricate finer timestamps.
            or frame.received_monotonic_ns < frames[index - 1].received_monotonic_ns
            or frame.race_time_ms < frames[index - 1].race_time_ms
        ):
            raise RuntimeError("fresh gate packet order/provenance is ambiguous")
    if (
        not 0 <= observed_ns - last.received_monotonic_ns <= 250_000_000
        or not 0 < last.received_monotonic_ns - first.received_monotonic_ns <= 250_000_000
        or not 0 < last.plugin_time_ms - first.plugin_time_ms <= 250
        or bridge_version != "0.1.4"
        or not snapshot.foreground_is_trackmania
        or snapshot.foreground_is_null
        or not snapshot.input_desktop_opened
        or snapshot.input_desktop_name != "Default"
        or snapshot.process_session_id != snapshot.active_console_session_id
        or snapshot.foreground_pid != native["pid"]
        or snapshot.trackmania_pid != native["pid"]
        or snapshot.foreground_hwnd != snapshot.trackmania_hwnd
        or not snapshot.trackmania_alive
        or snapshot.trackmania_cloaked is not False
        or snapshot.trackmania_minimized is not False
        or snapshot.trackmania_visible is not True
        or snapshot.workstation_locked is not False
        or Path(snapshot.foreground_process_path or "").resolve()
        != Path(native["executable"]).resolve()
        or reset.projection.jump_rejected
        or reset.projection.off_track
        or not 0 <= reset.projection.arc_length_m <= 15.0
        or window_station != "WinSta0"
        or thread_desktop != "Default"
    ):
        raise RuntimeError("current owner/desktop/foreground/telemetry freshness failed")
    return FreshRaceIdentityGate(
        observed_monotonic_ns=observed_ns,
        process_id=int(native["pid"]),
        process_creation_filetime_100ns=int(native["creation_filetime_100ns"]),
        foreground_hwnd=int(snapshot.foreground_hwnd),
        trackmania_hwnd=int(snapshot.trackmania_hwnd or 0),
        windows_session_id=int(snapshot.process_session_id or 0),
        telemetry_session_id=last.session_id,
        receive_generation=last.receive_generation,
        first_sequence=first.sequence,
        last_sequence=last.sequence,
        start_time_ms=last.start_time_ms,
        race_time_ms=last.race_time_ms,
        frames=len(frames),
        controls=(last.input_steer, last.input_gas, last.input_brake),
        starting_region_verified=True,
        process_identity_verified=True,
        visible=True,
        minimized=False,
        cloaked=False,
        workstation_locked=False,
        valid=True,
        finished=False,
        input_desktop=snapshot.input_desktop_name,
        window_station=window_station,
        bridge_version=bridge_version,
    )


def capture_fresh_race_gate(
    environment: Any,
    reset: ResetResult,
    *,
    expected_owner: Mapping[str, Any],
) -> FreshRaceIdentityGate:
    entry_deadline_ns = time.monotonic_ns() + 1_000_000_000

    def require_within_deadline() -> None:
        if time.monotonic_ns() > entry_deadline_ns:
            # Blocking OS reads cannot be interrupted here. A late result is
            # rejected, never converted to fresh permission; controls stay neutral.
            raise RuntimeError("current physical gate exceeded its whole-observation deadline")

    if not isinstance(environment, RealtimeTrackmaniaEnvironment) or (
        type(reset) is not ResetResult or not isinstance(environment.pump, TelemetryPump)
    ):
        raise RuntimeError("fresh gate requires the real owned environment and SAME pump")
    pid = int(expected_owner["process_id"])
    created = int(expected_owner["process_creation_filetime_100ns"])
    native = native_game_identity(pid, created)
    require_within_deadline()
    version = verified_bridge_version(pid)
    require_within_deadline()
    station, desktop = _interactive_screen_saver_context(ctypes.windll.user32)
    require_within_deadline()
    first_snapshot = environment.pump.shutdown_snapshot()
    first = first_snapshot.frame
    if first is None:
        raise RuntimeError("fresh gate has no current telemetry anchor")
    deadline = time.monotonic_ns() + 250_000_000
    while time.monotonic_ns() <= deadline:
        last_snapshot = environment.pump.shutdown_snapshot()
        last = last_snapshot.frame
        if last is not None and last.sequence - first.sequence >= 7:
            frames = environment.pump.shutdown_telemetry_history(first, last)
            native_after = native_game_identity(pid, created)
            snapshot = capture_foreground_snapshot()
            require_within_deadline()
            if native_after != native or station is None or desktop is None:
                raise RuntimeError("native game owner/desktop changed during current gate")
            gate = gate_from_evidence(
                frames,
                reset=reset,
                start_point=tuple(float(value) for value in environment.centerline.points[0]),
                snapshot=snapshot,
                native=native,
                window_station=station,
                thread_desktop=desktop,
                bridge_version=version,
                observed_ns=time.monotonic_ns(),
            )
            if gate.trackmania_hwnd != expected_owner["trackmania_hwnd"]:
                raise RuntimeError("exact admitted game HWND changed")
            require_within_deadline()
            return gate
        time.sleep(0.002)
    raise RuntimeError("bounded current same-pump neutral evidence did not appear")
