"""Windows session, foreground, and temporary keep-awake diagnostics.

The helpers in this module never change a power plan, registry value, foreground
window, or unrelated process state.  A controller-capable process may explicitly
attach itself to the already-active ``WinSta0\\Default`` desktop before it creates
any UI objects; this is process-local and does not focus or manipulate a window.
The only other mutation outside project-owned audit files is the calling thread's
temporary ``SetThreadExecutionState`` request, which is explicitly cleared on
shutdown.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import threading
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from tmrl_speedrun.checkpoint import atomic_json

ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
ES_CONTINUOUS = 0x80000000
_KEEP_AWAKE_FLAGS = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
_DESKTOP_READOBJECTS = 0x0001
_UOI_NAME = 2
_DWMWA_CLOAKED = 14
_WINSTA_ALL_ACCESS = 0x0000037F
_DESKTOP_ALL_ACCESS = 0x000001FF
_INTERACTIVE_DESKTOP_LOCK = threading.Lock()
_INTERACTIVE_WINDOW_STATION_HANDLE: Any | None = None
_INTERACTIVE_DESKTOP_HANDLE: Any | None = None


def _set_ctypes_signature(
    function: Any,
    *,
    argtypes: list[Any] | None = None,
    restype: Any | None = None,
) -> None:
    """Set a native signature while remaining compatible with test doubles."""

    try:
        if argtypes is not None:
            function.argtypes = argtypes
        if restype is not None:
            function.restype = restype
    except (AttributeError, TypeError):
        pass


def _configure_user32(user32: Any) -> Any:
    get_foreground = getattr(user32, "GetForegroundWindow", None)
    if get_foreground is not None:
        _set_ctypes_signature(get_foreground, restype=wintypes.HWND)
    open_desktop = getattr(user32, "OpenInputDesktop", None)
    if open_desktop is not None:
        _set_ctypes_signature(
            open_desktop,
            argtypes=[wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
            restype=wintypes.HANDLE,
        )
    close_desktop = getattr(user32, "CloseDesktop", None)
    if close_desktop is not None:
        _set_ctypes_signature(
            close_desktop,
            argtypes=[wintypes.HANDLE],
            restype=wintypes.BOOL,
        )
    signatures = (
        (
            "OpenWindowStationW",
            [wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD],
            wintypes.HANDLE,
        ),
        ("SetProcessWindowStation", [wintypes.HANDLE], wintypes.BOOL),
        (
            "OpenDesktopW",
            [wintypes.LPCWSTR, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
            wintypes.HANDLE,
        ),
        ("SetThreadDesktop", [wintypes.HANDLE], wintypes.BOOL),
    )
    for name, argtypes, restype in signatures:
        function = getattr(user32, name, None)
        if function is not None:
            _set_ctypes_signature(function, argtypes=argtypes, restype=restype)
    return user32


def attach_to_interactive_desktop() -> dict[str, Any]:
    """Bind this process/thread to the existing interactive desktop.

    Automation tools and service-originated launchers can run in the correct Windows session
    while still inheriting a non-interactive window station.  In that state
    ``GetForegroundWindow`` always returns NULL even when Trackmania is visibly
    foreground.  Attaching to ``WinSta0\\Default`` is required before any
    controller-capable child performs its foreground gate.  This function never
    activates, focuses, clicks, or types into a window.
    """

    if os.name != "nt":
        raise RuntimeError("interactive desktop attachment is Windows-only")
    global _INTERACTIVE_DESKTOP_HANDLE
    global _INTERACTIVE_WINDOW_STATION_HANDLE
    user32 = _configure_user32(ctypes.windll.user32)
    with _INTERACTIVE_DESKTOP_LOCK:
        if _INTERACTIVE_WINDOW_STATION_HANDLE is None:
            window_station = user32.OpenWindowStationW(
                "WinSta0", False, _WINSTA_ALL_ACCESS
            )
            if not window_station:
                raise OSError(
                    ctypes.get_last_error(), "OpenWindowStationW(WinSta0) failed"
                )
            if not user32.SetProcessWindowStation(window_station):
                raise OSError(
                    ctypes.get_last_error(), "SetProcessWindowStation failed"
                )
            _INTERACTIVE_WINDOW_STATION_HANDLE = window_station
        if _INTERACTIVE_DESKTOP_HANDLE is None:
            desktop = user32.OpenDesktopW(
                "Default", 0, False, _DESKTOP_ALL_ACCESS
            )
            if not desktop:
                raise OSError(ctypes.get_last_error(), "OpenDesktopW(Default) failed")
            if not user32.SetThreadDesktop(desktop):
                raise OSError(ctypes.get_last_error(), "SetThreadDesktop failed")
            _INTERACTIVE_DESKTOP_HANDLE = desktop
    foreground_hwnd = int(user32.GetForegroundWindow() or 0)
    return {
        "window_station": "WinSta0",
        "desktop": "Default",
        "foreground_hwnd": foreground_hwnd,
        "attached": True,
    }


def _configure_kernel32(kernel32: Any) -> Any:
    signatures = (
        (
            "OpenProcess",
            [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD],
            wintypes.HANDLE,
        ),
        ("CloseHandle", [wintypes.HANDLE], wintypes.BOOL),
        ("GetTickCount64", None, ctypes.c_ulonglong),
        ("SetThreadExecutionState", [wintypes.DWORD], wintypes.DWORD),
    )
    for name, argtypes, restype in signatures:
        function = getattr(kernel32, name, None)
        if function is not None:
            _set_ctypes_signature(function, argtypes=argtypes, restype=restype)
    return kernel32


@dataclass(frozen=True, slots=True)
class ForegroundSnapshot:
    timestamp_utc: str
    monotonic_ns: int
    foreground_hwnd: int
    foreground_is_null: bool
    foreground_pid: int | None
    foreground_process_path: str | None
    foreground_title: str | None
    foreground_is_trackmania: bool
    workstation_locked: bool | None
    input_desktop_name: str | None
    input_desktop_opened: bool
    input_desktop_switchable: bool | None
    process_session_id: int | None
    active_console_session_id: int | None
    trackmania_alive: bool
    trackmania_pid: int | None
    trackmania_hwnd: int | None
    trackmania_title: str | None
    trackmania_visible: bool | None
    trackmania_minimized: bool | None
    trackmania_cloaked: bool | None
    last_user_input_age_s: float | None
    ac_line_status: int | None
    battery_percent: int | None
    display_state: str


class TransientForegroundWindowError(RuntimeError):
    """A NULL foreground result that may be observed before fail-closed recovery."""

    def __init__(self, message: str, snapshot: ForegroundSnapshot) -> None:
        self.snapshot = snapshot
        super().__init__(message)


def _process_path(pid: int) -> str | None:
    if pid <= 0:
        return None
    kernel32 = _configure_kernel32(ctypes.windll.kernel32)
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        capacity = wintypes.DWORD(32768)
        buffer = ctypes.create_unicode_buffer(capacity.value)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(capacity)):
            return buffer.value
    finally:
        kernel32.CloseHandle(handle)
    return None


def _window_info(hwnd: int) -> tuple[int | None, str | None, str | None]:
    if not hwnd:
        return None, None, None
    user32 = _configure_user32(ctypes.windll.user32)
    length = max(0, int(user32.GetWindowTextLengthW(hwnd)))
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, len(buffer))
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    process_id = int(pid.value) if pid.value else None
    return process_id, _process_path(process_id or 0), buffer.value


def _trackmania_processes() -> list[tuple[int, str | None]]:
    try:
        import psutil  # type: ignore[import-untyped]
    except ImportError:
        return []
    matches: list[tuple[int, str | None]] = []
    for process in psutil.process_iter(("pid", "name", "exe")):
        try:
            name = str(process.info.get("name") or "")
            executable = process.info.get("exe")
            if name.casefold() == "trackmania.exe":
                matches.append((int(process.info["pid"]), str(executable) if executable else None))
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return matches


def _trackmania_window(
    pids: set[int],
) -> tuple[int | None, str | None, bool | None, bool | None, bool | None]:
    if not pids:
        return None, None, None, None, None
    user32 = _configure_user32(ctypes.windll.user32)
    dwmapi = ctypes.windll.dwmapi
    candidates: list[tuple[int, str, bool, bool, bool | None]] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd: int, _parameter: int) -> bool:
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) not in pids:
            return True
        length = max(0, int(user32.GetWindowTextLengthW(hwnd)))
        title_buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
        visible = bool(user32.IsWindowVisible(hwnd))
        minimized = bool(user32.IsIconic(hwnd))
        cloaked_value = wintypes.DWORD()
        cloaked: bool | None = None
        try:
            result = dwmapi.DwmGetWindowAttribute(
                hwnd,
                _DWMWA_CLOAKED,
                ctypes.byref(cloaked_value),
                ctypes.sizeof(cloaked_value),
            )
            if result == 0:
                cloaked = bool(cloaked_value.value)
        except (AttributeError, OSError):
            pass
        candidates.append((int(hwnd), title_buffer.value, visible, minimized, cloaked))
        return True

    callback = callback_type(visit)
    user32.EnumWindows(callback, 0)
    if not candidates:
        return None, None, None, None, None
    candidates.sort(key=lambda item: (not item[2], item[3], item[4] is True, item[0]))
    hwnd, title, visible, minimized, cloaked = candidates[0]
    return hwnd, title, visible, minimized, cloaked


def _input_desktop() -> tuple[str | None, bool, bool | None]:
    user32 = _configure_user32(ctypes.windll.user32)
    desktop = user32.OpenInputDesktop(0, False, _DESKTOP_READOBJECTS)
    if not desktop:
        return None, False, None
    try:
        needed = wintypes.DWORD()
        user32.GetUserObjectInformationW(desktop, _UOI_NAME, None, 0, ctypes.byref(needed))
        name: str | None = None
        if needed.value:
            buffer = ctypes.create_unicode_buffer(
                max(1, needed.value // ctypes.sizeof(ctypes.c_wchar))
            )
            if user32.GetUserObjectInformationW(
                desktop, _UOI_NAME, buffer, needed.value, ctypes.byref(needed)
            ):
                name = buffer.value
        # Never call SwitchDesktop here: even targeting the current input desktop would be
        # an unnecessary desktop mutation.  Name/open state are the read-only evidence.
        return name, True, None
    finally:
        user32.CloseDesktop(desktop)


class _LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", wintypes.BYTE),
        ("BatteryFlag", wintypes.BYTE),
        ("BatteryLifePercent", wintypes.BYTE),
        ("SystemStatusFlag", wintypes.BYTE),
        ("BatteryLifeTime", wintypes.DWORD),
        ("BatteryFullLifeTime", wintypes.DWORD),
    ]


def _last_input_age_s() -> float | None:
    info = _LastInputInfo(cbSize=ctypes.sizeof(_LastInputInfo), dwTime=0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    current = int(_configure_kernel32(ctypes.windll.kernel32).GetTickCount64())
    last = int(info.dwTime)
    return max(0.0, (current - last) / 1000.0)


def _power_status() -> tuple[int | None, int | None]:
    status = _SystemPowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None, None
    battery = int(status.BatteryLifePercent)
    return int(status.ACLineStatus), (None if battery == 255 else battery)


def capture_foreground_snapshot() -> ForegroundSnapshot:
    """Capture one best-effort, side-effect-free Windows foreground/session snapshot."""

    if os.name != "nt":
        raise RuntimeError("Windows foreground diagnostics require Windows")
    user32 = _configure_user32(ctypes.windll.user32)
    kernel32 = _configure_kernel32(ctypes.windll.kernel32)
    hwnd = int(user32.GetForegroundWindow() or 0)
    foreground_pid, foreground_path, foreground_title = _window_info(hwnd)
    trackmania = _trackmania_processes()
    trackmania_pids = {pid for pid, _path in trackmania}
    tm_hwnd, tm_title, tm_visible, tm_minimized, tm_cloaked = _trackmania_window(
        trackmania_pids
    )
    desktop_name, desktop_opened, desktop_switchable = _input_desktop()
    process_session = wintypes.DWORD()
    process_session_id = (
        int(process_session.value)
        if kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(process_session))
        else None
    )
    active_console_session: int | None = int(kernel32.WTSGetActiveConsoleSessionId())
    if active_console_session == 0xFFFFFFFF:
        active_console_session = None
    locked: bool | None = bool(
        not desktop_opened
        or desktop_name is None
        or desktop_name.casefold() != "default"
    )
    foreground_is_trackmania = bool(
        foreground_pid in trackmania_pids
        or (
            foreground_path
            and Path(foreground_path).name.casefold() == "trackmania.exe"
        )
    )
    ac_status, battery_percent = _power_status()
    return ForegroundSnapshot(
        timestamp_utc=datetime.now(UTC).isoformat(),
        monotonic_ns=time.monotonic_ns(),
        foreground_hwnd=hwnd,
        foreground_is_null=hwnd == 0,
        foreground_pid=foreground_pid,
        foreground_process_path=foreground_path,
        foreground_title=foreground_title,
        foreground_is_trackmania=foreground_is_trackmania,
        workstation_locked=locked,
        input_desktop_name=desktop_name,
        input_desktop_opened=desktop_opened,
        input_desktop_switchable=desktop_switchable,
        process_session_id=process_session_id,
        active_console_session_id=active_console_session,
        trackmania_alive=bool(trackmania),
        trackmania_pid=(trackmania[0][0] if trackmania else None),
        trackmania_hwnd=tm_hwnd,
        trackmania_title=tm_title,
        trackmania_visible=tm_visible,
        trackmania_minimized=tm_minimized,
        trackmania_cloaked=tm_cloaked,
        last_user_input_age_s=_last_input_age_s(),
        ac_line_status=ac_status,
        battery_percent=battery_percent,
        display_state="not_queryable_without_power_broadcast",
    )


class ForegroundFailureJournal:
    """Fsync every failed foreground sample and record exact consecutive duration."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._first_failure_ns: int | None = None
        self._failure_count = 0

    def _append(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def record_failure(self, snapshot: ForegroundSnapshot, *, source: str) -> dict[str, Any]:
        with self._lock:
            if self._first_failure_ns is None:
                self._first_failure_ns = snapshot.monotonic_ns
                self._failure_count = 0
            self._failure_count += 1
            duration_s = max(
                0.0, (snapshot.monotonic_ns - self._first_failure_ns) / 1e9
            )
            payload = {
                "schema_version": 1,
                "event": "foreground_failure_sample",
                "source": source,
                "consecutive_failed_samples": self._failure_count,
                "consecutive_failure_duration_s": duration_s,
                **asdict(snapshot),
            }
            self._append(payload)
            return payload

    def record_recovery(
        self,
        snapshot: ForegroundSnapshot,
        *,
        source: str,
        observation_duration_s: float,
    ) -> dict[str, Any]:
        with self._lock:
            count = self._failure_count
            duration_s = (
                0.0
                if self._first_failure_ns is None
                else max(0.0, (snapshot.monotonic_ns - self._first_failure_ns) / 1e9)
            )
            payload = {
                "schema_version": 1,
                "event": "foreground_recovered",
                "source": source,
                "consecutive_failed_samples": count,
                "consecutive_failure_duration_s": duration_s,
                "observation_duration_s": observation_duration_s,
                **asdict(snapshot),
            }
            self._append(payload)
            self._first_failure_ns = None
            self._failure_count = 0
            return payload

    def record_success(self) -> None:
        with self._lock:
            self._first_failure_ns = None
            self._failure_count = 0


def foreground_failure_is_transient(snapshot: ForegroundSnapshot) -> bool:
    return bool(
        snapshot.foreground_is_null
        and snapshot.workstation_locked is not True
        and snapshot.input_desktop_name in {None, "Default"}
        and snapshot.trackmania_alive
        and snapshot.trackmania_minimized is not True
        and snapshot.trackmania_cloaked is not True
    )


def _power_setting_seconds(output: str, label: str) -> int | None:
    match = re.search(
        rf"{re.escape(label)}.*?Current AC Power Setting Index:\s*0x([0-9a-fA-F]+)",
        output,
        flags=re.DOTALL,
    )
    return None if match is None else int(match.group(1), 16)


def _current_user_object_name(user32: Any, handle: Any) -> str | None:
    if not handle:
        return None
    needed = wintypes.DWORD()
    user32.GetUserObjectInformationW(handle, _UOI_NAME, None, 0, ctypes.byref(needed))
    if not needed.value or needed.value > 4096:
        return None
    buffer = ctypes.create_unicode_buffer(needed.value // ctypes.sizeof(ctypes.c_wchar) + 1)
    if not user32.GetUserObjectInformationW(
        handle, _UOI_NAME, buffer, ctypes.sizeof(buffer), ctypes.byref(needed),
    ):
        return None
    return buffer.value


def _interactive_screen_saver_context(user32: Any) -> tuple[str | None, str | None]:
    for name, argtypes, restype in (
        ("GetProcessWindowStation", [], wintypes.HANDLE),
        ("GetThreadDesktop", [wintypes.DWORD], wintypes.HANDLE),
        ("GetUserObjectInformationW", [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID,
                                      wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)],
         wintypes.BOOL),
    ):
        _set_ctypes_signature(getattr(user32, name), argtypes=argtypes, restype=restype)
    return (
        _current_user_object_name(user32, user32.GetProcessWindowStation()),
        _current_user_object_name(user32, user32.GetThreadDesktop(threading.get_native_id())),
    )


def _interactive_screen_saver_settings(user32: Any | None = None) -> dict[str, Any]:
    """Query effective settings on the already attached interactive desktop; never SET.

    Per-user registry values can disagree with live SystemParametersInfo settings.
    SetThreadExecutionState does not prevent an enabled screen saver from executing.
    An unavailable query is unknown, not evidence that a saver is disabled.
    """

    evidence: dict[str, Any] = {"query_ok": False, "source": "SystemParametersInfoW"}
    try:
        if user32 is None:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
        station, desktop = _interactive_screen_saver_context(user32)
        evidence.update(window_station=station, desktop=desktop)
        if station != "WinSta0" or desktop != "Default":
            evidence["error"] = "query process is not attached to WinSta0/Default"
            return evidence
        spi = user32.SystemParametersInfoW
        _set_ctypes_signature(spi, argtypes=[wintypes.UINT, wintypes.UINT, wintypes.LPVOID,
                                           wintypes.UINT], restype=wintypes.BOOL)
        queries: dict[str, Any] = {}
        for name, code in (
            ("enabled", 0x0010), ("running", 0x0072),
            ("requires_sign_in", 0x0076), ("timeout_s", 0x000E),
        ):
            value = wintypes.UINT()
            ctypes.set_last_error(0)
            ok = bool(spi(code, 0, ctypes.byref(value), 0))
            queries[name] = {
                "query_ok": ok, "error": 0 if ok else ctypes.get_last_error(),
                "value": (int(value.value) if name == "timeout_s" else bool(value.value))
                         if ok else None,
            }
        evidence["queries"] = queries
        evidence["query_ok"] = all(item["query_ok"] for item in queries.values())
        if evidence["query_ok"]:
            evidence.update({name: item["value"] for name, item in queries.items()})
    except (AttributeError, OSError, ValueError) as exc:
        evidence["error"] = str(exc)
    return evidence


def unattended_preflight() -> dict[str, Any]:
    """Report unattended Windows blockers without changing any system setting."""

    if os.name != "nt":
        return {"schema_version": 1, "supported": False, "blockers": ["not_windows"]}
    completed = subprocess.run(
        ["powercfg.exe", "/query", "SCHEME_CURRENT"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    output = completed.stdout
    display_seconds = _power_setting_seconds(output, "Turn off display after")
    sleep_seconds = _power_setting_seconds(output, "Sleep after")
    screen_active: str | None = None
    screen_secure: str | None = None
    screen_timeout: str | None = None
    screen_executable: str | None = None
    dynamic_lock: int | None = None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Control Panel\Desktop") as key:
            for name, target in (
                ("ScreenSaveActive", "active"),
                ("ScreenSaverIsSecure", "secure"),
                ("ScreenSaveTimeOut", "timeout"),
                ("SCRNSAVE.EXE", "executable"),
            ):
                try:
                    value = str(winreg.QueryValueEx(key, name)[0])
                except FileNotFoundError:
                    value = None
                if target == "active":
                    screen_active = value
                elif target == "secure":
                    screen_secure = value
                elif target == "timeout":
                    screen_timeout = value
                else:
                    screen_executable = value
        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows NT\CurrentVersion\Winlogon",
            ) as key:
                dynamic_lock = int(winreg.QueryValueEx(key, "EnableGoodbye")[0])
        except FileNotFoundError:
            dynamic_lock = 0
    except (OSError, ValueError):
        pass
    blockers: list[str] = []
    if display_seconds not in {None, 0}:
        blockers.append(f"plugged-in display timeout is {display_seconds}s")
    if sleep_seconds not in {None, 0}:
        blockers.append(f"plugged-in sleep timeout is {sleep_seconds}s")
    effective_saver = _interactive_screen_saver_settings()
    saver_verified = effective_saver.get("query_ok") is True
    screen_enabled = effective_saver.get("enabled") if saver_verified else None
    saver_secure = effective_saver.get("requires_sign_in") if saver_verified else None
    saver_running = effective_saver.get("running") if saver_verified else None
    if not saver_verified:
        blockers.append("effective interactive screen saver settings are unverified")
    if screen_enabled:
        blockers.append("screen saver is enabled")
    if saver_running:
        blockers.append("screen saver is running")
    if screen_enabled and saver_secure:
        blockers.append("screen saver requires sign-in")
    if display_seconds is None:
        blockers.append("plugged-in display timeout is unverified")
    if sleep_seconds is None:
        blockers.append("plugged-in sleep timeout is unverified")
    if dynamic_lock is None:
        blockers.append("Dynamic Lock setting is unverified")
    if dynamic_lock == 1:
        blockers.append("Dynamic Lock is enabled")
    return {
        "schema_version": 1,
        "supported": True,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "powercfg_exit_code": completed.returncode,
        "plugged_in_display_timeout_s": display_seconds,
        "plugged_in_sleep_timeout_s": sleep_seconds,
        "screen_saver": {
            "enabled": screen_enabled,
            "requires_sign_in": saver_secure,
            "running": saver_running,
            "timeout_s": effective_saver.get("timeout_s") if saver_verified else None,
            "executable": screen_executable,
            "effective_session_query": effective_saver,
            "registry_snapshot": {
                "enabled": screen_active == "1" if screen_active is not None else None,
                "requires_sign_in": screen_secure == "1" if screen_secure is not None else None,
                "timeout_s": int(screen_timeout) if screen_timeout and screen_timeout.isdigit()
                             else None,
                "executable": screen_executable,
            },
        },
        "dynamic_lock_enabled": dynamic_lock == 1 if dynamic_lock is not None else None,
        "blockers": blockers,
        "ok": not blockers and completed.returncode == 0,
    }


class WindowsKeepAwakeGuard:
    """Own and clear one calling-thread SetThreadExecutionState request."""

    def __init__(self, status_path: Path, *, preflight: dict[str, Any]) -> None:
        self.status_path = status_path
        self.preflight = preflight
        self.owner_thread_id: int | None = None
        self.previous_state: int | None = None
        self.active = False

    def _publish(self, *, status: str, error: str | None = None) -> None:
        atomic_json(
            self.status_path,
            {
                "schema_version": 1,
                "kind": "tmrl_windows_runtime_safety",
                "status": status,
                "updated_at_utc": datetime.now(UTC).isoformat(),
                "pid": os.getpid(),
                "owner_thread_id": self.owner_thread_id,
                "requested_flags": _KEEP_AWAKE_FLAGS,
                "keep_awake_active": self.active,
                "previous_execution_state": self.previous_state,
                "clear_flags": ES_CONTINUOUS,
                "error": error,
                "unattended_preflight": self.preflight,
            },
        )

    def activate(self) -> dict[str, Any]:
        if os.name != "nt":
            raise RuntimeError("Windows keep-awake guard requires Windows")
        if self.active:
            raise RuntimeError("Windows keep-awake guard is already active")
        self.owner_thread_id = threading.get_ident()
        kernel32 = _configure_kernel32(ctypes.windll.kernel32)
        result = int(kernel32.SetThreadExecutionState(_KEEP_AWAKE_FLAGS))
        if result == 0:
            self._publish(status="activation_failed", error="SetThreadExecutionState returned 0")
            raise RuntimeError("SetThreadExecutionState keep-awake request failed")
        self.previous_state = result
        self.active = True
        self._publish(status="active")
        return cast(
            dict[str, Any],
            json.loads(self.status_path.read_text(encoding="utf-8")),
        )

    def close(self) -> None:
        if not self.active:
            return
        if threading.get_ident() != self.owner_thread_id:
            raise RuntimeError("keep-awake request must be cleared by its owning thread")
        kernel32 = _configure_kernel32(ctypes.windll.kernel32)
        result = int(kernel32.SetThreadExecutionState(ES_CONTINUOUS))
        self.active = False
        if result == 0:
            self._publish(status="clear_failed", error="SetThreadExecutionState clear returned 0")
            raise RuntimeError("SetThreadExecutionState keep-awake clear failed")
        self._publish(status="cleared")

    def __enter__(self) -> WindowsKeepAwakeGuard:
        self.activate()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
