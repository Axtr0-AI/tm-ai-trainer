"""Windows-only virtual Xbox control and foreground-guarded race restart."""

from __future__ import annotations

import atexit
import ctypes
import os
import time
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tmrl_speedrun.control.base import (
    LEGACY_NET_PEDALS_V1,
    Controller,
    clip_controller_action,
    validate_controller_pedal_semantics,
)
from tmrl_speedrun.control.vigem_neutral_bootstrap import initialize_owned_vigem_neutral
from tmrl_speedrun.types import Action
from tmrl_speedrun.windows_session_safety import (
    ForegroundFailureJournal,
    ForegroundSnapshot,
    TransientForegroundWindowError,
    capture_foreground_snapshot,
    foreground_failure_is_transient,
)


class ControllerUnavailable(RuntimeError):
    pass


class UnsafeInputError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        diagnostic: ForegroundSnapshot | None = None,
    ) -> None:
        self.diagnostic = diagnostic
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class WindowInfo:
    title: str
    pid: int
    process_path: str | None


def foreground_window_info() -> WindowInfo | None:
    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    length = user32.GetWindowTextLengthW(hwnd)
    title_buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, title_buffer, len(title_buffer))
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))

    process_path: str | None = None
    process_query_limited_information = 0x1000
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid.value)
    if handle:
        try:
            capacity = wintypes.DWORD(32768)
            path_buffer = ctypes.create_unicode_buffer(capacity.value)
            if kernel32.QueryFullProcessImageNameW(handle, 0, path_buffer, ctypes.byref(capacity)):
                process_path = path_buffer.value
        finally:
            kernel32.CloseHandle(handle)
    return WindowInfo(title_buffer.value, int(pid.value), process_path)


def is_trackmania_foreground() -> bool:
    info = foreground_window_info()
    if info is None:
        return False
    if info.process_path:
        return Path(info.process_path).name.casefold() == "trackmania.exe"
    # Process path lookup can fail for permission or process-lifetime reasons. Only in that
    # unavailable-path case do we retain the weaker title fallback.
    return "trackmania" in info.title.casefold()


def _enforce_trackmania_foreground(
    journal: ForegroundFailureJournal | None,
    *,
    source: str,
    neutralize: Callable[[], None],
) -> None:
    try:
        snapshot = capture_foreground_snapshot()
        # A process-name match alone does not establish a safe interactive top-level window.
        # Apply the same positive desktop/window checks on ordinary samples, not only recovery.
        if (
            snapshot.foreground_is_trackmania
            and not snapshot.foreground_is_null
            and snapshot.foreground_hwnd > 0
            and snapshot.foreground_hwnd == snapshot.trackmania_hwnd
            and snapshot.foreground_pid is not None
            and snapshot.foreground_pid == snapshot.trackmania_pid
            and snapshot.trackmania_alive
            and snapshot.trackmania_visible is True
            and snapshot.trackmania_minimized is False
            and snapshot.trackmania_cloaked is False
            and snapshot.workstation_locked is False
            and snapshot.input_desktop_opened
            and snapshot.input_desktop_name == "Default"
            and snapshot.process_session_id is not None
            and snapshot.process_session_id == snapshot.active_console_session_id
        ):
            if journal is not None:
                journal.record_success()
            return
    except BaseException:
        neutralize()
        raise
    # Failure diagnostics fsync to disk and may block or fail. Release controls first,
    # including on a transient NULL sample; a journal error must never retain held input.
    neutralize()
    if journal is not None:
        journal.record_failure(snapshot, source=source)
    description = snapshot.foreground_process_path or (
        "no foreground window" if snapshot.foreground_is_null else "unknown foreground process"
    )
    message = f"Trackmania exact foreground/desktop/window safety is not verified: {description}"
    if foreground_failure_is_transient(snapshot):
        raise TransientForegroundWindowError(message, snapshot)
    raise UnsafeInputError(message, diagnostic=snapshot)


class VGamepadController(Controller):
    """Own one ViGEm Xbox 360 device and always neutralize it during shutdown."""

    def __init__(
        self,
        *,
        require_trackmania_foreground: bool = True,
        foreground_failure_journal: ForegroundFailureJournal | None = None,
        pedal_semantics: str = LEGACY_NET_PEDALS_V1,
    ) -> None:
        validate_controller_pedal_semantics(pedal_semantics)
        if os.name != "nt":
            raise ControllerUnavailable("vgamepad control is supported only on Windows")
        try:
            import vgamepad as vg
        except ImportError as exc:
            raise ControllerUnavailable(
                "vgamepad is not installed; install the project [windows] extra"
            ) from exc
        self._vg: Any = vg
        try:
            self._gamepad: Any = vg.VX360Gamepad()
        except Exception as exc:
            raise ControllerUnavailable(
                "could not create ViGEm Xbox controller; verify the ViGEmBus driver"
            ) from exc
        self.require_trackmania_foreground = require_trackmania_foreground
        self.pedal_semantics = pedal_semantics
        self._foreground_failure_journal = foreground_failure_journal
        self._closed = False
        self._last_action = Action.neutral()
        atexit.register(self.close)
        self.neutral()
        # ViGEm can expose its canned, off-center boot packet while suppressing
        # identical all-zero reports. Prove this owned target's native neutral
        # readback before a policy can ever apply an action.
        try:
            self.neutral_initialization = initialize_owned_vigem_neutral(
                self._gamepad,
                ensure_foreground=self._ensure_bootstrap_foreground,
            )
        except BaseException as initialization_error:
            try:
                self.close()
            except BaseException as close_error:
                initialization_error.add_note(
                    "owned neutral cleanup also failed: " + type(close_error).__name__
                )
            raise

    def _ensure_bootstrap_foreground(self) -> None:
        # Device cache priming is narrower than the optional ordinary apply
        # guard: it is never permitted in an unidentified foreground app.
        _enforce_trackmania_foreground(
            self._foreground_failure_journal,
            source="vgamepad_neutral_bootstrap",
            neutralize=self.neutral,
        )

    def _write(self, action: Action) -> None:
        self._gamepad.left_joystick_float(x_value_float=action.steering, y_value_float=0.0)
        self._gamepad.right_trigger_float(value_float=action.throttle)
        self._gamepad.left_trigger_float(value_float=action.brake)
        self._gamepad.update()
        self._last_action = action

    def apply(self, action: Action) -> None:
        if self._closed:
            raise ControllerUnavailable("controller is closed")
        if self.require_trackmania_foreground:
            if self._foreground_failure_journal is None and not is_trackmania_foreground():
                self._write(Action.neutral())
                info = foreground_window_info()
                description = info.process_path if info else "no foreground window"
                raise UnsafeInputError(
                    f"refusing input because Trackmania is not foreground: {description}"
                )
            if self._foreground_failure_journal is not None:
                _enforce_trackmania_foreground(
                    self._foreground_failure_journal,
                    source="vgamepad_apply",
                    neutralize=self.neutral,
                )
        self._write(clip_controller_action(action, self.pedal_semantics))

    def neutral(self) -> None:
        if not self._closed:
            self._write(Action.neutral())

    def close(self) -> None:
        if not self._closed:
            try:
                self.neutral()
            finally:
                self._closed = True


_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_SCANCODE = 0x0008
_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_ARROW_KEYS = frozenset({_VK_LEFT, _VK_UP, _VK_RIGHT, _VK_DOWN})
_ARROW_SCAN_CODES = {
    _VK_LEFT: 0x4B,
    _VK_UP: 0x48,
    _VK_RIGHT: 0x4D,
    _VK_DOWN: 0x50,
}


class _KeyboardInput(ctypes.Structure):
    _fields_ = [
        ("virtual_key", wintypes.WORD),
        ("scan_code", wintypes.WORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", wintypes.WPARAM),
    ]


class _MouseInput(ctypes.Structure):
    # INPUT's union must be as large as MOUSEINPUT. Omitting this member makes
    # sizeof(INPUT) 32 instead of the Win64 ABI's 40 bytes, and SendInput then
    # fails without injecting anything.
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouse_data", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("extra_info", wintypes.WPARAM),
    ]


class _HardwareInput(ctypes.Structure):
    _fields_ = [
        ("message", wintypes.DWORD),
        ("parameter_low", wintypes.WORD),
        ("parameter_high", wintypes.WORD),
    ]


class _InputValue(ctypes.Union):
    _fields_ = [  # noqa: RUF012 - ctypes declares ABI fields on the class
        ("mouse", _MouseInput),
        ("keyboard", _KeyboardInput),
        ("hardware", _HardwareInput),
    ]


class _Input(ctypes.Structure):
    _anonymous_ = ("value",)
    _fields_ = [("type", wintypes.DWORD), ("value", _InputValue)]


def _scan_code_input(scan_code: int, pressed: bool, extended: bool) -> _Input:
    flags = (
        _KEYEVENTF_SCANCODE
        | (_KEYEVENTF_EXTENDEDKEY if extended else 0)
        | (0 if pressed else _KEYEVENTF_KEYUP)
    )
    return _Input(
        type=_INPUT_KEYBOARD,
        value=_InputValue(
            keyboard=_KeyboardInput(
                virtual_key=0,
                scan_code=scan_code,
                flags=flags,
                time=0,
                extra_info=0,
            )
        ),
    )


def _send_scan_code_event(scan_code: int, pressed: bool, extended: bool) -> None:
    """Send one DirectInput-compatible hardware scan-code transition."""

    if os.name != "nt":
        raise ControllerUnavailable("keyboard injection is supported only on Windows")
    event = _scan_code_input(scan_code, pressed, extended)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int)
    user32.SendInput.restype = wintypes.UINT
    ctypes.set_last_error(0)
    sent = user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_Input))
    if sent != 1:
        error_code = ctypes.get_last_error()
        detail = f"Windows error {error_code}" if error_code else "no Windows error code"
        raise ControllerUnavailable(f"SendInput failed for scan code {scan_code}: {detail}")


def _send_keyboard_event(virtual_key: int, pressed: bool) -> None:
    """Send an arrow-key transition through the Windows SendInput API."""

    _send_scan_code_event(_ARROW_SCAN_CODES[virtual_key], pressed, True)


class WindowsKeyboardController(Controller):
    """Fail-safe discrete Trackmania controller using the default arrow bindings.

    Continuous actions are thresholded at 0.5.  Left/right represent steering, Up represents
    throttle, and Down represents brake.  Only keys injected by this instance are released, and
    every cleanup path attempts all outstanding key-up events before reporting an error.
    """

    def __init__(
        self,
        *,
        require_trackmania_foreground: bool = True,
        event_sender: Callable[[int, bool], None] | None = None,
        foreground_check: Callable[[], bool] | None = None,
        foreground_failure_journal: ForegroundFailureJournal | None = None,
        pedal_semantics: str = LEGACY_NET_PEDALS_V1,
    ) -> None:
        validate_controller_pedal_semantics(pedal_semantics)
        if event_sender is None and os.name != "nt":
            raise ControllerUnavailable("keyboard injection is supported only on Windows")
        self.require_trackmania_foreground = require_trackmania_foreground
        self.pedal_semantics = pedal_semantics
        self._event_sender = event_sender or _send_keyboard_event
        self._foreground_check = foreground_check or is_trackmania_foreground
        self._foreground_failure_journal = foreground_failure_journal
        self._pressed_keys: set[int] = set()
        self._last_action = Action.neutral()
        self._closed = False
        atexit.register(self.close)

    @property
    def pressed_keys(self) -> frozenset[int]:
        return frozenset(self._pressed_keys)

    @staticmethod
    def _keys_for_action(
        action: Action, *, pedal_semantics: str = LEGACY_NET_PEDALS_V1
    ) -> set[int]:
        action = clip_controller_action(action, pedal_semantics)
        keys: set[int] = set()
        if action.steering <= -0.5:
            keys.add(_VK_LEFT)
        elif action.steering >= 0.5:
            keys.add(_VK_RIGHT)
        if action.throttle >= 0.5:
            keys.add(_VK_UP)
        if action.brake >= 0.5:
            keys.add(_VK_DOWN)
        return keys

    def _emit(self, virtual_key: int, pressed: bool) -> None:
        try:
            self._event_sender(virtual_key, pressed)
        except Exception as exc:
            transition = "press" if pressed else "release"
            raise ControllerUnavailable(
                f"could not {transition} keyboard virtual key {virtual_key}"
            ) from exc

    def _write(self, action: Action) -> None:
        desired = self._keys_for_action(action, pedal_semantics=self.pedal_semantics)
        for virtual_key in sorted(self._pressed_keys - desired):
            self._emit(virtual_key, False)
            self._pressed_keys.discard(virtual_key)
        for virtual_key in sorted(desired - self._pressed_keys):
            self._emit(virtual_key, True)
            self._pressed_keys.add(virtual_key)
        self._last_action = clip_controller_action(action, self.pedal_semantics)

    def apply(self, action: Action) -> None:
        if self._closed:
            raise ControllerUnavailable("controller is closed")
        if self.require_trackmania_foreground:
            if self._foreground_failure_journal is None and not self._foreground_check():
                self.neutral()
                info = foreground_window_info()
                description = info.process_path if info else "no foreground window"
                raise UnsafeInputError(
                    f"refusing keyboard input because Trackmania is not foreground: {description}"
                )
            if self._foreground_failure_journal is not None:
                _enforce_trackmania_foreground(
                    self._foreground_failure_journal,
                    source="keyboard_apply",
                    neutralize=self.neutral,
                )
        self._write(action)

    def neutral(self) -> None:
        failures: list[ControllerUnavailable] = []
        for virtual_key in sorted(tuple(self._pressed_keys)):
            try:
                self._emit(virtual_key, False)
            except ControllerUnavailable as exc:
                failures.append(exc)
            else:
                self._pressed_keys.discard(virtual_key)
        if failures:
            raise ControllerUnavailable(
                f"could not release {len(failures)} injected keyboard key(s)"
            ) from failures[0]
        self._last_action = Action.neutral()

    def close(self) -> None:
        if self._closed:
            return
        # Mark closed only after all key-up events succeed, allowing the atexit callback to retry
        # cleanup if a transient SendInput failure occurs here.
        self.neutral()
        self._closed = True
        atexit.unregister(self.close)


_VIRTUAL_KEYS = {
    # (virtual key for diagnostics, DirectInput scan code, extended)
    "delete": (0x2E, 0x53, True),
    "backspace": (0x08, 0x0E, False),
    "enter": (0x0D, 0x1C, False),
}


class WindowsActuator:
    # The public Finish results screen highlights Improve by default.  Keep this
    # separate from the configured in-race restart key: it is exposed only to the
    # environment's tightly gated finished-results fallback.
    finish_results_key = "enter"

    def __init__(
        self,
        controller: Controller,
        *,
        restart_key: str = "delete",
        restart_hold_ms: int = 35,
        require_trackmania_foreground: bool = True,
        restart_event_sender: Callable[[int, bool, bool], None] | None = None,
        foreground_failure_journal: ForegroundFailureJournal | None = None,
    ) -> None:
        key = restart_key.lower()
        if key not in _VIRTUAL_KEYS:
            raise ValueError(f"unsupported restart key {restart_key!r}")
        if restart_hold_ms < 1 or restart_hold_ms > 1000:
            raise ValueError("restart_hold_ms must be in [1, 1000]")
        self.controller = controller
        self.restart_key = key
        self.restart_hold_ms = restart_hold_ms
        self.require_trackmania_foreground = require_trackmania_foreground
        self._restart_event_sender = restart_event_sender
        self._foreground_failure_journal = foreground_failure_journal

    def apply(self, action: Action) -> None:
        self.controller.apply(action)

    def neutral(self) -> None:
        self.controller.neutral()

    def ensure_safe(self) -> None:
        """Fail closed when Trackmania is no longer the exact foreground process."""

        if not self.require_trackmania_foreground:
            return
        if self._foreground_failure_journal is None:
            if is_trackmania_foreground():
                return
            self.controller.neutral()
            info = foreground_window_info()
            description = info.process_path if info else "no foreground window"
            raise UnsafeInputError(
                f"refusing held input because Trackmania is not foreground: {description}"
            )
        _enforce_trackmania_foreground(
            self._foreground_failure_journal,
            source="held_input_watchdog",
            neutralize=self.controller.neutral,
        )

    def recover_transient_foreground(
        self,
        *,
        observation_s: float = 3.0,
        stable_foreground_s: float = 1.0,
        sample_interval_s: float = 0.1,
    ) -> dict[str, Any]:
        """Observe a NULL foreground incident without forcing focus or sending input."""

        if observation_s < 2.0 or stable_foreground_s < 0.5:
            raise ValueError("foreground recovery requires a multi-second observation window")
        self.controller.neutral()
        started = time.monotonic()
        deadline = started + observation_s
        stable_started: float | None = None
        expected_hwnd: int | None = None
        samples = 0
        null_samples = 0
        last_snapshot: ForegroundSnapshot | None = None
        while True:
            snapshot = capture_foreground_snapshot()
            last_snapshot = snapshot
            samples += 1
            if (
                snapshot.workstation_locked is True
                or snapshot.input_desktop_name not in {None, "Default"}
                or not snapshot.trackmania_alive
                or snapshot.trackmania_minimized is True
                or snapshot.trackmania_cloaked is True
            ):
                if self._foreground_failure_journal is not None:
                    self._foreground_failure_journal.record_failure(
                        snapshot, source="foreground_recovery_fatal"
                    )
                raise UnsafeInputError(
                    "foreground recovery refused because the workstation, desktop, or "
                    "Trackmania window is unsafe",
                    diagnostic=snapshot,
                )
            if snapshot.foreground_is_null:
                null_samples += 1
                stable_started = None
                expected_hwnd = None
                if self._foreground_failure_journal is not None:
                    self._foreground_failure_journal.record_failure(
                        snapshot, source="foreground_recovery_observation"
                    )
            elif not snapshot.foreground_is_trackmania:
                if self._foreground_failure_journal is not None:
                    self._foreground_failure_journal.record_failure(
                        snapshot, source="foreground_recovery_other_window"
                    )
                raise UnsafeInputError(
                    "foreground recovery observed a different foreground process",
                    diagnostic=snapshot,
                )
            elif snapshot.foreground_hwnd != snapshot.trackmania_hwnd:
                if self._foreground_failure_journal is not None:
                    self._foreground_failure_journal.record_failure(
                        snapshot, source="foreground_recovery_window_mismatch"
                    )
                raise UnsafeInputError(
                    "foreground recovery could not bind the exact Trackmania window",
                    diagnostic=snapshot,
                )
            else:
                now = time.monotonic()
                if expected_hwnd is None or snapshot.foreground_hwnd != expected_hwnd:
                    expected_hwnd = snapshot.foreground_hwnd
                    stable_started = now
            now = time.monotonic()
            stable_duration = 0.0 if stable_started is None else now - stable_started
            if now >= deadline and stable_duration >= stable_foreground_s:
                assert last_snapshot is not None
                duration = now - started
                if self._foreground_failure_journal is not None:
                    self._foreground_failure_journal.record_recovery(
                        last_snapshot,
                        source="foreground_recovery",
                        observation_duration_s=duration,
                    )
                return {
                    "observation_duration_s": duration,
                    "stable_foreground_s": stable_duration,
                    "samples": samples,
                    "null_samples": null_samples,
                    "trackmania_hwnd": expected_hwnd,
                    "foreground_snapshot": asdict(last_snapshot),
                }
            if now >= deadline + stable_foreground_s:
                assert last_snapshot is not None
                raise UnsafeInputError(
                    "foreground remained ambiguous after the bounded recovery window",
                    diagnostic=last_snapshot,
                )
            time.sleep(sample_interval_s)

    def request_restart(self) -> None:
        self._pulse_key(self.restart_key)

    def request_finish_results_fallback(self) -> None:
        """Activate the highlighted Finish-screen Improve action exactly once.

        Eligibility is deliberately decided by ``RealtimeTrackmaniaEnvironment``
        from rich lifecycle telemetry.  The actuator retains the final foreground,
        neutralization, and guaranteed key-up boundary at the physical input layer.
        """

        self._pulse_key(self.finish_results_key)

    def _pulse_key(self, key: str) -> None:
        if os.name != "nt" and self._restart_event_sender is None:
            raise ControllerUnavailable("restart injection is Windows-only")
        self.controller.neutral()
        self.ensure_safe()
        virtual_key, scan_code, extended = _VIRTUAL_KEYS[key]
        event_sender = self._restart_event_sender
        if event_sender is not None:
            event_sender(virtual_key, True, extended)
        else:
            _send_scan_code_event(scan_code, True, extended)
        try:
            time.sleep(self.restart_hold_ms / 1000.0)
        finally:
            if event_sender is not None:
                event_sender(virtual_key, False, extended)
            else:
                _send_scan_code_event(scan_code, False, extended)

    def close(self) -> None:
        self.controller.close()


class VGamepadActuator(WindowsActuator):
    """Explicitly named ViGEm-backed actuator used by guarded live diagnostics.

    ``WindowsActuator`` remains the compatibility name used by the training environment.  This
    subclass makes the concrete input mechanism unambiguous at CLI safety boundaries without
    changing the established API.
    """
