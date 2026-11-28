"""Prove native neutral for one owned Xbox target, without sampling other slots.

ViGEmBus's known boot interrupt differs from its zero report cache. One LSB on
the RIGHT stick can invalidate that cache; steering, pedals and buttons remain
zero. This is initialization only, not compensation or permission to drive.
The native backend is constructed lazily, so importing this module is passive.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import os
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEADLINE_S = 3.0
STABLE_ZERO_S = 0.05
POLL_S = 0.01
VIGEM_SUCCESS = 0x20000000
VIGEM_SLOT_PENDING = 0xE0000014
KNOWN_BOOT_AXES = (-3356, -1869, -3255, -848)
KNOWN_BOOT_REPORT = struct.pack("<HBBhhhh", 0, 0, 0, *KNOWN_BOOT_AXES)
ZERO_REPORT = bytes(12)
PRIMER_REPORT = struct.pack("<HBBhhhh", 0, 0, 0, 0, 0, 1, 0)
VERIFIED_DRIVER_SHA256 = "8fb8402b7266fa9b9ea8841708317c8c25367b2947eeda9b6462c0e4801f05a4"
_REPORT_FIELDS = (
    "wButtons",
    "bLeftTrigger",
    "bRightTrigger",
    "sThumbLX",
    "sThumbLY",
    "sThumbRX",
    "sThumbRY",
)


class NeutralBootstrapError(RuntimeError):
    def __init__(self, message: str, evidence: dict[str, Any]) -> None:
        self.evidence = evidence
        super().__init__(message)


class _NotReady(RuntimeError):
    """Only the driver's unassigned LED slot or disconnected owned slot."""


@dataclass(frozen=True, slots=True)
class NativeReading:
    user_index: int
    packet_number: int
    raw_report: bytes

    def evidence(self) -> dict[str, Any]:
        return {
            "user_index": self.user_index,
            "packet_number": self.packet_number,
            "raw_report_hex": self.raw_report.hex(),
            "fields": dict(
                zip(_REPORT_FIELDS, struct.unpack("<HBBhhhh", self.raw_report), strict=True)
            ),
        }


class _Backend(Protocol):
    def identity(self) -> dict[str, Any]: ...
    def read(self) -> NativeReading: ...
    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...


def _report_bytes(gamepad: Any) -> bytes:
    report = gamepad.report
    return struct.pack("<HBBhhhh", *(getattr(report, name) for name in _REPORT_FIELDS))


def _write_zero(gamepad: Any) -> None:
    # Explicitly clear all seven fields, including the right stick and buttons.
    for name in _REPORT_FIELDS:
        setattr(gamepad.report, name, 0)
    gamepad.update()


def _handle_value(value: Any) -> int:
    raw = value.value if isinstance(value, ctypes.c_void_p) else value
    if type(raw) is not int or raw <= 0:
        raise RuntimeError("owned ViGEm pointer is missing or invalid")
    return raw


class _XInputGamepad(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_uint16),
        ("bLeftTrigger", ctypes.c_uint8),
        ("bRightTrigger", ctypes.c_uint8),
        ("sThumbLX", ctypes.c_int16),
        ("sThumbLY", ctypes.c_int16),
        ("sThumbRX", ctypes.c_int16),
        ("sThumbRY", ctypes.c_int16),
    ]


class _XInputState(ctypes.Structure):
    _fields_ = [("dwPacketNumber", ctypes.c_uint32), ("Gamepad", _XInputGamepad)]


class _WindowsBackend:
    def __init__(self, gamepad: Any) -> None:
        if os.name != "nt":
            raise RuntimeError("native neutral bootstrap is Windows-only")
        # Importing vgamepad can create its shared bus, so never do this at import time.
        self.gamepad = gamepad
        self.vcli: Any = importlib.import_module("vgamepad.win.vigem_client")
        self.busp = _handle_value(gamepad._busp)
        self.devicep = _handle_value(gamepad._devicep)
        self.slot: int | None = None
        self.kernel: Any = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.GetSystemDirectoryW.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32)
        self.kernel.GetSystemDirectoryW.restype = ctypes.c_uint32
        self.kernel.GetModuleFileNameW.argtypes = (
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_uint32,
        )
        self.kernel.GetModuleFileNameW.restype = ctypes.c_uint32
        directory = ctypes.create_unicode_buffer(32768)
        length = self.kernel.GetSystemDirectoryW(directory, len(directory))
        if not 0 < length < len(directory):
            raise RuntimeError("cannot identify the native Windows System32 directory")
        self.module_path = Path(directory.value) / "XInput1_4.dll"
        self.dll: Any = ctypes.WinDLL(str(self.module_path), use_last_error=True)
        self.module_handle = _handle_value(self.dll._handle)
        self.get_state: Any = self.dll.XInputGetState
        self.get_state.argtypes = (ctypes.c_uint32, ctypes.POINTER(_XInputState))
        self.get_state.restype = ctypes.c_uint32
        if ctypes.sizeof(_XInputGamepad) != 12 or ctypes.sizeof(_XInputState) != 16:
            raise RuntimeError("XInput native ABI size mismatch")
        # Windows ULONG is exactly four bytes (use a fixed-width type even on fake hosts).
        self.vcli.vigem_target_x360_get_user_index.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        )
        self.vcli.vigem_target_x360_get_user_index.restype = ctypes.c_uint32
        self.module_sha256 = hashlib.sha256(self.module_path.read_bytes()).hexdigest()
        self.driver_path = Path(directory.value) / "drivers" / "ViGEmBus.sys"
        self.driver_sha256 = hashlib.sha256(self.driver_path.read_bytes()).hexdigest()
        if self.driver_sha256 != VERIFIED_DRIVER_SHA256:
            raise RuntimeError("ViGEm driver differs from the verified 1.17.333.0 binary")
        self._verify_module()
        self._verify_target()

    def _verify_module(self) -> None:
        buffer = ctypes.create_unicode_buffer(32768)
        length = self.kernel.GetModuleFileNameW(self.module_handle, buffer, len(buffer))
        if not 0 < length < len(buffer):
            raise RuntimeError("cannot resolve the retained XInput module")
        if os.path.normcase(os.path.abspath(buffer.value)) != os.path.normcase(
            os.path.abspath(self.module_path)
        ):
            raise RuntimeError("XInput resolved outside the explicit System32 module")

    def _verify_target(self) -> None:
        if (
            _handle_value(self.gamepad._busp) != self.busp
            or _handle_value(self.gamepad._devicep) != self.devicep
        ):
            raise RuntimeError("owned ViGEm bus/target pointer changed")
        if not self.vcli.vigem_target_is_attached(self.devicep):
            raise RuntimeError("owned ViGEm target detached")
        if int(self.vcli.vigem_target_get_type(self.devicep)) != 0:
            raise RuntimeError("owned target is not an Xbox360Wired device")

    def identity(self) -> dict[str, Any]:
        self._verify_module()
        self._verify_target()
        return {
            "backend": "windows_native_owned_vigem_xinput",
            "bus_pointer": self.busp,
            "target_pointer": self.devicep,
            "target_type": "Xbox360Wired",
            "target_attached": True,
            "xinput_module_path": str(self.module_path),
            "xinput_module_handle": self.module_handle,
            "xinput_module_sha256": self.module_sha256,
            "verified_driver_path": str(self.driver_path),
            "verified_driver_sha256": self.driver_sha256,
            "verified_driver_version": "1.17.333.0",
            "user_index_api": "vigem_target_x360_get_user_index",
            "user_index_output_bytes": ctypes.sizeof(ctypes.c_uint32),
        }

    def read(self) -> NativeReading:
        self._verify_target()
        self._verify_module()
        slot = ctypes.c_uint32(0xFFFFFFFF)
        result = int(
            self.vcli.vigem_target_x360_get_user_index(
                self.busp,
                self.devicep,
                ctypes.byref(slot),
            )
        )
        if result == VIGEM_SLOT_PENDING and self.slot is None:
            raise _NotReady("owned ViGEm LED/user slot is not assigned yet")
        if result != VIGEM_SUCCESS or slot.value > 3:
            raise RuntimeError(f"owned user-index query failed: {result:#x}/{slot.value}")
        if self.slot is not None and slot.value != self.slot:
            raise RuntimeError("owned native XInput user slot changed")
        state = _XInputState()
        status = int(self.get_state(slot.value, ctypes.byref(state)))
        if status == 1167 and self.slot is None:
            raise _NotReady("assigned owned XInput slot is not connected yet")
        if status != 0:
            raise RuntimeError(f"owned XInputGetState failed: {status}")
        self.slot = int(slot.value)
        self._verify_target()
        self._verify_module()
        check = ctypes.c_uint32(0xFFFFFFFF)
        if (
            int(
                self.vcli.vigem_target_x360_get_user_index(
                    self.busp,
                    self.devicep,
                    ctypes.byref(check),
                )
            )
            != VIGEM_SUCCESS
            or check.value != self.slot
        ):
            raise RuntimeError("owned native user slot changed across read")
        raw = ctypes.string_at(ctypes.addressof(state.Gamepad), 12)
        return NativeReading(self.slot, int(state.dwPacketNumber), raw)

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def _initialize_owned_vigem_neutral(
    gamepad: Any,
    *,
    ensure_foreground: Callable[[], None],
    backend: _Backend,
) -> dict[str, Any]:
    """Explicit fake-backend seam; production callers use the public wrapper."""
    started = backend.now()
    deadline = started + DEADLINE_S
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "kind": "tmrl_owned_vigem_neutral_bootstrap_v1",
        "ok": False,
        "deadline_s": DEADLINE_S,
        "stable_zero_required_s": STABLE_ZERO_S,
        "canonical_driver_boot_axes": list(KNOWN_BOOT_AXES),
        "canonical_driver_boot_report_hex": KNOWN_BOOT_REPORT.hex(),
        "maximum_primer_lsb": 1,
        "primer_axis": "sThumbRX",
        "primer_normalized_amplitude": 1 / 32767,
        "primer_count": 0,
        "reads": [],
        "neutral_restore_attempted": False,
        "neutral_restore_succeeded": False,
    }
    failure: BaseException | None = None
    try:
        identity = backend.identity()
        evidence["identity"] = identity
        if _report_bytes(gamepad) != ZERO_REPORT:
            raise RuntimeError("owned software report is not exactly zero at initialization")
        first: NativeReading | None = None
        while first is None:
            if backend.now() >= deadline:
                raise RuntimeError("owned native slot readiness exceeded three seconds")
            try:
                first = backend.read()
            except _NotReady as exc:
                evidence["reads"].append(
                    {
                        "not_ready": str(exc),
                        "elapsed_s": backend.now() - started,
                    }
                )
                backend.sleep(POLL_S)
        if len(first.raw_report) != 12 or not 0 <= first.user_index <= 3:
            raise RuntimeError("invalid owned native read shape")
        evidence["before"] = first.evidence()
        evidence["reads"].append(first.evidence())
        if first.raw_report not in {ZERO_REPORT, KNOWN_BOOT_REPORT}:
            raise RuntimeError("unknown non-neutral native packet; initialization refused")
        if first.raw_report == KNOWN_BOOT_REPORT:
            ensure_foreground()
            if backend.now() >= deadline or backend.identity() != identity:
                raise RuntimeError("owned identity/deadline changed before neutral cache primer")
            current = backend.read()
            now = backend.now()
            if now >= deadline:
                raise RuntimeError("owned native read exceeded the initialization deadline")
            evidence["reads"].append(current.evidence())
            if current.user_index != first.user_index or current.raw_report != KNOWN_BOOT_REPORT:
                raise RuntimeError("owned native boot packet changed before primer")
            if _report_bytes(gamepad) != ZERO_REPORT:
                raise RuntimeError("owned software report changed before primer")
            # No stick used for steering, no pedal, no button, and no offset compensation.
            # The one-LSB right-stick value is inside the existing 0.001 neutral tolerance.
            primer_failure: BaseException | None = None
            try:
                gamepad.report.sThumbRX = 1
                if _report_bytes(gamepad) != PRIMER_REPORT:
                    raise RuntimeError("cache primer is not the exact authorized one-LSB report")
                evidence["primer_count"] = 1
                gamepad.update()
            except BaseException as exc:
                primer_failure = exc
                raise
            finally:
                evidence["neutral_restore_attempted"] = True
                try:
                    _write_zero(gamepad)
                    evidence["neutral_restore_succeeded"] = True
                except BaseException as cleanup:
                    evidence["neutral_restore_succeeded"] = False
                    evidence["neutral_restore_error_type"] = type(cleanup).__name__
                    if primer_failure is None:
                        raise
        stable_started: float | None = None
        stable_reads = 0
        while True:
            now = backend.now()
            if now >= deadline:
                raise RuntimeError("owned native neutral stability exceeded three seconds")
            if backend.identity() != identity:
                raise RuntimeError("owned native identity changed during neutral verification")
            current = backend.read()
            now = backend.now()
            if now >= deadline:
                raise RuntimeError("owned native read exceeded the initialization deadline")
            evidence["reads"].append(current.evidence())
            if current.user_index != first.user_index:
                raise RuntimeError("owned native slot changed during neutral verification")
            if current.raw_report != ZERO_REPORT:
                if (
                    evidence["primer_count"] != 1
                    or current.raw_report not in {KNOWN_BOOT_REPORT, PRIMER_REPORT}
                    or stable_started is not None
                ):
                    raise RuntimeError("unexpected nonzero packet after neutral initialization")
                # A pending USB completion may expose only the known boot packet
                # or our exact one-LSB report before the first observed zero.
                # Neither packet can qualify toward the required zero suffix.
                backend.sleep(POLL_S)
                continue
            if stable_started is None:
                stable_started = now
            stable_reads += 1
            if stable_reads >= 2 and now - stable_started >= STABLE_ZERO_S:
                if _report_bytes(gamepad) != ZERO_REPORT:
                    raise RuntimeError("owned final software report is not exactly zero")
                evidence.update(
                    {
                        "ok": True,
                        "after": current.evidence(),
                        "stable_zero_reads": stable_reads,
                        "stable_zero_s": now - stable_started,
                        "elapsed_s": now - started,
                        "owned_final_report_hex": _report_bytes(gamepad).hex(),
                    }
                )
                return evidence
            backend.sleep(POLL_S)
    except BaseException as exc:
        failure = exc
        raise NeutralBootstrapError("owned ViGEm neutral initialization failed", evidence) from exc
    finally:
        if failure is not None:
            evidence["neutral_restore_attempted"] = True
            try:
                _write_zero(gamepad)
                evidence["neutral_restore_succeeded"] = True
            except BaseException as cleanup:
                evidence["neutral_restore_succeeded"] = False
                evidence["neutral_restore_error_type"] = type(cleanup).__name__


def initialize_owned_vigem_neutral(
    gamepad: Any,
    *,
    ensure_foreground: Callable[[], None],
) -> dict[str, Any]:
    """Verify one positively owned target; never scan or select an arbitrary slot."""
    try:
        backend = _WindowsBackend(gamepad)
    except BaseException as exc:
        evidence: dict[str, Any] = {
            "schema_version": 1,
            "kind": "tmrl_owned_vigem_neutral_bootstrap_v1",
            "ok": False,
            "native_backend_initialization_error_type": type(exc).__name__,
            "neutral_restore_attempted": True,
            "neutral_restore_succeeded": False,
        }
        try:
            _write_zero(gamepad)
            evidence["neutral_restore_succeeded"] = True
        except BaseException as cleanup:
            evidence["neutral_restore_error_type"] = type(cleanup).__name__
        raise NeutralBootstrapError(
            "cannot establish owned native ViGEm identity",
            evidence,
        ) from exc
    return _initialize_owned_vigem_neutral(
        gamepad,
        ensure_foreground=ensure_foreground,
        backend=backend,
    )
