"""Retained native WSL wrapper identity, with Windows system hardlink support.

Only the exact GetSystemDirectoryW()/wsl.exe image may use this exception to
the benchmark's exclusive-artifact hash rule. Stop remains a private protocol;
this subclass deliberately has no termination capability.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

from tools import grouped_persistence_benchmark_child as child

_MAX_IMAGE_BYTES = 64 * 1024 * 1024


def _system_wsl_path(kernel: Any) -> Path:
    kernel.GetSystemDirectoryW.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32)
    kernel.GetSystemDirectoryW.restype = ctypes.c_uint32
    directory = ctypes.create_unicode_buffer(32768)
    length = kernel.GetSystemDirectoryW(directory, len(directory))
    if not 0 < length < len(directory):
        raise RuntimeError("native Windows system directory is unproven")
    return Path(directory.value) / "wsl.exe"


def _stamp(value: os.stat_result) -> tuple[int, int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
        value.st_mode,
        value.st_nlink,
    )


def _same_file(value: os.stat_result) -> tuple[int, int, int, int]:
    # Windows path and descriptor ctime APIs have differing meanings. Compare
    # ctime within each API, never use it as a cross-API identity claim.
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _regular_nonreparse(value: os.stat_result) -> None:
    if not stat.S_ISREG(value.st_mode) or getattr(value, "st_file_attributes", 0) & 0x400:
        raise RuntimeError("system WSL image is not a regular non-reparse file")
    if value.st_nlink < 1 or not 0 < value.st_size <= _MAX_IMAGE_BYTES:
        raise RuntimeError("system WSL image size/link identity is invalid")


def _hash_system_wsl(image: str, kernel: Any) -> str:
    expected = _system_wsl_path(kernel)
    if os.path.normcase(os.path.abspath(image)) != os.path.normcase(os.path.abspath(expected)):
        raise RuntimeError("WSL wrapper image is not the exact native System32/wsl.exe")
    path = Path(image)
    before = path.lstat()
    _regular_nonreparse(before)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        _regular_nonreparse(opened)
        if _same_file(opened) != _same_file(before):
            raise RuntimeError("system WSL image changed while opening")
        digest = hashlib.sha256()
        total = 0
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > before.st_size:
                raise RuntimeError("system WSL image changed while hashing")
            digest.update(block)
        after_descriptor = os.fstat(descriptor)
        if total != before.st_size or _stamp(after_descriptor) != _stamp(opened):
            raise RuntimeError("system WSL descriptor identity changed while hashing")
        after_path = path.lstat()
        _regular_nonreparse(after_path)
        if _stamp(after_path) != _stamp(before) or _same_file(after_path) != _same_file(opened):
            raise RuntimeError("system WSL path identity changed while hashing")
        return digest.hexdigest()
    finally:
        os.close(descriptor)


class OwnedSystemWslChild(child.OwnedWindowsChild):
    """Original Popen/duplicated handle; no PID lookup or signal for cleanup."""

    def verify_alive(self) -> dict[str, Any]:
        before = child._native_identity(self.kernel, self.handle)
        if before["pid"] != self.process.pid or before["creation_filetime_100ns"] != self.birth:
            raise RuntimeError("retained child kernel identity changed")
        if before["exit_code"] != 259 or before["exit_filetime_100ns"] != 0:
            raise RuntimeError("retained child is not live")
        image = child._image(self.kernel, self.handle)
        observed = child.psutil.Process(self.process.pid)
        argv = observed.cmdline()
        parent = observed.ppid()
        created_ns = round(observed.create_time() * 1e9)
        native_ns = (self.birth - 116444736000000000) * 100
        after = child._native_identity(self.kernel, self.handle)
        if (
            after != before
            or Path(image).resolve() != Path(self.argv[0]).resolve()
            or argv != self.argv
            or parent != os.getpid()
            or abs(created_ns - native_ns) > 1_000_000
            or self.process.pid == os.getpid()
        ):
            raise RuntimeError("exact child executable/argv/parent/birth is unproven")
        digest = _hash_system_wsl(image, self.kernel)
        if child._native_identity(self.kernel, self.handle) != before:
            raise RuntimeError("retained WSL child changed during image verification")
        return {
            "pid": self.process.pid,
            "parent_pid": parent,
            "creation_filetime_100ns": self.birth,
            "executable": image,
            "executable_sha256": digest,
            "argv": argv,
            "command_line_sha256": hashlib.sha256(
                subprocess.list2cmdline(argv).encode("utf-8")
            ).hexdigest(),
            "retained_spawn_handle": True,
            "creation_flags": "CREATE_NO_WINDOW",
            "system_image_hardlinks_allowed": True,
            "termination_capability": False,
        }

    def terminate_owned(self) -> None:
        raise RuntimeError("WSL wrapper termination is forbidden; use its private stop protocol")
