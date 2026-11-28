"""Fail-closed, offline WSL2/ROCm acceptance and SAC throughput benchmark.

This module never imports the bridge or controller stack, opens a network connection, or writes
to a policy checkpoint.  It probes the local WSL/Windows driver boundary, validates the exact
ROCm/PyTorch stack, clones an authoritative CPU checkpoint into disposable learners, and runs
the project's real SAC update on CPU and ROCm.  The checkpoint is hashed before and after all
work so the report proves that the source artifact was not changed.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import stat
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, Protocol

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.checkpoint import atomic_json
from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.geometry_preview_learner_runtime import install_geometry_preview_learner_runtime
from tmrl_speedrun.observation_factory import make_observation_builder
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.replay import ReplayBatch
from tmrl_speedrun.reward import REWARD_COMPONENTS

SCHEMA_VERSION = 1
EXPECTED_PACKAGES: dict[str, str] = {
    "amdgpu-install": "30.30.1.0.30300100-2303411.24.04",
    "rocm": "7.2.1.70201-81~24.04",
    "rocm-core": "7.2.1.70201-81~24.04",
    "rocdxg-roct": "1.2.0",
}
FORBIDDEN_LEGACY_PACKAGES = ("amdgpu-dkms", "hsa-runtime-rocr4wsl-amdgpu")
EXPECTED_DRIVER_STORE_VERSIONS = ("32.0.31035.1003", "32.0.21045.1000")
EXPECTED_TORCH_PREFIX = "2.9.1+rocm7.2.1"
EXPECTED_HIP_PREFIX = "7.2"
EXPECTED_BOOTSTRAP_NAME = "amdgpu-install_7.2.1.70201-1_all.deb"
EXPECTED_BOOTSTRAP_SHA256 = "4c0338a241c15b12c14eb3aeb4012ea0d55dba681737ea8482248041a16c2afa"
EXPECTED_BOOTSTRAP_INTERNAL_VERSION = EXPECTED_PACKAGES["amdgpu-install"]
DEFAULT_BOOTSTRAP_PATH = Path("/opt/tmrl-install") / EXPECTED_BOOTSTRAP_NAME
WINDOWS_POWERSHELL_PATH = Path("/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-4
PARITY_RELATIVE_FLOOR = PARITY_ATOL / PARITY_RTOL


class RocmAcceptanceError(RuntimeError):
    """Raised when a benchmark input is unsafe or internally inconsistent."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    error: str | None = None


class CommandRunner(Protocol):
    def __call__(self, argv: Sequence[str], timeout_s: float = 15.0) -> CommandResult: ...


@dataclass(frozen=True, slots=True)
class BenchmarkContext:
    config: ProjectConfig
    config_path: Path
    config_sha256: str
    centerline_path: Path
    centerline_sha256: str
    checkpoint_path: Path
    checkpoint_before: dict[str, Any]
    checkpoint_payload: dict[str, Any]
    learner_state: dict[str, Any]
    observation_dim: int
    action_dim: int
    batch: ReplayBatch
    batch_indices: tuple[int, ...]
    batch_sha256: str


def _error_text(exc: BaseException) -> str:
    detail = str(exc).strip()
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_fact(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not result["exists"]:
        return result
    try:
        metadata = path.stat()
        result.update(
            size_bytes=metadata.st_size,
            mtime_ns=metadata.st_mtime_ns,
            is_file=stat.S_ISREG(metadata.st_mode),
            is_directory=stat.S_ISDIR(metadata.st_mode),
            is_character_device=stat.S_ISCHR(metadata.st_mode),
            is_symlink=path.is_symlink(),
        )
        if include_hash and stat.S_ISREG(metadata.st_mode):
            result["sha256"] = _sha256_file(path)
    except OSError as exc:
        result["error"] = _error_text(exc)
    return result


def _text_file_fact(path: Path) -> dict[str, Any]:
    result = _file_fact(path)
    if not result.get("exists"):
        return result
    try:
        result["value"] = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        result["read_error"] = _error_text(exc)
    return result


def _default_command_runner(argv: Sequence[str], timeout_s: float = 15.0) -> CommandResult:
    arguments = tuple(str(value) for value in argv)
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CommandResult(arguments, 127, "", "", _error_text(exc))
    return CommandResult(
        arguments,
        int(completed.returncode),
        completed.stdout,
        completed.stderr,
    )


def _parse_os_release(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        key, separator, raw_value = line.partition("=")
        if separator and key:
            result[key] = raw_value.strip().strip('"')
    return result


def _package_fact(name: str, runner: CommandRunner) -> dict[str, Any]:
    result = runner(
        (
            "dpkg-query",
            "--show",
            "--showformat=${Version}\t${db:Status-Abbrev}",
            name,
        )
    )
    raw = result.stdout.strip()
    version, separator, status_code = raw.partition("\t")
    installed = result.returncode == 0 and separator == "\t" and status_code.startswith("ii")
    return {
        "installed": installed,
        "version": version if installed else None,
        "status_code": status_code if separator else None,
        "returncode": result.returncode,
        "stderr": result.stderr.strip() or None,
        "error": result.error,
    }


def _bootstrap_package_fact(path: Path, runner: CommandRunner) -> dict[str, Any]:
    artifact = _file_fact(path)
    version_result = runner(("dpkg-deb", "--field", str(path), "Version"))
    internal_version = version_result.stdout.strip() if version_result.returncode == 0 else None
    return {
        "download_filename": path.name,
        "expected_download_filename": EXPECTED_BOOTSTRAP_NAME,
        "artifact": artifact,
        "internal_package_version": internal_version,
        "internal_version_query": {
            "returncode": version_result.returncode,
            "stderr": version_result.stderr.strip() or None,
            "error": version_result.error,
        },
        "provenance_note": (
            "The AMD download filename uses the 7.2.1.70201 release label while its Debian "
            "control metadata intentionally installs the 30.30.1 amdgpu branch version."
        ),
    }


def _windows_driver_fact(runner: CommandRunner) -> dict[str, Any]:
    command = (
        "$ErrorActionPreference='Stop'; "
        "$items=@(Get-CimInstance Win32_PnPSignedDriver | "
        "Where-Object { $_.DeviceClass -eq 'DISPLAY' -and "
        "$_.Manufacturer -match 'AMD|Advanced Micro Devices' } | "
        "Select-Object DeviceName,DriverVersion,DriverDate,InfName,Manufacturer); "
        "ConvertTo-Json -InputObject $items -Compress"
    )
    result = runner(
        (
            str(WINDOWS_POWERSHELL_PATH),
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command,
        )
    )
    adapters: list[dict[str, Any]] = []
    parse_error: str | None = None
    if result.returncode == 0:
        try:
            decoded = json.loads(result.stdout)
            if isinstance(decoded, dict):
                decoded = [decoded]
            if isinstance(decoded, list):
                adapters = [dict(item) for item in decoded if isinstance(item, dict)]
            else:
                parse_error = "PowerShell driver result is not an array"
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            parse_error = _error_text(exc)
    return {
        "query_ok": result.returncode == 0 and parse_error is None,
        "expected_adrenalin_release": "26.7.1",
        "published_driver_store_versions": list(EXPECTED_DRIVER_STORE_VERSIONS),
        "powershell_path": str(WINDOWS_POWERSHELL_PATH),
        "adapters": adapters,
        "returncode": result.returncode,
        "stderr": result.stderr.strip() or None,
        "error": result.error or parse_error,
    }


def _command_fact(result: CommandResult, *, retain_lines: int = 80) -> dict[str, Any]:
    lines = result.stdout.splitlines()
    return {
        "argv": list(result.argv),
        "returncode": result.returncode,
        "stdout_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest(),
        "stdout_lines": len(lines),
        "excerpt": lines[:retain_lines],
        "stderr": result.stderr.strip() or None,
        "error": result.error,
    }


def collect_wsl_rocm_facts(*, runner: CommandRunner = _default_command_runner) -> dict[str, Any]:
    """Collect JSON-safe facts using only local files and read-only commands."""

    os_release_path = Path("/etc/os-release")
    try:
        os_release = _parse_os_release(os_release_path.read_text(encoding="utf-8"))
    except OSError as exc:
        os_release = {"read_error": _error_text(exc)}

    packages = {
        name: _package_fact(name, runner)
        for name in (*EXPECTED_PACKAGES, *FORBIDDEN_LEGACY_PACKAGES)
    }
    rocminfo_result = runner(("rocminfo",), 30.0)
    rocminfo = _command_fact(rocminfo_result)
    relevant = [
        line.strip()
        for line in rocminfo_result.stdout.splitlines()
        if re.search(r"\b(Name|Marketing Name|Vendor Name):", line)
        and ("gfx" in line.lower() or "amd" in line.lower() or "radeon" in line.lower())
    ]
    rocminfo["agent_identity_lines"] = relevant
    rocminfo["gfx1100_detected"] = bool(
        re.search(r"Name:\s+gfx1100(?:\s|$)", rocminfo_result.stdout)
    )
    rocminfo["rx_7900_xtx_detected"] = bool(
        re.search(r"Marketing Name:\s+(?:AMD\s+)?Radeon RX 7900 XTX", rocminfo_result.stdout)
    )

    rocdxg_path = Path("/opt/rocm/lib/librocdxg.so")
    ldd_result = runner(("ldd", str(rocdxg_path)))
    ldd = _command_fact(ldd_result)
    ldd["missing_libraries"] = [
        line.strip() for line in ldd_result.stdout.splitlines() if "not found" in line.lower()
    ]

    hipconfig = _command_fact(runner(("hipconfig", "--version")))
    agent_enumerator = _command_fact(runner(("rocm_agent_enumerator",)))
    rocprofv3 = _command_fact(runner(("rocprofv3", "--version")))

    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os_release": os_release,
        "environment": {
            "HSA_ENABLE_DXG_DETECTION": os.environ.get("HSA_ENABLE_DXG_DETECTION"),
            "HSA_OVERRIDE_GFX_VERSION": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
            "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        },
        "device_nodes": {
            "dxg": _file_fact(Path("/dev/dxg"), include_hash=False),
            "kfd": _file_fact(Path("/dev/kfd"), include_hash=False),
            "kfd_topology_nodes": _file_fact(
                Path("/sys/class/kfd/kfd/topology/nodes"), include_hash=False
            ),
        },
        "libraries": {
            "dxcore": _file_fact(Path("/usr/lib/wsl/lib/libdxcore.so")),
            "rocdxg": _file_fact(rocdxg_path),
        },
        "packages": packages,
        "bootstrap_package": _bootstrap_package_fact(DEFAULT_BOOTSTRAP_PATH, runner),
        "apt_sources": {
            "amdgpu": _text_file_fact(Path("/etc/apt/sources.list.d/amdgpu.list")),
            "rocm": _text_file_fact(Path("/etc/apt/sources.list.d/rocm.list")),
        },
        "windows_driver": _windows_driver_fact(runner),
        "runtime": {
            "rocm_version_file": _text_file_fact(Path("/opt/rocm/.info/version")),
            "hipconfig_version": hipconfig,
            "agent_enumerator": agent_enumerator,
            "rocprofv3_version": rocprofv3,
        },
        "rocminfo": rocminfo,
        "rocdxg_dependencies": ldd,
    }


def _check(
    name: str,
    ok: bool,
    *,
    expected: Any,
    observed: Any,
    detail: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "expected": expected,
        "observed": observed,
        "detail": detail,
    }


def evaluate_wsl_rocm_facts(facts: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate collected facts without performing any additional I/O."""

    checks: list[dict[str, Any]] = []
    platform_fact = facts.get("platform", {})
    release = str(platform_fact.get("release", ""))
    checks.append(
        _check(
            "wsl2_linux_kernel",
            str(platform_fact.get("system", "")).lower() == "linux"
            and "microsoft" in release.lower(),
            expected="Linux kernel release containing Microsoft/WSL",
            observed={"system": platform_fact.get("system"), "release": release},
            detail="ROCDXG is accepted only inside WSL2, never native Windows or native Linux.",
        )
    )
    os_release = facts.get("os_release", {})
    checks.append(
        _check(
            "ubuntu_24_04",
            os_release.get("ID") == "ubuntu" and os_release.get("VERSION_ID") == "24.04",
            expected={"ID": "ubuntu", "VERSION_ID": "24.04"},
            observed={"ID": os_release.get("ID"), "VERSION_ID": os_release.get("VERSION_ID")},
            detail="The published cp312 wheel/package combination targets Ubuntu 24.04.",
        )
    )

    environment = facts.get("environment", {})
    checks.extend(
        (
            _check(
                "dxg_detection_enabled",
                environment.get("HSA_ENABLE_DXG_DETECTION") == "1",
                expected="1",
                observed=environment.get("HSA_ENABLE_DXG_DETECTION"),
                detail="ROCm 7.2.1 requires this session-scoped ROCDXG loader switch.",
            ),
            _check(
                "no_gfx_spoof",
                environment.get("HSA_OVERRIDE_GFX_VERSION") in {None, ""},
                expected="unset",
                observed=environment.get("HSA_OVERRIDE_GFX_VERSION"),
                detail=(
                    "The supported gfx1100 device must not be accepted through "
                    "architecture spoofing."
                ),
            ),
        )
    )

    dxg = facts.get("device_nodes", {}).get("dxg", {})
    checks.append(
        _check(
            "dxg_character_device",
            bool(dxg.get("exists")) and bool(dxg.get("is_character_device")),
            expected="existing character device /dev/dxg",
            observed=dxg,
            detail="ROCDXG reaches the Windows display driver through DXCore and /dev/dxg.",
        )
    )
    libraries = facts.get("libraries", {})
    for key, path in (
        ("dxcore", "/usr/lib/wsl/lib/libdxcore.so"),
        ("rocdxg", "/opt/rocm/lib/librocdxg.so"),
    ):
        observed = libraries.get(key, {})
        checks.append(
            _check(
                f"{key}_library",
                bool(observed.get("exists")) and isinstance(observed.get("sha256"), str),
                expected=f"readable, hashed {path}",
                observed=observed,
                detail="The exact bridge/runtime library is recorded in the artifact.",
            )
        )

    packages = facts.get("packages", {})
    for name, version in EXPECTED_PACKAGES.items():
        observed = packages.get(name, {})
        checks.append(
            _check(
                f"package_{name}",
                bool(observed.get("installed")) and observed.get("version") == version,
                expected=version,
                observed=observed.get("version"),
                detail="Package versions are pinned to the researched ROCm 7.2.1 stack.",
            )
        )
    for name in FORBIDDEN_LEGACY_PACKAGES:
        observed = packages.get(name, {})
        checks.append(
            _check(
                f"legacy_package_absent_{name}",
                not bool(observed.get("installed")),
                expected="not installed",
                observed=observed,
                detail="ROCDXG must not be mixed with the legacy roc4wsl or Linux DKMS path.",
            )
        )

    bootstrap = facts.get("bootstrap_package", {})
    bootstrap_artifact = bootstrap.get("artifact", {}) if isinstance(bootstrap, Mapping) else {}
    checks.append(
        _check(
            "amdgpu_bootstrap_artifact",
            bootstrap.get("download_filename") == EXPECTED_BOOTSTRAP_NAME
            and bootstrap_artifact.get("exists") is True
            and bootstrap_artifact.get("sha256") == EXPECTED_BOOTSTRAP_SHA256
            and bootstrap.get("internal_package_version") == EXPECTED_BOOTSTRAP_INTERNAL_VERSION,
            expected={
                "filename": EXPECTED_BOOTSTRAP_NAME,
                "sha256": EXPECTED_BOOTSTRAP_SHA256,
                "internal_package_version": EXPECTED_BOOTSTRAP_INTERNAL_VERSION,
            },
            observed=bootstrap,
            detail=(
                "The release-labelled download and its different internal Debian version "
                "are independently pinned instead of treating the filename as dpkg metadata."
            ),
        )
    )

    apt_sources = facts.get("apt_sources", {})
    amdgpu_source = apt_sources.get("amdgpu", {})
    rocm_source = apt_sources.get("rocm", {})
    amdgpu_lines = [
        line.strip()
        for line in str(amdgpu_source.get("value", "")).splitlines()
        if line.strip().startswith("deb ")
    ]
    rocm_lines = [
        line.strip()
        for line in str(rocm_source.get("value", "")).splitlines()
        if line.strip().startswith("deb ")
    ]
    checks.extend(
        (
            _check(
                "amdgpu_30_30_1_apt_source",
                any(
                    "repo.radeon.com/amdgpu/30.30.1/ubuntu" in line and line.endswith(" noble main")
                    for line in amdgpu_lines
                ),
                expected="active amdgpu/30.30.1 Ubuntu noble source",
                observed=amdgpu_lines,
                detail="The amdgpu bootstrap branch is pinned independently of ROCm.",
            ),
            _check(
                "rocm_7_2_1_apt_source",
                any(
                    "repo.radeon.com/rocm/apt/7.2.1" in line and line.endswith(" noble main")
                    for line in rocm_lines
                ),
                expected="active rocm/apt/7.2.1 Ubuntu noble source",
                observed=rocm_lines,
                detail="The ROCm runtime repository remains pinned to exactly 7.2.1.",
            ),
        )
    )

    driver = facts.get("windows_driver", {})
    adapters = driver.get("adapters", []) if isinstance(driver, Mapping) else []
    target_adapters = [
        item
        for item in adapters
        if isinstance(item, Mapping) and "7900 XTX" in str(item.get("DeviceName", ""))
    ]
    driver_versions = [str(item.get("DriverVersion", "")) for item in target_adapters]
    checks.append(
        _check(
            "windows_26_7_1_driver_store",
            bool(driver.get("query_ok"))
            and bool(target_adapters)
            and all(version in EXPECTED_DRIVER_STORE_VERSIONS for version in driver_versions),
            expected={
                "device": "Radeon RX 7900 XTX",
                "driver_store_versions": list(EXPECTED_DRIVER_STORE_VERSIONS),
            },
            observed=target_adapters,
            detail="AMD publishes both driver-store branches in the Adrenalin 26.7.1 package.",
        )
    )

    rocminfo = facts.get("rocminfo", {})
    checks.extend(
        (
            _check(
                "rocminfo_exit",
                rocminfo.get("returncode") == 0,
                expected=0,
                observed=rocminfo.get("returncode"),
                detail="rocminfo must initialize the HSA runtime successfully.",
            ),
            _check(
                "rocminfo_gfx1100",
                bool(rocminfo.get("gfx1100_detected")),
                expected="Name: gfx1100",
                observed=rocminfo.get("agent_identity_lines"),
                detail="Architecture spoofing is forbidden, so the real agent must be gfx1100.",
            ),
            _check(
                "rocminfo_rx_7900_xtx",
                bool(rocminfo.get("rx_7900_xtx_detected")),
                expected="Marketing Name: Radeon RX 7900 XTX",
                observed=rocminfo.get("agent_identity_lines"),
                detail="The intended physical GPU must be the HSA agent.",
            ),
        )
    )
    dependencies = facts.get("rocdxg_dependencies", {})
    checks.append(
        _check(
            "rocdxg_link_dependencies",
            dependencies.get("returncode") == 0 and not dependencies.get("missing_libraries"),
            expected="ldd exit 0 with no missing libraries",
            observed={
                "returncode": dependencies.get("returncode"),
                "missing_libraries": dependencies.get("missing_libraries"),
            },
            detail="A present but unloadable librocdxg does not pass acceptance.",
        )
    )
    return {"ok": all(bool(item["ok"]) for item in checks), "checks": checks}


def _numpy_version_supported(version: str) -> bool:
    match = re.match(r"^(\d+)\.(\d+)", version)
    if match is None:
        return False
    major, minor = (int(value) for value in match.groups())
    return (major, minor) >= (1, 26) and major < 3


def _version_has_prefix(version: str, prefix: str) -> bool:
    """Match a release prefix without accepting an adjacent extra digit."""

    return version == prefix or (
        version.startswith(prefix)
        and len(version) > len(prefix)
        and version[len(prefix)] in {".", "+", "-"}
    )


def _batch_sha256(batch: ReplayBatch, indices: Sequence[int]) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(indices), separators=(",", ":")).encode("ascii"))
    for name in (
        "observations",
        "actions",
        "rewards",
        "next_observations",
        "terminated",
        "truncated",
        "reward_components",
    ):
        value = np.ascontiguousarray(getattr(batch, name))
        digest.update(name.encode("ascii"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


def _resolve_project_path(project_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def _validate_checkpoint_config(payload: Mapping[str, Any], config: ProjectConfig) -> None:
    snapshot = payload.get("config")
    if not isinstance(snapshot, Mapping):
        raise RocmAcceptanceError("checkpoint has no configuration snapshot")
    current = config_summary(config)
    for section in ("observation", "algorithm", "replay"):
        if snapshot.get(section) != current.get(section):
            raise RocmAcceptanceError(
                f"checkpoint {section} config does not match benchmark config"
            )
    snapshot_experiment = snapshot.get("experiment")
    if not isinstance(snapshot_experiment, Mapping):
        raise RocmAcceptanceError("checkpoint experiment config is missing")
    if snapshot_experiment.get("seed") != config.experiment.seed:
        raise RocmAcceptanceError("checkpoint seed does not match benchmark config")


def load_benchmark_context(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    project_root: str | Path,
) -> BenchmarkContext:
    """Load and validate benchmark inputs without changing the source checkpoint."""

    root = Path(project_root).expanduser().resolve()
    resolved_config = _resolve_project_path(root, config_path)
    resolved_checkpoint = _resolve_project_path(root, checkpoint_path)
    if not resolved_config.is_file():
        raise RocmAcceptanceError(f"configuration does not exist: {resolved_config}")
    if not resolved_checkpoint.is_file():
        raise RocmAcceptanceError(f"checkpoint does not exist: {resolved_checkpoint}")
    config = load_config(resolved_config)
    centerline_path = _resolve_project_path(root, config.progress.centerline_path)
    centerline = Centerline.from_csv(centerline_path)
    observation_dim = make_observation_builder(config.observation, centerline).spec.dimension
    checkpoint_before = _file_fact(resolved_checkpoint)

    try:
        import torch
    except ImportError as exc:
        raise RocmAcceptanceError("PyTorch is required to inspect the checkpoint") from exc
    try:
        payload = torch.load(resolved_checkpoint, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RocmAcceptanceError(f"could not load checkpoint: {_error_text(exc)}") from exc
    if not isinstance(payload, dict):
        raise RocmAcceptanceError("checkpoint payload must be a mapping")
    if payload.get("schema_version") != 2:
        raise RocmAcceptanceError("checkpoint must use resumable schema version 2")
    if payload.get("training_source") not in {
        "fresh_random_sac_policy",
        "continued_pure_rl_policy",
    }:
        raise RocmAcceptanceError("checkpoint is not a pure SAC reinforcement-learning artifact")
    _validate_checkpoint_config(payload, config)

    identity = payload.get("continuation_identity")
    if not isinstance(identity, Mapping):
        raise RocmAcceptanceError("checkpoint continuation identity is missing")
    centerline_sha256 = _sha256_file(centerline_path)
    if identity.get("centerline_sha256") != centerline_sha256:
        raise RocmAcceptanceError("checkpoint centerline hash does not match the project track")
    if identity.get("observation_dim") != observation_dim or identity.get("action_dim") != 3:
        raise RocmAcceptanceError(
            "checkpoint dimensions do not match project observation/action schema"
        )

    learner_state = payload.get("learner")
    replay_state = payload.get("replay")
    if not isinstance(learner_state, dict) or not isinstance(replay_state, Mapping):
        raise RocmAcceptanceError("checkpoint learner or replay state is missing")
    if learner_state.get("observation_dim") != observation_dim:
        raise RocmAcceptanceError("learner observation dimension mismatch")
    if learner_state.get("action_dim") != 3:
        raise RocmAcceptanceError("learner action dimension mismatch")

    expected_replay_metadata = {
        "schema_version": 2,
        "capacity": config.replay.capacity,
        "observation_dim": observation_dim,
        "action_dim": 3,
        "storage_dtype": config.replay.storage_dtype,
    }
    for name, expected in expected_replay_metadata.items():
        if replay_state.get(name) != expected:
            raise RocmAcceptanceError(
                f"checkpoint replay {name} does not match benchmark config/schema"
            )
    component_names = replay_state.get("component_names")
    if isinstance(component_names, list):
        component_names = tuple(component_names)
    if component_names != REWARD_COMPONENTS:
        raise RocmAcceptanceError("checkpoint replay reward component schema mismatch")

    data = replay_state.get("data")
    size = replay_state.get("size")
    if not isinstance(data, Mapping) or isinstance(size, bool) or not isinstance(size, int):
        raise RocmAcceptanceError("checkpoint replay has no full resumable data")
    batch_size = config.replay.batch_size
    if size < batch_size:
        raise RocmAcceptanceError("checkpoint replay is smaller than the configured batch")
    indices = tuple(int(value) for value in np.linspace(0, size - 1, batch_size, dtype=np.int64))

    def rows(name: str, dtype: Any) -> np.ndarray:
        value = data.get(name)
        if value is None:
            raise RocmAcceptanceError(f"checkpoint replay is missing {name}")
        array = np.asarray(value)
        if array.shape[0] != size:
            raise RocmAcceptanceError(f"checkpoint replay {name} length does not match replay size")
        selected = np.asarray(array[list(indices)], dtype=dtype).copy()
        if not np.isfinite(selected).all():
            raise RocmAcceptanceError(f"checkpoint replay {name} contains non-finite values")
        return selected

    batch = ReplayBatch(
        observations=rows("observations", np.float32),
        actions=rows("actions", np.float32),
        rewards=rows("rewards", np.float32),
        next_observations=rows("next_observations", np.float32),
        terminated=rows("terminated", np.float32),
        truncated=rows("truncated", np.float32),
        reward_components=rows("reward_components", np.float32),
    )
    if batch.observations.shape != (batch_size, observation_dim):
        raise RocmAcceptanceError("checkpoint batch observation shape mismatch")
    if batch.actions.shape != (batch_size, 3):
        raise RocmAcceptanceError("checkpoint batch action shape mismatch")
    expected_shapes = {
        "rewards": (batch_size,),
        "next_observations": (batch_size, observation_dim),
        "terminated": (batch_size,),
        "truncated": (batch_size,),
        "reward_components": (batch_size, len(REWARD_COMPONENTS)),
    }
    for name, expected_shape in expected_shapes.items():
        if getattr(batch, name).shape != expected_shape:
            raise RocmAcceptanceError(f"checkpoint batch {name} shape mismatch")

    return BenchmarkContext(
        config=config,
        config_path=resolved_config,
        config_sha256=_sha256_file(resolved_config),
        centerline_path=centerline_path,
        centerline_sha256=centerline_sha256,
        checkpoint_path=resolved_checkpoint,
        checkpoint_before=checkpoint_before,
        checkpoint_payload=payload,
        learner_state=learner_state,
        observation_dim=observation_dim,
        action_dim=3,
        batch=batch,
        batch_indices=indices,
        batch_sha256=_batch_sha256(batch, indices),
    )


def _learner_for_device(context: BenchmarkContext, device: str) -> SACLearner:
    algorithm = dataclasses.replace(context.config.algorithm, device=device)
    preview_enabled = context.config.observation.geometry_preview != "disabled"
    guard_arguments = {"policy_guard": context.config.policy_guard} if preview_enabled else {}
    learner = SACLearner(
        context.observation_dim,
        algorithm,
        action_dim=context.action_dim,
        seed=context.config.experiment.seed,
        **guard_arguments,
    )
    state = copy.deepcopy(context.learner_state)
    # Device is intentionally the only in-memory checkpoint field adapted for this disposable
    # benchmark clone.  The authoritative file remains byte-for-byte untouched.
    state["config"] = asdict(algorithm)
    learner.load_state_dict(state)
    if preview_enabled:
        clone_config = dataclasses.replace(context.config, algorithm=algorithm)
        install_geometry_preview_learner_runtime(
            learner, clone_config, centerline=Centerline.from_csv(context.centerline_path)
        )
    return learner


def _same_device(torch: Any, value: Any, expected: Any) -> bool:
    if not torch.is_tensor(value):
        return False
    actual = value.device
    return actual.type == expected.type and (
        expected.index is None or actual.index in {None, expected.index}
    )


def _learner_placement(torch: Any, learner: SACLearner, expected: Any) -> dict[str, Any]:
    modules = {
        "actor": list(learner.actor.parameters()),
        "critic": list(learner.critic.parameters()),
        "target_critic": list(learner.target_critic.parameters()),
    }
    parameters = [value for values in modules.values() for value in values]
    gradients = [value.grad for value in parameters if value.grad is not None]
    optimizer_moments: dict[str, list[Any]] = {}
    optimizer_moments_complete: dict[str, bool] = {}
    optimizer_devices: dict[str, list[str]] = {}
    optimizer_step_devices: dict[str, list[str]] = {}
    for name, optimizer in (
        ("actor", learner.actor_optimizer),
        ("critic", learner.critic_optimizer),
        ("alpha", learner.alpha_optimizer),
    ):
        states = list(optimizer.state.values())
        moments = []
        complete = bool(states)
        steps: list[Any] = []
        for state_values in states:
            for required_name in ("exp_avg", "exp_avg_sq"):
                value = state_values.get(required_name)
                complete = complete and torch.is_tensor(value)
                if torch.is_tensor(value):
                    moments.append(value)
            maximum_moment = state_values.get("max_exp_avg_sq")
            if torch.is_tensor(maximum_moment):
                moments.append(maximum_moment)
            step = state_values.get("step")
            if torch.is_tensor(step):
                steps.append(step)
        optimizer_moments[name] = moments
        optimizer_moments_complete[name] = complete
        optimizer_devices[name] = sorted({str(value.device) for value in moments})
        optimizer_step_devices[name] = sorted({str(value.device) for value in steps})
    checks = {
        "parameters": bool(parameters)
        and all(_same_device(torch, value, expected) for value in parameters),
        "gradients": bool(gradients)
        and all(_same_device(torch, value, expected) for value in gradients),
        "log_alpha": _same_device(torch, learner.log_alpha, expected),
        "actor_adam_moments": optimizer_moments_complete["actor"]
        and bool(optimizer_moments["actor"])
        and all(_same_device(torch, value, expected) for value in optimizer_moments["actor"]),
        "critic_adam_moments": optimizer_moments_complete["critic"]
        and bool(optimizer_moments["critic"])
        and all(_same_device(torch, value, expected) for value in optimizer_moments["critic"]),
        "alpha_adam_moments": optimizer_moments_complete["alpha"]
        and bool(optimizer_moments["alpha"])
        and all(_same_device(torch, value, expected) for value in optimizer_moments["alpha"]),
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "parameter_devices": sorted({str(value.device) for value in parameters}),
        "gradient_devices": sorted({str(value.device) for value in gradients}),
        "optimizer_moment_devices": optimizer_devices,
        "optimizer_step_counter_devices": optimizer_step_devices,
        "optimizer_step_counter_policy": (
            "Adam scalar step counters may remain on CPU; exp_avg/exp_avg_sq and optional "
            "max_exp_avg_sq must reside on the selected compute device."
        ),
        "expected_device": str(expected),
    }


def _fallback_warnings(caught: Sequence[warnings.WarningMessage]) -> list[str]:
    messages = _warning_messages(caught)
    return [
        message
        for message in messages
        if "cpu" in message.lower()
        and re.search(r"fallback|fall(?:ing)? back", message, re.IGNORECASE) is not None
    ]


def _warning_messages(caught: Sequence[warnings.WarningMessage]) -> list[str]:
    return list(dict.fromkeys(str(item.message) for item in caught))


def _profiler_evidence(events: Sequence[Any]) -> dict[str, Any]:
    accelerator_events: list[dict[str, Any]] = []
    for event in events:
        device_type = str(getattr(event, "device_type", "")).lower()
        if "cuda" not in device_type and "hip" not in device_type:
            continue
        accelerator_events.append(
            {
                "name": str(getattr(event, "name", "unknown")),
                "device_type": str(getattr(event, "device_type", "unknown")),
                "device_index": getattr(event, "device_index", None),
                "self_device_time_us": float(getattr(event, "self_device_time_total", 0.0) or 0.0),
            }
        )
    total_time = sum(item["self_device_time_us"] for item in accelerator_events)
    return {
        "ok": bool(accelerator_events) and total_time > 0.0,
        "accelerator_event_count": len(accelerator_events),
        "accelerator_self_time_us": total_time,
        "accelerator_events": accelerator_events[:100],
        "events_truncated": len(accelerator_events) > 100,
    }


def _profiler_diagnostic(
    evidence: Mapping[str, Any],
    *,
    error: str | None,
    warning_messages: Sequence[str],
) -> dict[str, Any]:
    available = evidence.get("ok") is True
    unavailable_reason = None
    if not available:
        unavailable_reason = error or (
            "PyTorch profiler returned no nonzero accelerator events under ROCDXG WSL"
        )
    return {
        **evidence,
        "required_for_acceptance": False,
        "accepted_as_device_execution_proof": False,
        "status": (
            "accelerator_events_observed"
            if available
            else "unavailable_in_observed_rocdxg_wsl_runtime"
        ),
        "error": error,
        "unavailable_reason": unavailable_reason,
        "warnings": list(warning_messages),
        "rocdxg_wsl_limitation": (
            "Kineto/ROCTracer can return zero accelerator events or duplicate-flow warnings "
            "under the ROCDXG WSL runtime. This diagnostic is recorded but never presented "
            "as passed when no events are observed."
        ),
    }


def _event_timed_update(
    torch: Any,
    learner: SACLearner,
    batch: ReplayBatch,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """Time a real SAC update on the HIP device timeline using CUDA-compatible events."""

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.device(device):
        start.record()
        metrics = learner.update(batch)
        end.record()
        torch.cuda.synchronize(device)
    elapsed_ms = float(start.elapsed_time(end))
    return metrics, {
        "ok": math.isfinite(elapsed_ms) and elapsed_ms > 0.0,
        "elapsed_ms": elapsed_ms,
        "timing_backend": "torch.cuda.Event backed by HIP",
        "workload": "one complete project SACLearner.update",
        "device": str(device),
        "nonzero_required": True,
    }


def _gpu_memory_evidence(torch: Any, device: Any) -> dict[str, Any]:
    allocated_bytes = int(torch.cuda.memory_allocated(device))
    reserved_bytes = int(torch.cuda.memory_reserved(device))
    peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
    return {
        "ok": allocated_bytes > 0 and peak_allocated_bytes >= allocated_bytes,
        "allocated_bytes": allocated_bytes,
        "reserved_bytes": reserved_bytes,
        "peak_allocated_bytes": peak_allocated_bytes,
        "nonzero_allocation_required": True,
    }


def _tensor_parity(torch: Any, cpu_value: Any, rocm_value: Any) -> dict[str, Any]:
    cpu = cpu_value.detach().to(device="cpu", dtype=torch.float32)
    rocm = rocm_value.detach().to(device="cpu", dtype=torch.float32)
    shape_equal = tuple(cpu.shape) == tuple(rocm.shape)
    if not shape_equal or cpu.numel() == 0:
        return {
            "ok": False,
            "shape_equal": shape_equal,
            "cpu_shape": list(cpu.shape),
            "rocm_shape": list(rocm.shape),
            "finite": False,
            "max_abs_error": None,
            "max_rel_error": None,
        }
    finite = bool(torch.isfinite(cpu).all().item()) and bool(torch.isfinite(rocm).all().item())
    difference = (cpu - rocm).abs()
    magnitude = torch.maximum(cpu.abs(), rocm.abs()).clamp_min(PARITY_RELATIVE_FLOOR)
    max_abs_error = float(difference.max().item())
    max_rel_error = float((difference / magnitude).max().item())
    return {
        "ok": finite and max_abs_error <= PARITY_ATOL and max_rel_error <= PARITY_RTOL,
        "shape_equal": True,
        "cpu_shape": list(cpu.shape),
        "rocm_shape": list(rocm.shape),
        "finite": finite,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
    }


def _deterministic_forward_parity(
    torch: Any,
    context: BenchmarkContext,
    rocm_learner: SACLearner,
    device: Any,
) -> dict[str, Any]:
    """Compare deterministic FP32 CPU/ROCm outputs from the exact loaded checkpoint."""

    cpu_learner = _learner_for_device(context, "cpu")
    cpu_observations = torch.as_tensor(context.batch.observations, dtype=torch.float32)
    cpu_actions = torch.as_tensor(context.batch.actions, dtype=torch.float32)
    rocm_observations = cpu_observations.to(device)
    rocm_actions = cpu_actions.to(device)
    with torch.inference_mode():
        cpu_mean, cpu_log_std = cpu_learner.actor.distribution_parameters(cpu_observations)
        rocm_mean, rocm_log_std = rocm_learner.actor.distribution_parameters(rocm_observations)
        cpu_deterministic_action = (
            torch.tanh(cpu_mean) * cpu_learner.actor.action_scale + cpu_learner.actor.action_bias
        )
        rocm_deterministic_action = (
            torch.tanh(rocm_mean) * rocm_learner.actor.action_scale + rocm_learner.actor.action_bias
        )
        cpu_q1, cpu_q2 = cpu_learner.critic(cpu_observations, cpu_actions)
        rocm_q1, rocm_q2 = rocm_learner.critic(rocm_observations, rocm_actions)
    comparisons = {
        "actor_mean": _tensor_parity(torch, cpu_mean, rocm_mean),
        "actor_log_std": _tensor_parity(torch, cpu_log_std, rocm_log_std),
        "deterministic_scaled_action": _tensor_parity(
            torch, cpu_deterministic_action, rocm_deterministic_action
        ),
        "critic_q1": _tensor_parity(torch, cpu_q1, rocm_q1),
        "critic_q2": _tensor_parity(torch, cpu_q2, rocm_q2),
    }
    return {
        "ok": all(item["ok"] for item in comparisons.values()),
        "precision": "float32",
        "checkpoint_clone_source": str(context.checkpoint_path),
        "fixed_batch_sha256": context.batch_sha256,
        "fixed_batch_size": context.config.replay.batch_size,
        "tolerances": {
            "max_abs_error": PARITY_ATOL,
            "max_rel_error": PARITY_RTOL,
            "relative_denominator_floor": PARITY_RELATIVE_FLOOR,
        },
        "comparisons": comparisons,
        "finite_required": True,
        "stochastic_actions_compared": False,
        "stochastic_update_metrics_compared": False,
        "note": (
            "Only deterministic forward outputs are compared. CPU and ROCm stochastic "
            "updates use different device RNG streams and are intentionally not compared."
        ),
    }


def _parameter_snapshot(learner: SACLearner) -> list[Any]:
    return [
        value.detach().cpu().clone()
        for module in (learner.actor, learner.critic)
        for value in module.parameters()
    ] + [learner.log_alpha.detach().cpu().clone()]


def _parameter_change(before: Sequence[Any], after: Sequence[Any]) -> dict[str, Any]:
    deltas = [(new - old).abs() for old, new in zip(before, after, strict=True)]
    l1 = sum(float(value.sum().item()) for value in deltas)
    maximum = max(float(value.max().item()) for value in deltas)
    return {"changed": l1 > 0.0, "l1": l1, "max_abs": maximum}


def _torch_distribution_versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in ("torch", "torchvision", "torchaudio", "triton", "numpy"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _select_rocm_device(torch: Any) -> tuple[int, list[dict[str, Any]]]:
    devices: list[dict[str, Any]] = []
    for index in range(int(torch.cuda.device_count())):
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "index": index,
                "name": str(torch.cuda.get_device_name(index)),
                "total_memory_bytes": int(properties.total_memory),
                "gcn_arch_name": str(getattr(properties, "gcnArchName", "")),
            }
        )
    matches = [
        item
        for item in devices
        if "7900 XTX" in item["name"] and item["gcn_arch_name"].partition(":")[0] == "gfx1100"
    ]
    if not matches:
        raise RocmAcceptanceError(
            f"PyTorch did not expose Radeon RX 7900 XTX as native gfx1100: {devices}"
        )
    return int(matches[0]["index"]), devices


def run_rocm_sac_acceptance(context: BenchmarkContext) -> dict[str, Any]:
    """Run project-SAC forward/backward/Adam and profiler evidence on ROCm."""

    try:
        import torch
    except ImportError as exc:
        return {"ok": False, "error": _error_text(exc)}

    versions = _torch_distribution_versions()
    torch_version = str(getattr(torch, "__version__", ""))
    torch_distribution_version = versions.get("torch")
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    cuda_build = getattr(getattr(torch, "version", None), "cuda", None)
    numpy_version = str(np.__version__)
    version_checks = {
        "torch_runtime_2_9_1_rocm_7_2_1": _version_has_prefix(torch_version, EXPECTED_TORCH_PREFIX),
        "torch_distribution_2_9_1_rocm_7_2_1": isinstance(torch_distribution_version, str)
        and _version_has_prefix(torch_distribution_version, EXPECTED_TORCH_PREFIX),
        "hip_7_2_runtime": isinstance(hip_version, str)
        and _version_has_prefix(hip_version, EXPECTED_HIP_PREFIX),
        "not_nvidia_cuda_build": cuda_build is None,
        "numpy_project_constraint": _numpy_version_supported(numpy_version),
        "torch_cuda_api_available": bool(torch.cuda.is_available()),
    }
    result: dict[str, Any] = {
        "ok": False,
        "versions": {
            "torch_runtime_version": torch_version,
            "torch_distribution_version": torch_distribution_version,
            "torch_version_views": {
                "exactly_equal": torch_version == torch_distribution_version,
                "both_match_required_release": (
                    _version_has_prefix(torch_version, EXPECTED_TORCH_PREFIX)
                    and isinstance(torch_distribution_version, str)
                    and _version_has_prefix(torch_distribution_version, EXPECTED_TORCH_PREFIX)
                ),
                "note": (
                    "The wheel distribution can retain a local .lw build suffix that "
                    "torch.__version__ normalizes away; both views are reported explicitly."
                ),
            },
            "torch_hip_runtime": hip_version,
            "torch_cuda_build": cuda_build,
            "numpy": numpy_version,
            "distributions": versions,
        },
        "version_checks": version_checks,
    }
    if not all(version_checks.values()):
        result["error"] = "PyTorch/ROCm version or availability gate failed"
        return result

    try:
        device_index, devices = _select_rocm_device(torch)
        device = torch.device(f"cuda:{device_index}")
        result["devices"] = devices
        result["selected_device"] = str(device)
        get_arch_list = getattr(torch.cuda, "get_arch_list", None)
        result["compiled_architectures"] = (
            [str(value) for value in get_arch_list()] if callable(get_arch_list) else None
        )
        torch.cuda.reset_peak_memory_stats(device)
        learner = _learner_for_device(context, str(device))
        deterministic_parity = _deterministic_forward_parity(torch, context, learner, device)

        allocation_probe = torch.arange(16, dtype=torch.float32, device=device)
        allocation_result = allocation_probe.square().sum()
        tensor_residency = {
            "ok": _same_device(torch, allocation_probe, device)
            and _same_device(torch, allocation_result, device)
            and bool(torch.isfinite(allocation_result).item()),
            "input_device": str(allocation_probe.device),
            "result_device": str(allocation_result.device),
            "result": float(allocation_result.detach().cpu().item()),
        }

        observations = torch.as_tensor(
            context.batch.observations, dtype=torch.float32, device=device
        )
        recorded_actions = torch.as_tensor(
            context.batch.actions, dtype=torch.float32, device=device
        )
        with torch.no_grad():
            sampled_actions, log_prob = learner.actor.sample(observations)
            q1, q2 = learner.critic(observations, recorded_actions)
        forward_tensors = {
            "observations": observations,
            "recorded_actions": recorded_actions,
            "sampled_actions": sampled_actions,
            "log_prob": log_prob,
            "q1": q1,
            "q2": q2,
        }
        forward_placement = {
            name: _same_device(torch, value, device) for name, value in forward_tensors.items()
        }
        finite_forward = all(
            bool(torch.isfinite(value).all().item()) for value in forward_tensors.values()
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Warm up lazy kernels and materialize all Adam moment buffers before timing.
            learner.update(context.batch)
            torch.cuda.synchronize(device)
            before = _parameter_snapshot(learner)
            metrics, device_event_timing = _event_timed_update(
                torch, learner, context.batch, device
            )
            after = _parameter_snapshot(learner)

            # Kineto/ROCTracer is diagnostic-only under ROCDXG WSL. It currently exposes no
            # accelerator events on this stack, so the fail-closed device proof above uses HIP
            # events plus allocation and complete residency checks instead.
            profiler_error: str | None = None
            profiler: Any | None = None
            try:
                activities = [torch.profiler.ProfilerActivity.CPU]
                activities.append(torch.profiler.ProfilerActivity.CUDA)
                with torch.profiler.profile(activities=activities) as profiler:
                    learner.update(context.batch)
                    torch.cuda.synchronize(device)
            except Exception as exc:
                profiler_error = _error_text(exc)

        raw_profiler_evidence = (
            _profiler_evidence(profiler.events())
            if profiler is not None and profiler_error is None
            else {
                "ok": False,
                "error": profiler_error or "PyTorch profiler did not return an event stream",
                "accelerator_event_count": 0,
                "accelerator_events": [],
            }
        )
        warning_messages = _warning_messages(caught)
        profiler_evidence = _profiler_diagnostic(
            raw_profiler_evidence,
            error=profiler_error,
            warning_messages=warning_messages,
        )
        placement = _learner_placement(torch, learner, device)
        backward_residency = {
            "ok": bool(placement["checks"]["gradients"]),
            "gradient_devices": placement["gradient_devices"],
        }
        adam_residency = {
            "ok": all(
                bool(placement["checks"][name])
                for name in (
                    "actor_adam_moments",
                    "critic_adam_moments",
                    "alpha_adam_moments",
                )
            ),
            "moment_devices": placement["optimizer_moment_devices"],
            "note": "Adam step counters are excluded; all floating moment tensors are checked.",
        }
        parameter_change = _parameter_change(before, after)
        fallback_warnings = _fallback_warnings(caught)
        metrics_payload = asdict(metrics)
        finite_metrics = all(math.isfinite(float(value)) for value in metrics_payload.values())
        memory = _gpu_memory_evidence(torch, device)
        result.update(
            tensor_residency=tensor_residency,
            deterministic_cpu_rocm_parity=deterministic_parity,
            forward={
                "ok": all(forward_placement.values()) and finite_forward,
                "placement": forward_placement,
                "finite": finite_forward,
                "devices": {name: str(value.device) for name, value in forward_tensors.items()},
            },
            update={
                "ok": placement["ok"]
                and parameter_change["changed"]
                and finite_metrics
                and not fallback_warnings,
                "placement": placement,
                "parameter_change": parameter_change,
                "metrics": metrics_payload,
                "finite_metrics": finite_metrics,
                "cpu_fallback_warnings": fallback_warnings,
                "all_warnings": warning_messages,
            },
            backward_residency=backward_residency,
            adam_residency=adam_residency,
            device_event_timing=device_event_timing,
            profiler=profiler_evidence,
            memory=memory,
        )
        result["ok"] = bool(
            tensor_residency["ok"]
            and deterministic_parity["ok"]
            and result["forward"]["ok"]
            and result["update"]["ok"]
            and backward_residency["ok"]
            and adam_residency["ok"]
            and device_event_timing["ok"]
            and memory["ok"]
        )
    except Exception as exc:
        result["error"] = _error_text(exc)
    return result


def _synchronize(torch: Any, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))


def _benchmark_backend(
    context: BenchmarkContext,
    *,
    device: str,
    warmup_updates: int,
    timed_updates: int,
) -> dict[str, Any]:
    import torch

    learner = _learner_for_device(context, device)
    started_updates = learner.updates
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(warmup_updates):
            learner.update(context.batch)
        _synchronize(torch, device)
        started = time.perf_counter_ns()
        last_metrics = None
        for _ in range(timed_updates):
            last_metrics = learner.update(context.batch)
        _synchronize(torch, device)
        elapsed_s = (time.perf_counter_ns() - started) / 1_000_000_000.0
    if last_metrics is None:
        raise RocmAcceptanceError("timed_updates must be positive")
    expected = torch.device(device)
    placement = _learner_placement(torch, learner, expected)
    fallback = _fallback_warnings(caught)
    metrics = asdict(last_metrics)
    updates_advanced = learner.updates - started_updates
    ok = (
        elapsed_s > 0.0
        and updates_advanced == warmup_updates + timed_updates
        and placement["ok"]
        and not fallback
        and all(math.isfinite(float(value)) for value in metrics.values())
    )
    return {
        "ok": ok,
        "device": device,
        "warmup_updates": warmup_updates,
        "timed_updates": timed_updates,
        "batch_size": context.config.replay.batch_size,
        "elapsed_s": elapsed_s,
        "updates_per_second": timed_updates / elapsed_s,
        "transitions_per_second": (timed_updates * context.config.replay.batch_size / elapsed_s),
        "updates_advanced": updates_advanced,
        "placement": placement,
        "last_metrics": metrics,
        "cpu_fallback_warnings": fallback,
        "includes_numpy_to_device_transfer": True,
        "includes_metric_scalar_device_to_cpu_readback": True,
        "uses_project_sac_update": True,
        "checkpoint_clone_only": True,
    }


def _throughput_summary(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(item["updates_per_second"]) for item in results if item.get("ok")]
    if len(values) != len(results) or not values:
        return {"ok": False, "successful_trials": len(values), "trials": len(results)}
    return {
        "ok": True,
        "trials": len(values),
        "mean_updates_per_second": fmean(values),
        "median_updates_per_second": median(values),
        "min_updates_per_second": min(values),
        "max_updates_per_second": max(values),
        "stdev_updates_per_second": stdev(values) if len(values) > 1 else 0.0,
    }


def benchmark_cpu_vs_rocm_sac(
    context: BenchmarkContext,
    *,
    device_index: int,
    trials: int = 3,
    warmup_updates: int = 10,
    timed_updates: int = 100,
) -> dict[str, Any]:
    """Benchmark fresh checkpoint clones while alternating CPU/GPU trial order."""

    if trials <= 0 or warmup_updates < 0 or timed_updates <= 0:
        raise ValueError("trials/timed_updates must be positive and warmup_updates non-negative")
    try:
        import torch
    except ImportError as exc:
        return {"ok": False, "error": _error_text(exc)}

    gpu_device = f"cuda:{device_index}"
    trial_results: list[dict[str, Any]] = []
    try:
        for index in range(trials):
            order = ("cpu", gpu_device) if index % 2 == 0 else (gpu_device, "cpu")
            measurements: dict[str, Any] = {}
            for device in order:
                label = "rocm" if device.startswith("cuda") else "cpu"
                measurements[label] = _benchmark_backend(
                    context,
                    device=device,
                    warmup_updates=warmup_updates,
                    timed_updates=timed_updates,
                )
            trial_results.append(
                {"trial": index + 1, "execution_order": list(order), **measurements}
            )
        cpu_results = [item["cpu"] for item in trial_results]
        rocm_results = [item["rocm"] for item in trial_results]
        cpu_summary = _throughput_summary(cpu_results)
        rocm_summary = _throughput_summary(rocm_results)
        paired_speedups = [
            float(item["rocm"]["updates_per_second"]) / float(item["cpu"]["updates_per_second"])
            for item in trial_results
            if item["cpu"]["ok"] and item["rocm"]["ok"]
        ]
        ok = cpu_summary.get("ok") is True and rocm_summary.get("ok") is True
        return {
            "ok": ok,
            "configuration": {
                "trials": trials,
                "warmup_updates_per_backend": warmup_updates,
                "timed_updates_per_backend": timed_updates,
                "batch_size": context.config.replay.batch_size,
                "observation_dim": context.observation_dim,
                "action_dim": context.action_dim,
                "hidden_sizes": list(context.config.algorithm.hidden_sizes),
                "torch_cpu_threads": int(torch.get_num_threads()),
                "torch_interop_threads": int(torch.get_num_interop_threads()),
                "order_bias_control": "alternating CPU/ROCm order",
            },
            "trials": trial_results,
            "cpu": cpu_summary,
            "rocm": rocm_summary,
            "paired_rocm_over_cpu_speedup": {
                "values": paired_speedups,
                "median": median(paired_speedups) if paired_speedups else None,
                "mean": fmean(paired_speedups) if paired_speedups else None,
            },
        }
    except Exception as exc:
        return {"ok": False, "error": _error_text(exc), "trials": trial_results}


def run_rocm_trace_workload(
    context: BenchmarkContext,
    *,
    device_index: int,
    warmup_updates: int = 5,
    timed_updates: int = 20,
) -> dict[str, Any]:
    """Run a strict GPU-only SAC workload intended to be wrapped by ``rocprofv3``."""

    try:
        import torch
    except ImportError as exc:
        return {"ok": False, "error": _error_text(exc)}
    distribution_versions = _torch_distribution_versions()
    torch_version = str(getattr(torch, "__version__", ""))
    torch_distribution_version = distribution_versions.get("torch")
    hip_version = getattr(getattr(torch, "version", None), "hip", None)
    cuda_build = getattr(getattr(torch, "version", None), "cuda", None)
    version_checks = {
        "torch_runtime_2_9_1_rocm_7_2_1": _version_has_prefix(torch_version, EXPECTED_TORCH_PREFIX),
        "torch_distribution_2_9_1_rocm_7_2_1": isinstance(torch_distribution_version, str)
        and _version_has_prefix(torch_distribution_version, EXPECTED_TORCH_PREFIX),
        "hip_7_2_runtime": isinstance(hip_version, str)
        and _version_has_prefix(hip_version, EXPECTED_HIP_PREFIX),
        "not_nvidia_cuda_build": cuda_build is None,
        "torch_cuda_api_available": bool(torch.cuda.is_available()),
    }
    if not all(version_checks.values()):
        return {
            "ok": False,
            "error": "PyTorch/ROCm version or availability gate failed",
            "version_checks": version_checks,
        }
    try:
        selected_index, devices = _select_rocm_device(torch)
        if device_index != selected_index:
            raise RocmAcceptanceError(
                f"requested device cuda:{device_index}, accepted gfx1100 device is "
                f"cuda:{selected_index}"
            )
        workload = _benchmark_backend(
            context,
            device=f"cuda:{device_index}",
            warmup_updates=warmup_updates,
            timed_updates=timed_updates,
        )
    except Exception as exc:
        return {"ok": False, "error": _error_text(exc), "version_checks": version_checks}
    checkpoint_after = _file_fact(context.checkpoint_path)
    checkpoint_unchanged = (
        context.checkpoint_before.get("sha256") == checkpoint_after.get("sha256")
        and context.checkpoint_before.get("size_bytes") == checkpoint_after.get("size_bytes")
        and context.checkpoint_before.get("mtime_ns") == checkpoint_after.get("mtime_ns")
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": bool(workload.get("ok")) and checkpoint_unchanged,
        "purpose": "rocprofv3 kernel-trace workload",
        "versions": {
            "torch_runtime_version": torch_version,
            "torch_distribution_version": torch_distribution_version,
            "torch_hip_runtime": hip_version,
            "torch_cuda_build": cuda_build,
        },
        "version_checks": version_checks,
        "devices": devices,
        "selected_device": f"cuda:{device_index}",
        "project_benchmark_input": _context_summary(context),
        "workload": workload,
        "authoritative_checkpoint": {
            "before": context.checkpoint_before,
            "after": checkpoint_after,
            "unchanged": checkpoint_unchanged,
            "write_performed": False,
        },
        "scope": {
            "offline_only": True,
            "trackmania_contacted": False,
            "controller_output_performed": False,
            "network_access_performed": False,
            "authoritative_checkpoint_write_performed": False,
            "async_ipc_used": False,
        },
    }


def rocprofv3_trace_recipe(
    *,
    project_root: str | Path,
    config_path: str | Path,
    checkpoint_path: str | Path,
    device_index: int,
    system_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a shell-independent argv recipe whose outputs remain under ``dist/gpu``."""

    root = Path(project_root).expanduser().resolve()
    trace_directory = (root / "dist" / "gpu" / "rocprofv3").resolve()
    workload_report = (root / "dist" / "gpu" / "rocprofv3-workload.json").resolve()
    command = [
        "rocprofv3",
        "--kernel-trace",
        "--output-format",
        "csv",
        "--output-directory",
        str(trace_directory),
        "--",
        sys.executable,
        str((root / "tools" / "accept_wsl_rocm.py").resolve()),
        "--trace-workload-only",
        "--device-index",
        str(device_index),
        "--config",
        str(_resolve_project_path(root, config_path)),
        "--checkpoint",
        str(_resolve_project_path(root, checkpoint_path)),
        "--output",
        str(workload_report),
        "--warmup-updates",
        "5",
        "--timed-updates",
        "20",
    ]
    observed_nodes: Mapping[str, Any] = {}
    observed_kfd: Mapping[str, Any] = {}
    if system_facts is not None:
        device_nodes = system_facts.get("device_nodes", {})
        if isinstance(device_nodes, Mapping):
            raw_nodes = device_nodes.get("kfd_topology_nodes", {})
            raw_kfd = device_nodes.get("kfd", {})
            if isinstance(raw_nodes, Mapping):
                observed_nodes = raw_nodes
            if isinstance(raw_kfd, Mapping):
                observed_kfd = raw_kfd
    missing_kfd_topology = observed_nodes.get("exists") is not True
    return {
        "required_for_primary_acceptance": False,
        "executed_by_primary_harness": False,
        "passed": False,
        "support_assessment": (
            "unsupported_missing_kfd_topology"
            if missing_kfd_topology
            else "not_executed_diagnostic_only"
        ),
        "reason": (
            "rocprofiler-sdk requires Linux KFD topology under /sys/class/kfd. ROCDXG WSL "
            "exposes HSA agents through /dev/dxg without that topology, so rocprofv3 can "
            "abort with zero rocprofiler agents even though HSA sees the GPU. Primary "
            "acceptance therefore uses nonzero HIP event time, allocation, and full residency."
        ),
        "observed_kfd_device": dict(observed_kfd),
        "observed_kfd_topology_nodes": dict(observed_nodes),
        "command_argv": command,
        "command_recommended": not missing_kfd_topology,
        "command_purpose_when_unsupported": "reproduce the profiler limitation only",
        "trace_directory": str(trace_directory),
        "workload_report": str(workload_report),
        "expected_trace": (
            None
            if missing_kfd_topology
            else "non-empty rocprofv3 kernel-trace CSV files in trace_directory"
        ),
        "amd_smi_required": False,
    }


def _context_summary(context: BenchmarkContext) -> dict[str, Any]:
    learner_config = context.learner_state.get("config", {})
    replay = context.checkpoint_payload.get("replay", {})
    return {
        "config": {
            "path": str(context.config_path),
            "sha256": context.config_sha256,
        },
        "centerline": {
            "path": str(context.centerline_path),
            "sha256": context.centerline_sha256,
        },
        "dimensions": {
            "observation": context.observation_dim,
            "action": context.action_dim,
            "hidden_sizes": list(context.config.algorithm.hidden_sizes),
            "batch_size": context.config.replay.batch_size,
        },
        "checkpoint_counters": context.checkpoint_payload.get("counters"),
        "checkpoint_training_source": context.checkpoint_payload.get("training_source"),
        "checkpoint_effective_device": context.checkpoint_payload.get("effective_device"),
        "checkpoint_learner_updates": context.learner_state.get("updates"),
        "checkpoint_learner_config": learner_config,
        "checkpoint_replay_size": replay.get("size") if isinstance(replay, Mapping) else None,
        "benchmark_batch": {
            "indices": list(context.batch_indices),
            "sha256": context.batch_sha256,
            "selection": "evenly spaced physical replay rows",
        },
    }


def run_wsl_rocm_harness(
    *,
    project_root: str | Path,
    config_path: str | Path,
    checkpoint_path: str | Path,
    trials: int = 3,
    warmup_updates: int = 10,
    timed_updates: int = 100,
    fact_collector: Callable[[], dict[str, Any]] = collect_wsl_rocm_facts,
) -> dict[str, Any]:
    """Run all offline probes and return a JSON-safe report, including failures."""

    root = Path(project_root).expanduser().resolve()
    resolved_checkpoint = _resolve_project_path(root, checkpoint_path)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "ok": False,
        "scope": {
            "offline_only": True,
            "trackmania_contacted": False,
            "controller_output_performed": False,
            "network_access_performed": False,
            "authoritative_checkpoint_write_performed": False,
            "async_ipc_used": False,
        },
        "requested": {
            "project_root": str(root),
            "config_path": str(config_path),
            "checkpoint_path": str(resolved_checkpoint),
            "trials": trials,
            "warmup_updates": warmup_updates,
            "timed_updates": timed_updates,
        },
    }
    context: BenchmarkContext | None = None
    system_facts: dict[str, Any] = {}
    errors: list[str] = []
    checkpoint_before = _file_fact(resolved_checkpoint)
    report["authoritative_checkpoint"] = {"before": checkpoint_before}
    try:
        context = load_benchmark_context(config_path, resolved_checkpoint, project_root=root)
        report["project_benchmark_input"] = _context_summary(context)
    except Exception as exc:
        errors.append(f"benchmark input: {_error_text(exc)}")

    try:
        system_facts = fact_collector()
        system_evaluation = evaluate_wsl_rocm_facts(system_facts)
        report["system"] = {"facts": system_facts, "evaluation": system_evaluation}
    except Exception as exc:
        system_evaluation = {"ok": False, "checks": [], "error": _error_text(exc)}
        report["system"] = {"evaluation": system_evaluation}
        errors.append(f"system probes: {_error_text(exc)}")

    rocm_acceptance: dict[str, Any] = {"ok": False, "error": "input validation failed"}
    benchmark: dict[str, Any] = {"ok": False, "error": "input validation failed"}
    device_index: int | None = None
    if context is not None:
        rocm_acceptance = run_rocm_sac_acceptance(context)
        if not rocm_acceptance.get("ok"):
            errors.append(f"ROCm SAC acceptance: {rocm_acceptance.get('error', 'failed checks')}")
        selected = rocm_acceptance.get("selected_device")
        if isinstance(selected, str) and selected.startswith("cuda:"):
            try:
                device_index = int(selected.partition(":")[2])
            except ValueError:
                device_index = None
        if device_index is not None:
            benchmark = benchmark_cpu_vs_rocm_sac(
                context,
                device_index=device_index,
                trials=trials,
                warmup_updates=warmup_updates,
                timed_updates=timed_updates,
            )
            if not benchmark.get("ok"):
                errors.append(f"CPU-vs-ROCm benchmark: {benchmark.get('error', 'failed trial')}")
        else:
            errors.append("CPU-vs-ROCm benchmark: no accepted ROCm device index")
    report["rocm_sac_acceptance"] = rocm_acceptance
    report["cpu_vs_rocm_sac"] = benchmark
    report["rocprofv3_kernel_trace"] = rocprofv3_trace_recipe(
        project_root=root,
        config_path=config_path,
        checkpoint_path=resolved_checkpoint,
        device_index=device_index if device_index is not None else 0,
        system_facts=system_facts,
    )

    checkpoint_after = _file_fact(resolved_checkpoint)
    immutable = (
        checkpoint_before.get("exists") is True
        and checkpoint_before.get("sha256") == checkpoint_after.get("sha256")
        and checkpoint_before.get("size_bytes") == checkpoint_after.get("size_bytes")
        and checkpoint_before.get("mtime_ns") == checkpoint_after.get("mtime_ns")
    )
    report["authoritative_checkpoint"].update(
        after=checkpoint_after,
        unchanged=immutable,
        write_performed=False,
    )
    if not immutable:
        errors.append("authoritative checkpoint content/size/mtime changed during benchmark")
    report["errors"] = errors
    report["ok"] = bool(
        context is not None
        and system_evaluation.get("ok")
        and rocm_acceptance.get("ok")
        and benchmark.get("ok")
        and immutable
        and not errors
    )
    return report


def write_wsl_rocm_report(
    report: Mapping[str, Any],
    output_path: str | Path,
    *,
    project_root: str | Path,
) -> Path:
    """Atomically write JSON, accepting destinations only below ``dist/gpu``."""

    root = Path(project_root).expanduser().resolve()
    allowed_root = (root / "dist" / "gpu").resolve()
    output = _resolve_project_path(root, output_path)
    try:
        output.relative_to(allowed_root)
    except ValueError as exc:
        raise RocmAcceptanceError(f"report destination must be below {allowed_root}") from exc
    if output == allowed_root or output.suffix.lower() != ".json":
        raise RocmAcceptanceError("report destination must be a JSON file below dist/gpu")
    atomic_json(output, dict(report))
    return output
