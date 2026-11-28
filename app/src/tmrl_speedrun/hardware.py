"""Hardware discovery and a small, truthful PyTorch workload benchmark.

The module deliberately has no hard dependency on PyTorch or psutil.  Hardware discovery is
useful before the training extras are installed, and a broken accelerator installation should
be reported as data rather than making the diagnostics command itself impossible to import.

ROCm devices use PyTorch's ``cuda`` API and device strings.  DirectML devices use the
``privateuseone`` backend exposed by ``torch-directml``.  The benchmark checks the actual device
of inputs, outputs, parameters, gradients, and non-scalar Adam state; merely accepting a device
string is not considered a successful accelerator test.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import statistics
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class HardwareDiagnosticError(RuntimeError):
    """Raised when a requested compute backend cannot be initialized or verified."""


def _error_text(exc: BaseException) -> str:
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _optional_import(name: str) -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module(name), None
    except Exception as exc:  # optional native extensions can fail with OSError, not ImportError
        return None, _error_text(exc)


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _cpu_model() -> str:
    """Return the most useful CPU model string available without a subprocess."""

    processor = platform.processor().strip()
    if sys.platform == "win32":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                model, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if str(model).strip():
                return str(model).strip()
        except (ImportError, OSError):
            pass
        return os.environ.get("PROCESSOR_IDENTIFIER", processor).strip() or "unknown"

    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    value = line.partition(":")[2].strip()
                    if value:
                        return value
        except OSError:
            pass
    return processor or platform.machine() or "unknown"


def _stdlib_memory_info() -> dict[str, Any]:
    """Best-effort physical memory information when psutil is unavailable."""

    if sys.platform == "win32":
        # MEMORYSTATUSEX from sysinfoapi.h.  Keep this local so importing on Unix is harmless.
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.length = ctypes.sizeof(MemoryStatusEx)
        try:
            succeeded = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        except (AttributeError, OSError):
            succeeded = 0
        if succeeded:
            total = int(status.total_physical)
            available = int(status.available_physical)
            return {
                "total_bytes": total,
                "available_bytes": available,
                "used_bytes": total - available,
                "percent_used": float(status.memory_load),
                "source": "windows_global_memory_status",
            }

    sysconf = getattr(os, "sysconf", None)
    try:
        if not callable(sysconf):
            raise AttributeError("os.sysconf is unavailable")
        page_size = int(sysconf("SC_PAGE_SIZE"))
        total_pages = int(sysconf("SC_PHYS_PAGES"))
        available_pages = int(sysconf("SC_AVPHYS_PAGES"))
    except (AttributeError, OSError, TypeError, ValueError):
        return {
            "total_bytes": None,
            "available_bytes": None,
            "used_bytes": None,
            "percent_used": None,
            "source": "unavailable",
        }
    total = page_size * total_pages
    available = page_size * available_pages
    return {
        "total_bytes": total,
        "available_bytes": available,
        "used_bytes": total - available,
        "percent_used": 100.0 * (total - available) / total if total else None,
        "source": "sysconf",
    }


def _memory_info(psutil: Any | None) -> dict[str, Any]:
    if psutil is None:
        return _stdlib_memory_info()
    try:
        memory = psutil.virtual_memory()
        result = {
            "total_bytes": int(memory.total),
            "available_bytes": int(memory.available),
            "used_bytes": int(memory.used),
            "percent_used": float(memory.percent),
            "source": "psutil",
        }
        try:
            result["process_rss_bytes"] = int(psutil.Process().memory_info().rss)
        except Exception:
            result["process_rss_bytes"] = None
        return result
    except Exception:
        return _stdlib_memory_info()


def _safe_call(function: Callable[[], Any], default: Any = None) -> Any:
    try:
        return function()
    except Exception:
        return default


def _safe_indexed_call(
    function: Callable[[int], Any], index: int, default: Any = None
) -> Any:
    try:
        return function(index)
    except Exception:
        return default


def _backend_available(namespace: Any, function_name: str = "is_available") -> bool:
    function = getattr(namespace, function_name, None)
    return bool(_safe_call(function, False)) if callable(function) else False


def _directml_info(torch_available: bool) -> tuple[dict[str, Any], Any | None]:
    package_version = _package_version("torch-directml")
    result: dict[str, Any] = {
        "installed": package_version is not None,
        "version": package_version,
        "available": False,
        "device_count": 0,
        "devices": [],
    }
    if package_version is None or not torch_available:
        return result, None

    directml, error = _optional_import("torch_directml")
    if directml is None:
        result["import_error"] = error
        return result, None

    count_function = getattr(directml, "device_count", None)
    count = int(_safe_call(count_function, 0)) if callable(count_function) else 0
    # Older torch-directml builds omit device_count but still expose a working default device.
    if count <= 0 and callable(getattr(directml, "device", None)):
        count = 1
    devices: list[dict[str, Any]] = []
    name_function = getattr(directml, "device_name", None)
    for index in range(count):
        name = _safe_indexed_call(name_function, index) if callable(name_function) else None
        devices.append(
            {"index": index, "name": str(name).rstrip("\x00") if name is not None else None}
        )
    result.update(available=count > 0, device_count=count, devices=devices)
    return result, directml


def _torch_backend_info(torch: Any | None, import_error: str | None) -> dict[str, Any]:
    if torch is None:
        directml, _ = _directml_info(torch_available=False)
        return {
            "installed": _package_version("torch") is not None,
            "import_error": import_error,
            "directml": directml,
        }

    version_namespace = getattr(torch, "version", None)
    cuda_namespace = getattr(torch, "cuda", None)
    cuda_available = _backend_available(cuda_namespace) if cuda_namespace is not None else False
    cuda_count = 0
    cuda_devices: list[dict[str, Any]] = []
    if cuda_namespace is not None and cuda_available:
        cuda_count = int(_safe_call(cuda_namespace.device_count, 0))
        properties_function = getattr(cuda_namespace, "get_device_properties", None)
        name_function = getattr(cuda_namespace, "get_device_name", None)
        for index in range(cuda_count):
            properties = (
                _safe_indexed_call(properties_function, index)
                if callable(properties_function)
                else None
            )
            name = (
                _safe_indexed_call(name_function, index, "unknown")
                if callable(name_function)
                else "unknown"
            )
            cuda_devices.append(
                {
                    "index": index,
                    "name": str(name),
                    "total_memory_bytes": (
                        int(properties.total_memory)
                        if properties is not None and hasattr(properties, "total_memory")
                        else None
                    ),
                }
            )

    mps_namespace = getattr(getattr(torch, "backends", None), "mps", None)
    xpu_namespace = getattr(torch, "xpu", None)
    directml, _ = _directml_info(torch_available=True)
    hip_version = getattr(version_namespace, "hip", None)
    result: dict[str, Any] = {
        "installed": True,
        "version": str(getattr(torch, "__version__", "unknown")),
        "debug_build": bool(getattr(version_namespace, "debug", False)),
        "cuda": {
            "available": cuda_available,
            "device_count": cuda_count,
            "runtime_version": getattr(version_namespace, "cuda", None),
            "devices": cuda_devices,
        },
        "rocm": {
            # ROCm intentionally uses torch.cuda device strings and APIs.
            "available": cuda_available and hip_version is not None,
            "runtime_version": hip_version,
        },
        "mps": {"available": _backend_available(mps_namespace)},
        "xpu": {"available": _backend_available(xpu_namespace)},
        "directml": directml,
    }
    result["auto_device"] = _auto_device_name(result)
    return result


def _auto_device_name(torch_info: Mapping[str, Any]) -> str:
    if bool(torch_info.get("rocm", {}).get("available")):
        return "cuda:0 (ROCm)"
    if bool(torch_info.get("cuda", {}).get("available")):
        return "cuda:0"
    if bool(torch_info.get("xpu", {}).get("available")):
        return "xpu:0"
    if bool(torch_info.get("mps", {}).get("available")):
        return "mps"
    if bool(torch_info.get("directml", {}).get("available")):
        return "dml:0"
    return "cpu"


def collect_hardware_info() -> dict[str, Any]:
    """Collect JSON-safe host and backend information.

    Import failures are included in the report.  This function is consequently safe to use from
    setup and support commands even when native packages are missing or misconfigured.
    """

    psutil, psutil_error = _optional_import("psutil")
    torch, torch_error = _optional_import("torch")
    physical_cores = (
        _safe_call(lambda: psutil.cpu_count(logical=False)) if psutil is not None else None
    )
    cpu_frequency_mhz = None
    if psutil is not None:
        frequency = _safe_call(psutil.cpu_freq)
        cpu_frequency_mhz = float(frequency.current) if frequency is not None else None

    uname = platform.uname()
    result = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "platform": {
            "system": uname.system,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
            "architecture": platform.architecture()[0],
            "hostname": socket.gethostname(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
            "prefix": sys.prefix,
        },
        "cpu": {
            "model": _cpu_model(),
            "logical_cores": os.cpu_count(),
            "physical_cores": physical_cores,
            "current_frequency_mhz": cpu_frequency_mhz,
        },
        "memory": _memory_info(psutil),
        "backends": {"torch": _torch_backend_info(torch, torch_error)},
        "optional_dependencies": {
            "psutil": {
                "installed": psutil is not None,
                "version": str(getattr(psutil, "__version__", "unknown"))
                if psutil is not None
                else None,
                "import_error": psutil_error,
            }
        },
    }
    return result


def _parse_index(device: str, prefix: str) -> int:
    if ":" not in device:
        return 0
    raw = device.partition(":")[2]
    try:
        index = int(raw)
    except ValueError as exc:
        raise HardwareDiagnosticError(f"invalid {prefix} device index: {raw!r}") from exc
    if index < 0:
        raise HardwareDiagnosticError(f"{prefix} device index must be non-negative")
    return index


def _resolve_device(torch: Any, requested: str) -> tuple[Any, str, Any | None]:
    normalized = requested.strip().lower()
    if not normalized:
        raise HardwareDiagnosticError("device must not be empty")

    directml: Any | None = None
    if normalized == "auto":
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and _backend_available(cuda):
            backend = "rocm" if getattr(getattr(torch, "version", None), "hip", None) else "cuda"
            return torch.device("cuda:0"), backend, None
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and _backend_available(xpu):
            return torch.device("xpu:0"), "xpu", None
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and _backend_available(mps):
            return torch.device("mps"), "mps", None
        directml_info, directml = _directml_info(torch_available=True)
        if directml is not None and directml_info["available"]:
            return directml.device(0), "directml", directml
        return torch.device("cpu"), "cpu", None

    if normalized == "rocm" or normalized.startswith("rocm:"):
        if getattr(getattr(torch, "version", None), "hip", None) is None:
            raise HardwareDiagnosticError("this PyTorch build has no ROCm/HIP runtime")
        if not _backend_available(getattr(torch, "cuda", None)):
            raise HardwareDiagnosticError("PyTorch reports no available ROCm device")
        index = _parse_index(normalized, "ROCm")
        return torch.device(f"cuda:{index}"), "rocm", None

    if normalized in {"dml", "directml"} or normalized.startswith(("dml:", "directml:")):
        index = _parse_index(normalized, "DirectML")
        directml_info, directml = _directml_info(torch_available=True)
        if directml is None or not directml_info["available"]:
            detail = directml_info.get("import_error", "torch-directml is not installed")
            raise HardwareDiagnosticError(f"DirectML is unavailable: {detail}")
        if index >= int(directml_info["device_count"]):
            raise HardwareDiagnosticError(
                f"DirectML device {index} does not exist; found {directml_info['device_count']}"
            )
        return directml.device(index), "directml", directml

    if normalized.startswith("cuda"):
        if not _backend_available(getattr(torch, "cuda", None)):
            raise HardwareDiagnosticError("PyTorch reports no available CUDA/ROCm device")
        backend = "rocm" if getattr(getattr(torch, "version", None), "hip", None) else "cuda"
        return torch.device(normalized), backend, None
    if normalized.startswith("xpu"):
        if not _backend_available(getattr(torch, "xpu", None)):
            raise HardwareDiagnosticError("PyTorch reports no available XPU device")
        return torch.device(normalized), "xpu", None
    if normalized == "mps":
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if not _backend_available(mps):
            raise HardwareDiagnosticError("PyTorch reports no available MPS device")
        return torch.device("mps"), "mps", None
    if normalized == "cpu":
        return torch.device("cpu"), "cpu", None
    raise HardwareDiagnosticError(
        "unsupported device; use auto, cpu, cuda[:N], rocm[:N], xpu[:N], mps, or dml[:N]"
    )


def _device_identity(device: Any) -> tuple[str, int | None]:
    device_type = getattr(device, "type", None)
    index = getattr(device, "index", None)
    if device_type is not None:
        return str(device_type).lower(), int(index) if index is not None else None
    rendered = str(device).lower()
    name, separator, raw_index = rendered.partition(":")
    if separator:
        try:
            return name, int(raw_index)
        except ValueError:
            pass
    return name, None


def _tensor_matches_device(tensor: Any, expected: Any) -> bool:
    actual_type, actual_index = _device_identity(tensor.device)
    expected_type, expected_index = _device_identity(expected)
    if actual_type != expected_type:
        return False
    # PyTorch treats an omitted accelerator index as the current/default device.
    return expected_index is None or actual_index in {None, expected_index}


def _sync_device(torch: Any, device: Any, probe: Any | None = None) -> None:
    device_type, _ = _device_identity(device)
    if device_type == "cuda":
        torch.cuda.synchronize(device)
    elif device_type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize(device)
    elif device_type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()
    elif probe is not None and device_type != "cpu":
        # DirectML exposes no public synchronize primitive.  A device-to-host copy is the
        # documented practical barrier and prevents asynchronous dispatch from flattering time.
        probe.detach().to("cpu")


def _build_actor(
    torch: Any,
    observation_dim: int,
    action_dim: int,
    hidden_sizes: Sequence[int],
) -> Any:
    layers: list[Any] = []
    input_size = observation_dim
    for hidden_size in hidden_sizes:
        layers.extend((torch.nn.Linear(input_size, hidden_size), torch.nn.ReLU()))
        input_size = hidden_size
    layers.extend((torch.nn.Linear(input_size, action_dim), torch.nn.Tanh()))
    return torch.nn.Sequential(*layers)


def _warning_strings(caught: Sequence[warnings.WarningMessage]) -> list[str]:
    # Preserve order while avoiding hundreds of identical warnings in a timed loop.
    return list(dict.fromkeys(str(item.message) for item in caught))


def _is_cpu_fallback_warning(message: str) -> bool:
    normalized = message.lower().replace("-", " ")
    return "cpu" in normalized and ("fall back" in normalized or "fallback" in normalized)


def _finite_cpu_tensor(torch: Any, tensor: Any) -> bool:
    value = tensor.detach().to("cpu")
    return bool(torch.isfinite(value).all().item())


def _validate_torch_training(
    torch: Any,
    actor: Any,
    device: Any,
    observation_dim: int,
    action_dim: int,
) -> tuple[dict[str, Any], Any]:
    actor.train()
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    caught: list[warnings.WarningMessage]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        observations = torch.randn(8, observation_dim, device=device)
        targets = torch.randn(8, action_dim, device=device).tanh()
        output = actor(observations)
        loss = torch.nn.functional.mse_loss(output, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        parameters = list(actor.parameters())
        before = [parameter.detach().to("cpu").clone() for parameter in parameters]
        optimizer.step()
        _sync_device(torch, device, parameters[0])
        after = [parameter.detach().to("cpu") for parameter in parameters]

    parameter_delta = max(
        float((new - old).abs().max().item()) for old, new in zip(before, after, strict=True)
    )
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    parameter_devices = sorted({str(parameter.device) for parameter in parameters})
    gradient_devices = sorted({str(gradient.device) for gradient in gradients})
    optimizer_state_tensors = [
        value
        for state in optimizer.state.values()
        for value in state.values()
        if hasattr(value, "device")
    ]
    # Scalar step counters commonly remain on CPU by design.  Moment buffers must not.
    non_scalar_state = [value for value in optimizer_state_tensors if value.numel() > 1]
    optimizer_state_devices = sorted({str(value.device) for value in optimizer_state_tensors})
    placement_checks = {
        "input": _tensor_matches_device(observations, device),
        "target": _tensor_matches_device(targets, device),
        "output": _tensor_matches_device(output, device),
        "loss": _tensor_matches_device(loss, device),
        "parameters": all(_tensor_matches_device(parameter, device) for parameter in parameters),
        "gradients": bool(gradients)
        and all(_tensor_matches_device(gradient, device) for gradient in gradients),
        "optimizer_moments": bool(non_scalar_state)
        and all(_tensor_matches_device(value, device) for value in non_scalar_state),
    }
    warning_messages = _warning_strings(caught)
    fallback_warnings = [
        message for message in warning_messages if _is_cpu_fallback_warning(message)
    ]
    forward_ok = output.shape == (8, action_dim) and _finite_cpu_tensor(torch, output)
    backward_ok = bool(gradients) and all(_finite_cpu_tensor(torch, item) for item in gradients)
    optimizer_ok = math.isfinite(parameter_delta) and parameter_delta > 0.0
    placement_ok = all(placement_checks.values())
    result = {
        "ok": forward_ok
        and backward_ok
        and optimizer_ok
        and placement_ok
        and not fallback_warnings,
        "forward_ok": forward_ok,
        "backward_ok": backward_ok,
        "adam_parameter_change_ok": optimizer_ok,
        "max_parameter_delta": parameter_delta,
        "placement_ok": placement_ok,
        "placement_checks": placement_checks,
        "input_device": str(observations.device),
        "output_device": str(output.device),
        "parameter_devices": parameter_devices,
        "gradient_devices": gradient_devices,
        "optimizer_state_devices": optimizer_state_devices,
        "warnings": warning_messages,
        "cpu_operator_fallback_detected": bool(fallback_warnings),
        "cpu_operator_fallback_warnings": fallback_warnings,
    }
    return result, optimizer


def _warm_up(
    operation: Callable[[], Any],
    synchronize: Callable[[Any], None],
    seconds: float,
) -> int:
    if seconds <= 0.0:
        return 0
    deadline = time.perf_counter() + seconds
    iterations = 0
    last_output = None
    while iterations == 0 or time.perf_counter() < deadline:
        last_output = operation()
        iterations += 1
    synchronize(last_output)
    return iterations


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty sequence")
    ordered = sorted(values)
    rank = max(0, math.ceil(percentile / 100.0 * len(ordered)) - 1)
    return float(ordered[min(rank, len(ordered) - 1)])


@contextlib.contextmanager
def _inference_context(torch: Any) -> Iterator[None]:
    # torch-directml 0.2.5 cannot run all ordinary modules under inference_mode and raises
    # ``Cannot set version_counter for inference tensor``.  no_grad still removes autograd work
    # and gives a portable actor-inference measurement across CPU, ROCm/CUDA, and DirectML.
    with torch.no_grad():
        yield


def _actor_latency_benchmark(
    torch: Any,
    actor: Any,
    device: Any,
    observation_dim: int,
    duration_s: float,
    warmup_s: float,
) -> dict[str, Any]:
    actor.eval()
    observation = torch.randn(1, observation_dim, device=device)

    def sync(output: Any) -> None:
        _sync_device(torch, device, output)

    with _inference_context(torch):
        warmup_iterations = _warm_up(lambda: actor(observation), sync, warmup_s)
        latencies_ms: list[float] = []
        started = time.perf_counter()
        while not latencies_ms or time.perf_counter() - started < duration_s:
            iteration_start = time.perf_counter_ns()
            output = actor(observation)
            sync(output)
            latencies_ms.append((time.perf_counter_ns() - iteration_start) / 1_000_000.0)
        elapsed = time.perf_counter() - started

    return {
        "batch_size": 1,
        "warmup_s": warmup_s,
        "warmup_iterations": warmup_iterations,
        "duration_s": elapsed,
        "iterations": len(latencies_ms),
        "mean_ms": statistics.fmean(latencies_ms),
        "median_ms": statistics.median(latencies_ms),
        "p95_ms": _percentile(latencies_ms, 95.0),
        "p99_ms": _percentile(latencies_ms, 99.0),
        "min_ms": min(latencies_ms),
        "max_ms": max(latencies_ms),
        "synchronized_each_iteration": True,
    }


def _training_throughput_benchmark(
    torch: Any,
    actor: Any,
    optimizer: Any,
    device: Any,
    observation_dim: int,
    action_dim: int,
    batch_size: int,
    duration_s: float,
    warmup_s: float,
) -> dict[str, Any]:
    actor.train()
    observations = torch.randn(batch_size, observation_dim, device=device)
    targets = torch.randn(batch_size, action_dim, device=device).tanh()

    def update() -> Any:
        optimizer.zero_grad(set_to_none=True)
        prediction = actor(observations)
        loss = torch.nn.functional.mse_loss(prediction, targets)
        loss.backward()
        optimizer.step()
        return loss

    def sync(output: Any) -> None:
        _sync_device(torch, device, output)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warmup_iterations = _warm_up(update, sync, warmup_s)
        _sync_device(torch, device, next(iter(actor.parameters())))
        updates = 0
        started = time.perf_counter()
        while updates == 0 or time.perf_counter() - started < duration_s:
            update()
            updates += 1
        _sync_device(torch, device, next(iter(actor.parameters())))
        elapsed = time.perf_counter() - started

    warning_messages = _warning_strings(caught)
    fallback_warnings = [
        message for message in warning_messages if _is_cpu_fallback_warning(message)
    ]
    return {
        "batch_size": batch_size,
        "warmup_s": warmup_s,
        "warmup_iterations": warmup_iterations,
        "duration_s": elapsed,
        "updates": updates,
        "updates_per_second": updates / elapsed,
        "samples_per_second": updates * batch_size / elapsed,
        "synchronized_at_boundaries": True,
        "includes_host_to_device_transfer": False,
        "warnings": warning_messages,
        "cpu_operator_fallback_detected": bool(fallback_warnings),
        "cpu_operator_fallback_warnings": fallback_warnings,
    }


def _cuda_memory_stats(torch: Any, device: Any, backend: str) -> dict[str, Any]:
    if backend not in {"cuda", "rocm"}:
        return {"available": False, "reason": f"memory metrics unavailable for {backend}"}
    try:
        free, total = torch.cuda.mem_get_info(device)
        return {
            "available": True,
            "free_bytes": int(free),
            "total_bytes": int(total),
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
    except Exception as exc:
        return {"available": False, "reason": _error_text(exc)}


def _validate_benchmark_arguments(
    duration_s: float,
    warmup_s: float,
    observation_dim: int,
    action_dim: int,
    hidden_sizes: Sequence[int],
    training_batch_size: int,
) -> None:
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and > 0")
    if not math.isfinite(warmup_s) or warmup_s < 0.0:
        raise ValueError("warmup_s must be finite and >= 0")
    if observation_dim <= 0 or action_dim <= 0:
        raise ValueError("observation_dim and action_dim must be > 0")
    if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
        raise ValueError("hidden_sizes must contain positive integers")
    if training_batch_size <= 0:
        raise ValueError("training_batch_size must be > 0")


def benchmark_torch(
    *,
    device: str = "auto",
    duration_s: float = 1.0,
    warmup_s: float = 0.25,
    observation_dim: int = 128,
    action_dim: int = 3,
    hidden_sizes: Sequence[int] = (256, 256),
    training_batch_size: int = 256,
    seed: int = 0,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Validate and benchmark a small actor network on a requested PyTorch backend.

    ``duration_s`` is applied independently to actor latency and training throughput.  Actor
    latency uses batch one and synchronizes every sample.  Training synchronizes after warmup and
    at both timing boundaries, so asynchronous accelerator dispatch cannot inflate throughput.

    The returned mapping is JSON-safe.  Operational failures are returned in ``error`` unless
    ``raise_on_error`` is true; invalid arguments always raise :class:`ValueError`.
    """

    hidden_sizes = tuple(int(size) for size in hidden_sizes)
    _validate_benchmark_arguments(
        duration_s,
        warmup_s,
        observation_dim,
        action_dim,
        hidden_sizes,
        training_batch_size,
    )
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "available": False,
        "ok": False,
        "requested_device": device,
        "configuration": {
            "duration_s_per_phase": duration_s,
            "warmup_s_per_phase": warmup_s,
            "observation_dim": observation_dim,
            "action_dim": action_dim,
            "hidden_sizes": list(hidden_sizes),
            "training_batch_size": training_batch_size,
            "seed": seed,
        },
    }
    torch, import_error = _optional_import("torch")
    if torch is None:
        result["error"] = f"PyTorch is unavailable: {import_error}"
        if raise_on_error:
            raise HardwareDiagnosticError(result["error"])
        return result

    result["available"] = True
    result["torch_version"] = str(getattr(torch, "__version__", "unknown"))
    try:
        resolved_device, backend, directml = _resolve_device(torch, device)
        result.update(device=str(resolved_device), backend=backend)
        if directml is not None:
            index = _device_identity(resolved_device)[1] or 0
            result["device_name"] = str(
                _safe_call(lambda: directml.device_name(index), "unknown")
            ).rstrip("\x00")
        elif backend in {"cuda", "rocm"}:
            result["device_name"] = str(torch.cuda.get_device_name(resolved_device))
        else:
            result["device_name"] = platform.processor() if backend == "cpu" else str(
                resolved_device
            )

        torch.manual_seed(seed)
        actor = _build_actor(torch, observation_dim, action_dim, hidden_sizes).to(resolved_device)
        if backend in {"cuda", "rocm"}:
            torch.cuda.reset_peak_memory_stats(resolved_device)

        validation, optimizer = _validate_torch_training(
            torch, actor, resolved_device, observation_dim, action_dim
        )
        result["validation"] = validation
        result["actor_latency"] = _actor_latency_benchmark(
            torch, actor, resolved_device, observation_dim, duration_s, warmup_s
        )
        training = _training_throughput_benchmark(
            torch,
            actor,
            optimizer,
            resolved_device,
            observation_dim,
            action_dim,
            training_batch_size,
            duration_s,
            warmup_s,
        )
        result["training_throughput"] = training
        result["device_memory"] = _cuda_memory_stats(torch, resolved_device, backend)
        result["ok"] = bool(validation["ok"]) and not bool(
            training["cpu_operator_fallback_detected"]
        )
    except Exception as exc:
        result["error"] = _error_text(exc)
        if raise_on_error:
            if isinstance(exc, HardwareDiagnosticError):
                raise
            raise HardwareDiagnosticError(result["error"]) from exc
    return result


def hardware_diagnostics(
    *,
    device: str = "auto",
    benchmark_seconds: float | None = None,
    warmup_s: float = 0.25,
    training_batch_size: int = 256,
) -> dict[str, Any]:
    """Return hardware discovery and, optionally, the executable backend benchmark."""

    hardware = collect_hardware_info()
    benchmark = None
    if benchmark_seconds is not None:
        benchmark = benchmark_torch(
            device=device,
            duration_s=benchmark_seconds,
            warmup_s=warmup_s,
            training_batch_size=training_batch_size,
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": benchmark is None or bool(benchmark["ok"]),
        "hardware": hardware,
        "benchmark": benchmark,
    }


def _format_bytes(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "unknown"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024.0 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return "unknown"


def format_hardware_report(report: Mapping[str, Any]) -> str:
    """Format a report from :func:`collect_hardware_info` or `hardware_diagnostics`."""

    hardware = report.get("hardware", report)
    if not isinstance(hardware, Mapping):
        return json.dumps(report, indent=2, sort_keys=True, default=str)
    platform_info = hardware.get("platform", {})
    python_info = hardware.get("python", {})
    cpu = hardware.get("cpu", {})
    memory = hardware.get("memory", {})
    torch_info = hardware.get("backends", {}).get("torch", {})
    lines = [
        f"Platform: {platform_info.get('system', 'unknown')} "
        f"{platform_info.get('release', '')} ({platform_info.get('machine', 'unknown')})",
        f"Python: {python_info.get('version', 'unknown')} "
        f"[{python_info.get('executable', 'unknown')}]",
        f"CPU: {cpu.get('model', 'unknown')} "
        f"({cpu.get('physical_cores', '?')} physical / {cpu.get('logical_cores', '?')} logical)",
        f"Memory: {_format_bytes(memory.get('available_bytes'))} available / "
        f"{_format_bytes(memory.get('total_bytes'))} total",
    ]
    if torch_info.get("installed"):
        lines.append(
            f"PyTorch: {torch_info.get('version', 'installed but not importable')} "
            f"(auto device: {torch_info.get('auto_device', 'unknown')})"
        )
        for backend in ("rocm", "cuda", "directml", "xpu", "mps"):
            data = torch_info.get(backend, {})
            availability = "available" if data.get("available") else "unavailable"
            lines.append(f"  {backend.upper()}: {availability}")
    else:
        detail = torch_info.get("import_error") or "not installed"
        lines.append(f"PyTorch: unavailable ({detail})")

    benchmark = report.get("benchmark")
    if isinstance(benchmark, Mapping):
        lines.append(
            f"Benchmark: {'PASS' if benchmark.get('ok') else 'FAIL'} on "
            f"{benchmark.get('device', benchmark.get('requested_device', 'unknown'))}"
        )
        if benchmark.get("error"):
            lines.append(f"  Error: {benchmark['error']}")
        validation = benchmark.get("validation", {})
        if validation:
            lines.append(
                "  Validation: "
                f"placement={'pass' if validation.get('placement_ok') else 'FAIL'}, "
                f"forward={'pass' if validation.get('forward_ok') else 'FAIL'}, "
                f"backward={'pass' if validation.get('backward_ok') else 'FAIL'}, "
                f"Adam={'pass' if validation.get('adam_parameter_change_ok') else 'FAIL'}"
            )
            if validation.get("cpu_operator_fallback_detected"):
                lines.append("  CPU operator fallback detected (see JSON report warnings)")
        latency = benchmark.get("actor_latency", {})
        if latency:
            lines.append(
                f"  Batch-1 actor latency: {latency.get('median_ms', float('nan')):.3f} ms "
                f"median, {latency.get('p95_ms', float('nan')):.3f} ms p95"
            )
        training = benchmark.get("training_throughput", {})
        if training:
            lines.append(
                f"  Training: {training.get('updates_per_second', 0.0):.1f} updates/s, "
                f"{training.get('samples_per_second', 0.0):.0f} samples/s"
            )
    return "\n".join(lines)


# Clear aliases for command modules and external scripts.
inspect_hardware = collect_hardware_info
run_gpu_benchmark = benchmark_torch


__all__ = [
    "HardwareDiagnosticError",
    "benchmark_torch",
    "collect_hardware_info",
    "format_hardware_report",
    "hardware_diagnostics",
    "inspect_hardware",
    "run_gpu_benchmark",
]
