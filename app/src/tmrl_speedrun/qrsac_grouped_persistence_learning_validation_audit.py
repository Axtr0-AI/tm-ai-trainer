"""Exact prospective v8/25k audit with physical-v2 grouped RNG custody."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Final

from tmrl_speedrun import qrsac_persistence_validation_audit as pipeline
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.async_ipc import canonical_json_bytes
from tmrl_speedrun.qrsac_persistence_learning_validation_audit import (
    _audit_immediate_neutral as _audit_immediate_neutral,
)
from tmrl_speedrun.qrsac_target_truncation_migration import TARGET_CONFIG_SHA256

AUDIT_KIND: Final = "qrsac_grouped_persistence_learning_validation_audit_v1"
WINDOW_KIND: Final = "grouped_persistence_learning_validation_v1"
GATE_STEPS: Final = (5000, 10000, 25000)
BRANCH_RELATIVE: Final = pipeline.BRANCH_RELATIVE
AUDIT_MODULE_RELATIVE: Final = (
    "src/tmrl_speedrun/qrsac_grouped_persistence_learning_validation_audit.py"
)
AUDIT_TOOL_RELATIVE: Final = "tools/audit_qrsac_grouped_persistence_learning_validation.py"
REQUIRED_RUNTIME_SOURCES: Final = pipeline.REQUIRED_RUNTIME_SOURCES | {
    AUDIT_MODULE_RELATIVE,
    AUDIT_TOOL_RELATIVE,
    "src/tmrl_speedrun/qrsac_persistence_learning_validation_audit.py",
    "src/tmrl_speedrun/grouped_rng_audit.py",
    "src/tmrl_speedrun/grouped_rng_store.py",
    "tools/benchmark_grouped_persistence.py",
    "tools/verify_grouped_persistence_benchmark.py",
    "tools/grouped_persistence_benchmark_child.py",
    "src/tmrl_speedrun/checkpoint.py",
    "src/tmrl_speedrun/geometry_preview_models.py",
}
DEPLOYMENT_ADMISSION_KIND: Final = "tmrl_grouped_persistence_throughput_admission_v1"
BENCHMARK_KIND: Final = "tmrl_grouped_persistence_nonlive_benchmark_v2"
BENCHMARK_BUNDLE_SHA256: Final = "57c3de27283e5ec82e7781e33efbd20c5e68c4a356a1a64ceb71f940e6195394"
BENCHMARK_CONFIG_SHA256: Final = TARGET_CONFIG_SHA256
MAX_BENCHMARK_REPORT_BYTES: Final = 1024 * 1024
_CONTRACT: Final = pipeline._PersistenceContract(
    steps=25000,
    gates=GATE_STEPS,
    mode="GroupedPersistenceLearningValidation",
    key="grouped_persistence_learning_validation",
    audit_kind=AUDIT_KIND,
    window_kind=WINDOW_KIND,
    path_component="grouped-persistence-learning-validation-v1",
    binding_filename="production-binding-grouped-persistence-learning-validation-v1.json",
    terminal_status="clean_stop_pending_grouped_persistence_learning_validation_audit",
    module_relative=AUDIT_MODULE_RELATIVE,
    tool_relative=AUDIT_TOOL_RELATIVE,
    run_prefix="tmrl-qrsac-grouped-persistence-learning-validation-v1",
)


@dataclass(frozen=True, slots=True)
class GroupedPersistenceLearningValidationExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        pipeline._assert_expectations(self, contract=_CONTRACT)


def _verify_throughput_report(path: Path, digest: str) -> dict[str, Any]:
    # No game/learner/controller work: independently recheck the preserved real-I/O
    # benchmark, including its complete grouped finals and diagnostic checkpoint models.
    from tools import verify_grouped_persistence_benchmark as verifier

    module_path = getattr(verifier, "__file__", None)
    expected_module = (
        Path(__file__).resolve().parents[2] / "tools/verify_grouped_persistence_benchmark.py"
    )
    if type(module_path) is not str or Path(module_path).resolve() != expected_module:
        raise shared.QRSACSmokeAuditError("throughput verifier is not the pinned runtime tool")
    return verifier.verify_benchmark(path, digest, project_root=pipeline._root())


def _audit_deployment_validation(
    binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
    pins: dict[Path, str],
) -> dict[str, Any]:
    """Physical deployment evidence only, never an actor/promotion authorization."""
    claim = shared._mapping(binding.get("deployment_validation"), "throughput binding claim")
    pipeline._same(
        set(claim), {"kind", "report_windows_relative", "report_sha256"}, "throughput claim fields"
    )
    pipeline._same(claim.get("kind"), DEPLOYMENT_ADMISSION_KIND, "throughput admission kind")
    raw_relative = claim.get("report_windows_relative")
    if type(raw_relative) is not str:
        raise shared.QRSACSmokeAuditError("throughput report relative path must be a string")
    relative = PureWindowsPath(raw_relative)
    if (
        relative.is_absolute()
        or relative.drive
        or ":" in raw_relative
        or "/" in raw_relative
        or relative.parts[:2] != ("dist", "operator")
        or relative.suffix != ".json"
        or len(relative.parts) < 3
        or any(part in {"", ".", ".."} for part in raw_relative.split("\\"))
        or str(relative) != raw_relative
    ):
        raise shared.QRSACSmokeAuditError(
            "throughput report is not a canonical owned operator path"
        )
    digest = shared._sha256_text(claim.get("report_sha256"), "throughput report SHA")
    pipeline._same(
        manifest.get("deployment_validation"), dict(claim), "manifest/binding throughput claim"
    )
    root = pipeline._root()
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise shared.QRSACSmokeAuditError("throughput report escaped its owned project root")
    pipeline._pin(path, digest, pins)
    # Bounded canonical read also detects a report swapped after the first pin.
    with path.open("rb") as handle:
        encoded = handle.read(MAX_BENCHMARK_REPORT_BYTES + 1)
    if not 0 < len(encoded) <= MAX_BENCHMARK_REPORT_BYTES or (
        hashlib.sha256(encoded).hexdigest() != digest
    ):
        raise shared.QRSACSmokeAuditError("throughput report changed or exceeds its byte bound")
    try:
        report = json.loads(encoded)
        if type(report) is not dict or canonical_json_bytes(report) != encoded:
            raise ValueError("report is not a canonical object")
    except (ValueError, UnicodeError) as exc:
        raise shared.QRSACSmokeAuditError("throughput report is not canonical JSON") from exc
    for key, value in {
        "schema_version": 2,
        "kind": BENCHMARK_KIND,
        "passed": True,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "no_game_or_controls": True,
        "no_gpu_updates": True,
        "fsync_or_ack_mocked": False,
        "isolated_learner_process": True,
    }.items():
        pipeline._same(report.get(key), value, "real-I/O benchmark " + key)
    source = shared._mapping(report.get("source_pins"), "benchmark source pins")
    for key, value in {
        "config_sha256": BENCHMARK_CONFIG_SHA256,
        "bundle_sha256": BENCHMARK_BUNDLE_SHA256,
        "synthetic_actor_weights": True,
        "synthetic_observations": True,
        "hidden_sizes": [64, 64],
        "observation_dim": 106,
    }.items():
        pipeline._same(source.get(key), value, "benchmark source " + key)
    measured = shared._mapping(source.get("runtime_source_sha256"), "measured runtime closure")
    audit = shared._mapping(binding.get("audit"), "bound audit closure")
    rows = audit.get("runtime_sources")
    sync = manifest.get("code_sync")
    if type(rows) is not list or type(sync) is not list or not measured:
        raise shared.QRSACSmokeAuditError("missing measured/current source closure")
    bound = {str(row["windows_relative"]).replace("\\", "/"): row["sha256"] for row in rows}
    synced = {str(row["relative_path"]).replace("\\", "/"): row["sha256"] for row in sync}
    for name, measured_digest in measured.items():
        if (
            type(name) is not str
            or name not in bound
            or name not in synced
            or ":" in name
            or name.startswith("/")
            or ".." in name.split("/")
            or "\\" in name
        ):
            raise shared.QRSACSmokeAuditError(
                "measured runtime dependency absent/unsafe in closure"
            )
        measured_digest = shared._sha256_text(measured_digest, "measured source SHA")
        pipeline._same(measured_digest, bound[name], "measured/bound runtime " + name)
        pipeline._same(measured_digest, synced[name], "measured/executing runtime " + name)
        pipeline._pin(root / name, measured_digest, pins)
    limits = shared._mapping(report.get("limits"), "benchmark physical limits")
    pipeline._same(
        dict(limits),
        {
            "persistence_mode": "background_grouped_wal_v2",
            "rng_mode": "grouped_rng_v2",
            "max_group_samples": 128,
            "max_group_bindings": 8,
            "max_group_bytes": 1048576,
            "coalescing_max_wait_ms": 100,
            "soft_queue_limit": 4096,
            "hard_queue_limit": 8192,
            "max_inflight": 8,
            "connect_timeout_s": 10.0,
            "io_timeout_s": 10.0,
            "poll_interval_s": 0.05,
            "flush_batch_size": 64,
            "retained_generation_records": 5000,
            "max_new_transitions": 25000,
        },
        "benchmark physical deployment limits",
    )
    phases = shared._mapping(report.get("phases"), "benchmark phases")
    pipeline._same(set(phases), {"paced", "saturated"}, "benchmark phase inventory")
    for name, minimum, frequency in (("paced", 2500, 20.0), ("saturated", 25000, None)):
        phase = shared._mapping(phases[name], "benchmark phase " + name)
        count = shared._integer(phase.get("rows"), "benchmark row count", minimum=minimum)
        if count > 25000:
            raise shared.QRSACSmokeAuditError("benchmark row count exceeds fixed25k bound")
        for key, value in {
            "target_hz": frequency,
            "client_ack_count": count,
            "learner_journal_accepted_count": count,
            "checkpointed_count": count,
            "cleanly_stopped": True,
            "healthy": True,
            "checkpoint_model_only": True,
        }.items():
            pipeline._same(phase.get(key), value, "benchmark phase " + name + " " + key)
        duration = shared._finite(phase.get("duration_to_last_client_ack_s"), "ACK duration")
        rate = shared._finite(phase.get("actual_learner_ack_rows_per_second"), "ACK row rate")
        if (
            duration <= 0
            or not math.isclose(rate, count / duration, rel_tol=1e-9)
            or (name == "saturated" and rate < 25)
        ):
            raise shared.QRSACSmokeAuditError("benchmark durable ACK throughput is unproven")
        transport = shared._mapping(phase.get("collector_final_metrics"), "benchmark final metrics")
        for key, value in {
            "healthy": True,
            "cleanly_stopped": True,
            "connected": False,
            "worker_failure_type": None,
            "queue_depth": 0,
            "inflight": 0,
            "volatile_pending": 0,
            "transport_accepted_lag": 0,
            "transport_checkpoint_lag": 0,
            "rng_evidence_pending": 0,
            "rng_reservations_ready": 0,
            "persistence_mode": "background_grouped_wal_v2",
            "rng_persistence_mode": "grouped_rng_v2",
            "transitions_sent": count,
            "acknowledgements": count,
        }.items():
            pipeline._same(transport.get(key), value, "benchmark clean metrics " + key)
    proof = _verify_throughput_report(path, digest)
    preflight = shared._mapping(
        manifest.get("deployment_validation_preflight"), "throughput preflight proof"
    )
    for candidate in (proof, preflight):
        for key, value in {
            "schema_version": 1,
            "kind": DEPLOYMENT_ADMISSION_KIND,
            "ok": True,
            "report_sha256": digest,
            "benchmark_schema_version": 2,
            "isolated_learner_process": True,
        }.items():
            pipeline._same(candidate.get(key), value, "throughput preflight " + key)
        shared._same(
            pipeline._path(candidate.get("report_path")),
            path.resolve(),
            "throughput preflight report path",
        )
    pipeline._same(
        {key: value for key, value in proof.items() if key != "report_path"},
        {key: value for key, value in preflight.items() if key != "report_path"},
        "independently verified throughput/preflight proof",
    )
    pipeline._pin(path, digest, pins)
    return proof


def audit_qrsac_grouped_persistence_learning_validation(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    production_binding_path: Path,
    expected_binding_sha256: str,
    collector_root: Path,
    learner_root: Path,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    expectations: GroupedPersistenceLearningValidationExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    pipeline._assert_expectations(expectations, contract=_CONTRACT)
    return pipeline._audit_persistence_contract(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        production_binding_path=production_binding_path,
        expected_binding_sha256=expected_binding_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        launch_manifest_path=launch_manifest_path,
        expected_launch_manifest_sha256=expected_launch_manifest_sha256,
        expectations=expectations,
        required_transition_schema_version=required_transition_schema_version,
        required_recovery_evidence_schema_version=required_recovery_evidence_schema_version,
        contract=_CONTRACT,
    )
