"""Exact fresh25k persistence/drop4 audit; never reinterprets historical fixed5k evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tmrl_speedrun import qrsac_persistence_validation_audit as pipeline
from tmrl_speedrun import qrsac_smoke_audit as shared

AUDIT_KIND: Final = "qrsac_persistence_learning_validation_audit_v1"
WINDOW_KIND: Final = "persistence_learning_validation_v1"
GATE_STEPS: Final = (5000, 10000, 25000)
BRANCH_RELATIVE: Final = pipeline.BRANCH_RELATIVE
AUDIT_MODULE_RELATIVE: Final = "src/tmrl_speedrun/qrsac_persistence_learning_validation_audit.py"
AUDIT_TOOL_RELATIVE: Final = "tools/audit_qrsac_persistence_learning_validation.py"
REQUIRED_RUNTIME_SOURCES: Final = pipeline.REQUIRED_RUNTIME_SOURCES | {
    AUDIT_MODULE_RELATIVE,
    AUDIT_TOOL_RELATIVE,
}
_CONTRACT: Final = pipeline._PersistenceContract(
    steps=25000,
    gates=GATE_STEPS,
    mode="PersistenceLearningValidation",
    key="persistence_learning_validation",
    audit_kind=AUDIT_KIND,
    window_kind=WINDOW_KIND,
    path_component="persistence-learning-validation-v1",
    binding_filename="production-binding-persistence-learning-validation-v1.json",
    terminal_status="clean_stop_pending_persistence_learning_validation_audit",
    module_relative=AUDIT_MODULE_RELATIVE,
    tool_relative=AUDIT_TOOL_RELATIVE,
    run_prefix="tmrl-qrsac-persistence-learning-validation-v1",
)


@dataclass(frozen=True, slots=True)
class PersistenceLearningValidationExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        pipeline._assert_expectations(self, contract=_CONTRACT)


def _audit_immediate_neutral(
    *,
    collector_root: Path,
    collector: Mapping[str, Any],
    events_path: Path,
    pins: dict[Path, str],
) -> dict[str, Any]:
    """Pin the promptly observed proof and order it before the verified final drain event."""
    path = collector_root / "immediate-neutral-proof.json"
    digest = shared.file_sha256(path)
    pipeline._pin(path, digest, pins)
    proof = pipeline._json(path)
    pipeline._same(
        set(proof),
        {
            "schema_version",
            "kind",
            "ok",
            "frames",
            "environment_closed_monotonic_ns",
            "published_monotonic_ns",
            "latency_from_close_ms",
            "observer_start_delay_from_close_ms",
            "first_sequence",
            "last_sequence",
            "max_abs_steer",
            "max_gas",
            "max_brake",
        },
        "exact immediate neutral proof fields",
    )
    for key, expected in {
        "schema_version": 1,
        "kind": "tmrl_immediate_neutral_observation_v1",
        "ok": True,
        "frames": 8,
    }.items():
        pipeline._same(proof.get(key), expected, "prompt neutral " + key)
    pipeline._same(collector.get("immediate_neutral_proof"), proof, "same published/summary proof")
    closed = shared._integer(
        proof.get("environment_closed_monotonic_ns"), "closed clock", minimum=1
    )
    published = shared._integer(proof.get("published_monotonic_ns"), "proof clock", minimum=1)
    pipeline._same(
        shared._mapping(collector.get("summary"), "collector result").get(
            "environment_closed_monotonic_ns"
        ),
        closed,
        "exact environment close clock",
    )
    delay = shared._finite(proof.get("observer_start_delay_from_close_ms"), "observer start delay")
    latency = shared._finite(proof.get("latency_from_close_ms"), "first observed neutral latency")
    if not (
        0 <= delay <= 250
        and delay <= latency <= 2250
        and latency <= (published - closed) / 1_000_000 <= 3000
    ):
        raise shared.QRSACSmokeAuditError("neutral observation is delayed or clocks inconsistent")
    first = shared._integer(proof.get("first_sequence"), "first neutral sequence")
    last = shared._integer(proof.get("last_sequence"), "last neutral sequence")
    if last < first + 7 or last >= 2**32:
        raise shared.QRSACSmokeAuditError("neutral proof does not cover eight fresh frames")
    for key in ("max_abs_steer", "max_gas", "max_brake"):
        if not 0 <= shared._finite(proof.get(key), "neutral control " + key) <= 0.001:
            raise shared.QRSACSmokeAuditError("post-close control was not neutral")
    with events_path.open("rb") as handle:
        handle.seek(0, 2)
        handle.seek(max(0, handle.tell() - 65536))
        tail = handle.read(65536)
    if not tail.endswith(b"\n"):
        raise shared.QRSACSmokeAuditError("collector final event is truncated")
    try:
        event = shared._mapping(json.loads(tail.splitlines()[-1]), "last collector event")
    except (ValueError, IndexError) as exc:
        raise shared.QRSACSmokeAuditError("collector final event is invalid") from exc
    pipeline._same(event.get("event"), "run_end", "collector terminal event")
    metrics = shared._mapping(event.get("metrics"), "collector run_end metrics")
    for key, expected in {
        "environment_closed_monotonic_ns": closed,
        "environment_closed_before_transport_stop": True,
        "transport_stopped": True,
        "transport_stop_timeout_s": 600.0,
    }.items():
        pipeline._same(metrics.get(key), expected, "post-neutral drain " + key)
    ended = shared._integer(event.get("monotonic_ns"), "drain end clock", minimum=1)
    if not closed <= published <= ended:
        raise shared.QRSACSmokeAuditError(
            "neutral proof was not published before final drain event"
        )
    pipeline._pin(path, digest, {})
    pipeline._pin(events_path, pins[events_path], {})
    return {
        **proof,
        "path": str(path),
        "sha256": digest,
        "neutral_proof_published_before_final_drain": True,
        "observer_start_bound_ms": 250,
        "proof_completion_bound_ms": 3000,
        "collector_neutral_only_shutdown_timeout_s": 600.0,
    }


def audit_qrsac_persistence_learning_validation(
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
    expectations: PersistenceLearningValidationExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    """Shared validated numerical/custody pipeline, with exact v7/25k admission."""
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
