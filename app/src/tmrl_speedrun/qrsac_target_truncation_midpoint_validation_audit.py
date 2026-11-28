"""Exact clean 10k validation; historical evaluation gates never become resume checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun import qrsac_target_truncation_learning_validation_audit as learning

AUDIT_KIND: Final = learning._MIDPOINT_CONTRACT.audit_kind
WINDOW_KIND: Final = learning._MIDPOINT_CONTRACT.window_kind
GATE_STEPS: Final = learning._MIDPOINT_CONTRACT.gates
BRANCH_RELATIVE: Final = learning.BRANCH_RELATIVE
AUDIT_MODULE_RELATIVE: Final = learning._MIDPOINT_CONTRACT.module_relative
AUDIT_TOOL_RELATIVE: Final = learning._MIDPOINT_CONTRACT.tool_relative
REQUIRED_RUNTIME_SOURCES: Final = learning._MIDPOINT_CONTRACT.required_runtime_sources


@dataclass(frozen=True, slots=True)
class TargetTruncationMidpointExpectations(shared.SmokeExpectations):
    new_steps: int = 10000

    def __post_init__(self) -> None:
        _assert_midpoint_expectations(self)


def _assert_midpoint_expectations(expectations: shared.SmokeExpectations) -> None:
    learning._assert_target_expectations(expectations, contract=learning._MIDPOINT_CONTRACT)


def audit_qrsac_target_truncation_midpoint_validation(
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
    expectations: TargetTruncationMidpointExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    return learning._audit_target_validation(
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
        contract=learning._MIDPOINT_CONTRACT,
    )

