"""Exact 25k target-truncation audit; structural proof never claims speed or promotion."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.async_ipc import SessionHello, TransitionRecord, canonical_json_bytes
from tmrl_speedrun.bounded_transition_audit import (
    TARGET_TRUNCATION_AUDIT_METADATA_FILENAME,
    TargetTruncationLearningTransitionAuditPolicy,
    target_truncation_learning_declaration,
    verify_target_truncation_learning_transition_audit,
)
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_collector import CollectorRNGStateStore
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    _verify_target_truncation_installed_state,
    load_distributed_evaluation_checkpoint,
    load_distributed_resume_checkpoint,
)
from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    _torch,
    load_migration_bundle,
    state_digest,
)
from tmrl_speedrun.qrsac_independent_pedals_migration import TARGET_GUARD
from tmrl_speedrun.qrsac_target_truncation_migration import (
    SOURCE_CHECKPOINT_SHA256,
    SOURCE_COLLECTOR_SAMPLES,
    SOURCE_ENVIRONMENT_STEPS,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_TRAINING_UPDATES,
    SOURCE_TRANSITION_SHA256,
    TARGET_CONFIG_NAME,
    TARGET_CONFIG_SHA256,
    TARGET_EXPERIMENT,
    TARGET_IDENTITY_SHA256,
    TARGET_TRUNCATION_BRANCH_KIND,
    validate_qrsac_target_truncation_bundle,
    verify_source_collector_rng,
)

AUDIT_KIND = "qrsac_target_truncation_learning_validation_audit_v1"
WINDOW_KIND: Final = "target_truncation_learning_validation_v1"
GATE_STEPS = (5000, 10000, 25000)
BRANCH_RELATIVE = "dist/gpu/qrsac-target-truncation-v1"
AUDIT_MODULE_RELATIVE = "src/tmrl_speedrun/qrsac_target_truncation_learning_validation_audit.py"
AUDIT_TOOL_RELATIVE = "tools/audit_qrsac_target_truncation_learning_validation.py"
REQUIRED_RUNTIME_SOURCES = frozenset(
    {
        AUDIT_MODULE_RELATIVE,
        AUDIT_TOOL_RELATIVE,
        "src/tmrl_speedrun/qrsac_target_truncation_migration.py",
        "src/tmrl_speedrun/qrsac_reference_penalty_migration.py",
        "src/tmrl_speedrun/qrsac_independent_pedals_migration.py",
        "src/tmrl_speedrun/training.py",
        "src/tmrl_speedrun/qrsac_smoke_audit.py",
        "src/tmrl_speedrun/qrsac_independent_pedals_smoke_audit.py",
        "src/tmrl_speedrun/bounded_transition_audit.py",
        "src/tmrl_speedrun/async_ipc.py",
        "src/tmrl_speedrun/async_durability.py",
        "src/tmrl_speedrun/distributed_learner.py",
        "src/tmrl_speedrun/distributed_collector.py",
        "src/tmrl_speedrun/distributed_migration.py",
        "src/tmrl_speedrun/environment.py",
        "src/tmrl_speedrun/bridge/pump.py",
        "src/tmrl_speedrun/control/windows.py",
        "src/tmrl_speedrun/windows_session_safety.py",
        "src/tmrl_speedrun/config.py",
        "src/tmrl_speedrun/protocol.py",
        "src/tmrl_speedrun/types.py",
        "src/tmrl_speedrun/progress.py",
        "src/tmrl_speedrun/observation.py",
        "src/tmrl_speedrun/reward.py",
        "src/tmrl_speedrun/replay.py",
        "src/tmrl_speedrun/nstep.py",
        "src/tmrl_speedrun/algorithms/sac.py",
        "tools/run_windows_distributed_collector.py",
        "tools/run_wsl_distributed_learner.py",
    }
)
FOREIGN_DECLARATIONS = frozenset(
    {
        "continuation_authorization",
        "audit_runtime_compatibility",
        "learning_dose_probe",
        "long_learning_validation",
        "geometry_preview_smoke",
        "geometry_preview_learning_validation",
        "reference_penalty_learning_validation",
    }
)


@dataclass(frozen=True, slots=True)
class _TargetValidationContract:
    steps: int
    gates: tuple[int, ...]
    mode: str
    key: str
    audit_kind: str
    window_kind: Literal[
        "target_truncation_learning_validation_v1",
        "target_truncation_midpoint_validation_v1",
    ]
    path_component: str
    binding_filename: str
    terminal_status: str
    module_relative: str
    tool_relative: str
    run_prefix: str

    @property
    def required_runtime_sources(self) -> frozenset[str]:
        return REQUIRED_RUNTIME_SOURCES | {self.module_relative, self.tool_relative}

    @property
    def foreign_declarations(self) -> frozenset[str]:
        return FOREIGN_DECLARATIONS | (
            {"target_truncation_learning_validation", "target_truncation_midpoint_validation"}
            - {self.key}
        )

    def declaration(self, config: ProjectConfig) -> dict[str, Any]:
        if self is _LEARNING_CONTRACT:
            return target_truncation_learning_declaration(config)
        from tmrl_speedrun.bounded_transition_audit import target_truncation_midpoint_declaration

        return target_truncation_midpoint_declaration(config)


_LEARNING_CONTRACT: Final = _TargetValidationContract(
    steps=25000,
    gates=GATE_STEPS,
    mode="TargetTruncationLearningValidation",
    key="target_truncation_learning_validation",
    audit_kind=AUDIT_KIND,
    window_kind=WINDOW_KIND,
    path_component="target-truncation-learning-v1",
    binding_filename="production-binding-learning-validation-v1.json",
    terminal_status="clean_stop_pending_target_truncation_learning_audit",
    module_relative=AUDIT_MODULE_RELATIVE,
    tool_relative=AUDIT_TOOL_RELATIVE,
    run_prefix=TARGET_EXPERIMENT,
)
_MIDPOINT_CONTRACT: Final = _TargetValidationContract(
    steps=10000,
    gates=(5000, 10000),
    mode="TargetTruncationMidpointValidation",
    key="target_truncation_midpoint_validation",
    audit_kind="qrsac_target_truncation_midpoint_validation_audit_v1",
    window_kind="target_truncation_midpoint_validation_v1",
    path_component="target-truncation-midpoint-v1",
    binding_filename="production-binding-midpoint-validation-v1.json",
    terminal_status="clean_stop_pending_target_truncation_midpoint_audit",
    module_relative="src/tmrl_speedrun/qrsac_target_truncation_midpoint_validation_audit.py",
    tool_relative="tools/audit_qrsac_target_truncation_midpoint_validation.py",
    run_prefix="tmrl-qrsac-target-truncation-midpoint-v1",
)


def _same(actual: Any, expected: Any, label: str) -> None:
    if isinstance(actual, set) and isinstance(expected, set):
        shared._same(actual, expected, label)
    else:
        shared._same(canonical_json_bytes(actual), canonical_json_bytes(expected), label)


@dataclass(frozen=True, slots=True)
class TargetTruncationLearningExpectations(shared.SmokeExpectations):
    new_steps: int = 25000

    def __post_init__(self) -> None:
        _assert_target_expectations(self)


def _assert_target_expectations(
    expectations: shared.SmokeExpectations,
    *,
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> None:
    expected_type: type[shared.SmokeExpectations] = TargetTruncationLearningExpectations
    if contract is _MIDPOINT_CONTRACT:
        from tmrl_speedrun.qrsac_target_truncation_midpoint_validation_audit import (
            TargetTruncationMidpointExpectations,
        )

        expected_type = TargetTruncationMidpointExpectations
    elif contract is not _LEARNING_CONTRACT:
        raise shared.QRSACSmokeAuditError("unknown target-truncation contract")
    if type(expectations) is not expected_type:
        raise shared.QRSACSmokeAuditError("target-truncation requires exact versioned expectations")
    for name, expected in {
        "new_steps": contract.steps,
        "starting_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "starting_training_updates": SOURCE_TRAINING_UPDATES,
        "identity_sha256": TARGET_IDENTITY_SHA256,
        "parent_sha256": SOURCE_CHECKPOINT_SHA256,
        "chain_anchor_sha256": SOURCE_TRANSITION_SHA256,
        "lineage_id": TARGET_EXPERIMENT + "-lineage-v1",
    }.items():
        _same(getattr(expectations, name), expected, "reference expectations " + name)
    if type(expectations.run_id) is not str or not expectations.run_id.startswith(
        contract.run_prefix + "-"
    ):
        raise shared.QRSACSmokeAuditError("target-truncation run ID must own its new namespace")
    if contract is _MIDPOINT_CONTRACT and expectations.run_id == contract.run_prefix + "-":
        raise shared.QRSACSmokeAuditError("midpoint run ID requires an owned session suffix")


def _audit_target_algorithm(config: ProjectConfig) -> dict[str, Any]:
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("target-truncation policy guard missing")
    _same(
        asdict(config.policy_guard),
        TARGET_GUARD,
        "original reference guard unchanged",
    )
    for name, expected in {
        "controller_pedal_semantics": "independent_pedals_v2",
        "mutually_exclusive_pedals": False,
        "pedal_mode": "binary",
        "frequency_hz": 20.0,
        "pedal_rate_limit_per_s": 20.0,
    }.items():
        _same(getattr(config.action, name), expected, "reference action " + name)
    _same(config.observation.geometry_preview, "disabled", "unchanged106 layout")
    _same(config.observation.acceleration_timebase, "received_monotonic_v1", "unchanged timebase")
    _same(config.replay.action_semantics, "requested_command_v2", "requested replay")
    _same(config.replay.batch_size, 32, "batch32")
    expected = {
        "name": "qrsac",
        "device": "cuda:0",
        "critic_type": "quantile",
        "num_quantiles": 32,
        "num_critics": 2,
        "drop_top_quantiles": 4,
        "quantile_huber_kappa": 1.0,
        "n_step": 5,
        "max_actor_step_kl": 0.001,
        "actor_lr": 0.00001,
        "pedal_modes": 4,
        "hidden_sizes": (64, 64),
        "hybrid_mode_distribution": "joint_residual_v1",
        "actor_log_probability_semantics": "stable_pretanh_v2",
        "updates_per_env_step": 1.0,
    }
    for name, value in expected.items():
        _same(getattr(config.algorithm, name), value, "reference algorithm " + name)
    return expected


def _audit_target_report(
    report: Mapping[str, Any],
    *,
    bundle: DistributedMigrationBundle,
    config_sha256: str,
    bundle_sha256: str,
    expectations: shared.SmokeExpectations,
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> None:
    _assert_target_expectations(expectations, contract=contract)
    validate_qrsac_target_truncation_bundle(bundle)
    for name, expected in {
        "schema_version": 1,
        "kind": TARGET_TRUNCATION_BRANCH_KIND,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "compiled_source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "target_config_sha256": config_sha256,
        "bundle_sha256": bundle_sha256,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "lineage_id": expectations.lineage_id,
        "branch": bundle.provenance["branch"],
        "integrity": bundle.integrity,
        "collector_donor_custody": bundle.provenance["branch"]["rng_preservation"],
        "source_unchanged": True,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "live_launch_performed": False,
        "production_admitted": False,
        "promotion_authorized": False,
        "infinite_training_authorized": False,
    }.items():
        _same(report.get(name), expected, "reference report " + name)


def _root() -> Path:
    return Path(
        "C:/Projects/Trackmania-RL" if os.name == "nt" else "/mnt/c/Projects/Trackmania-RL"
    ).resolve()


def _path(raw: Any) -> Path:
    if type(raw) is not str or not raw:
        raise shared.QRSACSmokeAuditError("reference evidence path missing")
    normalized = raw.replace("\\", "/")
    if os.name != "nt" and normalized.startswith("C:/"):
        return Path("/mnt/c", normalized[3:]).resolve()
    return shared._resolve_report_evidence_path(raw)


def _pin(path: Path, digest: Any, pins: dict[Path, str]) -> None:
    digest = shared._sha256_text(digest, "reference evidence SHA")
    if path.is_symlink() or not path.is_file():
        raise shared.QRSACSmokeAuditError("missing/aliased reference evidence")
    _same(shared.file_sha256(path), digest, "external physical reference pin")
    if path in pins and pins[path] != digest:
        raise shared.QRSACSmokeAuditError("contradictory reference pin")
    pins[path] = digest


def _json(path: Path) -> dict[str, Any]:
    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in rows:
            if key in result:
                raise shared.QRSACSmokeAuditError("duplicate reference evidence JSON key")
            result[key] = value
        return result

    def number(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise shared.QRSACSmokeAuditError("nonfinite reference evidence JSON number")
        return parsed

    return shared._mapping(
        json.loads(
            path.read_bytes(),
            object_pairs_hook=pairs,
            parse_float=number,
            parse_constant=shared._reject_json_constant,
        ),
        "reference JSON",
    )


def _terminal(
    manifest: Mapping[str, Any],
    *,
    expectations: shared.SmokeExpectations,
    config: ProjectConfig,
    bundle_sha: str,
    collector_root: Path,
    learner_root: Path,
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> None:
    _assert_target_expectations(expectations, contract=contract)
    if contract.foreign_declarations & set(manifest):
        raise shared.QRSACSmokeAuditError("reference validation cannot reuse another authority")
    for name, expected in {
        "schema_version": 1,
        "status": contract.terminal_status,
        "profile": "qrsac_nstep5_" + contract.mode.lower(),
        "algorithm": "qrsac",
        "n_step": 5,
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "promotable": False,
        "resume_eligible": False,
        "continuation_authorized": False,
        "unbounded": False,
        "collection_mode": "bounded",
        "steps": contract.steps,
        "actual_run_steps": contract.steps,
        "stop_reason": "max_environment_steps",
        "run_id": expectations.run_id,
        "lineage_id": expectations.lineage_id,
        "source_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "source_training_updates": SOURCE_TRAINING_UPDATES,
        "source_transition_sha256": SOURCE_TRANSITION_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
        "final_environment_steps": expectations.ending_environment_steps,
        "final_training_updates": expectations.ending_training_updates,
        "config_sha256": TARGET_CONFIG_SHA256,
        "bundle_sha256": bundle_sha,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
        contract.key: contract.declaration(config),
    }.items():
        _same(manifest.get(name), expected, "reference terminal " + name)
    _same(
        shared._mapping(manifest.get("resume"), "no resume").get("enabled"), False, "migration only"
    )
    tag = manifest.get("session_tag")
    if (
        type(tag) is not str
        or not tag
        or any(not (char.isascii() and (char.isalnum() or char in "-_")) for char in tag)
    ):
        raise shared.QRSACSmokeAuditError("reference session tag unsafe")
    _same(expectations.run_id, contract.run_prefix + "-" + tag, "owned run ID")
    roots = shared._mapping(manifest.get("roots"), "reference roots")
    for name, path, expected in (
        (
            "collector_windows",
            collector_root,
            _root() / BRANCH_RELATIVE / f"windows-collector-{contract.path_component}-{tag}",
        ),
        (
            "learner_wsl",
            learner_root,
            Path(f"/home/user/tmrl-runs/qrsac-{contract.path_component}-{tag}"),
        ),
        (
            "service_windows",
            _path(roots.get("service_windows")),
            _root() / BRANCH_RELATIVE / f"service-{contract.path_component}-{tag}",
        ),
    ):
        shared._same(_path(roots.get(name)), path, "manifest root")
        shared._same(path, expected, "exact owned reference root")


def _binding(
    binding: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    binding_path: Path,
    binding_sha: str,
    config_path: Path,
    bundle_path: Path,
    bundle_sha: str,
    report_path: Path,
    report_sha: str,
    expectations: shared.SmokeExpectations,
    pins: dict[Path, str],
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> None:
    _assert_target_expectations(expectations, contract=contract)
    root, runtime_root = _root(), Path(__file__).resolve().parents[2]
    shared._same(
        binding_path,
        root / BRANCH_RELATIVE / contract.binding_filename,
        "canonical reference binding",
    )
    _same(binding.get("schema_version"), 1, "binding schema")
    _same(binding.get("kind"), "tmrl_qrsac_nstep5_production_binding", "binding kind")
    claim = shared._mapping(manifest.get("production_binding"), "trusted binding claim")
    _same(set(claim), {"path", "sha256"}, "binding claim fields")
    shared._same(_path(claim["path"]), binding_path, "binding path custody")
    _same(claim["sha256"], binding_sha, "external binding custody")
    for key, path, digest in (
        ("config", config_path, TARGET_CONFIG_SHA256),
        ("bundle", bundle_path, bundle_sha),
        ("report", report_path, report_sha),
    ):
        entry = shared._mapping(binding.get(key), "reference bound " + key)
        _same(entry.get("sha256"), digest, "bound artifact SHA")
        original = root / str(entry.get("windows_relative", "")).replace("\\", "/")
        _pin(original, digest, pins)
        if path != original:
            shared._same(_path(entry.get("wsl")), path, "exact executing artifact copy")
    source = shared._mapping(binding.get("source"), "bound source")
    for key, expected in {
        "checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "training_updates": SOURCE_TRAINING_UPDATES,
        "transition_sha256": SOURCE_TRANSITION_SHA256,
        "next_transition_id": SOURCE_ENVIRONMENT_STEPS + 1,
    }.items():
        _same(source.get(key), expected, "bound source " + key)
    target = shared._mapping(binding.get("target"), "bound target")
    for key, expected in {
        "algorithm": "qrsac",
        "n_step": 5,
        "actor_payload_kind": "tmrl_qrsac_actor",
        "actor_freeze_until_update": 1255445,
        "clean_reset": False,
        "migration_kind": TARGET_TRUNCATION_BRANCH_KIND,
        "physical_pedal_modes": 4,
        "replay_action_semantics": "requested_command_v2",
        "observation_dim": 106,
        "target_truncation_mode": contract.mode,
        "target_quantiles_to_drop": 4,
        "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
    }.items():
        _same(target.get(key), expected, "bound target " + key)
    _same(
        shared._mapping(binding.get("run"), "bound run").get("lineage_id"),
        expectations.lineage_id,
        "bound lineage",
    )
    audit = shared._mapping(binding.get("audit"), "bound audit")
    _same(audit.get("output_kind"), contract.audit_kind, "bound output kind")
    names: set[str] = set()
    rows = audit.get("runtime_sources")
    sync = manifest.get("code_sync")
    if type(rows) is not list or type(sync) is not list:
        raise shared.QRSACSmokeAuditError("missing externally bound runtime closure")
    for raw in rows:
        row = shared._mapping(raw, "runtime row")
        _same(set(row), {"windows_relative", "sha256"}, "runtime row fields")
        normalized = str(row["windows_relative"]).replace("\\", "/")
        if (
            normalized in names
            or not normalized
            or ":" in normalized
            or Path(normalized).is_absolute()
            or ".." in normalized.split("/")
        ):
            raise shared.QRSACSmokeAuditError("duplicate/unsafe runtime dependency")
        names.add(normalized)
        matches = [
            entry
            for entry in sync
            if type(entry) is dict
            and str(entry.get("relative_path", "")).replace("\\", "/") == normalized
        ]
        if len(matches) != 1:
            raise shared.QRSACSmokeAuditError("runtime dependency missing/duplicated in sync")
        _same(set(matches[0]), {"relative_path", "sha256"}, "sync fields")
        _same(matches[0]["sha256"], row["sha256"], "trusted sync hash")
        _pin(root / normalized, row["sha256"], pins)
        _pin(runtime_root / normalized, row["sha256"], pins)
    if not names >= contract.required_runtime_sources:
        raise shared.QRSACSmokeAuditError("reference runtime closure omits required dependencies")
    for prefix, relative in (
        ("module", contract.module_relative), ("tool", contract.tool_relative)
    ):
        _same(
            str(audit.get(prefix + "_windows_relative", "")).replace("\\", "/"),
            relative,
            "bound audit entrypoint",
        )
        _same(audit.get(prefix + "_sha256"), pins[root / relative], "actual audit entrypoint hash")


def _initial(payload: Mapping[str, Any], bundle: DistributedMigrationBundle) -> None:
    _same(payload.get("schema_version"), 2, "initial FULL schema")
    _same(payload.get("kind"), "distributed_initial", "initial FULL kind")
    runtime = shared._mapping(payload.get("distributed_runtime"), "initial runtime")
    for key, expected in {
        "service_generation": 0,
        "actor_revision": 0,
        "transition_id": SOURCE_ENVIRONMENT_STEPS,
        "transition_sha256": SOURCE_TRANSITION_SHA256,
        "resume_parent_checkpoint_sha256": None,
    }.items():
        _same(runtime.get(key), expected, "initial runtime " + key)
    for component in ("counters", "achievements"):
        _same(
            state_digest(payload.get(component)),
            state_digest(bundle.migrated_checkpoint[component]),
            "initial inherited " + component,
        )
    _verify_target_truncation_installed_state(
        bundle=bundle,
        learner_state=shared._mapping(payload.get("learner"), "initial learner"),
        replay_state=shared._mapping(payload.get("replay"), "initial replay"),
        generator_state=runtime.get("learner_gpu_generator_state"),
        protected_state=shared._mapping(
            payload.get("protected_success_replay"), "initial protected"
        ),
        n_step_state=shared._mapping(payload.get("n_step_accumulator"), "initial nstep"),
        diagnostics=PolicyGuardDiagnostics.from_state_dict(runtime.get("policy_guard_diagnostics")),
    )
    for key, stream in (
        ("learner_gpu_rng_derivation", bundle.learner_gpu_rng),
        ("collector_action_rng_derivation", bundle.collector_action_rng),
    ):
        _same(
            state_digest(runtime.get(key)),
            state_digest(stream.to_state_dict()),
            "preserved stream provenance",
        )


def _gates(
    *,
    config: ProjectConfig,
    config_path: Path,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    expectations: shared.SmokeExpectations,
    ready: Mapping[str, Any],
    summary: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    final_payload: Mapping[str, Any],
    checkpoint_root: Path,
    pins: dict[Path, str],
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> dict[str, Any]:
    _assert_target_expectations(expectations, contract=contract)
    expected: Any
    value: Any
    schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": SOURCE_ENVIRONMENT_STEPS,
        "start_training_updates": SOURCE_TRAINING_UPDATES,
        "configured_relative_steps": [],
        "additional_relative_steps": list(contract.gates),
        "effective_relative_steps": list(contract.gates),
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    _same(list(config.checkpoint.evaluation_gate_relative_steps), [], "no config gate mutation")
    for payload in (ready, summary):
        _same(payload.get("evaluation_gate_schedule"), schedule, "actual full-gate schedule")
        _same(
            payload.get(contract.key),
            contract.declaration(config),
            "actual reference gate declaration",
        )
    gates = summary.get("evaluation_gates")
    if (
        type(gates) is not list
        or len(gates) != len(contract.gates)
        or len(steps) != contract.steps
    ):
        raise shared.QRSACSmokeAuditError("target validation requires its genuine full gates")
    source = bundle.migrated_checkpoint
    source_guard = source["learner"]["policy_guard"]
    source_diag = PolicyGuardDiagnostics.from_state_dict(
        source["distributed_runtime"]["policy_guard_diagnostics"]
    )
    proof: list[dict[str, Any]] = []
    for relative, raw in zip(contract.gates, gates, strict=True):
        gate = shared._mapping(raw, "reference gate")
        _same(
            set(gate),
            {
                "relative_environment_steps",
                "environment_steps",
                "training_updates",
                "path",
                "sha256",
                "bytes",
            },
            "gate fields",
        )
        env, updates = SOURCE_ENVIRONMENT_STEPS + relative, SOURCE_TRAINING_UPDATES + relative
        for key, value in {
            "relative_environment_steps": relative,
            "environment_steps": env,
            "training_updates": updates,
        }.items():
            _same(gate.get(key), value, "actual full gate counter")
        path = _path(gate.get("path"))
        shared._same(path.parent, checkpoint_root, "owned gate root")
        _same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "full gate filename",
        )
        _same(
            path.stat().st_size,
            shared._integer(gate.get("bytes"), "gate bytes", minimum=1),
            "full gate bytes",
        )
        _pin(path, gate.get("sha256"), pins)
        with shared._project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path,
                expected_checkpoint_sha256=pins[path],
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
                expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        for value, expected in (
            (loaded.environment_steps, env),
            (loaded.training_updates, updates),
            (loaded.transition_sha256, steps[relative - 1].content_sha256),
            (loaded.source_path, path),
            (loaded.source_sha256, pins[path]),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot"),
            (loaded.prior_service_generation, 0),
        ):
            shared._same(value, expected, "strict full gate identity/counters")
        payload = shared._mapping(loaded.payload, "full gate payload")
        _same(payload.get("kind"), "distributed_evaluation_gate", "nonresumable full gate")
        _same(payload.get("schema_version"), 2, "gate schema")
        for name in (
            "actor",
            "actor_optimizer",
            "critic",
            "critic_optimizer",
            "target_critic",
            "log_alpha",
            "alpha_optimizer",
        ):
            shared._tensor_tree_audit(payload["learner"].get(name), "gate finite " + name)
        runtime = shared._mapping(payload.get("distributed_runtime"), "gate runtime")
        _same(runtime.get("resume_eligible"), False, "gate never resume-authorized")
        guard = payload["learner"]["policy_guard"]
        for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            _same(
                state_digest(guard.get(key)),
                state_digest(source_guard.get(key)),
                "unchanged inherited guard",
            )
        attempts = shared._audit_exploration_guard_counters(
            learner=PolicyGuardDiagnostics.from_state_dict(
                runtime.get("policy_guard_diagnostics")
            ).to_snapshot_fields(),
            source=source_diag,
            scheduled_attempts=relative // 4,
            new_steps=relative,
            maximum_step_kl=0.001,
        )
        if relative == contract.steps:
            for key in ("learner", "counters"):
                _same(
                    state_digest(payload.get(key)),
                    state_digest(final_payload.get(key)),
                    "final gate exact learner/counters",
                )
            _same(
                state_digest(runtime.get("learner_gpu_generator_state")),
                state_digest(final_payload["distributed_runtime"]["learner_gpu_generator_state"]),
                "final gate exact update RNG",
            )
        proof.append({**gate, "actor_attempt_audit": attempts, "resume_eligible": False})
    return {
        "relative_steps": list(contract.gates),
        "gates": proof,
        "full_learner_counters_update_rng_match_final": True,
        "replay_nstep_core_clean_tail_equality_claimed": False,
    }


def _records(
    records: Sequence[TransitionRecord],
    steps: Sequence[shared.StepEvidence],
    *,
    source_replay: Mapping[str, Any],
    final_replay: Mapping[str, Any],
    contract: _TargetValidationContract = _LEARNING_CONTRACT,
) -> dict[str, Any]:
    expected: Any
    if len(records) != contract.steps or len(steps) != contract.steps:
        raise shared.QRSACSmokeAuditError("target audit requires all retained bodies/events")
    finishes: list[int] = []
    for record, step in zip(records, steps, strict=True):
        for actual, expected in (
            (record.schema_version, 2),
            (record.transition_id, step.transition_id),
            (record.content_sha256, step.content_sha256),
            (record.previous_transition_sha256, step.previous_sha256),
            (record.collector.episodes_started, step.episode),
            (record.replay_action, step.replay_action),
            (record.reward, step.reward),
            (record.reward_components, step.reward_components),
            (record.terminated, step.terminated),
            (record.truncated, step.truncated),
            (record.terminal_reason, step.reason),
        ):
            shared._same(actual, expected, "authenticated body/event coupling")
        if len(record.observation) != 106 or len(record.next_observation) != 106:
            raise shared.QRSACSmokeAuditError("reference full body changed106 observation width")
        if record.episode_finish_time_ms is not None:
            finishes.append(record.episode_finish_time_ms)
    if not finishes:
        raise shared.QRSACSmokeAuditError("reference validation requires actual successful finish")
    indices = shared._new_replay_indices(source_replay, contract.steps)
    size = min(int(source_replay["capacity"]), int(source_replay["size"]) + contract.steps)
    data = shared._mapping(final_replay.get("data"), "actual retained106 replay")
    for offset, (index, horizon) in enumerate(
        zip(indices, shared._expected_n_step_rows(steps, gamma=1.0, n_step=5), strict=True)
    ):
        for name, expected in (
            ("observations", records[offset].observation),
            ("next_observations", records[offset + horizon[3] - 1].next_observation),
        ):
            array = np.asarray(data.get(name))
            if (
                array.dtype != np.float32
                or array.shape != (size, 106)
                or not np.array_equal(array[index], np.asarray(expected, np.float32))
            ):
                raise shared.QRSACSmokeAuditError(
                    "n-step full observations differ from authenticated bodies"
                )
    return {
        "full_records": contract.steps,
        "observation_dim": 106,
        "required_schema_version": 2,
        "authoritative_current_episode_finish_times_ms": finishes,
        "run_best_not_used_as_terminal_time": True,
        "nstep_body_observations_verified": True,
    }


def _finish_custody(
    records: Sequence[TransitionRecord],
    *,
    source: Mapping[str, Any],
    final: Mapping[str, Any],
    events_path: Path,
) -> None:
    first, last = records[0], records[-1]
    for name, increment in (
        ("environment_steps", 1),
        ("episodes_started", 1),
        ("automatic_resets", 1),
        ("episodes_completed", int(first.terminated or first.truncated)),
        ("finishes", int(first.episode_finish_time_ms is not None)),
    ):
        _same(
            getattr(first.collector, name),
            source["counters"][name] + increment,
            "first authenticated inherited counter " + name,
        )
        _same(getattr(last.collector, name), final["counters"][name], "final watermark " + name)
    events: dict[int, Mapping[str, Any]] = {}
    for event in shared._EventFileSequence(events_path):
        if event.get("event") == "episode":
            key = shared._integer(event.get("step"), "terminal event id", minimum=1)
            if key in events:
                raise shared.QRSACSmokeAuditError("duplicate authoritative terminal event")
            events[key] = shared._mapping(event.get("metrics"), "terminal metrics")
    recovered_finish = False
    best = source["achievements"]["best_finish_time_ms"]
    for record in records:
        if record.episode_finish_time_ms is not None:
            best = (
                record.episode_finish_time_ms
                if best is None
                else min(best, record.episode_finish_time_ms)
            )
        _same(record.collector.best_finish_time_ms, best, "run-best is separate from current time")
        if record.terminated or record.truncated:
            _same(
                events.get(record.transition_id, {}).get("finish_time_ms"),
                record.episode_finish_time_ms,
                "authenticated actual episode finish time, never run-best",
            )
            if record.transition_id not in events:
                raise shared.QRSACSmokeAuditError("terminal body lacks episode event")
            recovered_finish |= record.episode_finish_time_ms is not None and record is not last
    _same(
        last.collector.best_finish_time_ms,
        final["achievements"]["best_finish_time_ms"],
        "final inherited/new run-best",
    )
    if not recovered_finish:
        raise shared.QRSACSmokeAuditError("reference validation requires finish then recovery")


def audit_qrsac_target_truncation_learning_validation(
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
    expectations: TargetTruncationLearningExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
) -> dict[str, Any]:
    return _audit_target_validation(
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
        contract=_LEARNING_CONTRACT,
    )


def _audit_target_validation(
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
    expectations: shared.SmokeExpectations,
    required_transition_schema_version: int,
    required_recovery_evidence_schema_version: int,
    contract: _TargetValidationContract,
) -> dict[str, Any]:
    expected: Any
    _assert_target_expectations(expectations, contract=contract)
    _same(required_transition_schema_version, 2, "explicit required transition2")
    _same(required_recovery_evidence_schema_version, 2, "explicit required recovery2")
    _same(expected_config_sha256, TARGET_CONFIG_SHA256, "compiled target config")
    shared._sha256_text(expected_bundle_sha256, "external target-truncation bundle SHA")
    shared._sha256_text(expected_migration_report_sha256, "external target-truncation report SHA")
    (
        config_path,
        bundle_path,
        migration_report_path,
        production_binding_path,
        collector_root,
        learner_root,
        launch_manifest_path,
    ) = (
        path.expanduser().resolve()
        for path in (
            config_path,
            bundle_path,
            migration_report_path,
            production_binding_path,
            collector_root,
            learner_root,
            launch_manifest_path,
        )
    )
    pins: dict[Path, str] = {}
    for path, digest in (
        (config_path, expected_config_sha256),
        (bundle_path, expected_bundle_sha256),
        (migration_report_path, expected_migration_report_sha256),
        (production_binding_path, expected_binding_sha256),
        (launch_manifest_path, expected_launch_manifest_sha256),
    ):
        _pin(path, digest, pins)
    config = load_config(config_path)
    _same(config_path.name, TARGET_CONFIG_NAME, "target config filename")
    _audit_target_algorithm(config)
    manifest, binding = _json(launch_manifest_path), _json(production_binding_path)
    _terminal(
        manifest,
        expectations=expectations,
        config=config,
        bundle_sha=expected_bundle_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        contract=contract,
    )
    _binding(
        binding,
        manifest,
        binding_path=production_binding_path,
        binding_sha=expected_binding_sha256,
        config_path=config_path,
        bundle_path=bundle_path,
        bundle_sha=expected_bundle_sha256,
        report_path=migration_report_path,
        report_sha=expected_migration_report_sha256,
        expectations=expectations,
        pins=pins,
        contract=contract,
    )
    bundle = load_migration_bundle(
        bundle_path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    _audit_target_report(
        _json(migration_report_path),
        bundle=bundle,
        config_sha256=expected_config_sha256,
        bundle_sha256=expected_bundle_sha256,
        expectations=expectations,
        contract=contract,
    )
    migrated = bundle.migrated_checkpoint
    verify_source_collector_rng(project_root=_root())
    summaries: dict[str, dict[str, Any]] = {}
    evidence = shared._mapping(manifest.get("terminal_evidence"), "external terminal custody")
    _same(
        set(evidence),
        {
            "collector_summary_path",
            "collector_summary_sha256",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
            "learner_ready_path_wsl",
            "learner_ready_sha256",
        },
        "terminal evidence fields",
    )
    for role, path, path_field, hash_field in (
        (
            "collector",
            collector_root / "collector-summary.json",
            "collector_summary_path",
            "collector_summary_sha256",
        ),
        (
            "learner",
            learner_root / "summary.json",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
        ),
        ("ready", learner_root / "ready.json", "learner_ready_path_wsl", "learner_ready_sha256"),
    ):
        shared._same(_path(evidence.get(path_field)), path, "owned terminal evidence path")
        _pin(path, evidence.get(hash_field), pins)
        summaries[role] = _json(path)
        if contract.foreign_declarations & set(summaries[role]):
            raise shared.QRSACSmokeAuditError("foreign learner/collector declaration")
        _same(
            summaries[role].get(contract.key),
            contract.declaration(config),
            "exact actual mode declaration",
        )
    ready, summary, collector = (summaries[role] for role in ("ready", "learner", "collector"))
    watermark = shared._mapping(ready.get("initial_checkpoint"), "trusted initial watermark")
    checkpoint_root = learner_root / "checkpoints"
    initial_path = checkpoint_root / str(watermark.get("checkpoint_filename", ""))
    if initial_path.parent != checkpoint_root or not initial_path.name.endswith("-initial.pt"):
        raise shared.QRSACSmokeAuditError("initial checkpoint ownership invalid")
    _pin(initial_path, watermark.get("checkpoint_sha256"), pins)
    initial = shared._mapping(
        _torch().load(initial_path, map_location="cpu", weights_only=False), "trusted full initial"
    )
    _pin(initial_path, pins[initial_path], {})
    _initial(initial, bundle)
    # Each private window admits only its exact typed contract and unchanged migration.
    base = shared._audit_qrsac_live_window(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        expectations=expectations,
        expected_branch_kind=TARGET_TRUNCATION_BRANCH_KIND,
        window_kind=contract.window_kind,
    )
    events = collector_root / "collector-metrics/events.jsonl"
    _pin(events, base["event_and_transition_chain"]["events_jsonl_sha256"], pins)
    steps, event_audit = shared._read_event_evidence(
        events,
        expectations=expectations,
        replay_action_semantics="requested_command_v2",
        exact_reset_accounting=True,
        require_rich_input=True,
    )
    final_chain = str(event_audit["last_transition_sha256"])
    stop = shared._mapping(summary.get("stop_checkpoint"), "clean final")
    final_path = _path(stop.get("path"))
    if final_path.parent != checkpoint_root or not final_path.name.endswith("-final.pt"):
        raise shared.QRSACSmokeAuditError("final checkpoint ownership invalid")
    _pin(final_path, stop.get("sha256"), pins)
    terminal_stop = shared._mapping(manifest.get("stop_checkpoint"), "terminal final")
    shared._same(_path(terminal_stop.get("path_wsl")), final_path, "terminal exact final path")
    _same(terminal_stop.get("sha256"), pins[final_path], "terminal exact final SHA")
    with shared._project_working_directory(config_path):
        loaded = load_distributed_resume_checkpoint(
            final_path,
            expected_checkpoint_sha256=pins[final_path],
            config=config,
            bundle=bundle,
            bundle_path=bundle_path,
            expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
            expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
            run_id=expectations.run_id,
            lineage_id=expectations.lineage_id,
        )
    final_payload = loaded.payload
    _same(loaded.prior_service_generation, 0, "fresh target service generation")
    for name in (
        "actor",
        "actor_optimizer",
        "critic",
        "critic_optimizer",
        "target_critic",
        "log_alpha",
        "alpha_optimizer",
    ):
        shared._tensor_tree_audit(final_payload["learner"].get(name), "final finite " + name)
    guard = final_payload["learner"]["policy_guard"]
    if state_digest(final_payload["learner"]["critic_optimizer"]) == state_digest(
        migrated["learner"]["critic_optimizer"]
    ):
        raise shared.QRSACSmokeAuditError("reference critic Adam state did not learn")
    for name in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
        _same(
            state_digest(guard.get(name)),
            state_digest(migrated["learner"]["policy_guard"].get(name)),
            "unchanged original fixed guard",
        )
    boundaries = independent._audit_independent_episode_boundaries(
        events_path=events,
        steps=steps,
        source_counters=migrated["counters"],
        final_counters=final_payload["counters"],
        required_recovery_evidence_schema_version=2,
    )
    bodies: list[tuple[TransitionRecord, ...]] = []
    retained: dict[str, Any] = {}
    for role, journal_root, payloads in (
        ("collector", collector_root / "spool", (collector,)),
        ("learner", learner_root / "journal", (ready, summary)),
    ):
        manifest_path = journal_root / "transition-log-manifest.json"
        _pin(manifest_path, shared.file_sha256(manifest_path), pins)
        hello = SessionHello.from_payload(_json(manifest_path)["hello"])
        for field, expected in {
            "role": role,
            "run_id": expectations.run_id,
            "lineage_id": expectations.lineage_id,
            "continuation_identity_sha256": TARGET_IDENTITY_SHA256,
            "parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        }.items():
            _same(getattr(hello, field), expected, "retention hello identity")
        if contract is _MIDPOINT_CONTRACT:
            from tmrl_speedrun.bounded_transition_audit import (
                TARGET_TRUNCATION_MIDPOINT_AUDIT_METADATA_FILENAME,
                TargetTruncationMidpointTransitionAuditPolicy,
                verify_target_truncation_midpoint_transition_audit,
            )

            retention_policy: (
                TargetTruncationLearningTransitionAuditPolicy
                | TargetTruncationMidpointTransitionAuditPolicy
            ) = TargetTruncationMidpointTransitionAuditPolicy()
            metadata_filename = TARGET_TRUNCATION_MIDPOINT_AUDIT_METADATA_FILENAME
            verify_retention = verify_target_truncation_midpoint_transition_audit
        else:
            retention_policy = TargetTruncationLearningTransitionAuditPolicy()
            metadata_filename = TARGET_TRUNCATION_AUDIT_METADATA_FILENAME
            verify_retention = verify_target_truncation_learning_transition_audit
        retention_policy.validate_hello(hello, SOURCE_TRANSITION_SHA256)
        metadata_sha: str | None = None
        for payload in payloads:
            _same(
                payload.get("bounded_transition_audit"),
                retention_policy.declaration(hello),
                "whole typed retention declaration",
            )
            metadata = shared._mapping(
                payload.get("bounded_transition_audit_metadata"), "retention metadata"
            )
            _same(set(metadata), {"filename", "role", "sha256"}, "retention metadata keys")
            _same(
                metadata.get("filename"), metadata_filename, "versioned retention metadata"
            )
            _same(metadata.get("role"), role, "retention role")
            digest = shared._sha256_text(metadata.get("sha256"), "retention metadata SHA")
            if metadata_sha is not None:
                _same(digest, metadata_sha, "unchanged retention metadata")
            metadata_sha = digest
        assert metadata_sha is not None
        verified = verify_retention(
            journal_root,
            expected_hello=hello,
            expected_metadata_sha256=metadata_sha,
            expected_final_transition_sha256=final_chain,
            require_complete=True,
        )
        bodies.append(verified.records)
        retained[role] = verified.report
        _pin(journal_root / metadata_filename, metadata_sha, pins)
        for entry in verified.report["generations"]:
            _pin(journal_root / entry["filename"], entry["sha256"], pins)
    _same(
        [record.to_payload() for record in bodies[0]],
        [record.to_payload() for record in bodies[1]],
        "both full authenticated streams identical",
    )
    raw = _records(
        bodies[0], steps, source_replay=migrated["replay"], final_replay=final_payload["replay"],
        contract=contract,
    )
    _finish_custody(bodies[0], source=migrated, final=final_payload, events_path=events)
    gates = _gates(
        config=config,
        config_path=config_path,
        bundle=bundle,
        bundle_path=bundle_path,
        expectations=expectations,
        ready=ready,
        summary=summary,
        steps=steps,
        final_payload=final_payload,
        checkpoint_root=checkpoint_root,
        pins=pins,
        contract=contract,
    )
    stream = bundle.collector_action_rng
    store = CollectorRNGStateStore(
        collector_root / "collector-rng",
        bundle_sha256=expected_bundle_sha256,
        identity_sha256=TARGET_IDENTITY_SHA256,
        parent_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        rng_derivation_sha256=stream.derivation_sha256,
        rng_reference_state_sha256=stream.reference_cpu_state_sha256,
        rng_target_state_semantics=stream.target_state_semantics,
        migration_kind=TARGET_TRUNCATION_BRANCH_KIND,
        read_only=True,
    )
    restored = store.restore_into(_torch().Generator(device="cpu"))
    if restored is None or restored.sample_counter < SOURCE_COLLECTOR_SAMPLES + contract.steps:
        raise shared.QRSACSmokeAuditError("collector RNG lost inherited or rejected draws")
    _same(
        restored.sample_counter,
        shared._mapping(collector.get("collector_policy"), "samples").get("sample_count"),
        "exact committed samples",
    )
    for path in store.root.iterdir():
        _pin(path, shared.file_sha256(path), pins)
    safety_path = collector_root / "windows-runtime-safety.json"
    _pin(safety_path, shared.file_sha256(safety_path), pins)
    safety = _json(safety_path)
    for key, expected in {
        "schema_version": 1,
        "kind": "tmrl_windows_runtime_safety",
        "status": "cleared",
        "error": None,
        "keep_awake_active": False,
        "requested_flags": 0x80000003,
        "clear_flags": 0x80000000,
    }.items():
        _same(safety.get(key), expected, "keep-awake safety " + key)
    shared._integer(safety.get("owner_thread_id"), "same owner thread", minimum=1)
    shared._integer(safety.get("previous_execution_state"), "successful keep-awake call", minimum=1)
    preflight = shared._mapping(safety.get("unattended_preflight"), "unattended blockers")
    _same(preflight.get("ok"), True, "successful blockers preflight")
    _same(preflight.get("blockers"), [], "no unattended blockers")
    verify_source_collector_rng(project_root=_root())
    for path, digest in pins.items():
        _pin(path, digest, {})
    base.update(
        {
            "kind": contract.audit_kind,
            "production_mode": contract.mode,
            "nonpromotable": True,
            "continuation_authorized": False,
            "required_transition_schema_version": 2,
            "required_recovery_evidence_schema_version": 2,
            contract.key: contract.declaration(config),
            "initial_full_learning_state_preserved": True,
            "episode_boundaries": boundaries,
            "retained_transition_audit": retained,
            "authenticated_record_content": raw,
            "collector_rng": asdict(restored),
            "keep_awake": {"activated_successfully": True, "cleared": True},
            "policy_speed_improvement_claimed": False,
        }
    )
    base["checkpoints"].update(
        {
            "final_path": str(final_path),
            "evaluation_gates": gates,
            "checkpoint_not_authorized_for_continuation_or_promotion": True,
        }
    )
    base["immutable_inputs"].update(
        {
            str(path): {"sha256_before": digest, "sha256_after": digest, "unchanged": True}
            for path, digest in pins.items()
        }
    )
    return base
