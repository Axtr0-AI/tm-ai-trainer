"""A fixed, versioned 2,000-transition full-resume diagnostic, never a smoke/promotion."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Final

from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    load_distributed_evaluation_checkpoint,
)
from tmrl_speedrun.distributed_migration import DistributedMigrationBundle, state_digest
from tmrl_speedrun.qrsac_independent_pedals_migration import (
    SOURCE_CHECKPOINT_SHA256,
    TARGET_CONFIG_SHA256,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
)

LEARNING_DOSE_AUDIT_KIND = "qrsac_independent_pedals_learning_dose_probe_audit_v1"
LEARNING_DOSE_WINDOW_KIND: Final = "independent_pedals_learning_dose_probe_v1"
PROBE_STARTING_CHECKPOINT_SHA256: Final = (
    "5442c369711ecd0353a97ea859430927457687095ee56e3846e9732b2bff39f7"
)
PROBE_STARTING_ENVIRONMENT_STEPS: Final = 1_255_477
PROBE_STARTING_TRAINING_UPDATES: Final = 1_255_445
PROBE_STARTING_TRANSITION_SHA256: Final = (
    "ef1d3cba8988987bacca91e927b7dc941caee4b55bfffecdc8b3d85e97040f3d"
)


def learning_dose_declaration() -> dict[str, Any]:
    """Return a fresh declaration: FULL resume describes the starting source only."""

    return {
        "schema_version": 1,
        "kind": "qrsac_independent_pedals_learning_dose_probe_v1",
        "mode": "LearningDoseProbe",
        "new_transitions": 2000,
        "additional_evaluation_gate_relative_steps": [1000, 2000],
        "actor_freeze_restart": False,
        "starting_source_kind": "audited_full_resume_checkpoint",
        "final_checkpoint_resume_requires_clean_stop_and_audit": True,
    }


@dataclass(frozen=True, slots=True)
class LearningDoseExpectations(shared.SmokeExpectations):
    """Explicit specialization; the unchanged SmokeExpectations still rejects 2,000."""

    new_steps: int = 2000

    def __post_init__(self) -> None:
        for name, value in (("run_id", self.run_id), ("lineage_id", self.lineage_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"learning-dose {name} must be a nonempty string")
        for name, value in (
            ("identity", self.identity_sha256),
            ("parent", self.parent_sha256),
            ("chain anchor", self.chain_anchor_sha256),
        ):
            _strict_sha(value, name)
        for name, counter in (
            ("starting_environment_steps", self.starting_environment_steps),
            ("starting_training_updates", self.starting_training_updates),
        ):
            shared._integer(counter, f"learning-dose {name}")
        if shared._integer(self.new_steps, "learning-dose budget") != 2000:
            raise ValueError("LearningDoseProbe v1 requires exactly 2000 transitions")


def _strict_sha(value: Any, context: str) -> str:
    digest = shared._sha256_text(value, context)
    if digest != value:
        raise shared.QRSACSmokeAuditError(f"learning-dose {context} must be lowercase SHA-256")
    return digest


def _assert_probe_source(
    expectations: shared.SmokeExpectations,
    starting_checkpoint_sha256: str,
) -> None:
    if type(expectations) is not LearningDoseExpectations or (
        isinstance(expectations.new_steps, bool)
        or not isinstance(expectations.new_steps, int)
        or expectations.new_steps != 2000
        or expectations.identity_sha256 != TARGET_IDENTITY_SHA256
        or expectations.parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expectations.lineage_id != TARGET_LINEAGE_ID
        or expectations.starting_environment_steps != PROBE_STARTING_ENVIRONMENT_STEPS
        or expectations.starting_training_updates != PROBE_STARTING_TRAINING_UPDATES
        or expectations.chain_anchor_sha256 != PROBE_STARTING_TRANSITION_SHA256
        or starting_checkpoint_sha256 != PROBE_STARTING_CHECKPOINT_SHA256
    ):
        raise shared.QRSACSmokeAuditError("learning-dose v1 fixed full-resume source mismatch")


def _check_declaration(raw: Any, context: str) -> None:
    value = shared._mapping(raw, context)
    expected = learning_dose_declaration()
    shared._same(set(value), set(expected), f"{context} fields")
    for key in ("schema_version", "new_transitions"):
        shared._integer(value[key], f"{context} {key}")
    for key in ("actor_freeze_restart", "final_checkpoint_resume_requires_clean_stop_and_audit"):
        shared._boolean(value[key], f"{context} {key}")
    steps = value["additional_evaluation_gate_relative_steps"]
    if not isinstance(steps, list):
        raise shared.QRSACSmokeAuditError(f"{context} steps must be a list")
    for step in steps:
        shared._integer(step, f"{context} additional step", minimum=1)
    shared._same(value, expected, context)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise shared.QRSACSmokeAuditError(f"learning-dose JSON duplicates {key!r}")
        result[key] = value
    return result


def _load_new_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=shared._reject_json_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise shared.QRSACSmokeAuditError(f"could not read learning-dose manifest: {exc}") from exc
    return shared._mapping(value, "learning-dose terminal manifest")


def _audit_terminal_manifest(
    manifest: Mapping[str, Any],
    *,
    expectations: LearningDoseExpectations,
    config_sha256: str,
    bundle_sha256: str,
    starting_checkpoint_sha256: str,
    starting_checkpoint_path: Path,
    collector_root: Path,
    learner_root: Path,
) -> dict[str, Any]:
    _check_declaration(manifest.get("learning_dose_probe"), "terminal probe declaration")
    values: tuple[tuple[str, Any], ...] = (
        ("schema_version", 1),
        ("status", "clean_stop_pending_learning_dose_audit"),
        ("profile", "qrsac_nstep5_learningdoseprobe"),
        ("algorithm", "qrsac"),
        ("n_step", 5),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("promotable", False),
        ("resume_eligible", False),
        ("continuation_authorized", False),
        ("unbounded", False),
        ("collection_mode", "bounded"),
        ("steps", 2000),
        ("actual_run_steps", 2000),
        ("stop_reason", "max_environment_steps"),
        ("run_id", expectations.run_id),
        ("lineage_id", expectations.lineage_id),
        ("source_environment_steps", expectations.starting_environment_steps),
        ("source_training_updates", expectations.starting_training_updates),
        ("source_transition_sha256", expectations.chain_anchor_sha256),
        ("next_transition_id", expectations.starting_environment_steps + 1),
        ("final_environment_steps", expectations.ending_environment_steps),
        ("final_training_updates", expectations.ending_training_updates),
        ("config_sha256", config_sha256),
        ("bundle_sha256", bundle_sha256),
        ("continuation_identity_sha256", expectations.identity_sha256),
    )
    for key, expected in values:
        actual = manifest.get(key)
        if isinstance(expected, bool):
            actual = shared._boolean(actual, f"terminal {key}")
        elif isinstance(expected, int):
            actual = shared._integer(actual, f"terminal {key}")
        shared._same(actual, expected, f"terminal {key}")
    resume = shared._mapping(manifest.get("resume"), "terminal full source")
    shared._same(
        shared._boolean(resume.get("enabled"), "terminal resume enabled"),
        True,
        "terminal full source enabled",
    )
    shared._same(
        resume.get("checkpoint_sha256"), starting_checkpoint_sha256, "terminal full source SHA-256"
    )
    checkpoint_raw = resume.get("checkpoint_wsl")
    if not isinstance(checkpoint_raw, str) or not checkpoint_raw:
        raise shared.QRSACSmokeAuditError("terminal full source path is missing")
    shared._same(
        shared._actor_control_gate_path(checkpoint_raw, starting_checkpoint_path.parent),
        starting_checkpoint_path,
        "terminal full starting source path",
    )
    roots = shared._mapping(manifest.get("roots"), "terminal roots")
    for key, expected_path in (
        ("collector_windows", collector_root),
        ("learner_wsl", learner_root),
    ):
        raw = roots.get(key)
        if not isinstance(raw, str) or not raw:
            raise shared.QRSACSmokeAuditError(f"terminal {key} is not a path")
        # The auditor executes in WSL, while the collector is declared with its Windows path.
        if key == "collector_windows":
            expected_path = _collector_root_path(raw)
            shared._same(expected_path, collector_root, "terminal collector root")
        else:
            shared._same(Path(raw).expanduser().resolve(), expected_path, "terminal learner root")
    return shared._mapping(manifest.get("stop_checkpoint"), "terminal stop checkpoint")


def _collector_root_path(raw: str) -> Path:
    candidate = PureWindowsPath(raw)
    if (
        not candidate.is_absolute()
        or len(candidate.drive) != 2
        or candidate.drive[1] != ":"
        or not candidate.drive[0].isalpha()
        or ".." in candidate.parts
    ):
        raise shared.QRSACSmokeAuditError("terminal collector path must be an absolute drive path")
    if os.name != "nt":
        return Path("/mnt", candidate.drive[0].lower(), *candidate.parts[1:]).resolve()
    return Path(raw).resolve()


def _terminal_evidence_pins(
    manifest: Mapping[str, Any],
    *,
    collector_root: Path,
    learner_root: Path,
) -> dict[str, tuple[Path, str]]:
    evidence = shared._mapping(manifest.get("terminal_evidence"), "dose terminal evidence")
    shared._same(
        set(evidence),
        {
            "collector_summary_path",
            "collector_summary_sha256",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
        },
        "dose terminal evidence fields",
    )
    pins: dict[str, tuple[Path, str]] = {}
    for role, path_key, sha_key, root, filename in (
        (
            "collector",
            "collector_summary_path",
            "collector_summary_sha256",
            collector_root,
            "collector-summary.json",
        ),
        (
            "learner",
            "learner_summary_path_wsl",
            "learner_summary_sha256",
            learner_root,
            "summary.json",
        ),
    ):
        raw = evidence[path_key]
        if not isinstance(raw, str) or not raw:
            raise shared.QRSACSmokeAuditError("dose terminal summary path missing")
        path = (
            _collector_root_path(raw)
            if role == "collector"
            else shared._actor_control_gate_path(raw, root)
        )
        shared._same(path, root / filename, f"dose exact {role} summary path")
        sha = _strict_sha(evidence[sha_key], f"{role} terminal summary SHA-256")
        shared._same(shared.file_sha256(path), sha, f"dose {role} summary terminal pin")
        pins[f"learning_dose_{role}_summary"] = (path, sha)
    return pins


def _audit_learning_dose_evaluation_gates(
    *,
    config_path: Path,
    config: ProjectConfig,
    bundle: DistributedMigrationBundle,
    bundle_path: Path,
    bundle_sha256: str,
    checkpoint_root: Path,
    learner_summary: Mapping[str, Any],
    ready: Mapping[str, Any],
    source_payload: Mapping[str, Any],
    final_payload: Mapping[str, Any],
    steps: Sequence[shared.StepEvidence],
    expectations: shared.SmokeExpectations,
    source_diagnostics: PolicyGuardDiagnostics,
    freeze_boundary: int,
) -> tuple[dict[str, Any], dict[str, Path], dict[str, str]]:
    if type(expectations) is not LearningDoseExpectations:
        raise shared.QRSACSmokeAuditError("learning-dose gate expectations have wrong version")
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("learning-dose guard missing")
    expected_schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": expectations.starting_environment_steps,
        "start_training_updates": expectations.starting_training_updates,
        "configured_relative_steps": [],
        "additional_relative_steps": [1000, 2000],
        "effective_relative_steps": [1000, 2000],
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    shared._same(config.checkpoint.evaluation_gate_relative_steps, (), "dose configured gates")
    for role, payload in (("ready", ready), ("summary", learner_summary)):
        _check_declaration(payload.get("learning_dose_probe"), f"learner {role} probe declaration")
        schedule = shared._mapping(payload.get("evaluation_gate_schedule"), f"{role} gate schedule")
        shared._same(set(schedule), set(expected_schedule), f"{role} gate schedule fields")
        for key in ("schema_version", "start_environment_steps", "start_training_updates"):
            shared._integer(schedule.get(key), f"{role} schedule {key}")
        for key in ("full_state", "resume_eligible", "training_config_changed"):
            shared._boolean(schedule.get(key), f"{role} schedule {key}")
        for key in (
            "configured_relative_steps",
            "additional_relative_steps",
            "effective_relative_steps",
        ):
            raw = schedule.get(key)
            if not isinstance(raw, list):
                raise shared.QRSACSmokeAuditError(f"{role} schedule {key} must be a list")
            for relative in raw:
                shared._integer(relative, f"{role} schedule relative step")
        shared._same(schedule, expected_schedule, f"{role} real gate schedule")
    gates = learner_summary.get("evaluation_gates")
    if not isinstance(gates, list) or len(gates) != 2 or len(steps) != 2000:
        raise shared.QRSACSmokeAuditError("dose requires exactly 1000/2000 gates and 2000 rows")
    reference = shared._mapping(source_payload.get("learner"), "dose source learner")
    final_learner = shared._mapping(final_payload.get("learner"), "dose final learner")
    reference_guard = shared._mapping(reference.get("policy_guard"), "dose source guard")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    proofs: list[dict[str, Any]] = []
    expected: Any
    for relative, raw in zip((1000, 2000), gates, strict=True):
        gate = shared._mapping(raw, "dose evaluation gate")
        shared._same(
            set(gate),
            {
                "relative_environment_steps",
                "environment_steps",
                "training_updates",
                "path",
                "sha256",
                "bytes",
            },
            "dose gate metadata fields",
        )
        env = expectations.starting_environment_steps + relative
        updates = expectations.starting_training_updates + relative
        for key, expected in (
            ("relative_environment_steps", relative),
            ("environment_steps", env),
            ("training_updates", updates),
        ):
            shared._same(
                shared._integer(gate[key], f"dose gate {key}"),
                expected,
                f"dose gate {relative} {key}",
            )
        if not isinstance(gate["path"], str) or not gate["path"]:
            raise shared.QRSACSmokeAuditError("dose gate path is invalid")
        path = shared._actor_control_gate_path(gate["path"], checkpoint_root)
        if path.parent != checkpoint_root or path in paths.values():
            raise shared.QRSACSmokeAuditError("dose gate path is duplicated or outside checkpoints")
        shared._same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "dose gate real filename",
        )
        shared._same(
            path.stat().st_size,
            shared._integer(gate["bytes"], "dose gate bytes", minimum=1),
            "dose gate byte count",
        )
        digest = _strict_sha(gate["sha256"], "gate SHA-256")
        shared._same(shared.file_sha256(path), digest, "dose gate SHA-256")
        with shared._project_working_directory(config_path):
            loaded = load_distributed_evaluation_checkpoint(
                path,
                expected_checkpoint_sha256=digest,
                config=config,
                bundle=bundle,
                bundle_path=bundle_path,
                expected_parent_sha256=expectations.parent_sha256,
                expected_distributed_identity_sha256=expectations.identity_sha256,
                run_id=expectations.run_id,
                lineage_id=expectations.lineage_id,
            )
        chain = steps[relative - 1].content_sha256
        for actual, expected, context in (
            (loaded.source_sha256, digest, "source SHA"),
            (loaded.source_path, path, "source path"),
            (loaded.environment_steps, env, "environment steps"),
            (loaded.training_updates, updates, "training updates"),
            (loaded.transition_sha256, chain, "authenticated chain"),
            (loaded.clean_stop_reason, "evaluation_gate_snapshot", "nonresumable kind"),
        ):
            shared._same(actual, expected, f"dose gate {relative} {context}")
        payload = shared._mapping(loaded.payload, "dose gate full payload")
        shared._same(payload.get("schema_version"), 2, "dose gate payload schema")
        shared._same(payload.get("kind"), "distributed_evaluation_gate", "dose gate payload kind")
        runtime = shared._mapping(payload.get("distributed_runtime"), "dose gate runtime")
        shared._same(
            shared._boolean(runtime.get("resume_eligible"), "dose gate eligibility"),
            False,
            "dose gate is never a resume source",
        )
        learner = shared._mapping(payload.get("learner"), "dose gate full learner")
        guard = shared._mapping(learner.get("policy_guard"), "dose gate guard")
        for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            shared._same(
                state_digest(guard.get(key)),
                state_digest(reference_guard.get(key)),
                f"dose gate unchanged guard {key}",
            )
        due = shared._actor_updates_in_window(
            starting_updates=expectations.starting_training_updates,
            ending_updates=updates,
            freeze_boundary=freeze_boundary,
            interval=4,
        )
        shared._same(due, relative // 4, "dose gate original scheduled actor attempts")
        diagnostics = PolicyGuardDiagnostics.from_state_dict(
            runtime.get("policy_guard_diagnostics")
        )
        attempts = shared._audit_exploration_guard_counters(
            learner=diagnostics.to_snapshot_fields(),
            source=source_diagnostics,
            scheduled_attempts=due,
            new_steps=relative,
            maximum_step_kl=config.algorithm.max_actor_step_kl or 0.0,
        )
        if relative == 2000:
            shared._same(
                state_digest(learner),
                state_digest(final_learner),
                "dose final gate exact full learner state",
            )
            shared._same(
                state_digest(payload.get("counters")),
                state_digest(final_payload.get("counters")),
                "dose final gate counters",
            )
        key = f"learning_dose_gate_{relative:06d}"
        paths[key], hashes[key] = path, digest
        proofs.append(
            {
                **gate,
                "strict_play_only_loader": True,
                "full_state": True,
                "resume_eligible": False,
                "transition_sha256": chain,
                "actor_attempt_audit": attempts,
            }
        )
    return (
        {
            "schema_version": 1,
            "kind": "learning_dose_full_evaluation_gates_v1",
            "relative_steps": [1000, 2000],
            "gates": proofs,
            "final_gate_learner_matches_final_checkpoint": True,
        },
        paths,
        hashes,
    )


def audit_qrsac_independent_pedals_learning_dose(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: LearningDoseExpectations,
    starting_checkpoint_path: Path,
    expected_starting_checkpoint_sha256: str,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    collector_state_root: Path | None = None,
) -> dict[str, Any]:
    """Verify this distinct fixed dose only; leave all historical audit artifacts unchanged."""

    _assert_probe_source(expectations, expected_starting_checkpoint_sha256)
    if expected_config_sha256 != TARGET_CONFIG_SHA256:
        raise shared.QRSACSmokeAuditError("learning-dose fixed config mismatch")
    if not isinstance(starting_checkpoint_path, Path):
        raise shared.QRSACSmokeAuditError("learning-dose requires a full starting checkpoint path")
    starting_sha = _strict_sha(expected_starting_checkpoint_sha256, "starting checkpoint")
    manifest_sha = _strict_sha(expected_launch_manifest_sha256, "manifest")
    _strict_sha(expected_bundle_sha256, "migration bundle")
    _strict_sha(expected_migration_report_sha256, "migration report")
    manifest_path = launch_manifest_path.expanduser().resolve()
    starting_checkpoint_path = starting_checkpoint_path.expanduser().resolve()
    collector_root, learner_root = (
        collector_root.expanduser().resolve(),
        learner_root.expanduser().resolve(),
    )
    shared._same(shared.file_sha256(manifest_path), manifest_sha, "terminal manifest SHA-256")
    manifest = _load_new_json(manifest_path)
    terminal_checkpoint = _audit_terminal_manifest(
        manifest,
        expectations=expectations,
        config_sha256=expected_config_sha256,
        bundle_sha256=expected_bundle_sha256,
        starting_checkpoint_sha256=starting_sha,
        collector_root=collector_root,
        learner_root=learner_root,
        starting_checkpoint_path=starting_checkpoint_path,
    )
    terminal_pins = _terminal_evidence_pins(
        manifest,
        collector_root=collector_root,
        learner_root=learner_root,
    )
    report = shared._audit_qrsac_live_window(
        config_path=config_path,
        expected_config_sha256=expected_config_sha256,
        bundle_path=bundle_path,
        expected_bundle_sha256=expected_bundle_sha256,
        migration_report_path=migration_report_path,
        expected_migration_report_sha256=expected_migration_report_sha256,
        collector_root=collector_root,
        learner_root=learner_root,
        expectations=expectations,
        collector_state_root=collector_state_root,
        starting_checkpoint_path=starting_checkpoint_path,
        expected_starting_checkpoint_sha256=starting_sha,
        expected_branch_kind=shared.INDEPENDENT_PEDALS_BRANCH_KIND,
        window_kind=LEARNING_DOSE_WINDOW_KIND,
    )
    for key, expected in (
        ("kind", LEARNING_DOSE_AUDIT_KIND),
        ("ok", True),
        ("nonpromotable", True),
        ("continuation_authorized", False),
        ("production_mode", "LearningDoseProbe"),
    ):
        if isinstance(expected, bool):
            shared._boolean(report.get(key), f"dose audit {key}")
        shared._same(report.get(key), expected, f"dose audit {key}")
    shared._same(
        shared._mapping(report.get("checkpoints"), "dose final proof").get("final_sha256"),
        terminal_checkpoint.get("sha256"),
        "terminal final checkpoint SHA-256",
    )
    final_raw = terminal_checkpoint.get("path_wsl")
    if not isinstance(final_raw, str) or not final_raw:
        raise shared.QRSACSmokeAuditError("terminal final checkpoint path is missing")
    final_path = shared._actor_control_gate_path(final_raw, learner_root / "checkpoints")
    shared._same(
        str(final_path),
        shared._mapping(report["checkpoints"], "dose final proof").get("final_path"),
        "terminal exact final checkpoint path",
    )
    shared._same(shared.file_sha256(manifest_path), manifest_sha, "terminal manifest unchanged")
    immutable = shared._mapping(report.get("immutable_inputs"), "dose immutable inputs")
    immutable["learning_dose_terminal_manifest"] = {
        "path": str(manifest_path),
        "sha256_before": manifest_sha,
        "sha256_after": manifest_sha,
        "unchanged": True,
    }
    for name, (path, sha) in terminal_pins.items():
        shared._same(shared.file_sha256(path), sha, f"{name} unchanged during audit")
        immutable[name] = {
            "path": str(path),
            "sha256_before": sha,
            "sha256_after": sha,
            "unchanged": True,
        }
    report["immutable_inputs"] = immutable
    report["learning_dose_probe"] = learning_dose_declaration()
    return report
