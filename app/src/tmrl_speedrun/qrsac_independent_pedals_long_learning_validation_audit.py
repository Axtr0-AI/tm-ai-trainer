"""A fixed, versioned 25,000-transition full-resume diagnostic, never a smoke/promotion."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from tmrl_speedrun import qrsac_independent_pedals_smoke_audit as independent
from tmrl_speedrun import qrsac_smoke_audit as shared
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_learner import (
    PolicyGuardDiagnostics,
    load_distributed_evaluation_checkpoint,
)
from tmrl_speedrun.distributed_migration import DistributedMigrationBundle, state_digest
from tmrl_speedrun.qrsac_independent_pedals_continuation_authorization import (
    ContinuationAuthorization,
)
from tmrl_speedrun.qrsac_independent_pedals_learning_dose_audit import (
    _collector_root_path,
    _strict_sha,
    _terminal_evidence_pins,
    _unique_object,
)
from tmrl_speedrun.qrsac_independent_pedals_learning_dose_audit import (
    _load_new_json as _load_new_json,
)
from tmrl_speedrun.qrsac_independent_pedals_migration import (
    SOURCE_CHECKPOINT_SHA256,
    TARGET_CONFIG_SHA256,
    TARGET_IDENTITY_SHA256,
    TARGET_LINEAGE_ID,
)

LONG_LEARNING_AUDIT_KIND = "qrsac_independent_pedals_long_learning_validation_audit_v1"
LONG_LEARNING_WINDOW_KIND: Final = "independent_pedals_long_learning_validation_v1"
LONG_STARTING_CHECKPOINT_SHA256: Final = (
    "5442c369711ecd0353a97ea859430927457687095ee56e3846e9732b2bff39f7"
)
LONG_STARTING_ENVIRONMENT_STEPS: Final = 1_255_477
LONG_STARTING_TRAINING_UPDATES: Final = 1_255_445
LONG_STARTING_TRANSITION_SHA256: Final = (
    "ef1d3cba8988987bacca91e927b7dc941caee4b55bfffecdc8b3d85e97040f3d"
)
HISTORY_COMPATIBILITY_KIND: Final = (
    "qrsac_independent_pedals_history_audit_runtime_compatibility_v1"
)
HISTORY_COMPATIBILITY_RELATIVE: Final = (
    "dist/runtime/qrsac-independent-pedals-history-audit-runtime-compatibility-v3.json"
)
HISTORY_BINDING_SHA256: Final = (
    "9fa14b2a30be9d004893c3a91ac639d2e97f56bd06f103a56d098bdb02bd77f6"
)
HISTORY_HISTORICAL_MODULE_SHA256: Final = (
    "9076203afbb2fb25b212f4248ffe0930b9fcedd82981b01f4c516f9316bcd59a"
)


def _audit_required_recovery_runtime(
    manifest: Mapping[str, Any], *, artifact_path: Path, expected_artifact_sha256: str,
) -> dict[Path, str]:
    """A trusted caller pin, never a manifest's self-declared hash, authorizes this upgrade."""
    artifact_path = artifact_path.expanduser().resolve()
    if artifact_path.parts[-3:] != tuple(HISTORY_COMPATIBILITY_RELATIVE.split("/")):
        raise shared.QRSACSmokeAuditError("required recovery compatibility path is not canonical")
    artifact_sha = _strict_sha(expected_artifact_sha256, "required recovery compatibility")
    shared._same(shared.file_sha256(artifact_path), artifact_sha, "required compatibility SHA-256")
    artifact = _load_new_json(artifact_path)
    if set(artifact) != {
        "schema_version", "kind", "binding_sha256", "module_windows_relative",
        "historical_module_sha256", "current_module_sha256",
        "producer_environment_windows_relative", "producer_environment_sha256",
        "required_recovery_evidence_schema_version", "historical_public_contract_unchanged",
        "validation",
    }:
        raise shared.QRSACSmokeAuditError("required recovery compatibility fields are not exact")
    for name, expected in (
        ("schema_version", 1), ("kind", HISTORY_COMPATIBILITY_KIND),
        ("binding_sha256", HISTORY_BINDING_SHA256),
        ("module_windows_relative", "src\\tmrl_speedrun\\qrsac_independent_pedals_smoke_audit.py"),
        ("historical_module_sha256", HISTORY_HISTORICAL_MODULE_SHA256),
        ("producer_environment_windows_relative", "src\\tmrl_speedrun\\environment.py"),
        ("required_recovery_evidence_schema_version", 2),
        ("historical_public_contract_unchanged", True),
    ):
        observed = artifact.get(name)
        if isinstance(expected, bool):
            observed = shared._boolean(observed, f"required compatibility {name}")
        elif isinstance(expected, int):
            observed = shared._integer(observed, f"required compatibility {name}")
        shared._same(observed, expected, f"required compatibility {name}")
    shared._same(artifact["validation"], {
        "scope": "non_live", "historical_public_contract": "passed",
        "historical_audit_schema_and_hash_semantics": "passed",
        "schema2_history_required": "passed", "schema2_downgrade_and_stripping_rejected": "passed",
    }, "required compatibility validation")
    shared._same(
        shared._integer(
            manifest.get("required_recovery_evidence_schema_version"), "manifest schema",
        ),
        2, "manifest required recovery schema",
    )
    descriptor = shared._mapping(
        manifest.get("audit_runtime_compatibility"), "runtime compatibility",
    )
    if set(descriptor) != {
        "kind", "path", "sha256", "binding_sha256", "historical_module_sha256",
        "consumer_module_sha256", "producer_environment_sha256",
        "required_recovery_evidence_schema_version",
    }:
        raise shared.QRSACSmokeAuditError("manifest required compatibility fields are not exact")
    claimed_path = descriptor.get("path")
    if not isinstance(claimed_path, str) or not claimed_path:
        raise shared.QRSACSmokeAuditError("manifest required compatibility path is missing")
    normalized_path = claimed_path.replace("\\", "/")
    actual_path = artifact_path.as_posix()
    if (
        actual_path.startswith("/mnt/") and len(normalized_path) > 2
        and normalized_path[1:3] == ":/"
    ):
        normalized_path = f"/mnt/{normalized_path[0].lower()}/{normalized_path[3:]}"
    shared._same(normalized_path, actual_path, "manifest exact required compatibility path")
    for name, expected in (
        ("kind", HISTORY_COMPATIBILITY_KIND), ("sha256", artifact_sha),
        ("binding_sha256", HISTORY_BINDING_SHA256),
        ("historical_module_sha256", HISTORY_HISTORICAL_MODULE_SHA256),
        ("consumer_module_sha256", artifact["current_module_sha256"]),
        ("producer_environment_sha256", artifact["producer_environment_sha256"]),
    ):
        shared._same(descriptor.get(name), expected, f"manifest required compatibility {name}")
    shared._same(shared._integer(
        descriptor.get("required_recovery_evidence_schema_version"), "descriptor recovery schema",
    ), 2, "descriptor required recovery schema")
    entries = manifest.get("code_sync")
    if not isinstance(entries, list):
        raise shared.QRSACSmokeAuditError("required recovery code-sync is missing")
    pins = {artifact_path: artifact_sha}
    for relative_name, hash_name, file_name in (
        (
            "module_windows_relative", "current_module_sha256",
            "qrsac_independent_pedals_smoke_audit.py",
        ),
        ("producer_environment_windows_relative", "producer_environment_sha256", "environment.py"),
    ):
        expected_sha = _strict_sha(artifact[hash_name], f"required recovery {file_name}")
        rows = [entry for entry in entries if isinstance(entry, dict)
                and entry.get("relative_path") == artifact[relative_name]]
        if len(rows) != 1 or set(rows[0]) != {"relative_path", "sha256"}:
            raise shared.QRSACSmokeAuditError(
                "required recovery code-sync source binding is not exact",
            )
        shared._same(rows[0]["sha256"], expected_sha, "required recovery code-sync source SHA-256")
        runtime_path = Path(__file__).with_name(file_name).resolve()
        shared._same(
            shared.file_sha256(runtime_path), expected_sha, "required recovery actual source",
        )
        pins[runtime_path] = expected_sha
    # Detect replacement while the strict JSON/source checks were running.
    for path, sha in pins.items():
        shared._same(shared.file_sha256(path), sha, "required recovery runtime unchanged")
    return pins


def _audit_required_recovery_markers(events_path: Path) -> tuple[str, int]:
    """Require new evidence on every confirmed recovery; full semantics are audited below."""
    try:
        raw = events_path.read_bytes()
        if not raw or not raw.endswith(b"\n"):
            raise shared.QRSACSmokeAuditError("required recovery events must be newline terminated")
        count = 0
        for line in raw.splitlines():
            event = shared._mapping(json.loads(
                line, object_pairs_hook=_unique_object, parse_constant=shared._reject_json_constant,
            ), "required recovery event")
            if event.get("event") != "rebaseline":
                continue
            metrics = shared._mapping(event.get("metrics"), "required recovery event metrics")
            if metrics.get("status") == "confirmed" and metrics.get("kind") in {
                "same_race_control_rebaseline", "same_race_transport_rebaseline",
            }:
                independent._require_same_race_recovery_proof(
                    metrics, required_recovery_evidence_schema_version=2,
                )
                count += 1
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise shared.QRSACSmokeAuditError(
            f"could not read required recovery events: {exc}",
        ) from exc
    return hashlib.sha256(raw).hexdigest(), count


def long_learning_validation_declaration() -> dict[str, Any]:
    """Return a fresh declaration: FULL resume describes the starting source only."""

    return {
        "schema_version": 1,
        "kind": "qrsac_independent_pedals_long_learning_validation_v1",
        "mode": "LongLearningValidation",
        "new_transitions": 25000,
        "additional_evaluation_gate_relative_steps": [5000, 10000, 25000],
        "actor_freeze_restart": False,
        "starting_source_kind": "audited_full_resume_checkpoint",
        "final_checkpoint_resume_requires_clean_stop_and_audit": True,
    }


@dataclass(frozen=True, slots=True)
class LongLearningExpectations(shared.SmokeExpectations):
    """Explicit specialization; the unchanged SmokeExpectations still rejects 25,000."""

    new_steps: int = 25000
    continuation_authorization: ContinuationAuthorization | None = None

    def __post_init__(self) -> None:
        for name, value in (("run_id", self.run_id), ("lineage_id", self.lineage_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"long-learning {name} must be a nonempty string")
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
            shared._integer(counter, f"long-learning {name}")
        if shared._integer(self.new_steps, "long-learning budget") != 25000:
            raise ValueError("LongLearningValidation v1 requires exactly 25000 transitions")


def _assert_long_learning_source(
    expectations: shared.SmokeExpectations,
    starting_checkpoint_sha256: str,
) -> None:
    for name in ("new_steps", "starting_environment_steps", "starting_training_updates"):
        shared._integer(getattr(expectations, name), f"long-learning fixed source {name}")
    authorization = (expectations.continuation_authorization
                     if type(expectations) is LongLearningExpectations else None)
    if authorization is not None and type(authorization) is not ContinuationAuthorization:
        raise shared.QRSACSmokeAuditError("long-learning authorization must be typed")
    if authorization is not None:
        authorization.validate_current()
    source_env = (LONG_STARTING_ENVIRONMENT_STEPS if authorization is None
                  else authorization.environment_steps)
    source_updates = (LONG_STARTING_TRAINING_UPDATES if authorization is None
                      else authorization.training_updates)
    source_chain = (LONG_STARTING_TRANSITION_SHA256 if authorization is None
                    else authorization.transition_sha256)
    source_sha = (LONG_STARTING_CHECKPOINT_SHA256 if authorization is None
                  else authorization.checkpoint_sha256)
    if type(expectations) is not LongLearningExpectations or (
        isinstance(expectations.new_steps, bool)
        or not isinstance(expectations.new_steps, int)
        or expectations.new_steps != 25000
        or expectations.identity_sha256 != TARGET_IDENTITY_SHA256
        or expectations.parent_sha256 != SOURCE_CHECKPOINT_SHA256
        or expectations.lineage_id != TARGET_LINEAGE_ID
        or expectations.starting_environment_steps != source_env
        or expectations.starting_training_updates != source_updates
        or expectations.chain_anchor_sha256 != source_chain
        or starting_checkpoint_sha256 != source_sha
    ):
        raise shared.QRSACSmokeAuditError("long-learning v1 fixed full-resume source mismatch")


def _check_declaration(raw: Any, context: str) -> None:
    value = shared._mapping(raw, context)
    expected = long_learning_validation_declaration()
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


def _audit_terminal_manifest(
    manifest: Mapping[str, Any],
    *,
    expectations: LongLearningExpectations,
    config_sha256: str,
    bundle_sha256: str,
    starting_checkpoint_sha256: str,
    starting_checkpoint_path: Path,
    collector_root: Path,
    learner_root: Path,
) -> dict[str, Any]:
    if "learning_dose_probe" in manifest:
        raise shared.QRSACSmokeAuditError("long-learning manifest declares another window mode")
    authorization = expectations.continuation_authorization
    if authorization is None:
        if "continuation_authorization" in manifest:
            raise shared.QRSACSmokeAuditError("historical long mode cannot self-authorize a source")
    else:
        shared._same(manifest.get("continuation_authorization"), authorization.declaration(),
                     "terminal externally authorized continuation")
        shared._same(manifest.get("session_tag"), authorization.authorized_session_tag,
                     "terminal authorized session tag")
        shared._same(str(learner_root), authorization.target_learner_root_wsl,
                     "authorized target learner root")
        shared._same(collector_root, _collector_root_path(
            authorization.target_collector_root_windows,
        ), "authorized target collector root")
        roots = shared._mapping(manifest.get("roots"), "authorized terminal roots")
        shared._same(roots.get("service_windows"), authorization.target_service_root_windows,
                     "authorized target service root")
    _check_declaration(
        manifest.get("long_learning_validation"), "terminal long-learning declaration"
    )
    values: tuple[tuple[str, Any], ...] = (
        ("schema_version", 1),
        ("status", "clean_stop_pending_long_learning_audit"),
        ("profile", "qrsac_nstep5_longlearningvalidation"),
        ("algorithm", "qrsac"),
        ("n_step", 5),
        ("pure_rl", True),
        ("manual_or_demonstration_data", False),
        ("promotable", False),
        ("resume_eligible", False),
        ("continuation_authorized", False),
        ("unbounded", False),
        ("collection_mode", "bounded"),
        ("steps", 25000),
        ("actual_run_steps", 25000),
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


def _audit_long_learning_validation_evaluation_gates(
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
    if type(expectations) is not LongLearningExpectations:
        raise shared.QRSACSmokeAuditError("long-learning gate expectations have wrong version")
    if config.policy_guard is None:
        raise shared.QRSACSmokeAuditError("long-learning guard missing")
    expected_schedule = {
        "schema_version": 1,
        "kind": "tmrl_additive_full_evaluation_gate_schedule",
        "start_environment_steps": expectations.starting_environment_steps,
        "start_training_updates": expectations.starting_training_updates,
        "configured_relative_steps": [],
        "additional_relative_steps": [5000, 10000, 25000],
        "effective_relative_steps": [5000, 10000, 25000],
        "checkpoint_kind": "distributed_evaluation_gate",
        "full_state": True,
        "resume_eligible": False,
        "training_config_changed": False,
    }
    shared._same(
        config.checkpoint.evaluation_gate_relative_steps, (), "long-learning configured gates"
    )
    for role, payload in (("ready", ready), ("summary", learner_summary)):
        if "learning_dose_probe" in payload:
            raise shared.QRSACSmokeAuditError("long-learning learner declares another window mode")
        authorization = expectations.continuation_authorization
        if authorization is None:
            if "continuation_authorization" in payload:
                raise shared.QRSACSmokeAuditError("learner cannot self-authorize continuation")
        else:
            shared._same(payload.get("continuation_authorization"), authorization.declaration(),
                         f"learner {role} externally authorized continuation")
        _check_declaration(
            payload.get("long_learning_validation"), f"learner {role} long-learning declaration"
        )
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
    if not isinstance(gates, list) or len(gates) != 3 or len(steps) != 25000:
        raise shared.QRSACSmokeAuditError(
            "long-learning requires exactly 5000/10000/25000 gates and 25000 rows"
        )
    reference = shared._mapping(source_payload.get("learner"), "long-learning source learner")
    final_learner = shared._mapping(final_payload.get("learner"), "long-learning final learner")
    reference_guard = shared._mapping(reference.get("policy_guard"), "long-learning source guard")
    paths: dict[str, Path] = {}
    hashes: dict[str, str] = {}
    proofs: list[dict[str, Any]] = []
    expected: Any
    for relative, raw in zip((5000, 10000, 25000), gates, strict=True):
        gate = shared._mapping(raw, "long-learning evaluation gate")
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
            "long-learning gate metadata fields",
        )
        env = expectations.starting_environment_steps + relative
        updates = expectations.starting_training_updates + relative
        for key, expected in (
            ("relative_environment_steps", relative),
            ("environment_steps", env),
            ("training_updates", updates),
        ):
            shared._same(
                shared._integer(gate[key], f"long-learning gate {key}"),
                expected,
                f"long-learning gate {relative} {key}",
            )
        if not isinstance(gate["path"], str) or not gate["path"]:
            raise shared.QRSACSmokeAuditError("long-learning gate path is invalid")
        path = shared._actor_control_gate_path(gate["path"], checkpoint_root)
        if path.parent != checkpoint_root or path in paths.values():
            raise shared.QRSACSmokeAuditError(
                "long-learning gate path is duplicated or outside checkpoints"
            )
        shared._same(
            path.name,
            f"evaluation-gate-rel-{relative:06d}-env-{env:012d}-upd-{updates:012d}.pt",
            "long-learning gate real filename",
        )
        shared._same(
            path.stat().st_size,
            shared._integer(gate["bytes"], "long-learning gate bytes", minimum=1),
            "long-learning gate byte count",
        )
        digest = _strict_sha(gate["sha256"], "gate SHA-256")
        shared._same(shared.file_sha256(path), digest, "long-learning gate SHA-256")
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
            shared._same(actual, expected, f"long-learning gate {relative} {context}")
        payload = shared._mapping(loaded.payload, "long-learning gate full payload")
        shared._same(payload.get("schema_version"), 2, "long-learning gate payload schema")
        shared._same(
            payload.get("kind"), "distributed_evaluation_gate", "long-learning gate payload kind"
        )
        runtime = shared._mapping(payload.get("distributed_runtime"), "long-learning gate runtime")
        shared._same(
            shared._boolean(runtime.get("resume_eligible"), "long-learning gate eligibility"),
            False,
            "long-learning gate is never a resume source",
        )
        learner = shared._mapping(payload.get("learner"), "long-learning gate full learner")
        guard = shared._mapping(learner.get("policy_guard"), "long-learning gate guard")
        for key in ("anchor_start_updates", "unfreeze_update", "config", "reference_actor"):
            shared._same(
                state_digest(guard.get(key)),
                state_digest(reference_guard.get(key)),
                f"long-learning gate unchanged guard {key}",
            )
        due = shared._actor_updates_in_window(
            starting_updates=expectations.starting_training_updates,
            ending_updates=updates,
            freeze_boundary=freeze_boundary,
            interval=4,
        )
        shared._same(due, relative // 4, "long-learning gate original scheduled actor attempts")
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
        if relative == 25000:
            shared._same(
                state_digest(learner),
                state_digest(final_learner),
                "long-learning final gate exact full learner state",
            )
            shared._same(
                state_digest(payload.get("counters")),
                state_digest(final_payload.get("counters")),
                "long-learning final gate counters",
            )
        key = f"long_learning_validation_gate_{relative:06d}"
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
            "kind": "long_learning_validation_full_evaluation_gates_v1",
            "relative_steps": [5000, 10000, 25000],
            "gates": proofs,
            "final_gate_learner_matches_final_checkpoint": True,
        },
        paths,
        hashes,
    )


def audit_qrsac_independent_pedals_long_learning_validation(
    *,
    config_path: Path,
    expected_config_sha256: str,
    bundle_path: Path,
    expected_bundle_sha256: str,
    migration_report_path: Path,
    expected_migration_report_sha256: str,
    collector_root: Path,
    learner_root: Path,
    expectations: LongLearningExpectations,
    starting_checkpoint_path: Path,
    expected_starting_checkpoint_sha256: str,
    launch_manifest_path: Path,
    expected_launch_manifest_sha256: str,
    collector_state_root: Path | None = None,
    required_recovery_evidence_schema_version: int | None = None,
    audit_runtime_compatibility_path: Path | None = None,
    expected_audit_runtime_compatibility_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify this fixed validation; never reinterpret or overwrite historical evidence."""

    independent._validate_required_recovery_evidence_schema_version(
        required_recovery_evidence_schema_version,
    )
    required_recovery = required_recovery_evidence_schema_version is not None
    if expectations.continuation_authorization is not None and (
        required_recovery_evidence_schema_version != 2
    ):
        raise shared.QRSACSmokeAuditError(
            "authorized continuation requires recovery evidence schema 2",
        )
    if required_recovery:
        if (
            audit_runtime_compatibility_path is None
            or expected_audit_runtime_compatibility_sha256 is None
        ):
            raise shared.QRSACSmokeAuditError(
                "required recovery needs trusted compatibility path/SHA",
            )
    elif (
        audit_runtime_compatibility_path is not None
        or expected_audit_runtime_compatibility_sha256 is not None
    ):
        raise shared.QRSACSmokeAuditError("compatibility pins require explicit recovery schema 2")
    _assert_long_learning_source(expectations, expected_starting_checkpoint_sha256)
    authorization = expectations.continuation_authorization
    if authorization is not None:
        authorization.validate_current()
        authorization.verify_source(
            checkpoint_sha256=expected_starting_checkpoint_sha256,
            environment_steps=expectations.starting_environment_steps,
            training_updates=expectations.starting_training_updates,
            transition_sha256=expectations.chain_anchor_sha256,
            service_generation=authorization.service_generation,
            run_id=expectations.run_id, lineage_id=expectations.lineage_id,
            config_sha256=expected_config_sha256, identity_sha256=expectations.identity_sha256,
            bundle_sha256=expected_bundle_sha256, checkpoint_path=starting_checkpoint_path,
        )
    if expected_config_sha256 != TARGET_CONFIG_SHA256:
        raise shared.QRSACSmokeAuditError("long-learning fixed config mismatch")
    if not isinstance(starting_checkpoint_path, Path):
        raise shared.QRSACSmokeAuditError("long-learning requires a full starting checkpoint path")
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
    recovery_pins: dict[Path, str] = {}
    events_sha: str | None = None
    recovery_count = 0
    events_path = collector_root / "collector-metrics" / "events.jsonl"
    if required_recovery:
        assert audit_runtime_compatibility_path is not None
        assert expected_audit_runtime_compatibility_sha256 is not None
        recovery_pins = _audit_required_recovery_runtime(
            manifest, artifact_path=audit_runtime_compatibility_path,
            expected_artifact_sha256=expected_audit_runtime_compatibility_sha256,
        )
        events_sha, recovery_count = _audit_required_recovery_markers(events_path)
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
        window_kind=LONG_LEARNING_WINDOW_KIND,
    )
    for key, expected in (
        ("kind", LONG_LEARNING_AUDIT_KIND),
        ("ok", True),
        ("nonpromotable", True),
        ("continuation_authorized", False),
        ("production_mode", "LongLearningValidation"),
    ):
        if isinstance(expected, bool):
            shared._boolean(report.get(key), f"long-learning audit {key}")
        shared._same(report.get(key), expected, f"long-learning audit {key}")
    shared._same(
        shared._mapping(report.get("checkpoints"), "long-learning final proof").get("final_sha256"),
        terminal_checkpoint.get("sha256"),
        "terminal final checkpoint SHA-256",
    )
    final_raw = terminal_checkpoint.get("path_wsl")
    if not isinstance(final_raw, str) or not final_raw:
        raise shared.QRSACSmokeAuditError("terminal final checkpoint path is missing")
    final_path = shared._actor_control_gate_path(final_raw, learner_root / "checkpoints")
    shared._same(
        str(final_path),
        shared._mapping(report["checkpoints"], "long-learning final proof").get("final_path"),
        "terminal exact final checkpoint path",
    )
    shared._same(shared.file_sha256(manifest_path), manifest_sha, "terminal manifest unchanged")
    immutable = shared._mapping(report.get("immutable_inputs"), "long-learning immutable inputs")
    immutable["long_learning_validation_terminal_manifest"] = {
        "path": str(manifest_path),
        "sha256_before": manifest_sha,
        "sha256_after": manifest_sha,
        "unchanged": True,
    }
    for source_name, (path, sha) in terminal_pins.items():
        name = source_name.replace("learning_dose_", "long_learning_validation_", 1)
        shared._same(shared.file_sha256(path), sha, f"{name} unchanged during audit")
        immutable[name] = {
            "path": str(path),
            "sha256_before": sha,
            "sha256_after": sha,
            "unchanged": True,
        }
    report["immutable_inputs"] = immutable
    report["long_learning_validation"] = long_learning_validation_declaration()
    if authorization is not None:
        authorization.validate_current()
        report["continuation_authorization"] = authorization.declaration()
    if required_recovery:
        assert events_sha is not None
        collector = shared._mapping(report.get("collector"), "required recovery collector audit")
        event_chain = shared._mapping(
            report.get("event_and_transition_chain"), "required recovery parsed event chain",
        )
        shared._same(
            event_chain.get("events_jsonl_sha256"), events_sha, "required recovery parsed bytes",
        )
        boundaries = shared._mapping(
            collector.get("independent_episode_boundaries"), "required recovery episode boundaries",
        )
        recoveries = boundaries.get("same_race_rebaselines")
        if not isinstance(recoveries, list) or len(recoveries) != recovery_count:
            raise shared.QRSACSmokeAuditError("required recovery marker/full-audit count mismatch")
        for record in recoveries:
            shared._same(shared._boolean(
                shared._mapping(record, "required recovery result").get(
                    "fresh_rebaseline_trace_proven",
                ), "required recovery fresh proof",
            ), True, "required recovery complete fresh evidence")
        recovery_pins[events_path] = events_sha
        for index, (path, sha) in enumerate(recovery_pins.items()):
            shared._same(shared.file_sha256(path), sha, "required recovery immutable input")
            immutable[f"required_recovery_input_{index}"] = {
                "path": str(path), "sha256_before": sha, "sha256_after": sha, "unchanged": True,
            }
        report["required_recovery_evidence_schema_version"] = 2
        report["audit_runtime_compatibility"] = dict(manifest["audit_runtime_compatibility"])
        report["recovery_evidence"] = {
            "required_schema_version": 2,
            "confirmed_same_race_markers": recovery_count,
            "nested_history_schema_version": 1,
            "historical_evidence_reinterpreted": False,
            "complete_semantics_verified": True,
        }
    return report
