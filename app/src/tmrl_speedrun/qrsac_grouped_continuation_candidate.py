"""Read-only preparation of a future, unpromoted full-state learning window.

Nothing imports this module from the existing v8 runtime. A candidate is NOT a
launch capability: it neither writes a descriptor nor installs/resumes state.
Real validation explicitly re-runs the completed source audit and CPU checkpoint
loader, so it must only be called after that source run has stopped. Pure tests
may replace those private expensive boundaries; production cannot inject them.
"""

from __future__ import annotations

import hashlib
import json
import re
import stat
from dataclasses import dataclass, fields
from pathlib import Path, PureWindowsPath
from typing import Any

from tmrl_speedrun.grouped_rng_continuation_candidate import (
    GroupedRNGContinuationExpectations,
    validate_grouped_rng_continuation_candidate,
)
from tmrl_speedrun.performance_gate import (
    checkpoint_capability_reasons,
    compare_performance,
    load_deterministic_performance,
    promotion_ineligibility_reasons,
    promotion_policy_manifest,
)

KIND = "tmrl_qrsac_grouped_full_continuation_candidate_v1"
_DOMAIN = b"tmrl.qrsac.grouped-full-continuation-candidate.v1\0"
_CONFIG = "460a7e34743f5a03a2f7795274298b1034f48f3ec131c97184aea20b4e43f28e"
_BUNDLE = "57c3de27283e5ec82e7781e33efbd20c5e68c4a356a1a64ceb71f940e6195394"
_REPORT = "22c772a12af01b6129dddd421fe06077aa53b61de5bcae3f163d9f9648255637"
_STABLE = "397b6e236564d1393c267f8f2be8241723367860eae5642ae95d9e642d563762"
_IDENTITY = "f91d9e36c40e32e40cefb98f6d26bf9f74952edbbca1b53ceaeb37b5d5f9f74a"
_CHAIN = "6fb75a52e3c31b950398a266be18ac069962290a2a701c13f06c9cbf3eb02ce4"
_LINEAGE = "tmrl-qrsac-target-truncation-v1-lineage-v1"
_RUN_PREFIX = "tmrl-qrsac-grouped-persistence-learning-validation-v1-"
_COMPLETED_STATUS = (
    "completed_grouped_persistence_learning_validation_audit_passed_pending_performance_review"
)
_MAX_JSON = 16 * 1024 * 1024
_MAX_FILE = 512 * 1024 * 1024
_COMPONENTS = frozenset(
    {
        "learner",
        "actor",
        "critic",
        "target_critic",
        "actor_optimizer",
        "critic_optimizer",
        "alpha_optimizer",
        "log_alpha",
        "policy_guard",
        "replay",
        "protected_success_replay",
        "reference_actor",
        "numpy_random_state",
        "python_random_state",
        "torch_random_state",
        "n_step_accumulator",
        "learner_gpu_generator_state",
        "counters",
        "achievements",
        "lineage",
    }
)


class FullContinuationCandidateError(ValueError):
    """The source or measured diagnostic quality is unproven; leave it stopped."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _same(observed: Any, expected: Any, label: str) -> None:
    if _canonical(observed) != _canonical(expected):
        raise FullContinuationCandidateError(label + " is inconsistent")


def _digest(value: Any) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise FullContinuationCandidateError("source SHA-256 pin is invalid")
    return value


@dataclass(frozen=True, slots=True)
class FullContinuationArtifacts:
    config_path: Path
    bundle_path: Path
    migration_report_path: Path
    binding_path: Path
    launch_manifest_path: Path  # Exact preserved pending audit-input snapshot, never synthesized.
    completed_manifest_path: Path
    source_audit_path: Path
    source_checkpoint_path: Path
    stable_checkpoint_path: Path
    collector_root: Path
    learner_root: Path
    stable_evaluation_path: Path
    candidate_evaluation_path: Path
    performance_gate_path: Path

    def __post_init__(self) -> None:
        for item in fields(self):
            path = getattr(self, item.name)
            if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts:
                raise FullContinuationCandidateError("source paths must be explicit absolute paths")
        if (
            self.launch_manifest_path.name
            != "qrsac-persistence-validation-audit-input-manifest.json"
            or self.completed_manifest_path.name != "launch-manifest.json"
            or self.launch_manifest_path.parent != self.completed_manifest_path.parent
        ):
            raise FullContinuationCandidateError(
                "exact saved pending and completed manifests required"
            )


@dataclass(frozen=True, slots=True)
class FullContinuationExpectations:
    rng: GroupedRNGContinuationExpectations
    binding_sha256: str
    launch_manifest_sha256: str
    completed_manifest_sha256: str
    source_actor_sha256: str
    source_core_state_sha256: str
    stable_evaluation_sha256: str
    candidate_evaluation_sha256: str
    performance_gate_sha256: str
    learner_summary_sha256: str
    next_session_tag: str

    def __post_init__(self) -> None:
        if type(self.rng) is not GroupedRNGContinuationExpectations:
            raise FullContinuationCandidateError(
                "RNG expectations must have the exact typed contract"
            )
        for item in fields(self):
            if item.name.endswith("sha256"):
                _digest(getattr(self, item.name))
        if (
            type(self.next_session_tag) is not str
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.next_session_tag) is None
        ):
            raise FullContinuationCandidateError("future session tag is malformed")
        rng = self.rng
        for actual, wanted, label in (
            (rng.config_sha256, _CONFIG, "unchanged config"),
            (rng.migration_bundle_sha256, _BUNDLE, "unchanged migration bundle"),
            (rng.original_parent_checkpoint_sha256, _STABLE, "original migration parent"),
            (rng.identity_sha256, _IDENTITY, "unchanged continuation identity"),
            (rng.source_lineage_id, _LINEAGE, "unchanged lineage"),
            (rng.final_transition_id, 1305477, "successful source25k environment boundary"),
            (rng.final_training_updates, 1305445, "successful source25k update boundary"),
        ):
            _same(actual, wanted, label)
        if not rng.source_run_id.startswith(_RUN_PREFIX):
            raise FullContinuationCandidateError(
                "source is not the explicit successful v8 namespace"
            )
        _same(
            self.learner_summary_sha256,
            rng.publisher_manifest_sha256,
            "publisher evidence is the pinned learner summary/history",
        )


@dataclass(frozen=True, slots=True)
class FullContinuationCandidate:
    """Immutable, detached proof recipe. It cannot execute or mutate any role."""

    encoded_content: bytes

    def __post_init__(self) -> None:
        if (
            type(self.encoded_content) is not bytes
            or not 0 < len(self.encoded_content) <= _MAX_JSON
        ):
            raise FullContinuationCandidateError(
                "candidate content must be bounded immutable bytes"
            )
        try:
            value = json.loads(self.encoded_content)
            if type(value) is not dict or _canonical(value) != self.encoded_content:
                raise FullContinuationCandidateError("candidate content must be canonical")
            required = {
                "schema_version": 1,
                "kind": KIND,
                "diagnostic_only": True,
                "continuation_authorized": False,
                "runtime_integrated": False,
                "promotion_authorized": False,
                "physical_execution_authorized": False,
                "stable_pointer_mutated": False,
                "champion_pointer_mutated": False,
                "source_audit_recomputed": True,
                "full_checkpoint_strictly_verified": True,
                "new_bundle_created": False,
                "actor_only_or_mixed_state": False,
            }
            if set(value) != set(required) | {
                "source",
                "collector_rng",
                "quality",
                "source_files",
                "future_recipe",
            }:
                raise FullContinuationCandidateError(
                    "candidate content has missing or unknown fields"
                )
            for key, wanted in required.items():
                _same(value[key], wanted, "candidate " + key)
            recipe = value["future_recipe"]
            for key, wanted in {
                "maximum_new_transitions": 25000,
                "service_generation": 1,
                "next_transition_id": 1305478,
                "starting_environment_steps": 1305477,
                "starting_training_updates": 1305445,
                "actor_freeze_restart": False,
                "fresh_critics": False,
                "fresh_optimizers": False,
                "fresh_replay": False,
                "fresh_rng_streams": False,
                "require_exact_full_core_digest_on_restore": True,
                "restore_environment_temporal_state": False,
                "positive_fresh_race_and_neutral_admission_required": True,
            }.items():
                _same(recipe[key], wanted, "candidate future recipe " + key)
            if (
                set(recipe)
                != {
                    "session_tag",
                    "maximum_new_transitions",
                    "service_generation",
                    "next_transition_id",
                    "starting_environment_steps",
                    "starting_training_updates",
                    "actor_freeze_restart",
                    "fresh_critics",
                    "fresh_optimizers",
                    "fresh_replay",
                    "fresh_rng_streams",
                    "require_exact_full_core_digest_on_restore",
                    "restore_environment_temporal_state",
                    "positive_fresh_race_and_neutral_admission_required",
                }
                or type(recipe["session_tag"]) is not str
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", recipe["session_tag"]) is None
            ):
                raise FullContinuationCandidateError("candidate future scope is malformed")
            _same(
                value["quality"]["eligible_for_diagnostic_continuation"],
                True,
                "candidate diagnostic quality",
            )
            _same(value["quality"]["material_regression_reasons"], [], "candidate regression")
        except FullContinuationCandidateError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise FullContinuationCandidateError("candidate content is malformed") from exc

    def to_payload(self) -> dict[str, Any]:
        value: dict[str, Any] = json.loads(self.encoded_content)
        return {
            **value,
            "candidate_sha256": hashlib.sha256(
                _DOMAIN + self.encoded_content,
            ).hexdigest(),
        }


def _regular(path: Path, *, maximum: int) -> Any:
    for parent in reversed(path.parents):
        info = parent.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 0x400
        ):
            raise FullContinuationCandidateError("source traverses a filesystem alias")
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or getattr(info, "st_file_attributes", 0) & 0x400
        or not 0 < info.st_size <= maximum
    ):
        raise FullContinuationCandidateError("source is not an exclusive bounded regular artifact")
    return info


def _stamp(info: Any) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _hash(path: Path, *, maximum: int = _MAX_FILE) -> str:
    before = _regular(path, maximum=maximum)
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            if size > maximum:
                raise FullContinuationCandidateError("source grew beyond its streamed byte bound")
            digest.update(chunk)
    after = _regular(path, maximum=maximum)
    if _stamp(before) != _stamp(after) or size != before.st_size:
        raise FullContinuationCandidateError("source changed while reading")
    return digest.hexdigest()


def _json(path: Path, expected: str) -> dict[str, Any]:
    before = _regular(path, maximum=_MAX_JSON)
    with path.open("rb") as stream:
        encoded = stream.read(_MAX_JSON + 1)
    after = _regular(path, maximum=_MAX_JSON)
    if (
        _stamp(before) != _stamp(after)
        or len(encoded) != before.st_size
        or len(encoded) > _MAX_JSON
    ):
        raise FullContinuationCandidateError("source JSON changed or exceeded its read bound")
    _same(hashlib.sha256(encoded).hexdigest(), expected, "exact parsed bytes of " + path.name)

    def unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise FullContinuationCandidateError("source contains duplicate JSON fields")
            result[key] = value
        return result

    def finite(value: str) -> None:
        raise FullContinuationCandidateError("source contains nonfinite JSON: " + value)

    value = json.loads(encoded, object_pairs_hook=unique, parse_constant=finite)
    if type(value) is not dict:
        raise FullContinuationCandidateError("source metadata must be an object")
    _same(_hash(path, maximum=_MAX_JSON), expected, "immutable " + path.name)
    return value


def _record_path(value: Any) -> Path:
    if type(value) is not str or "\0" in value or ".." in re.split(r"[\\/]", value):
        raise FullContinuationCandidateError("source record artifact path is malformed")
    native = Path(value)
    if native.is_absolute():
        return native
    windows = PureWindowsPath(value)
    if windows.is_absolute() and windows.parts[:3] == ("C:\\", "Projects", "Trackmania-RL"):
        return Path("/mnt/c/Projects/Trackmania-RL").joinpath(*windows.parts[3:])
    raise FullContinuationCandidateError("source record path has no canonical physical mapping")


def _quality(
    paths: FullContinuationArtifacts,
    expected: FullContinuationExpectations,
) -> dict[str, Any]:
    stable_payload = _json(paths.stable_evaluation_path, expected.stable_evaluation_sha256)
    candidate_payload = _json(paths.candidate_evaluation_path, expected.candidate_evaluation_sha256)
    stable = load_deterministic_performance(stable_payload, expected_checkpoint_sha256=_STABLE)
    candidate = load_deterministic_performance(
        candidate_payload,
        expected_checkpoint_sha256=expected.rng.source_final_checkpoint_sha256,
    )
    for performance in (stable, candidate):
        if (
            performance.evaluation_schema_version != 3
            or performance.attempts < 5
            or not performance.control_health_verified
            or performance.control_interruptions != 0
            or performance.finishes == 0
            or performance.best_progress_m <= 0
        ):
            raise FullContinuationCandidateError(
                "matched uninterrupted five-attempt quality is absent"
            )
    _same(
        stable.comparison_identity_sha256,
        candidate.comparison_identity_sha256,
        "matched current evaluation environment",
    )
    _same(
        candidate_payload["policy_source_before"]["parameter_digest"],
        expected.source_actor_sha256,
        "evaluated FULL final actor",
    )
    capability = checkpoint_capability_reasons(stable, candidate)
    if capability:
        raise FullContinuationCandidateError(
            "full final capability is unproven: " + str(capability)
        )
    material = compare_performance(stable, candidate)
    if material:
        raise FullContinuationCandidateError("material regression: " + str(material))
    promotion = promotion_ineligibility_reasons(stable, candidate)
    gate = _json(paths.performance_gate_path, expected.performance_gate_sha256)
    for key, wanted in {
        "schema_version": 2,
        "kind": "tmrl_qrsac_periodic_performance_gate",
        "stable_pointer_mutated": False,
        "candidate_promoted": False,
        "material_regression_reasons": material,
        "checkpoint_capability_reasons": capability,
        "promotion_ineligibility_reasons": promotion,
        "promotion_policy": promotion_policy_manifest(),
        "status": "promotion_paused" if promotion else "candidate_eligible_for_explicit_promotion",
        "actor_promotion_paused": bool(promotion),
        "consecutive_material_regressions": 0,
        "performance_eligible": not promotion,
        "resume_checkpoint_sha256": _STABLE
        if promotion
        else expected.rng.source_final_checkpoint_sha256,
    }.items():
        _same(gate[key], wanted, "recomputed gate " + key)
    for key, digest, evaluation_sha in (
        ("stable", _STABLE, expected.stable_evaluation_sha256),
        (
            "candidate",
            expected.rng.source_final_checkpoint_sha256,
            expected.candidate_evaluation_sha256,
        ),
    ):
        _same(gate[key]["checkpoint_sha256"], digest, "gate checkpoint " + key)
        _same(gate[key]["evaluation_sha256"], evaluation_sha, "gate evaluation " + key)
    return {
        "matched_identity_sha256": candidate.comparison_identity_sha256,
        "material_regression_reasons": [],
        "eligible_for_diagnostic_continuation": True,
        "strict_speed_promotion_eligible": not promotion,
        "strict_speed_promotion_ineligibility_reasons": promotion,
        "finishes": candidate.finishes,
        "attempts": candidate.attempts,
        "best_finish_time_ms": candidate.best_finish_time_ms,
        "median_finish_time_ms": candidate.median_finish_time_ms,
    }


def _recompute_source_audit(
    paths: FullContinuationArtifacts,
    expected: FullContinuationExpectations,
) -> dict[str, Any]:
    # Explicitly lazy: no Torch, replay scans or model loading on import.
    from tmrl_speedrun.qrsac_grouped_persistence_learning_validation_audit import (
        GroupedPersistenceLearningValidationExpectations,
        audit_qrsac_grouped_persistence_learning_validation,
    )

    return audit_qrsac_grouped_persistence_learning_validation(
        config_path=paths.config_path,
        expected_config_sha256=_CONFIG,
        bundle_path=paths.bundle_path,
        expected_bundle_sha256=_BUNDLE,
        migration_report_path=paths.migration_report_path,
        expected_migration_report_sha256=_REPORT,
        production_binding_path=paths.binding_path,
        expected_binding_sha256=expected.binding_sha256,
        collector_root=paths.collector_root,
        learner_root=paths.learner_root,
        launch_manifest_path=paths.launch_manifest_path,
        expected_launch_manifest_sha256=expected.launch_manifest_sha256,
        expectations=GroupedPersistenceLearningValidationExpectations(
            run_id=expected.rng.source_run_id,
            lineage_id=_LINEAGE,
            identity_sha256=_IDENTITY,
            parent_sha256=_STABLE,
            starting_environment_steps=1280477,
            starting_training_updates=1280445,
            chain_anchor_sha256=_CHAIN,
            new_steps=25000,
        ),
        required_transition_schema_version=2,
        required_recovery_evidence_schema_version=2,
    )


def _strict_full_source(
    paths: FullContinuationArtifacts,
    expected: FullContinuationExpectations,
) -> dict[str, Any]:
    from tmrl_speedrun.config import load_config
    from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
    from tmrl_speedrun.distributed_migration import load_migration_bundle, state_digest

    config = load_config(paths.config_path)
    bundle = load_migration_bundle(
        paths.bundle_path,
        expected_parent_sha256=_STABLE,
        expected_distributed_identity_sha256=_IDENTITY,
    )
    source = load_distributed_resume_checkpoint(
        paths.source_checkpoint_path,
        expected_checkpoint_sha256=expected.rng.source_final_checkpoint_sha256,
        config=config,
        bundle=bundle,
        bundle_path=paths.bundle_path,
        expected_parent_sha256=_STABLE,
        expected_distributed_identity_sha256=_IDENTITY,
        run_id=expected.rng.source_run_id,
        lineage_id=_LINEAGE,
    )
    learner = source.payload["learner"]
    components = {
        name: state_digest(learner[name])
        for name in (
            "actor",
            "critic",
            "target_critic",
            "actor_optimizer",
            "critic_optimizer",
            "alpha_optimizer",
            "log_alpha",
            "policy_guard",
            "numpy_random_state",
            "python_random_state",
            "torch_random_state",
        )
    }
    components["reference_actor"] = state_digest(learner["policy_guard"]["reference_actor"])
    components["learner"] = state_digest(learner)
    for name in (
        "replay",
        "protected_success_replay",
        "n_step_accumulator",
        "counters",
        "achievements",
        "lineage",
    ):
        components[name] = state_digest(source.payload[name])
    components["learner_gpu_generator_state"] = state_digest(
        source.payload["distributed_runtime"]["learner_gpu_generator_state"],
    )
    return {
        "checkpoint_sha256": source.source_sha256,
        "core_state_sha256": source.core_state_sha256,
        "actor_sha256": components["actor"],
        "component_sha256": components,
        "environment_steps": source.environment_steps,
        "training_updates": source.training_updates,
        "transition_sha256": source.transition_sha256,
        "service_generation": source.prior_service_generation,
        "actor_revision": source.actor_revision,
        "clean_stop_reason": source.clean_stop_reason,
        "guard_anchor_start_updates": learner["policy_guard"]["anchor_start_updates"],
        "guard_unfreeze_update": learner["policy_guard"]["unfreeze_update"],
    }


def prepare_full_continuation_candidate(
    paths: FullContinuationArtifacts,
    *,
    expectations: FullContinuationExpectations,
) -> FullContinuationCandidate:
    """After source shutdown, independently verify a future full-state recipe.

    A caller must still implement a new proof-bound runtime/launcher contract.
    Neither this function nor its returned record authorizes starting it.
    """
    if (
        type(paths) is not FullContinuationArtifacts
        or type(expectations) is not FullContinuationExpectations
    ):
        raise FullContinuationCandidateError("exact prospective contract types are required")
    expected = expectations
    try:
        quality = _quality(paths, expected)
        pins = {
            paths.config_path: _CONFIG,
            paths.bundle_path: _BUNDLE,
            paths.migration_report_path: _REPORT,
            paths.binding_path: expected.binding_sha256,
            paths.launch_manifest_path: expected.launch_manifest_sha256,
            paths.completed_manifest_path: expected.completed_manifest_sha256,
            paths.source_audit_path: expected.rng.source_audit_sha256,
            paths.source_checkpoint_path: expected.rng.source_final_checkpoint_sha256,
            paths.stable_checkpoint_path: _STABLE,
            paths.collector_root / "collector-summary.json": expected.rng.collector_summary_sha256,
            paths.learner_root / "summary.json": expected.learner_summary_sha256,
            paths.stable_evaluation_path: expected.stable_evaluation_sha256,
            paths.candidate_evaluation_path: expected.candidate_evaluation_sha256,
            paths.performance_gate_path: expected.performance_gate_sha256,
        }
        if len(pins) != 14:
            raise FullContinuationCandidateError("distinct immutable source artifacts are required")
        for path, digest in pins.items():
            _same(_hash(path), digest, "actual source " + str(path))
        archived_audit = _json(paths.source_audit_path, expected.rng.source_audit_sha256)
        completed = _json(paths.completed_manifest_path, expected.completed_manifest_sha256)
        for key, wanted in {
            "status": _COMPLETED_STATUS,
            "last_stable_descriptor": None,
            "resume_eligible": False,
            "run_id": expected.rng.source_run_id,
            "lineage_id": _LINEAGE,
        }.items():
            _same(completed[key], wanted, "completed source manifest " + key)
        receipt = completed["grouped_persistence_learning_validation_diagnostic"]
        _same(
            str(_record_path(receipt["audit_input_manifest"])),
            str(paths.launch_manifest_path),
            "completed manifest's preserved audit input",
        )
        _same(
            receipt["audit_input_manifest_sha256"],
            expected.launch_manifest_sha256,
            "preserved audit input pin",
        )
        _same(receipt["continuation_authorized"], False, "old source role remains diagnostic")
        _same(receipt["performance_review_required"], True, "old source performance review")
        _same(completed["audit"]["sha256"], expected.rng.source_audit_sha256, "completed audit pin")
        _same(
            completed["stop_checkpoint"]["sha256"],
            expected.rng.source_final_checkpoint_sha256,
            "completed full final pin",
        )
        audit = _recompute_source_audit(paths, expected)
        # The source audit is re-executed, not trusted because its JSON says PASS.
        for proof in (archived_audit, audit):
            for key, wanted in {
                "kind": "qrsac_grouped_persistence_learning_validation_audit_v1",
                "ok": True,
                "status": "passed",
                "nonpromotable": True,
                "continuation_authorized": False,
                "initial_full_learning_state_preserved": True,
            }.items():
                _same(proof[key], wanted, "source audit " + key)
            _same(
                proof["checkpoints"]["final_sha256"],
                expected.rng.source_final_checkpoint_sha256,
                "audited full final checkpoint",
            )
        _same(archived_audit, audit, "independently recomputed immutable source audit")
        source = _strict_full_source(paths, expected)
        required = {
            "checkpoint_sha256": expected.rng.source_final_checkpoint_sha256,
            "core_state_sha256": expected.source_core_state_sha256,
            "actor_sha256": expected.source_actor_sha256,
            "environment_steps": 1305477,
            "training_updates": 1305445,
            "transition_sha256": expected.rng.final_transition_sha256,
            "service_generation": 0,
            "actor_revision": expected.rng.final_actor_revision,
            "clean_stop_reason": "max_environment_steps",
            "guard_anchor_start_updates": 1250445,
            "guard_unfreeze_update": 1255445,
        }
        if set(source) != set(required) | {"component_sha256"}:
            raise FullContinuationCandidateError(
                "strict source proof has missing or unknown fields"
            )
        for key, wanted in required.items():
            _same(source[key], wanted, "strict FULL source " + key)
        if set(source["component_sha256"]) != _COMPONENTS:
            raise FullContinuationCandidateError(
                "complete learning component fingerprints are absent"
            )
        for digest in source["component_sha256"].values():
            _digest(digest)
        _same(
            source["component_sha256"]["actor"],
            source["actor_sha256"],
            "full learner and evaluated actor fingerprint",
        )
        rng = validate_grouped_rng_continuation_candidate(
            paths.collector_root / "collector-rng-grouped-v2",
            paths.collector_root / "collector-summary.json",
            paths.learner_root / "summary.json",
            expectations=expected.rng,
        ).to_payload()
        for key, wanted in {
            "continuation_authorized": False,
            "runtime_integrated": False,
            "actual_last_sampled_state_verified": True,
            "legacy_bootstrap_used": False,
            "source_final_checkpoint_sha256": expected.rng.source_final_checkpoint_sha256,
            "sample_counter": expected.rng.final_sample_counter,
            "generator_state_sha256": expected.rng.final_generator_state_sha256,
        }.items():
            _same(rng[key], wanted, "independently verified collector custody " + key)
        for path, digest in pins.items():
            _same(_hash(path), digest, "immutable source " + str(path))
        content = {
            "schema_version": 1,
            "kind": KIND,
            "diagnostic_only": True,
            "continuation_authorized": False,
            "runtime_integrated": False,
            "promotion_authorized": False,
            "physical_execution_authorized": False,
            "stable_pointer_mutated": False,
            "champion_pointer_mutated": False,
            "source_audit_recomputed": True,
            "full_checkpoint_strictly_verified": True,
            "new_bundle_created": False,
            "actor_only_or_mixed_state": False,
            "source": source,
            "collector_rng": rng,
            "quality": quality,
            "source_files": [
                {"path": str(path), "sha256": digest} for path, digest in sorted(pins.items())
            ],
            "future_recipe": {
                "session_tag": expected.next_session_tag,
                "maximum_new_transitions": 25000,
                "service_generation": 1,
                "next_transition_id": 1305478,
                "starting_environment_steps": 1305477,
                "starting_training_updates": 1305445,
                "actor_freeze_restart": False,
                "fresh_critics": False,
                "fresh_optimizers": False,
                "fresh_replay": False,
                "fresh_rng_streams": False,
                "require_exact_full_core_digest_on_restore": True,
                "restore_environment_temporal_state": False,
                "positive_fresh_race_and_neutral_admission_required": True,
            },
        }
        return FullContinuationCandidate(_canonical(content))
    except FullContinuationCandidateError:
        raise
    except Exception as exc:
        raise FullContinuationCandidateError(
            "prospective full continuation failed: " + str(exc)
        ) from exc
