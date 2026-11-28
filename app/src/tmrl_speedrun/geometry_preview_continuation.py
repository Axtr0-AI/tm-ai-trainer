"""Prospective, externally pinned one-window geometry continuation admission.

This module does not publish grants, copy journals, resume a service, or promote a role.
Consumers must pin a saved grant externally, revalidate its evidence, restore the entire
strict source, and implement the separately declared new anchored transport journal.
The original 5k/25k retention sidecars are never stripped, edited or reinterpreted.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tmrl_speedrun.async_ipc import SessionHello
from tmrl_speedrun.config import load_config
from tmrl_speedrun.distributed_collector import CollectorRNGStateStore
from tmrl_speedrun.distributed_learner import load_distributed_resume_checkpoint
from tmrl_speedrun.distributed_migration import _torch, load_migration_bundle, state_digest
from tmrl_speedrun.geometry_preview_performance_comparison import _protected, _shutdown
from tmrl_speedrun.performance_gate import compare_performance, load_deterministic_performance
from tmrl_speedrun.qrsac_geometry_preview_migration import SOURCE_CHECKPOINT_SHA256, TARGETS
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import PAIR_REPORT_SHA256, PUBLISHED_BUNDLES
from tmrl_speedrun.qrsac_geometry_preview_smoke_audit import _path as _host_path

KIND = "tmrl_geometry_preview_bounded_continuation_authorization_v1"
MODE = "GeometryPreviewContinuationValidation"
NEW_TRANSITIONS = 25000
GATES = (5000, 10000, 25000)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_TOKEN = object()
_FILES = frozenset(
    {
        "checkpoint",
        "config",
        "bundle",
        "pair_report",
        "structural_audit",
        "source_manifest",
        "collector_summary",
        "learner_summary",
        "collector_spool_manifest",
        "collector_spool_segment",
        "collector_rng",
        "baseline_evaluation",
        "baseline_attempts",
        "candidate_evaluation",
        "candidate_attempts",
        "original_best_checkpoint",
    }
)
_DIAGNOSTICS = frozenset(
    {
        "control_timebase_diagnostics",
        "steering_limiter_diagnostics",
        "steering_rate_experiment",
        "acceleration_timebase_experiment",
        "actor_pilot_diagnostic",
        "critic_swap_diagnostic",
        "critic_dose_diagnostic",
        "steering_head_search_diagnostic",
    }
)


class GeometryPreviewContinuationError(ValueError):
    """Source, evidence or prospective scope could not be positively admitted."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GeometryPreviewContinuationError(message)


def _sha(value: Any) -> str:
    _require(
        type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None,
        "externally trusted lowercase full SHA-256 required",
    )
    return str(value)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return int(value)


def _same(actual: Any, expected: Any, name: str) -> None:
    _require(type(actual) is type(expected) and actual == expected, f"{name} mismatch")
    if isinstance(expected, dict):
        for key, value in expected.items():
            _same(actual[key], value, f"{name}.{key}")
    elif isinstance(expected, list):
        for index, value in enumerate(expected):
            _same(actual[index], value, f"{name}[{index}]")


def _json(raw: bytes) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            _require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def finite(value: str) -> float:
        parsed = float(value)
        _require(math.isfinite(parsed), "non-finite JSON number")
        return parsed

    def invalid(value: str) -> None:
        raise GeometryPreviewContinuationError(f"invalid JSON constant {value}")

    payload = json.loads(raw, object_pairs_hook=unique, parse_float=finite, parse_constant=invalid)
    _require(type(payload) is dict, "JSON evidence must be an object")
    return dict(payload)


@dataclass(frozen=True, slots=True)
class PinnedFile:
    path: Path
    sha256: str

    def __post_init__(self) -> None:
        _sha(self.sha256)
        _require(
            isinstance(self.path, Path) and self.path.is_absolute(),
            "explicit absolute evidence paths required",
        )

    def to_payload(self) -> dict[str, str]:
        return {"path": str(self.path), "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class GeometryPreviewContinuationInputs:
    arm: str
    authorized_session_tag: str
    baseline_checkpoint_sha256: str
    files: Mapping[str, PinnedFile]

    def __post_init__(self) -> None:
        _require(type(self.arm) is str and self.arm in PUBLISHED_BUNDLES, "explicit arm required")
        _require(
            type(self.authorized_session_tag) is str
            and re.fullmatch(
                "[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
                self.authorized_session_tag,
            )
            is not None,
            "one explicit safe session tag required",
        )
        _sha(self.baseline_checkpoint_sha256)
        _require(
            set(self.files) == _FILES
            and all(type(pin) is PinnedFile for pin in self.files.values()),
            "complete exact external evidence pins required",
        )
        object.__setattr__(self, "files", copy.deepcopy(dict(self.files)))

    def to_payload(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "authorized_session_tag": self.authorized_session_tag,
            "baseline_checkpoint_sha256": self.baseline_checkpoint_sha256,
            "files": {name: pin.to_payload() for name, pin in sorted(self.files.items())},
        }


def _pin(pin: PinnedFile) -> None:
    _require(not pin.path.is_symlink() and pin.path.is_file(), "evidence missing or aliased")
    digest = hashlib.sha256()
    with pin.path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    _same(digest.hexdigest(), pin.sha256, "physical external evidence pin")


def _load_full_source(inputs: GeometryPreviewContinuationInputs, audit: dict[str, Any]) -> Any:
    """The only pickle path: every caller pin has already been verified."""
    config = load_config(inputs.files["config"].path)
    _same(config.observation.geometry_preview, inputs.arm + "_v1", "arm selector")
    bundle = load_migration_bundle(
        inputs.files["bundle"].path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGETS[inputs.arm + "_v1"]["identity_sha256"],
    )
    identity = audit["identity"]
    state = load_distributed_resume_checkpoint(
        inputs.files["checkpoint"].path,
        expected_checkpoint_sha256=inputs.files["checkpoint"].sha256,
        config=config,
        bundle=bundle,
        bundle_path=inputs.files["bundle"].path,
        expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=identity["continuation_identity_sha256"],
        run_id=identity["run_id"],
        lineage_id=identity["lineage_id"],
    )
    return state, bundle


def _load_rng(inputs: GeometryPreviewContinuationInputs, bundle: Any) -> dict[str, Any]:
    stream = bundle.collector_action_rng
    store = CollectorRNGStateStore(
        inputs.files["collector_rng"].path.parent,
        bundle_sha256=inputs.files["bundle"].sha256,
        identity_sha256=TARGETS[inputs.arm + "_v1"]["identity_sha256"],
        parent_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
        rng_derivation_sha256=stream.derivation_sha256,
        rng_reference_state_sha256=stream.reference_cpu_state_sha256,
        rng_target_state_semantics=stream.target_state_semantics,
        migration_kind=bundle.kind,
        read_only=True,
    )
    generator = _torch().Generator(device="cpu")
    restored = store.restore_into(generator)
    _require(restored is not None, "collector RNG journal has no authoritative committed record")
    assert restored is not None
    return {
        "sample_counter": restored.sample_counter,
        "applied_actor": restored.applied_actor.to_payload(),
        "sample_monotonic_ns": restored.sample_monotonic_ns,
        "persisted_unix_ns": restored.persisted_unix_ns,
        "last_record_sha256": restored.state_file_sha256,
        "generator_state_sha256": state_digest(generator.get_state()),
        "journal_file_sha256": inputs.files["collector_rng"].sha256,
    }


def _performance(inputs: GeometryPreviewContinuationInputs) -> tuple[Any, Any]:
    results = []
    for role, checkpoint_sha in (
        ("baseline", inputs.baseline_checkpoint_sha256),
        ("candidate", inputs.files["checkpoint"].sha256),
    ):
        payload = _json(inputs.files[role + "_evaluation"].path.read_bytes())
        _same(payload.get("schema_version"), 3, "normal evaluation schema")
        _require(
            payload.get("diagnostic_only") is not True and not _DIAGNOSTICS.intersection(payload),
            "diagnostic evaluation forbidden",
        )
        performance = load_deterministic_performance(
            payload, expected_checkpoint_sha256=checkpoint_sha
        )
        _require(
            performance.attempts >= 5
            and performance.finishes == performance.attempts
            and performance.control_interruptions == 0
            and performance.control_health_verified
            and performance.stuck_or_backward == 0,
            "at least five healthy finishing attempts",
        )
        _same(payload["policy_source_before"], payload["policy_source_after"], "frozen full source")
        _same(payload["policy_source_before"]["observation_dim"], 112, "112 performance source")
        _require(
            performance.checkpoint_kind == "distributed_final"
            and performance.resume_eligible is True,
            "performance source must be clean final",
        )
        selector = payload["comparison_identity"]["content"]["observation"]["geometry_preview"]
        _same(selector, inputs.arm + "_v1", "same-arm performance evidence")
        _protected(payload, selector)
        _shutdown(payload)
        attempts = [
            _json(line)
            for line in inputs.files[role + "_attempts"].path.read_bytes().splitlines()
            if line.strip()
        ]
        # JSONL includes explicit non-training flags omitted from the embedded normal rows.
        embedded = payload["summary"]["attempts"]
        _same(len(attempts), len(embedded), "physical attempt count")
        for row, summary_row in zip(attempts, embedded, strict=True):
            _require(
                all(
                    row.get(key) is False
                    for key in (
                        "gradient_update",
                        "replay_write",
                        "stochastic_sampling",
                        "training_data",
                    )
                ),
                "attempt file does not prove play-only isolation",
            )
            _same(
                {key: row.get(key) for key in summary_row}, summary_row, "physical attempt content"
            )
        results.append((performance, payload))
    baseline, candidate = results
    _same(
        baseline[1]["comparison_identity"],
        candidate[1]["comparison_identity"],
        "exact same-arm comparison identity; cross-arm admission not implemented",
    )
    _require(not compare_performance(baseline[0], candidate[0]), "material performance regression")
    _require(
        candidate[0].finish_rate >= baseline[0].finish_rate
        and candidate[0].stuck_or_backward <= baseline[0].stuck_or_backward,
        "finish rate or stuck/backward regression",
    )
    for name in ("best_finish_time_ms", "median_finish_time_ms"):
        earlier, later = getattr(baseline[0], name), getattr(candidate[0], name)
        _require(
            earlier is not None and later is not None and later <= earlier + 250,
            "strict 250ms bounded-continuation nonregression",
        )
    return baseline, candidate


@dataclass(frozen=True, slots=True)
class GeometryPreviewContinuationGrant:
    _payload: dict[str, Any]
    _token: object = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _require(self._token is _TOKEN, "only independently validated evidence creates a grant")
        object.__setattr__(self, "_payload", copy.deepcopy(self._payload))

    def to_payload(self) -> dict[str, Any]:
        return copy.deepcopy(self._payload)

    def verify_source(self, state: Any) -> None:
        source = self._payload["source"]
        _same(
            _host_path(str(state.source_path)),
            _host_path(source["checkpoint_path"]),
            "exact resumed physical source",
        )
        _same(state.source_sha256, source["checkpoint_sha256"], "resumed source SHA")
        _same(state_digest(state.payload), source["full_payload_sha256"], "whole inherited source")
        _same(state.environment_steps, source["environment_steps"], "source environment counter")
        _same(state.training_updates, source["training_updates"], "source update counter")
        _same(state.transition_sha256, source["transition_sha256"], "source transition chain")
        _same(state.prior_service_generation, source["service_generation"], "source generation")


def validate_geometry_preview_continuation(
    inputs: GeometryPreviewContinuationInputs,
) -> GeometryPreviewContinuationGrant:
    """Read-only CPU admission; not executable resume or a speed-improvement claim."""
    expected: Any
    _require(
        type(inputs) is GeometryPreviewContinuationInputs, "exact continuation inputs required"
    )
    # Freeze mutable caller-owned mappings before the first pin or evidence read.
    inputs = GeometryPreviewContinuationInputs(
        inputs.arm,
        inputs.authorized_session_tag,
        inputs.baseline_checkpoint_sha256,
        dict(inputs.files),
    )
    target = TARGETS[inputs.arm + "_v1"]
    for role, expected in (
        ("config", target["config_sha256"]),
        ("bundle", PUBLISHED_BUNDLES[inputs.arm]),
        ("pair_report", PAIR_REPORT_SHA256),
    ):
        _same(inputs.files[role].sha256, expected, "immutable arm " + role)
    for pin in inputs.files.values():
        _pin(pin)
    audit = _json(inputs.files["structural_audit"].path.read_bytes())
    for key, expected in {
        "schema_version": 1,
        "kind": "qrsac_geometry_preview_learning_validation_audit_v1",
        "ok": True,
        "status": "passed",
        "pure_rl": True,
        "manual_or_demonstration_data": False,
        "nonpromotable": True,
        "continuation_authorized": False,
        "required_transition_schema_version": 2,
        "required_recovery_evidence_schema_version": 2,
    }.items():
        _same(audit.get(key), expected, "structural audit " + key)
    declaration = audit["geometry_preview_learning_validation"]
    _same(declaration["geometry_preview_arm"], inputs.arm, "audited arm")
    _same(declaration["new_transitions"], 25000, "audited 25k source")
    _same(declaration["actor_freeze_restart"], False, "no freeze restart")
    _same(audit["checkpoints"]["strict_full_state_load"], True, "strict source load")
    _same(
        audit["checkpoints"]["final_sha256"],
        inputs.files["checkpoint"].sha256,
        "audit-coupled checkpoint",
    )
    _same(
        _host_path(audit["checkpoints"]["final_path"]),
        inputs.files["checkpoint"].path.resolve(),
        "audit-coupled physical checkpoint",
    )
    for key in ("clean_stop", "drained", "immediate_neutral"):
        _same(audit["collector"][key], True, "audited collector " + key)
    _same(audit["keep_awake"]["cleared"], True, "audited keep-awake cleared")
    for role in (
        "checkpoint",
        "config",
        "bundle",
        "pair_report",
        "collector_summary",
        "learner_summary",
        "collector_spool_manifest",
        "collector_spool_segment",
        "collector_rng",
    ):
        matches = [
            sha
            for path, sha in audit["immutable_inputs"].items()
            if _host_path(path) == inputs.files[role].path.resolve()
        ]
        _same(matches, [inputs.files[role].sha256], "audit physical custody " + role)
    baseline, candidate = _performance(inputs)
    # No pickle, model or RNG inspection occurs before structural/performance rejection.
    state, bundle = _load_full_source(inputs, audit)
    payload = state.payload
    _same(payload["kind"], "distributed_final", "clean-final kind, not gate/champion")
    _same(payload["status"]["interrupted"], False, "uninterrupted checkpoint")
    _same(payload["distributed_runtime"]["resume_eligible"], True, "full resume capability")
    _require(
        state.clean_stop_reason not in (None, "", "evaluation_gate_snapshot"),
        "clean-stop source required",
    )
    learner = payload["learner"]
    _same(learner["observation_dim"], 112, "retained 112 architecture")
    _same(learner["policy_guard"]["anchor_start_updates"], 1250445, "original guard anchor")
    _same(learner["policy_guard"]["unfreeze_update"], 1255445, "completed original guard freeze")
    _require(state.training_updates >= 1255445, "original actor freeze must already be complete")
    _same(state.source_sha256, inputs.files["checkpoint"].sha256, "strict source hash")
    _same(
        state.transition_sha256,
        audit["event_and_transition_chain"]["last_transition_sha256"],
        "audited final chain",
    )
    for key, actual in (
        ("ending_environment_steps", state.environment_steps),
        ("ending_training_updates", state.training_updates),
    ):
        _same(audit["counters"][key], actual, "audit counter " + key)
    for key in ("environment_steps_added", "training_updates_added"):
        _same(audit["counters"][key], 25000, "audited source dose " + key)
    identity = audit["identity"]
    _same(identity["parent_checkpoint_sha256"], SOURCE_CHECKPOINT_SHA256, "original parent")
    _same(identity["continuation_identity_sha256"], target["identity_sha256"], "arm identity")
    _same(identity["lineage_id"], target["experiment"] + "-lineage-v1", "same lineage")
    runtime = payload["distributed_runtime"]
    _same(runtime["run_id"], identity["run_id"], "same run identity")
    _same(runtime["lineage_id"], identity["lineage_id"], "same runtime lineage")
    _same(
        candidate[1]["policy_source_before"]["core_state_sha256"],
        state.core_state_sha256,
        "frozen evaluated whole core",
    )
    _same(
        candidate[1]["policy_source_before"]["parameter_digest"],
        state_digest(learner["actor"]),
        "frozen evaluated actor",
    )
    _require(
        not payload["n_step_accumulator"]["pending"], "clean-final n-step tail must be flushed"
    )
    collector = _json(inputs.files["collector_summary"].path.read_bytes())
    summary = _json(inputs.files["learner_summary"].path.read_bytes())
    manifest = _json(inputs.files["source_manifest"].path.read_bytes())
    _same(summary["status"], "clean_stop", "physical learner clean stop")
    _same(summary["error"], None, "physical learner error")
    _same(summary["stop_checkpoint"]["sha256"], state.source_sha256, "learner terminal source")
    _same(manifest["stop_checkpoint"]["sha256"], state.source_sha256, "manifest terminal source")
    _same(
        manifest["audit"]["sha256"],
        inputs.files["structural_audit"].sha256,
        "terminal manifest audit custody",
    )
    for key in ("promotable", "resume_eligible", "continuation_authorized"):
        _same(manifest[key], False, "historical diagnostic denial retained " + key)
    for document in (collector, summary, manifest):
        _same(document["run_id"], identity["run_id"], "physical source run")
        _same(document["lineage_id"], identity["lineage_id"], "physical source lineage")
    for document in (collector["collector_transport"], summary["transport"]):
        _same(document["queue_depth"], 0, "drained physical queue")
    for key in ("accepted_through", "checkpointed_through"):
        _same(summary["transport"][key], state.environment_steps, "learner " + key)
        _same(
            collector["collector_transport"]["spool_" + key],
            state.environment_steps,
            "collector " + key,
        )
    spool = _json(inputs.files["collector_spool_manifest"].path.read_bytes())
    _same(spool["kind"], "collector_spool", "source spool kind")
    hello = SessionHello.from_payload(spool["hello"])
    for key, value in (
        ("run_id", identity["run_id"]),
        ("lineage_id", identity["lineage_id"]),
        ("continuation_identity_sha256", identity["continuation_identity_sha256"]),
        ("parent_checkpoint_sha256", SOURCE_CHECKPOINT_SHA256),
        ("observation_dim", 112),
        ("action_dim", 3),
        ("role", "collector"),
    ):
        _same(getattr(hello, key), value, "source hello " + key)
    _same(spool["checkpointed_through"], state.environment_steps, "spool checkpoint boundary")
    _same(spool["base_transition_id"], state.environment_steps + 1, "empty active spool boundary")
    _same(spool["chain_anchor_sha256"], state.transition_sha256, "spool chain anchor")
    _same(
        inputs.files["collector_spool_segment"].path.name,
        spool["log_filename"],
        "active source spool segment",
    )
    rng = _load_rng(inputs, bundle)
    _same(
        rng["journal_file_sha256"],
        inputs.files["collector_rng"].sha256,
        "complete physical RNG bytes",
    )
    _sha(rng["generator_state_sha256"])
    _same(rng["sample_counter"], audit["collector_rng"]["sample_counter"], "all RNG draws retained")
    _same(
        rng["last_record_sha256"],
        audit["collector_rng"]["state_file_sha256"],
        "committed RNG record digest, not whole file digest",
    )
    _same(rng["applied_actor"], audit["collector_rng"]["applied_actor"], "collector actor custody")
    _same(rng["sample_counter"], collector["collector_policy"]["sample_count"], "collector draws")
    _require(
        _integer(rng["sample_counter"], "RNG counter", 1) >= 25000,
        "RNG draws cannot omit accepted transitions",
    )
    _require(
        _integer(rng["applied_actor"]["actor_revision"], "collector revision")
        <= _integer(state.actor_revision, "final actor revision"),
        "collector actor from future",
    )
    for pin in inputs.files.values():
        _pin(pin)
    slug = inputs.arm.replace("_", "-")
    tag = inputs.authorized_session_tag
    root = PROJECT_ROOT / "dist/gpu/qrsac-geometry-preview-v1"
    roots = {
        "service_windows": str(root / f"service-geometry-preview-{slug}-continuation-v1-{tag}"),
        "collector_windows": str(
            root / f"windows-collector-geometry-preview-{slug}-continuation-v1-{tag}"
        ),
        "learner_wsl": f"/home/user/tmrl-runs/qrsac-geometry-preview-{slug}-continuation-v1-{tag}",
    }
    source = {
        "checkpoint_path": str(inputs.files["checkpoint"].path),
        "checkpoint_sha256": state.source_sha256,
        "full_payload_sha256": state_digest(payload),
        "core_state_sha256": state.core_state_sha256,
        "learner_sha256": state_digest(learner),
        "run_id": identity["run_id"],
        "lineage_id": identity["lineage_id"],
        "continuation_identity_sha256": target["identity_sha256"],
        "original_parent_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "environment_steps": _integer(state.environment_steps, "source environment", 1),
        "training_updates": _integer(state.training_updates, "source updates", 1),
        "transition_sha256": _sha(state.transition_sha256),
        "service_generation": _integer(state.prior_service_generation, "source generation"),
    }
    return GeometryPreviewContinuationGrant(
        {
            "schema_version": 1,
            "kind": KIND,
            "status": "authorized_bounded_continuation",
            "inputs": inputs.to_payload(),
            "source": source,
            "collector_rng_custody": rng,
            "continuation": {
                "mode": MODE,
                "new_transitions": NEW_TRANSITIONS,
                "required_transition_schema_version": 2,
                "required_recovery_evidence_schema_version": 2,
                "evaluation_gate_relative_steps": list(GATES),
                "roots": roots,
                "next_transition_id": state.environment_steps + 1,
                "initial_chain_sha256": state.transition_sha256,
                "ending_environment_steps": state.environment_steps + NEW_TRANSITIONS,
                "ending_training_updates": state.training_updates + NEW_TRANSITIONS,
                "next_service_generation": state.prior_service_generation + 1,
                "actor_freeze_restart": False,
                "fresh_transport_journal_required": True,
                "new_retention_sidecar_required": True,
                "original_retention_rewritten": False,
                "preserve_full_learner_replay_nstep_and_rng": True,
                "promotion_authorized": False,
                "infinite_authorized": False,
            },
            "performance": {
                "policy": "strict_bounded_nonregression_250ms_v1",
                "max_best_regression_ms": 250,
                "max_median_regression_ms": 250,
                "minimum_improvement_required_ms": 0,
                "material_regression_reasons": [],
                "baseline_is_candidate": inputs.baseline_checkpoint_sha256 == state.source_sha256,
                "speed_improvement_or_promotion_claimed": False,
                "baseline_median_ms": baseline[0].median_finish_time_ms,
                "candidate_median_ms": candidate[0].median_finish_time_ms,
            },
            "original_best": {
                "checkpoint": inputs.files["original_best_checkpoint"].to_payload(),
                "operator_reported_lap_time_ms": 53130,
                "checkpoint_bytes_preserved": True,
                "lap_not_independently_reverified": True,
            },
            "integration_implemented": False,
        },
        _TOKEN,
    )


def load_geometry_preview_continuation(
    path: Path,
    expected_sha256: str,
    *,
    expected_session_tag: str,
) -> GeometryPreviewContinuationGrant:
    """External grant pin is mandatory; JSON's own hashes never authorize itself."""
    pin = PinnedFile(path, expected_sha256)
    _pin(pin)
    document = _json(path.read_bytes())
    value = document["inputs"]
    _same(value["authorized_session_tag"], expected_session_tag, "one authorized session tag")
    inputs = GeometryPreviewContinuationInputs(
        value["arm"],
        value["authorized_session_tag"],
        value["baseline_checkpoint_sha256"],
        {
            name: PinnedFile(_host_path(row["path"]), _sha(row["sha256"]))
            for name, row in value["files"].items()
        },
    )
    result = validate_geometry_preview_continuation(inputs)
    _same(document, result.to_payload(), "recomputed complete prospective grant")
    _pin(pin)
    return result
