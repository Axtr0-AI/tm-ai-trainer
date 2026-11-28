"""Pinned, inference-only admission of a previously strictly captured ES actor.

The expected receipt digest is external authority established at a stopped capture
boundary. Historical provenance is recorded, not traversed or freshly verified.
This grants no training, selection, production promotion, or continuation authority.
"""

from __future__ import annotations

import copy
import io
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.distributed_collector import _continuation_identity
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.evaluation import (
    DeterministicEvaluationError,
    FrozenDeterministicSACPolicy,
    ImmutableFileStamp,
    _torch,
    immutable_file_stamp,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.steering_head_search import (
    _finite_json,
    _read_pinned,
    _require_runtime_proof_unchanged,
    _runtime_proof,
    _sha256,
    _unique_object,
)

RECEIPT_KIND = "tmrl_verified_es_inference_capture_v1"
SEEDED_RECEIPT_KIND = "tmrl_verified_seeded_es_inference_capture_v1"
SEEDED_CAPSULE_KIND = "tmrl_episodic_head_es_seeded_source_actor_v1"
SEEDED_GENERATION_KIND = "tmrl_episodic_head_es_seeded_source_generation_v1"
MODERATE_RECEIPT_KIND = "tmrl_verified_moderate_seeded_es_inference_capture_v1"
MODERATE_GENERATION_KIND = "tmrl_episodic_head_es_seeded_moderate_generation_v1"
MODERATE_CAPSULE_KIND = "tmrl_episodic_head_es_seeded_moderate_actor_v1"
# Exact separately versioned families; never accept a report/capsule cross-pair.
SEEDED_CAPTURE_FAMILIES = {
    SEEDED_RECEIPT_KIND: (SEEDED_GENERATION_KIND, SEEDED_CAPSULE_KIND),
    MODERATE_RECEIPT_KIND: (MODERATE_GENERATION_KIND, MODERATE_CAPSULE_KIND),
}
SEEDED_CASE = "episodic_head_es_v1"
SEEDED_ROLES = {f"pair{pair:02d}_{sign}" for pair in range(1, 5) for sign in ("minus", "plus")}
CAPSULE_KIND = "tmrl_episodic_head_es_interleaved_actor_v1"
HISTORICAL_CASE = "episodic_head_es_interleaved_v1"
SOURCE_KIND = "tmrl_frozen_captured_es_policy_v1"
ARCHITECTURE = {
    "observation_dim": 106,
    "action_dim": 3,
    "hidden_sizes": [64, 64],
    "algorithm_name": "qrsac",
    "pedal_modes": 4,
    "hybrid_mode_distribution": "joint_residual_v1",
    "model_layout": None,
}


class CapturedESPolicyError(DeterministicEvaluationError):
    """The externally pinned inference capture cannot be admitted."""


@dataclass(frozen=True, slots=True)
class FrozenCapturedESPolicySource:
    receipt: ImmutableFileStamp
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    config_file: ImmutableFileStamp
    centerline: ImmutableFileStamp
    parameter_digest: str
    captured_source: dict[str, Any]
    # Current input stamps ONLY. Historical captured provenance is not reread.
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    kind: str = SOURCE_KIND
    case: str = "captured_es_inference_v1"
    diagnostic_only: bool = True
    resume_eligible: bool = False
    promotable: bool = False

    @property
    def source_pins(self) -> dict[str, Any]:
        """Capture-time source bindings, not current parent/replay verification."""
        return copy.deepcopy(self.captured_source["source_pins"])

    @property
    def role(self) -> str:
        return str(self.captured_source["role"])

    @property
    def generation_index(self) -> int:
        return int(self.captured_source["generation_index"])


def _object(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw, object_pairs_hook=_unique_object)
    _finite_json(value)
    if not isinstance(value, dict):
        raise CapturedESPolicyError("Captured evidence must be a JSON object")
    return value


def _stamp(value: Any) -> ImmutableFileStamp:
    if not isinstance(value, dict) or set(value) != {
        "path",
        "size_bytes",
        "mtime_ns",
        "sha256",
    }:
        raise CapturedESPolicyError("Captured file stamp schema differs")
    if (
        type(value["path"]) is not str
        or str(Path(value["path"]).resolve()) != value["path"]
        or type(value["size_bytes"]) is not int
        or value["size_bytes"] <= 0
        or type(value["mtime_ns"]) is not int
        or value["mtime_ns"] <= 0
    ):
        raise CapturedESPolicyError("Captured file stamp is invalid")
    _sha256(value["sha256"], "captured file SHA-256")
    return ImmutableFileStamp(**value)


def _same(left: Any, right: Any, label: str) -> None:
    # Canonical digest preserves scalar types, unlike Python True == 1.
    if state_digest(left) != state_digest(right):
        raise CapturedESPolicyError(f"{label} differs")


def _receipt(value: dict[str, Any]) -> dict[str, Any]:
    seeded = value.get("kind") in SEEDED_CAPTURE_FAMILIES
    fields = {
        "schema_version",
        "kind",
        "captured_at_utc",
        "captured_source",
        "architecture",
        "config_file",
        "config_summary_sha256",
        "continuation_identity_sha256",
        "capture_checks",
        "diagnostic_only",
        "resume_eligible",
        "promotable",
    }
    if seeded:
        fields.add("inference_runtime_files")
    if set(value) != fields or (
        type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or value["kind"] not in {RECEIPT_KIND, *SEEDED_CAPTURE_FAMILIES}
        or value["diagnostic_only"] is not True
        or value["resume_eligible"] is not False
        or value["promotable"] is not False
    ):
        raise CapturedESPolicyError("Capture receipt schema or authority differs")
    when = datetime.fromisoformat(value["captured_at_utc"])
    offset = when.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise CapturedESPolicyError("Capture timestamp must be UTC")
    _same(value["architecture"], ARCHITECTURE, "Captured architecture")
    for key in ("config_summary_sha256", "continuation_identity_sha256"):
        _sha256(value[key], key)
    checks = value["capture_checks"]
    positive = {
        "strict_public_load_passed",
        "strict_public_reload_passed",
        "source_descriptors_equal",
        "actor_digest_unchanged",
        "runtime_rng_thread_grad_state_preserved",
    }
    negative = {"controls_used", "selection_or_promotion_performed"}
    if (
        not isinstance(checks, dict)
        or set(checks) != positive | negative | {"elapsed_s"}
        or any(checks[key] is not True for key in positive)
        or any(checks[key] is not False for key in negative)
    ):
        raise CapturedESPolicyError("Strict capture proof is missing or contradictory")
    elapsed = checks["elapsed_s"]
    if (
        not isinstance(elapsed, dict)
        or set(elapsed) != {"strict_load", "strict_reload", "total_before_publication"}
        or any(
            type(item) not in (int, float) or not math.isfinite(item) or item < 0
            for item in elapsed.values()
        )
        or elapsed["total_before_publication"] < elapsed["strict_load"] + elapsed["strict_reload"]
    ):
        raise CapturedESPolicyError("Capture timing is invalid")
    source = value["captured_source"]
    source_fields = {
        "parent",
        "pilot",
        "report",
        "parameter_digest",
        "role",
        "generation_index",
        "provenance_stamps",
        "source_pins",
        "ledger",
        "case",
    }
    if not seeded:
        source_fields |= {"origin", "origin_receipt", "actor_origin_generation"}
    if not isinstance(source, dict) or set(source) != source_fields:
        raise CapturedESPolicyError("Capture source schema differs")
    role = source["role"]
    roles = SEEDED_ROLES if seeded else {"source", "origin", "base", "center"} | SEEDED_ROLES
    if (
        source["case"] != (SEEDED_CASE if seeded else HISTORICAL_CASE)
        or role not in roles
        or type(source["generation_index"]) is not int
        or not 1 <= source["generation_index"] <= (1 if seeded else 6)
        or (
            not seeded
            and (
                type(source["actor_origin_generation"]) is not int
                or not 0 <= source["actor_origin_generation"] <= source["generation_index"]
            )
        )
        or not isinstance(source["parent"], dict)
        or source["parent"].get("observation_dim") != 106
        or not isinstance(source["source_pins"], dict)
        or not isinstance(source["provenance_stamps"], list)
        or not source["provenance_stamps"]
    ):
        raise CapturedESPolicyError("Capture source identity differs")
    _sha256(source["parameter_digest"], "captured actor digest")
    if seeded:
        records = value["inference_runtime_files"]
        if not isinstance(records, dict) or set(records) != {
            "evaluation",
            "steering_head_search",
        }:
            raise CapturedESPolicyError("Seeded capture inference runtime schema differs")
        for record in records.values():
            _stamp(record)
    return source


def _inference_runtime_paths() -> dict[str, Path]:
    from tmrl_speedrun import evaluation, steering_head_search

    paths = {}
    for name, module in (
        ("evaluation", evaluation),
        ("steering_head_search", steering_head_search),
    ):
        if module.__file__ is None:
            raise CapturedESPolicyError("Inference module has no source file")
        paths[name] = Path(module.__file__).resolve()
    return paths


def _seeded_inference_stamps(receipt: dict[str, Any]) -> tuple[ImmutableFileStamp, ...]:
    """Verify only explicit current inference paths, never captured ancestry."""
    stamps = []
    for name, path in _inference_runtime_paths().items():
        expected = _stamp(receipt["inference_runtime_files"][name])
        if expected.path != str(path):
            raise CapturedESPolicyError("Seeded capture inference runtime path differs")
        actual = immutable_file_stamp(path)
        if actual != expected:
            raise CapturedESPolicyError("Seeded capture inference runtime changed")
        stamps.append(actual)
    return tuple(stamps)


def _source_token(source: dict[str, Any], *, seeded: bool) -> str:
    # The original public v1 ES loader passes the capsule SHA, not the parent
    # checkpoint SHA. Legacy interleaved construction keeps its original token.
    value = source["pilot"]["sha256"] if seeded else source["parent"]["checkpoint"]["sha256"]
    return _sha256(value, "captured inference source token")


def _decode_capsule(raw: bytes) -> Any:
    return _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def load_frozen_captured_es_policy(
    *,
    config: ProjectConfig,
    capture_receipt_path: str | Path,
    expected_capture_receipt_sha256: str,
) -> tuple[FrozenDeterministicSACPolicy, FrozenCapturedESPolicySource]:
    """Load five capture inputs and, for seeded receipts, two inference sources only."""
    runtime = _runtime_proof()
    try:
        receipt_raw, receipt_stamp = _read_pinned(
            Path(capture_receipt_path),
            expected_capture_receipt_sha256,
        )
        receipt = _object(receipt_raw)
        source = _receipt(receipt)
        seeded = receipt["kind"] in SEEDED_CAPTURE_FAMILIES
        inference_stamps = _seeded_inference_stamps(receipt) if seeded else ()
        expected_actor, expected_report = _stamp(source["pilot"]), _stamp(source["report"])
        expected_config = _stamp(receipt["config_file"])
        if (
            Path(expected_actor.path).name != f"{source['role']}.pt"
            or Path(expected_report.path) != Path(expected_actor.path).parent / "report.json"
            or Path(config.source_path).resolve() != Path(expected_config.path)
        ):
            raise CapturedESPolicyError("Capture actor/report/config paths differ")
        actor_raw, actor_stamp = _read_pinned(Path(expected_actor.path), expected_actor.sha256)
        report_raw, report_stamp = _read_pinned(Path(expected_report.path), expected_report.sha256)
        config_stamp = immutable_file_stamp(config.source_path)
        if (actor_stamp, report_stamp, config_stamp) != (
            expected_actor,
            expected_report,
            expected_config,
        ):
            raise CapturedESPolicyError("Captured actor/report/config bytes or stamps changed")
        centerline_stamp = immutable_file_stamp(config.progress.centerline_path)
        _same(
            config_summary(config), config_summary(load_config(config.source_path)), "Config file"
        )
        _same(
            state_digest(config_summary(config)), receipt["config_summary_sha256"], "Config summary"
        )
        actual_architecture = {
            **ARCHITECTURE,
            "hidden_sizes": list(config.algorithm.hidden_sizes),
            "algorithm_name": config.algorithm.name,
            "pedal_modes": config.algorithm.pedal_modes,
            "hybrid_mode_distribution": config.algorithm.hybrid_mode_distribution,
        }
        _same(actual_architecture, ARCHITECTURE, "Current architecture")
        if config.observation.geometry_preview != "disabled":
            raise CapturedESPolicyError("Geometry-preview observation changes are unsupported")
        identity = _continuation_identity(config, observation_dim=106)
        pins = source["source_pins"]
        if (
            pins.get("config_path") != config_stamp.path
            or pins.get("config_file_sha256") != config_stamp.sha256
            or pins.get("config_summary_sha256") != receipt["config_summary_sha256"]
            or identity["sha256"] != receipt["continuation_identity_sha256"]
            or identity["sha256"] != pins.get("distributed_identity_sha256")
            or identity["centerline_sha256"] != centerline_stamp.sha256
            or identity["normalization"] != "fixed_config_v1"
        ):
            raise CapturedESPolicyError(
                "Config, map, normalization, or continuation identity differs"
            )
        report = _object(report_raw)
        role = source["role"]
        report_kinds = (
            {SEEDED_CAPTURE_FAMILIES[receipt["kind"]][0]}
            if seeded
            else {
                "tmrl_episodic_head_es_interleaved_generation_v1",
                "tmrl_episodic_head_es_interleaved_center_v1",
            }
        )
        if (
            report.get("kind") not in report_kinds
            or type(report.get("schema_version")) is not int
            or report["schema_version"] != 1
            or report.get("case") != (SEEDED_CASE if seeded else HISTORICAL_CASE)
            or report.get("generation_index") != source["generation_index"]
            or report.get("diagnostic_only") is not True
            or report.get("resume_eligible") is not False
            or report.get("promotable") is not False
            or report.get("unbounded_continuation_authorized", False if seeded else None)
            is not False
            or (
                seeded
                and (
                    type(report.get("generation_index")) is not int
                    or report["generation_index"] != 1
                    or report.get("previous_selection") is not None
                )
            )
        ):
            raise CapturedESPolicyError("Captured report identity or authority differs")
        _same(report["source_pins"], pins, "Report source pins")
        _same(report["ledger"], source["ledger"], "Report ledger")
        artifact = report["artifacts"][role]
        _same(
            artifact,
            {
                "filename": Path(actor_stamp.path).name,
                "sha256": actor_stamp.sha256,
                "size_bytes": actor_stamp.size_bytes,
            },
            "Report actor artifact",
        )
        metrics = report["roles"][role]
        if metrics["actor_sha256"] != source["parameter_digest"] or (
            not seeded and metrics["actor_origin_generation"] != source["actor_origin_generation"]
        ):
            raise CapturedESPolicyError("Report actor identity differs")
        capsule = _decode_capsule(actor_raw)
        if not isinstance(capsule, dict) or not isinstance(capsule.get("actor"), dict):
            raise CapturedESPolicyError("Safe actor capsule decoding failed")
        actor = capsule["actor"]
        expected = {key: copy.deepcopy(item) for key, item in report.items() if key != "artifacts"}
        expected.update(
            kind=SEEDED_CAPTURE_FAMILIES[receipt["kind"]][1] if seeded else CAPSULE_KIND,
            report_kind=report["kind"],
            role=role,
            actor=actor,
        )
        expected["integrity_sha256"] = state_digest(expected)
        _same(capsule, expected, "Actor capsule and report")
        _same(state_digest(actor), source["parameter_digest"], "Actor parameter digest")
        # Preserve the exact original constructor token without reading its ancestry.
        policy = FrozenDeterministicSACPolicy(
            observation_dim=106,
            hidden_sizes=(64, 64),
            actor_state=actor,
            source_checkpoint_sha256=_source_token(source, seeded=seeded),
            algorithm_name="qrsac",
            pedal_modes=4,
            hybrid_mode_distribution="joint_residual_v1",
            model_layout=None,
        )
        _same(policy.require_unchanged(), source["parameter_digest"], "Loaded frozen actor")
        stamps = (
            receipt_stamp,
            actor_stamp,
            report_stamp,
            config_stamp,
            centerline_stamp,
            *inference_stamps,
        )
        for stamp in stamps:
            require_immutable_file_unchanged(stamp)
        return policy, FrozenCapturedESPolicySource(
            receipt=receipt_stamp,
            pilot=actor_stamp,
            report=report_stamp,
            config_file=config_stamp,
            centerline=centerline_stamp,
            parameter_digest=source["parameter_digest"],
            captured_source=copy.deepcopy(source),
            provenance_stamps=stamps,
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "captured ES inference admission")


def verify_frozen_captured_es_policy_unchanged(
    *,
    config: ProjectConfig,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenCapturedESPolicySource,
    capture_receipt_path: str | Path,
    expected_capture_receipt_sha256: str,
) -> FrozenCapturedESPolicySource:
    """Re-admit current inputs (legacy five, seeded seven), never parent/search ancestry."""
    runtime = _runtime_proof()
    try:
        if policy.require_unchanged() != before.parameter_digest:
            raise CapturedESPolicyError("Active captured actor changed")
        # Do not traverse caller-held historical/mutable provenance. The external
        # receipt pin rederives permitted current-input paths and checks them afresh.
        reloaded, after = load_frozen_captured_es_policy(
            config=config,
            capture_receipt_path=capture_receipt_path,
            expected_capture_receipt_sha256=expected_capture_receipt_sha256,
        )
        if after != before or reloaded.require_unchanged() != before.parameter_digest:
            raise CapturedESPolicyError("Captured policy or provenance changed")
        return after
    finally:
        _require_runtime_proof_unchanged(runtime, "captured ES inference postverification")
