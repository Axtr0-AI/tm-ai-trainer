"""Offline, diagnostic-only speed comparison of the two explicit geometry arms.

Original schema-3 evidence is validated before a *derived* factor identity is made.
This module never loads a model, writes roles, contacts a learner, or admits resume.
Matched training is a separate obligation, not inferred from similar lap times.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Any

from tmrl_speedrun.performance_gate import (
    PROMOTION_MIN_COMPLETED_ATTEMPTS,
    PerformanceGateError,
    compare_performance,
    load_deterministic_performance,
    promotion_ineligibility_reasons,
    promotion_policy_manifest,
)

GEOMETRY_SOURCES = frozenset(
    {
        "geometry_preview.py",
        "geometry_preview_models.py",
        "geometry_preview_observation.py",
        "observation_factory.py",
        "geometry_preview_learner_runtime.py",
        "qrsac_geometry_preview_migration.py",
    }
)
ARM_CONFIGS = {
    "zero_control_v1": (
        "tmrl-train-qrsac-geometry-preview-zero-control-v1.toml",
        "b0ec5ae347c7d46445f0f9c000ed5bbea0ee6535f2048d6c5b81cabaf3fcf163",
    ),
    "geometry_treatment_v1": (
        "tmrl-train-qrsac-geometry-preview-geometry-treatment-v1.toml",
        "3dbbfb4cded7e48009bbb3a3bba42ea428d75ba9f915183ff0d7e6645a067bef",
    ),
}
_DIAGNOSTICS = {
    "control_timebase_diagnostics",
    "steering_limiter_diagnostics",
    "steering_rate_experiment",
    "acceleration_timebase_experiment",
    "actor_pilot_diagnostic",
    "critic_swap_diagnostic",
    "critic_dose_diagnostic",
    "steering_head_search_diagnostic",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PerformanceGateError(message)


def _object(value: object, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be an object")
    assert isinstance(value, Mapping)
    return value


def _integer(value: object, name: str, minimum: int = 1) -> int:
    _require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    assert isinstance(value, int)
    return value


def _sha(value: object, name: str) -> str:
    _require(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        f"invalid {name} SHA-256",
    )
    assert isinstance(value, str)
    return value


def _json(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    except (ValueError, TypeError) as exc:
        raise PerformanceGateError("comparison requires finite canonical JSON evidence") from exc


def _digest(value: object) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


def _protected(payload: Mapping[str, Any], selector: str) -> dict[str, Mapping[str, Any]]:
    before, after = payload.get("protected_files_before"), payload.get("protected_files_after")
    _require(
        isinstance(before, list)
        and bool(before)
        and isinstance(after, list)
        and _json(before) == _json(after),
        "protected files are missing or changed",
    )
    assert isinstance(before, list)
    stamps: dict[str, Mapping[str, Any]] = {}
    for raw in before:
        row = _object(raw, "protected file stamp")
        _require(
            set(row) == {"path", "size_bytes", "mtime_ns", "sha256"},
            "protected file stamp fields invalid",
        )
        path = row["path"]
        _require(isinstance(path, str) and bool(path), "protected path is missing")
        assert isinstance(path, str)
        normalized = path.replace("\\", "/")
        _require(normalized not in stamps, "duplicate protected file")
        _integer(row["size_bytes"], "protected file size")
        _integer(row["mtime_ns"], "protected file modification time")
        _sha(row["sha256"], "protected file")
        stamps[normalized] = row
    source = _object(payload.get("policy_source_before"), "policy source")
    checkpoint = _object(source.get("checkpoint"), "checkpoint stamp")
    path = checkpoint.get("path")
    _require(isinstance(path, str), "checkpoint path missing")
    assert isinstance(path, str)
    _require(
        _json(stamps.get(path.replace("\\", "/"))) == _json(checkpoint),
        "frozen checkpoint is not in protected files",
    )
    filename, expected_sha = ARM_CONFIGS[selector]
    matching = [row for path, row in stamps.items() if path.rsplit("/", 1)[-1] == filename]
    _require(
        len(matching) == 1 and matching[0]["sha256"] == expected_sha,
        "protected arm config does not match its immutable original identity",
    )
    content = _object(
        _object(payload.get("comparison_identity"), "identity")["content"], "identity content"
    )
    sources = _object(content.get("runtime_sources"), "runtime sources")
    _require(sources.keys() >= GEOMETRY_SOURCES, "six geometry runtime source pins required")
    for name in GEOMETRY_SOURCES:
        source_sha = _sha(sources[name], "geometry runtime source")
        matches = [
            row for path, row in stamps.items() if path.endswith("/src/tmrl_speedrun/" + name)
        ]
        _require(
            len(matches) == 1 and matches[0]["sha256"] == source_sha,
            f"protected runtime source missing or differs: {name}",
        )
    return stamps


def _shutdown(payload: Mapping[str, Any]) -> None:
    neutral = _object(payload.get("immediate_neutral_proof"), "neutral proof")
    _require(neutral.get("ok") is True, "positive neutral proof required")
    _integer(neutral.get("frames"), "neutral frames", 8)
    for name in ("max_abs_steer", "max_gas", "max_brake"):
        value = neutral.get(name)
        _require(type(value) in {int, float}, "neutral controls are not proven")
        assert isinstance(value, (int, float))
        _require(0 <= value <= 0.001, "neutral controls are not proven")
    keep = _object(payload.get("keep_awake"), "session keep-awake")
    _require(
        all(
            keep.get(k) is True
            for k in ("requested", "active_during_evaluation", "cleared_on_shutdown")
        ),
        "keep-awake activation and clear must be proven",
    )
    activation, shutdown = (
        _object(keep.get(k), "keep-awake " + k) for k in ("activation", "shutdown")
    )
    for row, status, active in ((activation, "active", True), (shutdown, "cleared", False)):
        _require(
            type(row.get("schema_version")) is int
            and row["schema_version"] == 1
            and row.get("kind") == "tmrl_windows_runtime_safety"
            and row.get("status") == status
            and row.get("keep_awake_active") is active
            and row.get("error") is None,
            "keep-awake native state invalid",
        )
        _require(
            type(row.get("requested_flags")) is int
            and row["requested_flags"] == 0x80000003
            and type(row.get("clear_flags")) is int
            and row["clear_flags"] == 0x80000000,
            "keep-awake execution state flags changed",
        )
        _integer(row.get("previous_execution_state"), "successful execution-state result")
        for name in ("owner_thread_id", "pid"):
            _integer(row.get(name), "keep-awake " + name)
            _require(
                row.get(name) == activation.get(name),
                "keep-awake was not cleared by the activating process/thread",
            )


def compare_geometry_preview_performance(
    zero_control: Mapping[str, Any],
    geometry_treatment: Mapping[str, Any],
    *,
    expected_zero_control_checkpoint_sha256: str,
    expected_geometry_treatment_checkpoint_sha256: str,
) -> dict[str, Any]:
    """Compare matched frozen play only; numerical success never grants authority.

    The supplied checkpoint hashes are trusted caller pins. Original comparison hashes,
        payloads, and checkpoint capabilities are retained, never relabelled as matched.
    """
    normalized: list[dict[str, Any]] = []
    performances = []
    originals: list[str] = []
    protected: list[dict[str, Mapping[str, Any]]] = []
    for payload, selector, expected in (
        (zero_control, "zero_control_v1", expected_zero_control_checkpoint_sha256),
        (
            geometry_treatment,
            "geometry_treatment_v1",
            expected_geometry_treatment_checkpoint_sha256,
        ),
    ):
        _sha(expected, "trusted checkpoint")
        _require(
            type(payload.get("schema_version")) is int and payload["schema_version"] == 3,
            "only original normal schema-3 evaluations qualify",
        )
        _require(
            payload.get("diagnostic_only") is not True and not (_DIAGNOSTICS & payload.keys()),
            "diagnostic experiment evidence cannot be relabelled as normal evaluation",
        )
        performance = load_deterministic_performance(payload, expected_checkpoint_sha256=expected)
        _require(
            performance.attempts >= PROMOTION_MIN_COMPLETED_ATTEMPTS,
            "at least five complete attempts required per arm",
        )
        _require(
            performance.control_health_verified and performance.control_interruptions == 0,
            "both arms require verified zero control interruptions",
        )
        before = _object(payload["policy_source_before"], "policy before")
        after = _object(payload["policy_source_after"], "policy after")
        _require(_json(before) == _json(after), "frozen source state or capability changed")
        _require(
            type(before.get("observation_dim")) is int and before["observation_dim"] == 112,
            "geometry policy must use the original 112-dimensional architecture",
        )
        identity = _object(payload["comparison_identity"], "comparison identity")
        original = _sha(identity["sha256"], "original comparison identity")
        content = copy.deepcopy(dict(_object(identity["content"], "identity content")))
        _require(
            type(content.get("schema_version")) is int and content["schema_version"] == 1,
            "original comparison identity schema must be strict integer1",
        )
        observation = _object(content["observation"], "observation identity")
        _require(
            observation.get("geometry_preview") == selector,
            "arms must be explicit zero-control versus geometry-treatment",
        )
        evaluation = _object(content["evaluation"], "evaluation settings")
        _require(not (_DIAGNOSTICS & evaluation.keys()), "additional evaluation factor present")
        protected.append(_protected(payload, selector))
        _shutdown(payload)
        # This explicit, derived identity is not a historical hash or continuation ID.
        content["observation"]["geometry_preview"] = "paired_geometry_preview_factor_v1"
        normalized.append(content)
        performances.append(performance)
        originals.append(original)
    _require(
        _json(normalized[0]) == _json(normalized[1]),
        "comparison differs beyond observation.geometry_preview",
    )
    _require(
        performances[0].attempts == performances[1].attempts,
        "paired arms must use the same complete attempt count",
    )
    _require(
        performances[0].checkpoint_sha256 != performances[1].checkpoint_sha256,
        "paired arms must name distinct frozen checkpoints",
    )
    for path in protected[0].keys() & protected[1].keys():
        _require(
            _json(protected[0][path]) == _json(protected[1][path]),
            "a shared protected input changed between arms",
        )
    factor_hash = _digest(normalized[0])
    control, treatment = (replace(p, comparison_identity_sha256=factor_hash) for p in performances)
    reasons = promotion_ineligibility_reasons(control, treatment)
    result = {
        "schema_version": 1,
        "kind": "tmrl_geometry_preview_performance_comparison_v1",
        "diagnostic_only": True,
        "promotable": False,
        "resume_eligible": False,
        "promotion_authorized": False,
        "infinite_authorized": False,
        "role_writes": False,
        "replay_writes": False,
        "gradient_updates": False,
        "original_evaluation_payload_sha256": [_digest(zero_control), _digest(geometry_treatment)],
        "original_comparison_identity_sha256": originals,
        "factor_normalized_identity_sha256": factor_hash,
        "normalized_only": "comparison_identity.content.observation.geometry_preview",
        "control": asdict(performances[0]),
        "treatment": asdict(performances[1]),
        "speed_rule_passed": not reasons,
        "speed_selection_reasons": reasons,
        "material_regression_reasons": compare_performance(control, treatment),
        "speed_rule": promotion_policy_manifest(),
        "training_matching_verified": False,
        "required_separate_training_evidence": [
            "both exact 25000-transition geometry learning audits",
            "immutable paired bootstrap whole-learner state equality proof",
            "matched source, replay/RNG policy, completed guard and training dose",
        ],
        "limits": [
            "frozen play evidence is not resume or champion authority",
            "a small deterministic sample is not statistical significance",
            "no unobservable game or display-driver identity is inferred",
        ],
    }
    result["comparison_content_sha256"] = _digest(result)
    return result
