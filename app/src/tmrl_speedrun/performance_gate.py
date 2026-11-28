"""Fail-closed deterministic performance comparison for production checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tmrl_speedrun.checkpoint import atomic_json


class PerformanceGateError(RuntimeError):
    """A deterministic evaluation or gate state is incomplete or inconsistent."""


# Deterministic evaluations may contain only a few completed laps, so tolerate
# ordinary run-to-run variance while rejecting a material loss of speed. The
# median is the more stable statistic; the best lap receives a wider margin.
MAX_MEDIAN_FINISH_TIME_REGRESSION_RATIO = 1.05
MAX_BEST_FINISH_TIME_REGRESSION_RATIO = 1.10
PROMOTION_MAX_FINISH_TIME_REGRESSION_MS = 250.0
PROMOTION_MIN_FINISH_TIME_IMPROVEMENT_MS = 100.0
PROMOTION_MIN_COMPLETED_ATTEMPTS = 5
PROMOTION_POLICY_KIND = "strict_speed_v2"


def promotion_policy_manifest() -> dict[str, Any]:
    """Return the persisted strict-promotion contract validated by the operator."""

    return {
        "kind": PROMOTION_POLICY_KIND,
        "max_finish_time_regression_ms": PROMOTION_MAX_FINISH_TIME_REGRESSION_MS,
        "minimum_finish_time_improvement_ms": PROMOTION_MIN_FINISH_TIME_IMPROVEMENT_MS,
        "minimum_completed_attempts": PROMOTION_MIN_COMPLETED_ATTEMPTS,
        "require_equal_or_better_finish_rate": True,
        "require_no_stuck_or_backward_increase": True,
        "zero_finish_stable_requires_finishing_candidate": True,
        "require_matched_environment_identity": True,
        "require_verified_uninterrupted_control": True,
    }


@dataclass(frozen=True, slots=True)
class DeterministicPerformance:
    checkpoint_path: str
    checkpoint_sha256: str
    attempts: int
    finishes: int
    finish_rate: float
    best_progress_m: float
    median_progress_m: float
    best_finish_time_ms: int | None
    median_finish_time_ms: float | None
    stuck_or_backward: int
    mean_abs_steering: float
    throttle_fraction: float
    brake_fraction: float
    evaluation_schema_version: int = 1
    comparison_identity_sha256: str | None = None
    control_interruptions: int | None = None
    control_health_verified: bool = False
    checkpoint_kind: str | None = None
    resume_eligible: bool | None = None
    clean_stop_reason: str | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PerformanceGateError(f"{name} must be an object")
    return value


def _finite(value: object, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PerformanceGateError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise PerformanceGateError(f"{name} must be finite and >= {minimum}")
    return result


def _integer(value: object, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PerformanceGateError(f"{name} must be an integer >= {minimum}")
    return value


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise PerformanceGateError(f"{name} must be a lowercase SHA-256")
    return value


def _comparison_identity(payload: Mapping[str, Any]) -> tuple[str, float]:
    identity = _mapping(payload.get("comparison_identity"), "comparison identity")
    content = _mapping(identity.get("content"), "comparison identity content")
    required = {
        "schema_version", "kind", "map", "action", "progress", "observation", "reward",
        "episode", "bridge", "evaluation", "runtime_sources",
    }
    if (
        set(content) != required
        or content.get("schema_version") != 1
        or content.get("kind") != "tmrl_deterministic_comparison_identity"
    ):
        raise PerformanceGateError("comparison identity schema is invalid")
    for name in required - {"schema_version", "kind"}:
        if not _mapping(content[name], f"comparison identity {name}"):
            raise PerformanceGateError(f"comparison identity {name} is empty")
    map_identity = _mapping(content["map"], "comparison map")
    fingerprint = _integer(map_identity.get("uid_fingerprint"), "map fingerprint", minimum=1)
    if fingerprint > 0xFFFFFF:
        raise PerformanceGateError("comparison map fingerprint is invalid")
    _sha256(map_identity.get("centerline_sha256"), "centerline SHA-256")
    live_map = _mapping(payload.get("map_identity"), "observed live map identity")
    if live_map.get("map_uid_fingerprint") != fingerprint:
        raise PerformanceGateError("comparison map differs from observed live map")
    for value in _mapping(content["runtime_sources"], "runtime sources").values():
        _sha256(value, "runtime source SHA-256")
    evaluation = _mapping(content["evaluation"], "comparison evaluation settings")
    if (
        evaluation.get("deterministic_actor_mean_only") is not True
        or evaluation.get("reset_after_final_attempt") is not True
    ):
        raise PerformanceGateError("comparison evaluation settings weaken deterministic resets")
    threshold = _finite(
        evaluation.get("control_interruption_threshold_s"),
        "control interruption threshold", minimum=0.001,
    )
    try:
        encoded = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PerformanceGateError("comparison identity is not finite JSON") from exc
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    if _sha256(identity.get("sha256"), "comparison identity SHA-256") != digest:
        raise PerformanceGateError("comparison identity SHA-256 does not authenticate its content")
    return digest, threshold


def _validate_attempt_evidence(
    summary: Mapping[str, Any], attempts: list[Any], *, strict: bool, threshold: float | None,
) -> tuple[int | None, bool]:
    """Recompute aggregates from attempts; old evidence is never upgraded or rewritten."""

    # Some old diagnostic fixtures predate detailed attempts. They remain readable,
    # but only the explicit new schema can provide promotion-quality evidence.
    detailed = all(isinstance(row, Mapping) and "reason" in row for row in attempts)
    if not detailed:
        if strict:
            raise PerformanceGateError("new evaluation is missing authoritative attempt evidence")
        return None, False
    reasons: Counter[str] = Counter()
    times: list[int] = []
    progresses: list[float] = []
    total_steps = 0
    interruptions = 0
    maximum_interval = 0.0
    for index, raw in enumerate(attempts, 1):
        row = _mapping(raw, f"attempt {index}")
        if _integer(row.get("attempt"), "attempt number", minimum=1) != index:
            raise PerformanceGateError("attempt identities are duplicated, missing or out of order")
        reason = row.get("reason")
        if not isinstance(reason, str) or not reason:
            raise PerformanceGateError("attempt terminal reason is invalid")
        reasons[reason] += 1
        terminated, truncated = row.get("terminated"), row.get("truncated")
        if (
            not isinstance(terminated, bool) or not isinstance(truncated, bool)
            or terminated == truncated
        ):
            raise PerformanceGateError("attempt must have exactly one terminal boundary flag")
        finish_time = row.get("finish_time_ms")
        if reason == "finish":
            if not terminated or truncated:
                raise PerformanceGateError("successful finish must be a terminated attempt")
            times.append(_integer(finish_time, "attempt finish time", minimum=1))
        elif finish_time is not None:
            raise PerformanceGateError("unsuccessful attempt contains a finish time")
        progresses.append(_finite(row.get("max_progress_m"), "attempt max progress"))
        steps = _integer(row.get("steps"), "attempt steps", minimum=1)
        total_steps += steps
        if strict:
            if _integer(row.get("control_health_samples"), "attempt health sample count") != steps:
                raise PerformanceGateError("control health does not cover every action interval")
            count = _integer(row.get("control_interruptions"), "attempt interruption count")
            interval = _finite(row.get("max_control_interval_s"), "maximum control interval")
            if count > steps or (threshold is not None and interval > threshold and count == 0):
                raise PerformanceGateError("attempt control interruption evidence is inconsistent")
            interruptions += count
            maximum_interval = max(maximum_interval, interval)
            reset_evidence = row.get("reset_evidence")
            if (
                not isinstance(reset_evidence, (list, tuple))
                or not all(isinstance(item, str) for item in reset_evidence)
                or not {"start_time_advanced", "active_timer_progressed", "effective_spawned"}
                <= set(reset_evidence)
            ):
                raise PerformanceGateError("attempt lacks confirmed fresh-race reset evidence")
    expected: dict[str, Any] = {
        "finish_count": len(times),
        "best_finish_time_ms": min(times) if times else None,
        "median_finish_time_ms": float(statistics.median(times)) if times else None,
        "best_progress_m": max(progresses),
        "median_progress_m": float(statistics.median(progresses)),
        "terminal_reason_counts": dict(reasons),
    }
    optional: dict[str, Any] = {
        "finish_times_ms": times,
        "mean_finish_time_ms": float(statistics.fmean(times)) if times else None,
        "mean_progress_m": float(statistics.fmean(progresses)),
        "worst_progress_m": min(progresses),
        "total_environment_steps": total_steps,
        "failure_reason_counts": {key: value for key, value in reasons.items() if key != "finish"},
    }
    expected.update({key: value for key, value in optional.items() if strict or key in summary})
    for key, expected_value in expected.items():
        observed = summary.get(key)
        if isinstance(expected_value, list) and isinstance(observed, tuple):
            observed = list(observed)
        if observed != expected_value:
            raise PerformanceGateError(f"summary {key} contradicts authoritative attempts")
    if strict:
        for name in (
            "between_attempt_restarts_confirmed", "control_health_samples",
            "control_interruptions", "total_environment_steps",
        ):
            _integer(summary.get(name), f"summary {name}")
        if (
            summary.get("initial_fresh_restart_confirmed") is not True
            or summary.get("between_attempt_restarts_confirmed") != len(attempts) - 1
            or summary.get("control_interruption_threshold_s") != threshold
            or summary.get("control_health_samples") != total_steps
            or summary.get("control_interruptions") != interruptions
            or summary.get("max_control_interval_s") != maximum_interval
        ):
            raise PerformanceGateError("summary reset/control health evidence is inconsistent")
        return interruptions, True
    return None, False


def _checkpoint_capability(source: Mapping[str, Any]) -> tuple[str, bool, str | None]:
    """Decode explicit v3 capabilities; never infer them from paths or old evidence."""

    required = {"checkpoint_kind", "resume_eligible", "clean_stop_reason"}
    if not required <= source.keys():
        raise PerformanceGateError("new evaluation checkpoint capability fields are missing")
    kind = source["checkpoint_kind"]
    eligible = source["resume_eligible"]
    reason = source["clean_stop_reason"]
    if not isinstance(kind, str) or type(eligible) is not bool:
        raise PerformanceGateError("new evaluation checkpoint capability types are invalid")
    if kind == "distributed_evaluation_gate":
        if eligible is not False or reason is not None:
            raise PerformanceGateError("evaluation-gate checkpoint cannot be resume eligible")
    elif kind == "distributed_final":
        if (
            eligible is not True or not isinstance(reason, str) or not reason.strip()
            or reason == "evaluation_gate_snapshot"
        ):
            raise PerformanceGateError("final checkpoint clean-stop capability is inconsistent")
    else:
        raise PerformanceGateError("new evaluation checkpoint capability kind is invalid")
    return kind, eligible, reason


def load_deterministic_performance(
    payload: Mapping[str, Any],
    *,
    expected_checkpoint_sha256: str,
) -> DeterministicPerformance:
    """Validate one immutable, replay-free deterministic evaluation result."""

    schema_version = payload.get("schema_version")
    if (
        type(schema_version) is not int or schema_version not in {1, 2, 3}
        or payload.get("kind") not in {
            "tmrl_checkpoint_deterministic_comparison",
            "tmrl_held_out_deterministic_evaluation",
        }
    ):
        raise PerformanceGateError("deterministic evaluation schema/kind is invalid")
    if payload.get("ok") is not True or payload.get("status") != "complete":
        raise PerformanceGateError("deterministic evaluation did not complete successfully")
    isolation = _mapping(payload.get("isolation"), "evaluation isolation")
    required_false = (
        "replay_buffer_created",
        "replay_writes",
        "optimizer_created",
        "gradient_updates",
        "learner_service_contacted",
        "manual_or_demonstration_data",
    )
    if any(isolation.get(name) is not False for name in required_false):
        raise PerformanceGateError("evaluation isolation does not prove no learning/replay")
    if (
        isolation.get("deterministic_actor_mean_only") is not True
        or isolation.get("parameters_frozen") is not True
    ):
        raise PerformanceGateError("evaluation actor was not frozen and deterministic")
    before = _mapping(payload.get("policy_source_before"), "policy source before")
    after = _mapping(payload.get("policy_source_after"), "policy source after")
    before_checkpoint = _mapping(before.get("checkpoint"), "checkpoint before")
    after_checkpoint = _mapping(after.get("checkpoint"), "checkpoint after")
    expected = expected_checkpoint_sha256.lower()
    if (
        before_checkpoint.get("sha256") != expected
        or after_checkpoint.get("sha256") != expected
    ):
        raise PerformanceGateError("evaluation checkpoint SHA-256 does not match")
    if before.get("parameter_digest") != after.get("parameter_digest"):
        raise PerformanceGateError("frozen actor changed during deterministic evaluation")
    checkpoint_kind: str | None = None
    resume_eligible: bool | None = None
    clean_stop_reason: str | None = None
    if schema_version == 3:
        capability = _checkpoint_capability(before)
        if _checkpoint_capability(after) != capability:
            raise PerformanceGateError("checkpoint capability changed during evaluation")
        checkpoint_kind, resume_eligible, clean_stop_reason = capability
    identity_sha256: str | None = None
    interruption_threshold: float | None = None
    if schema_version in {2, 3}:
        _sha256(before.get("parameter_digest"), "actor parameter digest")
        _sha256(expected, "expected checkpoint SHA-256")
        identity_sha256, interruption_threshold = _comparison_identity(payload)
        neutral = _mapping(payload.get("immediate_neutral_proof"), "immediate neutral proof")
        if (
            neutral.get("ok") is not True or payload.get("error") is not None
            or payload.get("post_verification_error") is not None
        ):
            raise PerformanceGateError(
                "evaluation post-verification/neutral shutdown was not clean"
            )
    summary = _mapping(payload.get("summary"), "evaluation summary")
    attempts = _integer(summary.get("attempts_completed"), "attempt count", minimum=3)
    requested = _integer(summary.get("attempts_requested"), "requested attempt count", minimum=3)
    if requested != attempts:
        raise PerformanceGateError("performance gate requires at least three complete attempts")
    finishes = _integer(summary.get("finish_count"), "finish count")
    if finishes > attempts:
        raise PerformanceGateError("finish count exceeds attempt count")
    finish_rate = _finite(summary.get("finish_rate"), "finish rate")
    expected_finish_rate = finishes / attempts
    if finish_rate > 1.0 or not math.isclose(
        finish_rate,
        expected_finish_rate,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise PerformanceGateError("finish rate is inconsistent with finishes and attempts")
    attempts_payload = summary.get("attempts")
    if not isinstance(attempts_payload, list) or len(attempts_payload) != attempts:
        raise PerformanceGateError("evaluation attempt records are incomplete")
    total_steps = 0
    weighted_steer = 0.0
    weighted_throttle = 0.0
    weighted_brake = 0.0
    for index, raw in enumerate(attempts_payload, start=1):
        attempt = _mapping(raw, f"attempt {index}")
        steps = _integer(attempt.get("steps"), f"attempt {index} steps", minimum=1)
        total_steps += steps
        for name in ("mean_abs_steering", "throttle_fraction", "brake_fraction"):
            if _finite(attempt.get(name), f"attempt {index} {name}") > 1.0:
                raise PerformanceGateError(f"attempt {index} {name} exceeds one")
        weighted_steer += steps * _finite(
            attempt.get("mean_abs_steering"), f"attempt {index} mean absolute steering"
        )
        weighted_throttle += steps * _finite(
            attempt.get("throttle_fraction"), f"attempt {index} throttle fraction"
        )
        weighted_brake += steps * _finite(
            attempt.get("brake_fraction"), f"attempt {index} brake fraction"
        )
    terminal_reasons = _mapping(summary.get("terminal_reason_counts"), "terminal reasons")
    reason_counts = {
        reason: _integer(count, f"terminal reason {reason} count")
        for reason, count in terminal_reasons.items()
    }
    if sum(reason_counts.values()) != attempts or reason_counts.get("finish", 0) != finishes:
        raise PerformanceGateError("terminal reason counts contradict attempts/finishes")
    stuck_or_backward = reason_counts.get("stuck", 0) + reason_counts.get("sustained_backward", 0)
    best_time_raw = summary.get("best_finish_time_ms")
    median_time_raw = summary.get("median_finish_time_ms")
    best_finish_time_ms = (
        None
        if best_time_raw is None
        else _integer(best_time_raw, "best finish time", minimum=1)
    )
    median_finish_time_ms = (
        None
        if median_time_raw is None
        else _finite(median_time_raw, "median finish time", minimum=1)
    )
    if finishes == 0 and (
        best_finish_time_ms is not None or median_finish_time_ms is not None
    ):
        raise PerformanceGateError(
            "finish times must be absent when the evaluation had no finishes"
        )
    if finishes > 0 and (
        best_finish_time_ms is None or median_finish_time_ms is None
    ):
        raise PerformanceGateError(
            "best and median finish times are required when the evaluation finished"
        )
    if (
        best_finish_time_ms is not None
        and median_finish_time_ms is not None
        and best_finish_time_ms > median_finish_time_ms
    ):
        raise PerformanceGateError("best finish time cannot exceed median finish time")
    interruptions, health_verified = _validate_attempt_evidence(
        summary, attempts_payload, strict=schema_version in {2, 3},
        threshold=interruption_threshold,
    )
    return DeterministicPerformance(
        checkpoint_path=str(before_checkpoint.get("path")),
        checkpoint_sha256=expected,
        attempts=attempts,
        finishes=finishes,
        finish_rate=finish_rate,
        best_progress_m=_finite(summary.get("best_progress_m"), "best progress"),
        median_progress_m=_finite(summary.get("median_progress_m"), "median progress"),
        best_finish_time_ms=best_finish_time_ms,
        median_finish_time_ms=median_finish_time_ms,
        stuck_or_backward=stuck_or_backward,
        mean_abs_steering=weighted_steer / total_steps,
        throttle_fraction=weighted_throttle / total_steps,
        brake_fraction=weighted_brake / total_steps,
        evaluation_schema_version=schema_version,
        comparison_identity_sha256=identity_sha256,
        control_interruptions=interruptions,
        control_health_verified=health_verified,
        checkpoint_kind=checkpoint_kind,
        resume_eligible=resume_eligible,
        clean_stop_reason=clean_stop_reason,
    )


def compare_performance(
    stable: DeterministicPerformance,
    candidate: DeterministicPerformance,
) -> list[str]:
    """Return material-regression reasons; an empty list is a pass."""

    reasons: list[str] = []
    if stable.finishes > 0 and candidate.finishes == 0:
        reasons.append("candidate had zero finishes while stable finished")
    if candidate.finish_rate + 0.20 < stable.finish_rate:
        reasons.append("candidate finish rate regressed by more than 0.20")
    if stable.finishes > 0 and candidate.finishes > 0:
        stable_best = stable.best_finish_time_ms
        stable_median = stable.median_finish_time_ms
        candidate_best = candidate.best_finish_time_ms
        candidate_median = candidate.median_finish_time_ms
        if (
            stable_best is None
            or stable_median is None
            or candidate_best is None
            or candidate_median is None
        ):
            reasons.append("finishing evaluation is missing best or median finish time")
        else:
            if (
                candidate_median
                > MAX_MEDIAN_FINISH_TIME_REGRESSION_RATIO * stable_median
            ):
                reasons.append("candidate median finish time regressed by more than 5%")
            if candidate_best > MAX_BEST_FINISH_TIME_REGRESSION_RATIO * stable_best:
                reasons.append("candidate best finish time regressed by more than 10%")
    if (
        stable.median_progress_m >= 100.0
        and candidate.median_progress_m < 0.75 * stable.median_progress_m
    ):
        reasons.append("candidate median progress fell below 75% of stable")
    if (
        stable.best_progress_m >= 100.0
        and candidate.best_progress_m < 0.80 * stable.best_progress_m
    ):
        reasons.append("candidate best progress fell below 80% of stable")
    if candidate.stuck_or_backward > max(
        stable.stuck_or_backward + 2, 2 * stable.stuck_or_backward
    ):
        reasons.append("candidate stuck/backward terminations materially increased")
    return reasons


def promotion_ineligibility_reasons(
    stable: DeterministicPerformance,
    candidate: DeterministicPerformance,
) -> list[str]:
    """Return strict speed-selection reasons, separate from rollback alarms."""

    reasons: list[str] = []
    if (
        stable.evaluation_schema_version not in {2, 3}
        or candidate.evaluation_schema_version not in {2, 3}
        or stable.comparison_identity_sha256 is None
        or candidate.comparison_identity_sha256 is None
    ):
        reasons.append("strict promotion requires new-schema matched evaluation evidence")
    elif stable.comparison_identity_sha256 != candidate.comparison_identity_sha256:
        reasons.append("stable and candidate evaluation environment identities differ")
    if (
        not stable.control_health_verified or not candidate.control_health_verified
        or stable.control_interruptions != 0 or candidate.control_interruptions != 0
    ):
        reasons.append(
            "strict promotion requires verified uninterrupted control in both evaluations"
        )
    if (
        stable.attempts < PROMOTION_MIN_COMPLETED_ATTEMPTS
        or candidate.attempts < PROMOTION_MIN_COMPLETED_ATTEMPTS
    ):
        reasons.append(
            "strict promotion requires at least five completed attempts for stable and candidate"
        )
    if candidate.finish_rate < stable.finish_rate:
        reasons.append("candidate finish rate is lower than stable")
    if candidate.stuck_or_backward > stable.stuck_or_backward:
        reasons.append("candidate stuck/backward terminations increased")

    if stable.finishes == 0:
        if candidate.finishes == 0:
            reasons.append("a non-finishing stable requires a finishing candidate")
        return reasons

    stable_best = stable.best_finish_time_ms
    stable_median = stable.median_finish_time_ms
    candidate_best = candidate.best_finish_time_ms
    candidate_median = candidate.median_finish_time_ms
    if (
        candidate.finishes == 0
        or stable_best is None
        or stable_median is None
        or candidate_best is None
        or candidate_median is None
    ):
        reasons.append("strict promotion requires complete stable and candidate finish times")
        return reasons

    if candidate_best > stable_best + PROMOTION_MAX_FINISH_TIME_REGRESSION_MS:
        reasons.append("candidate best finish time is more than 250 ms slower than stable")
    if candidate_median > stable_median + PROMOTION_MAX_FINISH_TIME_REGRESSION_MS:
        reasons.append("candidate median finish time is more than 250 ms slower than stable")
    if not (
        candidate_best <= stable_best - PROMOTION_MIN_FINISH_TIME_IMPROVEMENT_MS
        or candidate_median <= stable_median - PROMOTION_MIN_FINISH_TIME_IMPROVEMENT_MS
    ):
        reasons.append("candidate did not improve best or median finish time by at least 100 ms")
    return reasons


def checkpoint_capability_reasons(
    stable: DeterministicPerformance,
    candidate: DeterministicPerformance,
) -> list[str]:
    """Keep numeric/frozen-play quality separate from full-state resume admission."""

    reasons: list[str] = []
    for role, performance in (("stable", stable), ("candidate", candidate)):
        if performance.evaluation_schema_version != 3 or performance.checkpoint_kind is None:
            reasons.append(f"{role} checkpoint resume capability is unknown in historical evidence")
        elif not _resumable_final(performance):
            reasons.append(f"{role} checkpoint is not a verified resumable distributed_final")
    return reasons


def _resumable_final(performance: DeterministicPerformance) -> bool:
    return (
        performance.evaluation_schema_version == 3
        and performance.checkpoint_kind == "distributed_final"
        and performance.resume_eligible is True
        and isinstance(performance.clean_stop_reason, str)
        and bool(performance.clean_stop_reason.strip())
        and performance.clean_stop_reason != "evaluation_gate_snapshot"
    )


def update_performance_gate(
    *,
    state_path: Path,
    stable: DeterministicPerformance,
    candidate: DeterministicPerformance,
    stable_evaluation_path: Path,
    candidate_evaluation_path: Path,
) -> dict[str, Any]:
    """Persist a fail-closed promotion/rollback decision without changing stable pointers."""

    if stable.checkpoint_sha256 == candidate.checkpoint_sha256:
        raise PerformanceGateError("stable and candidate checkpoints must be distinct")
    previous_regressions = 0
    previous_candidate_sha256: str | None = None
    previous_had_material_regression = False
    if state_path.exists():
        import json

        previous = json.loads(state_path.read_text(encoding="utf-8"))
        previous_stable = previous.get("stable") if isinstance(previous, dict) else None
        previous_candidate = previous.get("candidate") if isinstance(previous, dict) else None
        if (
            not isinstance(previous, dict)
            or type(previous.get("schema_version")) is not int
            or previous.get("schema_version") not in {1, 2}
            or previous.get("kind") != "tmrl_qrsac_periodic_performance_gate"
            or not isinstance(previous_stable, dict)
            or previous_stable.get("checkpoint_sha256") != stable.checkpoint_sha256
            or not isinstance(previous_candidate, dict)
        ):
            raise PerformanceGateError(
                "existing gate state does not bind the same stable checkpoint"
            )
        previous_regressions_raw = previous.get("consecutive_material_regressions", 0)
        previous_material_reasons = previous.get("material_regression_reasons", [])
        if (
            isinstance(previous_regressions_raw, bool)
            or not isinstance(previous_regressions_raw, int)
            or previous_regressions_raw < 0
            or not isinstance(previous_material_reasons, list)
            or not all(isinstance(reason, str) for reason in previous_material_reasons)
        ):
            raise PerformanceGateError("existing gate regression state is invalid")
        previous_regressions = previous_regressions_raw
        previous_candidate_sha256 = previous_candidate.get("checkpoint_sha256")
        previous_had_material_regression = bool(previous_material_reasons)
        if previous_had_material_regression and previous_regressions == 0:
            raise PerformanceGateError("existing gate regression streak is inconsistent")

    numeric_promotion_reasons = promotion_ineligibility_reasons(stable, candidate)
    capability_reasons = checkpoint_capability_reasons(stable, candidate)
    promotion_reasons = [*numeric_promotion_reasons, *capability_reasons]
    comparable = (
        stable.evaluation_schema_version in {2, 3}
        and candidate.evaluation_schema_version in {2, 3}
        and stable.comparison_identity_sha256 is not None
        and stable.comparison_identity_sha256 == candidate.comparison_identity_sha256
        and stable.control_health_verified and candidate.control_health_verified
        and stable.control_interruptions == candidate.control_interruptions == 0
    )
    # A contaminated or unmatched test must request a new comparison, not diagnose an
    # actor regression or advance a rollback streak from incomparable measurements.
    material_reasons = compare_performance(stable, candidate) if comparable else []
    if not comparable:
        # Unknown quality is not evidence of recovery from an existing regression streak.
        regressions = previous_regressions
    elif material_reasons:
        repeated_candidate = (
            previous_candidate_sha256 == candidate.checkpoint_sha256
            and previous_had_material_regression
        )
        regressions = (
            previous_regressions if repeated_candidate else previous_regressions + 1
        )
    else:
        regressions = 0
    performance_eligible = not material_reasons and not numeric_promotion_reasons
    eligible = performance_eligible and not capability_reasons
    decision = (
        "candidate_eligible_for_explicit_promotion"
        if eligible
        else "rollback_required"
        if material_reasons and regressions >= 2
        else "promotion_paused"
    )
    result: dict[str, Any] = {
        "schema_version": 2,
        "kind": "tmrl_qrsac_periodic_performance_gate",
        "status": decision,
        "stable_pointer_mutated": False,
        "candidate_promoted": False,
        "actor_promotion_paused": not eligible,
        "consecutive_material_regressions": regressions,
        "material_regression_reasons": material_reasons,
        "promotion_ineligibility_reasons": promotion_reasons,
        "performance_eligible": performance_eligible,
        "checkpoint_capability_reasons": capability_reasons,
        "promotion_policy": promotion_policy_manifest(),
        "resume_checkpoint_sha256": (
            candidate.checkpoint_sha256 if eligible
            else stable.checkpoint_sha256 if _resumable_final(stable)
            else None
        ),
        "stable": {
            **asdict(stable),
            "evaluation_path": str(stable_evaluation_path.resolve()),
            "evaluation_sha256": _sha256_file(stable_evaluation_path),
        },
        "candidate": {
            **asdict(candidate),
            "evaluation_path": str(candidate_evaluation_path.resolve()),
            "evaluation_sha256": _sha256_file(candidate_evaluation_path),
        },
    }
    atomic_json(state_path, result)
    return result
