"""Strict deterministic admission for isolated episodic-PPO actor capsules.

This module exposes frozen CPU inference only.  It authenticates the original
distributed source before decoding an actor-only PPO capsule, binds the
capsule to its completed offline-update receipt and immutable own-gameplay
evidence, and never constructs an optimizer, learner, replay buffer, or
stochastic sampler.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.episodic_ppo import (
    ADAM_LR,
    CLIP_EPSILON,
    EPISODES_PER_BATCH,
    EPOCHS,
    MAX_EXACT_KL,
    MAX_GRAD_NORM,
    NONFINISH_SCORE,
)
from tmrl_speedrun.evaluation import (
    DeterministicEvaluationError,
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    immutable_file_stamp,
    load_frozen_final_policy,
    require_immutable_file_unchanged,
)

CAPSULE_KIND = "tmrl_episodic_ppo_actor_v1"
METRICS_KIND = "tmrl_episodic_ppo_offline_update_v1"
COMMIT_KIND = "tmrl_episodic_ppo_update_commit_v1"
ALGORITHM = "hybrid_episodic_ppo_v1"
PLAN_KIND = "tmrl_fresh_stochastic_episodic_ppo_plan_v1"
SUMMARY_KIND = "tmrl_onpolicy_collection_summary_v1"
SAMPLING_AUDIT_KIND = "tmrl_episodic_ppo_sampling_audit_v1"
CUSTODY_AUDIT_KIND = "independent_episodic_ppo_batch_custody_audit_v1"
CAPSULE_KEYS = {
    "schema_version",
    "kind",
    "algorithm",
    "source_checkpoint_sha256",
    "parent_actor_sha256",
    "actor_sha256",
    "actor",
    "ppo_optimizer",
    "ppo_optimizer_sha256",
    "parent_capsule",
    "batch_index",
    "batch_lineage",
    "input_stamps",
    "runtime_sources",
    "source_identity",
    "hyperparameters",
    "updater_sha256",
    "diagnostic_only",
    "promotable",
    "resume_eligible",
    "official_pb_claimed",
    "production_replay_writes",
    "sac_state_included",
}
INPUT_ROLES = {
    "plan",
    "rollout",
    "summary",
    "custody",
    "execution",
    "sampling_audit",
    "custody_audit",
}
LINEAGE_KEYS = {
    "batch_index",
    "plan_sha256",
    "rollout_sha256",
    "sampling_audit_sha256",
    "custody_audit_sha256",
    "parent_actor_sha256",
    "actor_sha256",
    "optimizer_sha256",
}
COMMIT_KEYS = {
    "schema_version",
    "kind",
    "ok",
    "capsule",
    "metrics",
    "source_checkpoint_sha256",
    "promotable",
    "resume_eligible",
    "official_pb_claimed",
}
METRICS_KEYS = {
    "schema_version",
    "kind",
    "ok",
    "batch_index",
    "input_stamps",
    "protected_files_unchanged",
    "source_checkpoint_sha256",
    "capsule",
    "hyperparameters",
    "results",
    "actor_changed",
    "accepted_epochs",
    "all_32_attempts_included",
    "genuine_nonfinishes",
    "fresh_ppo_optimizer",
    "parent_capsule",
    "capsule_reload_verified",
    "controls_or_processes_accessed",
    "production_replay_writes",
    "sac_state_included",
    "promotable",
    "resume_eligible",
    "official_pb_claimed",
    "deterministic_health_gate_required_before_next_batch",
}
RESULT_KEYS = {
    "source_actor_sha256",
    "candidate_actor_sha256",
    "optimizer_sha256",
    "episode_scores",
    "episode_advantages",
    "score_std",
    "row_count",
    "old_log_prob_max_abs_error",
    "batch_log_prob_roundoff_max_abs_error",
    "epochs",
    "no_op",
    "no_op_reason",
    "diagnostic_only",
    "resume_eligible",
    "promotable",
    "official_pb_claimed",
}
EPOCH_KEYS = {
    "epoch_index",
    "accepted",
    "rolled_back",
    "loss",
    "ratio_mean",
    "gradient_norm",
    "exact_kl",
    "failure_reason",
    "post_step_actor_sha256",
    "retained_actor_sha256",
    "retained_optimizer_sha256",
}
HYPERPARAMETERS = {
    "episodes": EPISODES_PER_BATCH,
    "epochs": EPOCHS,
    "adam_lr": ADAM_LR,
    "clip_epsilon": CLIP_EPSILON,
    "max_gradient_norm": MAX_GRAD_NORM,
    "max_exact_kl": MAX_EXACT_KL,
    "nonfinish_score": NONFINISH_SCORE,
    "baseline": "leave_one_episode_out",
    "normalization": "episode_score_std",
    "loss_reduction": "sum_all_row_surrogates_divided_by_32",
    "entropy_bonus": 0.0,
    "critic_or_value_bootstrap": False,
}


@dataclass(frozen=True, slots=True)
class FrozenEpisodicPPOSource:
    """Non-resumable actor-only PPO diagnostic provenance."""

    parent: FrozenPolicySource
    capsule: ImmutableFileStamp
    report: ImmutableFileStamp
    metrics: ImmutableFileStamp
    parameter_digest: str
    parent_actor_sha256: str
    ppo_optimizer_sha256: str
    batch_index: int
    batch_lineage: tuple[dict[str, Any], ...]
    input_stamps: dict[str, dict[str, Any]]
    historical_runtime_sources: dict[str, str]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DeterministicEvaluationError(message)


def _sha(value: Any, *, context: str) -> str:
    _require(
        type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        f"{context} is not a lowercase SHA-256 digest",
    )
    return str(value)


def _stamp_payload(value: ImmutableFileStamp) -> dict[str, Any]:
    return asdict(value)


def _load_json_object(path: ImmutableFileStamp, *, context: str) -> dict[str, Any]:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise DeterministicEvaluationError(f"duplicate {context} key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise DeterministicEvaluationError(f"non-finite {context} constant: {value}")

    try:
        value = json.loads(
            Path(path.path).read_text(encoding="utf-8"),
            object_pairs_hook=unique,
            parse_constant=reject_constant,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DeterministicEvaluationError(f"could not decode {context}") from exc
    _require(type(value) is dict, f"{context} must be an object")
    return cast(dict[str, Any], value)


def _historical_stamp(value: Any, *, context: str, rehash: bool) -> dict[str, Any]:
    _require(
        type(value) is dict
        and set(value) == {"path", "sha256", "size_bytes", "mtime_ns"}
        and type(value["path"]) is str
        and bool(value["path"])
        and type(value["size_bytes"]) is int
        and value["size_bytes"] >= 0
        and type(value["mtime_ns"]) is int
        and value["mtime_ns"] >= 0,
        f"{context} file stamp is malformed",
    )
    _sha(value["sha256"], context=f"{context} SHA-256")
    if rehash:
        _require(
            _stamp_payload(immutable_file_stamp(value["path"])) == value,
            f"{context} immutable bytes changed",
        )
    return copy.deepcopy(value)


def _finite_tensor_tree(value: Any, *, context: str) -> None:
    import torch

    if torch.is_tensor(value):
        tensor = value.detach()
        _require(tensor.device.type == "cpu", f"{context} tensor is not on CPU")
        if tensor.is_floating_point() or tensor.is_complex():
            _require(bool(torch.isfinite(tensor).all().item()), f"{context} is non-finite")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _require(type(key) in {str, int}, f"{context} has an invalid mapping key")
            _finite_tensor_tree(item, context=f"{context}.{key}")
        return
    if type(value) in {list, tuple}:
        for index, item in enumerate(value):
            _finite_tensor_tree(item, context=f"{context}[{index}]")
        return
    _require(
        value is None or type(value) in {str, int, float, bool},
        f"{context} contains an unsupported value",
    )
    if type(value) is float:
        _require(math.isfinite(value), f"{context} contains a non-finite float")


def _validate_historical_manifests(capsule: dict[str, Any], metrics: dict[str, Any]) -> None:
    runtime = capsule["runtime_sources"]
    _require(type(runtime) is dict and bool(runtime), "historical runtime manifest is empty")
    for path, digest in runtime.items():
        _require(type(path) is str and bool(path), "historical runtime path is invalid")
        _sha(digest, context="historical runtime source")
    protected = metrics["protected_files_unchanged"]
    _require(type(protected) is list and bool(protected), "historical protected closure is empty")
    observed: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(protected):
        row = _historical_stamp(item, context=f"historical protected[{index}]", rehash=False)
        key = str(Path(row["path"])).casefold()
        _require(key not in observed, "duplicate historical protected path")
        observed[key] = row
    for path, digest in runtime.items():
        matched = observed.get(str(Path(path)).casefold())
        _require(
            matched is not None and matched["sha256"] == digest,
            "runtime manifest is unbound",
        )
    for role, source in capsule["input_stamps"].items():
        matched = observed.get(str(Path(source["path"])).casefold())
        _require(matched == source, f"historical protected closure omits PPO input {role}")
    updater = _sha(capsule["updater_sha256"], context="updater")
    _require(
        any(
            Path(row["path"]).name == "update_batch.py" and row["sha256"] == updater
            for row in observed.values()
        ),
        "updater digest is absent from the historical protected closure",
    )


def _validate_lineage(
    capsule: dict[str, Any], parent: FrozenPolicySource, input_stamps: dict[str, Any]
) -> tuple[dict[str, Any], ...]:
    batch_index = capsule["batch_index"]
    lineage = capsule["batch_lineage"]
    _require(
        type(batch_index) is int
        and 1 <= batch_index <= 3
        and type(lineage) is list
        and len(lineage) == batch_index,
        "PPO batch index or lineage length is invalid",
    )
    previous = parent.parameter_digest
    seen_rollouts: set[str] = set()
    copied: list[dict[str, Any]] = []
    for expected_index, item in enumerate(lineage, start=1):
        _require(type(item) is dict and set(item) == LINEAGE_KEYS, "lineage schema differs")
        for key in LINEAGE_KEYS - {"batch_index"}:
            _sha(item[key], context=f"lineage {key}")
        _require(
            type(item["batch_index"]) is int
            and item["batch_index"] == expected_index
            and item["parent_actor_sha256"] == previous
            and item["rollout_sha256"] not in seen_rollouts,
            "PPO actor chain or rollout uniqueness differs",
        )
        previous = item["actor_sha256"]
        seen_rollouts.add(item["rollout_sha256"])
        copied.append(copy.deepcopy(item))
    latest = copied[-1]
    _require(
        latest["actor_sha256"] == capsule["actor_sha256"]
        and latest["optimizer_sha256"] == capsule["ppo_optimizer_sha256"]
        and latest["parent_actor_sha256"] == capsule["parent_actor_sha256"]
        and latest["plan_sha256"] == input_stamps["plan"]["sha256"]
        and latest["rollout_sha256"] == input_stamps["rollout"]["sha256"]
        and latest["sampling_audit_sha256"] == input_stamps["sampling_audit"]["sha256"]
        and latest["custody_audit_sha256"] == input_stamps["custody_audit"]["sha256"],
        "latest PPO lineage does not bind its exact admitted batch",
    )
    return tuple(copied)


def _bound_json(input_stamps: dict[str, Any], role: str) -> dict[str, Any]:
    stamp = immutable_file_stamp(input_stamps[role]["path"])
    _require(_stamp_payload(stamp) == input_stamps[role], f"PPO {role} input changed")
    return _load_json_object(stamp, context=f"PPO {role}")


def _validate_update_inputs(capsule: dict[str, Any], input_stamps: dict[str, Any]) -> None:
    """Bind completed-32 audit decisions without replaying their raw evidence."""

    plan = _bound_json(input_stamps, "plan")
    source = plan.get("source")
    _require(
        plan.get("schema_version") == 1
        and plan.get("kind") == PLAN_KIND
        and plan.get("attempts") == EPISODES_PER_BATCH
        and plan.get("expected_actor_sha256") == capsule["parent_actor_sha256"]
        and type(source) is dict
        and source.get("expected_checkpoint_sha256") == capsule["source_checkpoint_sha256"],
        "PPO update plan does not bind 32 episodes and the behavior actor",
    )
    actor_reference = plan.get("actor_capsule")
    parent_capsule = capsule["parent_capsule"]
    if parent_capsule is None:
        _require(actor_reference is None, "first PPO plan unexpectedly uses an actor capsule")
    else:
        _require(
            type(actor_reference) is dict
            and set(actor_reference) == {"path", "sha256"}
            and actor_reference["path"] == parent_capsule["path"]
            and actor_reference["sha256"] == parent_capsule["sha256"],
            "PPO plan behavior capsule differs from the update parent",
        )

    summary = _bound_json(input_stamps, "summary")
    episodes = summary.get("episodes")
    _require(
        summary.get("schema_version") == 1
        and summary.get("kind") == SUMMARY_KIND
        and summary.get("ok") is True
        and summary.get("failure") is None
        and summary.get("attempts_requested") == EPISODES_PER_BATCH
        and summary.get("actor_sha256") == capsule["parent_actor_sha256"]
        and summary.get("plan_sha256") == input_stamps["plan"]["sha256"]
        and summary.get("rollout") == input_stamps["rollout"]
        and type(summary.get("accepted_rows")) is int
        and summary["accepted_rows"] >= EPISODES_PER_BATCH
        and type(episodes) is list
        and len(episodes) == EPISODES_PER_BATCH,
        "PPO collection summary is not a complete 32-episode behavior batch",
    )

    sampling = _bound_json(input_stamps, "sampling_audit")
    sampling_result = sampling.get("sampling")
    _require(
        sampling.get("schema_version") == 1
        and sampling.get("kind") == SAMPLING_AUDIT_KIND
        and sampling.get("ok") is True
        and sampling.get("complete_32_episode_batch") is True
        and sampling.get("eligible_for_separate_update_admission") is True
        and sampling.get("interface_proof_only") is False
        and sampling.get("actor_sha256") == capsule["parent_actor_sha256"]
        and sampling.get("plan") == input_stamps["plan"]
        and sampling.get("rollout") == input_stamps["rollout"]
        and sampling.get("summary") == input_stamps["summary"]
        and type(sampling_result) is dict
        and sampling_result.get("episodes") == EPISODES_PER_BATCH
        and sampling_result.get("rows") == summary["accepted_rows"]
        and sampling_result.get("sample_regeneration_exact") is True
        and sampling_result.get("executed_limiter_recursion_exact") is True
        and sampling_result.get("observation_and_frame_chains_exact") is True
        and sampling_result.get("current_generation_terminal_scores_recomputed") is True
        and sampling_result.get("raw_steering_max_abs_error") == 0.0
        and sampling_result.get("single_core_log_prob_max_abs_error") == 0.0
        and sampling_result.get("requested_action_max_abs_error") == 0.0,
        "PPO sampling audit is not an exact complete 32-episode proof",
    )

    custody = _bound_json(input_stamps, "custody_audit")
    checks = custody.get("checks")
    covered = custody.get("inputs")
    rows = list(covered.values()) if type(covered) is dict else covered
    _require(
        custody.get("schema_version") == 1
        and custody.get("kind") == CUSTODY_AUDIT_KIND
        and custody.get("ok") is True
        and custody.get("complete_32_episode_batch") is True
        and custody.get("errors") == []
        and custody.get("official_pb_claimed") is False
        and type(checks) is dict
        and bool(checks)
        and all(value is True for value in checks.values())
        and type(rows) is list,
        "PPO custody audit is not a clean complete-32 proof",
    )
    custody_rows = cast(list[Any], rows)
    custody_stamps = {
        row["path"]: row
        for row in custody_rows
        if type(row) is dict and set(row) == {"path", "sha256", "size_bytes", "mtime_ns"}
    }
    for role in ("plan", "rollout", "summary", "custody", "execution"):
        source_stamp = input_stamps[role]
        _require(
            custody_stamps.get(source_stamp["path"]) == source_stamp,
            f"PPO custody audit omits exact {role} input",
        )


def _validate_metrics(
    *,
    capsule: dict[str, Any],
    capsule_stamp: ImmutableFileStamp,
    report_stamp: ImmutableFileStamp,
    report: dict[str, Any],
) -> tuple[ImmutableFileStamp, dict[str, Any]]:
    _require(
        set(report) == COMMIT_KEYS
        and report["schema_version"] == 1
        and report["kind"] == COMMIT_KIND
        and report["ok"] is True
        and report["source_checkpoint_sha256"] == capsule["source_checkpoint_sha256"]
        and report["promotable"] is False
        and report["resume_eligible"] is False
        and report["official_pb_claimed"] is False,
        "PPO completion receipt schema or authority differs",
    )
    _require(report["capsule"] == _stamp_payload(capsule_stamp), "commit capsule stamp differs")
    metrics_row = _historical_stamp(report["metrics"], context="PPO metrics", rehash=True)
    metrics_stamp = immutable_file_stamp(metrics_row["path"])
    metrics = _load_json_object(metrics_stamp, context="PPO metrics")
    _require(
        set(metrics) == METRICS_KEYS
        and metrics["schema_version"] == 1
        and metrics["kind"] == METRICS_KIND
        and metrics["ok"] is True
        and metrics["batch_index"] == capsule["batch_index"]
        and metrics["source_checkpoint_sha256"] == capsule["source_checkpoint_sha256"]
        and metrics["capsule"] == _stamp_payload(capsule_stamp)
        and metrics["input_stamps"] == capsule["input_stamps"]
        and metrics["hyperparameters"] == HYPERPARAMETERS
        and metrics["parent_capsule"] == capsule["parent_capsule"]
        and metrics["all_32_attempts_included"] is True
        and metrics["capsule_reload_verified"] is True
        and metrics["controls_or_processes_accessed"] is False
        and metrics["production_replay_writes"] is False
        and metrics["sac_state_included"] is False
        and metrics["promotable"] is False
        and metrics["resume_eligible"] is False
        and metrics["official_pb_claimed"] is False
        and metrics["deterministic_health_gate_required_before_next_batch"] is True,
        "PPO metrics schema, provenance, or authority differs",
    )
    result = metrics["results"]
    _require(type(result) is dict and set(result) == RESULT_KEYS, "PPO result schema differs")
    _require(
        result["source_actor_sha256"] == capsule["parent_actor_sha256"]
        and result["candidate_actor_sha256"] == capsule["actor_sha256"]
        and result["optimizer_sha256"] == capsule["ppo_optimizer_sha256"]
        and result["diagnostic_only"] is True
        and result["resume_eligible"] is False
        and result["promotable"] is False
        and result["official_pb_claimed"] is False
        and type(result["episode_scores"]) is list
        and len(result["episode_scores"]) == EPISODES_PER_BATCH
        and type(result["episode_advantages"]) is list
        and len(result["episode_advantages"]) == EPISODES_PER_BATCH
        and all(
            type(value) is float and math.isfinite(value)
            for value in result["episode_scores"] + result["episode_advantages"]
        )
        and type(result["score_std"]) is float
        and math.isfinite(result["score_std"])
        and result["score_std"] >= 0.0
        and type(result["old_log_prob_max_abs_error"]) is float
        and math.isfinite(result["old_log_prob_max_abs_error"])
        and result["old_log_prob_max_abs_error"] >= 0.0
        and type(result["batch_log_prob_roundoff_max_abs_error"]) is float
        and math.isfinite(result["batch_log_prob_roundoff_max_abs_error"])
        and result["batch_log_prob_roundoff_max_abs_error"] >= 0.0
        and type(result["row_count"]) is int
        and result["row_count"] >= EPISODES_PER_BATCH,
        "PPO result identity, outcomes, or authority differs",
    )
    epochs = result["epochs"]
    _require(type(epochs) is list, "PPO epochs must be a list")
    no_op = result["no_op"]
    _require(type(no_op) is bool, "PPO no-op flag must be boolean")
    if no_op:
        _require(
            result["no_op_reason"] == "zero_episode_score_variance"
            and result["score_std"] <= 1.0e-12
            and epochs == []
            and capsule["actor_sha256"] == capsule["parent_actor_sha256"]
            and metrics["actor_changed"] is False
            and metrics["accepted_epochs"] == 0,
            "PPO zero-variance no-op evidence differs",
        )
        accepted = 0
    else:
        _require(
            result["no_op_reason"] is None
            and result["score_std"] > 1.0e-12
            and 1 <= len(epochs) <= EPOCHS,
            "PPO non-no-op epoch coverage differs",
        )
        accepted = 0
        rejected = False
        for index, epoch in enumerate(epochs, start=1):
            _require(
                type(epoch) is dict
                and set(epoch) == EPOCH_KEYS
                and type(epoch["epoch_index"]) is int
                and epoch["epoch_index"] == index
                and type(epoch["accepted"]) is bool
                and type(epoch["rolled_back"]) is bool
                and epoch["accepted"] is not epoch["rolled_back"],
                "PPO epoch evidence differs",
            )
            for name in ("loss", "ratio_mean", "gradient_norm", "exact_kl"):
                value = epoch[name]
                _require(
                    value is None or (type(value) is float and math.isfinite(value)),
                    f"PPO epoch {name} is non-finite",
                )
            retained_actor = _sha(epoch["retained_actor_sha256"], context="retained actor")
            retained_optimizer = _sha(
                epoch["retained_optimizer_sha256"], context="retained optimizer"
            )
            if epoch["accepted"]:
                _require(
                    not rejected
                    and epoch["failure_reason"] is None
                    and type(epoch["loss"]) is float
                    and type(epoch["ratio_mean"]) is float
                    and type(epoch["gradient_norm"]) is float
                    and epoch["gradient_norm"] >= 0.0
                    and type(epoch["exact_kl"]) is float
                    and 0.0 <= epoch["exact_kl"] <= MAX_EXACT_KL
                    and _sha(epoch["post_step_actor_sha256"], context="post-step actor")
                    == retained_actor,
                    "accepted PPO epoch trace differs",
                )
                accepted += 1
            else:
                previous_actor = (
                    capsule["parent_actor_sha256"]
                    if index == 1
                    else epochs[index - 2]["retained_actor_sha256"]
                )
                previous_optimizer = (
                    None if index == 1 else epochs[index - 2]["retained_optimizer_sha256"]
                )
                _require(
                    not rejected
                    and index == len(epochs)
                    and type(epoch["failure_reason"]) is str
                    and bool(epoch["failure_reason"])
                    and retained_actor == previous_actor
                    and (previous_optimizer is None or retained_optimizer == previous_optimizer),
                    "rejected PPO epoch must be the final trace row",
                )
                if epoch["post_step_actor_sha256"] is not None:
                    _sha(epoch["post_step_actor_sha256"], context="rejected post-step actor")
                rejected = True
        _require(
            (rejected or len(epochs) == EPOCHS)
            and epochs[-1]["retained_actor_sha256"] == capsule["actor_sha256"]
            and epochs[-1]["retained_optimizer_sha256"] == capsule["ppo_optimizer_sha256"],
            "final PPO epoch does not bind serialized actor and optimizer",
        )
    _require(
        type(metrics["accepted_epochs"]) is int
        and metrics["accepted_epochs"] == accepted
        and metrics["actor_changed"] is (capsule["actor_sha256"] != capsule["parent_actor_sha256"])
        and type(metrics["genuine_nonfinishes"]) is int
        and 0 <= metrics["genuine_nonfinishes"] <= EPISODES_PER_BATCH
        and metrics["fresh_ppo_optimizer"] is (capsule["batch_index"] == 1),
        "PPO aggregate update metrics differ",
    )
    _validate_historical_manifests(capsule, metrics)
    require_immutable_file_unchanged(report_stamp)
    require_immutable_file_unchanged(metrics_stamp)
    return metrics_stamp, metrics


def load_frozen_episodic_ppo_policy(
    *,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    ppo_actor_path: str | Path,
    expected_ppo_actor_sha256: str,
    ppo_report_path: str | Path,
    expected_ppo_report_sha256: str,
    expected_actor_sha256: str,
) -> tuple[FrozenDeterministicSACPolicy, FrozenEpisodicPPOSource]:
    """Authenticate source + completed PPO update, then expose frozen inference."""

    parent_policy, parent = load_frozen_final_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
    )
    capsule_stamp = immutable_file_stamp(ppo_actor_path)
    report_stamp = immutable_file_stamp(ppo_report_path)
    _require(capsule_stamp.sha256 == expected_ppo_actor_sha256, "PPO capsule SHA differs")
    _require(report_stamp.sha256 == expected_ppo_report_sha256, "PPO report SHA differs")
    import torch

    rng_before = torch.random.get_rng_state().clone()
    try:
        capsule = torch.load(capsule_stamp.path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DeterministicEvaluationError("PPO capsule safe decoding failed") from exc
    _require(type(capsule) is dict and set(capsule) == CAPSULE_KEYS, "PPO capsule schema differs")
    _require(
        capsule["schema_version"] == 1
        and capsule["kind"] == CAPSULE_KIND
        and capsule["algorithm"] == ALGORITHM
        and capsule["source_checkpoint_sha256"] == parent.checkpoint.sha256
        and capsule["source_identity"] == asdict(parent)
        and capsule["hyperparameters"] == HYPERPARAMETERS
        and capsule["diagnostic_only"] is True
        and capsule["promotable"] is False
        and capsule["resume_eligible"] is False
        and capsule["official_pb_claimed"] is False
        and capsule["production_replay_writes"] is False
        and capsule["sac_state_included"] is False,
        "PPO capsule source, recipe, or authority differs",
    )
    _require(
        _sha(capsule["actor_sha256"], context="PPO actor") == expected_actor_sha256,
        "PPO actor digest differs from explicit expectation",
    )
    _sha(capsule["parent_actor_sha256"], context="PPO parent actor")
    _sha(capsule["ppo_optimizer_sha256"], context="PPO optimizer")
    _finite_tensor_tree(capsule["actor"], context="PPO actor")
    _finite_tensor_tree(capsule["ppo_optimizer"], context="PPO optimizer")
    _require(state_digest(capsule["actor"]) == capsule["actor_sha256"], "PPO actor digest differs")
    _require(
        state_digest(capsule["ppo_optimizer"]) == capsule["ppo_optimizer_sha256"],
        "PPO optimizer digest differs",
    )
    inputs = capsule["input_stamps"]
    _require(type(inputs) is dict and set(inputs) == INPUT_ROLES, "PPO input roles differ")
    bound_inputs = {
        role: _historical_stamp(value, context=f"PPO input {role}", rehash=True)
        for role, value in inputs.items()
    }
    lineage = _validate_lineage(capsule, parent, bound_inputs)
    _validate_update_inputs(capsule, bound_inputs)
    parent_capsule = capsule["parent_capsule"]
    if capsule["batch_index"] == 1:
        _require(
            parent_capsule is None and capsule["parent_actor_sha256"] == parent.parameter_digest,
            "first PPO batch does not descend from the strict source actor",
        )
    else:
        previous_stamp = _historical_stamp(
            parent_capsule, context="parent PPO capsule", rehash=True
        )
        previous = torch.load(previous_stamp["path"], map_location="cpu", weights_only=True)
        _require(
            type(previous) is dict
            and set(previous) == CAPSULE_KEYS
            and previous["kind"] == CAPSULE_KIND
            and previous["source_checkpoint_sha256"] == parent.checkpoint.sha256
            and previous["batch_index"] == capsule["batch_index"] - 1
            and previous["actor_sha256"] == capsule["parent_actor_sha256"]
            and previous["batch_lineage"] == capsule["batch_lineage"][:-1]
            and state_digest(previous["actor"]) == previous["actor_sha256"],
            "parent PPO capsule does not bind the prior isolated batch",
        )
    report = _load_json_object(report_stamp, context="PPO completion receipt")
    metrics_stamp, _metrics = _validate_metrics(
        capsule=capsule,
        capsule_stamp=capsule_stamp,
        report_stamp=report_stamp,
        report=report,
    )
    policy = FrozenDeterministicSACPolicy(
        observation_dim=parent.observation_dim,
        hidden_sizes=config.algorithm.hidden_sizes,
        actor_state=capsule["actor"],
        source_checkpoint_sha256=capsule_stamp.sha256,
        algorithm_name=config.algorithm.name,
        pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
        model_layout=copy.deepcopy(parent_policy.model_layout),
    )
    _require(
        parent_policy.require_unchanged() == parent.parameter_digest,
        "strict source actor changed during PPO admission",
    )
    _require(
        policy.require_unchanged() == expected_actor_sha256, "constructed PPO actor digest differs"
    )
    _require(
        torch.equal(rng_before, torch.random.get_rng_state()),
        "PPO deterministic admission consumed global Torch RNG",
    )
    require_immutable_file_unchanged(parent.checkpoint)
    require_immutable_file_unchanged(capsule_stamp)
    require_immutable_file_unchanged(report_stamp)
    require_immutable_file_unchanged(metrics_stamp)
    return policy, FrozenEpisodicPPOSource(
        parent=parent,
        capsule=capsule_stamp,
        report=report_stamp,
        metrics=metrics_stamp,
        parameter_digest=policy.require_unchanged(),
        parent_actor_sha256=capsule["parent_actor_sha256"],
        ppo_optimizer_sha256=capsule["ppo_optimizer_sha256"],
        batch_index=capsule["batch_index"],
        batch_lineage=lineage,
        input_stamps=bound_inputs,
        historical_runtime_sources=copy.deepcopy(capsule["runtime_sources"]),
    )


def verify_frozen_episodic_ppo_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenEpisodicPPOSource,
    config: ProjectConfig,
    migration_bundle_path: str | Path,
    expected_parent_sha256: str,
    expected_distributed_identity_sha256: str,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    run_id: str,
    lineage_id: str,
    ppo_actor_path: str | Path,
    expected_ppo_actor_sha256: str,
    ppo_report_path: str | Path,
    expected_ppo_report_sha256: str,
    expected_actor_sha256: str,
) -> FrozenEpisodicPPOSource:
    """Reauthenticate active actor, strict parent, capsule, metrics, and commit."""

    _require(
        policy.require_unchanged() == before.parameter_digest,
        "active PPO actor changed during deterministic evaluation",
    )
    require_immutable_file_unchanged(before.parent.checkpoint)
    require_immutable_file_unchanged(before.capsule)
    require_immutable_file_unchanged(before.report)
    require_immutable_file_unchanged(before.metrics)
    reloaded, after = load_frozen_episodic_ppo_policy(
        config=config,
        migration_bundle_path=migration_bundle_path,
        expected_parent_sha256=expected_parent_sha256,
        expected_distributed_identity_sha256=expected_distributed_identity_sha256,
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        run_id=run_id,
        lineage_id=lineage_id,
        ppo_actor_path=ppo_actor_path,
        expected_ppo_actor_sha256=expected_ppo_actor_sha256,
        ppo_report_path=ppo_report_path,
        expected_ppo_report_sha256=expected_ppo_report_sha256,
        expected_actor_sha256=expected_actor_sha256,
    )
    reloaded.require_unchanged()
    _require(after == before, "PPO actor or completed update provenance changed")
    return after
