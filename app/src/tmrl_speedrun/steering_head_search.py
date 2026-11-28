"""One bounded, critic-free antithetic steering-head proposal from an audited actor.

These are frozen diagnostic actors, never learner/checkpoint/production artifacts.
The source replay supplies only an own-gameplay observation panel for a prospective
action-change bound. No value, reward, outcome, optimizer, or demonstration is used.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.config import ProjectConfig, config_summary, load_config
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.evaluation import (
    DeterministicEvaluationError,
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    _load_resume_state,
    _torch,
    immutable_file_stamp,
    load_frozen_final_policy,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.training import _continuation_identity

CAPSULE_KIND = "tmrl_critic_free_steering_head_search_actor_v1"
REPORT_KIND = "tmrl_critic_free_steering_head_search_report_v1"
PRIVATE_SEED = 2026101201
MAX_PANEL_STEERING_DELTA = 0.02
ROLES = ("plus", "minus")
SOURCE_FIELDS = frozenset({
    "config", "migration_bundle_path", "expected_parent_sha256",
    "expected_distributed_identity_sha256", "checkpoint_path",
    "expected_checkpoint_sha256", "run_id", "lineage_id",
})
SEARCH_RECIPE: dict[str, Any] = {
    "schema_version": 1,
    "private_torch_seed": PRIVATE_SEED,
    "direction_dimension": 65,
    "direction_dtype": "float64",
    "direction_normalization": "euclidean_unit_norm",
    "changed_coordinates": ["steering_head.weight[0,:]", "steering_head.bias[0]"],
    "initial_magnitude": 0.02,
    "magnitude_rule": "initial/max(1,max_abs_hidden_direction); halve_until_panel_bound",
    "max_calibration_halvings": 8,
    "max_panel_requested_steering_delta": MAX_PANEL_STEERING_DELTA,
    "panel_bound_is_not_global_or_counterfactual_value_truth": True,
    "panel_order": "occupied_physical_observations_then_next_observations",
    "screening_order": ["baseline_before", "plus", "minus", "baseline_after"],
    "screening_attempts_per_block": 3,
    "screening_max_laps": 12,
    "screening_rank": "mean_actual_episode_finish_time_ms_only_after_3of3_valid_finishes",
    "screening_required_control_interruptions": 0,
    "valid_nonfinish_is_retained_candidate_failure": True,
    "unsafe_boundary_aborts_protocol_without_replacement": True,
    "selected_actor_requires_separate_five_baseline_five_candidate_holdout": True,
    "holdout_max_laps": 10,
    "automatic_extension_or_promotion_authorized": False,
}
LEDGER: dict[str, Any] = {
    "parameter_search_proposals": 1,
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "normal_updates_advanced": 0,
    "production_rng_advanced": False,
    "live_evaluations_performed": 0,
}


class SteeringHeadSearchError(DeterministicEvaluationError):
    """A diagnostic proposal or its immutable source cannot be proved exactly."""


@dataclass(frozen=True, slots=True)
class FrozenSteeringHeadSearchSource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    paired_actor: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    config_file: ImmutableFileStamp
    parameter_digest: str
    role: str
    ledger: dict[str, Any]
    source_pins: dict[str, Any]


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise SteeringHeadSearchError(f"{label} must be a lowercase SHA-256")
    return value


def _same(actual: Any, expected: Any, label: str) -> None:
    try:
        equal = state_digest(actual) == state_digest(expected)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise SteeringHeadSearchError(f"{label} has an unsupported value") from exc
    if not equal:
        raise SteeringHeadSearchError(f"{label} differs from the exact source-bound reconstruction")


def _rng_digest() -> str:
    return state_digest((random.getstate(), np.random.get_state(), _torch().get_rng_state()))


def _arguments(source: dict[str, Any]) -> dict[str, Any]:
    if set(source) != SOURCE_FIELDS:
        raise SteeringHeadSearchError("steering-head search source arguments do not match schema")
    for name in ("expected_parent_sha256", "expected_distributed_identity_sha256",
                 "expected_checkpoint_sha256"):
        _sha256(source[name], name)
    for name in ("run_id", "lineage_id"):
        if not isinstance(source[name], str) or not source[name].strip():
            raise SteeringHeadSearchError(f"{name} must be a nonempty identity")
    if not isinstance(source["config"], ProjectConfig):
        raise SteeringHeadSearchError("steering-head search requires a ProjectConfig")
    return source


def _source(source: dict[str, Any]) -> tuple[
    FrozenDeterministicSACPolicy, FrozenPolicySource, ImmutableFileStamp, ImmutableFileStamp,
    dict[str, Any], NDArray[np.float32],
]:
    config: ProjectConfig = source["config"]
    config_stamp = immutable_file_stamp(config.source_path)
    bundle_stamp = immutable_file_stamp(source["migration_bundle_path"])
    _same(config_summary(config), config_summary(load_config(config.source_path)), "config file")
    policy, parent = load_frozen_final_policy(**source)
    identity = _continuation_identity(config, observation_dim=parent.observation_dim)
    if identity["sha256"] != source["expected_distributed_identity_sha256"]:
        raise SteeringHeadSearchError("steering-head search config identity mismatch")
    actor = policy.actor.state_dict()
    if (
        config.algorithm.name != "qrsac"
        or config.algorithm.hidden_sizes != (64, 64)
        or config.algorithm.pedal_modes != 4
        or config.algorithm.hybrid_mode_distribution != "joint_residual_v1"
        or parent.observation_dim != 106
        or actor.get("steering_head.weight") is None
        or actor["steering_head.weight"].shape != (2, 64)
        or actor["steering_head.bias"].shape != (2,)
    ):
        raise SteeringHeadSearchError("steering-head search requires the audited 106/64/64 actor")
    # The public frozen loader deliberately exposes no replay. A second strict payload
    # admission reads only its validated replay arrays; no learner/network is constructed.
    _bundle, resume, second_stamp = _load_resume_state(**source)
    if second_stamp != parent.checkpoint or resume.core_state_sha256 != parent.core_state_sha256:
        raise SteeringHeadSearchError("source checkpoint changed between strict admissions")
    replay = resume.payload["replay"]
    size = replay["size"]
    data = replay["data"]
    if type(size) is not int or size < 1:
        raise SteeringHeadSearchError("own-gameplay replay observation panel is empty or invalid")
    arrays = [np.asarray(data[name]) for name in ("observations", "next_observations")]
    if any(value.shape != (size, 106) or value.dtype.kind != "f"
           or not np.isfinite(value).all() for value in arrays):
        raise SteeringHeadSearchError("own-gameplay replay observation panel is invalid")
    panel = np.concatenate(arrays, axis=0).astype(np.float32)
    if not np.isfinite(panel).all() or np.any(np.abs(panel) > 5.0):
        raise SteeringHeadSearchError("observation panel contradicts the normalized input contract")
    pins = {
        "checkpoint_path": str(parent.checkpoint.path),
        "checkpoint_sha256": parent.checkpoint.sha256,
        "source_actor_sha256": parent.parameter_digest,
        "source_core_state_sha256": parent.core_state_sha256,
        "config_path": str(config_stamp.path),
        "config_file_sha256": config_stamp.sha256,
        "config_summary_sha256": state_digest(config_summary(config)),
        "migration_bundle_path": str(bundle_stamp.path),
        "migration_bundle_sha256": bundle_stamp.sha256,
        "expected_parent_sha256": source["expected_parent_sha256"],
        "distributed_identity_sha256": source["expected_distributed_identity_sha256"],
        "run_id": source["run_id"],
        "lineage_id": source["lineage_id"],
    }
    for stamp in (parent.checkpoint, config_stamp, bundle_stamp):
        require_immutable_file_unchanged(stamp)
    policy.require_unchanged()
    return policy, parent, config_stamp, bundle_stamp, pins, panel


def _policy(
    config: ProjectConfig, state: dict[str, Any], source_hash: str,
) -> FrozenDeterministicSACPolicy:
    return FrozenDeterministicSACPolicy(
        observation_dim=106, hidden_sizes=config.algorithm.hidden_sizes,
        actor_state=state, source_checkpoint_sha256=source_hash,
        algorithm_name=config.algorithm.name, pedal_modes=config.algorithm.pedal_modes,
        hybrid_mode_distribution=config.algorithm.hybrid_mode_distribution,
    )


def _panel_actions(
    policy: FrozenDeterministicSACPolicy, panel: NDArray[np.float32],
) -> NDArray[np.float32]:
    torch = _torch()
    values = []
    with torch.inference_mode():
        for start in range(0, len(panel), 1024):
            actions = policy.actor.deterministic(torch.as_tensor(panel[start:start + 1024]))
            values.append(actions.detach().cpu().numpy().copy())
    result = np.concatenate(values, axis=0)
    if result.shape != (len(panel), 3) or not np.isfinite(result).all():
        raise SteeringHeadSearchError("frozen proposal produced invalid panel actions")
    policy.require_unchanged()
    return np.asarray(result, dtype=np.float32)


def _paired_states(base: dict[str, Any], direction: Any, magnitude: float) -> dict[str, Any]:
    output = {}
    for role, sign in (("plus", 1.0), ("minus", -1.0)):
        actor = {name: value.detach().cpu().clone() for name, value in base.items()}
        delta = (direction * (sign * magnitude)).to(dtype=actor["steering_head.weight"].dtype)
        actor["steering_head.weight"][0].add_(delta[:64])
        actor["steering_head.bias"][0].add_(delta[64])
        if any(not bool(_torch().isfinite(value).all()) for value in actor.values()):
            raise SteeringHeadSearchError("nonfinite actor proposal")
        output[role] = actor
    return output


def _generation(source: dict[str, Any]) -> tuple[
    dict[str, dict[str, Any]], dict[str, Any],
    tuple[FrozenPolicySource, ImmutableFileStamp, ImmutableFileStamp],
]:
    torch = _torch()
    config: ProjectConfig = source["config"]
    baseline, parent, config_stamp, bundle_stamp, pins, panel = _source(source)
    baseline_actions = _panel_actions(baseline, panel)
    generator = torch.Generator(device="cpu").manual_seed(PRIVATE_SEED)
    direction = torch.randn(65, generator=generator, dtype=torch.float64)
    direction = direction / torch.linalg.vector_norm(direction)
    projection_max = 0.0
    with torch.inference_mode():
        for start in range(0, len(panel), 1024):
            hidden = baseline.actor.trunk(torch.as_tensor(panel[start:start + 1024])).double()
            projection = hidden @ direction[:64] + direction[64]
            projection_max = max(projection_max, float(projection.abs().max()))
    if not math.isfinite(projection_max):
        raise SteeringHeadSearchError("nonfinite calibration projection")
    magnitude = MAX_PANEL_STEERING_DELTA / max(1.0, projection_max)
    base_state = baseline.actor.state_dict()
    stats: dict[str, Any] = {}
    for _halvings in range(9):
        states = _paired_states(base_state, direction, magnitude)
        stats = {}
        for role in ROLES:
            candidate = _policy(config, states[role], parent.checkpoint.sha256)
            actions = _panel_actions(candidate, panel)
            if not np.array_equal(actions[:, 1:], baseline_actions[:, 1:]):
                raise SteeringHeadSearchError("steering proposal changed panel pedal actions")
            delta = np.abs(actions[:, 0].astype(np.float64) - baseline_actions[:, 0])
            stats[role] = {
                "actor_sha256": candidate.parameter_digest(),
                "max_abs_requested_steering_delta": float(delta.max()),
                "mean_abs_requested_steering_delta": float(delta.mean()),
                "p90_abs_requested_steering_delta": float(np.quantile(delta, 0.9)),
                "changed_panel_rows": int(np.count_nonzero(delta)),
                "panel_pedals_exact": True,
            }
        if all(value["max_abs_requested_steering_delta"] <= MAX_PANEL_STEERING_DELTA
               for value in stats.values()):
            break
        magnitude *= 0.5
    else:
        raise SteeringHeadSearchError("bounded magnitude calibration failed")
    if not all(value["changed_panel_rows"] > 0 for value in stats.values()):
        raise SteeringHeadSearchError("steering proposal rounded to an unchanged actor")
    panel_proof = {
        "kind": "strict_checkpoint_own_replay_observations_no_rewards_or_outcomes",
        "row_count": len(panel), "observation_dim": 106, "dtype": "float32",
        "sha256": state_digest(panel), "ordering": SEARCH_RECIPE["panel_order"],
        "is_held_out_or_global_bound": False,
    }
    architecture = {
        "observation_dim": 106, "hidden_sizes": [64, 64], "algorithm_name": "qrsac",
        "pedal_modes": 4, "hybrid_mode_distribution": "joint_residual_v1",
    }
    pair_digests = {role: stats[role]["actor_sha256"] for role in ROLES}
    calibration = {
        "magnitude": magnitude, "halvings": _halvings,
        "max_abs_hidden_direction": projection_max,
        "direction_sha256": state_digest(direction),
    }
    capsules: dict[str, dict[str, Any]] = {}
    for role in ROLES:
        capsule = {
            "schema_version": 1, "kind": CAPSULE_KIND,
            "diagnostic_only": True, "resume_eligible": False, "promotable": False,
            "role": role, "architecture": architecture, "source_pins": pins,
            "recipe": SEARCH_RECIPE, "calibration": calibration, "panel": panel_proof,
            "direction": direction.clone(), "paired_actor_sha256": pair_digests,
            "panel_metrics": stats[role], "ledger": LEDGER, "actor": states[role],
        }
        capsule["integrity_sha256"] = state_digest(capsule)
        capsules[role] = copy.deepcopy(capsule)
    report = {
        "schema_version": 1, "kind": REPORT_KIND,
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
        "source_pins": pins, "architecture": architecture, "recipe": SEARCH_RECIPE,
        "calibration": calibration, "panel": panel_proof, "ledger_per_role": LEDGER,
        "roles": stats, "paired_actor_sha256": pair_digests,
        "source_and_global_rng_preserved": True,
        "no_policy_performance_or_live_authorization_claim": True,
    }
    for stamp in (parent.checkpoint, config_stamp, bundle_stamp):
        require_immutable_file_unchanged(stamp)
    baseline.require_unchanged()
    return capsules, copy.deepcopy(report), (parent, config_stamp, bundle_stamp)


def _seeded_generation(
    *, seed: int = PRIVATE_SEED, **source_arguments: Any
) -> tuple[
    dict[str, dict[str, Any]], dict[str, Any],
    tuple[FrozenPolicySource, ImmutableFileStamp, ImmutableFileStamp],
]:
    if type(seed) is not int or seed != PRIVATE_SEED:
        raise SteeringHeadSearchError("steering-head search seed differs from the fixed recipe")
    source = _arguments(source_arguments)
    rng_before = _rng_digest()
    try:
        return _generation(source)
    finally:
        if _rng_digest() != rng_before:
            raise SteeringHeadSearchError("offline proposal generation changed global RNG")


def create_steering_head_search_generation(
    *, seed: int = PRIVATE_SEED, **source_arguments: Any
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Reproduce paired actors and prospective panel evidence without writing any files."""

    capsules, report, _stamps = _seeded_generation(seed=seed, **source_arguments)
    return capsules, report


def _encode_capsule(capsule: dict[str, Any]) -> bytes:
    stream = io.BytesIO()
    _torch().save(capsule, stream)
    return stream.getvalue()


def _write_exclusive(path: Path, encoded: bytes) -> None:
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise OSError("short diagnostic write; partial evidence retained")
        handle.flush()
        os.fsync(handle.fileno())
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(encoded).digest():
        raise SteeringHeadSearchError("published diagnostic bytes changed")


def create_steering_head_search(
    *, output_root: str | Path, seed: int = PRIVATE_SEED, **source_arguments: Any
) -> dict[str, Any]:
    """Publish a new paired diagnostic, retaining any failed/partial publication."""

    root = Path(output_root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"diagnostic output root is not empty: {root}")
    capsules, report, (parent, config_stamp, bundle_stamp) = _seeded_generation(
        seed=seed, **source_arguments
    )
    encoded = {role: _encode_capsule(capsules[role]) for role in ROLES}
    report["artifacts"] = {
        role: {"filename": f"{role}.pt", "sha256": hashlib.sha256(encoded[role]).hexdigest(),
               "size_bytes": len(encoded[role])}
        for role in ROLES
    }
    report_bytes = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    source_stamps = (parent.checkpoint, config_stamp, bundle_stamp)
    for stamp in source_stamps:
        require_immutable_file_unchanged(stamp)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("diagnostic output root changed before publication")
    root.mkdir(parents=True, exist_ok=True)
    for role in ROLES:
        _write_exclusive(root / f"{role}.pt", encoded[role])
    _write_exclusive(root / "report.json", report_bytes)
    report_hash = hashlib.sha256(report_bytes).hexdigest()
    # Admission reconstructs and authenticates BOTH signs, so loading one is enough
    # to verify the paired publication without repeating full source/panel inference.
    load_frozen_steering_head_search_policy(
        **source_arguments, search_actor_path=root / "plus.pt",
        expected_search_actor_sha256=report["artifacts"]["plus"]["sha256"],
        expected_search_report_sha256=report_hash,
    )
    for stamp in source_stamps:
        require_immutable_file_unchanged(stamp)
    return {
        "report": str(root / "report.json"), "report_sha256": report_hash,
        "artifacts": {role: {"path": str(root / f"{role}.pt"),
                             **report["artifacts"][role]} for role in ROLES},
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
    }


def _read_pinned(path: Path, expected: str) -> tuple[bytes, ImmutableFileStamp]:
    _sha256(expected, "diagnostic expected hash")
    stamp = immutable_file_stamp(path)
    encoded = Path(stamp.path).read_bytes()
    if stamp.sha256 != expected or hashlib.sha256(encoded).hexdigest() != expected:
        raise SteeringHeadSearchError("diagnostic SHA-256 mismatch")
    require_immutable_file_unchanged(stamp)
    return encoded, stamp


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SteeringHeadSearchError("diagnostic report contains duplicate JSON keys")
        result[key] = value
    return result


def _finite_json(value: Any) -> None:
    if type(value) is float and not math.isfinite(value):
        raise SteeringHeadSearchError("diagnostic report contains a nonfinite value")
    if isinstance(value, dict):
        for item in value.values():
            _finite_json(item)
    elif isinstance(value, list):
        for item in value:
            _finite_json(item)


def load_frozen_steering_head_search_policy(
    *, search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenSteeringHeadSearchSource]:
    """Reconstruct both signed proposals before admitting one frozen actor for diagnosis."""

    source = _arguments(source_arguments)
    capsule_bytes, pilot = _read_pinned(Path(search_actor_path), expected_search_actor_sha256)
    report_bytes, report_stamp = _read_pinned(
        Path(pilot.path).parent / "report.json", expected_search_report_sha256
    )
    try:
        capsule = _torch().load(io.BytesIO(capsule_bytes), map_location="cpu", weights_only=True)
        report = json.loads(report_bytes, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise SteeringHeadSearchError("steering-head search diagnostic decoding failed") from exc
    _finite_json(report)
    if not isinstance(capsule, dict) or not isinstance(report, dict):
        raise SteeringHeadSearchError("diagnostic capsule/report must be objects")
    role = capsule.get("role")
    if type(role) is not str or role not in ROLES or Path(pilot.path).name != f"{role}.pt":
        raise SteeringHeadSearchError("diagnostic role or fixed artifact filename is invalid")
    rng_before = _rng_digest()
    try:
        expected_capsules, expected_report, stamps = _generation(source)
        _same(capsule, expected_capsules[role], "actor capsule mutation scope/recipe/panel")
        artifacts = report.get("artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != set(ROLES):
            raise SteeringHeadSearchError("paired diagnostic artifacts are missing")
        paired_stamps = {}
        for paired_role in ROLES:
            paired = artifacts[paired_role]
            if not isinstance(paired, dict) or set(paired) != {"filename", "sha256", "size_bytes"}:
                raise SteeringHeadSearchError("paired artifact descriptor schema is invalid")
            if (paired["filename"] != f"{paired_role}.pt" or type(paired["size_bytes"]) is not int
                    or paired["size_bytes"] < 1):
                raise SteeringHeadSearchError("paired artifact descriptor is invalid")
            paired_bytes, paired_stamp = _read_pinned(
                Path(pilot.path).parent / paired["filename"], paired["sha256"]
            )
            if len(paired_bytes) != paired["size_bytes"]:
                raise SteeringHeadSearchError("paired artifact byte size differs")
            try:
                paired_capsule = _torch().load(
                    io.BytesIO(paired_bytes), map_location="cpu", weights_only=True
                )
            except Exception as exc:
                raise SteeringHeadSearchError("paired actor safe decoding failed") from exc
            _same(paired_capsule, expected_capsules[paired_role], "paired signed actor")
            require_immutable_file_unchanged(paired_stamp)
            paired_stamps[paired_role] = paired_stamp
        if paired_stamps[role] != pilot:
            raise SteeringHeadSearchError("selected actor/report hash or stamp differs")
        expected_report["artifacts"] = artifacts
        _same(report, expected_report, "search report")
        config: ProjectConfig = source["config"]
        policy = _policy(config, capsule["actor"], pilot.sha256)
        parent, config_stamp, bundle_stamp = stamps
        result = FrozenSteeringHeadSearchSource(
            parent=parent, pilot=pilot, report=report_stamp, migration_bundle=bundle_stamp,
            paired_actor=paired_stamps["minus" if role == "plus" else "plus"],
            config_file=config_stamp, parameter_digest=policy.require_unchanged(), role=role,
            ledger=copy.deepcopy(capsule["ledger"]),
            source_pins=copy.deepcopy(capsule["source_pins"]),
        )
        for stamp in (*paired_stamps.values(), report_stamp, parent.checkpoint,
                      config_stamp, bundle_stamp):
            require_immutable_file_unchanged(stamp)
        return policy, result
    finally:
        if _rng_digest() != rng_before:
            raise SteeringHeadSearchError("diagnostic loading changed global RNG")


def verify_frozen_steering_head_search_policy_unchanged(
    *, policy: FrozenDeterministicSACPolicy, before: FrozenSteeringHeadSearchSource,
    search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> FrozenSteeringHeadSearchSource:
    """Check the live frozen actor and reload its full paired immutable provenance."""

    if policy.require_unchanged() != before.parameter_digest:
        raise SteeringHeadSearchError("active search actor differs from admitted diagnostic")
    for stamp in (before.pilot, before.paired_actor, before.report, before.parent.checkpoint,
                  before.config_file, before.migration_bundle):
        require_immutable_file_unchanged(stamp)
    reloaded, after = load_frozen_steering_head_search_policy(
        **source_arguments, search_actor_path=search_actor_path,
        expected_search_actor_sha256=expected_search_actor_sha256,
        expected_search_report_sha256=expected_search_report_sha256,
    )
    reloaded.require_unchanged()
    if after != before:
        raise SteeringHeadSearchError("search diagnostic or source changed during evaluation")
    return after


# The historical random-antithetic v1 protocol above is intentionally left intact.
# This is a separate, explicitly named protocol so old capsules, reports, and APIs
# retain their exact meaning.
STEERING_MEAN_GAIN_CASE = "radial_mean_gain_v1"
STEERING_MEAN_GAIN_CAPSULE_KIND = "tmrl_critic_free_steering_mean_gain_actor_v1"
STEERING_MEAN_GAIN_REPORT_KIND = "tmrl_critic_free_steering_mean_gain_report_v1"
STEERING_MEAN_GAIN_ROLES = ("gain_down", "gain_up")
STEERING_MEAN_GAIN_INITIAL_FRACTION = 0.05
STEERING_MEAN_GAIN_RECIPE: dict[str, Any] = {
    "schema_version": 1,
    "case": STEERING_MEAN_GAIN_CASE,
    "direction": "normalized_source_steering_mean_weight_row0_and_bias0",
    "direction_dimension": 65,
    "direction_dtype": "float64",
    "changed_coordinates": ["steering_head.weight[0,:]", "steering_head.bias[0]"],
    "candidate_rule": "source_mean_coordinates_times_one_plus_or_minus_gain_fraction",
    "initial_gain_fraction": STEERING_MEAN_GAIN_INITIAL_FRACTION,
    "gain_rule": "halve_both_roles_jointly_until_panel_bound",
    "max_calibration_halvings": 8,
    "max_panel_requested_steering_delta": MAX_PANEL_STEERING_DELTA,
    "panel_bound_is_not_global_or_counterfactual_value_truth": True,
    "panel_order": "occupied_physical_observations_then_next_observations",
    "uses_private_or_production_rng": False,
    "screening_order": ["baseline_before", "gain_down", "gain_up", "baseline_after"],
    "screening_attempts_per_block": 5,
    "screening_max_laps": 20,
    "screening_required_control_interruptions": 0,
    "source_block_drift_limit_ms": 250,
    "candidate_required_mean_and_median_gain_vs_each_source_block_ms": 100,
    "candidate_best_regression_limit_ms": 250,
    "valid_nonfinish_is_retained_candidate_failure": True,
    "unsafe_boundary_aborts_protocol_without_replacement": True,
    "automatic_extension_or_promotion_authorized": False,
}
STEERING_MEAN_GAIN_LEDGER: dict[str, Any] = {
    "parameter_search_proposals": 1,
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "normal_updates_advanced": 0,
    "production_rng_advanced": False,
    "live_evaluations_performed": 0,
}


@dataclass(frozen=True, slots=True)
class FrozenSteeringMeanGainSource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    paired_actor: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    config_file: ImmutableFileStamp
    parameter_digest: str
    case: str
    role: str
    ledger: dict[str, Any]
    source_pins: dict[str, Any]


def _steering_mean_vector(base: dict[str, Any]) -> tuple[Any, Any, float, int]:
    torch = _torch()
    vector = torch.cat((
        base["steering_head.weight"][0].detach().cpu().double(),
        base["steering_head.bias"][:1].detach().cpu().double(),
    ))
    if vector.shape != (65,) or not bool(torch.isfinite(vector).all()):
        raise SteeringHeadSearchError("source steering-mean vector is nonfinite or malformed")
    radius = float(torch.linalg.vector_norm(vector))
    if not math.isfinite(radius) or radius <= torch.finfo(torch.float64).tiny:
        raise SteeringHeadSearchError("source steering-mean vector has zero radius")
    direction = vector / radius
    if not bool(torch.isfinite(direction).all()):
        raise SteeringHeadSearchError("source steering-mean direction is nonfinite")
    return vector, direction, radius, int(torch.count_nonzero(vector))


def _steering_mean_gain_states(
    base: dict[str, Any], gain_fraction: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, float], dict[str, int]]:
    torch = _torch()
    if not math.isfinite(gain_fraction) or not 0.0 < gain_fraction < 1.0:
        raise SteeringHeadSearchError("steering-mean gain fraction is invalid")
    factors = {"gain_down": 1.0 - gain_fraction, "gain_up": 1.0 + gain_fraction}
    output: dict[str, dict[str, Any]] = {}
    changed_counts: dict[str, int] = {}
    for role in STEERING_MEAN_GAIN_ROLES:
        actor = {name: value.detach().cpu().clone() for name, value in base.items()}
        factor = factors[role]
        expected_weight = (
            base["steering_head.weight"][0].detach().cpu().double() * factor
        ).to(dtype=actor["steering_head.weight"].dtype)
        expected_bias = (
            base["steering_head.bias"][0].detach().cpu().double() * factor
        ).to(dtype=actor["steering_head.bias"].dtype)
        actor["steering_head.weight"][0].copy_(expected_weight)
        actor["steering_head.bias"][0].copy_(expected_bias)
        if set(actor) != set(base):
            raise SteeringHeadSearchError("steering-mean proposal changed actor tensor keys")
        for name, source_value in base.items():
            candidate = actor[name]
            if name == "steering_head.weight":
                if (not torch.equal(candidate[0], expected_weight)
                        or not torch.equal(candidate[1], source_value.detach().cpu()[1])):
                    raise SteeringHeadSearchError("steering-mean weight reconstruction failed")
            elif name == "steering_head.bias":
                if (not torch.equal(candidate[0], expected_bias)
                        or not torch.equal(candidate[1], source_value.detach().cpu()[1])):
                    raise SteeringHeadSearchError("steering-mean bias reconstruction failed")
            elif not torch.equal(candidate, source_value.detach().cpu()):
                raise SteeringHeadSearchError("steering-mean proposal changed a non-target tensor")
            if not bool(torch.isfinite(candidate).all()):
                raise SteeringHeadSearchError("nonfinite steering-mean actor proposal")
        changed = sum(
            int(torch.count_nonzero(actor[name] != source_value.detach().cpu()))
            for name, source_value in base.items()
        )
        if changed < 1:
            raise SteeringHeadSearchError("steering-mean proposal rounded to an unchanged actor")
        changed_counts[role] = changed
        output[role] = actor
    return output, factors, changed_counts


def _steering_mean_gain_generation(source: dict[str, Any]) -> tuple[
    dict[str, dict[str, Any]], dict[str, Any],
    tuple[FrozenPolicySource, ImmutableFileStamp, ImmutableFileStamp],
]:
    config: ProjectConfig = source["config"]
    baseline, parent, config_stamp, bundle_stamp, pins, panel = _source(source)
    baseline_actions = _panel_actions(baseline, panel)
    base_state = baseline.actor.state_dict()
    source_vector, direction, radius, nonzero_coordinates = _steering_mean_vector(base_state)
    stats: dict[str, Any] = {}
    factors: dict[str, float] = {}
    changed_counts: dict[str, int] = {}
    gain_fraction = STEERING_MEAN_GAIN_INITIAL_FRACTION
    states: dict[str, dict[str, Any]] = {}
    for _halvings in range(STEERING_MEAN_GAIN_RECIPE["max_calibration_halvings"] + 1):
        states, factors, changed_counts = _steering_mean_gain_states(base_state, gain_fraction)
        stats = {}
        for role in STEERING_MEAN_GAIN_ROLES:
            candidate = _policy(config, states[role], parent.checkpoint.sha256)
            actions = _panel_actions(candidate, panel)
            if not np.array_equal(actions[:, 1:], baseline_actions[:, 1:]):
                raise SteeringHeadSearchError("steering-mean proposal changed panel pedal actions")
            delta = np.abs(actions[:, 0].astype(np.float64) - baseline_actions[:, 0])
            stats[role] = {
                "actor_sha256": candidate.parameter_digest(),
                "gain_factor": factors[role],
                "max_abs_requested_steering_delta": float(delta.max()),
                "mean_abs_requested_steering_delta": float(delta.mean()),
                "p90_abs_requested_steering_delta": float(np.quantile(delta, 0.9)),
                "changed_panel_rows": int(np.count_nonzero(delta)),
                "changed_mean_coordinates": changed_counts[role],
                "panel_pedals_exact": True,
            }
        if all(
            value["max_abs_requested_steering_delta"] <= MAX_PANEL_STEERING_DELTA
            for value in stats.values()
        ):
            break
        gain_fraction *= 0.5
    else:
        raise SteeringHeadSearchError("bounded steering-mean gain calibration failed")
    if not all(value["changed_panel_rows"] > 0 for value in stats.values()):
        raise SteeringHeadSearchError("steering-mean proposal did not change panel steering")
    panel_proof = {
        "kind": "strict_checkpoint_own_replay_observations_no_rewards_or_outcomes",
        "row_count": len(panel), "observation_dim": 106, "dtype": "float32",
        "sha256": state_digest(panel), "ordering": STEERING_MEAN_GAIN_RECIPE["panel_order"],
        "is_held_out_or_global_bound": False,
    }
    architecture = {
        "observation_dim": 106, "hidden_sizes": [64, 64], "algorithm_name": "qrsac",
        "pedal_modes": 4, "hybrid_mode_distribution": "joint_residual_v1",
    }
    pair_digests = {
        role: stats[role]["actor_sha256"] for role in STEERING_MEAN_GAIN_ROLES
    }
    calibration = {
        "initial_gain_fraction": STEERING_MEAN_GAIN_INITIAL_FRACTION,
        "gain_fraction": gain_fraction,
        "gain_factors": factors,
        "halvings": _halvings,
        "source_mean_vector_sha256": state_digest(source_vector),
        "source_mean_vector_norm": radius,
        "source_nonzero_coordinates": nonzero_coordinates,
        "direction_sha256": state_digest(direction),
    }
    capsules: dict[str, dict[str, Any]] = {}
    for role in STEERING_MEAN_GAIN_ROLES:
        capsule = {
            "schema_version": 1, "kind": STEERING_MEAN_GAIN_CAPSULE_KIND,
            "case": STEERING_MEAN_GAIN_CASE,
            "diagnostic_only": True, "resume_eligible": False, "promotable": False,
            "role": role, "architecture": architecture, "source_pins": pins,
            "recipe": STEERING_MEAN_GAIN_RECIPE, "calibration": calibration,
            "panel": panel_proof, "paired_actor_sha256": pair_digests,
            "panel_metrics": stats[role], "ledger": STEERING_MEAN_GAIN_LEDGER,
            "actor": states[role],
        }
        capsule["integrity_sha256"] = state_digest(capsule)
        capsules[role] = copy.deepcopy(capsule)
    report = {
        "schema_version": 1, "kind": STEERING_MEAN_GAIN_REPORT_KIND,
        "case": STEERING_MEAN_GAIN_CASE,
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
        "source_pins": pins, "architecture": architecture,
        "recipe": STEERING_MEAN_GAIN_RECIPE, "calibration": calibration,
        "panel": panel_proof, "ledger_per_role": STEERING_MEAN_GAIN_LEDGER,
        "roles": stats, "paired_actor_sha256": pair_digests,
        "source_actor_replay_and_global_runtime_state_preserved": True,
        "no_policy_performance_or_live_authorization_claim": True,
    }
    for stamp in (parent.checkpoint, config_stamp, bundle_stamp):
        require_immutable_file_unchanged(stamp)
    baseline.require_unchanged()
    return capsules, copy.deepcopy(report), (parent, config_stamp, bundle_stamp)


def _runtime_proof() -> tuple[str, int, bool]:
    torch = _torch()
    return _rng_digest(), torch.get_num_threads(), torch.is_grad_enabled()


def _require_runtime_proof_unchanged(
    before: tuple[str, int, bool], label: str,
) -> None:
    if _runtime_proof() != before:
        raise SteeringHeadSearchError(f"{label} changed global RNG, thread, or grad state")


def _safe_steering_mean_gain_generation(
    **source_arguments: Any,
) -> tuple[
    dict[str, dict[str, Any]], dict[str, Any],
    tuple[FrozenPolicySource, ImmutableFileStamp, ImmutableFileStamp],
]:
    source = _arguments(source_arguments)
    runtime_before = _runtime_proof()
    try:
        return _steering_mean_gain_generation(source)
    finally:
        _require_runtime_proof_unchanged(runtime_before, "steering-mean gain generation")


def create_steering_mean_gain_generation(
    **source_arguments: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Reproduce the radial actor pair and prospective panel evidence without writing files."""

    capsules, report, _stamps = _safe_steering_mean_gain_generation(**source_arguments)
    return capsules, report


def create_steering_mean_gain_search(
    *, output_root: str | Path, **source_arguments: Any,
) -> dict[str, Any]:
    """Publish a new radial pair while retaining any failed/partial publication."""

    runtime_before = _runtime_proof()
    try:
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(f"diagnostic output root is not empty: {root}")
        capsules, report, (parent, config_stamp, bundle_stamp) = (
            _safe_steering_mean_gain_generation(**source_arguments)
        )
        encoded = {
            role: _encode_capsule(capsules[role]) for role in STEERING_MEAN_GAIN_ROLES
        }
        report["artifacts"] = {
            role: {
                "filename": f"{role}.pt",
                "sha256": hashlib.sha256(encoded[role]).hexdigest(),
                "size_bytes": len(encoded[role]),
            }
            for role in STEERING_MEAN_GAIN_ROLES
        }
        report_bytes = (
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
        source_stamps = (parent.checkpoint, config_stamp, bundle_stamp)
        for stamp in source_stamps:
            require_immutable_file_unchanged(stamp)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("diagnostic output root changed before publication")
        root.mkdir(parents=True, exist_ok=True)
        for role in STEERING_MEAN_GAIN_ROLES:
            _write_exclusive(root / f"{role}.pt", encoded[role])
        _write_exclusive(root / "report.json", report_bytes)
        report_hash = hashlib.sha256(report_bytes).hexdigest()
        load_frozen_steering_mean_gain_policy(
            **source_arguments,
            search_actor_path=root / "gain_down.pt",
            expected_search_actor_sha256=report["artifacts"]["gain_down"]["sha256"],
            expected_search_report_sha256=report_hash,
        )
        for stamp in source_stamps:
            require_immutable_file_unchanged(stamp)
        return {
            "case": STEERING_MEAN_GAIN_CASE,
            "capsule_kind": STEERING_MEAN_GAIN_CAPSULE_KIND,
            "report_kind": STEERING_MEAN_GAIN_REPORT_KIND,
            "report": str(root / "report.json"),
            "report_sha256": report_hash,
            "artifacts": {
                role: {"path": str(root / f"{role}.pt"), **report["artifacts"][role]}
                for role in STEERING_MEAN_GAIN_ROLES
            },
            "diagnostic_only": True, "resume_eligible": False, "promotable": False,
        }
    finally:
        _require_runtime_proof_unchanged(runtime_before, "steering-mean gain publication")


def _load_frozen_steering_mean_gain_policy_impl(
    *, search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenSteeringMeanGainSource]:
    """Reconstruct both radial proposals before admitting one frozen diagnostic actor."""

    source = _arguments(source_arguments)
    capsule_bytes, pilot = _read_pinned(Path(search_actor_path), expected_search_actor_sha256)
    report_bytes, report_stamp = _read_pinned(
        Path(pilot.path).parent / "report.json", expected_search_report_sha256
    )
    try:
        capsule = _torch().load(io.BytesIO(capsule_bytes), map_location="cpu", weights_only=True)
        report = json.loads(report_bytes, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise SteeringHeadSearchError("steering-mean gain diagnostic decoding failed") from exc
    _finite_json(report)
    if not isinstance(capsule, dict) or not isinstance(report, dict):
        raise SteeringHeadSearchError("steering-mean gain capsule/report must be objects")
    if (
        type(capsule.get("schema_version")) is not int
        or capsule["schema_version"] != 1
        or capsule.get("kind") != STEERING_MEAN_GAIN_CAPSULE_KIND
        or capsule.get("case") != STEERING_MEAN_GAIN_CASE
        or type(report.get("schema_version")) is not int
        or report["schema_version"] != 1
        or report.get("kind") != STEERING_MEAN_GAIN_REPORT_KIND
        or report.get("case") != STEERING_MEAN_GAIN_CASE
    ):
        raise SteeringHeadSearchError("steering-mean gain case, kind, or schema is invalid")
    role = capsule.get("role")
    if (type(role) is not str or role not in STEERING_MEAN_GAIN_ROLES
            or Path(pilot.path).name != f"{role}.pt"):
        raise SteeringHeadSearchError("steering-mean gain role or filename is invalid")
    runtime_before = _runtime_proof()
    try:
        expected_capsules, expected_report, stamps = _steering_mean_gain_generation(source)
        _same(capsule, expected_capsules[role], "steering-mean actor capsule")
        artifacts = report.get("artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != set(STEERING_MEAN_GAIN_ROLES):
            raise SteeringHeadSearchError("paired steering-mean artifacts are missing")
        paired_stamps: dict[str, ImmutableFileStamp] = {}
        for paired_role in STEERING_MEAN_GAIN_ROLES:
            paired = artifacts[paired_role]
            if (not isinstance(paired, dict)
                    or set(paired) != {"filename", "sha256", "size_bytes"}):
                raise SteeringHeadSearchError("paired steering-mean descriptor schema is invalid")
            if (paired["filename"] != f"{paired_role}.pt"
                    or type(paired["size_bytes"]) is not int or paired["size_bytes"] < 1):
                raise SteeringHeadSearchError("paired steering-mean descriptor is invalid")
            paired_bytes, paired_stamp = _read_pinned(
                Path(pilot.path).parent / paired["filename"], paired["sha256"]
            )
            if len(paired_bytes) != paired["size_bytes"]:
                raise SteeringHeadSearchError("paired steering-mean byte size differs")
            try:
                paired_capsule = _torch().load(
                    io.BytesIO(paired_bytes), map_location="cpu", weights_only=True
                )
            except Exception as exc:
                raise SteeringHeadSearchError("paired steering-mean actor decoding failed") from exc
            _same(paired_capsule, expected_capsules[paired_role], "paired steering-mean actor")
            require_immutable_file_unchanged(paired_stamp)
            paired_stamps[paired_role] = paired_stamp
        if paired_stamps[role] != pilot:
            raise SteeringHeadSearchError("selected steering-mean actor stamp differs")
        expected_report["artifacts"] = artifacts
        _same(report, expected_report, "steering-mean search report")
        config: ProjectConfig = source["config"]
        policy = _policy(config, capsule["actor"], pilot.sha256)
        parent, config_stamp, bundle_stamp = stamps
        other_role = next(item for item in STEERING_MEAN_GAIN_ROLES if item != role)
        result = FrozenSteeringMeanGainSource(
            parent=parent, pilot=pilot, report=report_stamp,
            paired_actor=paired_stamps[other_role], migration_bundle=bundle_stamp,
            config_file=config_stamp, parameter_digest=policy.require_unchanged(),
            case=STEERING_MEAN_GAIN_CASE, role=role,
            ledger=copy.deepcopy(capsule["ledger"]),
            source_pins=copy.deepcopy(capsule["source_pins"]),
        )
        for stamp in (
            *paired_stamps.values(), report_stamp, parent.checkpoint, config_stamp, bundle_stamp,
        ):
            require_immutable_file_unchanged(stamp)
        return policy, result
    finally:
        _require_runtime_proof_unchanged(runtime_before, "steering-mean gain loading")


def load_frozen_steering_mean_gain_policy(
    *, search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenSteeringMeanGainSource]:
    """Load one radial actor while proving the entire public call preserves runtime state."""

    runtime_before = _runtime_proof()
    try:
        return _load_frozen_steering_mean_gain_policy_impl(
            **source_arguments, search_actor_path=search_actor_path,
            expected_search_actor_sha256=expected_search_actor_sha256,
            expected_search_report_sha256=expected_search_report_sha256,
        )
    finally:
        _require_runtime_proof_unchanged(runtime_before, "steering-mean gain public loading")


def verify_frozen_steering_mean_gain_policy_unchanged(
    *, policy: FrozenDeterministicSACPolicy, before: FrozenSteeringMeanGainSource,
    search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> FrozenSteeringMeanGainSource:
    """Check the active radial actor and reload its full paired immutable provenance."""

    if policy.require_unchanged() != before.parameter_digest:
        raise SteeringHeadSearchError("active steering-mean actor differs from admitted diagnostic")
    for stamp in (
        before.pilot, before.paired_actor, before.report, before.parent.checkpoint,
        before.config_file, before.migration_bundle,
    ):
        require_immutable_file_unchanged(stamp)
    reloaded, after = load_frozen_steering_mean_gain_policy(
        **source_arguments, search_actor_path=search_actor_path,
        expected_search_actor_sha256=expected_search_actor_sha256,
        expected_search_report_sha256=expected_search_report_sha256,
    )
    reloaded.require_unchanged()
    if after != before:
        raise SteeringHeadSearchError(
            "steering-mean diagnostic or source changed during evaluation"
        )
    return after
