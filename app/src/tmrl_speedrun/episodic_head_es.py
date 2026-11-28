"""Bounded parameter-space learning from authenticated own-policy lap outcomes.

This explicit protocol is neither a learner checkpoint nor a production promotion.
The original source is immutable. Only 325 gauge-fixed deterministic head coordinates
move, using private antithetic directions and tied-rank utilities from complete blocks.
Evidence receipts attest operator custody; their hashes do not themselves prove a
native Windows observation. Consumers must create those receipts from actual evidence.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.evaluation import (
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    _torch,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.steering_head_search import (
    SteeringHeadSearchError,
    _arguments,
    _encode_capsule,
    _finite_json,
    _policy,
    _read_pinned,
    _require_runtime_proof_unchanged,
    _runtime_proof,
    _same,
    _sha256,
    _source,
    _unique_object,
    _write_exclusive,
)

EPISODIC_HEAD_ES_CASE = "episodic_head_es_v1"
CAPSULE_KIND = "tmrl_episodic_head_es_actor_v1"
GENERATION_KIND = "tmrl_episodic_head_es_generation_v1"
CENTER_KIND = "tmrl_episodic_head_es_center_update_v1"
SELECTION_KIND = "tmrl_episodic_head_es_center_selection_v1"
CANDIDATE_EVIDENCE_KIND = "tmrl_episodic_head_es_candidate_evidence_v1"
GENERATION_EVIDENCE_KIND = "tmrl_episodic_head_es_generation_evidence_v1"
CUSTODY_KIND = "tmrl_episodic_head_es_block_custody_v1"
CONFIRMATION_KIND = "tmrl_episodic_head_es_confirmation_selection_v1"
SEEDED_CONTRACT_KIND = "tmrl_episodic_head_es_seeded_source_contract_v1"
SEEDED_CLARIFICATION_KIND = "tmrl_episodic_head_es_seeded_source_clarification_v1"
SEEDED_GENERATION_KIND = "tmrl_episodic_head_es_seeded_source_generation_v1"
SEEDED_CAPSULE_KIND = "tmrl_episodic_head_es_seeded_source_actor_v1"
MODERATE_CONTRACT_KIND = "tmrl_episodic_head_es_seeded_moderate_contract_v1"
MODERATE_CLARIFICATION_KIND = "tmrl_episodic_head_es_seeded_moderate_clarification_v1"
MODERATE_GENERATION_KIND = "tmrl_episodic_head_es_seeded_moderate_generation_v1"
MODERATE_CAPSULE_KIND = "tmrl_episodic_head_es_seeded_moderate_actor_v1"
ROLES = tuple(f"pair{pair:02d}_{sign}" for pair in range(1, 5) for sign in ("minus", "plus"))
COORDINATES = (
    ("steering_head", 0),
    ("pedal_logits", 1),
    ("pedal_logits", 2),
    ("pedal_logits", 3),
    ("joint_head", 0),
)
RECIPE: dict[str, Any] = {
    "case": EPISODIC_HEAD_ES_CASE,
    "dimension": 325,
    "max_generations": 3,
    "direction_pairs": 4,
    "candidate_attempts": 2,
    "center_attempts": 3,
    "source_attempts": 3,
    "private_seed_base": 2026101701,
    "private_seed_stride": 1009,
    "rng": "numpy.Generator(PCG64)",
    "initial_sigma_l2": 0.1,
    "max_halvings": 8,
    "candidate_steering_bound": 0.04,
    "candidate_effective_logit_bound": 0.10,
    "center_steering_bound": 0.02,
    "center_effective_logit_bound": 0.05,
    "panel_order": "occupied_physical_observations_then_next_observations",
    "coordinate_order": [[name, row] for name, row in COORDINATES],
    "rank_utility": "0.5-average_exact_tie_rank/7",
    "center_delta": "sigma/4*sum((utility_plus-utility_minus)*unit_direction)",
    "source_drift_limit_ms": 500.0,
    "center_regression_limit_ms": 500.0,
    "confirmation_eligibility_margin_ms": 500.0,
    "resume_eligible": False,
    "promotable": False,
}
LEDGER = {
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "production_rng_advanced": False,
    "human_data_used": False,
    "live_authorization_or_promotion": False,
}
CUSTODY_CHECKS = (
    "ok",
    "foreground_guard_passed",
    "neutral8_verified",
    "keepawake_cleared",
    "protected_files_unchanged",
    "runtime_sources_unchanged",
)


class EpisodicHeadESError(SteeringHeadSearchError):
    """A parameter proposal, real-episode evidence, or lineage is not provable."""


@dataclass(frozen=True, slots=True)
class FrozenEpisodicHeadESSource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    parameter_digest: str
    role: str
    generation_index: int
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    source_pins: dict[str, Any]
    ledger: dict[str, Any]
    case: str = EPISODIC_HEAD_ES_CASE


@dataclass
class _Context:
    arguments: dict[str, Any]
    baseline: FrozenDeterministicSACPolicy
    parent: FrozenPolicySource
    pins: dict[str, Any]
    panel: NDArray[np.float32]
    stamps: list[ImmutableFileStamp]
    prospective_contract: dict[str, str]
    prospective_clarification: dict[str, str]
    reports: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]]] = field(
        default_factory=dict
    )
    selections: dict[str, dict[str, Any]] = field(default_factory=dict)
    visiting: set[str] = field(default_factory=set)
    base_panel_values: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = field(
        default_factory=dict
    )
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)
    private_seed_base: int | None = None
    moderate_distance: bool = False

    def unchanged(self) -> None:
        self.baseline.require_unchanged()
        for stamp in dict.fromkeys(self.stamps):
            require_immutable_file_unchanged(stamp)


def _context(arguments: dict[str, Any]) -> _Context:
    arguments = dict(arguments)
    contract_path = arguments.pop("contract_path", None)
    contract_hash = arguments.pop("expected_contract_sha256", None)
    clarification_path = arguments.pop("clarification_path", None)
    clarification_hash = arguments.pop("expected_clarification_sha256", None)
    _sha256(contract_hash, "prospective contract hash")
    _sha256(clarification_hash, "prospective clarification hash")
    if not isinstance(contract_path, (str, Path)) or not isinstance(
        clarification_path, (str, Path)
    ):
        raise EpisodicHeadESError("prospective contract and clarification paths are required")
    contract_raw, contract_stamp = _read_pinned(Path(contract_path), contract_hash)
    clarification_raw, clarification_stamp = _read_pinned(
        Path(clarification_path), clarification_hash
    )
    contract = json.loads(contract_raw, object_pairs_hook=_unique_object)
    clarification = json.loads(clarification_raw, object_pairs_hook=_unique_object)
    _finite_json(contract)
    _finite_json(clarification)
    if not isinstance(contract, dict) or not isinstance(clarification, dict):
        raise EpisodicHeadESError("prospective contract and clarification must be JSON objects")
    if contract.get("kind") in (SEEDED_CONTRACT_KIND, MODERATE_CONTRACT_KIND):
        return _seeded_context(
            arguments, contract, clarification, contract_stamp, clarification_stamp
        )
    if (
        contract.get("case") != EPISODIC_HEAD_ES_CASE
        or type(contract.get("schema_version")) is not int
        or contract["schema_version"] != 1
        or contract.get("kind") != "tmrl_prospective_own_lap_episodic_head_learning_contract_v1"
        or type(clarification.get("schema_version")) is not int
        or clarification["schema_version"] != 1
        or clarification.get("kind") != "tmrl_episodic_head_es01_prospective_clarification_v1"
        or clarification.get("original_contract_sha256") != contract_hash
    ):
        raise EpisodicHeadESError("prospective contract linkage is invalid")
    numeric_recipe = {
        "max_generations": 3,
        "direction_pairs_per_generation": 4,
        "attempts_per_signed_candidate": 2,
        "attempts_per_updated_center": 3,
        "source_anchor_attempts": 3,
        "max_learning_attempts": 69,
        "initial_sigma_l2": 0.1,
        "max_total_attempts_including_conditional_confirmation": 89,
    }
    if any(
        type(contract.get(name)) is not type(expected) or contract[name] != expected
        for name, expected in numeric_recipe.items()
    ):
        raise EpisodicHeadESError("prospective contract contradicts the versioned algorithm recipe")
    source = _arguments(arguments)
    baseline, parent, config, bundle, pins, panel = _source(source)
    if (
        contract.get("source_checkpoint_sha256") != parent.checkpoint.sha256
        or contract.get("source_actor_sha256") != parent.parameter_digest
        or contract.get("source_parent_sha256") != source["expected_parent_sha256"]
    ):
        raise EpisodicHeadESError("source does not match the prospective checkpoint and actor")
    _coordinates(baseline.actor.state_dict())
    return _Context(
        source,
        baseline,
        parent,
        pins,
        panel,
        [parent.checkpoint, config, bundle, contract_stamp, clarification_stamp],
        _ref(contract_stamp.path, contract_hash),
        _ref(clarification_stamp.path, clarification_hash),
    )


def _private_seed(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise EpisodicHeadESError("private seed must be an integer in [0, 2**63)")
    return value


def _seeded_recipe(seed: int, *, moderate_distance: bool = False) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": (
            "tmrl_episodic_head_es_seeded_moderate_recipe_v1"
            if moderate_distance
            else "tmrl_episodic_head_es_seeded_source_recipe_v1"
        ),
        "dimension": 325,
        "generation_index": 1,
        "direction_pairs": 4,
        "private_seed_base": _private_seed(seed),
        "rng": "numpy.Generator(PCG64)",
        "initial_sigma_l2": 0.1,
        "max_halvings": 8,
        "candidate_steering_bound": 0.08 if moderate_distance else 0.04,
        "candidate_effective_logit_bound": 0.20 if moderate_distance else 0.10,
        "panel_order": RECIPE["panel_order"],
        "coordinate_order": copy.deepcopy(RECIPE["coordinate_order"]),
        "center_updates_authorized": False,
        "multigeneration_authorized": False,
    }


def _context_recipe(context: _Context) -> dict[str, Any]:
    return (
        RECIPE
        if context.private_seed_base is None
        else _seeded_recipe(
            context.private_seed_base,
            moderate_distance=context.moderate_distance,
        )
    )


def _generation_kind(context: _Context) -> str:
    if context.private_seed_base is None:
        return GENERATION_KIND
    return MODERATE_GENERATION_KIND if context.moderate_distance else SEEDED_GENERATION_KIND


def _capsule_kind(report_kind: str) -> str:
    return {
        SEEDED_GENERATION_KIND: SEEDED_CAPSULE_KIND,
        MODERATE_GENERATION_KIND: MODERATE_CAPSULE_KIND,
    }.get(report_kind, CAPSULE_KIND)


def _seeded_context(
    arguments: dict[str, Any],
    contract: dict[str, Any],
    clarification: dict[str, Any],
    contract_stamp: ImmutableFileStamp,
    clarification_stamp: ImmutableFileStamp,
) -> _Context:
    """One new source-bound candidate batch, never an old selection/continuation."""
    moderate = contract.get("kind") == MODERATE_CONTRACT_KIND
    seed = _private_seed(contract.get("private_seed_base"))
    expected_checkpoint = _sha256(
        contract.get("source_checkpoint_sha256"), "seeded source checkpoint"
    )
    expected_actor = _sha256(contract.get("source_actor_sha256"), "seeded source actor")
    expected_parent = _sha256(contract.get("source_parent_sha256"), "seeded source parent")
    _same(
        contract,
        {
            "schema_version": 1,
            "kind": MODERATE_CONTRACT_KIND if moderate else SEEDED_CONTRACT_KIND,
            "case": EPISODIC_HEAD_ES_CASE,
            "source_checkpoint_sha256": expected_checkpoint,
            "source_actor_sha256": expected_actor,
            "source_parent_sha256": expected_parent,
            "private_seed_base": seed,
            "recipe": _seeded_recipe(seed, moderate_distance=moderate),
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
        },
        "seeded candidate contract",
    )
    _same(
        clarification,
        {
            "schema_version": 1,
            "kind": MODERATE_CLARIFICATION_KIND if moderate else SEEDED_CLARIFICATION_KIND,
            "original_contract_sha256": contract_stamp.sha256,
            "scope": "single_generation_original_source_own_replay_panel",
            "previous_selection": None,
            "center_updates_authorized": False,
            "multigeneration_authorized": False,
            "live_execution_authorized": False,
            "resume_eligible": False,
            "promotable": False,
        },
        "seeded candidate scope",
    )
    source = _arguments(arguments)
    baseline, parent, config, bundle, pins, panel = _source(source)
    if (
        parent.checkpoint.sha256 != expected_checkpoint
        or parent.parameter_digest != expected_actor
        or source["expected_parent_sha256"] != expected_parent
    ):
        raise EpisodicHeadESError(
            "seeded batch requires its exact contract-pinned checkpoint/actor"
        )
    _coordinates(baseline.actor.state_dict())
    return _Context(
        source,
        baseline,
        parent,
        pins,
        panel,
        [parent.checkpoint, config, bundle, contract_stamp, clarification_stamp],
        _ref(contract_stamp.path, contract_stamp.sha256),
        _ref(clarification_stamp.path, clarification_stamp.sha256),
        private_seed_base=seed,
        moderate_distance=moderate,
    )


def _prospective_arguments(value: dict[str, Any]) -> dict[str, Any]:
    try:
        contract, clarification = value["prospective_contract"], value["prospective_clarification"]
        if set(contract) != {"path", "sha256"} or set(clarification) != {"path", "sha256"}:
            raise ValueError("invalid reference")
        return {
            "contract_path": contract["path"],
            "expected_contract_sha256": contract["sha256"],
            "clarification_path": clarification["path"],
            "expected_clarification_sha256": clarification["sha256"],
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise EpisodicHeadESError("ES prospective contract references are invalid") from exc


def _generation_index(value: Any) -> int:
    if type(value) is not int or value not in (1, 2, 3):
        raise EpisodicHeadESError("generation index must be exactly 1, 2, or 3")
    return value


def _coordinates(state: dict[str, Any]) -> NDArray[np.float64]:
    torch = _torch()
    values: list[NDArray[np.float64]] = []
    for name, row in COORDINATES:
        weight: Any = state.get(f"{name}.weight")
        bias: Any = state.get(f"{name}.bias")
        rows = 4 if name == "pedal_logits" else 2 if name == "steering_head" else 1
        if (
            not torch.is_tensor(weight)
            or not torch.is_tensor(bias)
            or weight.shape != (rows, 64)
            or bias.shape != (rows,)
            or weight.dtype != torch.float32
            or bias.dtype != torch.float32
        ):
            raise EpisodicHeadESError("source actor has unsupported deterministic heads")
        values.extend(
            (
                weight[row].detach().cpu().double().numpy().copy(),
                bias[row : row + 1].detach().cpu().double().numpy().copy(),
            )
        )
    result = np.concatenate(values).astype(np.float64)
    if result.shape != (325,) or not np.isfinite(result).all():
        raise EpisodicHeadESError("deterministic head coordinates must be 325 finite values")
    return result


def _state(base: dict[str, Any], coordinates: NDArray[np.float64]) -> dict[str, Any]:
    torch = _torch()
    if coordinates.shape != (325,) or coordinates.dtype != np.float64:
        raise EpisodicHeadESError("proposal coordinate shape or dtype is invalid")
    if not np.isfinite(coordinates).all():
        raise EpisodicHeadESError("nonfinite proposal coordinates")
    result = {key: tensor.detach().cpu().clone() for key, tensor in base.items()}
    for index, (name, row) in enumerate(COORDINATES):
        part = coordinates[65 * index : 65 * (index + 1)]
        result[f"{name}.weight"][row].copy_(torch.from_numpy(part[:64]).float())
        result[f"{name}.bias"][row] = float(part[64])
    for key, value in result.items():
        if not bool(torch.isfinite(value).all()):
            raise EpisodicHeadESError("proposal overflowed its original dtype")
        expected = base[key].detach().cpu().clone()
        for name, row in COORDINATES:
            if key == f"{name}.weight":
                expected[row].copy_(value[row])
            if key == f"{name}.bias":
                expected[row] = value[row]
        if not torch.equal(value, expected):
            raise EpisodicHeadESError("proposal changed a fixed source coordinate")
    return result


def _directions(
    generation_index: int,
    *,
    private_seed_base: int | None = None,
) -> NDArray[np.float64]:
    generation_index = _generation_index(generation_index)
    if private_seed_base is None:
        seed = 2026101701 + 1009 * (generation_index - 1)
    else:
        if generation_index != 1:
            raise EpisodicHeadESError("seeded batches are generation1 only")
        seed = _private_seed(private_seed_base)
    private = np.random.Generator(np.random.PCG64(seed))
    directions = private.standard_normal((4, 325), dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(directions).all() or np.any(norms <= 0):
        raise EpisodicHeadESError("private direction generation failed")
    return np.asarray(directions / norms[:, None], dtype=np.float64)


def _panel_values(
    policy: FrozenDeterministicSACPolicy, panel: NDArray[np.float32]
) -> tuple[
    NDArray[np.float32],
    NDArray[np.float32],
]:
    torch = _torch()
    steering, logits = [], []
    with torch.inference_mode():
        for start in range(0, len(panel), 1024):
            hidden = policy.actor.trunk(torch.as_tensor(panel[start : start + 1024]))
            steer = torch.tanh(policy.actor.steering_head(hidden)[:, :1])
            raw = policy.actor.pedal_logits(hidden)
            physical = torch.stack(
                (torch.logaddexp(raw[:, 0], raw[:, 3]), raw[:, 1], raw[:, 2]), dim=1
            )
            joint = torch.logsumexp(physical, dim=1, keepdim=True)
            physical = torch.cat((physical, joint + policy.actor.joint_head(hidden)), dim=1)
            steering.append(steer.cpu().numpy().copy())
            logits.append(physical.cpu().numpy().copy())
    s, p = np.concatenate(steering), np.concatenate(logits)
    if s.shape != (len(panel), 1) or p.shape != (len(panel), 4):
        raise EpisodicHeadESError("panel shape does not match the four physical pedal modes")
    if not np.isfinite(s).all() or not np.isfinite(p).all():
        raise EpisodicHeadESError("nonfinite deterministic panel outputs")
    policy.require_unchanged()
    return np.asarray(s, dtype=np.float32), np.asarray(p, dtype=np.float32)


def _metrics(context: _Context, base: dict[str, Any], actor: dict[str, Any]) -> dict[str, Any]:
    config = context.arguments["config"]
    source_hash = context.parent.checkpoint.sha256
    base_hash = state_digest(base)
    if base_hash not in context.base_panel_values:
        context.base_panel_values[base_hash] = _panel_values(
            _policy(config, base, source_hash), context.panel
        )
    bs, bp = context.base_panel_values[base_hash]
    policy = _policy(config, actor, source_hash)
    cs, cp = _panel_values(policy, context.panel)
    sd = np.abs(cs.astype(np.float64) - bs.astype(np.float64))
    pd = np.abs(cp.astype(np.float64) - bp.astype(np.float64))
    return {
        "actor_sha256": policy.require_unchanged(),
        "max_abs_requested_steering_delta": float(sd.max()),
        "max_abs_effective_physical_pedal_logit_delta": float(pd.max()),
        "pedal_argmax_changes": int(np.count_nonzero(bp.argmax(1) != cp.argmax(1))),
        "changed_panel_steering_rows": int(np.count_nonzero(sd)),
        "changed_coordinates": int(np.count_nonzero(_coordinates(base) != _coordinates(actor))),
    }


def _within(
    metrics: dict[str, Any],
    *,
    center: bool,
    moderate_distance: bool = False,
) -> bool:
    if center and moderate_distance:
        raise EpisodicHeadESError("moderate candidate recipe does not authorize center updates")
    keys = ("max_abs_requested_steering_delta", "max_abs_effective_physical_pedal_logit_delta")
    bounds = (0.02, 0.05) if center else (0.08, 0.20) if moderate_distance else (0.04, 0.10)
    return all(
        type(metrics.get(key)) in (int, float)
        and math.isfinite(metrics[key])
        and 0 <= metrics[key] <= bound
        for key, bound in zip(keys, bounds, strict=True)
    )


def _ref(path: str | Path, sha256: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(sha256, "reference hash")}


def _json_ref(context: _Context, reference: Any) -> tuple[dict[str, Any], ImmutableFileStamp]:
    if (
        not isinstance(reference, dict)
        or set(reference) != {"path", "sha256"}
        or type(reference["path"]) is not str
    ):
        raise EpisodicHeadESError("immutable JSON reference schema is invalid")
    encoded, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        value = json.loads(encoded, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise EpisodicHeadESError("immutable evidence JSON could not be decoded") from exc
    _finite_json(value)
    if not isinstance(value, dict):
        raise EpisodicHeadESError("immutable evidence must be a JSON object")
    context.stamps.append(stamp)
    return value, stamp


def _header(value: dict[str, Any], kind: str) -> int:
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("kind") != kind
        or value.get("case") != EPISODIC_HEAD_ES_CASE
    ):
        raise EpisodicHeadESError("ES case, kind, or schema is invalid")
    generation = _generation_index(value.get("generation_index"))
    if kind in (SEEDED_GENERATION_KIND, MODERATE_GENERATION_KIND) and generation != 1:
        raise EpisodicHeadESError("seeded report must be generation1")
    return generation


def _common(context: _Context, generation: int, previous: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "case": EPISODIC_HEAD_ES_CASE,
        "generation_index": generation,
        "source_pins": context.pins,
        "prospective_contract": context.prospective_contract,
        "prospective_clarification": context.prospective_clarification,
        "recipe": _context_recipe(context),
        "ledger": LEDGER,
        "previous_selection": previous,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "panel": {
            "sha256": state_digest(context.panel),
            "row_count": len(context.panel),
            "dtype": "float32",
            "ordering": RECIPE["panel_order"],
            "held_out_or_global_guarantee": False,
        },
    }


def _base(context: _Context, generation: int, previous: Any) -> dict[str, Any]:
    if context.private_seed_base is not None and (generation != 1 or previous is not None):
        raise EpisodicHeadESError("seeded batch cannot consume a prior selection or continue")
    if generation == 1:
        if previous is not None:
            raise EpisodicHeadESError("generation1 cannot contain previous lineage")
        return dict(context.baseline.actor.state_dict())
    if previous is None:
        raise EpisodicHeadESError("later generation requires a complete selection lineage")
    selection = _selection(context, previous)
    if selection["generation_index"] != generation - 1:
        raise EpisodicHeadESError("generation lineage must advance by exactly one")
    selected = selection["selected_center"]
    if selected["report"] is None:
        return dict(context.baseline.actor.state_dict())
    _report, states = _report_states(context, selected["report"])
    return states["center"]


def _candidate_states(
    base: dict[str, Any],
    generation: int,
    sigma: float,
    *,
    private_seed_base: int | None = None,
) -> dict[str, Any]:
    center = _coordinates(base)
    directions = (
        _directions(generation)
        if private_seed_base is None
        else _directions(generation, private_seed_base=private_seed_base)
    )
    return {
        f"pair{pair + 1:02d}_{sign}": _state(base, center + factor * sigma * directions[pair])
        for pair in range(4)
        for sign, factor in (("minus", -1.0), ("plus", 1.0))
    }


def _calibrate_candidates(
    context: _Context, base: dict[str, Any], generation: int
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    for halvings in range(9):
        sigma = 0.1 / 2**halvings
        states = (
            _candidate_states(base, generation, sigma)
            if context.private_seed_base is None
            else _candidate_states(
                base,
                generation,
                sigma,
                private_seed_base=context.private_seed_base,
            )
        )
        metrics = {role: _metrics(context, base, actor) for role, actor in states.items()}
        if all(
            _within(value, center=False, moderate_distance=context.moderate_distance)
            and value["changed_coordinates"] > 0
            for value in metrics.values()
        ):
            return (
                states,
                metrics,
                {
                    "sigma_l2": sigma,
                    "halvings": halvings,
                    "directions_sha256": state_digest(
                        _directions(generation)
                        if context.private_seed_base is None
                        else _directions(generation, private_seed_base=context.private_seed_base)
                    ),
                },
            )
    raise EpisodicHeadESError("joint bounded candidate calibration failed")


def _calibrate_center(
    context: _Context, base: dict[str, Any], delta: NDArray[np.float64]
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    for halvings in range(9):
        actor = _state(base, _coordinates(base) + delta / 2**halvings)
        metrics = _metrics(context, base, actor)
        if _within(metrics, center=True):
            return (
                actor,
                metrics,
                {
                    "halvings": halvings,
                    "unscaled_delta_sha256": state_digest(delta),
                    "applied_delta_l2": float(np.linalg.norm(delta / 2**halvings)),
                },
            )
    raise EpisodicHeadESError("joint bounded learned center calibration failed")


def _capsule(report: dict[str, Any], role: str, actor: dict[str, Any]) -> dict[str, Any]:
    value = {key: copy.deepcopy(item) for key, item in report.items() if key != "artifacts"}
    kind = _capsule_kind(report["kind"])
    value.update({"kind": kind, "report_kind": report["kind"], "role": role, "actor": actor})
    value["integrity_sha256"] = state_digest(value)
    return value


def _publish(
    context: _Context, output_root: str | Path, report: dict[str, Any], states: dict[str, Any]
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError("ES output directory must be new or empty")
    encoded = {
        role: _encode_capsule(_capsule(report, role, actor)) for role, actor in states.items()
    }
    report["artifacts"] = {
        role: {
            "filename": f"{role}.pt",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
        }
        for role, raw in encoded.items()
    }
    raw_report = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    context.unchanged()
    root.mkdir(parents=True, exist_ok=True)
    for role, raw in encoded.items():
        _write_exclusive(root / f"{role}.pt", raw)
    _write_exclusive(root / "report.json", raw_report)
    context.unchanged()
    return {
        "case": EPISODIC_HEAD_ES_CASE,
        "generation_index": report["generation_index"],
        "report": str(root / "report.json"),
        "report_sha256": hashlib.sha256(raw_report).hexdigest(),
        "artifacts": {
            role: {"path": str(root / f"{role}.pt"), **descriptor}
            for role, descriptor in report["artifacts"].items()
        },
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
    }


def _report_states(
    context: _Context, reference: Any
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, Any]],
]:
    report, stamp = _json_ref(context, reference)
    key = str(stamp.path)
    if key in context.reports:
        return context.reports[key]
    if key in context.visiting:
        raise EpisodicHeadESError("cyclic ES provenance")
    context.visiting.add(key)
    try:
        kind = report.get("kind")
        if kind not in (
            GENERATION_KIND,
            CENTER_KIND,
            SEEDED_GENERATION_KIND,
            MODERATE_GENERATION_KIND,
        ):
            raise EpisodicHeadESError("unknown ES report kind")
        if (kind == CENTER_KIND and context.private_seed_base is not None) or (
            kind != CENTER_KIND and kind != _generation_kind(context)
        ):
            raise EpisodicHeadESError("report family does not match its pinned contract")
        generation = _header(report, kind)
        _same(report["source_pins"], context.pins, "ES original source pins")
        _same(report["recipe"], _context_recipe(context), "ES prospective recipe")
        base = _base(context, generation, report.get("previous_selection"))
        if kind != CENTER_KIND:
            states, metrics_by_role, calibration = _calibrate_candidates(context, base, generation)
            expected = _common(context, generation, report.get("previous_selection"))
            expected.update(
                {
                    "kind": kind,
                    "calibration": calibration,
                    "center_actor_sha256": state_digest(base),
                    "roles": metrics_by_role,
                }
            )
        else:
            original, candidates = _report_states(context, report.get("candidate_generation"))
            if original["generation_index"] != generation:
                raise EpisodicHeadESError("center update generation differs")
            _same(
                original["previous_selection"], report.get("previous_selection"), "center lineage"
            )
            fitness, evidence = _candidate_fitness(
                context, report.get("candidate_evidence"), original, candidates
            )
            utilities = rank_utilities(fitness)
            delta = center_delta(generation, original["calibration"]["sigma_l2"], utilities)
            state, actual_metrics, calibration = _calibrate_center(context, base, delta)
            states = {"center": state}
            expected = _common(context, generation, report.get("previous_selection"))
            expected.update(
                {
                    "kind": CENTER_KIND,
                    "candidate_generation": report["candidate_generation"],
                    "candidate_evidence": report["candidate_evidence"],
                    "fitness": fitness,
                    "utilities": utilities,
                    "fitness_provenance": evidence,
                    "roles": {"center": actual_metrics},
                    "calibration": calibration,
                }
            )
        for role, actor in states.items():
            metrics = report["roles"].get(role, {})
            if (
                not _within(
                    metrics,
                    center=kind == CENTER_KIND,
                    moderate_distance=context.moderate_distance,
                )
                or metrics.get("actor_sha256") != state_digest(actor)
                or (kind != CENTER_KIND and metrics.get("changed_coordinates", 0) < 1)
            ):
                raise EpisodicHeadESError("actor metrics, reconstruction, or bound is invalid")
        if set(report["roles"]) != set(states):
            raise EpisodicHeadESError("ES roles do not match the exact generation")
        expected["artifacts"] = report["artifacts"]
        _same(report, expected, "ES report exact reconstruction")
        if not isinstance(report["artifacts"], dict) or set(report["artifacts"]) != set(states):
            raise EpisodicHeadESError("ES actor publication is incomplete")
        for role, actor in states.items():
            descriptor = report["artifacts"][role]
            if (
                not isinstance(descriptor, dict)
                or set(descriptor) != {"filename", "sha256", "size_bytes"}
                or descriptor["filename"] != f"{role}.pt"
                or type(descriptor["size_bytes"]) is not int
            ):
                raise EpisodicHeadESError("ES actor descriptor is invalid")
            raw, actor_stamp = _read_pinned(
                Path(stamp.path).parent / descriptor["filename"], descriptor["sha256"]
            )
            context.stamps.append(actor_stamp)
            if len(raw) != descriptor["size_bytes"]:
                raise EpisodicHeadESError("ES actor byte size differs")
            try:
                observed = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise EpisodicHeadESError("ES safe actor decoding failed") from exc
            _same(observed, _capsule(report, role, actor), "ES actor capsule reconstruction")
        context.reports[key] = (report, states)
        return report, states
    finally:
        context.visiting.remove(key)


def create_episodic_head_es_generation(
    *,
    output_root: str | Path,
    generation_index: int,
    previous_selection_path: str | Path | None = None,
    expected_previous_selection_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Publish eight antithetic own-policy actors, without creating a learner or controller."""

    runtime = _runtime_proof()
    try:
        generation = _generation_index(generation_index)
        if (previous_selection_path is None) != (expected_previous_selection_sha256 is None):
            raise EpisodicHeadESError("previous selection path and hash must be paired")
        previous = (
            None
            if previous_selection_path is None
            else _ref(previous_selection_path, str(expected_previous_selection_sha256))
        )
        context = _context(source_arguments)
        base = _base(context, generation, previous)
        states, metrics, calibration = _calibrate_candidates(context, base, generation)
        report = _common(context, generation, previous)
        report.update(
            {
                "kind": _generation_kind(context),
                "center_actor_sha256": state_digest(base),
                "roles": metrics,
                "calibration": calibration,
            }
        )
        return _publish(context, output_root, report, states)
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES generation")


def _attempts(context: _Context, reference: Any) -> tuple[list[dict[str, Any]], ImmutableFileStamp]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise EpisodicHeadESError("attempt JSONL reference schema is invalid")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        values = [json.loads(line, object_pairs_hook=_unique_object) for line in raw.splitlines()]
    except Exception as exc:
        raise EpisodicHeadESError("attempt JSONL cannot be decoded") from exc
    if not all(isinstance(value, dict) for value in values):
        raise EpisodicHeadESError("attempt records must be objects")
    _finite_json(values)
    context.stamps.append(stamp)
    return values, stamp


def _block(
    context: _Context,
    descriptor: Any,
    *,
    role: str,
    generation: int,
    actor_digest: str,
    count: int,
    identity: str,
    map_fingerprint: int,
    inventory: str,
    expected_report: Any = None,
) -> dict[str, Any]:
    required = {"summary", "attempts", "custody", "reset_events", "live_identity", "pre_native"}
    if not isinstance(descriptor, dict) or set(descriptor) != required:
        raise EpisodicHeadESError("ES block requires exact six immutable evidence references")
    result, _ = _json_ref(context, descriptor["summary"])
    attempts, _ = _attempts(context, descriptor["attempts"])
    custody, _ = _json_ref(context, descriptor["custody"])
    resets, _ = _attempts(context, descriptor["reset_events"])
    identities, _ = _json_ref(context, descriptor["live_identity"])
    _pre_native, _ = _json_ref(context, descriptor["pre_native"])
    comparison_content = result.get("comparison_identity", {}).get("content")
    if (
        not isinstance(comparison_content, dict)
        or hashlib.sha256(
            json.dumps(
                comparison_content, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()
        != identity
        or comparison_content.get("map", {}).get("uid_fingerprint") != map_fingerprint
    ):
        raise EpisodicHeadESError("comparison content does not authenticate its identity/map")
    if (
        type(custody.get("schema_version")) is not int
        or custody["schema_version"] != 1
        or custody.get("kind") != CUSTODY_KIND
        or custody.get("actor_parameter_digest") != actor_digest
        or custody.get("comparison_identity_sha256") != identity
        or custody.get("map_fingerprint") != map_fingerprint
        or type(custody.get("actual_tool_exit_code")) is not int
        or custody["actual_tool_exit_code"] != 0
        or custody.get("runtime_source_inventory_sha256") != inventory
        or custody.get("reset_cycles_verified") != count + 1
    ):
        raise EpisodicHeadESError("verified operator custody does not bind this exact block")
    for name in ("summary", "attempts", "live_identity", "pre_native"):
        if custody.get(f"{name}_sha256") != descriptor[name]["sha256"]:
            raise EpisodicHeadESError("custody does not bind exact raw evidence hashes")
    if any(custody.get(name) is not True for name in CUSTODY_CHECKS):
        raise EpisodicHeadESError("operator custody checks are missing or failed")
    if (
        result.get("ok") is not True
        or result.get("status") != "complete"
        or result.get("error") is not None
        or result.get("post_verification_error") is not None
        or result.get("comparison_identity", {}).get("sha256") != identity
        or result.get("map_identity", {}).get("map_uid_fingerprint") != map_fingerprint
    ):
        raise EpisodicHeadESError(
            "evaluation did not complete safely under the exact map/comparison"
        )
    summary = result.get("summary", {})
    if (
        len(attempts) != count
        or summary.get("attempts_requested") != count
        or summary.get("attempts_completed") != count
        or summary.get("parameter_digest_before") != actor_digest
        or summary.get("parameter_digest_after") != actor_digest
        or summary.get("control_interruptions") != 0
        or summary.get("initial_fresh_restart_confirmed") is not True
        or summary.get("between_attempt_restarts_confirmed") != count - 1
    ):
        raise EpisodicHeadESError(
            "evaluation counts, frozen actor, controls, or reset proof differs"
        )
    if result.get("policy_source_before") != result.get("policy_source_after"):
        raise EpisodicHeadESError("frozen source changed during the block")
    source = result.get("policy_source_before", {})
    if source.get("parameter_digest") != actor_digest:
        raise EpisodicHeadESError("evaluation policy provenance actor differs")
    if role == "source":
        if (
            result.get("kind") != "tmrl_checkpoint_deterministic_comparison"
            or result.get("schema_version") != 3
            or source.get("checkpoint", {}).get("sha256") != context.parent.checkpoint.sha256
        ):
            raise EpisodicHeadESError("source anchor checkpoint differs")
        _same(source, asdict(context.parent), "exact original source anchor provenance")
    elif (
        result.get("kind") != "tmrl_episodic_head_es_diagnostic_comparison"
        or result.get("schema_version") != 1
        or result.get("episodic_head_es_case") != EPISODIC_HEAD_ES_CASE
        or source.get("case") != EPISODIC_HEAD_ES_CASE
        or source.get("role") != role
        or source.get("generation_index") != generation
        or source.get("parent", {}).get("checkpoint", {}).get("sha256")
        != context.parent.checkpoint.sha256
    ):
        raise EpisodicHeadESError(
            "candidate provenance role, generation, or original source differs"
        )
    if role != "source":
        _same(source.get("parent"), asdict(context.parent), "exact ES original parent provenance")
        _same(source.get("source_pins"), context.pins, "exact ES source pins in evaluation")
        if (
            not isinstance(expected_report, dict)
            or source.get("report", {}).get("sha256") != expected_report["sha256"]
            or Path(source.get("report", {}).get("path", "")).resolve()
            != Path(expected_report["path"]).resolve()
        ):
            raise EpisodicHeadESError("evaluated ES report is not the exact proposed generation")
        expected_value, _ = _json_ref(context, expected_report)
        pilot = source.get("pilot", {})
        if (
            pilot.get("sha256") != expected_value["artifacts"][role]["sha256"]
            or Path(pilot.get("path", "")).resolve()
            != Path(expected_report["path"]).parent / f"{role}.pt"
        ):
            raise EpisodicHeadESError("evaluated ES actor is not the exact proposed capsule")
    neutral = result.get("immediate_neutral_proof", {})
    if (
        neutral.get("ok") is not True
        or neutral.get("frames", 0) < 8
        or any(neutral.get(name) != 0 for name in ("max_abs_steer", "max_brake", "max_gas"))
        or type(neutral.get("first_sequence")) is not int
        or type(neutral.get("last_sequence")) is not int
        or neutral["last_sequence"] - neutral["first_sequence"] + 1 != neutral["frames"]
        or any(
            result.get("keep_awake", {}).get(name) is not True
            for name in ("requested", "active_during_evaluation", "cleared_on_shutdown")
        )
    ):
        raise EpisodicHeadESError("neutral or keep-awake evidence is missing")
    awake = result["keep_awake"]
    activation, shutdown = awake.get("activation", {}), awake.get("shutdown", {})
    if (
        activation.get("keep_awake_active") is not True
        or activation.get("status") != "active"
        or activation.get("requested_flags") != 2147483651
        or activation.get("error") is not None
        or shutdown.get("keep_awake_active") is not False
        or shutdown.get("status") != "cleared"
        or shutdown.get("error") is not None
        or type(activation.get("previous_execution_state")) is not int
        or not activation["previous_execution_state"]
        or any(activation.get(name) != shutdown.get(name) for name in ("pid", "owner_thread_id"))
        or identities.get("runtime_safety_pid") != activation.get("pid")
        or identities.get("guard_owner_thread_id") != activation.get("owner_thread_id")
    ):
        raise EpisodicHeadESError("keep-awake request or exact native identity does not match")
    rows, absence = identities.get("rows"), custody.get("exact_original_process_absence")
    if (
        not isinstance(rows, list)
        or not rows
        or not isinstance(absence, list)
        or len(absence) != len(rows)
    ):
        raise EpisodicHeadESError("original process identities or absence evidence is incomplete")
    originals = {
        (row.get("native", {}).get("pid"), row.get("native", {}).get("creation_filetime_100ns"))
        for row in rows
    }
    gone = {(row.get("pid"), row.get("expected_creation_filetime_100ns")) for row in absence}
    if (
        len(originals) != len(rows)
        or gone != originals
        or not any(pid == activation["pid"] for pid, _birth in originals)
        or any(
            type(pid) is not int or type(birth) is not int or pid <= 0 or birth <= 0
            for pid, birth in originals
        )
        or any(
            row.get("state") not in ("current_pid_absent", "original_process_exited", "pid_reused")
            for row in absence
        )
    ):
        raise EpisodicHeadESError("native absence does not bind all exact original process births")
    protected_before, protected_after = (
        result.get("protected_files_before"),
        result.get("protected_files_after"),
    )
    if (
        not isinstance(protected_before, list)
        or not protected_before
        or protected_before != protected_after
    ):
        raise EpisodicHeadESError("ordered protected file snapshots are absent or changed")
    for protected in protected_before:
        if not isinstance(protected, dict):
            raise EpisodicHeadESError("protected file stamp is invalid")
        path = Path(protected.get("path", "")).resolve()
        if str(path) in context.protected_stamps:
            protected_stamp = context.protected_stamps[str(path)]
        else:
            _raw, protected_stamp = _read_pinned(
                path, _sha256(protected.get("sha256"), "protected hash")
            )
            context.protected_stamps[str(path)] = protected_stamp
        _same(asdict(protected_stamp), protected, "protected file exact immutable stamp")
        context.stamps.append(protected_stamp)
    commands: dict[str, list[dict[str, Any]]] = {}
    for event in resets:
        command = event.get("command_id")
        if (
            type(command) is not str
            or not command
            or event.get("event") != "reset_command"
            or event.get("schema_version") != 1
            or event.get("error") is not None
            or event.get("map_fingerprint") != map_fingerprint
        ):
            raise EpisodicHeadESError("reset evidence contains an unexpected event or identity")
        commands.setdefault(command, []).append(event)
    if len(commands) != count + 1:
        raise EpisodicHeadESError(
            "exactly initial, between-attempt, and final reset cycles are required"
        )
    normal = [
        ("requested", "none"),
        ("authorized", "delete_once"),
        ("sent", "delete_once"),
        ("fresh_race_confirmed", "none"),
    ]
    fallback = [
        *normal[:3],
        ("results_screen_attested", "none"),
        ("authorized", "enter_once"),
        ("sent", "enter_once"),
        normal[-1],
    ]
    for events in commands.values():
        statuses = [(event.get("result"), event.get("action")) for event in events]
        if statuses not in (normal, fallback):
            raise EpisodicHeadESError("reset cycle was incomplete, duplicated, or unauthorized")
        for key in (
            "command_id",
            "session_id",
            "map_fingerprint",
            "episode_id",
            "telemetry_generation",
            "start_time_ms",
            "reason_code",
            "command_kind",
        ):
            if any(event.get(key) != events[0].get(key) for event in events):
                raise EpisodicHeadESError("reset command identity changed before completion")
        if any(
            type(events[0].get(name)) is not int or events[0][name] < 0
            for name in ("session_id", "episode_id", "telemetry_generation", "start_time_ms")
        ):
            raise EpisodicHeadESError("reset command lacks exact lifecycle binding")
        if (
            events[0].get("command_kind") != "episode_reset"
            or type(events[-1].get("new_start_time_ms")) is not int
            or events[-1]["new_start_time_ms"] <= events[0]["start_time_ms"]
        ):
            raise EpisodicHeadESError("reset did not confirm an advanced race generation")
        if statuses == fallback:
            confirmation_s = (
                result.get("comparison_identity", {})
                .get("content", {})
                .get("evaluation", {})
                .get("finish_results_confirmation_s")
            )
            window = events[3].get("evidence_window_ms")
            if (
                events[0].get("reason_code") != "valid_finish_normal_restart"
                or type(confirmation_s) not in (int, float)
                or not math.isfinite(confirmation_s)
                or confirmation_s <= 0
                or type(window) is not int
                or window < confirmation_s * 1000
            ):
                raise EpisodicHeadESError(
                    "results fallback lacks the configured stable finish attestation"
                )
    isolation = result.get("isolation", {})
    if (
        any(
            isolation.get(name) is not False
            for name in (
                "gradient_updates",
                "learner_service_contacted",
                "manual_or_demonstration_data",
                "optimizer_created",
                "replay_buffer_created",
                "replay_writes",
            )
        )
        or isolation.get("parameters_frozen") is not True
        or isolation.get("deterministic_actor_mean_only") is not True
    ):
        raise EpisodicHeadESError("block is not isolated own-policy deterministic evaluation")
    stripped = []
    times: list[int] = []
    previous_end = -1
    previous_start_time = -1
    for index, attempt in enumerate(attempts, 1):
        expected_envelope = (
            {
                "schema_version": 3,
                "kind": "tmrl_deterministic_evaluation_attempt",
                "training_data": False,
            }
            if role == "source"
            else {
                "schema_version": 1,
                "kind": "tmrl_episodic_head_es_fitness_attempt",
                "case": EPISODIC_HEAD_ES_CASE,
                "stage": "learning",
                "role": role,
                "generation_index": generation,
                "actor_parameter_digest": actor_digest,
                "training_data": True,
                "episode_fitness_learning": True,
                "trajectory_training_data": False,
            }
        )
        if (
            any(
                type(attempt.get(key)) is not type(value) or attempt[key] != value
                for key, value in expected_envelope.items()
            )
            or attempt.get("attempt") != index
            or any(
                attempt.get(name) is not False
                for name in ("gradient_update", "replay_write", "stochastic_sampling")
            )
            or attempt.get("control_interruptions") != 0
        ):
            raise EpisodicHeadESError("attempt is invalid, unsafe, duplicated, or non-isolated")
        start, end, start_time = (
            attempt.get(name) for name in ("start_sequence", "end_sequence", "start_time_ms")
        )
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(start_time, int)
        ):
            raise EpisodicHeadESError("attempt race custody numbers are invalid")
        if (
            any(type(value) is not int for value in (start, end, start_time))
            or start <= previous_end
            or end <= start
            or start_time <= previous_start_time
        ):
            raise EpisodicHeadESError("attempt race custody is missing, reused, or out of order")
        previous_end, previous_start_time = end, start_time
        required_reset = {"effective_spawned", "active_timer_progressed"}
        if not required_reset.issubset(set(attempt.get("reset_evidence", []))):
            raise EpisodicHeadESError("attempt has no verified fresh-race reset")
        finish = attempt.get("finish_time_ms")
        reason = attempt.get("reason")
        if reason == "finish":
            if (
                type(finish) is not int
                or finish <= 0
                or attempt.get("end_race_time_ms") != finish
                or attempt.get("terminated") is not True
                or attempt.get("truncated") is not False
            ):
                raise EpisodicHeadESError(
                    "finish time is not authoritative current successful episode time"
                )
            times.append(finish)
        elif (
            reason not in ("stuck", "backward", "timeout", "no_progress")
            or finish is not None
            or (attempt.get("terminated") is not True and attempt.get("truncated") is not True)
        ):
            raise EpisodicHeadESError("unknown or unsafe nonfinish is not valid fitness")
        stripped.append(
            {
                key: value
                for key, value in attempt.items()
                if key
                not in {
                    *expected_envelope,
                    "gradient_update",
                    "replay_write",
                    "stochastic_sampling",
                }
            }
        )
    _same(summary.get("attempts"), stripped, "raw attempts versus nested summary")
    if summary.get("finish_times_ms") != times or summary.get("finish_count") != len(times):
        raise EpisodicHeadESError("summary finish outcomes do not match all actual attempts")
    return {
        "attempt_count": count,
        "valid_nonfinishes": count - len(times),
        "finish_times_ms": times,
        "mean_finish_time_ms": float(np.mean(times)) if times else 0.0,
        "median_finish_time_ms": float(np.median(times)) if times else 0.0,
        "best_finish_time_ms": min(times) if times else 0,
        "first_sequence": attempts[0]["start_sequence"],
        "last_sequence": attempts[-1]["end_sequence"],
        "protected_files_sha256": state_digest(protected_before),
        "attempt_sha256": [state_digest(attempt) for attempt in attempts],
        "block": descriptor,
    }


def _candidate_fitness(
    context: _Context, reference: Any, report: dict[str, Any], states: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    evidence, _ = _json_ref(context, reference)
    generation = _header(evidence, CANDIDATE_EVIDENCE_KIND)
    if generation != report["generation_index"]:
        raise EpisodicHeadESError("fitness belongs to a different generation")
    if not isinstance(evidence.get("blocks"), dict) or set(evidence["blocks"]) != set(ROLES):
        raise EpisodicHeadESError("all eight complete candidate blocks are required")
    referenced_report, _ = _json_ref(context, evidence.get("generation_report"))
    _same(referenced_report, report, "fitness generation report")
    identity = _sha256(evidence.get("comparison_identity_sha256"), "fitness comparison identity")
    inventory = _sha256(
        evidence.get("runtime_source_inventory_sha256"), "fitness runtime inventory"
    )
    map_fingerprint = evidence.get("map_fingerprint")
    if type(map_fingerprint) is not int or map_fingerprint <= 0:
        raise EpisodicHeadESError("fitness map fingerprint is invalid")
    if map_fingerprint != context.arguments["config"].progress.expected_map_uid_fingerprint:
        raise EpisodicHeadESError("fitness map differs from the pinned source configuration")
    fitness = {
        role: _block(
            context,
            evidence["blocks"][role],
            role=role,
            generation=generation,
            actor_digest=state_digest(states[role]),
            count=2,
            identity=identity,
            map_fingerprint=map_fingerprint,
            inventory=inventory,
            expected_report=evidence["generation_report"],
        )
        for role in ROLES
    }
    all_attempts = [digest for value in fitness.values() for digest in value["attempt_sha256"]]
    if len(set(all_attempts)) != 16:
        raise EpisodicHeadESError("candidate evidence reuses an actual episode")
    order = [
        f"pair{pair:02d}_{sign}"
        for pair in range(1, 5)
        for sign in (("minus", "plus") if generation % 2 else ("plus", "minus"))
    ]
    if any(
        fitness[left]["last_sequence"] >= fitness[right]["first_sequence"]
        for left, right in pairwise(order)
    ):
        raise EpisodicHeadESError("candidate blocks do not follow the prospective signed order")
    if len({value["protected_files_sha256"] for value in fitness.values()}) != 1:
        raise EpisodicHeadESError("candidate blocks do not share the same ordered protected set")
    return fitness, {
        "comparison_identity_sha256": identity,
        "map_fingerprint": map_fingerprint,
        "runtime_source_inventory_sha256": inventory,
        "all_16_actual_attempts_retained": True,
    }


def rank_utilities(fitness: dict[str, Any]) -> dict[str, float]:
    """Average exact-tie ranks, with every full finisher above every nonfinisher."""

    if set(fitness) != set(ROLES):
        raise EpisodicHeadESError("rank update requires all eight signed candidates")
    tuples = {}
    for role, value in fitness.items():
        failures, mean = value.get("valid_nonfinishes"), value.get("mean_finish_time_ms")
        if (
            type(failures) is not int
            or failures not in (0, 1, 2)
            or type(mean) not in (float, int)
            or not math.isfinite(mean)
            or (mean <= 0 if failures < 2 else mean != 0)
        ):
            raise EpisodicHeadESError("candidate fitness tuple is invalid")
        tuples[role] = (failures, float(mean))
    return {
        role: 0.5
        - (
            sum(other < value for other in tuples.values())
            + (sum(other == value for other in tuples.values()) - 1) / 2
        )
        / 7
        for role, value in tuples.items()
    }


def center_delta(
    generation_index: int, calibrated_sigma: float, utilities: dict[str, float]
) -> NDArray[np.float64]:
    """The contract's actual rank-based antithetic learning update, no optimizer/Q state."""

    if (
        set(utilities) != set(ROLES)
        or type(calibrated_sigma) not in (float, int)
        or not math.isfinite(calibrated_sigma)
        or calibrated_sigma <= 0
        or calibrated_sigma not in [0.1 / 2**k for k in range(9)]
        or any(
            type(value) not in (float, int) or not math.isfinite(value) or not -0.5 <= value <= 0.5
            for value in utilities.values()
        )
    ):
        raise EpisodicHeadESError("center update utility or calibrated sigma is invalid")
    directions = _directions(generation_index)
    delta = np.zeros(325, dtype=np.float64)
    for pair in range(4):
        delta += (
            utilities[f"pair{pair + 1:02d}_plus"] - utilities[f"pair{pair + 1:02d}_minus"]
        ) * directions[pair]
    return np.asarray((float(calibrated_sigma) / 4) * delta, dtype=np.float64)


def update_episodic_head_es_center(
    *,
    generation_report_path: str | Path,
    expected_generation_report_sha256: str,
    candidate_evidence_path: str | Path,
    expected_candidate_evidence_sha256: str,
    output_root: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Learn one center only from all sixteen safely completed own-policy attempts."""

    runtime = _runtime_proof()
    try:
        context = _context(source_arguments)
        if context.private_seed_base is not None:
            raise EpisodicHeadESError("seeded batch does not authorize a center update")
        generation_ref = _ref(generation_report_path, expected_generation_report_sha256)
        report, candidates = _report_states(context, generation_ref)
        generation = _header(report, GENERATION_KIND)
        evidence_ref = _ref(candidate_evidence_path, expected_candidate_evidence_sha256)
        fitness, provenance = _candidate_fitness(context, evidence_ref, report, candidates)
        utilities = rank_utilities(fitness)
        delta = center_delta(generation, report["calibration"]["sigma_l2"], utilities)
        base = _base(context, generation, report["previous_selection"])
        actor, metrics, calibration = _calibrate_center(context, base, delta)
        center = _common(context, generation, report["previous_selection"])
        center.update(
            {
                "kind": CENTER_KIND,
                "candidate_generation": generation_ref,
                "candidate_evidence": evidence_ref,
                "fitness": fitness,
                "utilities": utilities,
                "fitness_provenance": provenance,
                "calibration": calibration,
                "roles": {"center": metrics},
            }
        )
        return _publish(context, output_root, center, {"center": actor})
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES center learning")


def _selection_value(context: _Context, center_ref: Any, evidence_ref: Any) -> dict[str, Any]:
    report, states = _report_states(context, center_ref)
    generation = _header(report, CENTER_KIND)
    evidence, _ = _json_ref(context, evidence_ref)
    if _header(evidence, GENERATION_EVIDENCE_KIND) != generation:
        raise EpisodicHeadESError("generation guard evidence belongs to another generation")
    _same(
        evidence.get("candidate_evidence"), report["candidate_evidence"], "guard candidate evidence"
    )
    provenance = report["fitness_provenance"]
    kwargs = {
        "generation": generation,
        "identity": provenance["comparison_identity_sha256"],
        "map_fingerprint": provenance["map_fingerprint"],
        "count": 3,
        "inventory": provenance["runtime_source_inventory_sha256"],
    }
    if (
        evidence.get("runtime_source_inventory_sha256")
        != provenance["runtime_source_inventory_sha256"]
    ):
        raise EpisodicHeadESError("center guard runtime inventory differs from candidate fitness")
    before = _block(
        context,
        evidence.get("source_before"),
        role="source",
        actor_digest=context.parent.parameter_digest,
        **kwargs,
    )
    center = _block(
        context,
        evidence.get("center"),
        role="center",
        actor_digest=state_digest(states["center"]),
        expected_report=center_ref,
        **kwargs,
    )
    after = _block(
        context,
        evidence.get("source_after"),
        role="source",
        actor_digest=context.parent.parameter_digest,
        **kwargs,
    )
    if before["valid_nonfinishes"] or after["valid_nonfinishes"]:
        raise EpisodicHeadESError("source guard anchors must finish all three attempts")
    drift = {
        stat: abs(before[stat] - after[stat])
        for stat in ("mean_finish_time_ms", "median_finish_time_ms")
    }
    if any(value > 500 for value in drift.values()):
        raise EpisodicHeadESError("source mean or median drift invalidates the generation")
    bad = bool(center["valid_nonfinishes"]) or any(
        center[stat] > before[stat] + 500 and center[stat] > after[stat] + 500
        for stat in ("mean_finish_time_ms", "median_finish_time_ms")
    )
    previous = report["previous_selection"]
    previous_value = None if previous is None else _selection(context, previous)
    if previous_value is not None:
        _same(
            evidence.get("source_before"),
            previous_value["source_after"]["block"],
            "next generation opening source must be the exact prior closing source",
        )
    first = min(value["first_sequence"] for value in report["fitness"].values())
    last = max(value["last_sequence"] for value in report["fitness"].values())
    if not (
        before["last_sequence"] < first <= last < center["first_sequence"]
        and center["last_sequence"] < after["first_sequence"]
    ):
        raise EpisodicHeadESError("source/candidate/center/source episode order is invalid")
    pool = (
        [
            {
                "report": None,
                "generation_index": 0,
                "actor_sha256": context.parent.parameter_digest,
                "mean_advantage_ms": 0.0,
                "median_advantage_ms": 0.0,
                "best_finish_time_ms": before["best_finish_time_ms"],
            }
        ]
        if previous_value is None
        else copy.deepcopy(previous_value["validated_centers"])
    )
    proposed = {
        "report": center_ref,
        "generation_index": generation,
        "actor_sha256": state_digest(states["center"]),
        "mean_advantage_ms": center["mean_finish_time_ms"]
        - (before["mean_finish_time_ms"] + after["mean_finish_time_ms"]) / 2,
        "median_advantage_ms": center["median_finish_time_ms"]
        - (before["median_finish_time_ms"] + after["median_finish_time_ms"]) / 2,
        "best_finish_time_ms": center["best_finish_time_ms"],
    }
    if not bad:
        pool.append(proposed)
    ranked = sorted(
        pool,
        key=lambda value: (
            value["mean_advantage_ms"],
            value["median_advantage_ms"],
            value["best_finish_time_ms"],
            value["actor_sha256"],
        ),
    )
    eligible = []
    policies = {**report["fitness"], "center": center}
    for role, fitness in policies.items():
        if not fitness["valid_nonfinishes"] and all(
            fitness[stat] <= anchor[stat] - 500
            for anchor in (before, after)
            for stat in ("mean_finish_time_ms", "median_finish_time_ms")
        ):
            actor_hash = (
                state_digest(states["center"])
                if role == "center"
                else _report_states(context, report["candidate_generation"])[0]["roles"][role][
                    "actor_sha256"
                ]
            )
            eligible.append(
                {
                    "role": role,
                    "generation_index": generation,
                    "report": center_ref if role == "center" else report["candidate_generation"],
                    "actor_sha256": actor_hash,
                    "mean_finish_time_ms": fitness["mean_finish_time_ms"],
                    "median_finish_time_ms": fitness["median_finish_time_ms"],
                    "best_finish_time_ms": fitness["best_finish_time_ms"],
                }
            )
    previous_eligible = [] if previous_value is None else previous_value["confirmation_eligible"]
    eligible = sorted(
        [*previous_eligible, *eligible],
        key=lambda value: (
            value["mean_finish_time_ms"],
            value["median_finish_time_ms"],
            value["best_finish_time_ms"],
            value["actor_sha256"],
        ),
    )
    return {
        "schema_version": 1,
        "kind": SELECTION_KIND,
        "case": EPISODIC_HEAD_ES_CASE,
        "generation_index": generation,
        "source_pins": context.pins,
        "prospective_contract": context.prospective_contract,
        "prospective_clarification": context.prospective_clarification,
        "center_report": center_ref,
        "generation_evidence": evidence_ref,
        "previous_selection": previous,
        "source_drift_ms": drift,
        "source_before": before,
        "source_after": after,
        "evaluated_center": center,
        "proposed_center_rejected": bad,
        "validated_centers": ranked,
        "selected_center": ranked[0] if bad else proposed,
        "original_source_fallback": (ranked[0] if bad else proposed)["report"] is None,
        "confirmation_eligible": eligible,
        "proposed_for_confirmation": eligible[0] if generation == 3 and eligible else None,
        "resume_eligible": False,
        "promotable": False,
    }


def _selection(context: _Context, reference: Any) -> dict[str, Any]:
    value, stamp = _json_ref(context, reference)
    key = str(stamp.path)
    if key in context.selections:
        return context.selections[key]
    if key in context.visiting:
        raise EpisodicHeadESError("cyclic center selection lineage")
    context.visiting.add(key)
    try:
        _header(value, SELECTION_KIND)
        expected = _selection_value(
            context, value.get("center_report"), value.get("generation_evidence")
        )
        _same(value, expected, "center continuation decision and lineage")
        context.selections[key] = value
        return value
    finally:
        context.visiting.remove(key)


def select_episodic_head_es_center(
    *,
    center_actor_path: str | Path,
    expected_center_actor_sha256: str,
    expected_center_report_sha256: str,
    generation_evidence_path: str | Path,
    expected_generation_evidence_sha256: str,
    output_path: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Publish a fail-closed continuation decision, never production promotion authority."""

    runtime = _runtime_proof()
    try:
        context = _context(source_arguments)
        if context.private_seed_base is not None:
            raise EpisodicHeadESError("seeded batch does not authorize center selection")
        actor_bytes, actor_stamp = _read_pinned(
            Path(center_actor_path), expected_center_actor_sha256
        )
        del actor_bytes
        context.stamps.append(actor_stamp)
        if Path(actor_stamp.path).name != "center.pt":
            raise EpisodicHeadESError("selection requires the evaluated center actor")
        center_ref = _ref(
            Path(actor_stamp.path).parent / "report.json", expected_center_report_sha256
        )
        report, _ = _report_states(context, center_ref)
        if report["artifacts"]["center"]["sha256"] != expected_center_actor_sha256:
            raise EpisodicHeadESError("selection actor/report hash mismatch")
        evidence_ref = _ref(generation_evidence_path, expected_generation_evidence_sha256)
        value = _selection_value(context, center_ref, evidence_ref)
        raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        context.unchanged()
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_exclusive(target, raw)
        context.unchanged()
        return {
            "selection": str(target),
            "selection_sha256": hashlib.sha256(raw).hexdigest(),
            "decision": value,
            "resume_eligible": False,
            "promotable": False,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES center selection")


def load_frozen_episodic_head_es_policy(
    *,
    es_actor_path: str | Path,
    expected_es_actor_sha256: str,
    expected_es_report_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenEpisodicHeadESSource]:
    """Reconstruct all capsule parameters and selected whole-panel bounds before admission."""

    runtime = _runtime_proof()
    try:
        raw, pilot = _read_pinned(Path(es_actor_path), expected_es_actor_sha256)
        try:
            capsule = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise EpisodicHeadESError("ES selected actor safe decoding failed") from exc
        if not isinstance(capsule, dict) or capsule.get("kind") not in (
            CAPSULE_KIND,
            SEEDED_CAPSULE_KIND,
            MODERATE_CAPSULE_KIND,
        ):
            raise EpisodicHeadESError("ES actor capsule kind is invalid")
        role = capsule.get("role")
        if role not in (*ROLES, "center") or Path(pilot.path).name != f"{role}.pt":
            raise EpisodicHeadESError("ES actor role or filename is invalid")
        context = _context({**source_arguments, **_prospective_arguments(capsule)})
        expected_kind = _capsule_kind(_generation_kind(context))
        if capsule["kind"] != expected_kind:
            raise EpisodicHeadESError("actor capsule family does not match its pinned contract")
        context.stamps.append(pilot)
        reference = _ref(Path(pilot.path).parent / "report.json", expected_es_report_sha256)
        report, states = _report_states(context, reference)
        if role not in states or report["artifacts"][role]["sha256"] != pilot.sha256:
            raise EpisodicHeadESError("selected ES actor is not in its report")
        # _report_states has already recomputed the canonical first-admissible
        # calibration and full-panel metrics for every role once in this context.
        policy = _policy(context.arguments["config"], states[role], pilot.sha256)
        context.unchanged()
        stamps = tuple(dict.fromkeys(context.stamps))
        report_stamp = next(stamp for stamp in stamps if str(stamp.path) == reference["path"])
        return policy, FrozenEpisodicHeadESSource(
            parent=context.parent,
            pilot=pilot,
            report=report_stamp,
            parameter_digest=policy.require_unchanged(),
            role=role,
            generation_index=report["generation_index"],
            provenance_stamps=stamps,
            source_pins=copy.deepcopy(context.pins),
            ledger=copy.deepcopy(LEDGER),
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES public loading")


def verify_frozen_episodic_head_es_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenEpisodicHeadESSource,
    es_actor_path: str | Path,
    expected_es_actor_sha256: str,
    expected_es_report_sha256: str,
    **source_arguments: Any,
) -> FrozenEpisodicHeadESSource:
    """Check active actor and every admitted source/evidence file through strict reload."""

    runtime = _runtime_proof()
    try:
        if policy.require_unchanged() != before.parameter_digest:
            raise EpisodicHeadESError("active ES policy no longer matches its admitted actor")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_episodic_head_es_policy(
            **source_arguments,
            es_actor_path=es_actor_path,
            expected_es_actor_sha256=expected_es_actor_sha256,
            expected_es_report_sha256=expected_es_report_sha256,
        )
        reloaded.require_unchanged()
        if after != before:
            raise EpisodicHeadESError("ES actor/source/evidence lineage changed during evaluation")
        return after
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES postverification")


def _winner_value(context: _Context, reference: Any) -> dict[str, Any]:
    latest = _selection(context, reference)
    if latest["generation_index"] != 3:
        raise EpisodicHeadESError("confirmation requires all three completed generation decisions")
    chain = [latest]
    while chain[-1]["previous_selection"] is not None:
        chain.append(_selection(context, chain[-1]["previous_selection"]))
    chain.reverse()
    if [item["generation_index"] for item in chain] != [1, 2, 3]:
        raise EpisodicHeadESError("confirmation lineage is incomplete or reordered")
    attempts = list(chain[0]["source_before"]["attempt_sha256"])
    for item in chain:
        center, _states = _report_states(context, item["center_report"])
        for role in ROLES:
            attempts.extend(center["fitness"][role]["attempt_sha256"])
        attempts.extend(item["evaluated_center"]["attempt_sha256"])
        attempts.extend(item["source_after"]["attempt_sha256"])
    if len(attempts) != 69 or len(set(attempts)) != 69:
        raise EpisodicHeadESError(
            "confirmation does not retain exactly 69 distinct actual learning episodes"
        )
    eligible = latest["confirmation_eligible"]
    winner = eligible[0] if eligible else None
    return {
        "schema_version": 1,
        "kind": CONFIRMATION_KIND,
        "case": EPISODIC_HEAD_ES_CASE,
        "generation_index": 3,
        "source_pins": context.pins,
        "prospective_contract": context.prospective_contract,
        "prospective_clarification": context.prospective_clarification,
        "latest_selection": reference,
        "own_attempt_count": 69,
        "own_attempt_sha256": attempts,
        "eligible": eligible,
        "winner": winner,
        "fresh_confirmation_authorized": winner is not None,
        "fresh_confirmation_attempts_per_block": 5,
        "fresh_confirmation_sequence": ["source", "winner", "winner", "source"],
        "resume_eligible": False,
        "promotable": False,
        "official_PB_or_promotion_proof": False,
    }


def select_episodic_head_es_winner(
    *,
    selection_path: str | Path,
    expected_selection_sha256: str,
    output_path: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    """After all 69 learning attempts, publish at most one eligible fresh-confirmation policy."""

    runtime = _runtime_proof()
    try:
        context = _context(source_arguments)
        if context.private_seed_base is not None:
            raise EpisodicHeadESError("seeded batch does not authorize legacy winner selection")
        value = _winner_value(context, _ref(selection_path, expected_selection_sha256))
        raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        context.unchanged()
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_exclusive(target, raw)
        context.unchanged()
        return {
            "confirmation_selection": str(target),
            "confirmation_selection_sha256": hashlib.sha256(raw).hexdigest(),
            "decision": value,
            "resume_eligible": False,
            "promotable": False,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES confirmation publication")


def verify_episodic_head_es_confirmation_selection(
    *,
    confirmation_selection_path: str | Path,
    expected_confirmation_selection_sha256: str,
    es_actor_path: str | Path,
    expected_es_actor_sha256: str,
    expected_es_report_sha256: str,
    before: FrozenEpisodicHeadESSource | None = None,
    **source_arguments: Any,
) -> ImmutableFileStamp:
    """Authorize five attempts only for the exact reconstructed winner, never a generic actor."""

    runtime = _runtime_proof()
    try:
        raw, stamp = _read_pinned(
            Path(confirmation_selection_path), expected_confirmation_selection_sha256
        )
        try:
            value = json.loads(raw, object_pairs_hook=_unique_object)
        except Exception as exc:
            raise EpisodicHeadESError("confirmation selection JSON decoding failed") from exc
        if not isinstance(value, dict):
            raise EpisodicHeadESError("confirmation selection is not an object")
        _finite_json(value)
        _header(value, CONFIRMATION_KIND)
        context = _context({**source_arguments, **_prospective_arguments(value)})
        context.stamps.append(stamp)
        expected = _winner_value(context, value.get("latest_selection"))
        _same(value, expected, "confirmation winner eligibility and exact 69-episode lineage")
        winner = value.get("winner")
        if winner is None or value.get("fresh_confirmation_authorized") is not True:
            raise EpisodicHeadESError("no policy earned fresh-confirmation eligibility")
        report, states = _report_states(context, winner["report"])
        role = winner["role"]
        if (
            role not in states
            or state_digest(states[role]) != winner["actor_sha256"]
            or report["artifacts"][role]["sha256"] != expected_es_actor_sha256
            or Path(es_actor_path).resolve() != Path(winner["report"]["path"]).parent / f"{role}.pt"
            or expected_es_report_sha256 != winner["report"]["sha256"]
        ):
            raise EpisodicHeadESError(
                "five-attempt policy is not the exact selected winner actor/report"
            )
        if before is None:
            policy, before = load_frozen_episodic_head_es_policy(
                es_actor_path=es_actor_path,
                expected_es_actor_sha256=expected_es_actor_sha256,
                expected_es_report_sha256=expected_es_report_sha256,
                **source_arguments,
            )
            policy.require_unchanged()
        if (
            not isinstance(before, FrozenEpisodicHeadESSource)
            or before.parameter_digest != winner["actor_sha256"]
            or before.role != role
            or before.generation_index != winner["generation_index"]
            or Path(before.pilot.path) != Path(es_actor_path).resolve()
            or before.pilot.sha256 != expected_es_actor_sha256
            or before.report.sha256 != expected_es_report_sha256
        ):
            raise EpisodicHeadESError("admitted frozen source differs from the selected winner")
        for prior in before.provenance_stamps:
            require_immutable_file_unchanged(prior)
        context.unchanged()
        return stamp
    finally:
        _require_runtime_proof_unchanged(runtime, "episodic ES confirmation verification")
