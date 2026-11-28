"""Bounded interleaved own-lap ES over the audited 325-D hybrid actor heads.

This is a deliberately small successor to :mod:`episodic_head_es`.  It reuses
the established coordinate, panel and deterministic-policy machinery, but it
does not reinterpret the closed v1 experiment.  Its starting center is an
immutable actor-only import that was admitted by the historical public loader
before the runtime changed.  Current admission authenticates that import and
the original 397b source; it does not claim to replay the historical loader.

The module never controls the game.  Live attempts are admitted through
``own_episode_evidence`` and every published policy is diagnostic-only.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.episodic_head_es import (
    COORDINATES,
    EpisodicHeadESError,
    _coordinates,
    _panel_values,
    _state,
)
from tmrl_speedrun.evaluation import (
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    immutable_file_stamp,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.own_episode_evidence import (
    BlockExpectation,
    EvidenceContext,
    EvidenceProfile,
    ordered_blocks,
    read_verified_block,
)
from tmrl_speedrun.steering_head_search import (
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

INTERLEAVED_ES_CASE = "episodic_head_es_interleaved_v1"
ORIGIN_CAPSULE_KIND = "tmrl_interleaved_es_origin_actor_v1"
ORIGIN_RECEIPT_KIND = "tmrl_interleaved_es_origin_import_v1"
CONTRACT_KIND = "tmrl_episodic_head_es_interleaved_contract_v1"
CAPSULE_KIND = "tmrl_episodic_head_es_interleaved_actor_v1"
GENERATION_KIND = "tmrl_episodic_head_es_interleaved_generation_v1"
CENTER_KIND = "tmrl_episodic_head_es_interleaved_center_v1"
SELECTION_KIND = "tmrl_episodic_head_es_interleaved_selection_v1"
CONTEXT_KIND = "tmrl_episodic_head_es_interleaved_context_v1"
PAIR_EVIDENCE_KIND = "tmrl_episodic_head_es_interleaved_pair_evidence_v1"
CENTER_EVIDENCE_KIND = "tmrl_episodic_head_es_interleaved_center_evidence_v1"
FINAL_KIND = "tmrl_episodic_head_es_interleaved_confirmation_v1"
COMPARISON_KIND = "tmrl_interleaved_es_deterministic_comparison_v1"
ATTEMPT_KIND = "tmrl_interleaved_es_attempt_v1"
CUSTODY_KIND = "tmrl_interleaved_es_block_custody_v1"

MAX_GENERATIONS = 6
CANDIDATE_ROLES = tuple(
    f"pair{pair:02d}_{sign}" for pair in range(1, 5) for sign in ("minus", "plus")
)
PUBLISHED_ROLES = ("source", "origin", "base", *CANDIDATE_ROLES)
PRIVATE_SEED_BASE = 2026101801
PRIVATE_SEED_STRIDE = 1009
NONFINISH_PENALTY_MS = 180_000

PAIR_ROUND_SEQUENCES = (
    ("source", "minus", "plus", "plus", "minus", "source"),
    ("source", "plus", "minus", "minus", "plus", "source"),
)
CENTER_CHECK_SEQUENCE = (
    "source",
    "center",
    "center",
    "source",
    "source",
    "center",
    "center",
    "source",
)
INITIAL_SEQUENCE = ("source", "origin", "origin", "source", "source", "origin", "origin", "source")
CONFIRMATION_SEQUENCE = tuple(
    role
    for _ in range(3)
    for block in (
        ("source", "winner", "winner", "source"),
        ("winner", "source", "source", "winner"),
    )
    for role in block
)

RECIPE: dict[str, Any] = {
    "schema_version": 1,
    "case": INTERLEAVED_ES_CASE,
    "dimension": 325,
    "max_generations": MAX_GENERATIONS,
    "direction_pairs": 4,
    "private_seed_base": PRIVATE_SEED_BASE,
    "private_seed_stride": PRIVATE_SEED_STRIDE,
    "rng": "numpy.Generator(PCG64)",
    "initial_sigma_l2": 0.1,
    "max_halvings": 8,
    "candidate_steering_bound": 0.04,
    "candidate_effective_logit_bound": 0.10,
    "center_steering_bound": 0.02,
    "center_effective_logit_bound": 0.05,
    "pair_round_sequences": [list(value) for value in PAIR_ROUND_SEQUENCES],
    "pair_order": "rotate_left_by_(generation_index-1)_mod_4",
    "pair_laps": 48,
    "center_check_sequence": list(CENTER_CHECK_SEQUENCE),
    "center_check_laps": 8,
    "generation_laps": 56,
    "initial_sequence": list(INITIAL_SEQUENCE),
    "initial_laps": 8,
    "confirmation_sequence": list(CONFIRMATION_SEQUENCE),
    "confirmation_laps": 24,
    "max_total_laps": 368,
    "panel_order": "occupied_physical_observations_then_next_observations",
    "coordinate_order": [[name, row] for name, row in COORDINATES],
    "fitness": "signed_mean_minus_shared_two_source_anchor_mean_per_block_then_average_two_blocks",
    "rank_utility": "finish_first_then_0.5-average_exact_tie_rank/7",
    "center_delta": "sigma/4*sum((utility_plus-utility_minus)*unit_direction)",
    "source_variance_is_diagnostic_only": True,
    "center_nonfinish_rolls_back_immediately": True,
    "successive_center_regression_checks_to_stop": 2,
    "center_mean_and_median_regression_limit_ms": 500.0,
    "resume_eligible": False,
    "promotable": False,
}

LEDGER: dict[str, Any] = {
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "production_rng_advanced": False,
    "human_data_used": False,
    "live_authorization_or_promotion": False,
}

PROFILE = EvidenceProfile(
    case=INTERLEAVED_ES_CASE,
    comparison_kind=COMPARISON_KIND,
    attempt_kind=ATTEMPT_KIND,
    custody_kind=CUSTODY_KIND,
    case_field="interleaved_es_case",
    stage_field="interleaved_es_stage",
    authorization_field="interleaved_es_context",
)


class InterleavedHeadESError(EpisodicHeadESError):
    """The bounded interleaved actor, evidence, or lineage is not provable."""


@dataclass(frozen=True, slots=True)
class LapSpec:
    generation: int
    phase: str
    block_index: int
    slot_index: int
    role: str
    pair_index: int | None
    actor_origin_generation: int
    actor_role: str

    @property
    def lap_id(self) -> str:
        return (
            f"g{self.generation:02d}-{self.phase}-b{self.block_index:02d}-"
            f"s{self.slot_index:02d}-{self.role}"
        )


@dataclass(frozen=True, slots=True)
class InterleavedEvaluationContext:
    stamp: ImmutableFileStamp
    stage: str
    generation_index: int
    block_index: int
    slot_index: int
    evaluation_role: str
    actor_origin_generation: int
    actor_role: str


@dataclass(frozen=True, slots=True)
class FrozenInterleavedOrigin:
    parent: FrozenPolicySource
    origin: ImmutableFileStamp
    receipt: ImmutableFileStamp
    parameter_digest: str
    source_pins: dict[str, Any]
    panel_sha256: str
    provenance_stamps: tuple[ImmutableFileStamp, ...]


@dataclass(frozen=True, slots=True)
class FrozenInterleavedPolicySource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    origin: ImmutableFileStamp
    origin_receipt: ImmutableFileStamp
    parameter_digest: str
    role: str
    generation_index: int
    actor_origin_generation: int
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    source_pins: dict[str, Any]
    ledger: dict[str, Any]
    case: str = INTERLEAVED_ES_CASE


@dataclass(frozen=True, slots=True)
class _ReportRootSnapshot:
    report: dict[str, Any]
    states: dict[str, dict[str, Any]]
    stamp: ImmutableFileStamp
    provenance_stamps: tuple[ImmutableFileStamp, ...]


@dataclass
class _OperationCache:
    """Validated report roots shared only inside one public operation."""

    report_roots: dict[tuple[str, str], _ReportRootSnapshot] = field(default_factory=dict)
    visiting_report_roots: set[tuple[str, str]] = field(default_factory=set)


@dataclass
class _Context:
    arguments: dict[str, Any]
    source_policy: FrozenDeterministicSACPolicy
    origin_policy: FrozenDeterministicSACPolicy
    parent: FrozenPolicySource
    source_pins: dict[str, Any]
    panel: NDArray[np.float32]
    contract: dict[str, Any]
    contract_stamp: ImmutableFileStamp
    origin_capsule: dict[str, Any]
    origin_stamp: ImmutableFileStamp
    origin_receipt: dict[str, Any]
    receipt_stamp: ImmutableFileStamp
    stamps: list[ImmutableFileStamp]
    foundation_stamps: tuple[ImmutableFileStamp, ...] = ()
    operation_cache: _OperationCache = field(default_factory=_OperationCache)
    reports: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]]] = field(
        default_factory=dict
    )
    selections: dict[str, dict[str, Any]] = field(default_factory=dict)
    visiting_selections: set[str] = field(default_factory=set)
    base_panel_values: dict[str, tuple[NDArray[np.float32], NDArray[np.float32]]] = field(
        default_factory=dict
    )
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.foundation_stamps:
            self.foundation_stamps = tuple(dict.fromkeys(self.stamps))

    def unchanged(self) -> None:
        self.source_policy.require_unchanged()
        self.origin_policy.require_unchanged()
        for stamp in dict.fromkeys(self.stamps):
            require_immutable_file_unchanged(stamp)


def _remember_stamps(context: _Context, stamps: tuple[ImmutableFileStamp, ...]) -> None:
    by_path = {stamp.path: stamp for stamp in context.stamps}
    for stamp in stamps:
        previous = by_path.get(stamp.path)
        if previous is not None and previous != stamp:
            raise InterleavedHeadESError("an immutable report-root path changed")
        require_immutable_file_unchanged(stamp)
        if previous is None:
            context.stamps.append(stamp)
            by_path[stamp.path] = stamp


def _fork_report_root_context(context: _Context) -> _Context:
    """Create an independent provenance root while reusing operation-local proofs."""

    _remember_stamps(context, context.foundation_stamps)
    fresh = _Context(
        arguments=context.arguments,
        source_policy=context.source_policy,
        origin_policy=context.origin_policy,
        parent=context.parent,
        source_pins=context.source_pins,
        panel=context.panel,
        contract=context.contract,
        contract_stamp=context.contract_stamp,
        origin_capsule=context.origin_capsule,
        origin_stamp=context.origin_stamp,
        origin_receipt=context.origin_receipt,
        receipt_stamp=context.receipt_stamp,
        stamps=list(context.foundation_stamps),
        foundation_stamps=context.foundation_stamps,
        operation_cache=context.operation_cache,
        base_panel_values=context.base_panel_values,
    )
    fresh.unchanged()
    return fresh


def _ref(path: str | Path, sha256: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(sha256, "reference hash")}


def _integer(value: Any, label: str, minimum: int = 0, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        suffix = "" if maximum is None else f" and <= {maximum}"
        raise InterleavedHeadESError(f"{label} must be an integer >= {minimum}{suffix}")
    return int(value)


def _json(context: _Context | None, reference: Any) -> tuple[dict[str, Any], ImmutableFileStamp]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise InterleavedHeadESError("immutable JSON reference schema is invalid")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise InterleavedHeadESError("immutable JSON decoding failed") from exc
    _finite_json(value)
    if not isinstance(value, dict):
        raise InterleavedHeadESError("immutable JSON must be an object")
    if context is not None:
        context.stamps.append(stamp)
    return value, stamp


def _json_payload(value: Any, label: str) -> dict[str, Any]:
    """Normalize an in-memory descriptor exactly as its immutable JSON producer does."""

    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result = json.loads(raw, object_pairs_hook=_unique_object)
    except (TypeError, ValueError) as exc:
        raise InterleavedHeadESError(f"{label} is not canonical JSON") from exc
    _finite_json(result)
    if not isinstance(result, dict):
        raise InterleavedHeadESError(f"{label} must be a JSON object")
    return result


def _stamp(value: Any, label: str) -> ImmutableFileStamp:
    if not isinstance(value, dict) or set(value) != {"path", "size_bytes", "mtime_ns", "sha256"}:
        raise InterleavedHeadESError(f"{label} stamp schema is invalid")
    if type(value["path"]) is not str or not value["path"]:
        raise InterleavedHeadESError(f"{label} stamp path is invalid")
    _sha256(value["sha256"], f"{label} stamp hash")
    _integer(value["size_bytes"], f"{label} stamp size")
    _integer(value["mtime_ns"], f"{label} stamp timestamp")
    return ImmutableFileStamp(**value)


def _generation(value: Any) -> int:
    return _integer(value, "generation index", 1, MAX_GENERATIONS)


def generation_schedule(generation_index: int) -> tuple[LapSpec, ...]:
    """Return the immutable 56-lap pair-plus-center schedule for one generation."""

    generation = _generation(generation_index)
    rows: list[LapSpec] = []
    block = 0
    pair_order = tuple(range(1, 5))
    offset = (generation - 1) % len(pair_order)
    pair_order = pair_order[offset:] + pair_order[:offset]
    for pair in pair_order:
        for sequence in PAIR_ROUND_SEQUENCES:
            block += 1
            for slot, short_role in enumerate(sequence, 1):
                role = "source" if short_role == "source" else f"pair{pair:02d}_{short_role}"
                rows.append(
                    LapSpec(
                        generation,
                        "pair",
                        block,
                        slot,
                        role,
                        pair,
                        0 if role == "source" else generation,
                        role,
                    )
                )
    block += 1
    for slot, role in enumerate(CENTER_CHECK_SEQUENCE, 1):
        rows.append(
            LapSpec(
                generation,
                "center_check",
                block,
                slot,
                role,
                None,
                0 if role == "source" else generation,
                role,
            )
        )
    if len(rows) != 56 or len({row.lap_id for row in rows}) != 56:
        raise InterleavedHeadESError("internal interleaved schedule is not exact")
    return tuple(rows)


def initial_schedule() -> tuple[LapSpec, ...]:
    return tuple(
        LapSpec(1, "initial", 0, slot, role, None, 0, role)
        for slot, role in enumerate(INITIAL_SEQUENCE, 1)
    )


def confirmation_schedule() -> tuple[LapSpec, ...]:
    return tuple(
        LapSpec(
            MAX_GENERATIONS + 1,
            "confirmation",
            block,
            slot,
            role,
            None,
            0 if role == "source" else MAX_GENERATIONS,
            role,
        )
        for block in range(1, 4)
        for slot, role in enumerate(CONFIRMATION_SEQUENCE[(block - 1) * 8 : block * 8], 1)
    )


def _directions(generation: int) -> NDArray[np.float64]:
    generator = np.random.Generator(
        np.random.PCG64(PRIVATE_SEED_BASE + PRIVATE_SEED_STRIDE * (_generation(generation) - 1))
    )
    directions = generator.standard_normal((4, 325), dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(directions).all() or np.any(norms <= 0):
        raise InterleavedHeadESError("private direction generation failed")
    return np.asarray(directions / norms[:, None], dtype=np.float64)


def _candidate_states(
    base: dict[str, Any], generation: int, sigma: float
) -> dict[str, dict[str, Any]]:
    center = _coordinates(base)
    directions = _directions(generation)
    return {
        f"pair{pair + 1:02d}_{sign}": _state(base, center + factor * sigma * directions[pair])
        for pair in range(4)
        for sign, factor in (("minus", -1.0), ("plus", 1.0))
    }


def _metrics(context: _Context, base: dict[str, Any], actor: dict[str, Any]) -> dict[str, Any]:
    base_hash = state_digest(base)
    if base_hash not in context.base_panel_values:
        context.base_panel_values[base_hash] = _panel_values(
            _policy(context.arguments["config"], base, context.parent.checkpoint.sha256),
            context.panel,
        )
    base_steering, base_pedals = context.base_panel_values[base_hash]
    policy = _policy(context.arguments["config"], actor, context.parent.checkpoint.sha256)
    steering, pedals = _panel_values(policy, context.panel)
    steering_delta = np.abs(steering.astype(np.float64) - base_steering.astype(np.float64))
    pedal_delta = np.abs(pedals.astype(np.float64) - base_pedals.astype(np.float64))
    return {
        "actor_sha256": policy.require_unchanged(),
        "max_abs_requested_steering_delta": float(steering_delta.max()),
        "max_abs_effective_physical_pedal_logit_delta": float(pedal_delta.max()),
        "pedal_argmax_changes": int(np.count_nonzero(base_pedals.argmax(1) != pedals.argmax(1))),
        "changed_panel_steering_rows": int(np.count_nonzero(steering_delta)),
        "changed_coordinates": int(np.count_nonzero(_coordinates(base) != _coordinates(actor))),
    }


def _within(metrics: dict[str, Any], *, center: bool) -> bool:
    bounds = (0.02, 0.05) if center else (0.04, 0.10)
    return all(
        type(metrics.get(key)) in (int, float)
        and not isinstance(metrics[key], bool)
        and math.isfinite(metrics[key])
        and 0 <= metrics[key] <= bound
        for key, bound in zip(
            ("max_abs_requested_steering_delta", "max_abs_effective_physical_pedal_logit_delta"),
            bounds,
            strict=True,
        )
    )


def _calibrate_candidates(
    context: _Context, base: dict[str, Any], generation: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    for halvings in range(9):
        sigma = 0.1 / 2**halvings
        states = _candidate_states(base, generation, sigma)
        metrics = {role: _metrics(context, base, actor) for role, actor in states.items()}
        if all(
            _within(value, center=False) and value["changed_coordinates"] > 0
            for value in metrics.values()
        ):
            return (
                states,
                metrics,
                {
                    "sigma_l2": sigma,
                    "halvings": halvings,
                    "directions_sha256": state_digest(_directions(generation)),
                },
            )
    raise InterleavedHeadESError("joint bounded candidate calibration failed")


def _center_delta(
    generation: int, sigma: float, utilities: dict[str, float]
) -> NDArray[np.float64]:
    if set(utilities) != set(CANDIDATE_ROLES):
        raise InterleavedHeadESError("center update needs all eight rank utilities")
    if (
        type(sigma) not in (int, float)
        or isinstance(sigma, bool)
        or sigma not in [0.1 / 2**k for k in range(9)]
    ):
        raise InterleavedHeadESError("center update sigma is invalid")
    if any(
        type(value) not in (int, float)
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not -0.5 <= value <= 0.5
        for value in utilities.values()
    ):
        raise InterleavedHeadESError("center update utility is invalid")
    result = np.zeros(325, dtype=np.float64)
    directions = _directions(generation)
    for pair in range(4):
        result += (
            utilities[f"pair{pair + 1:02d}_plus"] - utilities[f"pair{pair + 1:02d}_minus"]
        ) * directions[pair]
    return np.asarray((float(sigma) / 4) * result, dtype=np.float64)


def _calibrate_center(
    context: _Context, base: dict[str, Any], delta: NDArray[np.float64]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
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
    raise InterleavedHeadESError("joint bounded center calibration failed")


def _score_row(value: Any, label: str) -> tuple[str, int | None, int]:
    if not isinstance(value, dict) or set(value) != {"reason", "finish_time_ms", "score_ms"}:
        raise InterleavedHeadESError(f"{label} outcome schema is invalid")
    reason = value["reason"]
    finish = value["finish_time_ms"]
    score = value["score_ms"]
    if reason == "finish":
        finish = _integer(finish, f"{label} finish", 1)
        if type(score) is not int or score != finish:
            raise InterleavedHeadESError(f"{label} finish score differs")
    elif reason in ("stuck", "backward", "timeout", "no_progress"):
        if finish is not None or type(score) is not int or score != NONFINISH_PENALTY_MS:
            raise InterleavedHeadESError(f"{label} nonfinish score differs")
    else:
        raise InterleavedHeadESError(f"{label} reason is invalid")
    return str(reason), finish, int(score)


def _validate_origin_receipt(
    receipt: dict[str, Any], capsule: dict[str, Any], origin_ref: dict[str, str]
) -> None:
    required = {
        "schema_version",
        "kind",
        "captured_at_utc",
        "actor",
        "actor_sha256",
        "source_pins",
        "historical_actor",
        "historical_report",
        "historical_selection",
        "historical_provenance_stamps_at_capture",
        "historical_selection_stamps_at_capture",
        "strict_public_load_passed",
        "strict_public_reload_passed",
        "strict_selection_reconstruction_passed",
        "runtime_rng_thread_grad_state_preserved",
        "historical_runtime_may_change_after_capture",
        "new_fitness_reused",
        "learner_state_imported",
        "controls_used",
        "resume_eligible",
        "promotable",
    }
    if (
        set(receipt) != required
        or receipt.get("schema_version") != 1
        or receipt.get("kind") != ORIGIN_RECEIPT_KIND
    ):
        raise InterleavedHeadESError("origin receipt schema or kind is invalid")
    if type(receipt.get("captured_at_utc")) is not str or not receipt["captured_at_utc"]:
        raise InterleavedHeadESError("origin capture timestamp is missing")
    _same(receipt.get("actor"), origin_ref, "origin receipt actor reference")
    for key in (
        "actor_sha256",
        "source_pins",
        "historical_actor",
        "historical_report",
        "historical_selection",
    ):
        _same(receipt.get(key), capsule.get(key), f"origin receipt {key}")
    for key in (
        "strict_public_load_passed",
        "strict_public_reload_passed",
        "strict_selection_reconstruction_passed",
        "runtime_rng_thread_grad_state_preserved",
        "historical_runtime_may_change_after_capture",
    ):
        if receipt.get(key) is not True:
            raise InterleavedHeadESError("origin historical import proof is incomplete")
    for key in (
        "new_fitness_reused",
        "learner_state_imported",
        "controls_used",
        "resume_eligible",
        "promotable",
    ):
        if receipt.get(key) is not False:
            raise InterleavedHeadESError("origin import makes an unauthorized claim")
    for key in (
        "historical_provenance_stamps_at_capture",
        "historical_selection_stamps_at_capture",
    ):
        values = receipt.get(key)
        if not isinstance(values, list) or not values:
            raise InterleavedHeadESError("origin historical stamp inventory is empty")
        paths = set()
        for value in values:
            stamp = _stamp(value, "historical capture")
            path = str(Path(stamp.path))
            if path in paths:
                raise InterleavedHeadESError(
                    "origin historical stamp inventory contains duplicates"
                )
            paths.add(path)


def _load_origin(
    *,
    origin_ref: dict[str, str],
    receipt_ref: dict[str, str],
    baseline: FrozenDeterministicSACPolicy,
    parent: FrozenPolicySource,
    source_pins: dict[str, Any],
    config: Any,
    panel: NDArray[np.float32],
) -> tuple[
    FrozenDeterministicSACPolicy,
    dict[str, Any],
    ImmutableFileStamp,
    dict[str, Any],
    ImmutableFileStamp,
    list[ImmutableFileStamp],
]:
    raw, origin_stamp = _read_pinned(Path(origin_ref["path"]), origin_ref["sha256"])
    try:
        capsule = _torch_load(raw)
    except Exception as exc:
        raise InterleavedHeadESError("origin actor safe decoding failed") from exc
    required = {
        "schema_version",
        "kind",
        "actor_state",
        "actor_sha256",
        "source_pins",
        "historical_actor",
        "historical_report",
        "historical_selection",
        "resume_eligible",
        "promotable",
    }
    if (
        not isinstance(capsule, dict)
        or set(capsule) != required
        or capsule.get("schema_version") != 1
        or capsule.get("kind") != ORIGIN_CAPSULE_KIND
    ):
        raise InterleavedHeadESError("origin actor capsule schema or kind is invalid")
    if capsule.get("resume_eligible") is not False or capsule.get("promotable") is not False:
        raise InterleavedHeadESError("origin actor cannot grant resume or promotion")
    _same(capsule.get("source_pins"), source_pins, "origin original source pins")
    actor = capsule.get("actor_state")
    if not isinstance(actor, dict) or state_digest(actor) != capsule.get("actor_sha256"):
        raise InterleavedHeadESError("origin actor digest differs")
    source_state = dict(baseline.actor.state_dict())
    reconstructed = _state(source_state, _coordinates(actor))
    _same(actor, reconstructed, "origin fixed-coordinate scope versus 397b")
    if not np.any(_coordinates(actor) != _coordinates(source_state)):
        raise InterleavedHeadESError("origin actor is not a learned 325-D center")
    policy = _policy(config, actor, parent.checkpoint.sha256)
    if policy.require_unchanged() != capsule["actor_sha256"]:
        raise InterleavedHeadESError("origin policy digest differs")
    receipt, receipt_stamp = _json(None, receipt_ref)
    _validate_origin_receipt(receipt, capsule, origin_ref)
    historical_actor = _stamp(capsule["historical_actor"], "historical actor")
    historical_report = _stamp(capsule["historical_report"], "historical report")
    selection_ref = capsule["historical_selection"]
    if not isinstance(selection_ref, dict) or set(selection_ref) != {"path", "sha256"}:
        raise InterleavedHeadESError("historical selection reference is invalid")
    selection, selection_stamp = _json(None, selection_ref)
    if (
        selection.get("schema_version") != 1
        or selection.get("kind") != "tmrl_episodic_head_es_center_selection_v1"
        or selection.get("case") != "episodic_head_es_v1"
        or selection.get("generation_index") != 1
        or selection.get("proposed_center_rejected") is not False
        or selection.get("selected_center", {}).get("actor_sha256") != capsule["actor_sha256"]
    ):
        raise InterleavedHeadESError("historical origin selection linkage is invalid")
    if (
        selection.get("selected_center", {}).get("report", {}).get("sha256")
        != historical_report.sha256
    ):
        raise InterleavedHeadESError("historical origin report/selection linkage differs")
    for stamp in (historical_actor, historical_report, selection_stamp):
        require_immutable_file_unchanged(stamp)
    # Historical runtime stamps are capture evidence only.  Requiring every old
    # runtime byte here would recreate the exact compatibility problem this
    # import was designed to solve.
    _panel_values(policy, panel)
    return (
        policy,
        capsule,
        origin_stamp,
        receipt,
        receipt_stamp,
        [historical_actor, historical_report, selection_stamp],
    )


def _torch_load(raw: bytes) -> Any:
    from tmrl_speedrun.evaluation import _torch

    return _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)


def _contract_context(
    source_arguments: dict[str, Any],
    contract_ref: dict[str, str],
    origin_ref: dict[str, str],
    receipt_ref: dict[str, str],
) -> _Context:
    source = _arguments(dict(source_arguments))
    baseline, parent, config_stamp, bundle_stamp, pins, panel = _source(source)
    contract, contract_stamp = _json(None, contract_ref)
    expected_contract_keys = {
        "schema_version",
        "kind",
        "case",
        "recipe",
        "source_pins",
        "origin",
        "diagnostic_only",
        "resume_eligible",
        "promotable",
        "production_role_mutation_authorized",
        "unbounded_continuation_authorized",
        "bounded_phase_execution_authorized",
    }
    if (
        set(contract) != expected_contract_keys
        or contract.get("schema_version") != 1
        or contract.get("kind") != CONTRACT_KIND
        or contract.get("case") != INTERLEAVED_ES_CASE
        or contract.get("diagnostic_only") is not True
        or contract.get("resume_eligible") is not False
        or contract.get("promotable") is not False
        or contract.get("production_role_mutation_authorized") is not False
        or contract.get("unbounded_continuation_authorized") is not False
        or contract.get("bounded_phase_execution_authorized") is not True
    ):
        raise InterleavedHeadESError("interleaved prospective contract is invalid")
    _same(contract.get("recipe"), RECIPE, "interleaved prospective recipe")
    _same(contract.get("source_pins"), pins, "interleaved contract source pins")
    expected_origin = {
        "actor": origin_ref,
        "receipt": receipt_ref,
        "actor_sha256": "2aa5a137dc8d81576f3eec0e4c3e5a2e782febeccdf97454b33f1aaa8aba26ab",
    }
    _same(contract.get("origin"), expected_origin, "interleaved contract origin")
    origin_policy, capsule, origin_stamp, receipt, receipt_stamp, historical = _load_origin(
        origin_ref=origin_ref,
        receipt_ref=receipt_ref,
        baseline=baseline,
        parent=parent,
        source_pins=pins,
        config=source["config"],
        panel=panel,
    )
    if origin_policy.require_unchanged() != expected_origin["actor_sha256"]:
        raise InterleavedHeadESError("contract origin actor digest differs")
    context = _Context(
        source,
        baseline,
        origin_policy,
        parent,
        pins,
        panel,
        contract,
        contract_stamp,
        capsule,
        origin_stamp,
        receipt,
        receipt_stamp,
        [
            parent.checkpoint,
            config_stamp,
            bundle_stamp,
            contract_stamp,
            origin_stamp,
            receipt_stamp,
            *historical,
        ],
    )
    context.unchanged()
    return context


def _refs(value: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    try:
        contract = value["contract"]
        origin = value["origin"]
        if not isinstance(origin, dict) or set(origin) != {"actor", "receipt", "actor_sha256"}:
            raise ValueError("origin schema")
        if (
            origin["actor_sha256"]
            != "2aa5a137dc8d81576f3eec0e4c3e5a2e782febeccdf97454b33f1aaa8aba26ab"
        ):
            raise ValueError("origin digest")
        for ref in (contract, origin["actor"], origin["receipt"]):
            if not isinstance(ref, dict) or set(ref) != {"path", "sha256"}:
                raise ValueError("reference")
        return contract, origin["actor"], origin["receipt"]
    except (KeyError, TypeError, ValueError) as exc:
        raise InterleavedHeadESError("embedded contract/origin references are invalid") from exc


def _common(context: _Context, generation: int, previous: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "case": INTERLEAVED_ES_CASE,
        "generation_index": generation,
        "contract": _ref(context.contract_stamp.path, context.contract_stamp.sha256),
        "origin": {
            "actor": _ref(context.origin_stamp.path, context.origin_stamp.sha256),
            "receipt": _ref(context.receipt_stamp.path, context.receipt_stamp.sha256),
            "actor_sha256": context.origin_capsule["actor_sha256"],
        },
        "source_pins": copy.deepcopy(context.source_pins),
        "recipe": copy.deepcopy(RECIPE),
        "ledger": copy.deepcopy(LEDGER),
        "previous_selection": previous,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "unbounded_continuation_authorized": False,
        "panel": {
            "sha256": state_digest(context.panel),
            "row_count": len(context.panel),
            "dtype": "float32",
            "ordering": RECIPE["panel_order"],
            "held_out_or_global_guarantee": False,
        },
    }


def _artifact_ref(
    report_stamp: ImmutableFileStamp, report: dict[str, Any], role: str
) -> dict[str, Any]:
    descriptor = report["artifacts"][role]
    return {
        "actor": _ref(
            Path(report_stamp.path).parent / descriptor["filename"], descriptor["sha256"]
        ),
        "report": _ref(report_stamp.path, report_stamp.sha256),
        "role": role,
        "actor_sha256": report["roles"][role]["actor_sha256"],
        "generation_index": report["generation_index"],
    }


def _origin_actor_ref(context: _Context) -> dict[str, Any]:
    return {
        "actor": _ref(context.origin_stamp.path, context.origin_stamp.sha256),
        "report": None,
        "role": "origin",
        "actor_sha256": context.origin_capsule["actor_sha256"],
        "generation_index": 0,
    }


def _actor_state_from_ref(context: _Context, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InterleavedHeadESError("selected actor reference is invalid")
    if value.get("report") is None:
        _same(value, _origin_actor_ref(context), "selected origin actor")
        return {
            key: item.detach().cpu().clone()
            for key, item in context.origin_policy.actor.state_dict().items()
        }
    report, states, stamp = _report_states(context, value.get("report"))
    role = value.get("role")
    if role not in states:
        raise InterleavedHeadESError("selected actor role is unavailable")
    _same(value, _artifact_ref(stamp, report, role), "selected actor report binding")
    return {key: item.detach().cpu().clone() for key, item in states[role].items()}


def _base_state(context: _Context, generation: int, previous: Any) -> dict[str, Any]:
    if generation == 1:
        if previous is not None:
            raise InterleavedHeadESError("generation1 cannot have a previous selection")
        return {
            key: value.detach().cpu().clone()
            for key, value in context.origin_policy.actor.state_dict().items()
        }
    if previous is None:
        raise InterleavedHeadESError("later generation requires a previous selection")
    selection = _selection(context, previous)
    if selection["generation_index"] != generation - 1:
        raise InterleavedHeadESError("selection lineage must advance by exactly one generation")
    if (
        selection["continuation_allowed"] is not True
        or selection["stop"] is not False
        or selection["bounded_next_generation_authorized"] is not True
    ):
        raise InterleavedHeadESError(
            "stopped or rolled-back selection cannot start another generation"
        )
    return _actor_state_from_ref(context, selection["working_selected_actor"])


def _generation_states(
    context: _Context, generation: int, previous: Any
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any]]:
    base = _base_state(context, generation, previous)
    candidates, candidate_metrics, calibration = _calibrate_candidates(context, base, generation)
    states = {
        "source": {
            key: value.detach().cpu().clone()
            for key, value in context.source_policy.actor.state_dict().items()
        },
        "origin": {
            key: value.detach().cpu().clone()
            for key, value in context.origin_policy.actor.state_dict().items()
        },
        "base": base,
        **candidates,
    }
    metrics = {
        "source": {
            **_metrics(context, states["source"], states["source"]),
            "actor_origin_generation": 0,
            "actor_role": "source",
        },
        "origin": {
            **_metrics(context, states["source"], states["origin"]),
            "actor_origin_generation": 0,
            "actor_role": "origin",
        },
        "base": {
            **_metrics(context, base, base),
            "actor_origin_generation": max(0, generation - 1),
            "actor_role": "base",
        },
    }
    metrics.update(
        {
            role: {**value, "actor_origin_generation": generation, "actor_role": role}
            for role, value in candidate_metrics.items()
        }
    )
    return states, metrics, calibration


def _capsule(report: dict[str, Any], role: str, actor: dict[str, Any]) -> dict[str, Any]:
    value = {key: copy.deepcopy(item) for key, item in report.items() if key != "artifacts"}
    value.update(
        {"kind": CAPSULE_KIND, "report_kind": report["kind"], "role": role, "actor": actor}
    )
    value["integrity_sha256"] = state_digest(value)
    return value


def _publish(
    context: _Context,
    output_root: str | Path,
    report: dict[str, Any],
    states: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    root = Path(output_root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError("interleaved ES output directory must be new or empty")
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
    report_raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    context.unchanged()
    root.mkdir(parents=True, exist_ok=True)
    for role, raw in encoded.items():
        _write_exclusive(root / f"{role}.pt", raw)
    _write_exclusive(root / "report.json", report_raw)
    context.unchanged()
    return {
        "case": INTERLEAVED_ES_CASE,
        "generation_index": report["generation_index"],
        "report": str(root / "report.json"),
        "report_sha256": hashlib.sha256(report_raw).hexdigest(),
        "artifacts": {
            role: {"path": str(root / f"{role}.pt"), **descriptor}
            for role, descriptor in report["artifacts"].items()
        },
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
    }


def _report_root_reference(reference: Any) -> tuple[dict[str, str], tuple[str, str]]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise InterleavedHeadESError("report-root reference schema is invalid")
    normalized = _ref(reference["path"], reference["sha256"])
    return normalized, (normalized["path"], normalized["sha256"])


def _cache_report_root(
    context: _Context,
    reference: Any,
    report: dict[str, Any],
    states: dict[str, dict[str, Any]],
    stamp: ImmutableFileStamp,
) -> None:
    _normalized, key = _report_root_reference(reference)
    snapshot = _ReportRootSnapshot(
        report=report,
        states=states,
        stamp=stamp,
        provenance_stamps=tuple(dict.fromkeys(context.stamps)),
    )
    previous = context.operation_cache.report_roots.get(key)
    if previous is None:
        context.operation_cache.report_roots[key] = snapshot
        return
    if previous.stamp != snapshot.stamp or previous.provenance_stamps != snapshot.provenance_stamps:
        raise InterleavedHeadESError("canonical report-root provenance differs within operation")
    _same(previous.report, snapshot.report, "cached canonical report")
    _same(previous.states, snapshot.states, "cached canonical actor states")


def _report_states(
    context: _Context, reference: Any
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], ImmutableFileStamp]:
    normalized, operation_key = _report_root_reference(reference)
    path_key = operation_key[0]
    if path_key in context.reports:
        _report, report_stamp = _json(context, normalized)
        cached_report, cached_states = context.reports[path_key]
        return cached_report, cached_states, report_stamp
    snapshot = context.operation_cache.report_roots.get(operation_key)
    if snapshot is not None:
        _remember_stamps(context, snapshot.provenance_stamps)
        context.reports[path_key] = (snapshot.report, snapshot.states)
        return snapshot.report, snapshot.states, snapshot.stamp
    report, report_stamp = _json(context, normalized)
    kind = report.get("kind")
    if kind not in (GENERATION_KIND, CENTER_KIND):
        raise InterleavedHeadESError("interleaved report kind is invalid")
    generation = _generation(report.get("generation_index"))
    contract_ref, origin_ref, receipt_ref = _refs(report)
    _same(
        contract_ref,
        _ref(context.contract_stamp.path, context.contract_stamp.sha256),
        "report contract",
    )
    _same(
        origin_ref,
        _ref(context.origin_stamp.path, context.origin_stamp.sha256),
        "report origin actor",
    )
    _same(
        receipt_ref,
        _ref(context.receipt_stamp.path, context.receipt_stamp.sha256),
        "report origin receipt",
    )
    _same(report.get("source_pins"), context.source_pins, "report source pins")
    _same(report.get("recipe"), RECIPE, "report recipe")
    previous = report.get("previous_selection")
    if kind == GENERATION_KIND:
        states, metrics, calibration = _generation_states(context, generation, previous)
        expected = _common(context, generation, previous)
        expected.update(
            {
                "kind": GENERATION_KIND,
                "calibration": calibration,
                "base_actor_sha256": state_digest(states["base"]),
                "roles": metrics,
            }
        )
    else:
        candidate_ref = report.get("candidate_generation")
        candidate_report, candidate_states, _candidate_stamp = _report_states(
            context, candidate_ref
        )
        if candidate_report["generation_index"] != generation:
            raise InterleavedHeadESError("center and candidate generation differ")
        _same(previous, candidate_report.get("previous_selection"), "center continuation lineage")
        fitness, evidence_proof = _verified_pair_evidence(
            context, report.get("pair_evidence"), candidate_ref, candidate_report, candidate_states
        )
        utilities = normalized_rank_utilities(fitness)
        delta = _center_delta(generation, candidate_report["calibration"]["sigma_l2"], utilities)
        base = _base_state(context, generation, previous)
        actor, metrics, calibration = _calibrate_center(context, base, delta)
        states = {"center": actor}
        expected = _common(context, generation, previous)
        expected.update(
            {
                "kind": CENTER_KIND,
                "candidate_generation": candidate_ref,
                "pair_evidence": report["pair_evidence"],
                "fitness": fitness,
                "utilities": utilities,
                "fitness_provenance": evidence_proof,
                "calibration": calibration,
                "roles": {
                    "center": {
                        **metrics,
                        "actor_origin_generation": generation,
                        "actor_role": "center",
                    }
                },
            }
        )
    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(states):
        raise InterleavedHeadESError("interleaved report artifacts are incomplete")
    expected["artifacts"] = artifacts
    _same(report, expected, "interleaved report exact reconstruction")
    for role, state in states.items():
        descriptor = artifacts[role]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"filename", "sha256", "size_bytes"}
            or descriptor.get("filename") != f"{role}.pt"
            or type(descriptor.get("size_bytes")) is not int
            or descriptor["size_bytes"] < 1
        ):
            raise InterleavedHeadESError("interleaved actor descriptor is invalid")
        raw, actor_stamp = _read_pinned(
            Path(report_stamp.path).parent / descriptor["filename"], descriptor["sha256"]
        )
        context.stamps.append(actor_stamp)
        if len(raw) != descriptor["size_bytes"]:
            raise InterleavedHeadESError("interleaved actor byte size differs")
        try:
            capsule = _torch_load(raw)
        except Exception as exc:
            raise InterleavedHeadESError("interleaved actor safe decoding failed") from exc
        _same(capsule, _capsule(report, role, state), "interleaved actor capsule")
    context.reports[path_key] = (report, states)
    return report, states, report_stamp


def _report_context(
    source_arguments: dict[str, Any], report_path: str | Path, expected_report_sha256: str
) -> tuple[_Context, dict[str, Any], dict[str, dict[str, Any]], ImmutableFileStamp]:
    raw, preliminary_stamp = _read_pinned(Path(report_path), expected_report_sha256)
    try:
        preliminary = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise InterleavedHeadESError("interleaved report decoding failed") from exc
    _finite_json(preliminary)
    if not isinstance(preliminary, dict):
        raise InterleavedHeadESError("interleaved report must be an object")
    contract_ref, origin_ref, receipt_ref = _refs(preliminary)
    context = _contract_context(source_arguments, contract_ref, origin_ref, receipt_ref)
    report_ref = _ref(preliminary_stamp.path, preliminary_stamp.sha256)
    report, states, report_stamp = _report_states(context, report_ref)
    _cache_report_root(context, report_ref, report, states, report_stamp)
    return context, report, states, report_stamp


def load_interleaved_origin(
    *,
    origin_actor_path: str | Path,
    expected_origin_actor_sha256: str,
    origin_receipt_path: str | Path,
    expected_origin_receipt_sha256: str,
    contract_path: str | Path,
    expected_contract_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenInterleavedOrigin]:
    """Admit the sealed actor-only historical origin without replaying old runtime code."""

    runtime = _runtime_proof()
    try:
        context = _contract_context(
            dict(source_arguments),
            _ref(contract_path, expected_contract_sha256),
            _ref(origin_actor_path, expected_origin_actor_sha256),
            _ref(origin_receipt_path, expected_origin_receipt_sha256),
        )
        context.unchanged()
        return context.origin_policy, FrozenInterleavedOrigin(
            parent=context.parent,
            origin=context.origin_stamp,
            receipt=context.receipt_stamp,
            parameter_digest=context.origin_policy.require_unchanged(),
            source_pins=copy.deepcopy(context.source_pins),
            panel_sha256=state_digest(context.panel),
            provenance_stamps=tuple(dict.fromkeys(context.stamps)),
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved origin admission")


def load_frozen_episodic_head_es_interleaved_policy(
    *,
    interleaved_actor_path: str | Path,
    expected_interleaved_actor_sha256: str,
    expected_interleaved_report_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenInterleavedPolicySource]:
    """Strictly reconstruct a frozen interleaved actor from its current report."""

    runtime = _runtime_proof()
    try:
        raw, pilot = _read_pinned(Path(interleaved_actor_path), expected_interleaved_actor_sha256)
        try:
            capsule = _torch_load(raw)
        except Exception as exc:
            raise InterleavedHeadESError("interleaved selected actor safe decoding failed") from exc
        if not isinstance(capsule, dict) or capsule.get("kind") != CAPSULE_KIND:
            raise InterleavedHeadESError("interleaved selected actor kind is invalid")
        role = capsule.get("role")
        if type(role) is not str or Path(pilot.path).name != f"{role}.pt":
            raise InterleavedHeadESError("interleaved selected role or filename is invalid")
        context, report, states, report_stamp = _report_context(
            dict(source_arguments),
            Path(pilot.path).parent / "report.json",
            expected_interleaved_report_sha256,
        )
        if role not in states or report["artifacts"][role]["sha256"] != pilot.sha256:
            raise InterleavedHeadESError("interleaved selected actor is absent from its report")
        _same(
            capsule,
            _capsule(report, role, states[role]),
            "interleaved selected actor reconstruction",
        )
        policy = _policy(
            context.arguments["config"], states[role], context.parent.checkpoint.sha256
        )
        metrics = report["roles"][role]
        result = FrozenInterleavedPolicySource(
            parent=context.parent,
            pilot=pilot,
            report=report_stamp,
            origin=context.origin_stamp,
            origin_receipt=context.receipt_stamp,
            parameter_digest=policy.require_unchanged(),
            role=role,
            generation_index=report["generation_index"],
            actor_origin_generation=metrics["actor_origin_generation"],
            provenance_stamps=tuple(dict.fromkeys(context.stamps)),
            source_pins=copy.deepcopy(context.source_pins),
            ledger=copy.deepcopy(LEDGER),
        )
        context.unchanged()
        return policy, result
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES public loading")


def verify_frozen_episodic_head_es_interleaved_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenInterleavedPolicySource,
    interleaved_actor_path: str | Path,
    expected_interleaved_actor_sha256: str,
    expected_interleaved_report_sha256: str,
    **source_arguments: Any,
) -> FrozenInterleavedPolicySource:
    runtime = _runtime_proof()
    try:
        if policy.require_unchanged() != before.parameter_digest:
            raise InterleavedHeadESError("active interleaved policy changed")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_episodic_head_es_interleaved_policy(
            interleaved_actor_path=interleaved_actor_path,
            expected_interleaved_actor_sha256=expected_interleaved_actor_sha256,
            expected_interleaved_report_sha256=expected_interleaved_report_sha256,
            **source_arguments,
        )
        reloaded.require_unchanged()
        if after != before:
            raise InterleavedHeadESError("interleaved actor provenance changed during evaluation")
        return after
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES postverification")


def _phase_specs(stage: str, generation: int) -> tuple[LapSpec, ...]:
    if stage == "screening" and generation == 1:
        return initial_schedule()
    if stage == "learning":
        return tuple(row for row in generation_schedule(generation) if row.phase == "pair")
    if stage == "challenge":
        return tuple(row for row in generation_schedule(generation) if row.phase == "center_check")
    if stage == "final_confirmation" and generation == MAX_GENERATIONS + 1:
        return confirmation_schedule()
    raise InterleavedHeadESError("interleaved evaluation stage/generation is invalid")


def _policy_reference(
    context: _Context,
    phase_report: dict[str, Any],
    phase_stamp: ImmutableFileStamp,
    phase_states: dict[str, dict[str, Any]],
    spec: LapSpec,
) -> tuple[dict[str, Any], dict[str, Any]]:
    report, states, stamp = phase_report, phase_states, phase_stamp
    role = spec.role
    if phase_report["kind"] == CENTER_KIND and role == "source":
        report, states, stamp = _report_states(context, phase_report["candidate_generation"])
    if role == "winner":
        raise InterleavedHeadESError("confirmation contexts require a separate final decision")
    if role not in states:
        raise InterleavedHeadESError("scheduled policy role is absent from its report")
    return _artifact_ref(stamp, report, role), report["roles"][role]


def _context_value(
    context: _Context,
    phase_report: dict[str, Any],
    phase_stamp: ImmutableFileStamp,
    phase_states: dict[str, dict[str, Any]],
    stage: str,
    spec: LapSpec,
) -> dict[str, Any]:
    policy_ref, metrics = _policy_reference(context, phase_report, phase_stamp, phase_states, spec)
    return {
        "schema_version": 1,
        "kind": CONTEXT_KIND,
        "case": INTERLEAVED_ES_CASE,
        "contract": _ref(context.contract_stamp.path, context.contract_stamp.sha256),
        "origin": {
            "actor": _ref(context.origin_stamp.path, context.origin_stamp.sha256),
            "receipt": _ref(context.receipt_stamp.path, context.receipt_stamp.sha256),
            "actor_sha256": context.origin_capsule["actor_sha256"],
        },
        "phase_report": _ref(phase_stamp.path, phase_stamp.sha256),
        "stage": stage,
        "generation_index": spec.generation,
        "block_index": spec.block_index,
        "slot_index": spec.slot_index,
        "lap_id": spec.lap_id,
        "evaluation_role": spec.role,
        "actor_origin_generation": metrics["actor_origin_generation"],
        "actor_role": metrics["actor_role"],
        "policy": policy_ref,
        "diagnostic_only": True,
        "training_data": stage == "learning",
        "resume_eligible": False,
        "promotable": False,
    }


def create_interleaved_evaluation_contexts(
    *,
    output_root: str | Path,
    stage: str,
    report_path: str | Path,
    expected_report_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Seal every one-lap context for a phase before its first game attempt."""

    runtime = _runtime_proof()
    try:
        context, report, states, stamp = _report_context(
            dict(source_arguments), report_path, expected_report_sha256
        )
        generation = report["generation_index"]
        if stage == "screening" and report["kind"] != GENERATION_KIND:
            raise InterleavedHeadESError("initial screening needs a generation report")
        if stage == "learning" and report["kind"] != GENERATION_KIND:
            raise InterleavedHeadESError("candidate learning needs a generation report")
        if stage == "challenge" and report["kind"] != CENTER_KIND:
            raise InterleavedHeadESError("center challenge needs a center report")
        specs = _phase_specs(stage, generation)
        values = {
            spec.lap_id: _context_value(context, report, stamp, states, stage, spec)
            for spec in specs
        }
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("interleaved context directory must be new or empty")
        context.unchanged()
        root.mkdir(parents=True, exist_ok=True)
        references = {}
        for lap_id, value in values.items():
            raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
            target = root / f"{lap_id}.json"
            _write_exclusive(target, raw)
            references[lap_id] = {"path": str(target), "sha256": hashlib.sha256(raw).hexdigest()}
        context.unchanged()
        return {
            "case": INTERLEAVED_ES_CASE,
            "stage": stage,
            "generation_index": generation,
            "phase_report": _ref(stamp.path, stamp.sha256),
            "sequence": [spec.lap_id for spec in specs],
            "contexts": references,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES context publication")


def _verified_context_value(
    context: _Context,
    phase_report: dict[str, Any],
    phase_stamp: ImmutableFileStamp,
    phase_states: dict[str, dict[str, Any]],
    reference: Any,
) -> tuple[dict[str, Any], ImmutableFileStamp]:
    value, stamp = _json(context, reference)
    stage = value.get("stage")
    generation = value.get("generation_index")
    if type(stage) is not str or type(generation) is not int:
        raise InterleavedHeadESError("context stage or generation type is invalid")
    specs = _phase_specs(stage, generation)
    matches = [
        spec
        for spec in specs
        if spec.block_index == value.get("block_index")
        and spec.slot_index == value.get("slot_index")
    ]
    if len(matches) != 1:
        raise InterleavedHeadESError("context block/slot is not in the fixed schedule")
    expected = _context_value(context, phase_report, phase_stamp, phase_states, stage, matches[0])
    _same(value, expected, "canonical interleaved evaluation context")
    return value, stamp


def verify_interleaved_evaluation_context(
    *,
    before: FrozenInterleavedPolicySource,
    context_path: str | Path,
    expected_context_sha256: str,
    interleaved_actor_path: str | Path,
    expected_interleaved_actor_sha256: str,
    expected_interleaved_report_sha256: str,
    **source_arguments: Any,
) -> InterleavedEvaluationContext:
    """Bind one admitted actor to exactly one prospectively sealed lap slot."""

    runtime = _runtime_proof()
    try:
        policy, admitted = load_frozen_episodic_head_es_interleaved_policy(
            interleaved_actor_path=interleaved_actor_path,
            expected_interleaved_actor_sha256=expected_interleaved_actor_sha256,
            expected_interleaved_report_sha256=expected_interleaved_report_sha256,
            **source_arguments,
        )
        policy.require_unchanged()
        if admitted != before:
            raise InterleavedHeadESError("context actor admission differs")
        preview, _preview_stamp = _json(None, _ref(context_path, expected_context_sha256))
        phase_ref = preview.get("phase_report")
        if not isinstance(phase_ref, dict) or set(phase_ref) != {"path", "sha256"}:
            raise InterleavedHeadESError("context phase report reference is invalid")
        context, report, states, report_stamp = _report_context(
            dict(source_arguments), phase_ref["path"], phase_ref["sha256"]
        )
        value, stamp = _verified_context_value(
            context,
            report,
            report_stamp,
            states,
            _ref(context_path, expected_context_sha256),
        )
        policy_ref = value["policy"]
        if (
            policy_ref["actor"] != _ref(before.pilot.path, before.pilot.sha256)
            or policy_ref["report"] != _ref(before.report.path, before.report.sha256)
            or policy_ref["role"] != before.role
            or policy_ref["actor_sha256"] != before.parameter_digest
            or value["actor_origin_generation"] != before.actor_origin_generation
            or value["actor_role"] != before.role
        ):
            raise InterleavedHeadESError("context selects another admitted policy")
        context.unchanged()
        return InterleavedEvaluationContext(
            stamp=stamp,
            stage=value["stage"],
            generation_index=value["generation_index"],
            block_index=value["block_index"],
            slot_index=value["slot_index"],
            evaluation_role=value["evaluation_role"],
            actor_origin_generation=value["actor_origin_generation"],
            actor_role=value["actor_role"],
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES context verification")


def _frozen_source(
    context: _Context,
    report: dict[str, Any],
    report_stamp: ImmutableFileStamp,
    role: str,
    provenance: tuple[ImmutableFileStamp, ...],
) -> FrozenInterleavedPolicySource:
    descriptor = report["artifacts"][role]
    pilot = immutable_file_stamp(Path(report_stamp.path).parent / descriptor["filename"])
    metrics = report["roles"][role]
    if pilot.sha256 != descriptor["sha256"]:
        raise InterleavedHeadESError("frozen role artifact changed")
    return FrozenInterleavedPolicySource(
        parent=context.parent,
        pilot=pilot,
        report=report_stamp,
        origin=context.origin_stamp,
        origin_receipt=context.receipt_stamp,
        parameter_digest=metrics["actor_sha256"],
        role=role,
        generation_index=report["generation_index"],
        actor_origin_generation=metrics["actor_origin_generation"],
        provenance_stamps=provenance,
        source_pins=copy.deepcopy(context.source_pins),
        ledger=copy.deepcopy(LEDGER),
    )


def _canonical_frozen_sources(
    context: _Context,
    report_ref: dict[str, str],
    expected_report: dict[str, Any],
    roles: tuple[str, ...],
) -> dict[str, FrozenInterleavedPolicySource]:
    """Build descriptors from a fresh report-rooted load, never an outer traversal."""

    normalized, key = _report_root_reference(report_ref)
    cache = context.operation_cache
    if key in cache.visiting_report_roots:
        raise InterleavedHeadESError("cyclic canonical report-root reconstruction")
    cache.visiting_report_roots.add(key)
    try:
        fresh = _fork_report_root_context(context)
        report, states, stamp = _report_states(fresh, normalized)
        _same(report, expected_report, "canonical policy-source report")
        if any(role not in report["roles"] for role in roles):
            raise InterleavedHeadESError("canonical policy-source role is absent")
        fresh.unchanged()
        _cache_report_root(fresh, normalized, report, states, stamp)
        provenance = tuple(dict.fromkeys(fresh.stamps))
        return {role: _frozen_source(fresh, report, stamp, role, provenance) for role in roles}
    finally:
        cache.visiting_report_roots.remove(key)


def _evidence_header(
    context: _Context,
    value: dict[str, Any],
    *,
    kind: str,
    generation: int,
    report_ref: dict[str, str],
    specs: tuple[LapSpec, ...],
) -> tuple[str, int, str]:
    required = {
        "schema_version",
        "kind",
        "case",
        "generation_index",
        "contract",
        "origin",
        "source_pins",
        "phase_report",
        "comparison_identity_sha256",
        "map_fingerprint",
        "runtime_source_inventory_sha256",
        "contexts",
        "blocks",
        "outcomes",
        "resume_eligible",
        "promotable",
    }
    if (
        set(value) != required
        or value.get("schema_version") != 1
        or value.get("kind") != kind
        or value.get("case") != INTERLEAVED_ES_CASE
        or value.get("generation_index") != generation
        or value.get("resume_eligible") is not False
        or value.get("promotable") is not False
    ):
        raise InterleavedHeadESError("interleaved evidence header is invalid")
    _same(
        value.get("contract"),
        _ref(context.contract_stamp.path, context.contract_stamp.sha256),
        "evidence contract",
    )
    _same(
        value.get("origin"),
        {
            "actor": _ref(context.origin_stamp.path, context.origin_stamp.sha256),
            "receipt": _ref(context.receipt_stamp.path, context.receipt_stamp.sha256),
            "actor_sha256": context.origin_capsule["actor_sha256"],
        },
        "evidence origin",
    )
    _same(value.get("source_pins"), context.source_pins, "evidence source pins")
    _same(value.get("phase_report"), report_ref, "evidence phase report")
    expected_ids = [spec.lap_id for spec in specs]
    for field_name in ("contexts", "blocks"):
        field_value = value.get(field_name)
        if not isinstance(field_value, dict) or list(field_value) != expected_ids:
            raise InterleavedHeadESError(f"evidence {field_name} order/membership differs")
    outcomes = value.get("outcomes")
    if (
        not isinstance(outcomes, list)
        or [row.get("lap_id") if isinstance(row, dict) else None for row in outcomes]
        != expected_ids
    ):
        raise InterleavedHeadESError("evidence outcomes order/membership differs")
    identity = _sha256(value.get("comparison_identity_sha256"), "comparison identity")
    inventory = _sha256(value.get("runtime_source_inventory_sha256"), "runtime inventory")
    map_fingerprint = _integer(value.get("map_fingerprint"), "map fingerprint", 1)
    return identity, map_fingerprint, inventory


def _verified_pair_evidence(
    context: _Context,
    reference: Any,
    report_ref: Any,
    report: dict[str, Any],
    states: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    del states
    evidence, _evidence_stamp = _json(context, reference)
    generation = report["generation_index"]
    specs = tuple(row for row in generation_schedule(generation) if row.phase == "pair")
    report_ref = _ref(report_ref["path"], report_ref["sha256"])
    identity, map_fingerprint, inventory = _evidence_header(
        context,
        evidence,
        kind=PAIR_EVIDENCE_KIND,
        generation=generation,
        report_ref=report_ref,
        specs=specs,
    )
    # Evaluation admission loaded this generation report as its root.  Rebuild
    # the exact same descriptors in a fresh root-scoped context so a later
    # center/selection traversal cannot contaminate provenance with outer files.
    sources = _canonical_frozen_sources(
        context,
        report_ref,
        report,
        ("source", *CANDIDATE_ROLES),
    )
    blocks: dict[str, dict[str, Any]] = {}
    outcomes: list[dict[str, Any]] = []
    evidence_context = EvidenceContext(
        stamps=context.stamps, protected_stamps=context.protected_stamps
    )
    for spec, outcome in zip(specs, evidence["outcomes"], strict=True):
        context_value, authorization = _verified_context_value(
            context,
            report,
            immutable_file_stamp(report_ref["path"]),
            {role: {} for role in report["roles"]},
            evidence["contexts"][spec.lap_id],
        )
        # _verified_context_value needs actual states only to form the policy ref.
        # Reconstruct once from the authenticated report cache for that purpose.
        _same(context_value["policy"]["role"], spec.role, "pair context policy role")
        source = sources[spec.role]
        expected = BlockExpectation(
            profile=PROFILE,
            policy_source=_json_payload(asdict(source), "pair policy source"),
            actor_sha256=source.parameter_digest,
            stage="learning",
            evaluation_generation=generation,
            evaluation_role=spec.role,
            actor_origin_generation=source.actor_origin_generation,
            actor_role=source.role,
            count=1,
            comparison_identity_sha256=identity,
            map_fingerprint=map_fingerprint,
            runtime_source_inventory_sha256=inventory,
            authorization=authorization,
            nonfinish_penalty_ms=NONFINISH_PENALTY_MS,
        )
        block = read_verified_block(evidence_context, evidence["blocks"][spec.lap_id], expected)
        blocks[spec.lap_id] = block
        reason, finish, score = _score_row(
            {key: outcome[key] for key in ("reason", "finish_time_ms", "score_ms")}, spec.lap_id
        )
        if block["scores_ms"] != [score] or block["finish_times_ms"] != (
            [] if finish is None else [finish]
        ):
            raise InterleavedHeadESError("declared outcome differs from verified own episode")
        if block["valid_nonfinishes"] != (0 if reason == "finish" else 1):
            raise InterleavedHeadESError("declared termination differs from verified own episode")
        outcomes.append(copy.deepcopy(outcome))
    ordered_blocks(blocks, tuple(spec.lap_id for spec in specs))
    fitness = interleaved_candidate_fitness(generation, outcomes)
    context.unchanged()
    return fitness, {
        "pair_evidence": reference,
        "comparison_identity_sha256": identity,
        "map_fingerprint": map_fingerprint,
        "runtime_source_inventory_sha256": inventory,
        "all_48_actual_attempts_retained": True,
        "attempt_sha256": [
            digest for spec in specs for digest in blocks[spec.lap_id]["attempt_sha256"]
        ],
    }


def _verified_center_evidence(
    context: _Context,
    reference: Any,
    center_ref: dict[str, str],
    report: dict[str, Any],
    states: dict[str, dict[str, Any]],
) -> tuple[list[int], list[int], int, dict[str, Any]]:
    evidence, _evidence_stamp = _json(context, reference)
    generation = report["generation_index"]
    specs = tuple(row for row in generation_schedule(generation) if row.phase == "center_check")
    identity, map_fingerprint, inventory = _evidence_header(
        context,
        evidence,
        kind=CENTER_EVIDENCE_KIND,
        generation=generation,
        report_ref=center_ref,
        specs=specs,
    )
    candidate_ref = report["candidate_generation"]
    candidate_report, _candidate_states, _candidate_stamp = _report_states(context, candidate_ref)
    sources = {
        **_canonical_frozen_sources(
            context,
            _ref(candidate_ref["path"], candidate_ref["sha256"]),
            candidate_report,
            ("source",),
        ),
        **_canonical_frozen_sources(
            context,
            center_ref,
            report,
            ("center",),
        ),
    }
    evidence_context = EvidenceContext(
        stamps=context.stamps, protected_stamps=context.protected_stamps
    )
    blocks: dict[str, dict[str, Any]] = {}
    source_scores: list[int] = []
    center_scores: list[int] = []
    center_nonfinishes = 0
    for spec, outcome in zip(specs, evidence["outcomes"], strict=True):
        _context_value, authorization = _verified_context_value(
            context,
            report,
            immutable_file_stamp(center_ref["path"]),
            states,
            evidence["contexts"][spec.lap_id],
        )
        source = sources[spec.role]
        block = read_verified_block(
            evidence_context,
            evidence["blocks"][spec.lap_id],
            BlockExpectation(
                profile=PROFILE,
                policy_source=_json_payload(asdict(source), "center policy source"),
                actor_sha256=source.parameter_digest,
                stage="challenge",
                evaluation_generation=generation,
                evaluation_role=spec.role,
                actor_origin_generation=source.actor_origin_generation,
                actor_role=source.role,
                count=1,
                comparison_identity_sha256=identity,
                map_fingerprint=map_fingerprint,
                runtime_source_inventory_sha256=inventory,
                authorization=authorization,
                nonfinish_penalty_ms=NONFINISH_PENALTY_MS,
            ),
        )
        blocks[spec.lap_id] = block
        reason, finish, score = _score_row(
            {key: outcome[key] for key in ("reason", "finish_time_ms", "score_ms")},
            spec.lap_id,
        )
        if block["scores_ms"] != [score] or block["finish_times_ms"] != (
            [] if finish is None else [finish]
        ):
            raise InterleavedHeadESError("declared center outcome differs from verified episode")
        if block["valid_nonfinishes"] != (0 if reason == "finish" else 1):
            raise InterleavedHeadESError(
                "declared center termination differs from verified episode"
            )
        if spec.role == "source":
            if reason != "finish":
                raise InterleavedHeadESError("center-check source anchors must finish")
            source_scores.append(score)
        else:
            center_scores.append(score)
            center_nonfinishes += int(reason != "finish")
    ordered_blocks(blocks, tuple(spec.lap_id for spec in specs))
    if len(source_scores) != 4 or len(center_scores) != 4:
        raise InterleavedHeadESError("center evidence does not contain four source and center laps")
    context.unchanged()
    return (
        source_scores,
        center_scores,
        center_nonfinishes,
        {
            "center_evidence": copy.deepcopy(reference),
            "comparison_identity_sha256": identity,
            "map_fingerprint": map_fingerprint,
            "runtime_source_inventory_sha256": inventory,
            "all_8_actual_attempts_retained": True,
            "attempt_sha256": [
                digest for spec in specs for digest in blocks[spec.lap_id]["attempt_sha256"]
            ],
        },
    )


def update_episodic_head_es_interleaved_center(
    *,
    generation_report_path: str | Path,
    expected_generation_report_sha256: str,
    pair_evidence_path: str | Path,
    expected_pair_evidence_sha256: str,
    output_root: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Apply one rank update only after all 48 exact interleaved pair laps verify."""

    runtime = _runtime_proof()
    try:
        context, report, states, report_stamp = _report_context(
            dict(source_arguments), generation_report_path, expected_generation_report_sha256
        )
        if report["kind"] != GENERATION_KIND:
            raise InterleavedHeadESError("center update needs a candidate generation report")
        report_ref = _ref(report_stamp.path, report_stamp.sha256)
        evidence_ref = _ref(pair_evidence_path, expected_pair_evidence_sha256)
        fitness, provenance = _verified_pair_evidence(
            context, evidence_ref, report_ref, report, states
        )
        utilities = normalized_rank_utilities(fitness)
        delta = _center_delta(
            report["generation_index"], report["calibration"]["sigma_l2"], utilities
        )
        base = _base_state(context, report["generation_index"], report["previous_selection"])
        actor, metrics, calibration = _calibrate_center(context, base, delta)
        center = _common(context, report["generation_index"], report["previous_selection"])
        center.update(
            {
                "kind": CENTER_KIND,
                "candidate_generation": report_ref,
                "pair_evidence": evidence_ref,
                "fitness": fitness,
                "utilities": utilities,
                "fitness_provenance": provenance,
                "calibration": calibration,
                "roles": {
                    "center": {
                        **metrics,
                        "actor_origin_generation": report["generation_index"],
                        "actor_role": "center",
                    }
                },
            }
        )
        return _publish(context, output_root, center, {"center": actor})
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES center update")


def _selection_value(
    context: _Context, center_ref: dict[str, str], evidence_ref: dict[str, str]
) -> dict[str, Any]:
    report, states, report_stamp = _report_states(context, center_ref)
    if report["kind"] != CENTER_KIND:
        raise InterleavedHeadESError("selection requires a reconstructed center report")
    generation = report["generation_index"]
    previous_ref = report["previous_selection"]
    if previous_ref is None:
        if generation != 1:
            raise InterleavedHeadESError("only generation1 may omit a previous selection")
        previous_selection = None
        previous_working = _origin_actor_ref(context)
        previous_stable = _origin_actor_ref(context)
        previous_regressions = 0
    else:
        previous_selection = _selection(context, previous_ref)
        if previous_selection["generation_index"] != generation - 1:
            raise InterleavedHeadESError("selection lineage skips a generation")
        if (
            previous_selection["stop"] is not False
            or previous_selection["continuation_allowed"] is not True
            or previous_selection["bounded_next_generation_authorized"] is not True
        ):
            raise InterleavedHeadESError("stopped selection cannot produce a later center")
        previous_working = previous_selection["working_selected_actor"]
        previous_stable = previous_selection["stable_actor"]
        previous_regressions = previous_selection["guard"]["consecutive_material_regressions"]
    normalized_center_ref = _ref(report_stamp.path, report_stamp.sha256)
    source_scores, center_scores, center_nonfinishes, provenance = _verified_center_evidence(
        context,
        evidence_ref,
        normalized_center_ref,
        report,
        states,
    )
    guard = center_guard_decision(
        previous_consecutive_material_regressions=previous_regressions,
        source_scores_ms=source_scores,
        center_scores_ms=center_scores,
        center_valid_nonfinishes=center_nonfinishes,
    )
    evaluated = _artifact_ref(report_stamp, report, "center")
    transition = center_selection_transition(
        guard=guard,
        previous_working_actor=previous_working,
        previous_stable_actor=previous_stable,
        evaluated_actor=evaluated,
    )
    return {
        "schema_version": 1,
        "kind": SELECTION_KIND,
        "case": INTERLEAVED_ES_CASE,
        "generation_index": generation,
        "contract": _ref(context.contract_stamp.path, context.contract_stamp.sha256),
        "origin": {
            "actor": _ref(context.origin_stamp.path, context.origin_stamp.sha256),
            "receipt": _ref(context.receipt_stamp.path, context.receipt_stamp.sha256),
            "actor_sha256": context.origin_capsule["actor_sha256"],
        },
        "source_pins": copy.deepcopy(context.source_pins),
        "center_report": normalized_center_ref,
        "center_evidence": copy.deepcopy(evidence_ref),
        "previous_selection": copy.deepcopy(previous_ref),
        "previous_working_actor": copy.deepcopy(previous_working),
        "previous_stable_actor": copy.deepcopy(previous_stable),
        "evaluated_center": evaluated,
        "center_evidence_provenance": provenance,
        "guard": guard,
        **transition,
        "bounded_next_generation_authorized": bool(
            transition["continuation_allowed"] and generation < MAX_GENERATIONS
        ),
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "production_role_mutation_authorized": False,
        "unbounded_continuation_authorized": False,
    }


def _selection(context: _Context, reference: Any) -> dict[str, Any]:
    value, stamp = _json(context, reference)
    key = str(stamp.path)
    if key in context.selections:
        return context.selections[key]
    if key in context.visiting_selections:
        raise InterleavedHeadESError("cyclic interleaved center-selection lineage")
    context.visiting_selections.add(key)
    try:
        if (
            value.get("schema_version") != 1
            or value.get("kind") != SELECTION_KIND
            or value.get("case") != INTERLEAVED_ES_CASE
        ):
            raise InterleavedHeadESError("interleaved selection header is invalid")
        center_ref = value.get("center_report")
        evidence_ref = value.get("center_evidence")
        if (
            not isinstance(center_ref, dict)
            or set(center_ref) != {"path", "sha256"}
            or not isinstance(evidence_ref, dict)
            or set(evidence_ref) != {"path", "sha256"}
        ):
            raise InterleavedHeadESError("selection center/evidence references are invalid")
        expected = _selection_value(context, center_ref, evidence_ref)
        _same(value, expected, "interleaved center decision and stable lineage")
        context.selections[key] = value
        return value
    finally:
        context.visiting_selections.remove(key)


def select_episodic_head_es_interleaved_center(
    *,
    center_actor_path: str | Path,
    expected_center_actor_sha256: str,
    expected_center_report_sha256: str,
    center_evidence_path: str | Path,
    expected_center_evidence_sha256: str,
    output_path: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Publish one reconstructed bounded-continuation decision; never promote a role."""

    runtime = _runtime_proof()
    try:
        actor_raw, actor_stamp = _read_pinned(Path(center_actor_path), expected_center_actor_sha256)
        del actor_raw
        if Path(actor_stamp.path).name != "center.pt":
            raise InterleavedHeadESError("selection requires the evaluated center actor")
        context, report, _states, report_stamp = _report_context(
            dict(source_arguments),
            Path(actor_stamp.path).parent / "report.json",
            expected_center_report_sha256,
        )
        if (
            report["kind"] != CENTER_KIND
            or report["artifacts"]["center"]["sha256"] != actor_stamp.sha256
        ):
            raise InterleavedHeadESError("selection actor/report binding differs")
        context.stamps.append(actor_stamp)
        center_ref = _ref(report_stamp.path, report_stamp.sha256)
        evidence_ref = _ref(center_evidence_path, expected_center_evidence_sha256)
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
            "generation_index": report["generation_index"],
            "decision": value,
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES center selection")


def create_episodic_head_es_interleaved_generation(
    *,
    output_root: str | Path,
    generation_index: int,
    contract_path: str | Path,
    expected_contract_sha256: str,
    origin_actor_path: str | Path,
    expected_origin_actor_sha256: str,
    origin_receipt_path: str | Path,
    expected_origin_receipt_sha256: str,
    previous_selection_path: str | Path | None = None,
    expected_previous_selection_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Publish source/origin/base and eight candidates for one bounded generation."""

    runtime = _runtime_proof()
    try:
        generation = _generation(generation_index)
        if (previous_selection_path is None) != (expected_previous_selection_sha256 is None):
            raise InterleavedHeadESError("previous selection path/hash must be paired")
        previous = (
            None
            if previous_selection_path is None
            else _ref(previous_selection_path, str(expected_previous_selection_sha256))
        )
        context = _contract_context(
            dict(source_arguments),
            _ref(contract_path, expected_contract_sha256),
            _ref(origin_actor_path, expected_origin_actor_sha256),
            _ref(origin_receipt_path, expected_origin_receipt_sha256),
        )
        states, metrics, calibration = _generation_states(context, generation, previous)
        report = _common(context, generation, previous)
        report.update(
            {
                "kind": GENERATION_KIND,
                "calibration": calibration,
                "base_actor_sha256": state_digest(states["base"]),
                "roles": metrics,
            }
        )
        return _publish(context, output_root, report, states)
    finally:
        _require_runtime_proof_unchanged(runtime, "interleaved ES generation")


def interleaved_candidate_fitness(
    generation_index: int, outcomes: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Compute all eight four-lap normalized scores from the exact 48 pair rows."""

    generation = _generation(generation_index)
    pair_specs = tuple(row for row in generation_schedule(generation) if row.phase == "pair")
    if not isinstance(outcomes, list) or any(
        not isinstance(row, dict) or set(row) != {"lap_id", "reason", "finish_time_ms", "score_ms"}
        for row in outcomes
    ):
        raise InterleavedHeadESError("fitness outcome row schema is invalid")
    by_id = {
        row["lap_id"]: {key: value for key, value in row.items() if key != "lap_id"}
        for row in outcomes
    }
    scheduled_ids = [row.lap_id for row in pair_specs]
    if len(by_id) != len(outcomes) or list(by_id) != scheduled_ids:
        raise InterleavedHeadESError("fitness needs exactly the 48 declared pair outcomes")
    parsed = {row.lap_id: _score_row(by_id[row.lap_id], row.lap_id) for row in pair_specs}
    result: dict[str, dict[str, Any]] = {}
    for pair in range(1, 5):
        by_role: dict[str, list[tuple[str, int | None, int]]] = {
            sign: [] for sign in ("minus", "plus")
        }
        normalized: dict[str, list[float]] = {sign: [] for sign in ("minus", "plus")}
        sources: list[float] = []
        pair_blocks = sorted({row.block_index for row in pair_specs if row.pair_index == pair})
        if len(pair_blocks) != 2:
            raise InterleavedHeadESError("pair schedule does not contain exactly two blocks")
        for block_index in pair_blocks:
            block = [row for row in pair_specs if row.block_index == block_index]
            source_scores = [parsed[row.lap_id][2] for row in block if row.role == "source"]
            source_rows = [parsed[row.lap_id] for row in block if row.role == "source"]
            if len(source_scores) != 2 or any(row[0] != "finish" for row in source_rows):
                raise InterleavedHeadESError("pair block source anchors are incomplete")
            anchor = float(statistics.mean(source_scores))
            sources.extend(source_scores)
            for sign in ("minus", "plus"):
                role = f"pair{pair:02d}_{sign}"
                rows = [parsed[row.lap_id] for row in block if row.role == role]
                if len(rows) != 2:
                    raise InterleavedHeadESError("pair block signed outcomes are incomplete")
                by_role[sign].extend(rows)
                normalized[sign].append(float(statistics.mean(row[2] for row in rows)) - anchor)
        for sign in ("minus", "plus"):
            role = f"pair{pair:02d}_{sign}"
            rows = by_role[sign]
            finish_times = [row[1] for row in rows if row[0] == "finish"]
            result[role] = {
                "attempt_count": 4,
                "valid_nonfinishes": 4 - len(finish_times),
                "finish_times_ms": finish_times,
                "mean_score_ms": float(statistics.mean(row[2] for row in rows)),
                "normalized_mean_delta_ms": float(statistics.mean(normalized[sign])),
                "block_normalized_mean_delta_ms": normalized[sign],
                "source_anchor_scores_ms": list(sources),
            }
    if set(result) != set(CANDIDATE_ROLES):
        raise InterleavedHeadESError("fitness omitted a signed candidate")
    return result


def normalized_rank_utilities(fitness: dict[str, Any]) -> dict[str, float]:
    """Rank eight roles finish-first, then by paired local-control time delta."""

    if not isinstance(fitness, dict) or set(fitness) != set(CANDIDATE_ROLES):
        raise InterleavedHeadESError("rank update requires all eight signed candidates")
    values: dict[str, tuple[int, float]] = {}
    for role, row in fitness.items():
        if not isinstance(row, dict):
            raise InterleavedHeadESError("candidate fitness must be an object")
        failures = row.get("valid_nonfinishes")
        delta = row.get("normalized_mean_delta_ms")
        if type(failures) is not int or not 0 <= failures <= 4:
            raise InterleavedHeadESError("candidate normalized fitness is invalid")
        if type(delta) not in (int, float) or isinstance(delta, bool):
            raise InterleavedHeadESError("candidate normalized fitness is invalid")
        failure_count = int(row["valid_nonfinishes"])
        delta_value = float(row["normalized_mean_delta_ms"])
        if not math.isfinite(delta_value):
            raise InterleavedHeadESError("candidate normalized fitness is invalid")
        values[role] = (failure_count, delta_value)
    return {
        role: 0.5
        - (
            sum(other < value for other in values.values())
            + (sum(other == value for other in values.values()) - 1) / 2
        )
        / 7
        for role, value in values.items()
    }


def center_guard_decision(
    *,
    previous_consecutive_material_regressions: int,
    source_scores_ms: list[int],
    center_scores_ms: list[int],
    center_valid_nonfinishes: int,
) -> dict[str, Any]:
    """Apply the predeclared rollback rule; source variance is descriptive only."""

    previous = _integer(
        previous_consecutive_material_regressions,
        "previous consecutive material regressions",
        0,
        1,
    )
    if (
        not isinstance(source_scores_ms, list)
        or len(source_scores_ms) != 4
        or any(
            type(value) is not int or value <= 0 or value >= NONFINISH_PENALTY_MS
            for value in source_scores_ms
        )
        or not isinstance(center_scores_ms, list)
        or len(center_scores_ms) != 4
        or any(
            type(value) is not int or value <= 0 or value > NONFINISH_PENALTY_MS
            for value in center_scores_ms
        )
        or type(center_valid_nonfinishes) is not int
        or not 0 <= center_valid_nonfinishes <= 4
        or sum(value == NONFINISH_PENALTY_MS for value in center_scores_ms)
        != center_valid_nonfinishes
    ):
        raise InterleavedHeadESError("center guard scores or nonfinish count are invalid")
    source_mean = float(statistics.mean(source_scores_ms))
    source_median = float(statistics.median(source_scores_ms))
    center_mean = float(statistics.mean(center_scores_ms))
    center_median = float(statistics.median(center_scores_ms))
    material = (
        not center_valid_nonfinishes
        and center_mean > source_mean + 500.0
        and center_median > source_median + 500.0
    )
    consecutive = previous + 1 if material else 0
    immediate_failure = center_valid_nonfinishes > 0
    stop = immediate_failure or consecutive >= 2
    return {
        "source_mean_score_ms": source_mean,
        "source_median_score_ms": source_median,
        "source_range_ms": max(source_scores_ms) - min(source_scores_ms),
        "center_mean_score_ms": center_mean,
        "center_median_score_ms": center_median,
        "center_valid_nonfinishes": center_valid_nonfinishes,
        "mean_regression_ms": center_mean - source_mean,
        "median_regression_ms": center_median - source_median,
        "material_mean_and_median_regression": material,
        "consecutive_material_regressions": consecutive,
        "rollback": stop,
        "stop": stop,
        "stop_reason": (
            "center_nonfinish"
            if immediate_failure
            else "two_successive_material_center_regressions"
            if stop
            else None
        ),
        "source_variance_alone_aborts": False,
        "continuation_allowed": not stop,
    }


def center_selection_transition(
    *,
    guard: dict[str, Any],
    previous_working_actor: dict[str, Any],
    previous_stable_actor: dict[str, Any],
    evaluated_actor: dict[str, Any],
) -> dict[str, Any]:
    """Choose working/stable centers without overwriting the last good rollback target."""

    if not isinstance(guard, dict) or any(
        type(guard.get(key)) is not bool
        for key in (
            "material_mean_and_median_regression",
            "rollback",
            "stop",
            "continuation_allowed",
        )
    ):
        raise InterleavedHeadESError("center guard decision is incomplete")
    if guard["rollback"] != guard["stop"] or guard["continuation_allowed"] == guard["stop"]:
        raise InterleavedHeadESError("center guard authority flags contradict")
    for label, value in (
        ("previous working actor", previous_working_actor),
        ("previous stable actor", previous_stable_actor),
        ("evaluated actor", evaluated_actor),
    ):
        if not isinstance(value, dict):
            raise InterleavedHeadESError(f"{label} reference is invalid")
    if guard["stop"]:
        working = previous_stable_actor
        stable = previous_stable_actor
    elif guard["material_mean_and_median_regression"]:
        working = evaluated_actor
        stable = previous_stable_actor
    else:
        working = evaluated_actor
        stable = evaluated_actor
    return {
        "working_selected_actor": copy.deepcopy(working),
        "stable_actor": copy.deepcopy(stable),
        "rollback": guard["rollback"],
        "stop": guard["stop"],
        "continuation_allowed": guard["continuation_allowed"],
    }
