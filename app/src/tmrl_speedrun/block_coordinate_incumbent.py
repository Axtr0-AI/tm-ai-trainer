"""Frozen block-coordinate proposals and direct own-lap incumbent selection.

This distinct family preserves historical ES/random/radial protocols. Native
custody receipts are trusted operator observations, never independent OS proofs.
No controller, learner, optimizer, replay writer, or native lifecycle API exists here.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.episodic_head_es import (
    _coordinates,
    _panel_values,
    _state,
)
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

BLOCK_COORDINATE_CASE = "block_coordinate_incumbent_v1"
CAPSULE_KIND = "tmrl_block_coordinate_actor_v1"
REPORT_KIND = "tmrl_block_coordinate_generation_v1"
SELECTION_KIND = "tmrl_block_coordinate_candidate_selection_v1"
LEARNING_EVIDENCE_KIND = "tmrl_block_coordinate_learning_evidence_v1"
CONFIRMATION_EVIDENCE_KIND = "tmrl_block_coordinate_confirmation_evidence_v1"
CONFIRMATION_KIND = "tmrl_block_coordinate_confirmation_result_v1"
CUSTODY_KIND = "tmrl_block_coordinate_block_custody_v1"
ROLES = ("steering_minus", "steering_plus", "pedals_minus", "pedals_plus")
LEARNING_SEQUENCE = (
    "source_before",
    "steering_minus",
    "pedals_minus",
    "steering_plus",
    "pedals_plus",
    "source_after",
)
CONFIRMATION_SEQUENCE = ("source_before", "winner_first", "winner_second", "source_after")
RECIPE: dict[str, Any] = {
    "case": BLOCK_COORDINATE_CASE,
    "generation_index": 1,
    "private_seed": 2026101702,
    "rng": "numpy.Generator(PCG64)",
    "direction_dimensions": [65, 260],
    "draw_order": ["steering", "pedals"],
    "initial_sigma_l2": 0.1,
    "max_halvings": 8,
    "steering_bound": 0.04,
    "effective_pedal_logit_bound": 0.10,
    "attempts_per_block": 4,
    "learning_sequence": list(LEARNING_SEQUENCE),
    "confirmation_sequence": list(CONFIRMATION_SEQUENCE),
    "learning_source_drift_ms": 300,
    "learning_gain_ms": 150,
    "confirmation_source_drift_ms": 250,
    "confirmation_gain_ms": 250,
    "confirmation_best_regression_ms": 250,
    "max_total_attempts": 40,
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
CUSTODY_CHECKS = (
    "ok",
    "foreground_guard_passed",
    "neutral8_verified",
    "keepawake_cleared",
    "protected_files_unchanged",
    "runtime_sources_unchanged",
)


class BlockCoordinateError(SteeringHeadSearchError):
    """A frozen proposal or complete own-gameplay evidence cannot be proved."""


@dataclass(frozen=True, slots=True)
class FrozenBlockCoordinateSource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    parameter_digest: str
    role: str
    ledger: dict[str, Any]
    source_pins: dict[str, Any]
    contract: ImmutableFileStamp
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    generation_index: int = 1
    case: str = BLOCK_COORDINATE_CASE


@dataclass
class _Context:
    arguments: dict[str, Any]
    baseline: FrozenDeterministicSACPolicy
    parent: FrozenPolicySource
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    pins: dict[str, Any]
    panel: NDArray[np.float32]
    contract: ImmutableFileStamp
    stamps: list[ImmutableFileStamp] = field(default_factory=list)
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)

    def unchanged(self) -> None:
        self.baseline.require_unchanged()
        for stamp in dict.fromkeys(self.stamps):
            require_immutable_file_unchanged(stamp)


def _ref(path: str | Path, sha256: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(sha256, "reference hash")}


def _json_ref(context: _Context, reference: Any) -> tuple[dict[str, Any], ImmutableFileStamp]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise BlockCoordinateError("JSON reference requires exact path/hash")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise BlockCoordinateError("pinned JSON cannot be decoded") from exc
    if not isinstance(value, dict):
        raise BlockCoordinateError("pinned JSON must be an object")
    _finite_json(value)
    context.stamps.append(stamp)
    return value, stamp


def _context(source: dict[str, Any], reference: dict[str, Any]) -> _Context:
    arguments = _arguments(source)
    policy, parent, config_file, migration, pins, panel = _source(arguments)
    # Read the caller-pinned document, never silently replace a historical contract.
    raw, contract = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        document = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise BlockCoordinateError("prospective contract cannot be decoded") from exc
    _finite_json(document)
    expected = {
        "schema_version": 1,
        "kind": "tmrl_prospective_block_coordinate_incumbent_contract_v1",
        "case": BLOCK_COORDINATE_CASE,
        "max_generations": 1,
        "private_seed": 2026101702,
        "roles": list(ROLES),
        "initial_sigma_l2": 0.1,
        "max_calibration_halvings": 8,
        "max_panel_steering_delta": 0.04,
        "max_panel_pedal_logit_delta": 0.1,
        "attempts_per_learning_block": 4,
        "learning_sequence": list(LEARNING_SEQUENCE),
        "max_learning_attempts": 24,
        "source_learning_drift_ms_max": 300,
        "candidate_selection_gain_ms_min": 150,
        "attempts_per_confirmation_block": 4,
        "confirmation_sequence": list(CONFIRMATION_SEQUENCE),
        "max_confirmation_attempts": 16,
        "source_confirmation_drift_ms_max": 250,
        "confirmation_gain_ms_min": 250,
        "confirmation_best_regression_ms_max": 250,
        "max_total_attempts": 40,
        "source_checkpoint_sha256": parent.checkpoint.sha256,
        "source_actor_sha256": parent.parameter_digest,
        "source_parent_sha256": arguments["expected_parent_sha256"],
    }
    if not isinstance(document, dict) or any(
        type(document.get(key)) is not type(value) or document[key] != value
        for key, value in expected.items()
    ):
        raise BlockCoordinateError("prospective contract recipe or original source differs")
    return _Context(
        arguments,
        policy,
        parent,
        config_file,
        migration,
        pins,
        panel,
        contract,
        [parent.checkpoint, config_file, migration, contract],
    )


def _directions() -> dict[str, NDArray[np.float64]]:
    private = np.random.Generator(np.random.PCG64(2026101702))
    output: dict[str, NDArray[np.float64]] = {}
    for block, size in (("steering", 65), ("pedals", 260)):
        vector = private.standard_normal(size, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if not math.isfinite(norm) or norm <= 0:
            raise BlockCoordinateError("private direction is invalid")
        output[block] = np.asarray(vector / norm, dtype=np.float64)
    return output


def _generate(context: _Context) -> tuple[dict[str, Any], dict[str, Any]]:
    base = context.baseline.actor.state_dict()
    coordinates = _coordinates(base)
    bs, bp = _panel_values(context.baseline, context.panel)
    states, metrics, calibrations = {}, {}, {}
    for block, direction in _directions().items():
        part = slice(0, 65) if block == "steering" else slice(65, 325)
        for halvings in range(9):
            radius = 0.1 / 2**halvings
            pair_states: dict[str, Any] = {}
            pair_metrics: dict[str, Any] = {}
            for sign, factor in (("minus", -1.0), ("plus", 1.0)):
                role = f"{block}_{sign}"
                proposal = coordinates.copy()
                proposal[part] += factor * radius * direction
                actor = _state(base, proposal)
                actual_coordinates = _coordinates(actor)
                fixed = slice(65, 325) if block == "steering" else slice(0, 65)
                if not np.array_equal(actual_coordinates[fixed], coordinates[fixed]):
                    raise BlockCoordinateError("proposal changed the other coordinate block")
                changed = int(np.count_nonzero(actual_coordinates != coordinates))
                if not changed:
                    raise BlockCoordinateError("proposal rounded to an unchanged actor")
                policy = _policy(
                    context.arguments["config"], actor, context.parent.checkpoint.sha256
                )
                cs, cp = _panel_values(policy, context.panel)
                if block == "steering" and not np.array_equal(cp, bp):
                    raise BlockCoordinateError("steering-only proposal changed panel pedals")
                if block == "pedals" and not np.array_equal(cs, bs):
                    raise BlockCoordinateError("pedal-only proposal changed panel steering")
                sd = np.abs(cs.astype(np.float64) - bs.astype(np.float64))
                pd = np.abs(cp.astype(np.float64) - bp.astype(np.float64))
                pair_states[role] = actor
                pair_metrics[role] = {
                    "actor_sha256": policy.require_unchanged(),
                    "changed_coordinates": changed,
                    "max_abs_requested_steering_delta": float(sd.max()),
                    "max_abs_effective_physical_pedal_logit_delta": float(pd.max()),
                    "changed_panel_steering_rows": int(np.count_nonzero(sd)),
                    "pedal_argmax_changes": int(np.count_nonzero(bp.argmax(1) != cp.argmax(1))),
                    "other_block_panel_exact": True,
                }
            bound_key = (
                "max_abs_requested_steering_delta"
                if block == "steering"
                else "max_abs_effective_physical_pedal_logit_delta"
            )
            bound = 0.04 if block == "steering" else 0.10
            if all(value[bound_key] <= bound for value in pair_metrics.values()):
                if block == "steering" and not all(
                    value["changed_panel_steering_rows"] > 0 for value in pair_metrics.values()
                ):
                    raise BlockCoordinateError("steering proposal has no panel effect")
                states.update(pair_states)
                metrics.update(pair_metrics)
                calibrations[block] = {
                    "sigma_l2": radius,
                    "halvings": halvings,
                    "direction_sha256": state_digest(direction),
                }
                break
        else:
            raise BlockCoordinateError("first-admissible symmetric block calibration failed")
    context.unchanged()
    report = {
        "schema_version": 1,
        "kind": REPORT_KIND,
        "case": BLOCK_COORDINATE_CASE,
        "generation_index": 1,
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
        "source_pins": context.pins,
        "contract": _ref(context.contract.path, context.contract.sha256),
        "recipe": RECIPE,
        "calibration": calibrations,
        "roles": metrics,
        "ledger": LEDGER,
        "panel": {
            "row_count": len(context.panel),
            "sha256": state_digest(context.panel),
            "dtype": "float32",
            "held_out_or_global_guarantee": False,
            "ordering": "occupied_physical_observations_then_next_observations",
        },
    }
    return states, report


def _capsule(report: dict[str, Any], role: str, actor: dict[str, Any]) -> dict[str, Any]:
    value = {
        **copy.deepcopy(report),
        "kind": CAPSULE_KIND,
        "report_kind": REPORT_KIND,
        "role": role,
        "actor": actor,
    }
    value["integrity_sha256"] = state_digest(value)
    return value


def create_block_coordinate_incumbent(
    *,
    output_root: str | Path,
    contract_path: str | Path,
    expected_contract_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        context = _context(source_arguments, _ref(contract_path, expected_contract_sha256))
        states, report = _generate(context)
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("block-coordinate output must be new or empty")
        encoded = {role: _encode_capsule(_capsule(report, role, states[role])) for role in ROLES}
        report["artifacts"] = {
            role: {
                "filename": f"{role}.pt",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
            for role, raw in encoded.items()
        }
        raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        context.unchanged()
        root.mkdir(parents=True, exist_ok=True)
        for role, capsule in encoded.items():
            _write_exclusive(root / f"{role}.pt", capsule)
        _write_exclusive(root / "report.json", raw)
        context.unchanged()
        return {
            "case": BLOCK_COORDINATE_CASE,
            "generation_index": 1,
            "report": str(root / "report.json"),
            "report_sha256": hashlib.sha256(raw).hexdigest(),
            "artifacts": {
                role: {"path": str(root / f"{role}.pt"), **descriptor}
                for role, descriptor in report["artifacts"].items()
            },
            "diagnostic_only": True,
            "resume_eligible": False,
            "promotable": False,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate publication")


def _admit(
    *,
    block_actor_path: str | Path,
    expected_block_actor_sha256: str,
    expected_block_report_sha256: str,
    **source_arguments: Any,
) -> tuple[
    _Context,
    dict[str, Any],
    dict[str, Any],
    dict[str, FrozenBlockCoordinateSource],
    FrozenBlockCoordinateSource,
]:
    raw, pilot = _read_pinned(Path(block_actor_path), expected_block_actor_sha256)
    try:
        selected = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise BlockCoordinateError("selected block actor safe decoding failed") from exc
    if not isinstance(selected, dict) or selected.get("kind") != CAPSULE_KIND:
        raise BlockCoordinateError("block actor capsule kind differs")
    role = selected.get("role")
    if role not in ROLES or Path(pilot.path).name != f"{role}.pt":
        raise BlockCoordinateError("block actor role or filename differs")
    context = _context(source_arguments, selected.get("contract", {}))
    report, report_stamp = _json_ref(
        context, _ref(Path(pilot.path).parent / "report.json", expected_block_report_sha256)
    )
    states, expected = _generate(context)
    descriptors = report.get("artifacts")
    if not isinstance(descriptors, dict) or set(descriptors) != set(ROLES):
        raise BlockCoordinateError("all four immutable actor descriptors are required")
    _same(
        {key: value for key, value in report.items() if key != "artifacts"},
        expected,
        "canonical block report",
    )
    sources = {}
    for paired_role in ROLES:
        descriptor = descriptors[paired_role]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"filename", "sha256", "size_bytes"}
            or descriptor["filename"] != f"{paired_role}.pt"
        ):
            raise BlockCoordinateError("paired block artifact descriptor differs")
        pair_raw, stamp = _read_pinned(
            Path(pilot.path).parent / descriptor["filename"], descriptor["sha256"]
        )
        if type(descriptor["size_bytes"]) is not int or descriptor["size_bytes"] != len(pair_raw):
            raise BlockCoordinateError("paired block artifact byte size differs")
        try:
            capsule = _torch().load(io.BytesIO(pair_raw), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise BlockCoordinateError("paired block actor safe decoding failed") from exc
        _same(
            capsule,
            _capsule(expected, paired_role, states[paired_role]),
            "canonical paired block actor",
        )
        context.stamps.append(stamp)
        sources[paired_role] = FrozenBlockCoordinateSource(
            parent=context.parent,
            pilot=stamp,
            report=report_stamp,
            config_file=context.config_file,
            migration_bundle=context.migration_bundle,
            parameter_digest=expected["roles"][paired_role]["actor_sha256"],
            role=paired_role,
            ledger=copy.deepcopy(LEDGER),
            source_pins=copy.deepcopy(context.pins),
            contract=context.contract,
            provenance_stamps=(),
        )
    for paired_role, source in sources.items():
        sources[paired_role] = replace(
            source, provenance_stamps=tuple(dict.fromkeys(context.stamps))
        )
    if sources[role].pilot != pilot:
        raise BlockCoordinateError("selected actor differs from paired descriptor")
    context.unchanged()
    return context, states, report, sources, sources[role]


def load_frozen_block_coordinate_policy(
    *,
    block_actor_path: str | Path,
    expected_block_actor_sha256: str,
    expected_block_report_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenBlockCoordinateSource]:
    runtime = _runtime_proof()
    try:
        context, states, _report, _sources, selected = _admit(
            block_actor_path=block_actor_path,
            expected_block_actor_sha256=expected_block_actor_sha256,
            expected_block_report_sha256=expected_block_report_sha256,
            **source_arguments,
        )
        policy = _policy(context.arguments["config"], states[selected.role], selected.pilot.sha256)
        return policy, selected
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate public loading")


def verify_frozen_block_coordinate_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenBlockCoordinateSource,
    **loader_arguments: Any,
) -> FrozenBlockCoordinateSource:
    runtime = _runtime_proof()
    try:
        if policy.require_unchanged() != before.parameter_digest:
            raise BlockCoordinateError("active block actor differs")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_block_coordinate_policy(**loader_arguments)
        reloaded.require_unchanged()
        if after != before:
            raise BlockCoordinateError("block actor or source provenance changed")
        return after
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate post-verification")


def _attempts(context: _Context, reference: Any) -> tuple[list[dict[str, Any]], ImmutableFileStamp]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise BlockCoordinateError("attempt JSONL reference schema is invalid")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        values = [json.loads(line, object_pairs_hook=_unique_object) for line in raw.splitlines()]
    except Exception as exc:
        raise BlockCoordinateError("attempt JSONL cannot be decoded") from exc
    if not all(isinstance(value, dict) for value in values):
        raise BlockCoordinateError("attempt records must be objects")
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
    expected_source: FrozenBlockCoordinateSource | None = None,
    stage: str = "learning",
    expected_confirmation_selection: ImmutableFileStamp | None = None,
) -> dict[str, Any]:
    if stage not in ("learning", "fresh_confirmation") or generation != 1 or count != 4:
        raise BlockCoordinateError("new block family requires generation1/count4/explicitstage")
    required = {"summary", "attempts", "custody", "reset_events", "live_identity", "pre_native"}
    if not isinstance(descriptor, dict) or set(descriptor) != required:
        raise BlockCoordinateError("block family requires exact six immutable evidence references")
    result, _ = _json_ref(context, descriptor["summary"])
    attempts, _ = _attempts(context, descriptor["attempts"])
    custody, _ = _json_ref(context, descriptor["custody"])
    resets, _ = _attempts(context, descriptor["reset_events"])
    identities, _ = _json_ref(context, descriptor["live_identity"])
    _pre_native, _ = _json_ref(context, descriptor["pre_native"])
    terminal, _ = _json_ref(context, custody.get("retained_terminal"))
    live_rows = identities.get("rows")
    terminal_rows = terminal.get("original_objects")
    if (
        identities.get("query_only") is not True
        or identities.get("controls_sent") is not False
        or identities.get("keepawake_active") is not True
        or not isinstance(live_rows, list)
        or not live_rows
        or not all(isinstance(row, dict) for row in live_rows)
        or terminal.get("kind") != "tmrl_frozen_eval_terminal_custody_v1"
        or terminal.get("ok") is not True
        or type(terminal.get("actual_exit_code")) is not int
        or terminal["actual_exit_code"] != 0
        or terminal.get("errors") != []
        or terminal.get("summary_sha256") != descriptor["summary"]["sha256"]
        or terminal.get("persisted_neutral8_verified") is not True
        or terminal.get("keepawake_cleared_same_owner") is not True
        or terminal.get("signals_sent") is not False
        or type(terminal.get("order")) is not int
        or terminal["order"] < 1
        or terminal["order"] != custody.get("order")
        or terminal["order"] != identities.get("order")
        or not isinstance(terminal_rows, list)
        or len(terminal_rows) != len(live_rows)
        or not all(isinstance(row, dict) for row in terminal_rows)
    ):
        raise BlockCoordinateError("retained live and normal terminal owners are required")
    live_objects = set()
    for row in live_rows:
        native = row.get("native", {})
        if (
            row.get("exact_module_and_output_and_checkpoint_match") is not True
            or not (
                row.get("retained_spawn_handle") is True
                or row.get("retained_live_query_handle") is True
            )
            or not isinstance(row.get("executable"), str)
            or not row["executable"].strip()
            or native.get("exit_code") != 259
            or native.get("exit_filetime_100ns") != 0
            or type(native.get("pid")) is not int
            or native["pid"] <= 0
            or type(native.get("creation_filetime_100ns")) is not int
            or native["creation_filetime_100ns"] <= 0
        ):
            raise BlockCoordinateError("live native birth/image/retained handle is incomplete")
        live_objects.add((native["pid"], native["creation_filetime_100ns"], row["executable"]))
    if len(live_objects) != len(live_rows):
        raise BlockCoordinateError("duplicated retained live process")
    terminal_objects = set()
    for row in terminal_rows:
        if (
            type(row.get("pid")) is not int
            or type(row.get("creation_filetime_100ns")) is not int
            or not isinstance(row.get("executable"), str)
            or row.get("same_retained_handle") is not True
            or row.get("original_object_exited") is not True
            or type(row.get("exit_code")) is not int
            or row["exit_code"] != 0
            or type(row.get("exit_filetime_100ns")) is not int
            or row["exit_filetime_100ns"] <= 0
        ):
            raise BlockCoordinateError("original retained owner did not exit normally")
        terminal_objects.add(
            (row.get("pid"), row.get("creation_filetime_100ns"), row.get("executable"))
        )
    if terminal_objects != live_objects or len(terminal_objects) != len(terminal_rows):
        raise BlockCoordinateError("normal terminal objects differ from retained live owners")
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
        raise BlockCoordinateError("comparison content does not authenticate its identity/map")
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
        raise BlockCoordinateError("verified operator custody does not bind this exact block")
    for name in ("summary", "attempts", "live_identity", "pre_native"):
        if custody.get(f"{name}_sha256") != descriptor[name]["sha256"]:
            raise BlockCoordinateError("custody does not bind exact raw evidence hashes")
    if any(custody.get(name) is not True for name in CUSTODY_CHECKS):
        raise BlockCoordinateError("operator custody checks are missing or failed")
    if (
        result.get("ok") is not True
        or result.get("status") != "complete"
        or result.get("error") is not None
        or result.get("post_verification_error") is not None
        or result.get("comparison_identity", {}).get("sha256") != identity
        or result.get("map_identity", {}).get("map_uid_fingerprint") != map_fingerprint
    ):
        raise BlockCoordinateError(
            "evaluation did not complete safely under the exact map/comparison"
        )
    summary = result.get("summary", {})
    if (
        len(attempts) != count
        or any(
            type(summary.get(name)) is not int
            for name in (
                "attempts_requested",
                "attempts_completed",
                "control_interruptions",
                "between_attempt_restarts_confirmed",
            )
        )
        or summary.get("attempts_requested") != count
        or summary.get("attempts_completed") != count
        or summary.get("parameter_digest_before") != actor_digest
        or summary.get("parameter_digest_after") != actor_digest
        or summary.get("control_interruptions") != 0
        or summary.get("initial_fresh_restart_confirmed") is not True
        or summary.get("between_attempt_restarts_confirmed") != count - 1
    ):
        raise BlockCoordinateError(
            "evaluation counts, frozen actor, controls, or reset proof differs"
        )
    if result.get("policy_source_before") != result.get("policy_source_after"):
        raise BlockCoordinateError("frozen source changed during the block")
    source = result.get("policy_source_before", {})
    if source.get("parameter_digest") != actor_digest:
        raise BlockCoordinateError("evaluation policy provenance actor differs")
    if role == "source":
        if (
            result.get("kind") != "tmrl_checkpoint_deterministic_comparison"
            or result.get("schema_version") != 3
            or source.get("checkpoint", {}).get("sha256") != context.parent.checkpoint.sha256
        ):
            raise BlockCoordinateError("source anchor checkpoint differs")
        _same(source, asdict(context.parent), "exact original source anchor provenance")
    elif (
        result.get("kind") != "tmrl_block_coordinate_diagnostic_comparison"
        or result.get("schema_version") != 1
        or result.get("block_coordinate_case") != BLOCK_COORDINATE_CASE
        or source.get("case") != BLOCK_COORDINATE_CASE
        or source.get("role") != role
        or source.get("generation_index") != generation
        or source.get("parent", {}).get("checkpoint", {}).get("sha256")
        != context.parent.checkpoint.sha256
    ):
        raise BlockCoordinateError(
            "candidate provenance role, generation, or original source differs"
        )
    if role != "source":
        if expected_source is None or result.get("block_coordinate_stage") != stage:
            raise BlockCoordinateError("exact new-family source and stage are required")
        if stage == "fresh_confirmation":
            if expected_confirmation_selection is None:
                raise BlockCoordinateError("fresh signed block lacks expected selection")
            _same(
                result.get("block_coordinate_confirmation_selection"),
                asdict(expected_confirmation_selection),
                "fresh exact authorization stamp",
            )
        elif "block_coordinate_confirmation_selection" in result:
            raise BlockCoordinateError("learning block cannot claim fresh selection authority")
        normalized_source = json.loads(json.dumps(asdict(expected_source)))
        _same(source, normalized_source, "full canonical block actor provenance")
        _same(source.get("parent"), asdict(context.parent), "exact ES original parent provenance")
        _same(source.get("source_pins"), context.pins, "exact ES source pins in evaluation")
        if (
            not isinstance(expected_report, dict)
            or source.get("report", {}).get("sha256") != expected_report["sha256"]
            or Path(source.get("report", {}).get("path", "")).resolve()
            != Path(expected_report["path"]).resolve()
        ):
            raise BlockCoordinateError("evaluated ES report is not the exact proposed generation")
        expected_value, _ = _json_ref(context, expected_report)
        pilot = source.get("pilot", {})
        if (
            pilot.get("sha256") != expected_value["artifacts"][role]["sha256"]
            or Path(pilot.get("path", "")).resolve()
            != Path(expected_report["path"]).parent / f"{role}.pt"
        ):
            raise BlockCoordinateError("evaluated ES actor is not the exact proposed capsule")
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
        raise BlockCoordinateError("neutral or keep-awake evidence is missing")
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
        raise BlockCoordinateError("keep-awake request or exact native identity does not match")
    rows, absence = identities.get("rows"), custody.get("exact_original_process_absence")
    if (
        not isinstance(rows, list)
        or not rows
        or not isinstance(absence, list)
        or len(absence) != len(rows)
    ):
        raise BlockCoordinateError("original process identities or absence evidence is incomplete")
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
        raise BlockCoordinateError("native absence does not bind all exact original process births")
    protected_before, protected_after = (
        result.get("protected_files_before"),
        result.get("protected_files_after"),
    )
    if (
        not isinstance(protected_before, list)
        or not protected_before
        or protected_before != protected_after
    ):
        raise BlockCoordinateError("ordered protected file snapshots are absent or changed")
    if stage == "fresh_confirmation" and (
        expected_confirmation_selection is None
        or asdict(expected_confirmation_selection) not in protected_before
    ):
        raise BlockCoordinateError("fresh selection is not in exact protected file snapshots")
    for protected in protected_before:
        if not isinstance(protected, dict):
            raise BlockCoordinateError("protected file stamp is invalid")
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
            raise BlockCoordinateError("reset evidence contains an unexpected event or identity")
        commands.setdefault(command, []).append(event)
    if len(commands) != count + 1:
        raise BlockCoordinateError(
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
            raise BlockCoordinateError("reset cycle was incomplete, duplicated, or unauthorized")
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
                raise BlockCoordinateError("reset command identity changed before completion")
        if any(
            type(events[0].get(name)) is not int or events[0][name] < 0
            for name in ("session_id", "episode_id", "telemetry_generation", "start_time_ms")
        ):
            raise BlockCoordinateError("reset command lacks exact lifecycle binding")
        if (
            events[0].get("command_kind") != "episode_reset"
            or type(events[-1].get("new_start_time_ms")) is not int
            or events[-1]["new_start_time_ms"] <= events[0]["start_time_ms"]
        ):
            raise BlockCoordinateError("reset did not confirm an advanced race generation")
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
                raise BlockCoordinateError(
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
        raise BlockCoordinateError("block is not isolated own-policy deterministic evaluation")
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
                "kind": "tmrl_block_coordinate_fitness_attempt",
                "case": BLOCK_COORDINATE_CASE,
                "stage": stage,
                "role": role,
                "generation_index": generation,
                "actor_parameter_digest": actor_digest,
                "training_data": stage == "learning",
                "episode_fitness_learning": stage == "learning",
                "trajectory_training_data": False,
            }
        )
        if (
            any(
                type(attempt.get(key)) is not type(value) or attempt[key] != value
                for key, value in expected_envelope.items()
            )
            or attempt.get("attempt") != index
            or type(attempt.get("attempt")) is not int
            or type(attempt.get("control_interruptions")) is not int
            or any(
                attempt.get(name) is not False
                for name in ("gradient_update", "replay_write", "stochastic_sampling")
            )
            or attempt.get("control_interruptions") != 0
        ):
            raise BlockCoordinateError("attempt is invalid, unsafe, duplicated, or non-isolated")
        start, end, start_time = (
            attempt.get(name) for name in ("start_sequence", "end_sequence", "start_time_ms")
        )
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(start_time, int)
        ):
            raise BlockCoordinateError("attempt race custody numbers are invalid")
        if (
            any(type(value) is not int for value in (start, end, start_time))
            or start <= previous_end
            or end <= start
            or start_time <= previous_start_time
        ):
            raise BlockCoordinateError("attempt race custody is missing, reused, or out of order")
        previous_end, previous_start_time = end, start_time
        required_reset = {"effective_spawned", "active_timer_progressed"}
        if not required_reset.issubset(set(attempt.get("reset_evidence", []))):
            raise BlockCoordinateError("attempt has no verified fresh-race reset")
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
                raise BlockCoordinateError(
                    "finish time is not authoritative current successful episode time"
                )
            times.append(finish)
        elif (
            reason not in ("stuck", "backward", "timeout", "no_progress")
            or finish is not None
            or (attempt.get("terminated") is not True and attempt.get("truncated") is not True)
        ):
            raise BlockCoordinateError("unknown or unsafe nonfinish is not valid fitness")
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
        raise BlockCoordinateError("summary finish outcomes do not match all actual attempts")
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


def _evidence_header(
    value: dict[str, Any], kind: str, keys: tuple[str, ...]
) -> tuple[str, int, str]:
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("kind") != kind
        or value.get("case") != BLOCK_COORDINATE_CASE
        or type(value.get("generation_index")) is not int
        or value["generation_index"] != 1
        or not isinstance(value.get("blocks"), dict)
        or set(value["blocks"]) != set(keys)
        or type(value.get("map_fingerprint")) is not int
        or value["map_fingerprint"] <= 0
    ):
        raise BlockCoordinateError(
            "new evidence family, generation, map, or exact block set differs"
        )
    return (
        _sha256(value.get("comparison_identity_sha256"), "comparison identity"),
        value["map_fingerprint"],
        _sha256(value.get("runtime_source_inventory_sha256"), "runtime source inventory"),
    )


def _ordered_blocks(blocks: dict[str, Any], sequence: tuple[str, ...]) -> None:
    previous_end = -1
    outcomes = []
    protections = set()
    for role in sequence:
        block = blocks[role]
        if block["first_sequence"] <= previous_end:
            raise BlockCoordinateError(
                "actual episode blocks were reordered, overlapped, or reused"
            )
        previous_end = block["last_sequence"]
        outcomes.extend(block["attempt_sha256"])
        protections.add(block["protected_files_sha256"])
    if len(outcomes) != len(set(outcomes)) or len(protections) != 1:
        raise BlockCoordinateError("duplicate episodes or different ordered protected sets")


def _selection_value(
    context: _Context,
    report: dict[str, Any],
    sources: dict[str, FrozenBlockCoordinateSource],
    reference: Any,
) -> dict[str, Any]:
    evidence, _ = _json_ref(context, reference)
    identity, map_fingerprint, inventory = _evidence_header(
        evidence, LEARNING_EVIDENCE_KIND, LEARNING_SEQUENCE
    )
    report_ref = _ref(sources[ROLES[0]].report.path, sources[ROLES[0]].report.sha256)
    _same(evidence.get("generation_report"), report_ref, "learning exact generation report")
    blocks = {}
    for label in LEARNING_SEQUENCE:
        role = "source" if label in ("source_before", "source_after") else label
        blocks[label] = _block(
            context,
            evidence["blocks"][label],
            role=role,
            generation=1,
            count=4,
            actor_digest=(
                context.parent.parameter_digest
                if role == "source"
                else sources[role].parameter_digest
            ),
            identity=identity,
            map_fingerprint=map_fingerprint,
            inventory=inventory,
            expected_report=report_ref if role != "source" else None,
            expected_source=sources.get(role),
            stage="learning",
        )
    _ordered_blocks(blocks, LEARNING_SEQUENCE)
    anchors = (blocks["source_before"], blocks["source_after"])
    if any(anchor["valid_nonfinishes"] for anchor in anchors):
        raise BlockCoordinateError("both fresh learning source anchors must finish four attempts")
    drift = {
        stat: abs(anchors[0][stat] - anchors[1][stat])
        for stat in ("mean_finish_time_ms", "median_finish_time_ms")
    }
    if any(value > 300 for value in drift.values()):
        raise BlockCoordinateError("learning source bracket mean or median drift exceeds300ms")
    eligible = []
    for role in ROLES:
        value = blocks[role]
        if not value["valid_nonfinishes"] and all(
            value[stat] <= anchor[stat] - 150
            for anchor in anchors
            for stat in ("mean_finish_time_ms", "median_finish_time_ms")
        ):
            eligible.append(
                {
                    "role": role,
                    "actor_parameter_digest": sources[role].parameter_digest,
                    "actor": _ref(sources[role].pilot.path, sources[role].pilot.sha256),
                    "mean_finish_time_ms": value["mean_finish_time_ms"],
                    "median_finish_time_ms": value["median_finish_time_ms"],
                    "best_finish_time_ms": value["best_finish_time_ms"],
                }
            )
    eligible.sort(
        key=lambda value: (
            value["mean_finish_time_ms"],
            value["median_finish_time_ms"],
            value["best_finish_time_ms"],
            value["actor_parameter_digest"],
        )
    )
    context.unchanged()
    return {
        "schema_version": 1,
        "kind": SELECTION_KIND,
        "case": BLOCK_COORDINATE_CASE,
        "generation_index": 1,
        "contract": report["contract"],
        "source_pins": context.pins,
        "generation_report": report_ref,
        "learning_evidence": reference,
        "comparison_identity_sha256": identity,
        "map_fingerprint": map_fingerprint,
        "runtime_source_inventory_sha256": inventory,
        "source_drift_ms": drift,
        "blocks": blocks,
        "eligible": eligible,
        "selected": eligible[0] if eligible else None,
        "confirmation_eligible": bool(eligible),
        "incumbent_adoption_authorized": False,
        "resume_eligible": False,
        "promotable": False,
    }


def _write_result(
    context: _Context, output_path: str | Path, value: dict[str, Any]
) -> dict[str, Any]:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    context.unchanged()
    _write_exclusive(Path(output_path).resolve(), raw)
    context.unchanged()
    return {
        "path": str(Path(output_path).resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "result": value,
    }


def select_block_coordinate_candidate(
    *,
    evidence_path: str | Path,
    expected_evidence_sha256: str,
    output_path: str | Path,
    **loader_arguments: Any,
) -> dict[str, Any]:
    """Select at most one actually evaluated capsule from24 fresh learning attempts."""
    runtime = _runtime_proof()
    try:
        context, _states, report, sources, _selected = _admit(**loader_arguments)
        value = _selection_value(
            context, report, sources, _ref(evidence_path, expected_evidence_sha256)
        )
        return _write_result(context, output_path, value)
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate candidate selection")


def _verified_selection(
    context: _Context,
    report: dict[str, Any],
    sources: dict[str, FrozenBlockCoordinateSource],
    reference: dict[str, str],
) -> tuple[dict[str, Any], ImmutableFileStamp]:
    value, stamp = _json_ref(context, reference)
    if (
        value.get("kind") != SELECTION_KIND
        or value.get("case") != BLOCK_COORDINATE_CASE
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
    ):
        raise BlockCoordinateError("confirmation selection family differs")
    canonical = _selection_value(context, report, sources, value.get("learning_evidence"))
    _same(value, canonical, "full learning-derived confirmation selection")
    if canonical["selected"] is None:
        raise BlockCoordinateError("no selected eligible actor has confirmation authority")
    return canonical, stamp


def verify_block_coordinate_confirmation_selection(
    *,
    before: FrozenBlockCoordinateSource,
    confirmation_selection_path: str | Path,
    expected_confirmation_selection_sha256: str,
    **loader_arguments: Any,
) -> ImmutableFileStamp:
    """Admit only the exact learning-selected actor before any fresh gameplay."""
    runtime = _runtime_proof()
    try:
        context, _states, report, sources, admitted = _admit(**loader_arguments)
        if before.role not in sources or before != admitted:
            raise BlockCoordinateError("confirmation actor admission differs from its source")
        selection, stamp = _verified_selection(
            context,
            report,
            sources,
            _ref(confirmation_selection_path, expected_confirmation_selection_sha256),
        )
        selected = selection["selected"]
        if (
            selected["role"] != before.role
            or selected["actor_parameter_digest"] != before.parameter_digest
            or selected["actor"] != _ref(before.pilot.path, before.pilot.sha256)
        ):
            raise BlockCoordinateError("only the exact selected immutable actor may confirm")
        context.unchanged()
        return stamp
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate confirmation authorization")


def evaluate_block_coordinate_confirmation(
    *,
    confirmation_selection_path: str | Path,
    expected_confirmation_selection_sha256: str,
    evidence_path: str | Path,
    expected_evidence_sha256: str,
    output_path: str | Path,
    **loader_arguments: Any,
) -> dict[str, Any]:
    """Require all16 fresh attempts; no pooling, replacement winner, or partial-pass."""
    runtime = _runtime_proof()
    try:
        context, _states, report, sources, _selected = _admit(**loader_arguments)
        selection_ref = _ref(confirmation_selection_path, expected_confirmation_selection_sha256)
        selection, selection_stamp = _verified_selection(context, report, sources, selection_ref)
        evidence_ref = _ref(evidence_path, expected_evidence_sha256)
        evidence, _ = _json_ref(context, evidence_ref)
        identity, map_fingerprint, inventory = _evidence_header(
            evidence, CONFIRMATION_EVIDENCE_KIND, CONFIRMATION_SEQUENCE
        )
        _same(evidence.get("selection"), selection_ref, "fresh exact learning selection")
        for key, expected in (
            ("comparison_identity_sha256", identity),
            ("map_fingerprint", map_fingerprint),
            ("runtime_source_inventory_sha256", inventory),
        ):
            _same(selection[key], expected, "fresh unchanged comparison/map/runtime")
        selected = selection["selected"]
        role = selected["role"]
        blocks = {}
        for label in CONFIRMATION_SEQUENCE:
            source = label in ("source_before", "source_after")
            blocks[label] = _block(
                context,
                evidence["blocks"][label],
                role="source" if source else role,
                generation=1,
                count=4,
                actor_digest=context.parent.parameter_digest
                if source
                else sources[role].parameter_digest,
                identity=identity,
                map_fingerprint=map_fingerprint,
                inventory=inventory,
                expected_report=selection["generation_report"] if not source else None,
                expected_source=None if source else sources[role],
                stage="fresh_confirmation",
                expected_confirmation_selection=selection_stamp,
            )
        _ordered_blocks(blocks, CONFIRMATION_SEQUENCE)
        if (
            blocks["source_before"]["first_sequence"]
            <= selection["blocks"]["source_after"]["last_sequence"]
        ):
            raise BlockCoordinateError("confirmation is not fresh after all learning episodes")
        anchors = (blocks["source_before"], blocks["source_after"])
        winners = (blocks["winner_first"], blocks["winner_second"])
        drift = {
            stat: abs(anchors[0][stat] - anchors[1][stat])
            for stat in ("mean_finish_time_ms", "median_finish_time_ms")
        }
        passed = (
            all(not value["valid_nonfinishes"] for value in blocks.values())
            and all(value <= 250 for value in drift.values())
            and all(
                winner[stat] <= anchor[stat] - 250
                for winner in winners
                for anchor in anchors
                for stat in ("mean_finish_time_ms", "median_finish_time_ms")
            )
            and all(
                winner["best_finish_time_ms"] <= anchor["best_finish_time_ms"] + 250
                for winner in winners
                for anchor in anchors
            )
        )
        result = {
            "schema_version": 1,
            "kind": CONFIRMATION_KIND,
            "case": BLOCK_COORDINATE_CASE,
            "generation_index": 1,
            "contract": report["contract"],
            "source_pins": context.pins,
            "selection": selection_ref,
            "fresh_evidence": evidence_ref,
            "comparison_identity_sha256": identity,
            "map_fingerprint": map_fingerprint,
            "runtime_source_inventory_sha256": inventory,
            "blocks": blocks,
            "source_drift_ms": drift,
            "complete": True,
            "passed": passed,
            "diagnostic_incumbent": selected if passed else None,
            "incumbent_adoption_authorized": passed,
            "production_promotion_authorized": False,
            "resume_eligible": False,
            "promotable": False,
            "goal_achieved": False,
        }
        return _write_result(context, output_path, result)
    finally:
        _require_runtime_proof_unchanged(runtime, "block-coordinate fresh confirmation")
