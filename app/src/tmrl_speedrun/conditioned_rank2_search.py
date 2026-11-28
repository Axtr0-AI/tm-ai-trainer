"""State-conditioned own-gameplay head search; never a resumable learner checkpoint.

The basis uses only the pinned actor's own observation replay. Fitness comes only
from fresh, independently custodied game episodes, never replay outcomes or demos.
Historical search protocols are neither imported as fitness nor reinterpreted.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.conditioned_rank2_math import (
    RECIPE,
    build_rank2_basis,
    compile_rank2_actor,
    hidden_panel,
)
from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.evaluation import (
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    _torch,
    evaluation_comparison_identity,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.own_episode_evidence import (
    BlockExpectation,
    EvidenceContext,
    EvidenceProfile,
    json_digest,
    ordered_blocks,
    read_verified_block,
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

CONDITIONED_RANK2_CASE = "conditioned_rank2_policy_search_v1"
CAPSULE_KIND = "tmrl_conditioned_rank2_actor_v1"
REPORT_KIND = "tmrl_conditioned_rank2_report_v1"
BASIS_KIND = "tmrl_conditioned_rank2_basis_v1"
CONTEXT_KIND = "tmrl_conditioned_rank2_evaluation_context_v1"
CONTRACT_KIND = "tmrl_conditioned_rank2_prospective_contract_v1"
SELECTION_KIND = "tmrl_conditioned_rank2_selection_v1"
CHALLENGE_KIND = "tmrl_conditioned_rank2_challenge_v1"
CUSTODY_KIND = "tmrl_conditioned_rank2_block_custody_v1"
CHILD_ROLES = tuple(f"pair{i}_{sign}" for sign in ("minus", "plus") for i in range(1, 5))
ROLES = ("baseline", *CHILD_ROLES)
LEARNING_SEQUENCE = ("source_before", *CHILD_ROLES, "source_after")
CHALLENGE_SEQUENCE = (
    "incumbent_before", "challenger_first", "challenger_second", "incumbent_after",
)
PROTOCOL: dict[str, Any] = {
    "generation_index": 1,
    "max_generations": 1,
    "latent_dimensions": 8,
    "private_pcg64_seed": 2026101801,
    "proposal_sigma": 1.0,
    "direction_normalization": "four_row_major_float64_standard_normals_unit_l2_antithetic",
    "coefficient_float64_unit_roundoff_rule": "shrink_by_nextafter_one_zero_until_torch_l2_le_one",
    "basis_panel_order": "occupied_physical_observations_then_next_observations",
    "basis_uses_outcomes": False,
    "initial_actor_is_exact_basis_source_actor": True,
    "actor_compilation": "immutable_base_plus_centered_rank2_float64_then_one_float32_cast",
    "child_roles": list(CHILD_ROLES),
    "attempts_per_block": 4,
    "learning_sequence": list(LEARNING_SEQUENCE),
    "learning_attempts": 40,
    "learning_source_drift_ms_max": 400,
    "learning_gain_mean_and_median_ms_min_vs_each_source": 150,
    "challenge_sequence": list(CHALLENGE_SEQUENCE),
    "challenge_attempts_max": 16,
    "challenge_source_drift_ms_max": 300,
    "challenge_gain_mean_and_median_ms_min_vs_each_source": 150,
    "challenge_best_regression_ms_max": 250,
    "max_total_attempts": 56,
    "nonfinish_penalty_ms": 180000,
    "float32_raw_head_panel_error_max": 0.00002,
    "raw_head_panel_evaluation": "original_steering2_pedal4_joint1_float32_linear_chunks1024",
    "source_or_candidate_control_interruptions_required": 0,
    "alternates_retries_threshold_relaxation_or_automatic_production_authorized": False,
}
LEDGER = {
    "actor_optimizer_updates": 0, "critic_updates": 0, "target_updates": 0,
    "temperature_updates": 0, "replay_writes": 0, "production_rng_advanced": False,
    "human_data_used": False, "production_authority": False,
}
PROFILE = EvidenceProfile(
    case=CONDITIONED_RANK2_CASE,
    comparison_kind="tmrl_conditioned_rank2_comparison",
    attempt_kind="tmrl_conditioned_rank2_attempt",
    custody_kind=CUSTODY_KIND,
    case_field="conditioned_rank2_case",
    stage_field="conditioned_rank2_stage",
    authorization_field="conditioned_rank2_context",
)
_REQUIRED_TOOLS = frozenset({
    "tools/create_conditioned_rank2_search.py",
    "tools/run_windows_deterministic_eval.py",
    "tools/run_frozen_eval_block_custody.py",
    "tools/launch_soft_return_pair.py",
    "tools/grouped_persistence_benchmark_child.py",
    "tools/read_windows_input_state.py",
})


class ConditionedRank2SearchError(SteeringHeadSearchError):
    """A conditioned proposal, immutable basis or fresh game outcome is unproved."""


def required_runtime_paths() -> tuple[str, ...]:
    """The complete current Python package and explicit external gate producers.

    Pin file names as well as their bytes: omission of an imported admission,
    evidence, controller or safety module is not a complete runtime closure.
    No historical manifest or historical hash is changed by this resolver.
    """
    workspace = Path(__file__).resolve().parents[2]
    names = set(_REQUIRED_TOOLS)
    package = workspace / "src/tmrl_speedrun"
    for folder, directories, files in os.walk(package, topdown=True, followlinks=False):
        directory = Path(folder)
        for path in (directory, *(directory / name for name in directories)):
            info = path.lstat()
            if (
                not stat.S_ISDIR(info.st_mode) or path.is_symlink()
                or getattr(info, "st_file_attributes", 0) & 0x400
                or path.resolve(strict=True) != path.absolute()
            ):
                raise ConditionedRank2SearchError("runtime package directory is aliased")
        directories[:] = sorted(name for name in directories if name != "__pycache__")
        for filename in sorted(files):
            if filename.endswith(".py"):
                names.add((directory / filename).relative_to(workspace).as_posix())
    if not names or len(names) > 256 or len({name.casefold() for name in names}) != len(names):
        raise ConditionedRank2SearchError("runtime closure is empty, aliased or excessive")
    for name in names:
        path = workspace / name
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode) or path.is_symlink()
            or getattr(info, "st_file_attributes", 0) & 0x400
            or path.resolve(strict=True) != path.absolute()
        ):
            raise ConditionedRank2SearchError("runtime producer is not one unaliased source file")
    return tuple(sorted(names))


@dataclass(frozen=True, slots=True)
class FrozenConditionedRank2Source:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    basis: ImmutableFileStamp
    contract: ImmutableFileStamp
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    parameter_digest: str
    role: str
    actor_role: str
    generation_index: int
    actor_origin_generation: int
    coefficients: tuple[tuple[float, ...], ...]
    ledger: dict[str, Any]
    source_pins: dict[str, Any]
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    case: str = CONDITIONED_RANK2_CASE


@dataclass(frozen=True, slots=True)
class Rank2EvaluationContext:
    stamp: ImmutableFileStamp
    stage: str
    evaluation_generation: int
    evaluation_role: str
    actor_origin_generation: int
    actor_role: str


@dataclass
class _Context:
    arguments: dict[str, Any]
    baseline: FrozenDeterministicSACPolicy
    parent: FrozenPolicySource
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    pins: dict[str, Any]
    panel: Any
    contract: ImmutableFileStamp
    document: dict[str, Any]
    stamps: list[ImmutableFileStamp]
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)

    def unchanged(self) -> None:
        self.baseline.require_unchanged()
        for stamp in dict.fromkeys(self.stamps):
            require_immutable_file_unchanged(stamp)


@contextmanager
def _isolated() -> Iterator[None]:
    before = _runtime_proof()
    torch = _torch()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            yield
    finally:
        torch.set_num_threads(before[1])
        _require_runtime_proof_unchanged(before, "conditioned rank2 operation")


def _ref(path: str | Path, digest: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(digest, "reference")}


def _read(reference: Any, stamps: list[ImmutableFileStamp]) -> dict[str, Any]:
    if (
        not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
        or type(reference["path"]) is not str or not reference["path"].strip()
    ):
        raise ConditionedRank2SearchError("exact path/hash reference required")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    if len(raw) > 16 * 1024 * 1024:
        raise ConditionedRank2SearchError("bounded JSON record required")
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (UnicodeError, ValueError) as exc:
        raise ConditionedRank2SearchError("JSON record decoding failed") from exc
    if not isinstance(value, dict):
        raise ConditionedRank2SearchError("JSON object required")
    _finite_json(value)
    stamps.append(stamp)
    return value


def _header(value: dict[str, Any], kind: str) -> None:
    if (
        type(value.get("schema_version")) is not int or value["schema_version"] != 1
        or value.get("kind") != kind or value.get("case") != CONDITIONED_RANK2_CASE
    ):
        raise ConditionedRank2SearchError("distinct rank2 schema/case/kind required")


def prospective_contract(
    source_pins: dict[str, Any], runtime_source_sha256: dict[str, str],
    comparison_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure document builder; publication must precede new gameplay or fitness."""
    value = {
        "schema_version": 1, "kind": CONTRACT_KIND, "case": CONDITIONED_RANK2_CASE,
        "source_pins": copy.deepcopy(source_pins),
        "basis_source_pins": copy.deepcopy(source_pins),
        "initial_actor_pins": copy.deepcopy(source_pins),
        "math_recipe": copy.deepcopy(RECIPE), "protocol": copy.deepcopy(PROTOCOL),
        "runtime_source_sha256": dict(sorted(runtime_source_sha256.items())),
        "runtime_source_inventory_sha256": json_digest(runtime_source_sha256),
        "comparison_identity": copy.deepcopy(comparison_identity),
        "diagnostic_only": True, "promotable": False, "resume_eligible": False,
    }
    # This is a NEW JSON protocol. Canonical identities can contain config tuples;
    # their existing JSON hash already represents them as arrays. Compare the
    # exact JSON value here, without changing any historical identity/hash.
    result: dict[str, Any] = json.loads(json.dumps(value, allow_nan=False))
    return result


def _context(source: dict[str, Any], contract_reference: Any) -> _Context:
    args = _arguments(source)
    base, parent, config, migration, pins, panel = _source(args)
    stamps = [parent.checkpoint, config, migration]
    document = _read(contract_reference, stamps)
    _header(document, CONTRACT_KIND)
    inventory = document.get("runtime_source_sha256")
    if (
        not isinstance(inventory, dict) or not inventory
        or not set(required_runtime_paths()).issubset(inventory)
        or json_digest(inventory) != document.get("runtime_source_inventory_sha256")
    ):
        raise ConditionedRank2SearchError("complete pinned runtime inventory required")
    comparison = evaluation_comparison_identity(
        args["config"], reset_timeout_s=10.0, finish_results_confirmation_s=1.0,
        require_authenticated_sector_times=True,
    )
    expected = prospective_contract(pins, inventory, comparison)
    _same(document, expected, "prospective rank2 contract and original actor/panel")
    workspace = Path(__file__).resolve().parents[2]
    for relative, digest in sorted(inventory.items()):
        if type(relative) is not str or Path(relative).is_absolute() or "\\" in relative:
            raise ConditionedRank2SearchError("canonical repository-relative runtime path required")
        path = (workspace / relative).resolve()
        if not path.is_relative_to(workspace):
            raise ConditionedRank2SearchError("runtime path escaped repository")
        _raw, stamp = _read_pinned(path, digest)
        stamps.append(stamp)
    return _Context(
        args, base, parent, config, migration, pins, panel, stamps[3], document, stamps,
    )


def _numerical_runtime() -> dict[str, Any]:
    return {
        "torch": str(_torch().__version__), "numpy": str(np.__version__),
        "python": sys.version, "torch_num_threads": 1, "device": "cpu",
    }


def _basis_value(context: _Context) -> tuple[dict[str, Any], Any]:
    hidden = hidden_panel(context.baseline, context.panel)
    basis = build_rank2_basis(hidden)
    trunk = {
        name: value for name, value in context.baseline.actor.state_dict().items()
        if name.startswith("trunk.")
    }
    value = {
        "schema_version": 1, "kind": BASIS_KIND, "case": CONDITIONED_RANK2_CASE,
        "source_pins": context.pins,
        "basis_source_pins": context.pins, "initial_actor_pins": context.pins,
        "contract": _ref(context.contract.path, context.contract.sha256),
        "math_recipe": copy.deepcopy(RECIPE), "numerical_runtime": _numerical_runtime(),
        "panel_order": PROTOCOL["basis_panel_order"],
        "panel_rows": len(context.panel),
        "observation_panel_sha256": state_digest(_torch().from_numpy(context.panel)),
        "hidden_panel_sha256": state_digest(hidden),
        "trunk_sha256": state_digest(trunk),
        "basis": basis,
        "basis_parameters_sha256": state_digest(basis),
        "fitness_observed": False, "human_data_used": False,
    }
    context.unchanged()
    return value, hidden


def _coefficients() -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(PROTOCOL["private_pcg64_seed"]))
    directions = rng.standard_normal((4, 8), dtype=np.float64)
    directions /= np.sqrt(np.sum(directions * directions, axis=1, keepdims=True))
    result = {"baseline": _torch().zeros((4, 2), dtype=_torch().float64)}
    for i in range(4):
        direction = _torch().from_numpy(directions[i].reshape(4, 2).copy())
        # NumPy and Torch reductions can round a mathematical unit vector on
        # different sides of one. Stay strictly within, not above, the contract.
        while float(_torch().linalg.vector_norm(direction)) > 1.0:
            direction.mul_(float(np.nextafter(1.0, 0.0)))
        for sign, multiplier in (("minus", -1.0), ("plus", 1.0)):
            result[f"pair{i + 1}_{sign}"] = (
                direction * multiplier * PROTOCOL["proposal_sigma"]
            )
    return result


def _raw_heads(actor: dict[str, Any], hidden: Any) -> Any:
    torch = _torch()
    rows = []
    for start in range(0, len(hidden), 1024):
        values = hidden[start:start + 1024].to(dtype=torch.float32)
        steering = torch.nn.functional.linear(
            values, actor["steering_head.weight"], actor["steering_head.bias"],
        )
        pedals = torch.nn.functional.linear(
            values, actor["pedal_logits.weight"], actor["pedal_logits.bias"],
        )
        joint = torch.nn.functional.linear(
            values, actor["joint_head.weight"], actor["joint_head.bias"],
        )
        rows.append(torch.stack((steering[:, 0], pedals[:, 1], pedals[:, 2], joint[:, 0]), 1))
    return torch.cat(rows, dim=0)


def _panel_diagnostics(
    base: dict[str, Any], actor: dict[str, Any], basis: dict[str, Any],
    hidden: Any, coefficients: Any,
) -> dict[str, Any]:
    torch = _torch()
    actual = (_raw_heads(actor, hidden) - _raw_heads(base, hidden)).to(dtype=torch.float64)
    ideal = ((hidden - basis["mean"]) @ basis["scaled_basis"]) @ (
        coefficients * basis["row_scales"].unsqueeze(1)
    ).T
    error = float(torch.max(torch.abs(actual - ideal)))
    caps = torch.tensor(RECIPE["raw_head_panel_caps"], dtype=torch.float64)
    maximum = torch.max(torch.abs(actual), dim=0).values
    tolerance = PROTOCOL["float32_raw_head_panel_error_max"]
    if (
        not bool(torch.isfinite(actual).all()) or error > tolerance
        or bool((maximum > caps + tolerance).any())
    ):
        raise ConditionedRank2SearchError("actual float32 raw-head panel bound/error failed")
    return {
        "max_abs_raw_head_deltas": maximum.tolist(),
        "max_abs_float32_panel_error_vs_centered_formula": error,
        "panel_bound_is_not_global_or_counterfactual_value_truth": True,
    }


def _capsule(
    context: _Context, basis_reference: dict[str, str], role: str,
    coefficients: Any, actor: dict[str, Any],
) -> dict[str, Any]:
    value = {
        "schema_version": 1, "kind": CAPSULE_KIND, "case": CONDITIONED_RANK2_CASE,
        "role": role, "generation_index": 1,
        "source_pins": context.pins, "basis_source_pins": context.pins,
        "initial_actor_pins": context.pins,
        "contract": _ref(context.contract.path, context.contract.sha256),
        "basis": basis_reference,
        "coefficients": coefficients.clone(), "actor": actor,
        "actor_parameter_digest": state_digest(actor), "ledger": copy.deepcopy(LEDGER),
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
    }
    value["integrity_sha256"] = state_digest(value)
    return value


def _report_value(
    context: _Context, basis_reference: dict[str, str], basis_value: dict[str, Any],
    hidden: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = context.baseline.actor.state_dict()
    coefficients = _coefficients()
    capsules, diagnostics = {}, {}
    for role in ROLES:
        actor = compile_rank2_actor(base, basis_value["basis"], coefficients[role])
        capsules[role] = _capsule(context, basis_reference, role, coefficients[role], actor)
        diagnostics[role] = _panel_diagnostics(
            base, actor, basis_value["basis"], hidden, coefficients[role],
        )
    report = {
        "schema_version": 1, "kind": REPORT_KIND, "case": CONDITIONED_RANK2_CASE,
        "generation_index": 1, "source_pins": context.pins,
        "basis_source_pins": context.pins, "initial_actor_pins": context.pins,
        "contract": _ref(context.contract.path, context.contract.sha256),
        "basis": basis_reference,
        "basis_parameters_sha256": basis_value["basis_parameters_sha256"],
        "numerical_runtime": _numerical_runtime(),
        "math_recipe": copy.deepcopy(RECIPE), "protocol": copy.deepcopy(PROTOCOL),
        "panel_diagnostics": diagnostics,
        "actor_parameter_digests": {
            role: value["actor_parameter_digest"] for role, value in capsules.items()
        },
        "ledger": copy.deepcopy(LEDGER),
        "diagnostic_only": True, "resume_eligible": False, "promotable": False,
    }
    return report, capsules


def _publish_json(path: Path, value: dict[str, Any]) -> dict[str, Any]:
    encoded = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _write_exclusive(path, encoded)
    return {"path": str(path), "sha256": hashlib.sha256(encoded).hexdigest(), "result": value}


def create_conditioned_rank2_search(
    *, output_root: str | Path, contract_path: str | Path,
    expected_contract_sha256: str, **source_arguments: Any,
) -> dict[str, Any]:
    with _isolated():
        context = _context(source_arguments, _ref(contract_path, expected_contract_sha256))
        basis_value, hidden = _basis_value(context)
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("rank2 publication root must be new or empty")
        context.unchanged()
        root.mkdir(parents=True, exist_ok=True)
        encoded = _encode_capsule(basis_value)
        _write_exclusive(root / "basis.pt", encoded)
        basis_reference = _ref(root / "basis.pt", hashlib.sha256(encoded).hexdigest())
        report, capsules = _report_value(context, basis_reference, basis_value, hidden)
        artifacts = {}
        for role, capsule in capsules.items():
            raw = _encode_capsule(capsule)
            _write_exclusive(root / f"{role}.pt", raw)
            artifacts[role] = {
                "filename": f"{role}.pt", "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
            }
        report["artifacts"] = artifacts
        context.unchanged()
        result = _publish_json(root / "report.json", report)
        context.unchanged()
        return {**result, "diagnostic_only": True, "resume_eligible": False, "promotable": False}


def _decode_tensor(raw: bytes) -> dict[str, Any]:
    if len(raw) > 16 * 1024 * 1024:
        raise ConditionedRank2SearchError("bounded actor/basis required")
    try:
        value = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ConditionedRank2SearchError("safe tensor decoding failed") from exc
    if not isinstance(value, dict):
        raise ConditionedRank2SearchError("actor/basis must be object")
    return value


def _bundle(
    source: dict[str, Any], report_path: str | Path, expected_report_sha256: str,
) -> tuple[_Context, dict[str, Any], dict[str, FrozenConditionedRank2Source], dict[str, Any]]:
    report_ref = _ref(report_path, expected_report_sha256)
    report_stamps: list[ImmutableFileStamp] = []
    report = _read(report_ref, report_stamps)
    _header(report, REPORT_KIND)
    context = _context(source, report.get("contract"))
    context.stamps.extend(report_stamps)
    basis_ref = report.get("basis")
    if (
        not isinstance(basis_ref, dict) or set(basis_ref) != {"path", "sha256"}
        or Path(basis_ref["path"]).resolve() != Path(report_path).resolve().parent / "basis.pt"
    ):
        raise ConditionedRank2SearchError("exact sibling basis artifact required")
    raw, basis_stamp = _read_pinned(Path(basis_ref["path"]), basis_ref["sha256"])
    basis = _decode_tensor(raw)
    _header(basis, BASIS_KIND)
    expected_basis, hidden = _basis_value(context)
    _same(basis, expected_basis, "own-panel numerical basis and source reconstruction")
    context.stamps.append(basis_stamp)
    expected_report, capsules = _report_value(context, basis_ref, expected_basis, hidden)
    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(ROLES):
        raise ConditionedRank2SearchError("all nine exact actor artifacts required")
    actors, pilot_stamps = {}, {}
    for role in ROLES:
        descriptor = artifacts[role]
        if (
            not isinstance(descriptor, dict)
            or set(descriptor) != {"filename", "sha256", "size_bytes"}
            or descriptor["filename"] != f"{role}.pt"
            or type(descriptor["size_bytes"]) is not int or descriptor["size_bytes"] <= 0
        ):
            raise ConditionedRank2SearchError("exact actor artifact descriptor required")
        raw, stamp = _read_pinned(
            Path(report_path).resolve().parent / descriptor["filename"], descriptor["sha256"],
        )
        if len(raw) != descriptor["size_bytes"]:
            raise ConditionedRank2SearchError("actor artifact length differs")
        actor_capsule = _decode_tensor(raw)
        _header(actor_capsule, CAPSULE_KIND)
        _same(actor_capsule, capsules[role], "canonical source-bound conditioned actor")
        actors[role] = actor_capsule["actor"]
        pilot_stamps[role] = stamp
        context.stamps.append(stamp)
    expected_report["artifacts"] = artifacts
    _same(report, expected_report, "canonical source-bound conditioned report")
    sources = {}
    for role in ROLES:
        sources[role] = FrozenConditionedRank2Source(
            parent=context.parent, pilot=pilot_stamps[role], report=report_stamps[0],
            basis=basis_stamp, contract=context.contract,
            config_file=context.config_file, migration_bundle=context.migration_bundle,
            parameter_digest=state_digest(actors[role]), role=role, actor_role=role,
            generation_index=1, actor_origin_generation=0 if role == "baseline" else 1,
            coefficients=tuple(tuple(row) for row in capsules[role]["coefficients"].tolist()),
            ledger=copy.deepcopy(LEDGER), source_pins=copy.deepcopy(context.pins),
            provenance_stamps=tuple(dict.fromkeys(context.stamps)),
        )
    context.cache["sources"] = sources
    context.cache["actors"] = actors
    context.unchanged()
    return context, report, sources, actors


def _admit(
    *, search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> tuple[_Context, dict[str, Any], FrozenConditionedRank2Source, dict[str, Any]]:
    raw, pilot = _read_pinned(Path(search_actor_path), expected_search_actor_sha256)
    capsule = _decode_tensor(raw)
    _header(capsule, CAPSULE_KIND)
    context, report, sources, actors = _bundle(
        source_arguments, Path(pilot.path).parent / "report.json", expected_search_report_sha256,
    )
    role = capsule.get("role")
    if type(role) is not str or role not in sources or sources[role].pilot != pilot:
        raise ConditionedRank2SearchError("selected actor role/file/report differs")
    return context, report, sources[role], actors[role]


def load_frozen_conditioned_rank2_policy(
    *, search_actor_path: str | Path, expected_search_actor_sha256: str,
    expected_search_report_sha256: str, **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenConditionedRank2Source]:
    with _isolated():
        context, _report, source, actor = _admit(
            search_actor_path=search_actor_path,
            expected_search_actor_sha256=expected_search_actor_sha256,
            expected_search_report_sha256=expected_search_report_sha256, **source_arguments,
        )
        policy = _policy(context.arguments["config"], actor, source.pilot.sha256)
        if policy.require_unchanged() != source.parameter_digest:
            raise ConditionedRank2SearchError("loaded actor differs")
        context.unchanged()
        return policy, source


def verify_frozen_conditioned_rank2_policy_unchanged(
    *, policy: FrozenDeterministicSACPolicy, before: FrozenConditionedRank2Source,
    **loader_arguments: Any,
) -> FrozenConditionedRank2Source:
    with _isolated():
        if policy.require_unchanged() != before.parameter_digest:
            raise ConditionedRank2SearchError("active rank2 actor changed")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_conditioned_rank2_policy(**loader_arguments)
        reloaded.require_unchanged()
        if after != before:
            raise ConditionedRank2SearchError("rank2 source/basis/runtime provenance changed")
        return after


def describe_conditioned_rank2_search(
    *, report_path: str | Path, expected_report_sha256: str, **source_arguments: Any,
) -> dict[str, Any]:
    with _isolated():
        context, report, sources, _actors = _bundle(
            source_arguments, report_path, expected_report_sha256,
        )
        context.unchanged()
        return {"report": report, "policy_sources": {
            role: asdict(source) for role, source in sources.items()
        }}

def _context_value(
    context: _Context, report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source],
    stage: Any, role: Any, authorization: Any,
) -> tuple[dict[str, Any], FrozenConditionedRank2Source]:
    if stage == "learning":
        if role not in LEARNING_SEQUENCE or authorization is not None:
            raise ConditionedRank2SearchError("learning role or authorization differs")
        source = sources["baseline" if role in ("source_before", "source_after") else role]
    elif stage == "challenge":
        if role not in CHALLENGE_SEQUENCE:
            raise ConditionedRank2SearchError("fresh challenge role differs")
        selection, _stamp = _verified_selection(context, report, sources, authorization)
        if selection["challenger"] is None:
            raise ConditionedRank2SearchError("no eligible selected challenger")
        source = sources[
            "baseline" if role.startswith("incumbent_") else selection["challenger"]["role"]
        ]
    else:
        raise ConditionedRank2SearchError("unknown rank2 evaluation stage")
    value = {
        "schema_version": 1, "kind": CONTEXT_KIND, "case": CONDITIONED_RANK2_CASE,
        "contract": report["contract"], "basis": report["basis"],
        "generation_report": _ref(source.report.path, source.report.sha256),
        "stage": stage, "evaluation_generation": 1, "evaluation_role": role,
        "actor_origin_generation": source.actor_origin_generation,
        "actor_role": source.actor_role,
        "actor": _ref(source.pilot.path, source.pilot.sha256),
        "actor_parameter_digest": source.parameter_digest, "authorization": authorization,
    }
    return value, source


def _verified_context(
    context: _Context, report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source],
    reference: Any,
) -> tuple[Rank2EvaluationContext, FrozenConditionedRank2Source]:
    value = _read(reference, context.stamps)
    stamp = context.stamps[-1]
    _header(value, CONTEXT_KIND)
    expected, source = _context_value(
        context, report, sources, value.get("stage"), value.get("evaluation_role"),
        value.get("authorization"),
    )
    _same(value, expected, "exact rank2 prospective context")
    return Rank2EvaluationContext(
        stamp=stamp, stage=expected["stage"], evaluation_generation=1,
        evaluation_role=expected["evaluation_role"],
        actor_origin_generation=source.actor_origin_generation, actor_role=source.actor_role,
    ), source


def create_conditioned_rank2_contexts(
    *, output_root: str | Path, stage: str,
    report_path: str | Path, expected_report_sha256: str,
    authorization_selection_path: str | Path | None = None,
    expected_authorization_selection_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    with _isolated():
        if (authorization_selection_path is None) != (
            expected_authorization_selection_sha256 is None
        ):
            raise ConditionedRank2SearchError("stage authorization path/hash must be paired")
        authorization = None if authorization_selection_path is None else _ref(
            authorization_selection_path, str(expected_authorization_selection_sha256),
        )
        context, report, sources, _actors = _bundle(
            source_arguments, report_path, expected_report_sha256,
        )
        sequence = {"learning": LEARNING_SEQUENCE, "challenge": CHALLENGE_SEQUENCE}.get(stage)
        if sequence is None:
            raise ConditionedRank2SearchError("unknown rank2 stage")
        values = {
            role: _context_value(context, report, sources, stage, role, authorization)[0]
            for role in sequence
        }
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("rank2 context directory must be new or empty")
        context.unchanged()
        root.mkdir(parents=True, exist_ok=True)
        references = {}
        for role, value in values.items():
            receipt = _publish_json(root / f"{role}.json", value)
            references[role] = {"path": receipt["path"], "sha256": receipt["sha256"]}
        context.unchanged()
        return {
            "stage": stage, "generation_index": 1,
            "sequence": list(sequence), "contexts": references,
        }


def verify_conditioned_rank2_evaluation_context(
    *, before: FrozenConditionedRank2Source, context_path: str | Path,
    expected_context_sha256: str, **loader_arguments: Any,
) -> Rank2EvaluationContext:
    with _isolated():
        context, report, source, _actor = _admit(**loader_arguments)
        if before != source:
            raise ConditionedRank2SearchError("context loader differs from active rank2 source")
        # Use only this call's already reconstructed immutable sources, never a
        # process-global actor or fitness cache.
        sources = context.cache["sources"]
        admission, selected = _verified_context(
            context, report, sources, _ref(context_path, expected_context_sha256),
        )
        if selected != before:
            raise ConditionedRank2SearchError("prospective context selected another actual actor")
        context.unchanged()
        return admission


def _phase(
    context: _Context, report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source],
    reference: Any, stage: str, authorization: Any = None,
) -> dict[str, Any]:
    evidence = _read(reference, context.stamps)
    _header(evidence, f"tmrl_conditioned_rank2_{stage}_evidence_v1")
    sequence = {"learning": LEARNING_SEQUENCE, "challenge": CHALLENGE_SEQUENCE}[stage]
    baseline = sources["baseline"]
    _same(
        evidence.get("generation_report"), _ref(baseline.report.path, baseline.report.sha256),
        "rank2 phase exact report",
    )
    _same(evidence.get("authorization"), authorization, "rank2 phase authorization")
    for key in ("blocks", "contexts"):
        if not isinstance(evidence.get(key), dict) or set(evidence[key]) != set(sequence):
            raise ConditionedRank2SearchError("all prospective phase contexts and blocks required")
    comparison = context.document.get("comparison_identity")
    if (
        not isinstance(comparison, dict) or set(comparison) != {"content", "sha256"}
        or json_digest(comparison["content"]) != comparison["sha256"]
    ):
        raise ConditionedRank2SearchError("strict live comparison identity required for fitness")
    identity = comparison["sha256"]
    inventory = context.document["runtime_source_inventory_sha256"]
    map_id = comparison["content"]["map"]["uid_fingerprint"]
    for key, expected in (
        ("comparison_identity_sha256", identity), ("runtime_source_inventory_sha256", inventory),
        ("map_fingerprint", map_id),
    ):
        _same(evidence.get(key), expected, "rank2 phase map/runtime identity")
    blocks = {}
    for role in sequence:
        admission, source = _verified_context(
            context, report, sources, evidence["contexts"][role],
        )
        expected, selected = _context_value(
            context, report, sources, stage, role, authorization,
        )
        if (
            admission.stage != stage or admission.evaluation_role != role
            or selected != source or admission.evaluation_generation != 1
        ):
            raise ConditionedRank2SearchError("prospective block context reused/reordered")
        actual = _read(evidence["contexts"][role], context.stamps)
        _same(actual, expected, "phase exact prospective context")
        expectation = BlockExpectation(
            profile=PROFILE,
            policy_source=json.loads(json.dumps(asdict(source))),
            actor_sha256=source.parameter_digest, stage=stage,
            evaluation_generation=1, evaluation_role=role,
            actor_origin_generation=source.actor_origin_generation, actor_role=source.actor_role,
            count=4, comparison_identity_sha256=identity, map_fingerprint=map_id,
            runtime_source_inventory_sha256=inventory, authorization=admission.stamp,
            nonfinish_penalty_ms=180000,
        )
        blocks[role] = read_verified_block(
            EvidenceContext(stamps=context.stamps, protected_stamps=context.protected_stamps),
            evidence["blocks"][role], expectation,
        )
    ordered_blocks(blocks, sequence)
    if stage == "challenge":
        selection, _stamp = _verified_selection(context, report, sources, authorization)
        predecessor = selection["blocks"]["source_after"]
        first = blocks[sequence[0]]
        if first["first_sequence"] <= predecessor["last_sequence"]:
            raise ConditionedRank2SearchError("challenge not fresh after learning")
        _same(first["game_owner"], predecessor["game_owner"], "same exact native game owner")
    context.unchanged()
    return blocks


def _result_header(
    report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source], kind: str,
) -> dict[str, Any]:
    baseline = sources["baseline"]
    return {
        "schema_version": 1, "kind": kind, "case": CONDITIONED_RANK2_CASE,
        "generation_index": 1, "contract": report["contract"], "basis": report["basis"],
        "generation_report": _ref(baseline.report.path, baseline.report.sha256),
        "source_pins": report["source_pins"],
        "goal_achieved": False, "promotable": False, "resume_eligible": False,
    }


def _selection_value(
    context: _Context, report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source],
    evidence_reference: Any,
) -> dict[str, Any]:
    blocks = _phase(context, report, sources, evidence_reference, "learning")
    anchors = (blocks["source_before"], blocks["source_after"])
    metrics = ("mean_score_ms", "median_score_ms")
    drift = {name: abs(anchors[0][name] - anchors[1][name]) for name in metrics}
    unstable = any(anchor["valid_nonfinishes"] for anchor in anchors) or any(
        value > 400 for value in drift.values()
    )
    rank = sorted(CHILD_ROLES, key=lambda role: (
        blocks[role]["valid_nonfinishes"], blocks[role]["mean_score_ms"],
        blocks[role]["median_score_ms"], blocks[role]["best_finish_time_ms"],
        sources[role].parameter_digest,
    ))
    eligible = [] if unstable else [
        role for role in rank if not blocks[role]["valid_nonfinishes"]
        and all(
            blocks[role][name] <= anchor[name] - 150
            for name in metrics for anchor in anchors
        )
    ]
    challenger = None if not eligible else {
        "role": eligible[0], "actor": _ref(
            sources[eligible[0]].pilot.path, sources[eligible[0]].pilot.sha256,
        ), "actor_parameter_digest": sources[eligible[0]].parameter_digest,
    }
    return {
        **_result_header(report, sources, SELECTION_KIND),
        "learning_evidence": evidence_reference, "blocks": blocks,
        "source_drift_ms": drift, "fitness_rank": rank, "eligible_roles": eligible,
        "challenger": challenger,
        "status": "unstable_no_challenge" if unstable else (
            "challenger_selected" if challenger else "no_eligible_challenger"
        ),
    }


def _verified_selection(
    context: _Context, report: dict[str, Any], sources: dict[str, FrozenConditionedRank2Source],
    reference: Any,
) -> tuple[dict[str, Any], ImmutableFileStamp]:
    # Call-local memoization avoids rereading all ten learning blocks for every
    # challenge context. All remembered bytes are checked again before return.
    key = "selection:" + json_digest(reference)
    if key in context.cache:
        cached: tuple[dict[str, Any], ImmutableFileStamp] = context.cache[key]
        return cached
    # No selection or old-family fitness is trusted merely because it is hashed.
    value = _read(reference, context.stamps)
    stamp = context.stamps[-1]
    _header(value, SELECTION_KIND)
    expected = _selection_value(context, report, sources, value.get("learning_evidence"))
    _same(value, expected, "strict new-family actual-own-gameplay selection")
    context.cache[key] = (value, stamp)
    return value, stamp


def select_conditioned_rank2_challenger(
    *, report_path: str | Path, expected_report_sha256: str,
    evidence_path: str | Path, expected_evidence_sha256: str,
    output_path: str | Path, **source_arguments: Any,
) -> dict[str, Any]:
    with _isolated():
        context, report, sources, _actors = _bundle(
            source_arguments, report_path, expected_report_sha256,
        )
        value = _selection_value(
            context, report, sources, _ref(evidence_path, expected_evidence_sha256),
        )
        context.unchanged()
        result = _publish_json(Path(output_path).resolve(), value)
        context.unchanged()
        return result


def evaluate_conditioned_rank2_challenge(
    *, report_path: str | Path, expected_report_sha256: str,
    selection_path: str | Path, expected_selection_sha256: str,
    evidence_path: str | Path, expected_evidence_sha256: str,
    output_path: str | Path, **source_arguments: Any,
) -> dict[str, Any]:
    with _isolated():
        context, report, sources, _actors = _bundle(
            source_arguments, report_path, expected_report_sha256,
        )
        selection_ref = _ref(selection_path, expected_selection_sha256)
        selection, _stamp = _verified_selection(context, report, sources, selection_ref)
        if selection["challenger"] is None:
            raise ConditionedRank2SearchError("no challenger authorized")
        evidence_ref = _ref(evidence_path, expected_evidence_sha256)
        blocks = _phase(context, report, sources, evidence_ref, "challenge", selection_ref)
        anchors = (blocks["incumbent_before"], blocks["incumbent_after"])
        children = (blocks["challenger_first"], blocks["challenger_second"])
        metrics = ("mean_score_ms", "median_score_ms")
        drift = {name: abs(anchors[0][name] - anchors[1][name]) for name in metrics}
        passed = (
            all(not block["valid_nonfinishes"] for block in blocks.values())
            and all(value <= 300 for value in drift.values())
            and all(
                child[name] <= anchor[name] - 150
                for child in children for anchor in anchors for name in metrics
            )
            and all(
                child["best_finish_time_ms"] <= anchor["best_finish_time_ms"] + 250
                for child in children for anchor in anchors
            )
        )
        value = {
            **_result_header(report, sources, CHALLENGE_KIND),
            "selection": selection_ref, "challenge_evidence": evidence_ref,
            "blocks": blocks, "source_drift_ms": drift, "complete": True, "passed": passed,
            "winner": selection["challenger"] if passed else None,
            "status": "diagnostic_improvement_confirmed" if passed else "complete_nonpass",
            "official_current_finish_proof_required": True,
        }
        context.unchanged()
        result = _publish_json(Path(output_path).resolve(), value)
        context.unchanged()
        return result


