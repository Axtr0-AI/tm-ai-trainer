"""Bounded five-dimensional own-lap-time evolution with immutable actual incumbents.

Historical search families are unchanged. All episode/native custody validation is
delegated to the separately typed own_episode_evidence module; no native API exists here.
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

from tmrl_speedrun.distributed_migration import state_digest
from tmrl_speedrun.evaluation import (
    FrozenDeterministicSACPolicy,
    FrozenPolicySource,
    ImmutableFileStamp,
    _torch,
    require_immutable_file_unchanged,
)
from tmrl_speedrun.own_episode_evidence import (
    BlockExpectation,
    EvidenceContext,
    EvidenceProfile,
    generic_source_anchor_profile,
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

LOWDIM_POLICY_EVOLUTION_CASE = "lowdim_policy_evolution_v1"
CAPSULE_KIND = "tmrl_lowdim_policy_evolution_actor_v1"
REPORT_KIND = "tmrl_lowdim_policy_evolution_generation_v1"
SELECTION_KIND = "tmrl_lowdim_policy_evolution_selection_v1"
CHALLENGE_KIND = "tmrl_lowdim_policy_evolution_challenge_v1"
STATE_KIND = "tmrl_lowdim_policy_evolution_state_v1"
FINAL_SELECTION_KIND = "tmrl_lowdim_policy_evolution_final_selection_v1"
FINAL_KIND = "tmrl_lowdim_policy_evolution_final_result_v1"
CONTEXT_KIND = "tmrl_lowdim_policy_evaluation_context_v1"
CUSTODY_KIND = "tmrl_lowdim_policy_evolution_block_custody_v1"
CHILD_ROLES = tuple(f"pair{pair}_{sign}" for sign in ("minus", "plus") for pair in range(1, 5))
ROLES = ("incumbent", *CHILD_ROLES)
LEARNING_SEQUENCE = ("source_before", "incumbent_before", *CHILD_ROLES, "source_after")
CHALLENGE_SEQUENCE = (
    "incumbent_before",
    "challenger_first",
    "challenger_second",
    "incumbent_after",
)
FINAL_SEQUENCE = ("source_before", "winner_first", "winner_second", "source_after")
BOUNDS = np.asarray([0.35, 0.20, 2.0, 2.0, 2.0], dtype=np.float64)
SIGMAS = (0.8, 0.65, 0.5, 0.4, 0.3, 0.2)
LEDGER: dict[str, Any] = {
    "actor_optimizer_updates": 0,
    "critic_updates": 0,
    "target_updates": 0,
    "temperature_updates": 0,
    "replay_writes": 0,
    "production_rng_advanced": False,
    "human_data_used": False,
    "production_authority": False,
}
PROFILE = EvidenceProfile(
    case=LOWDIM_POLICY_EVOLUTION_CASE,
    comparison_kind="tmrl_lowdim_policy_evolution_comparison",
    attempt_kind="tmrl_lowdim_policy_evolution_attempt",
    custody_kind=CUSTODY_KIND,
)


class PolicySearchError(SteeringHeadSearchError):
    """A source, parameter proposal, own-episode outcome or lineage is not provable."""


@dataclass(frozen=True, slots=True)
class FrozenPolicySearchSource:
    parent: FrozenPolicySource
    pilot: ImmutableFileStamp
    report: ImmutableFileStamp
    config_file: ImmutableFileStamp
    migration_bundle: ImmutableFileStamp
    parameter_digest: str
    role: str
    generation_index: int
    actor_origin_generation: int
    actor_role: str
    latent: tuple[float, ...]
    actor_origin: dict[str, Any]
    ledger: dict[str, Any]
    source_pins: dict[str, Any]
    contract: ImmutableFileStamp
    runtime_admission: ImmutableFileStamp
    provenance_stamps: tuple[ImmutableFileStamp, ...]
    case: str = LOWDIM_POLICY_EVOLUTION_CASE


@dataclass(frozen=True, slots=True)
class PolicySearchEvaluationContext:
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
    runtime_admission: ImmutableFileStamp
    runtime: dict[str, Any]
    stamps: list[ImmutableFileStamp]
    protected_stamps: dict[str, ImmutableFileStamp] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    visiting: set[str] = field(default_factory=set)

    def unchanged(self) -> None:
        self.baseline.require_unchanged()
        for stamp in dict.fromkeys(self.stamps):
            require_immutable_file_unchanged(stamp)

    def fork(self) -> _Context:
        return replace(self, stamps=list(self.cache["base_stamps"]))

    def absorb(self, stamps: Any) -> None:
        self.stamps.extend(stamps)


def _ref(path: str | Path, digest: str) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(digest, "reference hash")}


def _read(context: _Context, reference: Any) -> tuple[dict[str, Any], ImmutableFileStamp]:
    if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
        raise PolicySearchError("reference requires exact path/hash")
    raw, stamp = _read_pinned(Path(reference["path"]), reference["sha256"])
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise PolicySearchError("pinned JSON cannot be decoded") from exc
    _finite_json(value)
    if not isinstance(value, dict):
        raise PolicySearchError("pinned JSON must be an object")
    context.stamps.append(stamp)
    return value, stamp


def _generation(value: Any) -> int:
    if type(value) is not int or not 1 <= value <= 6:
        raise PolicySearchError("evaluation generation must be exactly1..6")
    return value


def _header(value: dict[str, Any], kind: str) -> int:
    if (
        type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("kind") != kind
        or value.get("case") != LOWDIM_POLICY_EVOLUTION_CASE
    ):
        raise PolicySearchError("explicit lowdim schema/case/kind differs")
    return _generation(value.get("generation_index"))


def _context(source: dict[str, Any], contract_ref: Any, runtime_ref: Any) -> _Context:
    arguments = _arguments(source)
    base, parent, config_file, migration, pins, panel = _source(arguments)
    context = _Context(
        arguments,
        base,
        parent,
        config_file,
        migration,
        pins,
        panel,
        config_file,
        config_file,
        {},
        [parent.checkpoint, config_file, migration],
    )
    document, contract = _read(context, contract_ref)
    context.contract = contract
    expected = {
        "schema_version": 1,
        "kind": "tmrl_prospective_lowdim_policy_evolution_contract_v1",
        "case": LOWDIM_POLICY_EVOLUTION_CASE,
        "max_generations": 6,
        "children_per_generation": 8,
        "attempts_per_block": 4,
        "master_seed": 2026101703,
        "latent_dimensions": 5,
        "coefficient_bounds": BOUNDS.tolist(),
        "coefficient_names": [
            "steering_log_gain",
            "steering_pre_tanh_bias",
            "raw_gas_bias",
            "raw_brake_bias",
            "joint_residual_bias",
        ],
        "mutation_sigma_schedule": list(SIGMAS),
        "child_roles": list(CHILD_ROLES),
        "learning_sequence": list(LEARNING_SEQUENCE),
        "learning_attempts_per_generation": 44,
        "max_learning_attempts": 264,
        "learning_source_drift_ms_max": 400,
        "learning_challenge_gain_ms_min": 150,
        "nonfinish_penalty_ms": 180000,
        "challenge_sequence": list(CHALLENGE_SEQUENCE),
        "challenge_attempts_per_selected_generation": 16,
        "max_challenge_attempts": 96,
        "challenge_incumbent_drift_ms_max": 300,
        "challenge_gain_ms_min": 150,
        "challenge_best_regression_ms_max": 250,
        "final_confirmation_sequence": list(FINAL_SEQUENCE),
        "max_final_confirmation_attempts": 16,
        "final_source_drift_ms_max": 250,
        "final_gain_ms_min": 250,
        "final_best_regression_ms_max": 250,
        "max_total_attempts": 376,
        "source_checkpoint_sha256": parent.checkpoint.sha256,
        "source_actor_sha256": parent.parameter_digest,
        "source_parent_sha256": arguments["expected_parent_sha256"],
    }
    if any(
        type(document.get(key)) is not type(value) or document[key] != value
        for key, value in expected.items()
    ):
        raise PolicySearchError("prospective recipe or original audited source differs")
    runtime, runtime_stamp = _read(context, runtime_ref)
    if (
        type(runtime.get("schema_version")) is not int
        or runtime["schema_version"] != 1
        or runtime.get("kind") != "tmrl_lowdim_policy_evolution_runtime_admission_v1"
        or runtime.get("case") != LOWDIM_POLICY_EVOLUTION_CASE
    ):
        raise PolicySearchError("runtime admission family differs")
    _same(runtime.get("contract"), _ref(contract.path, contract.sha256), "runtime contract")
    inventory = runtime.get("runtime_source_sha256")
    if (
        not isinstance(inventory, dict)
        or not inventory
        or type(runtime.get("source_count")) is not int
        or runtime["source_count"] != len(inventory)
    ):
        raise PolicySearchError("runtime source closure is empty or inconsistent")
    if json_digest(inventory) != runtime.get("runtime_source_inventory_sha256"):
        raise PolicySearchError("runtime inventory canonical hash differs")
    comparison = runtime.get("comparison_identity", {})
    if (
        not isinstance(comparison.get("content"), dict)
        or json_digest(comparison["content"]) != comparison.get("sha256")
        or comparison["sha256"] != runtime.get("comparison_identity_sha256")
    ):
        raise PolicySearchError("runtime comparison canonical content/hash differs")
    workspace = Path(__file__).resolve().parents[2]
    for relative, digest in inventory.items():
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise PolicySearchError("runtime inventory paths must be repository relative")
        path = (workspace / relative).resolve()
        if not path.is_relative_to(workspace):
            raise PolicySearchError("runtime inventory path escaped repository")
        _raw, stamp = _read_pinned(path, digest)
        context.stamps.append(stamp)
    context.runtime_admission, context.runtime = runtime_stamp, runtime
    context.cache["base_stamps"] = tuple(context.stamps)
    return context


def _latent(value: Any) -> Any:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 5
        or any(type(number) not in (int, float) or not math.isfinite(number) for number in value)
    ):
        raise PolicySearchError("latent requires five finite numeric coordinates")
    return np.asarray(value, dtype=np.float64)


def _actor(context: _Context, latent: Any) -> dict[str, Any]:
    torch = _torch()
    theta = BOUNDS * np.tanh(_latent(latent))
    root = context.baseline.actor.state_dict()
    actor = {key: tensor.detach().cpu().clone() for key, tensor in root.items()}
    gain = math.exp(float(theta[0]))
    actor["steering_head.weight"][0].copy_(
        (root["steering_head.weight"][0].double() * gain).float()
    )
    actor["steering_head.bias"][0] = float(
        gain * float(root["steering_head.bias"][0].double()) + theta[1]
    )
    for key, row, offset in (
        ("pedal_logits.bias", 1, theta[2]),
        ("pedal_logits.bias", 2, theta[3]),
        ("joint_head.bias", 0, theta[4]),
    ):
        actor[key][row] = float(float(root[key][row].double()) + offset)
    for key, tensor in actor.items():
        if not bool(torch.isfinite(tensor).all()):
            raise PolicySearchError("actor reconstruction overflowed")
        expected = root[key].detach().cpu().clone()
        if key == "steering_head.weight":
            expected[0].copy_(tensor[0])
        elif key == "steering_head.bias":
            expected[0] = tensor[0]
        elif key == "pedal_logits.bias":
            expected[1:3].copy_(tensor[1:3])
        elif key == "joint_head.bias":
            expected[0] = tensor[0]
        if not torch.equal(tensor, expected):
            raise PolicySearchError("actor reconstruction changed a fixed source tensor")
    return actor


def _values(context: _Context, actor: dict[str, Any]) -> tuple[Any, Any]:
    """Cache only exact fixed-trunk CPU features; no model/source RNG or persistent cache."""
    torch = _torch()
    digest = state_digest(actor)
    key = "panel:" + digest
    if key not in context.cache:
        if "hidden" not in context.cache:
            with torch.inference_mode():
                context.cache["hidden"] = [
                    context.baseline.actor.trunk(
                        torch.as_tensor(context.panel[start : start + 1024])
                    )
                    .detach()
                    .cpu()
                    .clone()
                    for start in range(0, len(context.panel), 1024)
                ]
        steering, logits = [], []
        with torch.inference_mode():
            for hidden in context.cache["hidden"]:
                mean = torch.nn.functional.linear(
                    hidden, actor["steering_head.weight"], actor["steering_head.bias"]
                )[:, :1]
                raw = torch.nn.functional.linear(
                    hidden, actor["pedal_logits.weight"], actor["pedal_logits.bias"]
                )
                physical = torch.stack(
                    (torch.logaddexp(raw[:, 0], raw[:, 3]), raw[:, 1], raw[:, 2]), dim=1
                )
                residual = torch.nn.functional.linear(
                    hidden, actor["joint_head.weight"], actor["joint_head.bias"]
                )
                physical = torch.cat(
                    (physical, torch.logsumexp(physical, dim=1, keepdim=True) + residual), dim=1
                )
                steering.append(torch.tanh(mean).numpy().copy())
                logits.append(physical.numpy().copy())
        values = (np.concatenate(steering), np.concatenate(logits))
        if not all(np.isfinite(value).all() for value in values):
            raise PolicySearchError("nonfinite diagnostic panel outputs")
        context.cache[key] = values
    return context.cache[key]  # type: ignore[no-any-return]


def _metrics(context: _Context, actor: dict[str, Any]) -> dict[str, Any]:
    bs, bp = _values(context, context.baseline.actor.state_dict())
    cs, cp = _values(context, actor)
    changed = int(np.count_nonzero(bp.argmax(1) != cp.argmax(1)))
    return {
        "actor_parameter_digest": state_digest(actor),
        "max_abs_requested_steering_delta": float(np.abs(cs.astype(np.float64) - bs).max()),
        "max_abs_effective_physical_pedal_logit_delta": float(
            np.abs(cp.astype(np.float64) - bp).max()
        ),
        "pedal_argmax_changes": changed,
        "pedal_argmax_change_fraction": changed / len(context.panel),
    }


def _initial_origin(context: _Context) -> dict[str, Any]:
    return {
        "latent": [0.0] * 5,
        "actor_origin_generation": 0,
        "actor_role": "source",
        "actor": _ref(context.parent.checkpoint.path, context.parent.checkpoint.sha256),
        "actor_parameter_digest": context.parent.parameter_digest,
        "actor_kind": "root_checkpoint",
    }


def _generation_value(
    context: _Context, generation: int, previous_state: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    _generation(generation)
    if generation == 1:
        if previous_state is not None:
            raise PolicySearchError("generation1 cannot consume previous state")
        origin = _initial_origin(context)
    else:
        if previous_state is None:
            raise PolicySearchError("later generation requires exact preceding verified state")
        raw_previous, _ = _read(context, previous_state)
        if _header(raw_previous, STATE_KIND) != generation - 1:
            raise PolicySearchError("preceding raw state must strictly decrease generation")
        previous, _ = _verified_state(context, previous_state)
        if previous["generation_index"] != generation - 1:
            raise PolicySearchError("generation state was skipped, repeated or reordered")
        origin = previous["incumbent"]
    incumbent = _latent(origin["latent"])
    private = np.random.Generator(np.random.PCG64(2026101703 + generation))
    directions = private.standard_normal((4, 5), dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1)
    if not np.isfinite(directions).all() or np.any(norms <= 0):
        raise PolicySearchError("private finite nonzero direction generation failed")
    directions = directions / norms[:, None]
    states, roles = {}, {}
    for role in ROLES:
        if role == "incumbent":
            latent, actor_origin = incumbent, copy.deepcopy(origin)
        else:
            pair, sign = role.split("_")
            latent = (
                incumbent
                + (-1 if sign == "minus" else 1)
                * SIGMAS[generation - 1]
                * directions[int(pair[-1]) - 1]
            )
            if np.array_equal(latent, incumbent):
                raise PolicySearchError("latent mutation is zero")
            actor_origin = {
                "latent": latent.tolist(),
                "actor_origin_generation": generation,
                "actor_role": role,
                "actor_kind": "search_capsule",
            }
        states[role] = _actor(context, latent.tolist())
        metrics = _metrics(context, states[role])
        if role != "incumbent" and metrics["actor_parameter_digest"] == state_digest(
            _actor(context, incumbent.tolist())
        ):
            raise PolicySearchError("child rounded to unchanged incumbent actor")
        roles[role] = {
            **metrics,
            "latent": latent.tolist(),
            "coefficients": (BOUNDS * np.tanh(latent)).tolist(),
            "actor_origin_generation": actor_origin["actor_origin_generation"],
            "actor_role": actor_origin["actor_role"],
            "actor_origin": actor_origin,
        }
    report = {
        "schema_version": 1,
        "kind": REPORT_KIND,
        "case": LOWDIM_POLICY_EVOLUTION_CASE,
        "generation_index": generation,
        "contract": _ref(context.contract.path, context.contract.sha256),
        "runtime_admission": _ref(context.runtime_admission.path, context.runtime_admission.sha256),
        "previous_state": previous_state,
        "incumbent_origin": origin,
        "source_pins": context.pins,
        "ledger": LEDGER,
        "private_seed": 2026101703 + generation,
        "directions_sha256": state_digest(directions),
        "mutation_sigma": SIGMAS[generation - 1],
        "roles": roles,
        "panel": {
            "row_count": len(context.panel),
            "sha256": state_digest(context.panel),
            "held_out_or_global_guarantee": False,
            "ordering": "occupied_physical_observations_then_next_observations",
        },
        "diagnostic_only": True,
        "resume_eligible": False,
        "promotable": False,
    }
    return report, states


def _capsule(report: dict[str, Any], role: str, actor: dict[str, Any]) -> dict[str, Any]:
    value = {**copy.deepcopy(report), "kind": CAPSULE_KIND, "role": role, "actor": actor}
    value["integrity_sha256"] = state_digest(value)
    return value


def create_search_generation(
    *,
    generation_index: int,
    contract_path: str | Path,
    expected_contract_sha256: str,
    output_root: str | Path,
    previous_state_path: str | Path | None = None,
    runtime_admission_path: str | Path,
    expected_runtime_admission_sha256: str,
    expected_previous_state_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        if (previous_state_path is None) != (expected_previous_state_sha256 is None):
            raise PolicySearchError("previous state path/hash must be paired")
        previous = (
            None
            if previous_state_path is None
            else _ref(previous_state_path, str(expected_previous_state_sha256))
        )
        context = _context(
            source_arguments,
            _ref(contract_path, expected_contract_sha256),
            _ref(runtime_admission_path, expected_runtime_admission_sha256),
        )
        report, states = _generation_value(context, generation_index, previous)
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("search generation output must be new or empty")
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
        for role, content in encoded.items():
            _write_exclusive(root / f"{role}.pt", content)
        _write_exclusive(root / "report.json", raw)
        context.unchanged()
        return {
            "case": LOWDIM_POLICY_EVOLUTION_CASE,
            "generation_index": generation_index,
            "report": str(root / "report.json"),
            "report_sha256": hashlib.sha256(raw).hexdigest(),
            "artifacts": {
                role: {"path": str(root / f"{role}.pt"), **item}
                for role, item in report["artifacts"].items()
            },
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim generation publication")


def _verified_report(context: _Context, reference: Any) -> Any:
    key = "report:" + str(reference)
    if key in context.visiting:
        raise PolicySearchError("cyclic search lineage")
    if key not in context.cache:
        context.visiting.add(key)
        try:
            local = context.fork()
            report, stamp = _read(local, reference)
            generation = _header(report, REPORT_KIND)
            expected, states = _generation_value(local, generation, report.get("previous_state"))
            _same(
                {name: value for name, value in report.items() if name != "artifacts"},
                expected,
                "canonical generation report",
            )
            artifacts = report.get("artifacts")
            if not isinstance(artifacts, dict) or set(artifacts) != set(ROLES):
                raise PolicySearchError("all nine immutable capsule descriptors required")
            pilots = {}
            for role in ROLES:
                item = artifacts[role]
                if (
                    not isinstance(item, dict)
                    or set(item) != {"filename", "sha256", "size_bytes"}
                    or item["filename"] != f"{role}.pt"
                ):
                    raise PolicySearchError("exact capsule descriptor differs")
                raw, pilot = _read_pinned(
                    Path(stamp.path).parent / item["filename"], item["sha256"]
                )
                if type(item["size_bytes"]) is not int or item["size_bytes"] != len(raw):
                    raise PolicySearchError("capsule byte size differs")
                try:
                    capsule = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                except Exception as exc:
                    raise PolicySearchError("capsule safe decoding failed") from exc
                _same(
                    capsule,
                    _capsule(expected, role, states[role]),
                    "canonical root-derived capsule",
                )
                pilots[role] = pilot
                local.stamps.append(pilot)
            stamps = tuple(dict.fromkeys(local.stamps))
            sources = {
                role: FrozenPolicySearchSource(
                    parent=context.parent,
                    pilot=pilots[role],
                    report=stamp,
                    config_file=context.config_file,
                    migration_bundle=context.migration_bundle,
                    parameter_digest=expected["roles"][role]["actor_parameter_digest"],
                    role=role,
                    generation_index=generation,
                    actor_origin_generation=expected["roles"][role]["actor_origin_generation"],
                    actor_role=expected["roles"][role]["actor_role"],
                    latent=tuple(expected["roles"][role]["latent"]),
                    actor_origin=copy.deepcopy(expected["roles"][role]["actor_origin"]),
                    ledger=copy.deepcopy(LEDGER),
                    source_pins=copy.deepcopy(context.pins),
                    contract=context.contract,
                    runtime_admission=context.runtime_admission,
                    provenance_stamps=stamps,
                )
                for role in ROLES
            }
            context.cache[key] = (report, states, sources, stamps)
        finally:
            context.visiting.remove(key)
    result = context.cache[key]
    context.absorb(result[3])
    return result


def _admit(
    *,
    search_actor_path: str | Path,
    expected_search_actor_sha256: str,
    expected_search_report_sha256: str,
    **source_arguments: Any,
) -> tuple[_Context, Any, FrozenPolicySearchSource]:
    raw, pilot = _read_pinned(Path(search_actor_path), expected_search_actor_sha256)
    try:
        capsule = _torch().load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise PolicySearchError("selected capsule safe decoding failed") from exc
    if not isinstance(capsule, dict) or capsule.get("kind") != CAPSULE_KIND:
        raise PolicySearchError("selected capsule family differs")
    context = _context(source_arguments, capsule.get("contract"), capsule.get("runtime_admission"))
    report_ref = _ref(Path(pilot.path).parent / "report.json", expected_search_report_sha256)
    bundle = _verified_report(context, report_ref)
    role = capsule.get("role")
    if role not in bundle[2] or bundle[2][role].pilot != pilot:
        raise PolicySearchError("selected capsule differs from canonical admitted role")
    context.unchanged()
    return context, bundle, bundle[2][role]


def load_frozen_policy_search_policy(
    *,
    search_actor_path: str | Path,
    expected_search_actor_sha256: str,
    expected_search_report_sha256: str,
    **source_arguments: Any,
) -> tuple[FrozenDeterministicSACPolicy, FrozenPolicySearchSource]:
    runtime = _runtime_proof()
    try:
        context, bundle, selected = _admit(
            search_actor_path=search_actor_path,
            expected_search_actor_sha256=expected_search_actor_sha256,
            expected_search_report_sha256=expected_search_report_sha256,
            **source_arguments,
        )
        policy = _policy(
            context.arguments["config"], bundle[1][selected.role], selected.pilot.sha256
        )
        return policy, selected
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim public loading")


def verify_frozen_policy_search_policy_unchanged(
    *,
    policy: FrozenDeterministicSACPolicy,
    before: FrozenPolicySearchSource,
    **loader_arguments: Any,
) -> FrozenPolicySearchSource:
    runtime = _runtime_proof()
    try:
        if policy.require_unchanged() != before.parameter_digest:
            raise PolicySearchError("active actor differs from admitted capsule")
        for stamp in before.provenance_stamps:
            require_immutable_file_unchanged(stamp)
        reloaded, after = load_frozen_policy_search_policy(**loader_arguments)
        reloaded.require_unchanged()
        if before != after:
            raise PolicySearchError("actor/source/report ancestry changed")
        return after
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim post-verification")


def _report_context(
    source: dict[str, Any], report_path: str | Path, digest: str
) -> tuple[_Context, Any]:
    raw, _stamp = _read_pinned(Path(report_path), digest)
    try:
        report = json.loads(raw, object_pairs_hook=_unique_object)
    except Exception as exc:
        raise PolicySearchError("generation report decoding failed") from exc
    if not isinstance(report, dict):
        raise PolicySearchError("generation report must be object")
    context = _context(source, report.get("contract"), report.get("runtime_admission"))
    return context, _verified_report(context, _ref(report_path, digest))


def describe_search_generation(
    *,
    report_path: str | Path,
    expected_report_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    """Verify once, expose exact frozen provenance for all nine roles and root baseline."""
    runtime = _runtime_proof()
    try:
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        context.unchanged()
        return {
            "report": bundle[0],
            "policy_sources": {role: asdict(source) for role, source in bundle[2].items()},
            "source_policy": asdict(context.parent),
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim generation description")


def _actor_spec(context: _Context, source: FrozenPolicySearchSource | None) -> dict[str, Any]:
    if source is None:
        return {
            "actor": _ref(context.parent.checkpoint.path, context.parent.checkpoint.sha256),
            "actor_parameter_digest": context.parent.parameter_digest,
            "actor_origin_generation": 0,
            "actor_role": "source",
        }
    return {
        "actor": _ref(source.pilot.path, source.pilot.sha256),
        "actor_parameter_digest": source.parameter_digest,
        "actor_origin_generation": source.actor_origin_generation,
        "actor_role": source.actor_role,
    }


def _context_value(
    context: _Context, bundle: Any, stage: Any, role: Any, authorization: Any
) -> tuple[dict[str, Any], FrozenPolicySearchSource | None]:
    report, _states, sources, _stamps = bundle
    generation = _header(report, REPORT_KIND)
    if stage == "learning":
        if role not in LEARNING_SEQUENCE or authorization is not None:
            raise PolicySearchError("learning context role/authority differs")
        source = (
            None
            if role in ("source_before", "source_after")
            else sources["incumbent" if role == "incumbent_before" else role]
        )
    elif stage == "challenge":
        if role not in CHALLENGE_SEQUENCE:
            raise PolicySearchError("challenge context role differs")
        selection, _ = _verified_selection(context, authorization)
        if (
            selection["generation_index"] != generation
            or selection["generation_report"]
            != _ref(sources["incumbent"].report.path, sources["incumbent"].report.sha256)
            or selection["challenger"] is None
        ):
            raise PolicySearchError("challenge lacks exact eligible learning selection")
        source = sources[
            "incumbent" if role.startswith("incumbent_") else selection["challenger"]["role"]
        ]
    elif stage == "final_confirmation":
        if role not in FINAL_SEQUENCE or generation != 6:
            raise PolicySearchError("final context requires generation6 and declared role")
        selection, _ = _verified_final_selection(context, authorization)
        if (
            selection["generation_report"]
            != _ref(sources["incumbent"].report.path, sources["incumbent"].report.sha256)
            or selection["winner"] is None
        ):
            raise PolicySearchError("no exact final incumbent is authorized")
        source = None if role.startswith("source_") else sources[selection["winner"]["role"]]
    else:
        raise PolicySearchError("unknown evaluation stage")
    value = {
        "schema_version": 1,
        "kind": CONTEXT_KIND,
        "case": LOWDIM_POLICY_EVOLUTION_CASE,
        "contract": report["contract"],
        "runtime_admission": report["runtime_admission"],
        "generation_report": _ref(
            sources["incumbent"].report.path, sources["incumbent"].report.sha256
        ),
        "stage": stage,
        "evaluation_generation": generation,
        "evaluation_role": role,
        **_actor_spec(context, source),
        "authorization": authorization,
    }
    return value, source


def _verified_context(
    context: _Context, bundle: Any, reference: Any
) -> tuple[PolicySearchEvaluationContext, FrozenPolicySearchSource | None]:
    value, stamp = _read(context, reference)
    expected, source = _context_value(
        context,
        bundle,
        value.get("stage"),
        value.get("evaluation_role"),
        value.get("authorization"),
    )
    _same(value, expected, "canonical exact evaluation context")
    return PolicySearchEvaluationContext(
        stamp,
        expected["stage"],
        expected["evaluation_generation"],
        expected["evaluation_role"],
        expected["actor_origin_generation"],
        expected["actor_role"],
    ), source


def _write(context: _Context, path: str | Path, value: dict[str, Any]) -> dict[str, Any]:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    context.unchanged()
    _write_exclusive(Path(path).resolve(), raw)
    context.unchanged()
    return {
        "path": str(Path(path).resolve()),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "result": value,
    }


def create_policy_search_phase_contexts(
    *,
    output_root: str | Path,
    stage: str,
    report_path: str | Path,
    expected_report_sha256: str,
    authorization_selection_path: str | Path | None = None,
    expected_authorization_selection_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        if (authorization_selection_path is None) != (
            expected_authorization_selection_sha256 is None
        ):
            raise PolicySearchError("phase authorization path/hash must be paired")
        authorization = (
            None
            if authorization_selection_path is None
            else _ref(authorization_selection_path, str(expected_authorization_selection_sha256))
        )
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        sequence = {
            "learning": LEARNING_SEQUENCE,
            "challenge": CHALLENGE_SEQUENCE,
            "final_confirmation": FINAL_SEQUENCE,
        }.get(stage)
        if sequence is None:
            raise PolicySearchError("unknown phase stage")
        values = {
            role: _context_value(context, bundle, stage, role, authorization)[0]
            for role in sequence
        }
        root = Path(output_root).resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError("phase context directory must be new or empty")
        context.unchanged()
        root.mkdir(parents=True, exist_ok=True)
        references = {}
        for role, value in values.items():
            result = _write(context, root / f"{role}.json", value)
            references[role] = {"path": result["path"], "sha256": result["sha256"]}
        return {
            "stage": stage,
            "generation_index": bundle[0]["generation_index"],
            "sequence": list(sequence),
            "contexts": references,
        }
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim phase context publication")


def verify_policy_search_evaluation_context(
    *,
    before: FrozenPolicySearchSource,
    context_path: str | Path,
    expected_context_sha256: str,
    **loader_arguments: Any,
) -> PolicySearchEvaluationContext:
    runtime = _runtime_proof()
    try:
        context, bundle, admitted = _admit(**loader_arguments)
        if before != admitted:
            raise PolicySearchError("evaluation context loader differs from active admitted actor")
        result, source = _verified_context(
            context, bundle, _ref(context_path, expected_context_sha256)
        )
        if source != before:
            raise PolicySearchError("evaluation context selected a different actual capsule")
        context.unchanged()
        return result
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim evaluation-context admission")


def _phase(
    context: _Context, bundle: Any, reference: Any, stage: str, authorization: Any = None
) -> dict[str, Any]:
    evidence, _stamp = _read(context, reference)
    names = {
        "learning": LEARNING_SEQUENCE,
        "challenge": CHALLENGE_SEQUENCE,
        "final_confirmation": FINAL_SEQUENCE,
    }
    kinds = {
        "learning": "tmrl_lowdim_policy_learning_evidence_v1",
        "challenge": "tmrl_lowdim_policy_challenge_evidence_v1",
        "final_confirmation": "tmrl_lowdim_policy_final_evidence_v1",
    }
    generation = _header(evidence, kinds[stage])
    if generation != bundle[0]["generation_index"]:
        raise PolicySearchError("phase evidence belongs to another generation")
    report_ref = _ref(bundle[2]["incumbent"].report.path, bundle[2]["incumbent"].report.sha256)
    _same(evidence.get("generation_report"), report_ref, "phase exact generation report")
    _same(evidence.get("authorization"), authorization, "phase exact stage authorization")
    for key in ("blocks", "contexts"):
        if not isinstance(evidence.get(key), dict) or set(evidence[key]) != set(names[stage]):
            raise PolicySearchError("all exact phase blocks and prospective contexts required")
    identity = context.runtime["comparison_identity_sha256"]
    inventory = context.runtime["runtime_source_inventory_sha256"]
    map_id = context.runtime["comparison_identity"]["content"]["map"]["uid_fingerprint"]
    for key, expected in (
        ("comparison_identity_sha256", identity),
        ("runtime_source_inventory_sha256", inventory),
        ("map_fingerprint", map_id),
    ):
        _same(evidence.get(key), expected, "phase runtime/map identity")
    blocks = {}
    for role in names[stage]:
        admission, source = _verified_context(context, bundle, evidence["contexts"][role])
        if (
            admission.stage != stage
            or admission.evaluation_generation != generation
            or admission.evaluation_role != role
        ):
            raise PolicySearchError("prospective context was reused for another block")
        expected_doc, expected_source = _context_value(context, bundle, stage, role, authorization)
        actual_doc, _ = _read(context, evidence["contexts"][role])
        _same(actual_doc, expected_doc, "phase exact prospective context and authorization")
        if source != expected_source:
            raise PolicySearchError("phase context authority selected another actor")
        policy_source = (
            asdict(context.parent) if source is None else json.loads(json.dumps(asdict(source)))
        )
        expectation = BlockExpectation(
            profile=generic_source_anchor_profile(LOWDIM_POLICY_EVOLUTION_CASE, CUSTODY_KIND)
            if source is None
            else PROFILE,
            policy_source=policy_source,
            actor_sha256=expected_doc["actor_parameter_digest"],
            stage=stage,
            evaluation_generation=generation,
            evaluation_role=role,
            actor_origin_generation=expected_doc["actor_origin_generation"],
            actor_role=expected_doc["actor_role"],
            count=4,
            comparison_identity_sha256=identity,
            map_fingerprint=map_id,
            runtime_source_inventory_sha256=inventory,
            nonfinish_penalty_ms=180000,
            authorization=admission.stamp,
        )
        blocks[role] = read_verified_block(
            EvidenceContext(stamps=context.stamps, protected_stamps=context.protected_stamps),
            evidence["blocks"][role],
            expectation,
        )
    ordered_blocks(blocks, names[stage])
    predecessor = None
    if stage == "learning" and generation > 1:
        previous, _ = _verified_state(context, bundle[0]["previous_state"])
        predecessor = _last_completed_block(context, previous)
    elif stage == "challenge":
        selection, _ = _verified_selection(context, authorization)
        predecessor = selection["blocks"]["source_after"]
    elif stage == "final_confirmation":
        selection, _ = _verified_final_selection(context, authorization)
        state, _ = _verified_state(context, selection["final_state"])
        predecessor = _last_completed_block(context, state)
    if predecessor is not None:
        first = blocks[names[stage][0]]
        if first["first_sequence"] <= predecessor["last_sequence"]:
            raise PolicySearchError("phase reused or reordered preceding actual gameplay")
        _same(
            first["game_owner"],
            predecessor["game_owner"],
            "whole-experiment exact unchanged native game owner",
        )
    context.unchanged()
    return blocks


def _last_completed_block(context: _Context, state: dict[str, Any]) -> dict[str, Any]:
    if state["challenge_result"] is not None:
        result, _ = _read(context, state["challenge_result"])
        block: dict[str, Any] = result["blocks"]["incumbent_after"]
        return block
    selection, _ = _verified_selection(context, state["selection"])
    block = selection["blocks"]["source_after"]
    return block


def _base_result(context: _Context, bundle: Any, kind: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": kind,
        "case": LOWDIM_POLICY_EVOLUTION_CASE,
        "generation_index": bundle[0]["generation_index"],
        "contract": bundle[0]["contract"],
        "runtime_admission": bundle[0]["runtime_admission"],
        "source_pins": context.pins,
        "generation_report": _ref(
            bundle[2]["incumbent"].report.path, bundle[2]["incumbent"].report.sha256
        ),
        "resume_eligible": False,
        "promotable": False,
        "goal_achieved": False,
    }


def _selection_value(context: _Context, bundle: Any, reference: Any) -> dict[str, Any]:
    blocks = _phase(context, bundle, reference, "learning")
    sources = (blocks["source_before"], blocks["source_after"])
    incumbent = blocks["incumbent_before"]
    drift = {
        name: abs(sources[0][name] - sources[1][name])
        for name in ("mean_score_ms", "median_score_ms")
    }
    unstable = any(block["valid_nonfinishes"] for block in (*sources, incumbent)) or any(
        value > 400 for value in drift.values()
    )
    rank = sorted(
        CHILD_ROLES,
        key=lambda role: (
            blocks[role]["valid_nonfinishes"],
            blocks[role]["mean_score_ms"],
            blocks[role]["median_score_ms"],
            blocks[role]["best_finish_time_ms"],
            bundle[2][role].parameter_digest,
        ),
    )
    eligible = (
        []
        if unstable
        else [
            role
            for role in rank
            if not blocks[role]["valid_nonfinishes"]
            and all(
                blocks[role][name] <= incumbent[name] - 150
                for name in ("mean_score_ms", "median_score_ms")
            )
        ]
    )
    challenger = (
        None
        if not eligible
        else {"role": eligible[0], **_actor_spec(context, bundle[2][eligible[0]])}
    )
    return {
        **_base_result(context, bundle, SELECTION_KIND),
        "learning_evidence": reference,
        "blocks": blocks,
        "source_drift_ms": drift,
        "fitness_rank": rank,
        "eligible_roles": eligible,
        "challenger": challenger,
        "status": "unstable_no_challenge"
        if unstable
        else ("challenger_selected" if challenger else "no_eligible_challenger"),
    }


def _verified_selection(
    context: _Context, reference: Any
) -> tuple[dict[str, Any], ImmutableFileStamp]:
    key = "selection:" + str(reference)
    if key not in context.cache:
        local = context.fork()
        value, stamp = _read(local, reference)
        generation = _header(value, SELECTION_KIND)
        raw_report, _ = _read(local, value.get("generation_report"))
        if _header(raw_report, REPORT_KIND) != generation:
            raise PolicySearchError("selection/report generation differs before recursion")
        bundle = _verified_report(local, value.get("generation_report"))
        canonical = _selection_value(local, bundle, value.get("learning_evidence"))
        _same(value, canonical, "canonical actual-own-learning challenger selection")
        context.cache[key] = (canonical, stamp, tuple(local.stamps))
    value, stamp, stamps = context.cache[key]
    context.absorb(stamps)
    return value, stamp


def select_search_challenger(
    *,
    report_path: str | Path,
    expected_report_sha256: str,
    evidence_path: str | Path,
    expected_evidence_sha256: str,
    output_path: str | Path,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        return _write(
            context,
            output_path,
            _selection_value(context, bundle, _ref(evidence_path, expected_evidence_sha256)),
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim learning challenger selection")


def _fresh_pass(
    blocks: dict[str, Any], sequence: tuple[str, ...], drift_limit: int, gain: int
) -> tuple[bool, dict[str, float]]:
    anchors, challengers = (
        (blocks[sequence[0]], blocks[sequence[-1]]),
        (blocks[sequence[1]], blocks[sequence[2]]),
    )
    drift = {
        name: abs(anchors[0][name] - anchors[1][name])
        for name in ("mean_score_ms", "median_score_ms")
    }
    passed = (
        all(not block["valid_nonfinishes"] for block in blocks.values())
        and all(value <= drift_limit for value in drift.values())
        and all(
            child[name] <= anchor[name] - gain
            for child in challengers
            for anchor in anchors
            for name in ("mean_score_ms", "median_score_ms")
        )
        and all(
            child["best_finish_time_ms"] <= anchor["best_finish_time_ms"] + 250
            for child in challengers
            for anchor in anchors
        )
    )
    return passed, drift


def _challenge_value(context: _Context, selection_ref: Any, evidence_ref: Any) -> dict[str, Any]:
    selection, _ = _verified_selection(context, selection_ref)
    if selection["challenger"] is None:
        raise PolicySearchError("no selected challenger has fresh challenge authority")
    bundle = _verified_report(context, selection["generation_report"])
    blocks = _phase(context, bundle, evidence_ref, "challenge", selection_ref)
    if (
        blocks[CHALLENGE_SEQUENCE[0]]["first_sequence"]
        <= selection["blocks"]["source_after"]["last_sequence"]
    ):
        raise PolicySearchError("challenge episodes are not fresh after all learning")
    passed, drift = _fresh_pass(blocks, CHALLENGE_SEQUENCE, 300, 150)
    return {
        **_base_result(context, bundle, CHALLENGE_KIND),
        "selection": selection_ref,
        "challenge_evidence": evidence_ref,
        "blocks": blocks,
        "source_drift_ms": drift,
        "complete": True,
        "passed": passed,
    }


def evaluate_search_challenge(
    *,
    selection_path: str | Path,
    expected_selection_sha256: str,
    evidence_path: str | Path,
    expected_evidence_sha256: str,
    output_path: str | Path,
    report_path: str | Path,
    expected_report_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        value = _challenge_value(
            context,
            _ref(selection_path, expected_selection_sha256),
            _ref(evidence_path, expected_evidence_sha256),
        )
        _same(
            value["generation_report"],
            _base_result(context, bundle, CHALLENGE_KIND)["generation_report"],
            "challenge caller report",
        )
        return _write(context, output_path, value)
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim fresh challenger result")


def _state_value(context: _Context, selection_ref: Any, challenge_ref: Any) -> dict[str, Any]:
    selection, _ = _verified_selection(context, selection_ref)
    bundle = _verified_report(context, selection["generation_report"])
    accepted = False
    if selection["challenger"] is None:
        if challenge_ref is not None:
            raise PolicySearchError("unselected challenger cannot supply a challenge result")
    else:
        if challenge_ref is None:
            raise PolicySearchError("selected challenger requires complete verified fresh result")
        challenge, _ = _read(context, challenge_ref)
        _header(challenge, CHALLENGE_KIND)
        canonical = _challenge_value(context, selection_ref, challenge.get("challenge_evidence"))
        _same(challenge, canonical, "canonical complete challenge result")
        accepted = canonical["passed"]
    role = selection["challenger"]["role"] if accepted else "incumbent"
    if accepted:
        source = bundle[2][role]
        incumbent = {
            "latent": list(source.latent),
            "actor_origin_generation": source.actor_origin_generation,
            "actor_role": source.actor_role,
            "actor_kind": "search_capsule",
            "actor": _ref(source.pilot.path, source.pilot.sha256),
            "actor_parameter_digest": source.parameter_digest,
        }
    else:
        incumbent = copy.deepcopy(bundle[0]["incumbent_origin"])
    return {
        **_base_result(context, bundle, STATE_KIND),
        "selection": selection_ref,
        "challenge_result": challenge_ref,
        "challenge_accepted": accepted,
        "incumbent": incumbent,
        "generation_complete": True,
        "next_generation": selection["generation_index"] + 1
        if selection["generation_index"] < 6
        else None,
    }


def _verified_state(context: _Context, reference: Any) -> tuple[dict[str, Any], ImmutableFileStamp]:
    key = "state:" + str(reference)
    if key in context.visiting:
        raise PolicySearchError("cyclic verified generation state")
    if key not in context.cache:
        context.visiting.add(key)
        try:
            local = context.fork()
            value, stamp = _read(local, reference)
            generation = _header(value, STATE_KIND)
            raw_selection, _ = _read(local, value.get("selection"))
            if _header(raw_selection, SELECTION_KIND) != generation:
                raise PolicySearchError("state/selection generation differs before recursion")
            canonical = _state_value(local, value.get("selection"), value.get("challenge_result"))
            _same(value, canonical, "full canonical challenge-derived generation state")
            context.cache[key] = (canonical, stamp, tuple(local.stamps))
        finally:
            context.visiting.remove(key)
    value, stamp, stamps = context.cache[key]
    context.absorb(stamps)
    return value, stamp


def advance_search_state(
    *,
    selection_path: str | Path,
    expected_selection_sha256: str,
    output_path: str | Path,
    report_path: str | Path,
    expected_report_sha256: str,
    challenge_result_path: str | Path | None = None,
    expected_challenge_result_sha256: str | None = None,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        if (challenge_result_path is None) != (expected_challenge_result_sha256 is None):
            raise PolicySearchError("challenge result path/hash must be paired")
        challenge = (
            None
            if challenge_result_path is None
            else _ref(challenge_result_path, str(expected_challenge_result_sha256))
        )
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        value = _state_value(context, _ref(selection_path, expected_selection_sha256), challenge)
        _same(
            value["generation_report"],
            _base_result(context, bundle, STATE_KIND)["generation_report"],
            "state caller report",
        )
        return _write(context, output_path, value)
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim generation state advance")


def _final_value(context: _Context, state_ref: Any) -> dict[str, Any]:
    state, _ = _verified_state(context, state_ref)
    if state["generation_index"] != 6:
        raise PolicySearchError("final selection requires completed generation6")
    bundle = _verified_report(context, state["generation_report"])
    winner = None
    if state["incumbent"]["actor_parameter_digest"] != context.parent.parameter_digest:
        matching = [
            role
            for role in ROLES
            if bundle[2][role].parameter_digest == state["incumbent"]["actor_parameter_digest"]
            and list(bundle[2][role].latent) == state["incumbent"]["latent"]
        ]
        if not matching:
            raise PolicySearchError("final incumbent has no exact current-report capsule")
        role = matching[0]
        winner = {"role": role, **_actor_spec(context, bundle[2][role])}
    return {
        **_base_result(context, bundle, FINAL_SELECTION_KIND),
        "final_state": state_ref,
        "winner": winner,
        "status": "final_authorized" if winner else "complete_nonpass",
    }


def _verified_final_selection(
    context: _Context, reference: Any
) -> tuple[dict[str, Any], ImmutableFileStamp]:
    value, stamp = _read(context, reference)
    _header(value, FINAL_SELECTION_KIND)
    canonical = _final_value(context, value.get("final_state"))
    _same(value, canonical, "canonical final actual-incumbent selection")
    return canonical, stamp


def select_search_final(
    *,
    state_path: str | Path,
    expected_state_sha256: str,
    output_path: str | Path,
    report_path: str | Path,
    expected_report_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        value = _final_value(context, _ref(state_path, expected_state_sha256))
        _same(
            value["generation_report"],
            _base_result(context, bundle, FINAL_SELECTION_KIND)["generation_report"],
            "final caller report",
        )
        return _write(context, output_path, value)
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim final incumbent authorization")


def evaluate_search_final(
    *,
    selection_path: str | Path,
    expected_selection_sha256: str,
    evidence_path: str | Path,
    expected_evidence_sha256: str,
    output_path: str | Path,
    report_path: str | Path,
    expected_report_sha256: str,
    **source_arguments: Any,
) -> dict[str, Any]:
    runtime = _runtime_proof()
    try:
        context, bundle = _report_context(source_arguments, report_path, expected_report_sha256)
        selection_ref = _ref(selection_path, expected_selection_sha256)
        selection, _ = _verified_final_selection(context, selection_ref)
        if selection["winner"] is None:
            raise PolicySearchError("unchanged C78 has no final challenge authority")
        _same(
            selection["generation_report"],
            _base_result(context, bundle, FINAL_KIND)["generation_report"],
            "final result caller report",
        )
        evidence_ref = _ref(evidence_path, expected_evidence_sha256)
        blocks = _phase(context, bundle, evidence_ref, "final_confirmation", selection_ref)
        state, _ = _verified_state(context, selection["final_state"])
        last = _verified_selection(context, state["selection"])[0]["blocks"]["source_after"][
            "last_sequence"
        ]
        if state["challenge_result"] is not None:
            challenge, _ = _read(context, state["challenge_result"])
            last = challenge["blocks"]["incumbent_after"]["last_sequence"]
        if blocks["source_before"]["first_sequence"] <= last:
            raise PolicySearchError("final attempts are not independent fresh episodes")
        passed, drift = _fresh_pass(blocks, FINAL_SEQUENCE, 250, 250)
        return _write(
            context,
            output_path,
            {
                **_base_result(context, bundle, FINAL_KIND),
                "selection": selection_ref,
                "final_evidence": evidence_ref,
                "blocks": blocks,
                "source_drift_ms": drift,
                "complete": True,
                "passed": passed,
                "diagnostic_incumbent": selection["winner"] if passed else None,
                "production_promotion_authorized": False,
            },
        )
    finally:
        _require_runtime_proof_unchanged(runtime, "lowdim fresh final result")
