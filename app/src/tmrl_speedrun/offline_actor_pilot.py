"""Bounded, paired own-gameplay actor ablation; never a resumable checkpoint.

Only the treatment's capped own-lap loss differs. Critics, temperature, replay,
production counters and RNG streams stay immutable. Capsules contain an actor
only and are admitted exclusively by the diagnostic frozen-evaluation loader.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import os
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun.actor_pilot_loss import actor_objective, own_lap_loss
from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import ProjectConfig, load_config
from tmrl_speedrun.distributed_migration import _torch, load_migration_bundle, state_digest
from tmrl_speedrun.offline_critic_calibration import (
    IDENTITY_SHA256,
    POLICY_SHA256,
    _finite,
    file_sha256,
)
from tmrl_speedrun.own_fast_lap_teacher import (
    EXPECTED_TEACHER_PROOF_SHA256,
    TEACHER_ROWS,
    VerifiedOwnFastLapTeacher,
    load_teacher,
)
from tmrl_speedrun.qrsac_critic_calibrated_migration import (
    SOURCE_CHECKPOINT_SHA256,
    TARGET_CONFIG_SHA256,
    TARGET_IDENTITY_SHA256,
    _source_projection,
)

CAPSULE_KIND = "tmrl_qrsac_own_fast_lap_actor_pilot_v1"
BUNDLE_SHA256 = "8f31789b4f4dbb4890aedf5213f9fb5a500427a6e0a2e9a916345b4c2b522e49"
SOURCE_ACTOR_SHA256 = "04baf0bea23f24b98ee42dee3ad83642466da31b5dcfa8bddbe6eb6c3a7d5362"
SOURCE_PAYLOAD_SHA256 = "dc4c5c4a844c47646c3f00517da30fc02f89ac530044c3640795a904142df352"
ATTEMPTS_PER_ROLE = 50
STEP_KL_LIMIT = 0.001
AUX_COEFFICIENT = 0.02
AUX_GRADIENT_FRACTION = 0.25
ARCHITECTURE = {
    "observation_dim": 106, "hidden_sizes": [64, 64], "algorithm_name": "qrsac",
    "pedal_modes": 4, "hybrid_mode_distribution": "joint_residual_v1",
}
SOURCE_PINS = {
    "bundle_sha256": BUNDLE_SHA256, "config_sha256": TARGET_CONFIG_SHA256,
    "calibrated_identity_sha256": TARGET_IDENTITY_SHA256,
    "calibrated_payload_sha256": SOURCE_PAYLOAD_SHA256,
    "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
    "policy_checkpoint_sha256": POLICY_SHA256,
    "critic_diagnostic_sha256":
        "da92c4d5d7553fb2bc3fdffda1ff81d06b1b5997e1ab9ce9999bb651c30dcbd7",
}
PILOT_SETTINGS: dict[str, Any] = {
    "attempts_per_role": ATTEMPTS_PER_ROLE, "total_attempts": 100,
    "actor_lr": 0.00001, "max_actor_step_kl": STEP_KL_LIMIT,
    "max_teacher_step_kl": STEP_KL_LIMIT,
    "aux_coefficient_max": AUX_COEFFICIENT,
    "aux_gradient_fraction_max": AUX_GRADIENT_FRACTION,
    "main_batch": 28, "protected_batch": 4, "teacher_batch": 32,
    "sampling": "legacy_row_uniform_28_main_4_raw1step_protected",
    "device": "cpu", "production_schedule_advanced": False,
    "actor_update_interval_recorded_not_simulated": 4,
    "auxiliary_pedals": "conditional_exclusive_three_mode_ce",
    "private_numpy_seed": 2026100901, "private_torch_seed": 2026100902,
}
PRESERVED_DIGESTS = {
    "critic": "843cb0371e5156c8f061040229c0f6ab40ada20db87260ee2066a58387d4077f",
    "target_critic": "174f3aeb5bc8778609f285e748686f847ea874202d11fe91e6543afd63bb48e3",
    "critic_optimizer": "62fdb628f6084a0726ba0a7e8d023fd62c351a10b861dcc2859f33136cf9ee96",
    "log_alpha": "f3f20a1879078d5dd17a4cb4fe0d23c0d4763d3ce8d8ab74f3305c957b28afef",
    "alpha_optimizer": "f5211d12d532394ecf9f8cc7ce0f63d36e7616b9b3e8840199bbd27cdb1c7f93",
    "numpy_random_state": "85ec050833477eb3558ea42e02c8fda1dfb189a5a743a88fdda93e4d8e1164fe",
    "python_random_state": "a9fc5fe01a80551eef55128479b1005e6656f919d0b4f037aafaad0fd9929f3a",
    "torch_random_state": "194f5036a49e92ed90796b06156986d91c2ade8c43a029ec354b9ba086adaea7",
    "policy_guard": "8762f26c15dbd45f96bffdc3011fd88437b35c783ee569db4239f4260226f3ce",
    "replay": "7f8cb1a6f4507f6b4ee3ea591d825c96316f84aece203a8c9517d3b504382462",
    "protected_success_replay": "1c156a07f8a6ca8671241c519d57087054ab98b1fc3a2672315f61c6a62c044b",
    "counters": "f446fd5e519141024346e8ae9bc499c8a119de5cadfb65f3566450fbf1771fcd",
}
_ACTOR_SHAPES = {
    "trunk.0.weight": (64, 106), "trunk.0.bias": (64,),
    "trunk.2.weight": (64, 64), "trunk.2.bias": (64,),
    "steering_head.weight": (2, 64), "steering_head.bias": (2,),
    "pedal_logits.weight": (4, 64), "pedal_logits.bias": (4,),
    "joint_head.weight": (1, 64), "joint_head.bias": (1,),
}
_LEDGER_KEYS = {
    "attempted", "accepted", "rolled_back", "main_samples", "protected_samples",
    "teacher_samples", "normal_updates_advanced", "critic_updates", "target_updates",
    "alpha_updates", "production_rng_advanced",
}
_METRIC_KEYS = {
    "attempt", "accepted", "rolled_back", "main_step_kl", "teacher_step_kl",
    "base_loss", "reference_kl", "own_lap_loss", "policy_entropy",
    "actor_policy_q_mean", "base_gradient_norm", "aux_gradient_norm",
    "effective_aux_coefficient", "actor_gradient_norm",
}
_CAPSULE_KEYS = {
    "schema_version", "kind", "diagnostic_only", "resume_eligible", "promotable",
    "source_parent_sha256", "source_actor_sha256", "config_identity_sha256",
    "architecture", "role", "actor", "ledger", "teacher_proof", "source_pins",
    "pilot_settings", "preservation_proof", "private_draws_sha256", "metrics",
    "integrity_sha256",
}


class ActorPilotError(ValueError):
    """Unverified source, unbounded pilot, or corrupted diagnostic capsule."""


@dataclass(frozen=True, slots=True)
class PilotSources:
    config: ProjectConfig
    payload: dict[str, Any]
    teacher: VerifiedOwnFastLapTeacher
    config_path: Path
    bundle_path: Path


@dataclass(frozen=True, slots=True)
class RoleEngineResult:
    """Private preparation result; public capsules remain actor-only diagnostics."""

    capsule: dict[str, Any]
    actor_optimizer: dict[str, Any]


def _require_hash(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ActorPilotError(f"immutable actor-pilot input changed: {path}")


def _hash_string(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def validate_actor_capsule(
    capsule: dict[str, Any], *, expected_parent_sha256: str,
    expected_parent_actor_sha256: str, expected_config_identity_sha256: str,
) -> None:
    """Strict diagnostic-only schema; not an authorization to resume or promote."""
    if set(capsule) != _CAPSULE_KEYS:
        raise ActorPilotError("actor capsule fields changed or production-shaped payload supplied")
    if (type(capsule["schema_version"]) is not int or capsule["schema_version"] != 1
            or capsule["kind"] != CAPSULE_KIND
            or capsule["diagnostic_only"] is not True
            or capsule["resume_eligible"] is not False or capsule["promotable"] is not False):
        raise ActorPilotError("actor capsule is not quarantined")
    if (expected_parent_sha256 != POLICY_SHA256
            or expected_parent_actor_sha256 != SOURCE_ACTOR_SHA256
            or expected_config_identity_sha256 != IDENTITY_SHA256
            or capsule["source_parent_sha256"] != expected_parent_sha256
            or capsule["source_actor_sha256"] != expected_parent_actor_sha256
            or capsule["config_identity_sha256"] != expected_config_identity_sha256):
        raise ActorPilotError("actor capsule parent/actor/config pin mismatch")
    if (any(state_digest(capsule[key]) != state_digest(expected) for key, expected in (
            ("architecture", ARCHITECTURE), ("source_pins", SOURCE_PINS),
            ("pilot_settings", PILOT_SETTINGS), ("preservation_proof", PRESERVED_DIGESTS)))
            or capsule["role"] not in ("control", "treatment")
            or not _hash_string(capsule["private_draws_sha256"])):
        raise ActorPilotError("actor capsule architecture, provenance or experiment changed")
    if (not isinstance(capsule["teacher_proof"], dict)
            or state_digest(capsule["teacher_proof"]) != EXPECTED_TEACHER_PROOF_SHA256):
        raise ActorPilotError("actor capsule teacher evidence mismatch")
    actor = capsule["actor"]
    torch = _torch()
    if not isinstance(actor, dict) or set(actor) != set(_ACTOR_SHAPES):
        raise ActorPilotError("actor capsule tensor fields changed")
    for key, shape in _ACTOR_SHAPES.items():
        tensor = actor[key]
        if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape
                or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all())):
            raise ActorPilotError(f"invalid actor capsule tensor: {key}")
    ledger = capsule["ledger"]
    if not isinstance(ledger, dict) or set(ledger) != _LEDGER_KEYS:
        raise ActorPilotError("actor capsule ledger fields changed")
    if any(type(v) is not int or v < 0 for k, v in ledger.items()
           if k != "production_rng_advanced"):
        raise ActorPilotError("actor capsule ledger must contain nonnegative exact integers")
    if (ledger["attempted"] != ATTEMPTS_PER_ROLE
            or ledger["accepted"] + ledger["rolled_back"] != ATTEMPTS_PER_ROLE
            or ledger["main_samples"] != 28 * ATTEMPTS_PER_ROLE
            or ledger["protected_samples"] != 4 * ATTEMPTS_PER_ROLE
            or ledger["teacher_samples"] != 32 * ATTEMPTS_PER_ROLE
            or any(ledger[k] != 0 for k in (
                "normal_updates_advanced", "critic_updates", "target_updates", "alpha_updates"))
            or ledger["production_rng_advanced"] is not False):
        raise ActorPilotError("actor capsule unbounded or production update ledger")
    metrics = capsule["metrics"]
    if not isinstance(metrics, list) or len(metrics) != ATTEMPTS_PER_ROLE:
        raise ActorPilotError("actor capsule per-attempt metrics missing")
    accepted = 0
    for index, metric in enumerate(metrics, 1):
        if (not isinstance(metric, dict) or set(metric) != _METRIC_KEYS
                or type(metric["attempt"]) is not int or metric["attempt"] != index
                or type(metric["accepted"]) is not bool
                or type(metric["rolled_back"]) is not bool
                or metric["accepted"] == metric["rolled_back"]):
            raise ActorPilotError("actor capsule per-attempt ledger inconsistent")
        for key in _METRIC_KEYS - {"attempt", "accepted", "rolled_back"}:
            value = metric[key]
            if value is None and key in {"main_step_kl", "teacher_step_kl"}:
                if metric["accepted"]:
                    raise ActorPilotError("accepted actor step has ambiguous KL")
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ActorPilotError("actor capsule metric is not finite")
            elif key in {"main_step_kl", "teacher_step_kl", "actor_gradient_norm"} and value < 0:
                raise ActorPilotError("actor capsule KL/gradient norm cannot be negative")
        coeff = metric["effective_aux_coefficient"]
        if not 0 <= coeff <= AUX_COEFFICIENT:
            raise ActorPilotError("own-lap coefficient exceeds bound")
        if capsule["role"] == "control" and coeff != 0:
            raise ActorPilotError("control received treatment loss")
        if (metric["base_gradient_norm"] < 0 or metric["aux_gradient_norm"] < 0
                or coeff * metric["aux_gradient_norm"]
                > AUX_GRADIENT_FRACTION * metric["base_gradient_norm"] + 1e-12):
            raise ActorPilotError("own-lap gradient fraction exceeds bound")
        if metric["reference_kl"] >= 10.0 and coeff != 0:
            raise ActorPilotError("own-lap term bypassed reference emergency guard")
        if metric["accepted"]:
            accepted += 1
            if (metric["main_step_kl"] > STEP_KL_LIMIT
                    or metric["teacher_step_kl"] > STEP_KL_LIMIT):
                raise ActorPilotError("accepted actor exceeded a same-batch step KL guard")
    if accepted != ledger["accepted"]:
        raise ActorPilotError("actor capsule accepted count disagrees with metrics")
    unsigned = dict(capsule)
    integrity = unsigned.pop("integrity_sha256")
    if not _hash_string(integrity) or state_digest(unsigned) != integrity:
        raise ActorPilotError("actor capsule integrity mismatch")
    _finite(capsule)


def _validate(capsule: dict[str, Any]) -> None:
    validate_actor_capsule(
        capsule, expected_parent_sha256=POLICY_SHA256,
        expected_parent_actor_sha256=SOURCE_ACTOR_SHA256,
        expected_config_identity_sha256=IDENTITY_SHA256,
    )


def load_pilot_sources(*, repo_root: Path, config_path: Path, bundle_path: Path) -> PilotSources:
    _require_hash(config_path, TARGET_CONFIG_SHA256)
    _require_hash(bundle_path, BUNDLE_SHA256)
    config = load_config(config_path)
    bundle = load_migration_bundle(
        bundle_path, expected_parent_sha256=SOURCE_CHECKPOINT_SHA256,
        expected_distributed_identity_sha256=TARGET_IDENTITY_SHA256,
    )
    payload = bundle.migrated_checkpoint
    if (state_digest(payload) != SOURCE_PAYLOAD_SHA256
            or state_digest(payload["learner"]["actor"]) != SOURCE_ACTOR_SHA256):
        raise ActorPilotError("actor pilot calibrated source state mismatch")
    teacher = load_teacher(repo_root=repo_root, source_payload=_source_projection(bundle))
    _require_hash(config_path, TARGET_CONFIG_SHA256)
    _require_hash(bundle_path, BUNDLE_SHA256)
    return PilotSources(config, payload, teacher, config_path, bundle_path)


def _gradient_norm(learner: SACLearner, loss: Any) -> float:
    gradients = learner.torch.autograd.grad(
        loss, tuple(learner.actor.parameters()), retain_graph=True, allow_unused=True,
    )
    norm = math.sqrt(sum(float(g.detach().double().square().sum())
                         for g in gradients if g is not None))
    if not math.isfinite(norm):
        raise ActorPilotError("non-finite actor pilot objective gradient")
    return norm


def _guarded_attempt(
    learner: SACLearner, *, obs: Any, teacher_obs: Any, teacher_actions: Any,
    generator: Any, treatment: bool,
) -> dict[str, Any]:
    terms = actor_objective(learner, obs, generator=generator)
    auxiliary = own_lap_loss(learner, teacher_obs, teacher_actions)
    base_norm = _gradient_norm(learner, terms.loss)
    aux_norm = _gradient_norm(learner, auxiliary)
    if min(base_norm, aux_norm) <= 1e-12:
        raise ActorPilotError("actor pilot has zero/ambiguous objective gradient")
    ref_kl = float(terms.reference_kl.detach())
    coefficient = (min(AUX_COEFFICIENT, AUX_GRADIENT_FRACTION * base_norm / aux_norm)
                   if treatment and ref_kl < 10.0 else 0.0)
    previous_teacher = learner._actor_distribution_snapshot(teacher_obs)
    actor_before = copy.deepcopy(learner.actor.state_dict())
    optimizer_before = copy.deepcopy(learner.actor_optimizer.state_dict())
    grad, applied, rolled_back, main_kl = learner._actor_optimizer_step(
        terms.loss + coefficient * auxiliary, obs, update_due=True,
    )
    teacher_kl = learner._actor_step_kl(previous_teacher, teacher_obs)
    if applied and (teacher_kl is None or teacher_kl > STEP_KL_LIMIT):
        learner._restore_actor_update(actor_before, optimizer_before)
        applied, rolled_back = False, True
    if applied == rolled_back:
        raise ActorPilotError("actor pilot optimizer failed to account for an attempt")
    return {
        "accepted": applied, "rolled_back": rolled_back,
        "main_step_kl": main_kl, "teacher_step_kl": teacher_kl,
        "base_loss": float(terms.base_loss.detach()), "reference_kl": ref_kl,
        "own_lap_loss": float(auxiliary.detach()),
        "policy_entropy": float(terms.policy_entropy.detach()),
        "actor_policy_q_mean": float(terms.conservative_q_mean.detach()),
        "base_gradient_norm": base_norm, "aux_gradient_norm": aux_norm,
        "effective_aux_coefficient": coefficient,
        "actor_gradient_norm": float(grad.detach()),
    }


def _run_role_engine(sources: PilotSources, role: str) -> RoleEngineResult:
    if role not in {"control", "treatment"}:
        raise ActorPilotError("actor pilot role must be control or treatment")
    torch = _torch()
    source = sources.payload
    cpu_config = replace(sources.config.algorithm, device="cpu")
    state = copy.deepcopy(source["learner"])
    state["config"] = asdict(cpu_config)
    learner = SACLearner(106, cpu_config, seed=int(state["seed"]),
                         policy_guard=sources.config.policy_guard)
    learner.load_state_dict(state)
    initial = copy.deepcopy(learner.state_dict())
    for module in (learner.critic, learner.target_critic):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    if (learner.config.actor_lr != PILOT_SETTINGS["actor_lr"]
            or learner.config.max_actor_step_kl != STEP_KL_LIMIT
            or not learner._policy_guard_actor_update_due()):
        raise ActorPilotError("actor pilot policy guard or learning rate differs")
    rng = np.random.default_rng(PILOT_SETTINGS["private_numpy_seed"])
    generator = torch.Generator(device="cpu").manual_seed(PILOT_SETTINGS["private_torch_seed"])
    main = source["replay"]["data"]["observations"]
    protected = source["protected_success_replay"]["replay"]["data"]["observations"]
    draws: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for attempt in range(1, ATTEMPTS_PER_ROLE + 1):
        main_rows = rng.integers(len(main), size=28)
        protected_rows = rng.integers(len(protected), size=4)
        teacher_rows = rng.integers(TEACHER_ROWS, size=32)
        draws.append({"main": main_rows, "protected": protected_rows, "teacher": teacher_rows,
                      "steering_rng_before": generator.get_state().clone()})
        obs = torch.from_numpy(np.concatenate((main[main_rows], protected[protected_rows])))
        teacher_obs = torch.from_numpy(sources.teacher.observations[teacher_rows].copy())
        teacher_actions = torch.from_numpy(sources.teacher.requested_actions[teacher_rows].copy())
        metric = _guarded_attempt(
            learner, obs=obs, teacher_obs=teacher_obs, teacher_actions=teacher_actions,
            generator=generator, treatment=role == "treatment",
        )
        metrics.append({"attempt": attempt, **metric})
    final = learner.state_dict()
    for key in set(initial) - {"actor", "actor_optimizer"}:
        if state_digest(initial[key]) != state_digest(final[key]):
            raise ActorPilotError(f"actor pilot changed immutable learner section: {key}")
    for module in (learner.critic, learner.target_critic):
        if any(p.grad is not None for p in module.parameters()):
            raise ActorPilotError("actor pilot leaked critic gradients")
    preserved = {key: state_digest(final[key]) for key in PRESERVED_DIGESTS if key in final}
    preserved.update({key: state_digest(source[key]) for key in PRESERVED_DIGESTS if key in source})
    if preserved != PRESERVED_DIGESTS:
        raise ActorPilotError("actor pilot immutable component proof mismatch")
    accepted = sum(int(m["accepted"]) for m in metrics)
    capsule = {
        "schema_version": 1, "kind": CAPSULE_KIND, "diagnostic_only": True,
        "resume_eligible": False, "promotable": False,
        "source_parent_sha256": POLICY_SHA256, "source_actor_sha256": SOURCE_ACTOR_SHA256,
        "config_identity_sha256": IDENTITY_SHA256, "architecture": copy.deepcopy(ARCHITECTURE),
        "role": role, "actor": learner.actor_state_cpu(),
        "ledger": {"attempted": ATTEMPTS_PER_ROLE, "accepted": accepted,
                   "rolled_back": ATTEMPTS_PER_ROLE - accepted,
                   "main_samples": 28 * ATTEMPTS_PER_ROLE,
                   "protected_samples": 4 * ATTEMPTS_PER_ROLE,
                   "teacher_samples": 32 * ATTEMPTS_PER_ROLE,
                   "normal_updates_advanced": 0, "critic_updates": 0,
                   "target_updates": 0, "alpha_updates": 0, "production_rng_advanced": False},
        "teacher_proof": copy.deepcopy(sources.teacher.proof),
        "source_pins": copy.deepcopy(SOURCE_PINS), "pilot_settings": copy.deepcopy(PILOT_SETTINGS),
        "preservation_proof": preserved,
        "private_draws_sha256": state_digest({
            "draws": draws, "numpy_final": rng.bit_generator.state,
            "torch_final": generator.get_state(),
        }),
        "metrics": metrics,
    }
    capsule["integrity_sha256"] = state_digest(capsule)
    _validate(capsule)
    return RoleEngineResult(
        capsule=capsule, actor_optimizer=copy.deepcopy(final["actor_optimizer"]),
    )


def _run_role(sources: PilotSources, role: str) -> dict[str, Any]:
    return _run_role_engine(sources, role).capsule


def create_paired_pilots(sources: PilotSources) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exactly100 isolated CPU optimizer attempts; restore all caller-global RNGs."""
    torch = _torch()
    if torch.cuda.is_initialized():
        raise ActorPilotError("CPU-only actor pilot requires uninitialized GPU runtime")
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before, threads_before = torch.random.get_rng_state().clone(), torch.get_num_threads()
    payload_before = state_digest(sources.payload)
    teacher_before = state_digest((sources.teacher.observations, sources.teacher.requested_actions,
                                   sources.teacher.proof))
    try:
        if payload_before != SOURCE_PAYLOAD_SHA256:
            raise ActorPilotError("actor pilot source payload changed")
        torch.set_num_threads(1)
        control = _run_role(sources, "control")
        treatment = _run_role(sources, "treatment")
        if control["private_draws_sha256"] != treatment["private_draws_sha256"]:
            raise ActorPilotError("paired actors did not consume identical private draws")
        if (state_digest(sources.payload) != payload_before
                or state_digest((sources.teacher.observations, sources.teacher.requested_actions,
                                 sources.teacher.proof)) != teacher_before):
            raise ActorPilotError("actor pilot mutated source evidence")
        _require_hash(sources.config_path, TARGET_CONFIG_SHA256)
        _require_hash(sources.bundle_path, BUNDLE_SHA256)
        return control, treatment
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)
        torch.set_num_threads(threads_before)


def load_actor_capsule(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    _require_hash(path, expected_sha256)
    capsule = _torch().load(path, map_location="cpu", weights_only=True)
    _require_hash(path, expected_sha256)
    if not isinstance(capsule, dict):
        raise ActorPilotError("actor capsule root must be an object")
    _validate(capsule)
    return capsule


def save_actor_capsule_exclusive(capsule: dict[str, Any], path: Path) -> str:
    _validate(capsule)
    buffer = io.BytesIO()
    _torch().save(capsule, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise ActorPilotError("short actor capsule write; unusable partial evidence retained")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    load_actor_capsule(path, expected_sha256=digest)
    return digest
