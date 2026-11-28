"""Exact fifty-step control preparation, quarantined from checkpoint loaders.

The existing actor-only capsule remains unchanged. This separate diagnostic retains
the real Adam state produced by the shared private role engine; it is neither a
resumable checkpoint nor permission to promote or launch a training lineage.
"""

from __future__ import annotations

import copy
import hashlib
import io
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from tmrl_speedrun import offline_reference_refresh_pilot as reference_pilot
from tmrl_speedrun.distributed_migration import _torch, state_digest
from tmrl_speedrun.offline_actor_pilot import (
    _ACTOR_SHAPES,
    ATTEMPTS_PER_ROLE,
    BUNDLE_SHA256,
    PILOT_SETTINGS,
    PRESERVED_DIGESTS,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_PINS,
    ActorPilotError,
    PilotSources,
    RoleEngineResult,
    _require_hash,
    _run_role_engine,
    load_actor_capsule,
)
from tmrl_speedrun.offline_critic_calibration import _finite
from tmrl_speedrun.qrsac_critic_calibrated_migration import TARGET_CONFIG_SHA256

PREPARATION_KIND = "tmrl_qrsac_actor_control_preparation_v1"
EXPECTED_CONTROL_CAPSULE_SHA256 = (
    "ade23a7e2a1498f7db42ae5e17237b325fe17377400f3789bcabf383298f0307"
)
EXPECTED_CONTROL_CAPSULE_PAYLOAD_SHA256 = (
    "766c163c7626ae9d06fec94b154a81e86056ba6c2b73ecd7fb43d96e44b302fc"
)
EXPECTED_CONTROL_ACTOR_SHA256 = (
    "fda60ecc2221b73cdd5f1c650136f74890651cd49ba4eacb4ea65ee342ec9ddf"
)
EXPECTED_PRIVATE_DRAWS_SHA256 = (
    "03e6b20a449afbfaa20dbe66398e91961c1a81636d3a7eeb75f18f776271733b"
)
EXPECTED_METRICS_SHA256 = "de44830e15a79a8f478e2dda92be7f7b4b094a0e1d2cf5a32e2f396f96723372"
EXPECTED_INITIAL_ACTOR_OPTIMIZER_SHA256 = (
    "6dfaa8492cd72171189bb2936f18622eae2f65d06e127a6fbb9d645c6a06a356"
)
EXPECTED_ACTOR_OPTIMIZER_SHA256 = (
    "97af7dcda4cca197ff2ebb590a80be2b315aac1e3b0a2336e305cb88cbe931ed"
)
# Compiled from the trusted exact-source reproduction, not a caller-supplied digest.
EXPECTED_PREPARATION_PAYLOAD_SHA256 = (
    "96af6d9d6b92b2cb35cc814880cb1c29ea55f4cd1a0e1af5374e2d224b8a4e3e"
)
_KEYS = {
    "schema_version", "kind", "diagnostic_only", "resume_eligible", "promotable",
    "source_pins", "source_payload_sha256", "control_capsule_sha256",
    "control_capsule_payload_sha256", "actor", "actor_optimizer",
    "initial_actor_optimizer_sha256", "optimizer_parameter_steps", "recipe",
    "ledger", "metrics", "teacher_proof", "preservation_proof",
    "private_draws_sha256", "integrity_sha256",
}

# Separate preparation case for the existing own-replay, retained-reference control.
# Neither the historical v1 preparation nor either actor-only capsule is reinterpreted.
REFERENCE_PREPARATION_KIND = "tmrl_qrsac_actor_control_preparation_v2"
REFERENCE_PREPARATION_CASE = "reference_retained_own_replay_control"
EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256 = (
    "04b6b3a910a9c05113fde7f58420053277120029b6dfd4420495873c3ae3e2c7"
)
EXPECTED_REFERENCE_CONTROL_CAPSULE_PAYLOAD_SHA256 = (
    "33129270a67b650fb1fbaaf4d2901dcdab5f4b51f6900fab3bd1f0dcf8b36524"
)
EXPECTED_REFERENCE_CONTROL_ACTOR_SHA256 = (
    "29b3035543c57ad18bc605a95d334f7ceae03da3e60159f85e8aa1e219e7a5d5"
)
EXPECTED_REFERENCE_CONTROL_ACTOR_OPTIMIZER_SHA256 = (
    "54784f691106382ada9d744bed193bcf6d640374a5c6259ee64e72ac922448f8"
)
_REFERENCE_KEYS = {
    "schema_version", "kind", "case", "diagnostic_only", "resume_eligible", "promotable",
    "source_pins", "source_payload_sha256", "control_capsule_sha256",
    "control_capsule_payload_sha256", "control_capsule", "actor", "initial_actor_optimizer",
    "actor_optimizer", "optimizer_parameter_steps", "integrity_sha256",
}


class ControlPreparationError(ActorPilotError):
    """Preparation is not the exact bounded, isolated published control recipe."""


def _step(value: Any, label: str) -> int:
    torch = _torch()
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != torch.Size([])
        or value.dtype != torch.float32
        or value.device.type != "cpu"
        or value.requires_grad or value.grad is not None
        or not bool(torch.isfinite(value))
    ):
        raise ControlPreparationError(f"{label} must be a finite CPU float32 scalar")
    number = float(value)
    if number < 0 or not number.is_integer():
        raise ControlPreparationError(f"{label} must be a nonnegative integral Adam step")
    return int(number)


def _optimizer_state(optimizer: Any, label: str) -> tuple[dict[int, Any], list[int]]:
    if not isinstance(optimizer, dict) or set(optimizer) != {"state", "param_groups"}:
        raise ControlPreparationError(f"{label} optimizer fields changed")
    state, groups = optimizer["state"], optimizer["param_groups"]
    if not isinstance(state, dict) or not isinstance(groups, list) or len(groups) != 1:
        raise ControlPreparationError(f"{label} optimizer state or groups changed")
    group = groups[0]
    if not isinstance(group, dict):
        raise ControlPreparationError(f"{label} optimizer group must be an object")
    parameter_ids = group.get("params")
    if (
        not isinstance(parameter_ids, list)
        or len(parameter_ids) != len(_ACTOR_SHAPES)
        or any(type(value) is not int or value < 0 for value in parameter_ids)
        or len(set(parameter_ids)) != len(parameter_ids)
        or any(type(key) is not int or key not in parameter_ids for key in state)
    ):
        raise ControlPreparationError(f"{label} optimizer parameter identity changed")
    torch = _torch()
    for parameter_id, (name, shape) in zip(parameter_ids, _ACTOR_SHAPES.items(), strict=True):
        if parameter_id not in state:
            continue
        item = state[parameter_id]
        if not isinstance(item, dict) or set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ControlPreparationError(f"{label} Adam fields changed for {name}")
        _step(item["step"], f"{label} {name}")
        for field in ("exp_avg", "exp_avg_sq"):
            tensor = item[field]
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != shape
                or tensor.dtype != torch.float32
                or tensor.device.type != "cpu"
                or tensor.requires_grad or tensor.grad is not None
                or not bool(torch.isfinite(tensor).all())
                or (field == "exp_avg_sq" and bool((tensor < 0).any()))
            ):
                raise ControlPreparationError(f"{label} invalid {name} {field}")
    return state, parameter_ids


def _actor_state(actor: Any) -> None:
    torch = _torch()
    if not isinstance(actor, dict) or set(actor) != set(_ACTOR_SHAPES):
        raise ControlPreparationError("control preparation actor fields changed")
    for name, shape in _ACTOR_SHAPES.items():
        value = actor[name]
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape or value.dtype != torch.float32
            or value.device.type != "cpu" or value.requires_grad or value.grad is not None
            or not bool(torch.isfinite(value).all())
        ):
            raise ControlPreparationError(f"control preparation invalid CPU actor tensor: {name}")


def _optimizer_step_proof(initial: Any, final: Any, *, accepted: int) -> list[dict[str, Any]]:
    """Account for inherited versus previously absent parameters without assuming steps."""
    if type(accepted) is not int or not 0 <= accepted <= ATTEMPTS_PER_ROLE:
        raise ControlPreparationError("accepted optimizer attempts are not bounded")
    before, initial_ids = _optimizer_state(initial, "initial")
    after, final_ids = _optimizer_state(final, "final")
    if initial_ids != final_ids or state_digest(initial["param_groups"]) != state_digest(
        final["param_groups"]
    ):
        raise ControlPreparationError("Adam parameter mapping or settings changed")
    if set(after) != set(final_ids):
        raise ControlPreparationError("final Adam state is missing an actor parameter")
    proof = []
    for parameter_id, name in zip(initial_ids, _ACTOR_SHAPES, strict=True):
        old = before.get(parameter_id)
        old_step = None if old is None else _step(old["step"], "initial Adam step")
        new_step = _step(after[parameter_id]["step"], "final Adam step")
        if new_step != (0 if old_step is None else old_step) + accepted:
            raise ControlPreparationError(f"Adam accepted-step progression differs for {name}")
        proof.append({
            "parameter_id": parameter_id, "name": name,
            "initial_state_present": old is not None, "initial_step": old_step,
            "final_step": new_step,
        })
    return proof


def _compose_preparation(sources: PilotSources, result: RoleEngineResult) -> dict[str, Any]:
    capsule = result.capsule
    initial = sources.payload["learner"]["actor_optimizer"]
    preparation = {
        "schema_version": 1, "kind": PREPARATION_KIND, "diagnostic_only": True,
        "resume_eligible": False, "promotable": False,
        "source_pins": copy.deepcopy(SOURCE_PINS),
        "source_payload_sha256": SOURCE_PAYLOAD_SHA256,
        "control_capsule_sha256": EXPECTED_CONTROL_CAPSULE_SHA256,
        "control_capsule_payload_sha256": EXPECTED_CONTROL_CAPSULE_PAYLOAD_SHA256,
        "actor": copy.deepcopy(capsule["actor"]),
        "actor_optimizer": copy.deepcopy(result.actor_optimizer),
        "initial_actor_optimizer_sha256": state_digest(initial),
        "optimizer_parameter_steps": _optimizer_step_proof(
            initial, result.actor_optimizer, accepted=int(capsule["ledger"]["accepted"]),
        ),
        "recipe": {"role": "control", "pilot_settings": copy.deepcopy(PILOT_SETTINGS)},
        "ledger": copy.deepcopy(capsule["ledger"]),
        "metrics": copy.deepcopy(capsule["metrics"]),
        "teacher_proof": copy.deepcopy(capsule["teacher_proof"]),
        "preservation_proof": copy.deepcopy(capsule["preservation_proof"]),
        "private_draws_sha256": capsule["private_draws_sha256"],
    }
    preparation["integrity_sha256"] = state_digest(preparation)
    return preparation


def validate_control_preparation(preparation: dict[str, Any]) -> None:
    if not isinstance(preparation, dict) or set(preparation) != _KEYS:
        raise ControlPreparationError(
            "control preparation fields changed or production payload given")
    if (
        type(preparation["schema_version"]) is not int or preparation["schema_version"] != 1
        or preparation["kind"] != PREPARATION_KIND
        or preparation["diagnostic_only"] is not True
        or preparation["resume_eligible"] is not False or preparation["promotable"] is not False
    ):
        raise ControlPreparationError("control preparation is not quarantined")
    if (
        preparation["source_pins"] != SOURCE_PINS
        or preparation["source_payload_sha256"] != SOURCE_PAYLOAD_SHA256
        or preparation["control_capsule_sha256"] != EXPECTED_CONTROL_CAPSULE_SHA256
        or preparation["control_capsule_payload_sha256"] != EXPECTED_CONTROL_CAPSULE_PAYLOAD_SHA256
        or preparation["initial_actor_optimizer_sha256"] != EXPECTED_INITIAL_ACTOR_OPTIMIZER_SHA256
        or preparation["recipe"] != {"role": "control", "pilot_settings": PILOT_SETTINGS}
        or preparation["preservation_proof"] != PRESERVED_DIGESTS
        or preparation["private_draws_sha256"] != EXPECTED_PRIVATE_DRAWS_SHA256
    ):
        raise ControlPreparationError("control preparation source or recipe changed")
    _actor_state(preparation["actor"])
    if state_digest(preparation["actor"]) != EXPECTED_CONTROL_ACTOR_SHA256:
        raise ControlPreparationError("control preparation actor differs from published control")
    final, parameter_ids = _optimizer_state(preparation["actor_optimizer"], "final")
    if state_digest(preparation["actor_optimizer"]) != EXPECTED_ACTOR_OPTIMIZER_SHA256:
        raise ControlPreparationError("control preparation actual Adam state differs")
    expected_steps = [{
        "parameter_id": parameter_id, "name": name, "initial_state_present": False,
        "initial_step": None, "final_step": _step(final[parameter_id]["step"], "final Adam step"),
    } for parameter_id, name in zip(parameter_ids, _ACTOR_SHAPES, strict=True)]
    if preparation["optimizer_parameter_steps"] != expected_steps or any(
        item["final_step"] != ATTEMPTS_PER_ROLE for item in expected_steps
    ):
        raise ControlPreparationError("control preparation per-parameter step evidence changed")
    ledger = preparation["ledger"]
    if ledger != {
        "attempted": 50, "accepted": 50, "rolled_back": 0,
        "main_samples": 1400, "protected_samples": 200, "teacher_samples": 1600,
        "normal_updates_advanced": 0, "critic_updates": 0, "target_updates": 0,
        "alpha_updates": 0, "production_rng_advanced": False,
    } or any(type(value) is not int for key, value in ledger.items()
             if key != "production_rng_advanced") or ledger["production_rng_advanced"] is not False:
        raise ControlPreparationError("control preparation update ledger changed")
    if state_digest(preparation["metrics"]) != EXPECTED_METRICS_SHA256:
        raise ControlPreparationError("control preparation exact guarded metrics differ")
    unsigned = dict(preparation)
    integrity = unsigned.pop("integrity_sha256")
    if integrity != state_digest(unsigned):
        raise ControlPreparationError("control preparation integrity mismatch")
    if state_digest(preparation) != EXPECTED_PREPARATION_PAYLOAD_SHA256:
        raise ControlPreparationError("control preparation compiled payload mismatch")
    _finite(preparation)


def create_control_preparation(
    sources: PilotSources, *, control_capsule_path: Path,
) -> dict[str, Any]:
    """Reproduce only the published control; preserve caller RNG and all source state."""
    torch = _torch()
    if torch.cuda.is_initialized():
        raise ControlPreparationError("control preparation requires an uninitialized GPU runtime")
    python_before, numpy_before = random.getstate(), np.random.get_state()
    torch_before, threads_before = torch.random.get_rng_state().clone(), torch.get_num_threads()
    gradient_mode_before = torch.is_grad_enabled()
    payload_before = state_digest(sources.payload)
    teacher_before = state_digest((sources.teacher.observations, sources.teacher.requested_actions,
                                   sources.teacher.proof))
    try:
        if payload_before != SOURCE_PAYLOAD_SHA256:
            raise ControlPreparationError("control preparation source payload changed")
        _require_hash(sources.config_path, TARGET_CONFIG_SHA256)
        _require_hash(sources.bundle_path, BUNDLE_SHA256)
        published = load_actor_capsule(
            control_capsule_path, expected_sha256=EXPECTED_CONTROL_CAPSULE_SHA256,
        )
        if state_digest(published) != EXPECTED_CONTROL_CAPSULE_PAYLOAD_SHA256:
            raise ControlPreparationError("published control capsule payload changed")
        torch.set_num_threads(1)
        torch.set_grad_enabled(True)
        result = _run_role_engine(sources, "control")
        if state_digest(result.capsule) != state_digest(published):
            raise ControlPreparationError(
                "shared engine did not reproduce the exact control capsule")
        if state_digest(sources.payload) != payload_before or state_digest((
            sources.teacher.observations, sources.teacher.requested_actions, sources.teacher.proof,
        )) != teacher_before:
            raise ControlPreparationError("control preparation mutated source or teacher evidence")
        preparation = _compose_preparation(sources, result)
        validate_control_preparation(preparation)
        for path, expected in (
            (sources.config_path, TARGET_CONFIG_SHA256), (sources.bundle_path, BUNDLE_SHA256),
            (control_capsule_path, EXPECTED_CONTROL_CAPSULE_SHA256),
        ):
            _require_hash(path, expected)
        return preparation
    finally:
        random.setstate(python_before)
        np.random.set_state(numpy_before)
        torch.random.set_rng_state(torch_before)
        torch.set_num_threads(threads_before)
        torch.set_grad_enabled(gradient_mode_before)


def load_control_preparation(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Safe diagnostic readback only; never instantiate or resume a learner."""
    _require_hash(path, expected_sha256)
    try:
        payload = _torch().load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ControlPreparationError("control preparation safe decoding failed") from exc
    _require_hash(path, expected_sha256)
    if not isinstance(payload, dict):
        raise ControlPreparationError("control preparation must be an object")
    validate_control_preparation(payload)
    return payload


def save_control_preparation_exclusive(preparation: dict[str, Any], path: Path) -> str:
    """Publish one immutable diagnostic, with strict safe-loader readback and no overwrite."""
    validate_control_preparation(preparation)
    buffer = io.BytesIO()
    _torch().save(preparation, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise ControlPreparationError("short preparation write; unusable evidence retained")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    reloaded = load_control_preparation(path, expected_sha256=digest)
    if state_digest(reloaded) != state_digest(preparation):
        raise ControlPreparationError("control preparation changed during safe disk readback")
    return digest


def _validate_reference_control_capsule(capsule: dict[str, Any]) -> None:
    reference_pilot.validate_actor_capsule(
        capsule, expected_parent_sha256=reference_pilot.SOURCE_CHECKPOINT_SHA256,
        expected_parent_actor_sha256=reference_pilot.SOURCE_ACTOR_SHA256,
        expected_config_identity_sha256=reference_pilot.IDENTITY_SHA256,
    )
    if (
        capsule["role"] != "control"
        or state_digest(capsule) != EXPECTED_REFERENCE_CONTROL_CAPSULE_PAYLOAD_SHA256
        or state_digest(capsule["actor"]) != EXPECTED_REFERENCE_CONTROL_ACTOR_SHA256
        or capsule["final_actor_optimizer_sha256"]
        != EXPECTED_REFERENCE_CONTROL_ACTOR_OPTIMIZER_SHA256
    ):
        raise ControlPreparationError(
            "reference control differs from the byte-pinned winning capsule"
        )


def _verify_reference_source_pins(sources: reference_pilot.PilotSources) -> None:
    if type(sources) is not reference_pilot.PilotSources or (
        tuple(expected for _, expected in sources.pins) != (
            reference_pilot.SOURCE_CHECKPOINT_SHA256,
            reference_pilot.SOURCE_CONFIG_SHA256,
            reference_pilot.BUNDLE_SHA256,
        )
        or len({path.resolve() for path, _ in sources.pins}) != 3
    ):
        raise ControlPreparationError("reference preparation requires all three exact source pins")
    reference_pilot._verify_pins(sources.pins)


def validate_reference_control_preparation(preparation: dict[str, Any]) -> None:
    """Validate v2 alone; the historical teacher-control v1 recipe is never accepted."""
    if type(preparation) is not dict or set(preparation) != _REFERENCE_KEYS:
        raise ControlPreparationError("reference control preparation fields changed")
    expected_fields = {
        "schema_version": 2, "kind": REFERENCE_PREPARATION_KIND,
        "case": REFERENCE_PREPARATION_CASE, "diagnostic_only": True,
        "resume_eligible": False, "promotable": False,
        "source_pins": reference_pilot.SOURCE_PINS,
        "source_payload_sha256": reference_pilot.SOURCE_PAYLOAD_SHA256,
        "control_capsule_sha256": EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256,
        "control_capsule_payload_sha256": EXPECTED_REFERENCE_CONTROL_CAPSULE_PAYLOAD_SHA256,
    }
    for key, expected in expected_fields.items():
        if state_digest(preparation[key]) != state_digest(expected):
            raise ControlPreparationError(f"reference control preparation {key} changed")
    capsule = preparation["control_capsule"]
    _validate_reference_control_capsule(capsule)
    _actor_state(preparation["actor"])
    if state_digest(preparation["actor"]) != EXPECTED_REFERENCE_CONTROL_ACTOR_SHA256:
        raise ControlPreparationError("reference preparation actor is not the evaluated actor")
    initial, final = preparation["initial_actor_optimizer"], preparation["actor_optimizer"]
    _optimizer_state(initial, "reference initial")
    _optimizer_state(final, "reference final")
    if (
        state_digest(initial) != reference_pilot.SOURCE_ADAM_SHA256
        or state_digest(initial) != capsule["initial_actor_optimizer_sha256"]
        or state_digest(final) != EXPECTED_REFERENCE_CONTROL_ACTOR_OPTIMIZER_SHA256
        or state_digest(final) != capsule["final_actor_optimizer_sha256"]
    ):
        raise ControlPreparationError("reference preparation actual initial or final Adam differs")
    proof = _optimizer_step_proof(initial, final, accepted=capsule["ledger"]["accepted"])
    if state_digest(preparation["optimizer_parameter_steps"]) != state_digest(proof):
        raise ControlPreparationError("reference preparation inherited Adam progression changed")
    unsigned = dict(preparation)
    integrity = unsigned.pop("integrity_sha256")
    if integrity != state_digest(unsigned):
        raise ControlPreparationError("reference preparation integrity mismatch")
    _finite(preparation)


def create_reference_control_preparation(
    sources: reference_pilot.PilotSources, *, control_capsule_path: Path,
) -> dict[str, Any]:
    """Retain the exact winning control's real Adam; leave FULL397b and caller RNG intact.

    The fifty private actor attempts are separately recorded by the unchanged capsule.
    No normal learner counter, critic, replay, alpha, reference, freeze or production
    RNG is advanced here. This preparation is not itself a production checkpoint.
    """
    torch = _torch()
    gradient_mode_before = torch.is_grad_enabled()
    with reference_pilot._global_state():
        try:
            _verify_reference_source_pins(sources)
            reference_pilot._validate_payload(sources.payload)
            payload_before = state_digest(sources.payload)
            published = reference_pilot.load_actor_capsule(
                control_capsule_path, expected_sha256=EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256,
            )
            _validate_reference_control_capsule(published)
            torch.set_num_threads(1)
            torch.set_grad_enabled(True)
            result = reference_pilot._run_role_engine(sources, "control")
            if state_digest(result.capsule) != state_digest(published):
                raise ControlPreparationError(
                    "reference engine did not reproduce the exact capsule"
                )
            if state_digest(sources.payload) != payload_before:
                raise ControlPreparationError("reference preparation mutated the full source")
            preparation = {
                "schema_version": 2, "kind": REFERENCE_PREPARATION_KIND,
                "case": REFERENCE_PREPARATION_CASE, "diagnostic_only": True,
                "resume_eligible": False, "promotable": False,
                "source_pins": copy.deepcopy(reference_pilot.SOURCE_PINS),
                "source_payload_sha256": payload_before,
                "control_capsule_sha256": EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256,
                "control_capsule_payload_sha256": state_digest(published),
                "control_capsule": copy.deepcopy(result.capsule),
                "actor": copy.deepcopy(result.capsule["actor"]),
                "initial_actor_optimizer": copy.deepcopy(
                    sources.payload["learner"]["actor_optimizer"]
                ),
                "actor_optimizer": copy.deepcopy(result.actor_optimizer),
                "optimizer_parameter_steps": _optimizer_step_proof(
                    sources.payload["learner"]["actor_optimizer"], result.actor_optimizer,
                    accepted=published["ledger"]["accepted"],
                ),
            }
            preparation["integrity_sha256"] = state_digest(preparation)
            validate_reference_control_preparation(preparation)
            reference_pilot._validate_payload(sources.payload)
            _verify_reference_source_pins(sources)
            _require_hash(control_capsule_path, EXPECTED_REFERENCE_CONTROL_CAPSULE_SHA256)
            return preparation
        finally:
            torch.set_grad_enabled(gradient_mode_before)


def load_reference_control_preparation(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Decode only the byte-verified v2 preparation, without constructing a learner."""
    _require_hash(path, expected_sha256)
    try:
        payload = _torch().load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ControlPreparationError("reference preparation safe decoding failed") from exc
    _require_hash(path, expected_sha256)
    if not isinstance(payload, dict):
        raise ControlPreparationError("reference preparation must be an object")
    validate_reference_control_preparation(payload)
    return payload


def save_reference_control_preparation_exclusive(preparation: dict[str, Any], path: Path) -> str:
    """Fsync and safe-readback a new v2 preparation without replacing any prior artifact."""
    validate_reference_control_preparation(preparation)
    buffer = io.BytesIO()
    _torch().save(preparation, buffer)
    encoded = buffer.getvalue()
    with path.open("xb") as handle:
        if handle.write(encoded) != len(encoded):
            raise ControlPreparationError("short reference preparation write; evidence retained")
        handle.flush()
        os.fsync(handle.fileno())
    digest = hashlib.sha256(encoded).hexdigest()
    reloaded = load_reference_control_preparation(path, expected_sha256=digest)
    if state_digest(reloaded) != state_digest(preparation):
        raise ControlPreparationError("reference preparation changed during safe disk readback")
    return digest
