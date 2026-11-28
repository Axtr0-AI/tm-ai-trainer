"""Explicit split-prefix QR-SAC models and lossless initial state expansion.

This is not a migration checkpoint or a replay converter. The distinct envelope needs
separate source/lineage/replay admission by its consumer. Default learner construction
is untouched. Existing Adam steps are intentionally inherited: new zero moments share
the old parameter's step and are not equivalent to a fresh independent Adam parameter.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from tmrl_speedrun.algorithms.sac import SACLearner
from tmrl_speedrun.config import AlgorithmConfig, PolicyGuardConfig
from tmrl_speedrun.geometry_preview import GeometryPreviewSpec

MODEL_SCHEMA_VERSION = 1
MODEL_LAYOUT_ID = "split_prefix_geometry_preview_affine_v1"
STATE_EXPANSION_KIND = "geometry_preview_learner_state_expansion_v1"
AffineRole = Literal["actor", "critic"]

_ACTOR_NAMES = (
    "trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias",
    "steering_head.weight", "steering_head.bias", "pedal_logits.weight", "pedal_logits.bias",
    "joint_head.weight", "joint_head.bias",
)
_CRITIC_NAMES = tuple(f"q{critic}.{layer}.{field}" for critic in (1, 2)
                      for layer in (0, 2, 4) for field in ("weight", "bias"))
_LEARNER_KEYS = {
    "schema_version", "algorithm", "observation_dim", "action_dim", "seed", "updates", "config",
    "actor", "critic", "target_critic", "actor_optimizer", "critic_optimizer", "log_alpha",
    "alpha_optimizer", "numpy_random_state", "python_random_state", "torch_random_state",
    "policy_guard",
}


class GeometryPreviewModelError(ValueError):
    """The explicitly requested model layout/state cannot be proven compatible."""


def model_layout() -> dict[str, Any]:
    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "layout_id": MODEL_LAYOUT_ID,
        "legacy_observation_dim": 106,
        "observation_dim": 112,
        "preview_columns": [106, 112],
        "critic_action_dim": 5,
        "critic_action_columns": [112, 117],
        "legacy_affine": "contiguous_original_columns_then_separate_preview_affine",
        "parameter_registration": "single_wide_weight_and_bias_v1",
        "new_weight_and_moment_columns": "positive_zero",
        "adam_step_semantics": "inherited_single_parameter_step_not_fresh_coordinate_step",
    }


def _layout(spec: GeometryPreviewSpec) -> None:
    if type(spec) is not GeometryPreviewSpec or spec.legacy_dimension != 106 or (
        spec.dimension != 112 or spec.distances_m != (120.0, 180.0)
    ):
        raise GeometryPreviewModelError("model requires explicit legacy106 + CURRENT120/180 layout")


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and (
            left.device == right.device and left.shape == right.shape
        ) and bool(torch.equal(left.detach().contiguous().reshape(-1).view(torch.uint8),
                               right.detach().contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and left.dtype == right.dtype and (
            left.shape == right.shape and left.tobytes() == right.tobytes()
        )
    if isinstance(left, Mapping):
        return isinstance(right, Mapping) and left.keys() == right.keys() and all(
            _equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(
            _equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def _finite(value: Any) -> None:
    if isinstance(value, torch.Tensor):
        if value.is_complex() or (value.is_floating_point() and not bool(
            torch.isfinite(value).all().item()
        )):
            raise GeometryPreviewModelError("state contains non-finite or complex tensors")
    elif isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or not np.isfinite(value).all():
            raise GeometryPreviewModelError("state contains invalid numeric arrays")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise GeometryPreviewModelError("state contains non-finite scalars")
    elif isinstance(value, Mapping):
        for item in value.values():
            _finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _finite(item)


def _tensor(value: Any, shape: tuple[int, ...], name: str) -> None:
    if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or (
        tuple(value.shape) != shape or not bool(torch.isfinite(value).all().item())
    ):
        raise GeometryPreviewModelError(f"invalid float32 tensor {name}; expected {shape}")


def _models(state: Any, *, actor: bool, observation_dim: int) -> tuple[str, ...]:
    names = _ACTOR_NAMES if actor else _CRITIC_NAMES
    if not isinstance(state, Mapping) or set(state) != set(names):
        raise GeometryPreviewModelError("model parameter names/registration changed")
    shapes: tuple[tuple[int, ...], ...]
    if actor:
        shapes = ((64, observation_dim), (64,), (64, 64), (64,), (2, 64), (2,),
                  (4, 64), (4,), (1, 64), (1,))
    else:
        shapes = ((64, observation_dim + 5), (64,), (64, 64), (64,), (32, 64), (32,)) * 2
    for name, shape in zip(names, shapes, strict=True):
        _tensor(state[name], shape, name)
    return names


def _optimizer(state: Any, parameters: Mapping[str, Any], names: tuple[str, ...]) -> None:
    if not isinstance(state, Mapping) or set(state) != {"state", "param_groups"} or (
        type(state["param_groups"]) is not list or len(state["param_groups"]) != 1
    ):
        raise GeometryPreviewModelError("optimizer must retain the canonical single-group schema")
    group = state["param_groups"][0]
    if not isinstance(group, Mapping) or type(group.get("params")) is not list or (
        any(type(index) is not int for index in group["params"])
        or group["params"] != list(range(len(names))) or group.get("amsgrad") is not False
    ):
        raise GeometryPreviewModelError("optimizer parameter registration or Adam variant changed")
    for name in ("lr", "eps", "weight_decay"):
        value = group.get(name)
        if not isinstance(value, (int, float)) or type(value) not in {int, float}:
            raise GeometryPreviewModelError("optimizer numeric group settings are invalid")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value < 0 or (
            name != "weight_decay" and value == 0
        ):
            raise GeometryPreviewModelError("optimizer numeric group settings are invalid")
    betas = group.get("betas")
    if type(betas) is not tuple or len(betas) != 2 or any(
        type(value) is not float or not 0 <= value < 1 for value in betas
    ):
        raise GeometryPreviewModelError("optimizer beta settings are invalid")
    states = state["state"]
    if not isinstance(states, Mapping) or any(type(index) is not int for index in states) or (
        set(states) != set(range(len(names)))
    ):
        raise GeometryPreviewModelError("optimizer lacks complete inherited Adam states")
    for index, name in enumerate(names):
        item = states[index]
        if not isinstance(item, Mapping) or set(item) != {"step", "exp_avg", "exp_avg_sq"}:
            raise GeometryPreviewModelError("optimizer moment schema changed")
        _tensor(item["step"], (), "Adam step")
        step = float(item["step"].item())
        if step < 0 or not step.is_integer():
            raise GeometryPreviewModelError("Adam step must be an inherited nonnegative integer")
        for key in ("exp_avg", "exp_avg_sq"):
            _tensor(item[key], tuple(parameters[name].shape), f"{name}.{key}")
        if bool((item["exp_avg_sq"] < 0).any().item()):
            raise GeometryPreviewModelError("Adam second moments must be nonnegative")


def _state(
    state: Any, *, observation_dim: int, expected_config: AlgorithmConfig,
    expected_guard: PolicyGuardConfig,
) -> None:
    if not isinstance(state, Mapping) or set(state) != _LEARNER_KEYS:
        raise GeometryPreviewModelError("expected a complete learner-only state, never replay")
    if type(expected_config) is not AlgorithmConfig or (
        expected_config.name != "qrsac" or expected_config.critic_type != "quantile"
        or expected_config.num_quantiles != 32 or expected_config.num_critics != 2
        or expected_config.hidden_sizes != (64, 64) or expected_config.pedal_modes != 4
        or expected_config.hybrid_mode_distribution != "joint_residual_v1"
    ):
        raise GeometryPreviewModelError("expected the explicit 64x64 four-mode joint QR-SAC config")
    if type(expected_guard) is not PolicyGuardConfig:
        raise GeometryPreviewModelError("expected an explicit inherited policy guard")
    for key, expected in (("schema_version", 1), ("observation_dim", observation_dim),
                          ("action_dim", 3), ("algorithm", "qrsac")):
        if not _equal(state[key], expected):
            raise GeometryPreviewModelError(f"learner {key} mismatch")
    for key in ("seed", "updates"):
        if type(state[key]) is not int or state[key] < 0:
            raise GeometryPreviewModelError(f"learner {key} must be a nonnegative integer")
    if not _equal(state["config"], asdict(expected_config)):
        raise GeometryPreviewModelError("learner algorithm configuration mismatch")
    guard = state["policy_guard"]
    if not isinstance(guard, Mapping) or set(guard) != {
        "schema_version", "config", "reference_actor", "anchor_start_updates", "unfreeze_update",
        "last_kl",
    } or not _equal(guard["schema_version"], 1) or not _equal(
        guard["config"], asdict(expected_guard)
    ):
        raise GeometryPreviewModelError("inherited guard schema/config mismatch")
    for key in ("anchor_start_updates", "unfreeze_update"):
        if type(guard[key]) is not int or guard[key] < 0:
            raise GeometryPreviewModelError("inherited guard counters are invalid")
    if guard["unfreeze_update"] - guard["anchor_start_updates"] != (
        expected_guard.actor_freeze_updates
    ) or type(guard["last_kl"]) is not float or guard["last_kl"] < 0:
        raise GeometryPreviewModelError("inherited guard freeze/KL mismatch")
    _finite(state)
    actor_names = _models(state["actor"], actor=True, observation_dim=observation_dim)
    _models(guard["reference_actor"], actor=True, observation_dim=observation_dim)
    critic_names = _models(state["critic"], actor=False, observation_dim=observation_dim)
    _models(state["target_critic"], actor=False, observation_dim=observation_dim)
    _optimizer(state["actor_optimizer"], state["actor"], actor_names)
    _optimizer(state["critic_optimizer"], state["critic"], critic_names)
    _tensor(state["log_alpha"], (), "log_alpha")
    _optimizer(state["alpha_optimizer"], {"log_alpha": state["log_alpha"]}, ("log_alpha",))
    rng = state["torch_random_state"]
    if not isinstance(rng, torch.Tensor) or rng.dtype != torch.uint8 or rng.ndim != 1:
        raise GeometryPreviewModelError("invalid inherited torch RNG state")
    if type(state["python_random_state"]) is not tuple or (
        type(state["numpy_random_state"]) is not tuple or len(state["numpy_random_state"]) != 5
    ):
        raise GeometryPreviewModelError("invalid inherited Python/NumPy RNG state")
    try:
        random.Random(0).setstate(state["python_random_state"])
        np.random.RandomState(0).set_state(state["numpy_random_state"])
        torch.Generator(device="cpu").set_state(rng.detach().cpu())
    except (TypeError, ValueError, RuntimeError, OverflowError, IndexError) as exc:
        raise GeometryPreviewModelError("invalid inherited RNG stream contents") from exc


def _map_weight(value: Any, *, critic: bool, inverse: bool = False) -> Any:
    if inverse:
        zeros = value.new_zeros((value.shape[0], 6))
        if not _equal(value[:, 106:112], zeros):
            raise GeometryPreviewModelError("inverse requires exact initial zero preview columns")
        return torch.cat((value[:, :106], value[:, 112:]), dim=1).clone()
    zeros = value.new_zeros((value.shape[0], 6))
    return torch.cat((value[:, :106], zeros, value[:, 106:] if critic else value[:, 0:0]), dim=1)


def _map_state(state: Mapping[str, Any], *, inverse: bool) -> dict[str, Any]:
    result: dict[str, Any] = copy.deepcopy(dict(state))
    for section, keys in (("actor", ("trunk.0.weight",)),
                          ("critic", ("q1.0.weight", "q2.0.weight")),
                          ("target_critic", ("q1.0.weight", "q2.0.weight"))):
        for key in keys:
            result[section][key] = _map_weight(result[section][key], critic=section != "actor",
                                               inverse=inverse)
    reference = result["policy_guard"]["reference_actor"]
    reference["trunk.0.weight"] = _map_weight(reference["trunk.0.weight"], critic=False,
                                              inverse=inverse)
    # IDs come from the model's canonical registration, never dictionary iteration order.
    for optimizer, ids in (("actor_optimizer", (0,)), ("critic_optimizer", (0, 6))):
        for index in ids:
            for moment in ("exp_avg", "exp_avg_sq"):
                item = result[optimizer]["state"][index]
                item[moment] = _map_weight(item[moment], critic=optimizer == "critic_optimizer",
                                          inverse=inverse)
    result["observation_dim"] = 106 if inverse else 112
    return result


def expand_geometry_preview_learner_state(
    source: Mapping[str, Any], *, preview_spec: GeometryPreviewSpec,
    expected_config: AlgorithmConfig, expected_guard: PolicyGuardConfig,
) -> dict[str, Any]:
    """Return a distinct expansion envelope, without changing source/RNG/other state."""

    _layout(preview_spec)
    _state(
        source, observation_dim=106, expected_config=expected_config, expected_guard=expected_guard
    )
    return {
        "schema_version": MODEL_SCHEMA_VERSION,
        "kind": STATE_EXPANSION_KIND,
        "model_layout": model_layout(),
        "observation_layout": preview_spec.layout_identity(),
        "learner_state": _map_state(source, inverse=False),
    }


def inverse_geometry_preview_learner_state(
    expanded: Mapping[str, Any], *, preview_spec: GeometryPreviewSpec,
    expected_config: AlgorithmConfig, expected_guard: PolicyGuardConfig,
) -> dict[str, Any]:
    """Recover only an initial zero-column source; never erase learned preview state."""

    _layout(preview_spec)
    if not isinstance(expanded, Mapping) or set(expanded) != {
        "schema_version", "kind", "model_layout", "observation_layout", "learner_state",
    } or not _equal(expanded["schema_version"], MODEL_SCHEMA_VERSION) or (
        not _equal(expanded["kind"], STATE_EXPANSION_KIND)
        or not _equal(expanded["model_layout"], model_layout())
        or not _equal(expanded["observation_layout"], preview_spec.layout_identity())
    ):
        raise GeometryPreviewModelError("expansion envelope schema/layout mismatch")
    _state(expanded["learner_state"], observation_dim=112, expected_config=expected_config,
           expected_guard=expected_guard)
    result = _map_state(expanded["learner_state"], inverse=True)
    _state(
        result, observation_dim=106, expected_config=expected_config, expected_guard=expected_guard
    )
    return result


def verify_geometry_preview_state_expansion(
    source: Mapping[str, Any], expanded: Mapping[str, Any], *, preview_spec: GeometryPreviewSpec,
    expected_config: AlgorithmConfig, expected_guard: PolicyGuardConfig,
) -> None:
    restored = inverse_geometry_preview_learner_state(
        expanded, preview_spec=preview_spec, expected_config=expected_config,
        expected_guard=expected_guard,
    )
    if not _equal(source, restored):
        raise GeometryPreviewModelError("inverse expansion does not reproduce every source value")


class SplitPrefixAffine(nn.Module):
    """One registered wide parameter, source-shaped affine plus trainable preview term."""

    weight: nn.Parameter
    bias: nn.Parameter
    in_features: int
    out_features: int
    role: AffineRole
    schema_version: int

    def __init__(self, linear: Any, *, role: AffineRole, schema_version: int = 1) -> None:
        super().__init__()
        if type(schema_version) is not int or schema_version != MODEL_SCHEMA_VERSION or (
            type(role) is not str or role not in {"actor", "critic"}
        ):
            raise GeometryPreviewModelError("split affine schema/role mismatch")
        width = 112 if role == "actor" else 117
        if type(linear) is not nn.Linear or linear.in_features != width or (
            linear.out_features != 64 or set(linear._parameters) != {"weight", "bias"}
            or linear._buffers or linear._modules or linear._forward_hooks
            or linear._forward_pre_hooks or linear._backward_hooks or linear._backward_pre_hooks
            or linear._state_dict_hooks or linear._load_state_dict_pre_hooks
            or not isinstance(linear.weight, nn.Parameter)
            or not isinstance(linear.bias, nn.Parameter)
            or linear.weight.device != linear.bias.device
        ):
            raise GeometryPreviewModelError("split affine requires the canonical new wide Linear")
        _tensor(linear.weight, (64, width), "wide weight")
        _tensor(linear.bias, (64,), "wide bias")
        self.in_features = width
        self.out_features = 64
        self.role = role
        self.schema_version = schema_version
        self.register_parameter("weight", linear.weight)
        self.register_parameter("bias", linear.bias)
        self.train(linear.training)

    @classmethod
    def from_linear(
        cls, linear: Any, *, role: AffineRole, schema_version: int = 1
    ) -> SplitPrefixAffine:
        return cls(linear, role=role, schema_version=schema_version)

    def forward(self, inputs: Any) -> Any:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2 or (
            inputs.shape[1] != self.in_features or inputs.dtype != self.weight.dtype
            or inputs.device != self.weight.device
        ):
            raise GeometryPreviewModelError("split affine input shape/dtype/device mismatch")
        if self.role == "critic":
            old_inputs = torch.cat((inputs[:, :106], inputs[:, 112:117]), dim=1).contiguous()
            old_weight = torch.cat(
                (self.weight[:, :106], self.weight[:, 112:117]), dim=1
            ).contiguous()
        else:
            old_inputs = inputs[:, :106].contiguous()
            old_weight = self.weight[:, :106].contiguous()
        legacy = functional.linear(old_inputs, old_weight, self.bias)
        preview = functional.linear(inputs[:, 106:112].contiguous(),
                                    self.weight[:, 106:112].contiguous(), None)
        return legacy + preview


def install_geometry_preview_adapters(
    learner: SACLearner, *, preview_spec: GeometryPreviewSpec, schema_version: int = 1,
    layout_id: str = MODEL_LAYOUT_ID,
) -> None:
    """Opt-in transactional installation, retaining every Parameter/optimizer reference."""

    _layout(preview_spec)
    if type(schema_version) is not int or schema_version != MODEL_SCHEMA_VERSION or (
        type(layout_id) is not str or layout_id != MODEL_LAYOUT_ID
    ) or not isinstance(learner, SACLearner) or learner.observation_dim != 112 or (
        learner.action_dim != 3 or learner.critic_action_dim != 5
        or learner.reference_actor is None or learner.policy_guard is None
    ):
        raise GeometryPreviewModelError(
            "adapter installation requires explicit new112 guarded QR-SAC"
        )
    for module, names, optimizer in ((learner.actor, _ACTOR_NAMES, learner.actor_optimizer),
                                     (learner.critic, _CRITIC_NAMES, learner.critic_optimizer)):
        registered = list(module.named_parameters())
        if tuple(name for name, _ in registered) != names or len(optimizer.param_groups) != 1 or (
            len(optimizer.param_groups[0]["params"]) != len(registered)
        ) or any(parameter is not expected for (_, parameter), expected in zip(
            registered, optimizer.param_groups[0]["params"], strict=True
        )):
            raise GeometryPreviewModelError(
                "live optimizer references do not match model registration"
            )
    if len(learner.alpha_optimizer.param_groups) != 1 or (
        len(learner.alpha_optimizer.param_groups[0]["params"]) != 1
        or learner.alpha_optimizer.param_groups[0]["params"][0] is not learner.log_alpha
        or learner.log_alpha.requires_grad is not True
    ):
        raise GeometryPreviewModelError("live alpha optimizer references changed")
    if tuple(name for name, _ in learner.reference_actor.named_parameters()) != _ACTOR_NAMES or (
        tuple(name for name, _ in learner.target_critic.named_parameters()) != _CRITIC_NAMES
    ):
        raise GeometryPreviewModelError("reference/target parameter registration changed")
    identities: set[int] = set()
    for module, trainable in ((learner.actor, True), (learner.critic, True),
                              (learner.reference_actor, False), (learner.target_critic, False)):
        for parameter in module.parameters():
            if id(parameter) in identities or parameter.requires_grad is not trainable:
                raise GeometryPreviewModelError(
                    "model parameter aliasing or gradient flags changed"
                )
            identities.add(id(parameter))
    try:
        state = learner.state_dict()
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise GeometryPreviewModelError("live learner state cannot be validated") from exc
    _state(state, observation_dim=112, expected_config=learner.config,
           expected_guard=learner.policy_guard)
    slots: list[tuple[Any, AffineRole]] = [
        (learner.actor.trunk, "actor"), (learner.reference_actor.trunk, "actor"),
        (learner.critic.q1, "critic"), (learner.critic.q2, "critic"),
        (learner.target_critic.q1, "critic"), (learner.target_critic.q2, "critic"),
    ]
    replacements = [(parent, parent[0], SplitPrefixAffine.from_linear(parent[0], role=role))
                    for parent, role in slots]
    if any(type(parent) is not nn.Sequential for parent, _, _ in replacements):
        raise GeometryPreviewModelError("split affine parent must be a canonical Sequential")
    try:
        for parent, _, replacement in replacements:
            parent[0] = replacement
    except Exception:
        for parent, original, _ in replacements:
            parent._modules["0"] = original
        raise
