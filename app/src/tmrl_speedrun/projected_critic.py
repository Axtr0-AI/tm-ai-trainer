"""Isolated, version-bound native-action projection for twin hybrid critics.

Policy actions and replay remain requested commands. Only the critic's input
steering is canonicalized using the named previous executed software steering.
This module has no production hooks and imports Torch only when called.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_SPEC_KIND = "tmrl_native_requested_steering_projection_v1"
_BINDING_KIND = "tmrl_projected_action_critic_state_v1"
_PREVIOUS_NAME = "now/previous_steering"
_SPEC_FIELDS = {
    "schema_version",
    "kind",
    "action_semantics",
    "observation_names",
    "observation_names_sha256",
    "observation_dim",
    "previous_steering_name",
    "previous_steering_index",
    "steering_rate_per_s",
    "frequency_hz",
    "pedal_modes",
    "critic_action_dim",
}


class CriticProjectionError(ValueError):
    """Projection or checkpoint metadata is unverified or incompatible."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("projected critics require the optional Torch dependency") from error
    return torch


def _positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CriticProjectionError(f"{name} must be finite and positive")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise CriticProjectionError(f"{name} must be finite and positive")
    return result


@dataclass(frozen=True, slots=True)
class CriticActionProjectionSpec:
    """Immutable identity, including the complete observation-name ordering."""

    observation_names: tuple[str, ...]
    previous_steering_index: int
    steering_rate_per_s: float
    frequency_hz: float
    pedal_modes: int = 4
    schema_version: int = 1
    kind: str = _SPEC_KIND
    action_semantics: str = "requested_command_v2"
    previous_steering_name: str = _PREVIOUS_NAME

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise CriticProjectionError("unsupported projection schema version")
        if self.kind != _SPEC_KIND or self.action_semantics != "requested_command_v2":
            raise CriticProjectionError("unsupported requested-command projection semantics")
        names = self.observation_names
        if (
            not isinstance(names, tuple)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise CriticProjectionError(
                "observation names must be a nonempty unique immutable tuple"
            )
        if (
            self.previous_steering_name != _PREVIOUS_NAME
            or names.count(_PREVIOUS_NAME) != 1
            or type(self.previous_steering_index) is not int
            or not 0 <= self.previous_steering_index < len(names)
            or names[self.previous_steering_index] != _PREVIOUS_NAME
        ):
            raise CriticProjectionError(
                "previous steering index must resolve its exact named coordinate"
            )
        if type(self.pedal_modes) is not int or self.pedal_modes not in (3, 4):
            raise CriticProjectionError(
                "projected hybrid critic requires three or four pedal modes"
            )
        object.__setattr__(
            self, "steering_rate_per_s", _positive(self.steering_rate_per_s, "steering_rate_per_s")
        )
        object.__setattr__(self, "frequency_hz", _positive(self.frequency_hz, "frequency_hz"))
        if not math.isfinite(self.nominal_delta) or self.nominal_delta <= 0.0:
            raise CriticProjectionError("nominal projection delta must be finite and positive")

    @property
    def observation_dim(self) -> int:
        return len(self.observation_names)

    @property
    def critic_action_dim(self) -> int:
        return 1 + self.pedal_modes

    @property
    def nominal_delta(self) -> float:
        return self.steering_rate_per_s / self.frequency_hz

    @property
    def observation_names_sha256(self) -> str:
        encoded = json.dumps(
            list(self.observation_names), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_observation_names(
        cls,
        names: Sequence[str],
        *,
        steering_rate_per_s: float,
        frequency_hz: float,
        pedal_modes: int = 4,
    ) -> CriticActionProjectionSpec:
        if isinstance(names, (str, bytes)):
            raise CriticProjectionError("observation names must be a sequence, not text")
        immutable = tuple(names)
        if immutable.count(_PREVIOUS_NAME) != 1:
            raise CriticProjectionError("previous steering name must occur exactly once")
        return cls(
            immutable,
            immutable.index(_PREVIOUS_NAME),
            steering_rate_per_s,
            frequency_hz,
            pedal_modes=pedal_modes,
        )

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "action_semantics": self.action_semantics,
            "observation_names": list(self.observation_names),
            "observation_names_sha256": self.observation_names_sha256,
            "observation_dim": self.observation_dim,
            "previous_steering_name": self.previous_steering_name,
            "previous_steering_index": self.previous_steering_index,
            "steering_rate_per_s": self.steering_rate_per_s,
            "frequency_hz": self.frequency_hz,
            "pedal_modes": self.pedal_modes,
            "critic_action_dim": self.critic_action_dim,
        }

    @classmethod
    def from_state_dict(cls, state: Any) -> CriticActionProjectionSpec:
        if not isinstance(state, dict) or set(state) != _SPEC_FIELDS:
            raise CriticProjectionError("projection descriptor fields differ")
        if not isinstance(state["observation_names"], list):
            raise CriticProjectionError("serialized observation names must be a list")
        spec = cls(
            tuple(state["observation_names"]),
            state["previous_steering_index"],
            state["steering_rate_per_s"],
            state["frequency_hz"],
            pedal_modes=state["pedal_modes"],
            schema_version=state["schema_version"],
            kind=state["kind"],
            action_semantics=state["action_semantics"],
            previous_steering_name=state["previous_steering_name"],
        )
        if (
            type(state["observation_dim"]) is not int
            or type(state["critic_action_dim"]) is not int
            or state != spec.to_state_dict()
        ):
            raise CriticProjectionError("projection descriptor dimensions or names hash differ")
        return spec


def project_critic_action_features(
    observations: Any,
    requested_features: Any,
    spec: CriticActionProjectionSpec,
) -> Any:
    """Differentiable native nominal-period projection; pedal features stay exact.

    PyTorch's clamp derivative is one at a clipping boundary and zero strictly
    outside it. Only float32/float64 tensors with matching device and dtype are
    admitted. Requested steering is clipped just as the native action limiter is.
    """

    if not isinstance(spec, CriticActionProjectionSpec):
        raise CriticProjectionError("an explicit validated projection descriptor is required")
    torch = _torch()
    if (
        not torch.is_tensor(observations)
        or not torch.is_tensor(requested_features)
        or observations.ndim != 2
        or requested_features.ndim != 2
        or observations.shape[0] <= 0
        or observations.shape != (requested_features.shape[0], spec.observation_dim)
        or requested_features.shape[1] != spec.critic_action_dim
    ):
        raise CriticProjectionError(
            "critic projection expects matching nonempty [batch,dim] tensors"
        )
    if (
        observations.dtype not in (torch.float32, torch.float64)
        or requested_features.dtype != observations.dtype
        or requested_features.device != observations.device
    ):
        raise CriticProjectionError(
            "critic projection requires matching float32/float64 dtype and device"
        )
    if not bool(torch.isfinite(observations).all().item()) or not bool(
        torch.isfinite(requested_features).all().item()
    ):
        raise CriticProjectionError("non-finite critic projection input")
    previous = observations[:, spec.previous_steering_index : spec.previous_steering_index + 1]
    if bool((previous.abs() > 1.0).any().item()):
        raise CriticProjectionError("previous executed steering must be in [-1,1]")
    pedals = requested_features[:, 1:]
    if not bool(((pedals == 0.0) | (pedals == 1.0)).all().item()) or not bool(
        (pedals.sum(dim=1) == 1.0).all().item()
    ):
        raise CriticProjectionError("hybrid critic pedal features must be exact one-hot modes")
    requested = requested_features[:, :1].clamp(-1.0, 1.0)
    projected = (
        previous + (requested - previous).clamp(-spec.nominal_delta, spec.nominal_delta)
    ).clamp(-1.0, 1.0)
    return torch.cat((projected, pedals), dim=1)


def _binding(spec: CriticActionProjectionSpec) -> dict[str, Any]:
    return {"schema_version": 1, "kind": _BINDING_KIND, "projection_spec": spec.to_state_dict()}


def _validate_binding(state: Any, spec: CriticActionProjectionSpec) -> None:
    if (
        not isinstance(state, dict)
        or set(state) != {"schema_version", "kind", "projection_spec"}
        or type(state["schema_version"]) is not int
        or state["schema_version"] != 1
        or state["kind"] != _BINDING_KIND
    ):
        raise CriticProjectionError("projected critic state binding is missing or unversioned")
    decoded = CriticActionProjectionSpec.from_state_dict(state["projection_spec"])
    if decoded != spec:
        raise CriticProjectionError("projected critic descriptor mismatch")


def _validate_nested_bindings(module: Any, state: Mapping[str, Any]) -> None:
    found = False
    for name, child in module.named_modules():
        spec = getattr(child, "_tmrl_projection_spec", None)
        if isinstance(spec, CriticActionProjectionSpec):
            found = True
            prefix = f"{name}." if name else ""
            _validate_binding(state.get(prefix + "_extra_state"), spec)
            actual = {key[len(prefix) :] for key in state if key.startswith(prefix)}
            if actual != set(child.state_dict()):
                raise CriticProjectionError(
                    "projected critic state must be complete and version-bound"
                )
    if not found:
        raise CriticProjectionError(
            "safe projected-state loader requires at least one projected critic"
        )


def _validate_state_before_load(module: Any, state: Any, *, strict: bool) -> None:
    if not isinstance(state, Mapping):
        raise CriticProjectionError("projected critic state must be a mapping")
    _validate_nested_bindings(module, state)
    expected = module.state_dict()
    if strict and set(state) != set(expected):
        raise CriticProjectionError("projected critic checkpoint keys differ")
    torch = _torch()
    for key in set(state).intersection(expected):
        if torch.is_tensor(expected[key]):
            value = state[key]
            if (
                not torch.is_tensor(value)
                or value.shape != expected[key].shape
                or value.dtype != expected[key].dtype
                or value.layout != expected[key].layout
                or not bool(torch.isfinite(value).all().item())
            ):
                raise CriticProjectionError(f"incompatible or non-finite critic tensor: {key}")


def load_projected_critic_state(
    module: Any,
    state: Mapping[str, Any],
    *,
    strict: bool = True,
    assign: bool = False,
) -> Any:
    """Preflight every nested binding before any parent/sibling tensor can change.

    Direct generic parent ``load_state_dict`` still rejects an invalid descendant
    binding before that projected critic's parameters change, but Torch may already
    have loaded unrelated earlier siblings. Use this function for parent loading.
    """

    torch = _torch()
    if not isinstance(module, torch.nn.Module):
        raise CriticProjectionError("projected state target must be a Torch module")
    _validate_state_before_load(module, state, strict=strict)
    snapshots = [
        (
            child,
            dict(child._parameters),
            dict(child._buffers),
            {
                key: value.detach().clone()
                for key, value in child._parameters.items()
                if value is not None
            },
            {
                key: value.detach().clone()
                for key, value in child._buffers.items()
                if value is not None
            },
        )
        for child in module.modules()
    ]
    try:
        # Bypass the wrapper's transactional load_state_dict override while
        # retaining descendant hooks under tensor/registration rollback.
        return torch.nn.Module.load_state_dict(module, state, strict=strict, assign=assign)
    except BaseException:
        with torch.no_grad():
            for child, parameters, buffers, parameter_values, buffer_values in snapshots:
                child._parameters.clear()
                child._parameters.update(parameters)
                child._buffers.clear()
                child._buffers.update(buffers)
                for key, value in parameter_values.items():
                    child._parameters[key].copy_(value)
                for key, value in buffer_values.items():
                    child._buffers[key].copy_(value)
        raise


def _validate_critic_inputs(critic: Any, spec: CriticActionProjectionSpec) -> None:
    torch = _torch()
    if not isinstance(critic, torch.nn.Module):
        raise CriticProjectionError("wrapped critic must be a Torch module")
    if hasattr(critic, "_tmrl_projection_spec"):
        raise CriticProjectionError("a critic cannot silently be projected twice")
    expected = spec.observation_dim + spec.critic_action_dim
    if any(
        not bool(torch.isfinite(value).all().item())
        for value in critic.state_dict().values()
        if torch.is_tensor(value)
    ):
        raise CriticProjectionError("raw critic state contains non-finite values")
    for branch in ("q1", "q2"):
        network = getattr(critic, branch, None)
        if not isinstance(network, torch.nn.Module):
            raise CriticProjectionError("projected wrapper requires explicit q1/q2 twin branches")
        first = next(
            (layer for layer in network.modules() if isinstance(layer, torch.nn.Linear)), None
        )
        if first is None or first.in_features != expected:
            raise CriticProjectionError(
                "raw twin critic input dimensions do not match projection spec"
            )


def create_projected_action_critic(critic: Any, spec: CriticActionProjectionSpec) -> Any:
    """Create an actual lazy-imported ``nn.Module`` with mandatory version binding.

    The supplied raw twin critic is registered, not copied or reinitialized. This
    factory does not construct an optimizer or perform a network forward. Serialize
    its versioned ``state_dict``, not the locally defined Python module object.
    """

    if not isinstance(spec, CriticActionProjectionSpec):
        raise CriticProjectionError("an explicit validated projection descriptor is required")
    _validate_critic_inputs(critic, spec)
    torch = _torch()
    nn = torch.nn

    class ProjectedActionCritic(nn.Module):  # type: ignore[name-defined, misc]
        def __init__(self) -> None:
            super().__init__()
            self.critic = critic

        @property
        def _tmrl_projection_spec(self) -> CriticActionProjectionSpec:
            return spec

        @property
        def projection_spec(self) -> CriticActionProjectionSpec:
            return spec

        def forward(self, observations: Any, requested_features: Any) -> Any:
            outputs = self.critic(
                observations, project_critic_action_features(observations, requested_features, spec)
            )
            if (
                not isinstance(outputs, tuple)
                or len(outputs) != 2
                or any(
                    not torch.is_tensor(value)
                    or value.ndim != 2
                    or value.shape[0] != observations.shape[0]
                    or value.shape[1] <= 0
                    or value.dtype != observations.dtype
                    or value.device != observations.device
                    or not bool(torch.isfinite(value).all().item())
                    for value in outputs
                )
                or outputs[0].shape != outputs[1].shape
            ):
                raise CriticProjectionError(
                    "wrapped twin critic returned invalid or non-finite Q tensors"
                )
            return outputs

        def get_extra_state(self) -> dict[str, Any]:
            return copy.deepcopy(_binding(spec))

        def set_extra_state(self, state: Any) -> None:
            _validate_binding(state, spec)

        def _load_from_state_dict(
            self,
            state_dict: Any,
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: Any,
            unexpected_keys: Any,
            error_msgs: Any,
        ) -> None:
            # Raise, rather than merely appending an error: Torch otherwise continues
            # traversing children and can mutate weights before returning its error.
            _validate_binding(state_dict.get(prefix + "_extra_state"), spec)
            scoped = {
                key[len(prefix) :]: value
                for key, value in state_dict.items()
                if key.startswith(prefix)
            }
            _validate_state_before_load(self, scoped, strict=True)
            super()._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                strict,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )

        def load_state_dict(
            self, state_dict: Any, strict: bool = True, assign: bool = False
        ) -> Any:
            return load_projected_critic_state(self, state_dict, strict=strict, assign=assign)

    return ProjectedActionCritic()
