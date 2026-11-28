"""Explicit post-load distributed QR-SAC architecture admission, never width inference.

Only the authenticated ProjectConfig selector authorizes this layout. This helper does
not authorize a migration, resume source, replay conversion, or freeze restart. Strict
state loading must happen first. The disabled path imports no model adapter or PyTorch
and reads no geometry; it rejects an already positively known split architecture.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.geometry_preview import GeometryPreviewSpec
from tmrl_speedrun.geometry_preview_observation import GeometryPreviewObservationBuilder
from tmrl_speedrun.observation_factory import make_observation_builder
from tmrl_speedrun.progress import Centerline

if TYPE_CHECKING:
    from tmrl_speedrun.algorithms.sac import SACLearner


class GeometryPreviewLearnerRuntimeError(ValueError):
    """An explicit configuration and loaded model architecture do not agree."""


def _roots(learner: Any) -> tuple[Any, ...]:
    return tuple(getattr(learner, name, None) for name in (
        "actor", "reference_actor", "critic", "target_critic",
    ))


def _has_known_split(learner: Any) -> bool:
    module = sys.modules.get("tmrl_speedrun.geometry_preview_models")
    adapter = None if module is None else getattr(module, "SplitPrefixAffine", None)
    if not isinstance(adapter, type):
        return False
    for root in _roots(learner):
        modules = getattr(root, "modules", None)
        if callable(modules) and any(isinstance(child, adapter) for child in modules()):
            return True
    return False


def _spec(config: ProjectConfig, centerline: Centerline | None) -> GeometryPreviewSpec | None:
    selector = config.observation.geometry_preview
    if selector == "disabled":
        return None
    if selector not in {"zero_control_v1", "geometry_treatment_v1"}:
        raise GeometryPreviewLearnerRuntimeError("unsupported explicit geometry preview selector")
    geometry = centerline if centerline is not None else Centerline.from_csv(
        config.progress.centerline_path
    )
    builder = make_observation_builder(config.observation, geometry)
    if not isinstance(builder, GeometryPreviewObservationBuilder):
        raise GeometryPreviewLearnerRuntimeError(
            "enabled preview factory returned a legacy builder"
        )
    return builder.preview_spec


def _slots(learner: Any) -> tuple[tuple[Any, str, int], ...]:
    try:
        return (
            (learner.actor.trunk[0], "actor", 112),
            (learner.reference_actor.trunk[0], "actor", 112),
            (learner.critic.q1[0], "critic", 117), (learner.critic.q2[0], "critic", 117),
            (learner.target_critic.q1[0], "critic", 117),
            (learner.target_critic.q2[0], "critic", 117),
        )
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise GeometryPreviewLearnerRuntimeError(
            "enabled preview requires all six loaded modules"
        ) from exc


def _verify(learner: SACLearner, config: ProjectConfig, spec: GeometryPreviewSpec) -> None:
    from tmrl_speedrun.geometry_preview_models import MODEL_SCHEMA_VERSION, SplitPrefixAffine

    if learner.config != config.algorithm or learner.policy_guard != config.policy_guard or (
        learner.observation_dim != spec.dimension or learner.action_dim != 3
        or learner.critic_action_dim != 5 or learner.reference_actor is None
    ):
        raise GeometryPreviewLearnerRuntimeError("loaded learner config/guard/dimensions disagree")
    torch = learner.torch
    for layer, role, width in _slots(learner):
        if type(layer) is not SplitPrefixAffine or type(layer.schema_version) is not int or (
            type(layer.role) is not str or type(layer.in_features) is not int
            or type(layer.out_features) is not int
            or layer.schema_version != MODEL_SCHEMA_VERSION or layer.role != role
            or layer.in_features != width or layer.out_features != 64
            or set(layer._parameters) != {"weight", "bias"} or layer._modules or layer._buffers
            or not isinstance(layer.weight, torch.nn.Parameter)
            or not isinstance(layer.bias, torch.nn.Parameter)
            or tuple(layer.weight.shape) != (64, width) or tuple(layer.bias.shape) != (64,)
            or layer.weight.dtype != torch.float32 or layer.bias.dtype != torch.float32
            or layer.weight.device != layer.bias.device
            or not bool(torch.isfinite(layer.weight).all().item())
            or not bool(torch.isfinite(layer.bias).all().item())
        ):
            raise GeometryPreviewLearnerRuntimeError(
                "enabled preview architecture is missing or invalid"
            )
    identities: set[int] = set()
    for model, trainable in ((learner.actor, True), (learner.critic, True),
                             (learner.reference_actor, False), (learner.target_critic, False)):
        for parameter in model.parameters():
            if id(parameter) in identities or parameter.requires_grad is not trainable:
                raise GeometryPreviewLearnerRuntimeError(
                    "loaded model aliasing/gradient flags disagree"
                )
            identities.add(id(parameter))
    for model, optimizer in ((learner.actor, learner.actor_optimizer),
                             (learner.critic, learner.critic_optimizer)):
        parameters = list(model.parameters())
        if len(optimizer.param_groups) != 1 or (
            len(optimizer.param_groups[0]["params"]) != len(parameters)
        ) or any(actual is not expected for actual, expected in zip(
            parameters, optimizer.param_groups[0]["params"], strict=True
        )):
            raise GeometryPreviewLearnerRuntimeError(
                "loaded optimizer parameter references disagree"
            )
    if len(learner.alpha_optimizer.param_groups) != 1 or (
        len(learner.alpha_optimizer.param_groups[0]["params"]) != 1
        or learner.alpha_optimizer.param_groups[0]["params"][0] is not learner.log_alpha
    ):
        raise GeometryPreviewLearnerRuntimeError("loaded temperature optimizer references disagree")


def require_geometry_preview_learner_runtime(
    learner: SACLearner, config: ProjectConfig, *, centerline: Centerline | None = None,
) -> GeometryPreviewSpec | None:
    """Verify before a core can publish; disabled never means inferred dense112 admission."""

    spec = _spec(config, centerline)
    if spec is None:
        if _has_known_split(learner):
            raise GeometryPreviewLearnerRuntimeError(
                "split architecture requires an explicit selector"
            )
        return None
    _verify(learner, config, spec)
    return spec


def install_geometry_preview_learner_runtime(
    learner: SACLearner, config: ProjectConfig, *, centerline: Centerline | None = None,
) -> GeometryPreviewSpec | None:
    """After strict full-state load, install or verify without reconfiguring any guard/state."""

    spec = _spec(config, centerline)
    if spec is None:
        return require_geometry_preview_learner_runtime(learner, config, centerline=centerline)
    if learner.config != config.algorithm or learner.policy_guard != config.policy_guard or (
        learner.observation_dim != 112
    ):
        raise GeometryPreviewLearnerRuntimeError(
            "loaded learner differs from explicit preview config"
        )
    from tmrl_speedrun.geometry_preview_models import (
        GeometryPreviewModelError,
        SplitPrefixAffine,
        install_geometry_preview_adapters,
    )

    slots = _slots(learner)
    installed = sum(type(layer) is SplitPrefixAffine for layer, _, _ in slots)
    if installed not in {0, 6}:
        raise GeometryPreviewLearnerRuntimeError("partial split architecture is never admissible")
    if installed == 0:
        try:
            install_geometry_preview_adapters(learner, preview_spec=spec)
        except GeometryPreviewModelError as exc:
            raise GeometryPreviewLearnerRuntimeError(
                f"preview state installation failed: {exc}"
            ) from exc
    _verify(learner, config, spec)
    return spec
