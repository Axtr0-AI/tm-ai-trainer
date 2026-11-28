"""Compact PyTorch Soft Actor-Critic learners for flat Trackmania telemetry.

``sac`` preserves the original three-continuous-action implementation exactly.
``hybrid_sac`` keeps steering continuous while learning one categorical pedal mode. The
historical four-mode policy includes coast, full gas, full brake, and full gas + full brake;
the optional three-mode policy omits the simultaneous-pedal category. The external/replay
action remains the canonical ``(steering, throttle, brake)`` tuple so the protocol stays stable.
``qrsac`` retains that proven hybrid actor and replaces the scalar twin critics with
distributional twin quantile critics.  Optional top-quantile target truncation is configured
on the same implementation; zero truncation is the QR-SAC default.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.algorithms.crossq import (
    CROSSQ_ACTOR_CRITIC_BETAS,
    CROSSQ_ALGORITHM_NAME,
    CROSSQ_ALPHA_BETAS,
    CROSSQ_POLICY_DELAY,
    CROSSQ_STATE_SCHEMA_VERSION,
    build_crossq_twin_critic,
    crossq_recipe_payload,
    validate_crossq_adam_optimizer,
    validate_crossq_adam_state_dict,
    validate_crossq_config,
    validate_crossq_critic_state,
    validate_crossq_critic_state_dict,
    validate_crossq_state_metadata,
)
from tmrl_speedrun.config import (
    AlgorithmConfig,
    PolicyGuardConfig,
    TemperatureControlConfig,
    normalized_algorithm_config,
)
from tmrl_speedrun.replay import ReplayBatch


class TorchUnavailable(RuntimeError):
    pass


def _torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as functional
    except ImportError as exc:
        raise TorchUnavailable(
            "PyTorch is not installed in this interpreter. Install the selected AMD/CPU "
            "build separately, then rerun the hardware diagnostic."
        ) from exc
    return torch, nn, functional


@dataclass(frozen=True, slots=True)
class SACMetrics:
    critic_loss: float
    actor_loss: float
    entropy_alpha_loss: float
    entropy_alpha: float
    policy_entropy: float
    q_mean: float
    target_q_mean: float
    critic_gradient_norm: float
    actor_gradient_norm: float
    # Actor-objective decomposition. Defaults keep older callers/tests source compatible,
    # while new metrics make a reference-KL guard observable instead of reporting only the
    # combined loss.
    base_actor_loss: float | None = None
    reference_kl: float | None = None
    weighted_reference_kl: float | None = None
    actor_update_applied: bool = True
    quantile_spread: float = 0.0
    critic_disagreement: float = 0.0
    step_kl: float | None = 0.0
    actor_update_rolled_back: bool = False


@dataclass(frozen=True, slots=True)
class SACCriticRecalibrationMetrics:
    """Diagnostics for critic-only policy evaluation during a branch bootstrap.

    This deliberately does not advance ``learner.updates`` and never changes the actor,
    log-alpha, actor optimizer, or alpha optimizer. It exists so a changed reward/discount
    objective can be evaluated by the critics before the known-good actor is allowed to move.
    """

    critic_loss: float
    q_mean: float
    target_q_mean: float
    critic_gradient_norm: float


def quantile_huber_loss(
    predictions: Any,
    targets: Any,
    quantile_fractions: Any,
    *,
    kappa: float = 1.0,
) -> Any:
    """Return pairwise quantile-Huber regression loss.

    ``predictions`` is ``[batch, predicted_quantiles]`` and ``targets`` may contain a
    different number of target samples.  Targets are detached by the caller; keeping that
    choice explicit prevents this mathematical helper from silently changing autograd.
    """

    if kappa <= 0:
        raise ValueError("quantile Huber kappa must be positive")
    if predictions.ndim != 2 or targets.ndim != 2:
        raise ValueError("quantile predictions and targets must be rank-2")
    if predictions.shape[0] != targets.shape[0]:
        raise ValueError("quantile predictions and targets must share a batch dimension")
    if quantile_fractions.ndim != 1 or quantile_fractions.shape[0] != predictions.shape[1]:
        raise ValueError("quantile fraction shape does not match predictions")
    if predictions.device != targets.device or predictions.device != quantile_fractions.device:
        raise ValueError("quantile loss tensors must be on one device")

    td_error = targets.unsqueeze(1) - predictions.unsqueeze(2)
    absolute_error = td_error.abs()
    huber = predictions.new_tensor(0.5) * td_error.square()
    linear = predictions.new_tensor(kappa) * (absolute_error - predictions.new_tensor(0.5 * kappa))
    huber = huber.where(absolute_error <= kappa, linear)
    indicator = (td_error.detach() < 0).to(dtype=predictions.dtype)
    weights = (quantile_fractions.view(1, -1, 1) - indicator).abs()
    return (weights * huber / kappa).mean()


def select_target_quantiles(
    q1: Any,
    q2: Any,
    *,
    drop_top_quantiles: int = 0,
) -> Any:
    """Apply double-Q selection or optional TQC-style target truncation.

    Plain QR-SAC selects the complete distribution from the critic with the lower mean for
    each leading element.  Experimental truncation pools both critic distributions, sorts
    them, and removes exactly the configured number of largest target atoms.
    """

    if q1.shape != q2.shape or q1.ndim < 2:
        raise ValueError("twin quantile critics must return equal rank-2-or-higher shapes")
    if drop_top_quantiles < 0:
        raise ValueError("drop_top_quantiles must be non-negative")
    if drop_top_quantiles == 0:
        choose_q1 = q1.mean(dim=-1, keepdim=True) <= q2.mean(dim=-1, keepdim=True)
        return q1.where(choose_q1, q2)
    pooled = q1.new_empty((*q1.shape[:-1], 2 * q1.shape[-1]))
    pooled[..., : q1.shape[-1]] = q1
    pooled[..., q1.shape[-1] :] = q2
    if drop_top_quantiles >= pooled.shape[-1]:
        raise ValueError("cannot drop every target quantile")
    ordered = pooled.sort(dim=-1).values
    return ordered[..., : pooled.shape[-1] - drop_top_quantiles]


class SACLearner:
    """Twin-Q SAC with entropy tuning and correct time-limit bootstrapping.

    For ``algorithm.name == 'sac'`` the actor produces the legacy continuous action:
    steering in [-1, 1], throttle/brake in [0, 1].

    For the hybrid family, the policy is factorized into a squashed-Gaussian steering
    distribution and a configured three- or four-way categorical pedal distribution. Modes
    are encoded externally as ``coast=(0,0)``, ``gas=(1,0)``, ``brake=(0,1)``, with optional
    ``gas+brake=(1,1)`` only in four-mode policies. The critic consumes steering plus a
    one-hot pedal mode, and actor/target losses marginalize every configured mode exactly.
    """

    def __init__(
        self,
        observation_dim: int,
        config: AlgorithmConfig,
        *,
        action_dim: int = 3,
        seed: int = 0,
        policy_guard: PolicyGuardConfig | None = None,
        temperature_control: TemperatureControlConfig | None = None,
    ) -> None:
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("SAC dimensions must be positive")
        if action_dim != 3:
            raise ValueError("Trackmania actor expects steering, throttle, brake (3 actions)")
        if config.name not in {"sac", "hybrid_sac", "qrsac", CROSSQ_ALGORITHM_NAME}:
            raise ValueError(f"unsupported SAC algorithm variant: {config.name}")
        if (config.name == "qrsac") != (config.critic_type == "quantile"):
            raise ValueError("qrsac requires quantile critics and SAC modes require scalar critics")
        if config.num_critics != 2:
            raise ValueError("SAC and QR-SAC require exactly two critics")
        if config.critic_type == "quantile" and config.num_quantiles < 2:
            raise ValueError("QR-SAC requires at least two quantiles")
        if config.critic_type == "scalar" and config.num_quantiles != 1:
            raise ValueError("scalar SAC requires exactly one critic output")
        if not 0 <= config.drop_top_quantiles < 2 * config.num_quantiles:
            raise ValueError("invalid top-quantile drop count")
        if config.critic_type == "scalar" and config.drop_top_quantiles != 0:
            raise ValueError("scalar SAC cannot drop target quantiles")
        if config.quantile_huber_kappa <= 0:
            raise ValueError("quantile Huber kappa must be positive")
        if config.n_step not in {1, 3, 5, 10}:
            raise ValueError("n_step must be one of 1, 3, 5, or 10")
        if (
            isinstance(config.pedal_modes, bool)
            or not isinstance(config.pedal_modes, int)
            or config.pedal_modes not in {3, 4}
        ):
            raise ValueError("pedal_modes must be 3 or 4")
        if config.actor_log_probability_semantics not in {
            "legacy_epsilon_v1", "stable_pretanh_v2"
        }:
            raise ValueError("unsupported actor log-probability semantics")
        if config.hybrid_mode_distribution not in {
            "legacy_categorical_v1", "joint_residual_v1",
        }:
            raise ValueError("unsupported hybrid mode-distribution semantics")
        if config.hybrid_mode_distribution == "joint_residual_v1" and (
            config.name not in {"hybrid_sac", "qrsac", CROSSQ_ALGORITHM_NAME}
            or config.pedal_modes != 4
        ):
            raise ValueError("joint_residual_v1 requires a four-mode hybrid actor")
        if temperature_control is not None and (
            type(temperature_control) is not TemperatureControlConfig or config.name != "qrsac"
        ):
            raise ValueError("temperature_control requires an explicit QR-SAC fixed mode")
        torch, nn, functional = _torch()
        self.torch = torch
        self.nn = nn
        self.functional = functional
        self.config = config
        self.policy_guard = policy_guard
        self.temperature_control = temperature_control
        self.crossq = config.name == CROSSQ_ALGORITHM_NAME
        if self.crossq:
            validate_crossq_config(config, policy_guard)
        if policy_guard is not None and config.name not in {
            "hybrid_sac",
            "qrsac",
            CROSSQ_ALGORITHM_NAME,
        }:
            raise ValueError("reference policy guard requires a hybrid actor")
        self.observation_dim = observation_dim
        # External action dimension remains 3 for protocol/replay compatibility.
        self.action_dim = action_dim
        self.hybrid = config.name in {"hybrid_sac", "qrsac", CROSSQ_ALGORITHM_NAME}
        self.distributional = config.critic_type == "quantile"
        self.num_quantiles = config.num_quantiles
        self.pedal_modes = config.pedal_modes
        # Three physical modes retain the proven legacy four-row affine head so migrations
        # can merge old coast and joint-pedal mass exactly. All policy math below consumes
        # only ``self.pedal_modes`` physical probabilities.
        self.actor_pedal_logits = 4 if self.hybrid and self.pedal_modes == 3 else self.pedal_modes
        self.critic_action_dim = 1 + self.pedal_modes if self.hybrid else action_dim
        self.seed = seed
        if not self.crossq:
            # Preserve the historical constructors exactly. CrossQ is a fresh versioned
            # branch and uses a forked Torch stream below so construction cannot perturb a
            # caller's Python, NumPy, or global Torch RNG state.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        if config.device == "auto":
            device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            device_name = config.device
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"requested {device_name}, but torch.cuda.is_available() is false")
        self.device = torch.device(device_name)

        if self.crossq:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                self.actor = self._build_actor().to(self.device)
                self.critic = self._build_critic().to(self.device)
        else:
            self.actor = self._build_actor().to(self.device)
            self.critic = self._build_critic().to(self.device)
        self.target_critic: Any = (
            None if self.crossq else copy.deepcopy(self.critic).to(self.device)
        )
        if self.target_critic is not None:
            for parameter in self.target_critic.parameters():
                parameter.requires_grad_(False)
        self.quantile_fractions = (
            (
                self.torch.arange(
                    self.num_quantiles,
                    device=self.device,
                    dtype=self.torch.float32,
                )
                + 0.5
            )
            / float(self.num_quantiles)
            if self.distributional
            else None
        )

        actor_critic_betas = CROSSQ_ACTOR_CRITIC_BETAS if self.crossq else (0.9, 0.999)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_lr, betas=actor_critic_betas
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_lr, betas=actor_critic_betas
        )
        initial_log_alpha = math.log(0.1)
        self.log_alpha = torch.tensor(
            initial_log_alpha, device=self.device, dtype=torch.float32, requires_grad=True
        )
        alpha_betas = CROSSQ_ALPHA_BETAS if self.crossq else (0.9, 0.999)
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=config.entropy_lr, betas=alpha_betas
        )
        if config.target_entropy == "auto":
            if self.hybrid:
                # The temperature update solves E[log pi] + target_entropy == 0.
                # Steering keeps the standard continuous target of -1 nat, while the
                # categorical pedal choice contributes positive Shannon entropy.  The old
                # formula subtracted both terms, forcing an excessively narrow steering
                # density and collapsing alpha toward zero for a still-random pedal policy.
                self.target_entropy = -1.0 + 0.98 * math.log(float(self.pedal_modes))
            else:
                self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = float(config.target_entropy)
        self.updates = 0
        self.reference_actor: Any | None = None
        self.policy_guard_anchor_start_updates: int | None = None
        self.policy_guard_unfreeze_update: int | None = None
        self.policy_guard_last_kl = 0.0
        self.crossq_critic_updates = 0
        self.crossq_actor_update_attempts = 0
        self.crossq_actor_updates_applied = 0
        self.crossq_actor_updates_rolled_back = 0
        self.crossq_alpha_updates = 0

    def configure_reference_policy(
        self,
        reference_actor_state: Mapping[str, Any],
        *,
        anchor_start_updates: int | None = None,
    ) -> None:
        """Attach an immutable self-policy reference used only as an RL trust-region guard.

        No action labels or demonstrations are consumed. The reference is a frozen policy
        distribution, and the live actor is regularized by distributional KL on replay states.
        """

        if self.policy_guard is None:
            raise ValueError("cannot configure a reference policy without [policy_guard]")
        if not self.hybrid:
            raise ValueError("reference policy guard requires hybrid_sac")
        reference = copy.deepcopy(self.actor).to(self.device)
        try:
            reference.load_state_dict(reference_actor_state, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("reference actor state is incompatible") from exc
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)
        self.reference_actor = reference
        start = self.updates if anchor_start_updates is None else int(anchor_start_updates)
        if start < 0:
            raise ValueError("policy guard anchor start updates must be non-negative")
        self.policy_guard_anchor_start_updates = start
        self.policy_guard_unfreeze_update = start + self.policy_guard.actor_freeze_updates
        self.policy_guard_last_kl = 0.0

    def _reference_policy_kl(self, observations: Any) -> Any:
        if self.policy_guard is None or self.reference_actor is None:
            return self.torch.zeros((), device=self.device, dtype=self.torch.float32)
        cur_mean, cur_log_std, cur_logits = self.actor.parameters_for_distribution(observations)
        with self.torch.no_grad():
            ref_mean, ref_log_std, ref_logits = self.reference_actor.parameters_for_distribution(
                observations
            )
        cur_var = (2.0 * cur_log_std).exp()
        ref_var = (2.0 * ref_log_std).exp()
        steering_kl = (
            ref_log_std
            - cur_log_std
            + (cur_var + (cur_mean - ref_mean).pow(2)) / (2.0 * ref_var)
            - 0.5
        ).sum(dim=1)
        cur_log_probs = self.functional.log_softmax(cur_logits, dim=-1)
        ref_log_probs = self.functional.log_softmax(ref_logits, dim=-1)
        cur_probs = cur_log_probs.exp()
        pedal_kl = (cur_probs * (cur_log_probs - ref_log_probs)).sum(dim=1)
        return (steering_kl + pedal_kl).mean()

    def _policy_guard_actor_update_due(self) -> bool:
        if self.policy_guard is None:
            return True
        if self.reference_actor is None or self.policy_guard_unfreeze_update is None:
            raise RuntimeError("policy guard is enabled but no reference actor is configured")
        if self.updates < self.policy_guard_unfreeze_update:
            return False
        offset = self.updates - self.policy_guard_unfreeze_update
        return offset % self.policy_guard.actor_update_interval == 0

    def _mlp(self, input_dim: int, output_dim: int) -> Any:
        layers: list[Any] = []
        previous = input_dim
        for width in self.config.hidden_sizes:
            layers.extend((self.nn.Linear(previous, width), self.nn.ReLU()))
            previous = width
        layers.append(self.nn.Linear(previous, output_dim))
        network = self.nn.Sequential(*layers)
        for module in network.modules():
            if isinstance(module, self.nn.Linear):
                self.nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
                self.nn.init.zeros_(module.bias)
        final = network[-1]
        self.nn.init.orthogonal_(final.weight, gain=0.01)
        return network

    def _hidden_trunk(self) -> tuple[Any, int]:
        layers: list[Any] = []
        previous = self.observation_dim
        for width in self.config.hidden_sizes:
            layer = self.nn.Linear(previous, width)
            self.nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            self.nn.init.zeros_(layer.bias)
            layers.extend((layer, self.nn.ReLU()))
            previous = width
        return self.nn.Sequential(*layers), previous

    def _build_actor(self) -> Any:
        nn = self.nn
        outer = self

        if not self.hybrid:

            class Actor(nn.Module):  # type: ignore[name-defined, misc]
                def __init__(self) -> None:
                    super().__init__()
                    self.network = outer._mlp(outer.observation_dim, 2 * outer.action_dim)
                    self.register_buffer("action_scale", outer.torch.tensor([1.0, 0.5, 0.5]))
                    self.register_buffer("action_bias", outer.torch.tensor([0.0, 0.5, 0.5]))

                def distribution_parameters(self, observations: Any) -> tuple[Any, Any]:
                    mean, log_std = self.network(observations).chunk(2, dim=-1)
                    return mean, log_std.clamp(-20.0, 2.0)

                def sample(
                    self,
                    observations: Any,
                    deterministic: bool = False,
                    *,
                    generator: Any | None = None,
                ) -> tuple[Any, Any]:
                    mean, log_std = self.distribution_parameters(observations)
                    std = log_std.exp()
                    normal = outer.torch.distributions.Normal(mean, std)
                    if deterministic:
                        raw = mean
                    elif generator is None:
                        raw = normal.rsample()
                    else:
                        noise = outer.torch.randn(
                            mean.shape,
                            dtype=mean.dtype,
                            device=mean.device,
                            generator=generator,
                        )
                        raw = mean + std * noise
                    squashed = outer.torch.tanh(raw)
                    action = squashed * self.action_scale + self.action_bias
                    log_prob = normal.log_prob(raw)
                    if outer.config.actor_log_probability_semantics == "stable_pretanh_v2":
                        log_prob = (
                            log_prob
                            - self.action_scale.log()
                            - outer._tanh_log_abs_det_jacobian(raw)
                        )
                    else:
                        log_prob -= outer.torch.log(
                            self.action_scale * (1.0 - squashed.pow(2)) + 1e-6
                        )
                    return action, log_prob.sum(dim=-1, keepdim=True)

            return Actor()

        class HybridActor(nn.Module):  # type: ignore[name-defined, misc]
            def __init__(self) -> None:
                super().__init__()
                self.trunk, hidden_dim = outer._hidden_trunk()
                self.steering_head = nn.Linear(hidden_dim, 2)
                self.pedal_logits = nn.Linear(hidden_dim, outer.actor_pedal_logits)
                nn.init.orthogonal_(self.steering_head.weight, gain=0.01)
                nn.init.zeros_(self.steering_head.bias)
                nn.init.orthogonal_(self.pedal_logits.weight, gain=0.01)
                nn.init.zeros_(self.pedal_logits.bias)
                if outer.config.hybrid_mode_distribution == "joint_residual_v1":
                    # Preserve all six existing affine rows. The old fourth pedal row is
                    # still merged into coast; only this separate head learns true joint
                    # actuation. Zero weights make the initial joint probability exactly
                    # sigmoid(logit(.05)) in every state, without a scripted driving rule.
                    self.joint_head = nn.Linear(hidden_dim, 1)
                    nn.init.zeros_(self.joint_head.weight)
                    nn.init.constant_(self.joint_head.bias, math.log(0.05 / 0.95))

            def parameters_for_distribution(self, observations: Any) -> tuple[Any, Any, Any]:
                hidden = self.trunk(observations)
                steering_mean, steering_log_std = self.steering_head(hidden).chunk(2, dim=-1)
                logits = self.pedal_logits(hidden)
                if (
                    outer.pedal_modes == 3
                    or outer.config.hybrid_mode_distribution == "joint_residual_v1"
                ):
                    # Exact physical projection of the old four-mode distribution:
                    # coast receives both old coast and game-observed neutral joint mass.
                    logits = outer.torch.stack(
                        (
                            outer.torch.logaddexp(logits[:, 0], logits[:, 3]),
                            logits[:, 1],
                            logits[:, 2],
                        ),
                        dim=1,
                    )
                    if outer.config.hybrid_mode_distribution == "joint_residual_v1":
                        # Keep autograd through this normalizer. Detaching it would create
                        # spurious old-logit gradients in a state-independent joint gate.
                        joint = outer.torch.logsumexp(logits, dim=1, keepdim=True)
                        joint = joint + self.joint_head(hidden)
                        logits = outer.torch.cat((logits, joint), dim=1)
                return steering_mean, steering_log_std.clamp(-20.0, 2.0), logits

            def steering_sample(
                self,
                observations: Any,
                deterministic: bool = False,
                *,
                generator: Any | None = None,
            ) -> tuple[Any, Any, Any, Any]:
                mean, log_std, logits = self.parameters_for_distribution(observations)
                std = log_std.exp()
                normal = outer.torch.distributions.Normal(mean, std)
                if deterministic:
                    raw = mean
                elif generator is None:
                    raw = normal.rsample()
                else:
                    noise = outer.torch.randn(
                        mean.shape,
                        dtype=mean.dtype,
                        device=mean.device,
                        generator=generator,
                    )
                    raw = mean + std * noise
                steering = outer.torch.tanh(raw)
                if outer.config.actor_log_probability_semantics == "stable_pretanh_v2":
                    steering_log_prob = (
                        normal.log_prob(raw) - outer._tanh_log_abs_det_jacobian(raw)
                    )
                else:
                    steering_log_prob = normal.log_prob(raw) - outer.torch.log(
                        1.0 - steering.pow(2) + 1e-6
                    )
                pedal_log_probs = outer.functional.log_softmax(logits, dim=-1)
                pedal_probs = pedal_log_probs.exp()
                return steering, steering_log_prob, pedal_probs, pedal_log_probs

            def sample(
                self,
                observations: Any,
                deterministic: bool = False,
                *,
                generator: Any | None = None,
            ) -> tuple[Any, Any]:
                steering, steering_log_prob, pedal_probs, pedal_log_probs = self.steering_sample(
                    observations,
                    deterministic=deterministic,
                    generator=generator,
                )
                if deterministic:
                    pedal_index = pedal_probs.argmax(dim=-1, keepdim=True)
                else:
                    pedal_index = outer.torch.multinomial(
                        pedal_probs,
                        num_samples=1,
                        replacement=True,
                        generator=generator,
                    )
                throttle = pedal_index == 1
                brake = pedal_index == 2
                if outer.pedal_modes == 4:
                    throttle = throttle | (pedal_index == 3)
                    brake = brake | (pedal_index == 3)
                throttle = throttle.to(steering.dtype)
                brake = brake.to(steering.dtype)
                action = outer.torch.cat((steering, throttle, brake), dim=-1)
                selected_pedal_log_prob = pedal_log_probs.gather(1, pedal_index)
                return action, steering_log_prob + selected_pedal_log_prob

        return HybridActor()

    def _tanh_log_abs_det_jacobian(self, raw: Any) -> Any:
        """Evaluate the tanh Jacobian before float32 squashing loses its gradient."""

        return 2.0 * (math.log(2.0) - raw - self.functional.softplus(-2.0 * raw))

    def _build_critic(self) -> Any:
        if self.crossq:
            return build_crossq_twin_critic(
                torch=self.torch,
                nn=self.nn,
                input_dim=self.observation_dim + self.critic_action_dim,
            )
        nn = self.nn
        outer = self

        class TwinCritic(nn.Module):  # type: ignore[name-defined, misc]
            def __init__(self) -> None:
                super().__init__()
                input_dim = outer.observation_dim + outer.critic_action_dim
                output_dim = outer.num_quantiles if outer.distributional else 1
                self.q1 = outer._mlp(input_dim, output_dim)
                self.q2 = outer._mlp(input_dim, output_dim)

            def forward(self, observations: Any, actions: Any) -> tuple[Any, Any]:
                features = outer.torch.cat((observations, actions), dim=-1)
                return self.q1(features), self.q2(features)

        return TwinCritic()

    @property
    def alpha(self) -> Any:
        return self.log_alpha.exp()

    def _env_actions_to_critic_features(self, actions: Any) -> Any:
        if not self.hybrid:
            return actions
        steering = actions[:, 0:1]
        throttle = actions[:, 1]
        brake = actions[:, 2]
        # Legacy mutually-exclusive samples map naturally to coast/gas/brake and four-mode
        # replay retains the joint mode. Three-mode replay must come from a fresh compatible
        # lineage: accepting a joint row would silently hide contamination or a collector bug.
        gas_on = throttle >= 0.5
        brake_on = brake >= 0.5
        pedal_index = gas_on.to(self.torch.long) + 2 * brake_on.to(self.torch.long)
        if self.pedal_modes == 3 and bool((gas_on & brake_on).any().item()):
            raise ValueError("three-mode replay contains simultaneous gas+brake action")
        one_hot = self.functional.one_hot(
            pedal_index,
            num_classes=self.pedal_modes,
        ).to(dtype=actions.dtype)
        return self.torch.cat((steering, one_hot), dim=-1)

    def _hybrid_mode_features(self, steering: Any) -> Any:
        batch = steering.shape[0]
        eye = self.torch.eye(
            self.pedal_modes,
            dtype=steering.dtype,
            device=steering.device,
        )
        one_hot = eye.unsqueeze(0).expand(batch, -1, -1)
        steering_expanded = steering.unsqueeze(1).expand(-1, self.pedal_modes, -1)
        return self.torch.cat((steering_expanded, one_hot), dim=-1)

    def _hybrid_q_all_modes(self, critic: Any, observations: Any, steering: Any) -> tuple[Any, Any]:
        features = self._hybrid_mode_features(steering)
        batch = observations.shape[0]
        obs_expanded = observations.unsqueeze(1).expand(-1, self.pedal_modes, -1)
        q1, q2 = critic(
            obs_expanded.reshape(batch * self.pedal_modes, self.observation_dim),
            features.reshape(batch * self.pedal_modes, self.critic_action_dim),
        )
        if self.distributional:
            return (
                q1.reshape(batch, self.pedal_modes, self.num_quantiles),
                q2.reshape(batch, self.pedal_modes, self.num_quantiles),
            )
        return q1.reshape(batch, self.pedal_modes), q2.reshape(batch, self.pedal_modes)

    def act(
        self,
        observation: NDArray[np.floating[Any]],
        *,
        deterministic: bool = False,
        generator: Any | None = None,
    ) -> NDArray[np.float32]:
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.observation_dim,):
            raise ValueError("SAC observation dimension mismatch")
        actor_was_training = bool(self.actor.training)
        try:
            if self.crossq:
                self.actor.eval()
            with self.torch.inference_mode():
                tensor = self.torch.as_tensor(obs, device=self.device).unsqueeze(0)
                action, _ = self.actor.sample(
                    tensor,
                    deterministic=deterministic,
                    generator=generator,
                )
        finally:
            if self.crossq:
                self.actor.train(actor_was_training)
        return cast(
            NDArray[np.float32],
            action.squeeze(0).cpu().numpy().astype(np.float32, copy=False),
        )

    def update(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        if self.crossq:
            return self._update_crossq(batch, generator=generator)
        if self.distributional:
            return self._update_qrsac(batch, generator=generator)
        if self.hybrid:
            return self._update_hybrid(batch, generator=generator)
        return self._update_continuous(batch, generator=generator)

    def _bootstrap_discounts(self, batch: ReplayBatch) -> Any:
        """Return ``gamma ** actual_steps`` for each sampled replay item."""

        raw_steps = getattr(batch, "n_steps", None)
        if raw_steps is None:
            steps = np.ones_like(batch.rewards, dtype=np.uint8)
        else:
            steps = np.asarray(raw_steps)
        if steps.shape != batch.rewards.shape:
            raise ValueError("replay n_steps shape must match rewards")
        if not np.issubdtype(steps.dtype, np.integer):
            raise ValueError("replay n_steps must be integers")
        if np.any(steps < 1) or np.any(steps > self.config.n_step):
            raise ValueError("replay n_steps are outside the configured return horizon")
        step_tensor = self.torch.as_tensor(
            steps,
            device=self.device,
            dtype=self.torch.float32,
        )
        base = self.torch.full_like(step_tensor, float(self.config.gamma))
        return base.pow(step_tensor).unsqueeze(1)

    def _require_finite(self, name: str, *tensors: Any) -> None:
        if not all(bool(self.torch.isfinite(tensor).all().item()) for tensor in tensors):
            raise FloatingPointError(f"non-finite {name} in {self.config.name} update")

    def _require_finite_gradients(self, name: str, parameters: Any) -> None:
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not gradients or not all(
            bool(self.torch.isfinite(gradient).all().item()) for gradient in gradients
        ):
            raise FloatingPointError(f"missing or non-finite {name} gradients")

    def _actor_distribution_snapshot(self, observations: Any) -> tuple[Any, ...]:
        with self.torch.no_grad():
            if self.hybrid:
                values = self.actor.parameters_for_distribution(observations)
            else:
                values = self.actor.distribution_parameters(observations)
            return tuple(value.detach().clone() for value in values)

    def _actor_step_kl(
        self,
        previous: tuple[Any, ...],
        observations: Any,
    ) -> float | None:
        """Measure KL(old policy || new policy) on the exact actor-update batch."""

        with self.torch.no_grad():
            if self.hybrid:
                new_values = self.actor.parameters_for_distribution(observations)
            else:
                new_values = self.actor.distribution_parameters(observations)
            if not all(
                bool(self.torch.isfinite(value).all().item()) for value in (*previous, *new_values)
            ):
                return None
            old_mean, old_log_std = previous[:2]
            new_mean, new_log_std = new_values[:2]
            old_variance = (2.0 * old_log_std).exp()
            new_variance = (2.0 * new_log_std).exp()
            gaussian_kl = (
                new_log_std
                - old_log_std
                + (old_variance + (old_mean - new_mean).square()) / (2.0 * new_variance)
                - 0.5
            ).sum(dim=1)
            total_kl = gaussian_kl
            if self.hybrid:
                old_logits = previous[2]
                new_logits = new_values[2]
                old_log_probs = self.functional.log_softmax(old_logits, dim=-1)
                new_log_probs = self.functional.log_softmax(new_logits, dim=-1)
                categorical_kl = (old_log_probs.exp() * (old_log_probs - new_log_probs)).sum(dim=1)
                total_kl = total_kl + categorical_kl
            mean_kl = total_kl.mean().clamp_min(0.0)
            if not bool(self.torch.isfinite(mean_kl).item()):
                return None
            return float(mean_kl.cpu())

    def _restore_actor_update(
        self,
        actor_state: Mapping[str, Any],
        optimizer_state: Mapping[str, Any],
    ) -> None:
        self.actor.load_state_dict(actor_state, strict=True)
        self.actor_optimizer.load_state_dict(optimizer_state)
        self._optimizer_to_device(self.actor_optimizer)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self._require_finite("restored actor parameter", *tuple(self.actor.parameters()))

    def _actor_optimizer_step(
        self,
        actor_loss: Any,
        observations: Any,
        *,
        update_due: bool,
    ) -> tuple[Any, bool, bool, float | None]:
        """Apply one actor step with optional same-batch KL rollback protection."""

        torch = self.torch
        if not update_due:
            self.actor_optimizer.zero_grad(set_to_none=True)
            return torch.zeros((), device=self.device), False, False, 0.0

        threshold = self.config.max_actor_step_kl
        actor_state: dict[str, Any] | None = None
        optimizer_state: dict[str, Any] | None = None
        previous_distribution: tuple[Any, ...] | None = None
        if threshold is not None:
            actor_state = copy.deepcopy(self.actor.state_dict())
            optimizer_state = copy.deepcopy(self.actor_optimizer.state_dict())
            previous_distribution = self._actor_distribution_snapshot(observations)

        self.actor_optimizer.zero_grad(set_to_none=True)
        # Differentiate through Q with respect to policy actions, but do not accumulate
        # unused critic-weight gradients (or gradients into other non-actor leaves).
        # Explicit inputs preserve the actor gradient without toggling requires_grad.
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        actor_gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(),
            self.config.gradient_clip_norm,
        )
        if threshold is None:
            # Preserve the historical optimizer path byte-for-byte when the guard is absent.
            self.actor_optimizer.step()
            return actor_gradient_norm, True, False, 0.0

        assert actor_state is not None
        assert optimizer_state is not None
        assert previous_distribution is not None
        gradients = [
            parameter.grad for parameter in self.actor.parameters() if parameter.grad is not None
        ]
        gradients_finite = (
            bool(gradients)
            and all(bool(torch.isfinite(gradient).all().item()) for gradient in gradients)
            and bool(torch.isfinite(torch.as_tensor(actor_gradient_norm)).item())
        )
        if not gradients_finite:
            self._restore_actor_update(actor_state, optimizer_state)
            return torch.zeros((), device=self.device), False, True, None

        self.actor_optimizer.step()
        parameters_finite = all(
            bool(torch.isfinite(parameter).all().item()) for parameter in self.actor.parameters()
        )
        actor_step_kl = self._actor_step_kl(previous_distribution, observations)
        if not parameters_finite or actor_step_kl is None or actor_step_kl > threshold:
            self._restore_actor_update(actor_state, optimizer_state)
            return actor_gradient_norm, False, True, actor_step_kl
        return actor_gradient_norm, True, False, actor_step_kl

    def _qrsac_critic_terms(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        if not self.distributional or not self.hybrid or self.quantile_fractions is None:
            raise RuntimeError("quantile critic terms require the hybrid QR-SAC mode")
        torch = self.torch
        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        env_actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(
            batch.rewards,
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(1)
        next_obs = torch.as_tensor(
            batch.next_observations,
            device=self.device,
            dtype=torch.float32,
        )
        terminated = torch.as_tensor(
            batch.terminated,
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(1)
        batch_size = rewards.shape[0]
        if (
            obs.shape != (batch_size, self.observation_dim)
            or next_obs.shape != (batch_size, self.observation_dim)
            or env_actions.shape != (batch_size, self.action_dim)
            or terminated.shape != (batch_size, 1)
        ):
            raise ValueError("QR-SAC replay batch shape mismatch")
        self._require_finite("replay tensor", obs, env_actions, rewards, next_obs, terminated)
        if not bool(((terminated == 0.0) | (terminated == 1.0)).all().item()):
            raise ValueError("QR-SAC terminated flags must be binary")

        critic_actions = self._env_actions_to_critic_features(env_actions)
        discounts = self._bootstrap_discounts(batch)
        with torch.no_grad():
            next_steering, next_steer_logp, next_probs, next_log_probs = self.actor.steering_sample(
                next_obs, generator=generator
            )
            target_q1_modes, target_q2_modes = self._hybrid_q_all_modes(
                self.target_critic,
                next_obs,
                next_steering,
            )
            selected_target_modes = select_target_quantiles(
                target_q1_modes,
                target_q2_modes,
                drop_top_quantiles=self.config.drop_top_quantiles,
            )
            # A distributional Bellman target must retain the sampled action's return
            # distribution.  Averaging same-index quantiles across categorical actions would
            # collapse a genuine mixture (for example, equal-probability returns 0 and 10)
            # into a degenerate return of 5.  Sample the pedal action with the same explicit
            # learner RNG used for steering, exactly as continuous SAC samples its next action.
            next_pedal_index = torch.multinomial(
                next_probs,
                num_samples=1,
                replacement=True,
                generator=generator,
            )
            target_width = selected_target_modes.shape[-1]
            target_values = selected_target_modes.gather(
                1,
                next_pedal_index.unsqueeze(-1).expand(-1, -1, target_width),
            ).squeeze(1)
            selected_pedal_log_prob = next_log_probs.gather(1, next_pedal_index)
            target_values = target_values - self.alpha.detach() * (
                next_steer_logp + selected_pedal_log_prob
            )
            target_quantiles = rewards + discounts * (1.0 - terminated) * target_values

        current_q1, current_q2 = self.critic(obs, critic_actions)
        expected_shape = (batch_size, self.num_quantiles)
        if current_q1.shape != expected_shape or current_q2.shape != expected_shape:
            raise RuntimeError("QR-SAC critic output shape mismatch")
        self._require_finite(
            "critic tensor",
            current_q1,
            current_q2,
            target_quantiles,
        )
        critic_loss = quantile_huber_loss(
            current_q1,
            target_quantiles,
            self.quantile_fractions,
            kappa=self.config.quantile_huber_kappa,
        ) + quantile_huber_loss(
            current_q2,
            target_quantiles,
            self.quantile_fractions,
            kappa=self.config.quantile_huber_kappa,
        )
        self._require_finite("critic loss", critic_loss)
        return obs, current_q1, current_q2, target_quantiles, critic_loss

    def _qrsac_critic_optimizer_step(self, critic_loss: Any) -> Any:
        torch = self.torch
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self._require_finite_gradients("critic", self.critic.parameters())
        critic_gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(),
            self.config.gradient_clip_norm,
        )
        self._require_finite("critic gradient norm", torch.as_tensor(critic_gradient_norm))
        self.critic_optimizer.step()
        self._require_finite("critic parameter", *tuple(self.critic.parameters()))
        return critic_gradient_norm

    def _polyak_update_critic(self) -> None:
        with self.torch.no_grad():
            for target, source in zip(
                self.target_critic.parameters(),
                self.critic.parameters(),
                strict=True,
            ):
                target.lerp_(source, self.config.tau)

    def _update_qrsac(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None = None,
    ) -> SACMetrics:
        torch = self.torch
        obs, current_q1, current_q2, target_quantiles, critic_loss = self._qrsac_critic_terms(
            batch, generator=generator
        )
        critic_gradient_norm = self._qrsac_critic_optimizer_step(critic_loss)

        steering, steer_log_prob, pedal_probs, pedal_log_probs = self.actor.steering_sample(
            obs,
            generator=generator,
        )
        policy_q1_modes, policy_q2_modes = self._hybrid_q_all_modes(
            self.critic,
            obs,
            steering,
        )
        policy_q1_expected = policy_q1_modes.mean(dim=-1)
        policy_q2_expected = policy_q2_modes.mean(dim=-1)
        conservative_policy_q = torch.minimum(policy_q1_expected, policy_q2_expected)
        mode_log_prob = steer_log_prob + pedal_log_probs
        base_actor_loss = (
            (pedal_probs * (self.alpha.detach() * mode_log_prob - conservative_policy_q))
            .sum(dim=1)
            .mean()
        )

        reference_kl = self._reference_policy_kl(obs)
        weighted_reference_kl = (
            torch.zeros((), device=self.device, dtype=torch.float32)
            if self.policy_guard is None
            else self.policy_guard.kl_coefficient * reference_kl
        )
        if self.policy_guard is None:
            actor_loss = base_actor_loss
            actor_update_due = True
        else:
            if self.reference_actor is None:
                raise RuntimeError("policy guard is enabled but reference actor is missing")
            actor_loss = (
                weighted_reference_kl
                if float(reference_kl.detach().cpu()) >= self.policy_guard.max_reference_kl
                else base_actor_loss + weighted_reference_kl
            )
            actor_update_due = self._policy_guard_actor_update_due()
        self._require_finite("actor loss", actor_loss, base_actor_loss, reference_kl)

        (
            actor_gradient_norm,
            actor_update_applied,
            actor_update_rolled_back,
            actor_step_kl,
        ) = self._actor_optimizer_step(actor_loss, obs, update_due=actor_update_due)

        expected_log_prob = steer_log_prob + (pedal_probs * pedal_log_probs).sum(
            dim=1, keepdim=True
        )
        alpha_loss = -(self.log_alpha * (expected_log_prob.detach() + self.target_entropy)).mean()
        self._require_finite("entropy temperature loss", alpha_loss, expected_log_prob)
        alpha_update_due = (
            self.policy_guard is None
            or not self.policy_guard.freeze_alpha_with_actor
            or actor_update_applied
        )
        if alpha_update_due and self.temperature_control is None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self._require_finite_gradients("entropy temperature", (self.log_alpha,))
            self.alpha_optimizer.step()
            self._require_finite("entropy temperature", self.log_alpha, self.alpha)
        else:
            self.alpha_optimizer.zero_grad(set_to_none=True)

        self._polyak_update_critic()
        with torch.no_grad():
            if self.policy_guard is not None:
                self.policy_guard_last_kl = float(self._reference_policy_kl(obs).cpu())
            q1_expected = current_q1.mean(dim=-1)
            q2_expected = current_q2.mean(dim=-1)
            quantile_spread = 0.5 * (
                (current_q1.max(dim=-1).values - current_q1.min(dim=-1).values).mean()
                + (current_q2.max(dim=-1).values - current_q2.min(dim=-1).values).mean()
            )
            critic_disagreement = (q1_expected - q2_expected).abs().mean()

        self.updates += 1
        return SACMetrics(
            critic_loss=float(critic_loss.detach().cpu()),
            actor_loss=float(actor_loss.detach().cpu()),
            entropy_alpha_loss=float(alpha_loss.detach().cpu()),
            entropy_alpha=float(self.alpha.detach().cpu()),
            policy_entropy=float((-expected_log_prob.mean()).detach().cpu()),
            q_mean=float(torch.minimum(q1_expected, q2_expected).mean().detach().cpu()),
            target_q_mean=float(target_quantiles.mean().detach().cpu()),
            critic_gradient_norm=float(torch.as_tensor(critic_gradient_norm).detach().cpu()),
            actor_gradient_norm=float(torch.as_tensor(actor_gradient_norm).detach().cpu()),
            base_actor_loss=float(base_actor_loss.detach().cpu()),
            reference_kl=float(reference_kl.detach().cpu()),
            weighted_reference_kl=float(weighted_reference_kl.detach().cpu()),
            actor_update_applied=actor_update_applied,
            quantile_spread=float(quantile_spread.detach().cpu()),
            critic_disagreement=float(critic_disagreement.detach().cpu()),
            step_kl=actor_step_kl,
            actor_update_rolled_back=actor_update_rolled_back,
        )

    def critic_only_update(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None = None,
    ) -> SACCriticRecalibrationMetrics:
        """Run one SAC Bellman critic update while keeping the policy fixed.

        This is used only for an auditable branch bootstrap after the reward/discount
        objective changes.  The target still evaluates the current actor, so repeated calls
        perform off-policy evaluation of that fixed actor under the new objective.  The
        critic and target critic are updated, but actor/temperature state and the normal SAC
        update counter are intentionally untouched.
        """

        if self.crossq:
            raise RuntimeError(
                "CrossQ has no target critic; use its normal joint current/next update"
            )
        if self.distributional:
            _obs, current_q1, current_q2, target_quantiles, critic_loss = self._qrsac_critic_terms(
                batch, generator=generator
            )
            critic_gradient_norm = self._qrsac_critic_optimizer_step(critic_loss)
            self._polyak_update_critic()
            q1_expected = current_q1.mean(dim=-1)
            q2_expected = current_q2.mean(dim=-1)
            return SACCriticRecalibrationMetrics(
                critic_loss=float(critic_loss.detach().cpu()),
                q_mean=float(self.torch.minimum(q1_expected, q2_expected).mean().detach().cpu()),
                target_q_mean=float(target_quantiles.mean().detach().cpu()),
                critic_gradient_norm=float(
                    self.torch.as_tensor(critic_gradient_norm).detach().cpu()
                ),
            )

        torch = self.torch
        functional = self.functional
        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        env_actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(batch.rewards, device=self.device, dtype=torch.float32).unsqueeze(
            1
        )
        next_obs = torch.as_tensor(batch.next_observations, device=self.device, dtype=torch.float32)
        terminated = torch.as_tensor(
            batch.terminated, device=self.device, dtype=torch.float32
        ).unsqueeze(1)
        discounts = self._bootstrap_discounts(batch)

        if self.hybrid:
            critic_actions = self._env_actions_to_critic_features(env_actions)
            with torch.no_grad():
                next_steering, next_steer_logp, next_probs, next_log_probs = (
                    self.actor.steering_sample(next_obs, generator=generator)
                )
                tq1_modes, tq2_modes = self._hybrid_q_all_modes(
                    self.target_critic, next_obs, next_steering
                )
                min_target_modes = torch.minimum(tq1_modes, tq2_modes)
                mode_logp = next_steer_logp + next_log_probs
                target_value = (
                    next_probs * (min_target_modes - self.alpha.detach() * mode_logp)
                ).sum(dim=1, keepdim=True)
                target_q = rewards + discounts * (1.0 - terminated) * target_value
        else:
            critic_actions = env_actions
            with torch.no_grad():
                next_actions, next_log_prob = self.actor.sample(next_obs, generator=generator)
                target_q1, target_q2 = self.target_critic(next_obs, next_actions)
                target_value = (
                    torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_prob
                )
                target_q = rewards + discounts * (1.0 - terminated) * target_value

        current_q1, current_q2 = self.critic(obs, critic_actions)
        critic_loss = functional.mse_loss(current_q1, target_q) + functional.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.gradient_clip_norm
        )
        self.critic_optimizer.step()

        with torch.no_grad():
            tau = self.config.tau
            for target, source in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(source, tau)

        return SACCriticRecalibrationMetrics(
            critic_loss=float(critic_loss.detach().cpu()),
            q_mean=float(torch.minimum(current_q1, current_q2).mean().detach().cpu()),
            target_q_mean=float(target_q.mean().detach().cpu()),
            critic_gradient_norm=float(torch.as_tensor(critic_grad).detach().cpu()),
        )

    def _update_continuous(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        # Keep the legacy SAC update algebra unchanged.
        torch = self.torch
        functional = self.functional
        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(batch.rewards, device=self.device, dtype=torch.float32).unsqueeze(
            1
        )
        next_obs = torch.as_tensor(batch.next_observations, device=self.device, dtype=torch.float32)
        terminated = torch.as_tensor(
            batch.terminated, device=self.device, dtype=torch.float32
        ).unsqueeze(1)
        discounts = self._bootstrap_discounts(batch)

        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs, generator=generator)
            target_q1, target_q2 = self.target_critic(next_obs, next_actions)
            target_value = torch.minimum(target_q1, target_q2) - self.alpha.detach() * next_log_prob
            target_q = rewards + discounts * (1.0 - terminated) * target_value

        current_q1, current_q2 = self.critic(obs, actions)
        critic_loss = functional.mse_loss(current_q1, target_q) + functional.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.gradient_clip_norm
        )
        self.critic_optimizer.step()

        policy_actions, log_prob = self.actor.sample(obs, generator=generator)
        policy_q1, policy_q2 = self.critic(obs, policy_actions)
        actor_loss = (self.alpha.detach() * log_prob - torch.minimum(policy_q1, policy_q2)).mean()
        actor_grad, actor_applied, actor_rolled_back, actor_step_kl = self._actor_optimizer_step(
            actor_loss, obs, update_due=True
        )

        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            tau = self.config.tau
            for target, source in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(source, tau)
        self.updates += 1
        return SACMetrics(
            critic_loss=float(critic_loss.detach().cpu()),
            actor_loss=float(actor_loss.detach().cpu()),
            entropy_alpha_loss=float(alpha_loss.detach().cpu()),
            entropy_alpha=float(self.alpha.detach().cpu()),
            policy_entropy=float((-log_prob.mean()).detach().cpu()),
            q_mean=float(torch.minimum(current_q1, current_q2).mean().detach().cpu()),
            target_q_mean=float(target_q.mean().detach().cpu()),
            critic_gradient_norm=float(torch.as_tensor(critic_grad).detach().cpu()),
            actor_gradient_norm=float(torch.as_tensor(actor_grad).detach().cpu()),
            base_actor_loss=float(actor_loss.detach().cpu()),
            reference_kl=0.0,
            weighted_reference_kl=0.0,
            actor_update_applied=actor_applied,
            step_kl=actor_step_kl,
            actor_update_rolled_back=actor_rolled_back,
        )

    def _update_hybrid(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        torch = self.torch
        functional = self.functional
        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        env_actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        critic_actions = self._env_actions_to_critic_features(env_actions)
        rewards = torch.as_tensor(batch.rewards, device=self.device, dtype=torch.float32).unsqueeze(
            1
        )
        next_obs = torch.as_tensor(batch.next_observations, device=self.device, dtype=torch.float32)
        terminated = torch.as_tensor(
            batch.terminated, device=self.device, dtype=torch.float32
        ).unsqueeze(1)
        discounts = self._bootstrap_discounts(batch)

        with torch.no_grad():
            next_steering, next_steer_logp, next_probs, next_log_probs = self.actor.steering_sample(
                next_obs,
                generator=generator,
            )
            tq1_modes, tq2_modes = self._hybrid_q_all_modes(
                self.target_critic,
                next_obs,
                next_steering,
            )
            min_target_modes = torch.minimum(tq1_modes, tq2_modes)
            mode_logp = next_steer_logp + next_log_probs
            target_value = (next_probs * (min_target_modes - self.alpha.detach() * mode_logp)).sum(
                dim=1, keepdim=True
            )
            target_q = rewards + discounts * (1.0 - terminated) * target_value

        current_q1, current_q2 = self.critic(obs, critic_actions)
        critic_loss = functional.mse_loss(current_q1, target_q) + functional.mse_loss(
            current_q2, target_q
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.gradient_clip_norm
        )
        self.critic_optimizer.step()

        steering, steer_logp, pedal_probs, pedal_log_probs = self.actor.steering_sample(
            obs,
            generator=generator,
        )
        pq1_modes, pq2_modes = self._hybrid_q_all_modes(self.critic, obs, steering)
        min_policy_modes = torch.minimum(pq1_modes, pq2_modes)
        mode_logp = steer_logp + pedal_log_probs
        base_actor_loss = (
            (pedal_probs * (self.alpha.detach() * mode_logp - min_policy_modes)).sum(dim=1).mean()
        )

        reference_kl = self._reference_policy_kl(obs)
        weighted_reference_kl = (
            self.torch.zeros((), device=self.device, dtype=self.torch.float32)
            if self.policy_guard is None
            else self.policy_guard.kl_coefficient * reference_kl
        )
        if self.policy_guard is None:
            actor_loss = base_actor_loss
            actor_update_due = True
        else:
            if self.reference_actor is None:
                raise RuntimeError("policy guard is enabled but reference actor is missing")
            # Within the trust region, RL is still optimized normally with a KL tether.
            # If the live policy reaches the emergency boundary, Q/entropy pressure is
            # temporarily removed and the actor is pulled only toward the frozen reference.
            if float(reference_kl.detach().cpu()) >= self.policy_guard.max_reference_kl:
                actor_loss = weighted_reference_kl
            else:
                actor_loss = base_actor_loss + weighted_reference_kl
            actor_update_due = self._policy_guard_actor_update_due()

        actor_grad, actor_applied, actor_rolled_back, actor_step_kl = self._actor_optimizer_step(
            actor_loss, obs, update_due=actor_update_due
        )

        expected_log_prob = steer_logp + (pedal_probs * pedal_log_probs).sum(dim=1, keepdim=True)
        alpha_loss = -(self.log_alpha * (expected_log_prob.detach() + self.target_entropy)).mean()
        alpha_update_due = (
            self.policy_guard is None
            or not self.policy_guard.freeze_alpha_with_actor
            or actor_applied
        )
        if alpha_update_due:
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()
        else:
            self.alpha_optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            tau = self.config.tau
            for target, source in zip(
                self.target_critic.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(source, tau)
            if self.policy_guard is not None:
                self.policy_guard_last_kl = float(self._reference_policy_kl(obs).detach().cpu())

        self.updates += 1
        return SACMetrics(
            critic_loss=float(critic_loss.detach().cpu()),
            actor_loss=float(actor_loss.detach().cpu()),
            entropy_alpha_loss=float(alpha_loss.detach().cpu()),
            entropy_alpha=float(self.alpha.detach().cpu()),
            policy_entropy=float((-expected_log_prob.mean()).detach().cpu()),
            q_mean=float(torch.minimum(current_q1, current_q2).mean().detach().cpu()),
            target_q_mean=float(target_q.mean().detach().cpu()),
            critic_gradient_norm=float(torch.as_tensor(critic_grad).detach().cpu()),
            actor_gradient_norm=float(torch.as_tensor(actor_grad).detach().cpu()),
            base_actor_loss=float(base_actor_loss.detach().cpu()),
            reference_kl=float(reference_kl.detach().cpu()),
            weighted_reference_kl=float(weighted_reference_kl.detach().cpu()),
            actor_update_applied=actor_applied,
            step_kl=actor_step_kl,
            actor_update_rolled_back=actor_rolled_back,
        )

    def _update_crossq(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None = None,
    ) -> SACMetrics:
        """Apply one fixed-recipe hybrid CrossQ update.

        Exactly one categorical next pedal mode is sampled per replay row.  Concatenating
        those ``B`` rows with the ``B`` current replay rows gives the critic one training
        forward with balanced shared BRN statistics.  The next half is detached only after
        that joint forward; the live critic therefore supplies the target without a target
        network while gradients remain confined to the current half.
        """

        if not self.crossq or self.target_critic is not None:
            raise RuntimeError("CrossQ update requires the target-free CrossQ learner")
        torch = self.torch
        functional = self.functional
        obs = torch.as_tensor(batch.observations, device=self.device, dtype=torch.float32)
        env_actions = torch.as_tensor(batch.actions, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(
            batch.rewards, device=self.device, dtype=torch.float32
        ).unsqueeze(1)
        next_obs = torch.as_tensor(
            batch.next_observations, device=self.device, dtype=torch.float32
        )
        terminated = torch.as_tensor(
            batch.terminated, device=self.device, dtype=torch.float32
        ).unsqueeze(1)
        batch_size = rewards.shape[0]
        if batch_size < 1 or (
            obs.shape != (batch_size, self.observation_dim)
            or next_obs.shape != (batch_size, self.observation_dim)
            or env_actions.shape != (batch_size, self.action_dim)
            or terminated.shape != (batch_size, 1)
        ):
            raise ValueError("CrossQ replay batch shape mismatch")
        self._require_finite("replay tensor", obs, env_actions, rewards, next_obs, terminated)
        if not bool(((terminated == 0.0) | (terminated == 1.0)).all().item()):
            raise ValueError("CrossQ terminated flags must be binary")
        if not bool(((env_actions[:, 1:] == 0.0) | (env_actions[:, 1:] == 1.0)).all().item()):
            raise ValueError("CrossQ replay pedal actions must be binary")
        if not bool((env_actions[:, 0].abs() <= 1.0).all().item()):
            raise ValueError("CrossQ replay steering actions must be bounded")
        raw_steps = getattr(batch, "n_steps", None)
        if raw_steps is None:
            raise ValueError("CrossQ replay rows require explicit one-step horizons")
        observed_steps = np.asarray(raw_steps)
        if (
            observed_steps.shape != batch.rewards.shape
            or not np.issubdtype(observed_steps.dtype, np.integer)
            or np.any(observed_steps != 1)
        ):
            raise ValueError("CrossQ replay rows must all be one-step transitions")
        discounts = self._bootstrap_discounts(batch)
        critic_actions = self._env_actions_to_critic_features(env_actions)

        actor_was_training = bool(self.actor.training)
        critic_was_training = bool(self.critic.training)
        try:
            self.actor.eval()
            with torch.no_grad():
                (
                    next_steering,
                    next_steer_log_prob,
                    next_pedal_probs,
                    next_pedal_log_probs,
                ) = self.actor.steering_sample(next_obs, generator=generator)
                next_pedal_index = torch.multinomial(
                    next_pedal_probs,
                    num_samples=1,
                    replacement=True,
                    generator=generator,
                )
                next_one_hot = functional.one_hot(
                    next_pedal_index.squeeze(1), num_classes=self.pedal_modes
                ).to(dtype=next_steering.dtype)
                next_critic_actions = torch.cat((next_steering, next_one_hot), dim=1)
                next_log_prob = next_steer_log_prob + next_pedal_log_probs.gather(
                    1, next_pedal_index
                )
                self._require_finite(
                    "next-policy tensor",
                    next_steering,
                    next_pedal_probs,
                    next_log_prob,
                )

            self.critic.train()
            joint_observations = torch.cat((obs, next_obs), dim=0)
            joint_actions = torch.cat((critic_actions, next_critic_actions), dim=0)
            joint_q1, joint_q2 = self.critic(joint_observations, joint_actions)
            expected_joint_shape = (2 * batch_size, 1)
            if joint_q1.shape != expected_joint_shape or joint_q2.shape != expected_joint_shape:
                raise RuntimeError("CrossQ critic output shape mismatch")
            current_q1, next_q1 = joint_q1.split(batch_size, dim=0)
            current_q2, next_q2 = joint_q2.split(batch_size, dim=0)
            with torch.no_grad():
                next_value = torch.minimum(next_q1.detach(), next_q2.detach())
                next_value = next_value - self.alpha.detach() * next_log_prob
                target_q = rewards + discounts * (1.0 - terminated) * next_value
            self._require_finite(
                "critic tensor", current_q1, current_q2, next_q1, next_q2, target_q
            )
            critic_loss = 0.5 * (
                functional.mse_loss(current_q1, target_q)
                + functional.mse_loss(current_q2, target_q)
            )
            self._require_finite("critic loss", critic_loss)
            self.critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            self._require_finite_gradients("critic", self.critic.parameters())
            critic_gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.gradient_clip_norm
            )
            self._require_finite(
                "critic gradient norm", torch.as_tensor(critic_gradient_norm)
            )
            self.critic_optimizer.step()
            self._require_finite("critic parameter", *tuple(self.critic.parameters()))

            fixed_delay_due = (self.crossq_critic_updates + 1) % CROSSQ_POLICY_DELAY == 0
            guard_due = self._policy_guard_actor_update_due() if fixed_delay_due else False
            actor_update_due = fixed_delay_due and guard_due
            # The critic step is already durable at this point. Advance its exact counters
            # before the delayed actor term so any later fail-closed exception still leaves a
            # self-consistent critic/BRN/optimizer checkpoint rather than an understated age.
            self.crossq_critic_updates += 1
            self.updates += 1
            zero = torch.zeros((), device=self.device, dtype=torch.float32)
            actor_loss = zero
            base_actor_loss = zero
            reference_kl = zero
            weighted_reference_kl = zero
            alpha_loss = zero
            actor_gradient_norm = zero
            actor_update_applied = False
            actor_update_rolled_back = False
            actor_step_kl: float | None = 0.0
            expected_log_prob = next_log_prob

            if actor_update_due:
                self.actor.train()
                self.critic.eval()
                steering, steer_log_prob, pedal_probs, pedal_log_probs = (
                    self.actor.steering_sample(obs, generator=generator)
                )
                policy_q1_modes, policy_q2_modes = self._hybrid_q_all_modes(
                    self.critic, obs, steering
                )
                conservative_policy_q = torch.minimum(policy_q1_modes, policy_q2_modes)
                mode_log_prob = steer_log_prob + pedal_log_probs
                base_actor_loss = (
                    (
                        pedal_probs
                        * (self.alpha.detach() * mode_log_prob - conservative_policy_q)
                    )
                    .sum(dim=1)
                    .mean()
                )
                reference_kl = self._reference_policy_kl(obs)
                weighted_reference_kl = (
                    zero
                    if self.policy_guard is None
                    else self.policy_guard.kl_coefficient * reference_kl
                )
                actor_loss = (
                    base_actor_loss
                    if self.policy_guard is None
                    else (
                        weighted_reference_kl
                        if float(reference_kl.detach().cpu())
                        >= self.policy_guard.max_reference_kl
                        else base_actor_loss + weighted_reference_kl
                    )
                )
                self._require_finite("actor loss", actor_loss, base_actor_loss, reference_kl)
                self.crossq_actor_update_attempts += 1
                (
                    actor_gradient_norm,
                    actor_update_applied,
                    actor_update_rolled_back,
                    actor_step_kl,
                ) = self._actor_optimizer_step(actor_loss, obs, update_due=True)
                if actor_update_applied:
                    self.crossq_actor_updates_applied += 1
                if actor_update_rolled_back:
                    self.crossq_actor_updates_rolled_back += 1

                expected_log_prob = steer_log_prob + (
                    pedal_probs * pedal_log_probs
                ).sum(dim=1, keepdim=True)
                alpha_loss = -(
                    self.log_alpha * (expected_log_prob.detach() + self.target_entropy)
                ).mean()
                self._require_finite("entropy temperature loss", alpha_loss, expected_log_prob)
                alpha_update_due = (
                    self.policy_guard is None
                    or not self.policy_guard.freeze_alpha_with_actor
                    or actor_update_applied
                )
                if alpha_update_due:
                    self.alpha_optimizer.zero_grad(set_to_none=True)
                    alpha_loss.backward()
                    self._require_finite_gradients("entropy temperature", (self.log_alpha,))
                    self.alpha_optimizer.step()
                    self.crossq_alpha_updates += 1
                    self._require_finite("entropy temperature", self.log_alpha, self.alpha)
                else:
                    self.alpha_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    if self.policy_guard is not None:
                        self.policy_guard_last_kl = float(self._reference_policy_kl(obs).cpu())
            else:
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.alpha_optimizer.zero_grad(set_to_none=True)

            validate_crossq_critic_state(
                self.critic,
                critic_updates=self.crossq_critic_updates,
                torch=torch,
            )
            critic_disagreement = (current_q1 - current_q2).abs().mean()
            self._require_finite("CrossQ diagnostic", critic_disagreement)
            return SACMetrics(
                critic_loss=float(critic_loss.detach().cpu()),
                actor_loss=float(actor_loss.detach().cpu()),
                entropy_alpha_loss=float(alpha_loss.detach().cpu()),
                entropy_alpha=float(self.alpha.detach().cpu()),
                policy_entropy=float((-expected_log_prob.mean()).detach().cpu()),
                q_mean=float(torch.minimum(current_q1, current_q2).mean().detach().cpu()),
                target_q_mean=float(target_q.mean().detach().cpu()),
                critic_gradient_norm=float(
                    torch.as_tensor(critic_gradient_norm).detach().cpu()
                ),
                actor_gradient_norm=float(
                    torch.as_tensor(actor_gradient_norm).detach().cpu()
                ),
                base_actor_loss=float(base_actor_loss.detach().cpu()),
                reference_kl=float(reference_kl.detach().cpu()),
                weighted_reference_kl=float(weighted_reference_kl.detach().cpu()),
                actor_update_applied=actor_update_applied,
                quantile_spread=0.0,
                critic_disagreement=float(critic_disagreement.detach().cpu()),
                step_kl=actor_step_kl,
                actor_update_rolled_back=actor_update_rolled_back,
            )
        finally:
            self.actor.train(actor_was_training)
            self.critic.train(critic_was_training)

    def state_dict(self) -> dict[str, Any]:
        if self.crossq:
            validate_crossq_critic_state(
                self.critic,
                critic_updates=self.crossq_critic_updates,
                torch=self.torch,
            )
            validate_crossq_adam_optimizer(
                self.critic_optimizer,
                expected=self.crossq_critic_updates,
                expected_lr=self.config.critic_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                torch=self.torch,
                label="critic",
            )
            validate_crossq_adam_optimizer(
                self.actor_optimizer,
                expected=self.crossq_actor_updates_applied,
                expected_lr=self.config.actor_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                torch=self.torch,
                label="actor",
            )
            validate_crossq_adam_optimizer(
                self.alpha_optimizer,
                expected=self.crossq_alpha_updates,
                expected_lr=self.config.entropy_lr,
                expected_betas=CROSSQ_ALPHA_BETAS,
                torch=self.torch,
                label="alpha",
            )
        state = {
            "schema_version": CROSSQ_STATE_SCHEMA_VERSION if self.crossq else 1,
            "algorithm": self.config.name,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "seed": self.seed,
            "updates": self.updates,
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": (
                None if self.target_critic is None else self.target_critic.state_dict()
            ),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "numpy_random_state": np.random.get_state(),
            "python_random_state": random.getstate(),
            "torch_random_state": self.torch.random.get_rng_state(),
        }
        if self.crossq:
            initial_update_watermark = self.updates - self.crossq_critic_updates
            if initial_update_watermark < 0:
                raise RuntimeError("CrossQ critic updates exceed the learner update watermark")
            state["crossq"] = {
                "schema_version": 1,
                "recipe": crossq_recipe_payload(),
                "initial_update_watermark": initial_update_watermark,
                "critic_updates": self.crossq_critic_updates,
                "actor_update_attempts": self.crossq_actor_update_attempts,
                "actor_updates_applied": self.crossq_actor_updates_applied,
                "actor_updates_rolled_back": self.crossq_actor_updates_rolled_back,
                "alpha_updates": self.crossq_alpha_updates,
            }
        if self.temperature_control is not None:
            state["temperature_control"] = asdict(self.temperature_control)
        if self.policy_guard is not None:
            if (
                self.reference_actor is None
                or self.policy_guard_anchor_start_updates is None
                or self.policy_guard_unfreeze_update is None
            ):
                raise RuntimeError(
                    "policy guard checkpoint requested before reference configuration"
                )
            state["policy_guard"] = {
                "schema_version": 1,
                "config": asdict(self.policy_guard),
                "reference_actor": {
                    key: value.detach().cpu().clone()
                    for key, value in self.reference_actor.state_dict().items()
                },
                "anchor_start_updates": self.policy_guard_anchor_start_updates,
                "unfreeze_update": self.policy_guard_unfreeze_update,
                "last_kl": float(self.policy_guard_last_kl),
            }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected_schema = CROSSQ_STATE_SCHEMA_VERSION if self.crossq else 1
        if (
            state.get("schema_version") != expected_schema
            or state.get("algorithm") != self.config.name
        ):
            raise ValueError(f"incompatible {self.config.name} checkpoint")
        if state.get("observation_dim") != self.observation_dim:
            raise ValueError("checkpoint observation dimension mismatch")
        if state.get("action_dim") != self.action_dim:
            raise ValueError("checkpoint action dimension mismatch")
        if state.get("seed") != self.seed:
            raise ValueError("checkpoint SAC seed mismatch")
        observed_config = state.get("config")
        if not isinstance(observed_config, Mapping) or normalized_algorithm_config(
            observed_config
        ) != asdict(self.config):
            raise ValueError("checkpoint SAC configuration mismatch")
        temperature_state = state.get("temperature_control")
        if self.temperature_control is None:
            if "temperature_control" in state:
                raise ValueError("checkpoint temperature_control mode mismatch")
        elif (
            type(temperature_state) is not dict
            or set(temperature_state) != {"mode"}
            or type(temperature_state["mode"]) is not str
            or temperature_state != asdict(self.temperature_control)
        ):
            raise ValueError("checkpoint temperature_control mode mismatch or malformed metadata")
        try:
            updates = int(state["updates"])
            log_alpha = state["log_alpha"]
            numpy_random_state = state["numpy_random_state"]
            python_random_state = state["python_random_state"]
            torch_random_state = state["torch_random_state"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("incomplete SAC checkpoint state") from exc
        crossq_state: Mapping[str, Any] | None = None
        crossq_counters: dict[str, int] | None = None
        if self.crossq:
            raw_crossq_state = state.get("crossq")
            if not isinstance(raw_crossq_state, Mapping):
                raise ValueError("checkpoint CrossQ metadata is missing")
            crossq_state = raw_crossq_state
            crossq_counters = validate_crossq_state_metadata(state, expected_updates=updates)
        elif "crossq" in state:
            raise ValueError("historical SAC checkpoint unexpectedly contains CrossQ metadata")
        guard_state = state.get("policy_guard")
        if self.policy_guard is None:
            if guard_state is not None:
                raise ValueError("checkpoint has a policy guard but runtime config does not")
        else:
            if not isinstance(guard_state, Mapping):
                raise ValueError("checkpoint policy guard state is missing")
            if guard_state.get("schema_version") != 1:
                raise ValueError("checkpoint policy guard schema mismatch")
            if guard_state.get("config") != asdict(self.policy_guard):
                raise ValueError("checkpoint policy guard configuration mismatch")
        if updates < 0:
            raise ValueError("checkpoint SAC update count must be non-negative")
        if (
            not self.torch.is_tensor(log_alpha)
            or not log_alpha.is_floating_point()
            or tuple(log_alpha.shape) != ()
            or not bool(self.torch.isfinite(log_alpha).item())
        ):
            raise ValueError("checkpoint SAC entropy temperature is invalid")

        # Validate every floating model/optimizer value before mutating this learner.  A
        # structurally valid checkpoint containing NaN/Inf must never publish an unsafe actor
        # or defer failure until a randomly sampled replay update encounters the corruption.
        finite_sections = (
            "actor",
            "critic",
            "actor_optimizer",
            "critic_optimizer",
            "alpha_optimizer",
        )
        for section in finite_sections:
            if section not in state:
                raise ValueError("incomplete SAC checkpoint state")
            self._validate_checkpoint_finite(state[section], f"checkpoint {section}")
        if not self.crossq:
            if "target_critic" not in state:
                raise ValueError("incomplete SAC checkpoint state")
            self._validate_checkpoint_finite(state["target_critic"], "checkpoint target_critic")
        self._validate_checkpoint_finite(log_alpha, "checkpoint log_alpha")
        if self.policy_guard is not None:
            assert isinstance(guard_state, Mapping)
            if "reference_actor" not in guard_state:
                raise ValueError("checkpoint reference actor is missing")
            self._validate_checkpoint_finite(
                guard_state["reference_actor"],
                "checkpoint reference_actor",
            )

        try:
            numpy_probe = np.random.RandomState()
            numpy_probe.set_state(numpy_random_state)
            python_probe = random.Random()
            python_probe.setstate(python_random_state)
            torch_probe = self.torch.Generator(device="cpu")
            torch_probe.set_state(torch_random_state.cpu())
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("checkpoint SAC RNG state is invalid") from exc

        if self.crossq:
            assert crossq_counters is not None
            if self.policy_guard is not None:
                assert isinstance(guard_state, Mapping)
                raw_anchor = guard_state.get("anchor_start_updates")
                raw_unfreeze = guard_state.get("unfreeze_update")
                raw_last_kl = guard_state.get("last_kl")
                if (
                    isinstance(raw_anchor, bool)
                    or not isinstance(raw_anchor, int)
                    or isinstance(raw_unfreeze, bool)
                    or not isinstance(raw_unfreeze, int)
                    or isinstance(raw_last_kl, bool)
                    or not isinstance(raw_last_kl, (int, float))
                    or raw_anchor < 0
                    or raw_unfreeze < raw_anchor
                    or raw_unfreeze - raw_anchor != self.policy_guard.actor_freeze_updates
                    or not math.isfinite(float(raw_last_kl))
                    or float(raw_last_kl) < 0
                ):
                    raise ValueError("checkpoint policy guard counters are invalid")
            self._validate_module_state_compatible(
                self.actor, state["actor"], "checkpoint actor"
            )
            self._validate_module_state_compatible(
                self.critic, state["critic"], "checkpoint critic"
            )
            validate_crossq_critic_state_dict(
                state["critic"],
                critic_updates=crossq_counters["critic_updates"],
                torch=self.torch,
            )
            self._validate_optimizer_state_compatible(
                self.actor_optimizer,
                state["actor_optimizer"],
                expected=crossq_counters["actor_updates_applied"],
                expected_lr=self.config.actor_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                label="actor",
            )
            self._validate_optimizer_state_compatible(
                self.critic_optimizer,
                state["critic_optimizer"],
                expected=crossq_counters["critic_updates"],
                expected_lr=self.config.critic_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                label="critic",
            )
            self._validate_optimizer_state_compatible(
                self.alpha_optimizer,
                state["alpha_optimizer"],
                expected=crossq_counters["alpha_updates"],
                expected_lr=self.config.entropy_lr,
                expected_betas=CROSSQ_ALPHA_BETAS,
                label="alpha",
            )
            if self.policy_guard is not None:
                assert isinstance(guard_state, Mapping)
                self._validate_module_state_compatible(
                    self.actor,
                    guard_state["reference_actor"],
                    "checkpoint reference actor",
                )

        try:
            self.actor.load_state_dict(state["actor"], strict=True)
            self.critic.load_state_dict(state["critic"], strict=True)
            if self.target_critic is not None:
                self.target_critic.load_state_dict(state["target_critic"], strict=True)
            self.actor_optimizer.load_state_dict(state["actor_optimizer"])
            self.critic_optimizer.load_state_dict(state["critic_optimizer"])
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        except (KeyError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("invalid SAC model or optimizer state") from exc
        if self.policy_guard is not None:
            assert isinstance(guard_state, Mapping)
            reference_state = guard_state.get("reference_actor")
            if not isinstance(reference_state, Mapping):
                raise ValueError("checkpoint reference actor is missing")
            reference = copy.deepcopy(self.actor).to(self.device)
            try:
                reference.load_state_dict(reference_state, strict=True)
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ValueError("checkpoint reference actor is invalid") from exc
            reference.eval()
            for parameter in reference.parameters():
                parameter.requires_grad_(False)
            self.reference_actor = reference
            try:
                anchor_start = int(guard_state["anchor_start_updates"])
                unfreeze_update = int(guard_state["unfreeze_update"])
                last_kl = float(guard_state["last_kl"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("checkpoint policy guard counters are invalid") from exc
            if anchor_start < 0 or unfreeze_update < anchor_start:
                raise ValueError("checkpoint policy guard update bounds are invalid")
            if unfreeze_update - anchor_start != self.policy_guard.actor_freeze_updates:
                raise ValueError("checkpoint policy guard freeze interval mismatch")
            if not math.isfinite(last_kl) or last_kl < 0:
                raise ValueError("checkpoint policy guard KL is invalid")
            self.policy_guard_anchor_start_updates = anchor_start
            self.policy_guard_unfreeze_update = unfreeze_update
            self.policy_guard_last_kl = last_kl
        self._optimizer_to_device(self.actor_optimizer)
        self._optimizer_to_device(self.critic_optimizer)
        self._optimizer_to_device(self.alpha_optimizer)
        with self.torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        if self.temperature_control is not None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
        self.updates = updates
        if self.crossq:
            assert crossq_state is not None
            self.crossq_critic_updates = int(crossq_state["critic_updates"])
            self.crossq_actor_update_attempts = int(crossq_state["actor_update_attempts"])
            self.crossq_actor_updates_applied = int(crossq_state["actor_updates_applied"])
            self.crossq_actor_updates_rolled_back = int(
                crossq_state["actor_updates_rolled_back"]
            )
            self.crossq_alpha_updates = int(crossq_state["alpha_updates"])
            validate_crossq_critic_state(
                self.critic,
                critic_updates=self.crossq_critic_updates,
                torch=self.torch,
            )
            validate_crossq_adam_optimizer(
                self.critic_optimizer,
                expected=self.crossq_critic_updates,
                expected_lr=self.config.critic_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                torch=self.torch,
                label="critic",
            )
            validate_crossq_adam_optimizer(
                self.actor_optimizer,
                expected=self.crossq_actor_updates_applied,
                expected_lr=self.config.actor_lr,
                expected_betas=CROSSQ_ACTOR_CRITIC_BETAS,
                torch=self.torch,
                label="actor",
            )
            validate_crossq_adam_optimizer(
                self.alpha_optimizer,
                expected=self.crossq_alpha_updates,
                expected_lr=self.config.entropy_lr,
                expected_betas=CROSSQ_ALPHA_BETAS,
                torch=self.torch,
                label="alpha",
            )
        np.random.set_state(numpy_random_state)
        random.setstate(python_random_state)
        self.torch.random.set_rng_state(torch_random_state.cpu())

    def _validate_checkpoint_finite(self, value: Any, context: str) -> None:
        """Reject non-finite nested checkpoint values without changing learner state."""

        if self.torch.is_tensor(value):
            if (value.is_floating_point() or value.is_complex()) and not bool(
                self.torch.isfinite(value).all().item()
            ):
                raise ValueError(f"{context} contains non-finite values")
            return
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"{context} contains non-finite values")
            return
        if isinstance(value, Mapping):
            for key, nested in value.items():
                self._validate_checkpoint_finite(nested, f"{context}.{key}")
            return
        if isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                self._validate_checkpoint_finite(nested, f"{context}[{index}]")

    def _validate_module_state_compatible(
        self,
        module: Any,
        candidate: Any,
        context: str,
    ) -> None:
        if not isinstance(candidate, Mapping):
            raise ValueError(f"{context} must be a mapping")
        expected = module.state_dict()
        if set(candidate) != set(expected):
            raise ValueError(f"{context} keys are incompatible")
        for key, expected_tensor in expected.items():
            observed = candidate[key]
            if (
                not self.torch.is_tensor(observed)
                or observed.dtype != expected_tensor.dtype
                or tuple(observed.shape) != tuple(expected_tensor.shape)
            ):
                raise ValueError(f"{context}.{key} is incompatible")

    def _validate_optimizer_state_compatible(
        self,
        optimizer: Any,
        candidate: Any,
        *,
        expected: int,
        expected_lr: float,
        expected_betas: tuple[float, float],
        label: str,
    ) -> None:
        validate_crossq_adam_state_dict(
            candidate,
            optimizer=optimizer,
            expected=expected,
            expected_lr=expected_lr,
            expected_betas=expected_betas,
            torch=self.torch,
            label=label,
        )

    def _optimizer_to_device(self, optimizer: Any) -> None:
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if self.torch.is_tensor(value):
                    optimizer_state[key] = value.to(self.device)

    def actor_state_cpu(self) -> dict[str, Any]:
        return {key: value.detach().cpu().clone() for key, value in self.actor.state_dict().items()}


def migrate_four_mode_actor_head_to_three(
    source_actor_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Prepare a legacy four-row actor for exact three-physical-mode interpretation.

    The returned state deliberately retains all four affine rows unchanged. A learner configured
    with ``pedal_modes=3`` interprets them as physical logits
    ``[logaddexp(coast, joint), gas, brake]``. Its probabilities are therefore exactly
    ``[p_coast + p_joint, p_gas, p_brake]`` and it can never emit the old joint-pedal action.
    Keeping the fourth latent row avoids the impossible task of expressing a general log-sum-exp
    with one affine coast row. Critics and optimizer moments still cannot migrate because critic
    action dimensions and actor semantics changed; callers must rebuild them. Historical replay
    must be discarded, and three-mode critic ingestion fails closed on any joint-pedal row.
    """

    torch, _nn, _functional = _torch()
    if not isinstance(source_actor_state, Mapping):
        raise ValueError("four-to-three migration actor state must be a mapping")
    try:
        weight = source_actor_state["pedal_logits.weight"]
        bias = source_actor_state["pedal_logits.bias"]
    except KeyError as exc:
        raise ValueError("four-to-three migration pedal head is missing") from exc
    if (
        not torch.is_tensor(weight)
        or not torch.is_tensor(bias)
        or weight.ndim != 2
        or weight.shape[0] != 4
        or bias.shape != (4,)
    ):
        raise ValueError("four-to-three migration requires a four-row pedal head")
    if not bool(torch.isfinite(weight).all().item()) or not bool(torch.isfinite(bias).all().item()):
        raise ValueError("four-to-three migration pedal head contains non-finite values")

    migrated: dict[str, Any] = {}
    for name, value in source_actor_state.items():
        if not torch.is_tensor(value):
            raise ValueError(f"four-to-three migration actor tensor {name} is invalid")
        migrated[name] = value.detach().cpu().clone()
    return migrated


def _copy_linear(
    old_state: Mapping[str, Any], new_state: dict[str, Any], old_prefix: str, new_prefix: str
) -> None:
    for suffix in ("weight", "bias"):
        old_key = f"{old_prefix}.{suffix}"
        new_key = f"{new_prefix}.{suffix}"
        if old_key not in old_state or new_key not in new_state:
            raise ValueError(f"missing migration tensor {old_key} -> {new_key}")
        observed = old_state[old_key]
        expected = new_state[new_key]
        if observed.shape != expected.shape:
            raise ValueError(f"migration tensor shape mismatch {old_key} -> {new_key}")
        new_state[new_key] = observed.detach().cpu().clone()


def migrate_continuous_sac_state_to_hybrid(
    source_state: Mapping[str, Any],
    *,
    target_config: AlgorithmConfig,
) -> dict[str, Any]:
    """Convert a trained continuous SAC state into the hybrid pedal architecture.

    Hidden actor layers and the steering distribution are transferred. The pedal categorical
    head is initialized from the learned throttle-vs-brake mean preference. Both critics are
    transformed so Q values are exactly preserved for every pedal action representable by the
    target's configured mode count. Optimizer moments are deliberately reset because the
    parameterization changed; alpha value, update count, and saved RNG states are retained.
    """

    if source_state.get("schema_version") != 1 or source_state.get("algorithm") != "sac":
        raise ValueError("hybrid migration source must be a schema-v1 continuous SAC state")
    if source_state.get("action_dim") != 3:
        raise ValueError("hybrid migration source action dimension must be 3")
    if target_config.name != "hybrid_sac":
        raise ValueError("hybrid migration target algorithm must be hybrid_sac")
    source_config = source_state.get("config")
    if not isinstance(source_config, Mapping):
        raise ValueError("hybrid migration source has no algorithm config")
    # Every optimizer/hyperparameter setting except the algorithm name must stay fixed.
    expected_source_config = asdict(target_config)
    expected_source_config["name"] = "sac"
    normalized_source_config = normalized_algorithm_config(source_config)
    # Pedal modes do not parameterize the continuous source actor or critic. Allow this
    # otherwise-inert field to select either supported hybrid target architecture.
    normalized_source_config["pedal_modes"] = target_config.pedal_modes
    if normalized_source_config != expected_source_config:
        raise ValueError("hybrid migration target changes SAC settings beyond algorithm.name")

    observation_dim = int(source_state["observation_dim"])
    seed = int(source_state["seed"])
    # Branch creation may run on Windows where the ROCm learner device is unavailable. Build
    # the same architecture on CPU, then stamp the portable optimizer/model state with the
    # target cuda:0 configuration for strict WSL loading.
    construction_config = replace(target_config, device="cpu")
    target = SACLearner(observation_dim, construction_config, action_dim=3, seed=seed)
    torch = target.torch

    source_actor = source_state.get("actor")
    if not isinstance(source_actor, Mapping):
        raise ValueError("hybrid migration source actor is missing")
    target_actor = target.actor_state_cpu()

    # Old network layout: Linear/ReLU pairs followed by final Linear(6).
    # New trunk keeps the same hidden Linear/ReLU pairs.
    hidden_count = len(target_config.hidden_sizes)
    for layer_index in range(hidden_count):
        old_index = 2 * layer_index
        _copy_linear(source_actor, target_actor, f"network.{old_index}", f"trunk.{old_index}")

    old_final_index = 2 * hidden_count
    old_w = source_actor[f"network.{old_final_index}.weight"].detach().cpu()
    old_b = source_actor[f"network.{old_final_index}.bias"].detach().cpu()
    if old_w.shape[0] != 6 or old_b.shape != (6,):
        raise ValueError("continuous SAC actor final layer is not the expected six outputs")

    # Steering mean/log-std rows are old rows 0 and 3.
    target_actor["steering_head.weight"] = torch.stack((old_w[0], old_w[3]), dim=0).clone()
    target_actor["steering_head.bias"] = torch.stack((old_b[0], old_b[3]), dim=0).clone()

    # Categorical pedal logits. Coast starts neutral. In the legacy four-mode target,
    # gas+brake also starts neutral because the source has no trustworthy joint preference.
    zeros_w = torch.zeros_like(old_w[1])
    zero_b = torch.zeros_like(old_b[1])
    pedal_weights = [zeros_w, old_w[1] - old_w[2], old_w[2] - old_w[1]]
    pedal_biases = [zero_b, old_b[1] - old_b[2], old_b[2] - old_b[1]]
    # Both physical schemas use the legacy four-row actor head. Three-mode policies merge
    # this neutral fourth row into physical coast; four-mode policies expose it as joint.
    pedal_weights.append(zeros_w)
    pedal_biases.append(zero_b)
    target_actor["pedal_logits.weight"] = torch.stack(pedal_weights, dim=0).clone()
    target_actor["pedal_logits.bias"] = torch.stack(pedal_biases, dim=0).clone()
    target.actor.load_state_dict(target_actor, strict=True)

    def migrate_critic(source_critic: Mapping[str, Any], destination: Any) -> dict[str, Any]:
        destination_state = {
            key: value.detach().cpu().clone() for key, value in destination.state_dict().items()
        }
        for q_name in ("q1", "q2"):
            # Hidden/output layers after the first have identical shapes and can copy directly.
            for layer_index in range(len(target_config.hidden_sizes)):
                sequential_index = 2 * layer_index
                if layer_index == 0:
                    old_weight = source_critic[f"{q_name}.{sequential_index}.weight"].detach().cpu()
                    new_weight = destination_state[f"{q_name}.{sequential_index}.weight"]
                    if (
                        old_weight.shape[1] != observation_dim + 3
                        or new_weight.shape[1] != observation_dim + 1 + target_config.pedal_modes
                    ):
                        raise ValueError(
                            "critic first-layer shape is incompatible with hybrid migration"
                        )
                    transformed = torch.zeros_like(new_weight)
                    transformed[:, :observation_dim] = old_weight[:, :observation_dim]
                    transformed[:, observation_dim] = old_weight[:, observation_dim]  # steering
                    # One-hot columns are coast, gas, brake, and (when configured) gas+brake.
                    transformed[:, observation_dim + 2] = old_weight[:, observation_dim + 1]  # gas
                    transformed[:, observation_dim + 3] = old_weight[
                        :, observation_dim + 2
                    ]  # brake
                    if target_config.pedal_modes == 4:
                        transformed[:, observation_dim + 4] = (
                            old_weight[:, observation_dim + 1] + old_weight[:, observation_dim + 2]
                        )  # gas+brake
                    destination_state[f"{q_name}.{sequential_index}.weight"] = transformed
                    destination_state[f"{q_name}.{sequential_index}.bias"] = (
                        source_critic[f"{q_name}.{sequential_index}.bias"].detach().cpu().clone()
                    )
                else:
                    _copy_linear(
                        source_critic,
                        destination_state,
                        f"{q_name}.{sequential_index}",
                        f"{q_name}.{sequential_index}",
                    )
            final_index = 2 * len(target_config.hidden_sizes)
            _copy_linear(
                source_critic,
                destination_state,
                f"{q_name}.{final_index}",
                f"{q_name}.{final_index}",
            )
        return destination_state

    source_critic = source_state.get("critic")
    source_target_critic = source_state.get("target_critic")
    if not isinstance(source_critic, Mapping) or not isinstance(source_target_critic, Mapping):
        raise ValueError("hybrid migration source critic state is missing")
    target.critic.load_state_dict(migrate_critic(source_critic, target.critic), strict=True)
    target.target_critic.load_state_dict(
        migrate_critic(source_target_critic, target.target_critic), strict=True
    )

    with torch.no_grad():
        target.log_alpha.copy_(source_state["log_alpha"].detach().to(target.device))
    target.updates = int(source_state["updates"])

    migrated = target.state_dict()
    migrated["config"] = asdict(target_config)
    # Reset optimizer states are intentionally kept from the freshly constructed hybrid learner.
    # Preserve source RNG snapshots exactly so branch RNG splitting is anchored to the source.
    migrated["numpy_random_state"] = copy.deepcopy(source_state["numpy_random_state"])
    migrated["python_random_state"] = copy.deepcopy(source_state["python_random_state"])
    migrated["torch_random_state"] = source_state["torch_random_state"].detach().cpu().clone()
    migrated["log_alpha"] = source_state["log_alpha"].detach().cpu().clone()
    migrated["updates"] = int(source_state["updates"])
    return migrated


def migrate_sac_actor_to_qrsac(
    source_state: Mapping[str, Any],
    *,
    target_config: AlgorithmConfig,
    target_policy_guard: PolicyGuardConfig | None = None,
    reference_actor_state: Mapping[str, Any] | None = None,
    anchor_start_updates: int | None = None,
    initialization_seed: int | None = None,
) -> dict[str, Any]:
    """Warm-start a fresh QR-SAC learner from only a compatible SAC-family actor.

    Quantile critics, target critics, all optimizers, and RNG streams are freshly initialized.
    The cumulative update counter is preserved because the distributed protocol treats it as
    a lineage watermark, not an optimizer age. Source critic tensors and optimizer moments
    are intentionally not interpreted as target state. A four-mode hybrid/QR actor may be
    exposed through three physical modes with
    :func:`migrate_four_mode_actor_head_to_three`, exactly merging legacy coast and joint-pedal
    probability into physical coast. That conversion still requires fresh three-mode critics
    and uncontaminated three-mode replay. The returned state is built on CPU but retains the
    requested target device in metadata for strict ROCm loading.
    """

    if source_state.get("schema_version") != 1:
        raise ValueError("QR-SAC migration source must use learner schema v1")
    source_algorithm = source_state.get("algorithm")
    if source_algorithm not in {"sac", "hybrid_sac", "qrsac"}:
        raise ValueError("QR-SAC migration source must be a SAC-family learner")
    if target_config.name != "qrsac" or target_config.critic_type != "quantile":
        raise ValueError("QR-SAC migration target must use quantile critics")
    if source_state.get("action_dim") != 3:
        raise ValueError("QR-SAC migration source action dimension must be 3")
    try:
        observation_dim = int(source_state["observation_dim"])
        seed = int(source_state["seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("QR-SAC migration source dimensions or seed are invalid") from exc
    if observation_dim <= 0 or seed < 0:
        raise ValueError("QR-SAC migration source dimensions or seed are invalid")
    source_config = source_state.get("config")
    if not isinstance(source_config, Mapping):
        raise ValueError("QR-SAC migration source has no algorithm config")
    normalized_source_config = normalized_algorithm_config(source_config)
    if tuple(normalized_source_config.get("hidden_sizes", ())) != target_config.hidden_sizes:
        raise ValueError("QR-SAC migration actor hidden sizes are incompatible")
    source_pedal_modes = normalized_source_config.get("pedal_modes")
    if (
        isinstance(source_pedal_modes, bool)
        or not isinstance(source_pedal_modes, int)
        or source_pedal_modes not in {3, 4}
    ):
        raise ValueError("QR-SAC migration source pedal modes are invalid")

    target_seed = seed if initialization_seed is None else initialization_seed
    if isinstance(target_seed, bool) or not isinstance(target_seed, int) or target_seed < 0:
        raise ValueError("QR-SAC migration initialization seed must be non-negative")
    construction_config = replace(target_config, device="cpu")
    target = SACLearner(
        observation_dim,
        construction_config,
        action_dim=3,
        seed=target_seed,
        policy_guard=target_policy_guard,
    )
    source_actor = source_state.get("actor")
    if not isinstance(source_actor, Mapping):
        raise ValueError("QR-SAC migration source actor is missing")

    if source_algorithm in {"hybrid_sac", "qrsac"}:
        if source_pedal_modes == target_config.pedal_modes:
            actor_for_target = source_actor
        elif source_pedal_modes == 4 and target_config.pedal_modes == 3:
            actor_for_target = migrate_four_mode_actor_head_to_three(source_actor)
        else:
            raise ValueError(
                "QR-SAC migration cannot synthesize a four-mode actor from three modes"
            )
        try:
            target.actor.load_state_dict(actor_for_target, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("QR-SAC migration hybrid actor is incompatible") from exc
    else:
        target_actor = target.actor_state_cpu()
        hidden_count = len(target_config.hidden_sizes)
        for layer_index in range(hidden_count):
            sequential_index = 2 * layer_index
            _copy_linear(
                source_actor,
                target_actor,
                f"network.{sequential_index}",
                f"trunk.{sequential_index}",
            )
        final_index = 2 * hidden_count
        try:
            old_weight = source_actor[f"network.{final_index}.weight"].detach().cpu()
            old_bias = source_actor[f"network.{final_index}.bias"].detach().cpu()
        except (AttributeError, KeyError) as exc:
            raise ValueError("QR-SAC migration continuous actor head is missing") from exc
        if old_weight.shape[0] != 6 or old_bias.shape != (6,):
            raise ValueError("QR-SAC migration continuous actor head is incompatible")
        target_actor["steering_head.weight"] = target.torch.stack(
            (old_weight[0], old_weight[3]),
            dim=0,
        ).clone()
        target_actor["steering_head.bias"] = target.torch.stack(
            (old_bias[0], old_bias[3]),
            dim=0,
        ).clone()
        zero_weight = target.torch.zeros_like(old_weight[1])
        zero_bias = target.torch.zeros_like(old_bias[1])
        pedal_weights = [
            zero_weight,
            old_weight[1] - old_weight[2],
            old_weight[2] - old_weight[1],
        ]
        pedal_biases = [
            zero_bias,
            old_bias[1] - old_bias[2],
            old_bias[2] - old_bias[1],
        ]
        pedal_weights.append(zero_weight)
        pedal_biases.append(zero_bias)
        target_actor["pedal_logits.weight"] = target.torch.stack(
            pedal_weights,
            dim=0,
        ).clone()
        target_actor["pedal_logits.bias"] = target.torch.stack(
            pedal_biases,
            dim=0,
        ).clone()
        try:
            target.actor.load_state_dict(target_actor, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("QR-SAC migration continuous actor is incompatible") from exc

    if not all(
        bool(target.torch.isfinite(parameter).all().item())
        for parameter in target.actor.parameters()
    ):
        raise ValueError("QR-SAC migration actor contains non-finite parameters")
    try:
        source_updates = int(source_state["updates"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("QR-SAC migration source update counter is invalid") from exc
    if source_updates < 0:
        raise ValueError("QR-SAC migration source update counter is invalid")
    target.updates = source_updates
    if target_policy_guard is None:
        if reference_actor_state is not None or anchor_start_updates is not None:
            raise ValueError("QR-SAC migration reference state requires a policy guard")
    else:
        reference_for_target = reference_actor_state
        if reference_for_target is not None and target_config.pedal_modes == 3:
            reference_bias = reference_for_target.get("pedal_logits.bias")
            if (
                reference_bias is not None
                and target.torch.is_tensor(reference_bias)
                and tuple(reference_bias.shape) == (4,)
            ):
                reference_for_target = migrate_four_mode_actor_head_to_three(reference_for_target)
        target.configure_reference_policy(
            target.actor_state_cpu() if reference_for_target is None else reference_for_target,
            anchor_start_updates=(
                source_updates if anchor_start_updates is None else anchor_start_updates
            ),
        )

    source_log_alpha = source_state.get("log_alpha")
    if source_log_alpha is not None:
        try:
            if tuple(source_log_alpha.shape) != () or not bool(
                target.torch.isfinite(source_log_alpha).item()
            ):
                raise ValueError("QR-SAC migration entropy temperature is invalid")
            with target.torch.no_grad():
                target.log_alpha.copy_(source_log_alpha.detach().to(target.device))
        except (AttributeError, RuntimeError, TypeError) as exc:
            raise ValueError("QR-SAC migration entropy temperature is invalid") from exc

    migrated = target.state_dict()
    migrated["config"] = asdict(target_config)
    migrated["log_alpha"] = target.log_alpha.detach().cpu().clone()
    migrated["updates"] = source_updates
    return migrated
