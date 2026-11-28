"""Side-effect-free loss terms for a quarantined actor-only QR-SAC pilot.

The caller owns critic freezing, gradient limits, optimization and rollback. These
helpers never invoke a learner update or change optimizers, counters or parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.algorithms.sac import SACLearner


@dataclass(frozen=True, slots=True)
class ActorPilotLossTerms:
    loss: Any
    base_loss: Any
    reference_kl: Any
    weighted_reference_kl: Any
    policy_entropy: Any
    conservative_q_mean: Any


def _require_qrsac(learner: SACLearner) -> None:
    if learner.config.name != "qrsac" or not learner.hybrid or not learner.distributional:
        raise ValueError("actor pilot loss requires a hybrid quantile QR-SAC learner")


def _observations(learner: SACLearner, observations: Any) -> Any:
    torch = learner.torch
    raw = torch.as_tensor(observations, device=learner.device)
    if raw.ndim != 2 or raw.shape[0] <= 0 or raw.shape[1] != learner.observation_dim:
        raise ValueError("actor pilot observations must be a nonempty (batch, observation_dim)")
    if raw.is_complex() or not bool(torch.isfinite(raw).all().item()):
        raise ValueError("actor pilot observations must be finite real values")
    obs = raw.detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(obs).all().item()):
        raise ValueError("actor pilot observations must be finite float32 values")
    return obs


def actor_objective(
    learner: SACLearner,
    observations: Any,
    *,
    generator: Any,
) -> ActorPilotLossTerms:
    """Reproduce the existing QR-SAC actor objective with one private steering draw.

    All physical pedal modes remain in the expected entropy/Q objective. Quantiles
    are averaged within each critic before taking the conservative twin minimum,
    exactly as in ``SACLearner._update_qrsac``. Critic parameters must be frozen by
    the caller if it subsequently differentiates this objective.
    """
    _require_qrsac(learner)
    torch = learner.torch
    if not isinstance(generator, torch.Generator):
        raise ValueError("actor pilot objective requires an explicit private torch generator")
    obs = _observations(learner, observations)
    steering, steer_log_prob, pedal_probs, pedal_log_probs = learner.actor.steering_sample(
        obs, generator=generator,
    )
    policy_q1_modes, policy_q2_modes = learner._hybrid_q_all_modes(
        learner.critic, obs, steering,
    )
    policy_q1_expected = policy_q1_modes.mean(dim=-1)
    policy_q2_expected = policy_q2_modes.mean(dim=-1)
    conservative_policy_q = torch.minimum(policy_q1_expected, policy_q2_expected)
    mode_log_prob = steer_log_prob + pedal_log_probs
    base_loss = (
        (pedal_probs * (learner.alpha.detach() * mode_log_prob - conservative_policy_q))
        .sum(dim=1)
        .mean()
    )
    reference_kl = learner._reference_policy_kl(obs)
    weighted_reference_kl = (
        torch.zeros((), device=learner.device, dtype=torch.float32)
        if learner.policy_guard is None
        else learner.policy_guard.kl_coefficient * reference_kl
    )
    if learner.policy_guard is None:
        loss = base_loss
    else:
        if learner.reference_actor is None:
            raise RuntimeError("policy guard is enabled but reference actor is missing")
        loss = (
            weighted_reference_kl
            if float(reference_kl.detach().cpu()) >= learner.policy_guard.max_reference_kl
            else base_loss + weighted_reference_kl
        )
    expected_log_prob = steer_log_prob + (pedal_probs * pedal_log_probs).sum(
        dim=1, keepdim=True,
    )
    policy_entropy = -expected_log_prob.mean()
    conservative_q_mean = (pedal_probs * conservative_policy_q).sum(dim=1).mean()
    learner._require_finite(
        "actor pilot loss", loss, base_loss, reference_kl, weighted_reference_kl,
        policy_entropy, conservative_q_mean,
    )
    return ActorPilotLossTerms(
        loss=loss, base_loss=base_loss, reference_kl=reference_kl,
        weighted_reference_kl=weighted_reference_kl, policy_entropy=policy_entropy,
        conservative_q_mean=conservative_q_mean,
    )


def own_lap_loss(
    learner: SACLearner, observations: Any, requested_actions: Any,
) -> Any:
    """Fit own-lap steering means and conditional exclusive-mode pedal choices.

    Joint teacher actions are rejected. Cross-entropy uses only the first three
    distribution logits, equivalent to conditioning on no joint actuation. For
    ``joint_residual_v1`` those logits precede the separate joint-head normalizer,
    so neither that head nor the steering log-standard-deviation receives a direct
    auxiliary gradient. The shared trunk can still learn from both loss terms.
    """
    _require_qrsac(learner)
    torch = learner.torch
    obs = _observations(learner, observations)
    raw_actions = torch.as_tensor(requested_actions, device=learner.device)
    if raw_actions.shape != (obs.shape[0], 3):
        raise ValueError("own-lap requested actions must have shape (batch, 3)")
    if raw_actions.is_complex() or not bool(torch.isfinite(raw_actions).all().item()):
        raise ValueError("own-lap requested actions must be finite real values")
    if bool(((raw_actions[:, 0] < -1.0) | (raw_actions[:, 0] > 1.0)).any().item()):
        raise ValueError("own-lap requested steering must lie in [-1, 1]")
    pedals = raw_actions[:, 1:]
    if not bool(((pedals == 0) | (pedals == 1)).all().item()):
        raise ValueError("own-lap requested gas and brake must be discrete 0 or 1")
    if bool(((pedals[:, 0] == 1) & (pedals[:, 1] == 1)).any().item()):
        raise ValueError("own-lap teacher must contain zero joint gas+brake actions")
    actions = raw_actions.detach().to(dtype=torch.float32)
    steering_mean, _steering_log_std, logits = learner.actor.parameters_for_distribution(obs)
    learner._require_finite("own-lap actor outputs", steering_mean, logits)
    pedal_index = actions[:, 1].to(torch.long) + 2 * actions[:, 2].to(torch.long)
    steering_loss = learner.functional.mse_loss(torch.tanh(steering_mean), actions[:, 0:1])
    pedal_loss = learner.functional.cross_entropy(logits[:, :3], pedal_index)
    loss = steering_loss + pedal_loss
    learner._require_finite("own-lap loss", loss)
    return loss
