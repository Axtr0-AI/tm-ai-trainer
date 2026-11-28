"""The lean learner, waiting for the graphics card five times per update instead of fifty.

``LeanSACLearner`` groups the finite checks of the quantile update. Counted on 2026-11-21
with the leagues' recipe (four pedal modes, ``max_actor_step_kl`` set), one lean update
still waited for the card about fifty times, each about 0.15 ms on the league's GPU:

- the guard on the driver's step (``_actor_optimizer_step``) asks one question per gradient,
  one per weight tensor and eight more for the size of the step: about thirty waits;
- the fifteen numbers of ``SACMetrics`` are read back one at a time;
- the check that the ``terminated`` flags are 0 or 1 is a wait of its own.

Here the guard asks twice (are the gradients usable; did the step stay finite and small),
the metrics come back in one read together with the last checks, and the flag check joins
the first group. The decisions are the same ones made from the same numbers: a step is
taken, rolled back or refused exactly when ``SACLearner`` would.

The arithmetic is ``SACLearner``'s, in the same order, so the weights come out the same
bit for bit on the processor (``tests/test_fast_learner.py``); on the league's card, where
two lean runs agree to the last bit, ``tools/check_fast_learner.py equal`` is the check.

One more saving is there but switched off (``judge_drawn_choice_only``). For its targets
``SACLearner`` has the target critics judge every pedal choice of the next state (four
times the batch) and then keeps the one choice it draws per row. With the switch on, the
choice is drawn first, with the same random numbers in the same order, and only that
choice is judged. On the processor that gives the same bits. On the card a row judged
inside a smaller batch differs in its last bit, and Adam turns that into visibly
different weights within a few updates (0.0008 after 40 updates, where the weights had
moved 0.04): the same learning statistically, but no longer checkable bit for bit, so it
stays off until a league test shows it is worth having.

``algorithms/sac.py`` is not edited: this file replaces three of its methods for the
quantile update only, and every other kind of update runs as in ``LeanSACLearner``.
"""

from __future__ import annotations

import copy
from typing import Any

from tmrl_speedrun.algorithms.sac import SACMetrics, quantile_huber_loss, select_target_quantiles
from tmrl_speedrun.lean_learner import LeanSACLearner
from tmrl_speedrun.replay import ReplayBatch

FLAGS_NOT_BINARY = "QR-SAC terminated flags must be binary"


class FastSACLearner(LeanSACLearner):
    """``LeanSACLearner`` with the driver's guard, the metrics and the flag check grouped
    too."""

    # Set (on a subclass): the target critics judge only the pedal choice that was drawn.
    judge_drawn_choice_only = False

    # -- reading back ---------------------------------------------------------------

    def _require_finite(self, name: str, *tensors: Any) -> None:
        if self._grouping and name == "actor loss":
            # Read together with the guard's question about the gradients, still before
            # the driver's optimizer step (see _actor_optimizer_step).
            message = f"non-finite {name} in {self.config.name} update"
            isfinite = self.torch.isfinite
            self._noted.extend((message, isfinite(tensor).all()) for tensor in tensors)
            return
        super()._require_finite(name, *tensors)

    def _read_back_with(self, *values: Any) -> list[float]:
        """One wait for the card: every check noted so far and ``values`` (scalars) with
        them. Raises for the first failed check, in the order the checks were made."""

        torch = self.torch
        noted, self._noted = self._noted, []
        flags = [flag.to(dtype=torch.float32).reshape(()) for _message, flag in noted]
        scalars = [
            torch.as_tensor(value, dtype=torch.float32, device=self.device).detach().reshape(())
            for value in values
        ]
        if not flags and not scalars:
            return []
        self.read_backs += 1
        read = torch.stack([*flags, *scalars]).tolist()
        for (message, _flag), passed in zip(noted, read[: len(flags)], strict=True):
            if not passed:
                if message == FLAGS_NOT_BINARY:
                    raise ValueError(message)
                raise FloatingPointError(message)
        return [float(value) for value in read[len(flags) :]]

    def _read_back(self) -> None:
        if self._noted:
            self._read_back_with()

    def _optimizer_to_device(self, optimizer: Any) -> None:
        """As ``SACLearner``, but Adam's step counters stay on the processor.

        A new optimizer keeps them there. ``SACLearner`` moves every tensor of a loaded
        optimizer state to the card, the counters with them, and Adam then reads one back
        per weight tensor at every step (23 waits an update for the leagues' networks) for
        as long as that learner lives: after any resume, and for the driver's optimizer
        after its first rolled-back step. The counters hold the same numbers either way.
        """

        super()._optimizer_to_device(optimizer)
        for state in optimizer.state.values():
            step = state.get("step")
            if self.torch.is_tensor(step) and step.device.type != "cpu":
                state["step"] = step.cpu()

    # -- the critics' targets -------------------------------------------------------

    def _qrsac_critic_terms(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        if not self._grouping:
            return super()._qrsac_critic_terms(batch, generator=generator)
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
        self._noted.append((FLAGS_NOT_BINARY, ((terminated == 0.0) | (terminated == 1.0)).all()))

        critic_actions = self._env_actions_to_critic_features(env_actions)
        discounts = self._bootstrap_discounts(batch)
        with torch.no_grad():
            next_steering, next_steer_logp, next_probs, next_log_probs = self.actor.steering_sample(
                next_obs, generator=generator
            )
            if self.judge_drawn_choice_only:
                # The same two draws in the same order as SACLearner (steering, then the
                # pedal choice); only the judging of the choices not drawn is left out.
                next_pedal_index = torch.multinomial(
                    next_probs,
                    num_samples=1,
                    replacement=True,
                    generator=generator,
                )
                drawn_choice = self.functional.one_hot(
                    next_pedal_index.squeeze(1),
                    num_classes=self.pedal_modes,
                ).to(dtype=next_steering.dtype)
                target_q1, target_q2 = self.target_critic(
                    next_obs,
                    torch.cat((next_steering, drawn_choice), dim=-1),
                )
                target_values = select_target_quantiles(
                    target_q1,
                    target_q2,
                    drop_top_quantiles=self.config.drop_top_quantiles,
                )
            else:
                # Exactly SACLearner's targets: every choice judged, then one drawn.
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

    # -- the guard on the driver's step ---------------------------------------------

    def _actor_optimizer_step(
        self,
        actor_loss: Any,
        observations: Any,
        *,
        update_due: bool,
    ) -> tuple[Any, bool, bool, float | None]:
        threshold = self.config.max_actor_step_kl
        if not self._grouping or not update_due or threshold is None:
            # Nothing of the guard to group: check what is noted (the actor loss among it)
            # before the step, then do exactly what SACLearner does.
            self._read_back()
            return super()._actor_optimizer_step(actor_loss, observations, update_due=update_due)

        torch = self.torch
        actor_state = copy.deepcopy(self.actor.state_dict())
        optimizer_state = copy.deepcopy(self.actor_optimizer.state_dict())
        previous_distribution = self._actor_distribution_snapshot(observations)

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        actor_gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(),
            self.config.gradient_clip_norm,
        )
        gradients = [
            parameter.grad for parameter in self.actor.parameters() if parameter.grad is not None
        ]
        isfinite = torch.isfinite
        usable = isfinite(torch.as_tensor(actor_gradient_norm)).all()
        for gradient in gradients:
            usable = usable & isfinite(gradient).all()
        # First question, one wait: every check noted so far (the actor loss among them)
        # and whether the gradients can be stepped on.
        (gradients_finite,) = self._read_back_with(usable)
        if not gradients or not gradients_finite:
            self._restore_actor_update(actor_state, optimizer_state)
            return torch.zeros((), device=self.device), False, True, None

        self.actor_optimizer.step()
        weights_finite = torch.ones((), dtype=torch.bool, device=self.device)
        for parameter in self.actor.parameters():
            weights_finite = weights_finite & isfinite(parameter).all()
        with torch.no_grad():
            if self.hybrid:
                new_values = self.actor.parameters_for_distribution(observations)
            else:
                new_values = self.actor.distribution_parameters(observations)
            values_finite = torch.ones((), dtype=torch.bool, device=self.device)
            for value in (*previous_distribution, *new_values):
                values_finite = values_finite & isfinite(value).all()
            old_mean, old_log_std = previous_distribution[:2]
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
                old_log_probs = self.functional.log_softmax(previous_distribution[2], dim=-1)
                new_log_probs = self.functional.log_softmax(new_values[2], dim=-1)
                categorical_kl = (old_log_probs.exp() * (old_log_probs - new_log_probs)).sum(dim=1)
                total_kl = total_kl + categorical_kl
            mean_kl = total_kl.mean().clamp_min(0.0)
            kl_finite = values_finite & isfinite(mean_kl)
            # A step size that is not a number must not reach the read as one.
            safe_kl = torch.where(kl_finite, mean_kl, torch.zeros_like(mean_kl))
        # Second question, one wait: did the weights stay finite, and how big was the step.
        parameters_ok, kl_ok, kl_value = self._read_back_with(weights_finite, kl_finite, safe_kl)
        actor_step_kl: float | None = kl_value if kl_ok else None
        if not parameters_ok or actor_step_kl is None or actor_step_kl > threshold:
            self._restore_actor_update(actor_state, optimizer_state)
            return actor_gradient_norm, False, True, actor_step_kl
        return actor_gradient_norm, True, False, actor_step_kl

    # -- the update -----------------------------------------------------------------

    def _update_qrsac(
        self,
        batch: ReplayBatch,
        *,
        generator: Any | None = None,
    ) -> SACMetrics:
        if not self._grouping or self.policy_guard is not None:
            # The policy guard reads numbers of its own mid-update; it keeps SACLearner's
            # update (with the grouped checks and the faster targets above).
            return super()._update_qrsac(batch, generator=generator)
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
        weighted_reference_kl = torch.zeros((), device=self.device, dtype=torch.float32)
        actor_loss = base_actor_loss
        self._require_finite("actor loss", actor_loss, base_actor_loss, reference_kl)

        (
            actor_gradient_norm,
            actor_update_applied,
            actor_update_rolled_back,
            actor_step_kl,
        ) = self._actor_optimizer_step(actor_loss, obs, update_due=True)

        expected_log_prob = steer_log_prob + (pedal_probs * pedal_log_probs).sum(
            dim=1, keepdim=True
        )
        alpha_loss = -(self.log_alpha * (expected_log_prob.detach() + self.target_entropy)).mean()
        self._require_finite("entropy temperature loss", alpha_loss, expected_log_prob)
        if self.temperature_control is None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self._require_finite_gradients("entropy temperature", (self.log_alpha,))
            self.alpha_optimizer.step()
            self._require_finite("entropy temperature", self.log_alpha, self.alpha)
        else:
            self.alpha_optimizer.zero_grad(set_to_none=True)

        self._polyak_update_critic()
        with torch.no_grad():
            q1_expected = current_q1.mean(dim=-1)
            q2_expected = current_q2.mean(dim=-1)
            quantile_spread = 0.5 * (
                (current_q1.max(dim=-1).values - current_q1.min(dim=-1).values).mean()
                + (current_q2.max(dim=-1).values - current_q2.min(dim=-1).values).mean()
            )
            critic_disagreement = (q1_expected - q2_expected).abs().mean()
            # The last checks and every metric in one wait.
            (
                critic_loss_value,
                actor_loss_value,
                alpha_loss_value,
                alpha_value,
                entropy_value,
                q_mean_value,
                target_q_mean_value,
                critic_norm_value,
                actor_norm_value,
                base_actor_loss_value,
                reference_kl_value,
                weighted_reference_kl_value,
                quantile_spread_value,
                critic_disagreement_value,
            ) = self._read_back_with(
                critic_loss,
                actor_loss,
                alpha_loss,
                self.alpha,
                -expected_log_prob.mean(),
                torch.minimum(q1_expected, q2_expected).mean(),
                target_quantiles.mean(),
                critic_gradient_norm,
                actor_gradient_norm,
                base_actor_loss,
                reference_kl,
                weighted_reference_kl,
                quantile_spread,
                critic_disagreement,
            )

        self.updates += 1
        return SACMetrics(
            critic_loss=critic_loss_value,
            actor_loss=actor_loss_value,
            entropy_alpha_loss=alpha_loss_value,
            entropy_alpha=alpha_value,
            policy_entropy=entropy_value,
            q_mean=q_mean_value,
            target_q_mean=target_q_mean_value,
            critic_gradient_norm=critic_norm_value,
            actor_gradient_norm=actor_norm_value,
            base_actor_loss=base_actor_loss_value,
            reference_kl=reference_kl_value,
            weighted_reference_kl=weighted_reference_kl_value,
            actor_update_applied=actor_update_applied,
            quantile_spread=quantile_spread_value,
            critic_disagreement=critic_disagreement_value,
            step_kl=actor_step_kl,
            actor_update_rolled_back=actor_update_rolled_back,
        )
