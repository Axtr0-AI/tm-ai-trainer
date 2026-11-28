"""REDQ (Chen et al., 2021, "Randomized Ensembled Double Q-Learning: Learning Fast Without a
Model") for a GPU league's shared learner. It is the method the TMRL project trains its
Trackmania drivers with.

EXPERIMENTAL: not yet run on a map in this trainer.

REDQ is SAC with many critics (an ensemble of N = 10) that learn many times from each row
(an update-to-data ratio G = 20). What keeps so many updates from making the values too
hopeful is the target: for each update, M = 2 of the N target critics are drawn at random and
the smaller of their two values is taken, minus the temperature's share; all N critics learn
towards that one target. The driver is judged by the mean of all N critics, and it learns
once for every G critic updates (the paper's code: ``policy_update_delay`` = 20). Each critic
has a target copy that follows it by Polyak averaging (tau 0.005).

Here:

* the paper's numbers are the defaults: N 10, M 2, critics of 2 x 256, learning rate 3e-4
  for the driver, the critics and the temperature, Adam's usual betas, batch 256, tau 0.005,
  the driver learning on every 20th update, at most 20 critic updates per row driven, and
  5,000 rows before the first update;
* the driver is QR-SAC's (the recipe's ``hidden_sizes``, steering and four pedal choices), so
  a car drives it as it drives QR-SAC's; the target weighs every pedal choice by its chance
  (as QR-SAC's hybrid SAC does) with one sampled steering, and the driver's loss does the
  same with the critics' mean;
* ADAPTED: the rows are the recipe's n-step rows (the paper's are one step), discounted by
  gamma to each row's own steps; gradients are clipped at a norm of 10 (the recipes' value);
  the temperature starts at 0.1 as QR-SAC's does; and the ten critics run as one batched
  product, with the two target critics picked on the graphics card, so no update waits for
  the card except once before each step, to check that nothing is about to be stepped on
  that is not a number.

Twenty updates per row is a cap here, not a pace: ten cars drive about 4,500 rows a second,
far more than a graphics card can make twenty updates each for, so in a league the learner
learns as fast as it can and the real ratio is what its status reports ("updates_per_row").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from tmrl_speedrun.algorithms.league_methods import (
    METHOD_REDQ,
    ActorCriticLeagueLearner,
    common_problems,
    number_problem,
    settings_fingerprint,
    settings_from_json,
    settings_from_toml,
    settings_to_json,
    settle,
    whole_problem,
)


@dataclass(frozen=True, slots=True)
class REDQSettings:
    """REDQ's settings. The defaults are the paper's, except where the module's notes say
    ADAPTED."""

    method: ClassVar[str] = METHOD_REDQ
    title: ClassVar[str] = "REDQ"

    # The ensemble: N critics of two layers of 256, and M of their targets in each target.
    critic_count: int = 10
    target_subset: int = 2
    critic_hidden: tuple[int, ...] = (256, 256)
    tau: float = 0.005
    # Learning.
    batch_size: int = 256
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    entropy_lr: float = 3e-4
    adam_betas: tuple[float, float] = (0.9, 0.999)
    alpha_betas: tuple[float, float] = (0.9, 0.999)
    # The driver (and its temperature) learns on every this-many-th update.
    actor_every: int = 20
    # At most this many critic updates for each row the cars drove (G; 0: no cap).
    updates_per_row: float = 20.0
    learning_starts: int = 5_000
    gradient_clip_norm: float = 10.0  # ADAPTED: the recipes' value; the paper does not clip
    publish_every_updates: int = 20

    def __post_init__(self) -> None:
        settle(self)

    def problems(self) -> list[str]:
        found = common_problems(self)
        found += [
            problem
            for problem in (
                whole_problem(self, "target_subset", 1, 64),
                number_problem(self, "tau", 0.0, 1.0, open_low=True),
            )
            if problem
        ]
        count, subset = self.critic_count, self.target_subset
        if isinstance(count, int) and isinstance(subset, int) and not found and subset > count:
            found.append("target_subset must be at most critic_count")
        return found

    def to_json(self) -> dict[str, Any]:
        return settings_to_json(self)

    @classmethod
    def from_json(cls, raw: Any) -> REDQSettings:
        settings: REDQSettings = settings_from_json(cls, raw)
        return settings

    @classmethod
    def from_toml(cls, path: Any) -> REDQSettings:
        settings: REDQSettings = settings_from_toml(cls, path)
        return settings

    def fingerprint(self) -> str:
        return settings_fingerprint(self)


class REDQLearner(ActorCriticLeagueLearner):
    """REDQ's ensemble of critics, their target copies, and QR-SAC's driver."""

    method = METHOD_REDQ
    title = "REDQ"
    keeps_target = True

    def _judge(self, values: Any) -> Any:
        return values.mean(dim=0)  # the driver is judged by every critic's mean

    def _critic_loss(
        self, observations: Any, features: Any, rewards: Any, next_observations: Any, discount: Any
    ) -> tuple[Any, Any, Any]:
        """Two target critics drawn at random (on the graphics card), the smaller of their
        values for each pedal choice of the sampled next steering, weighed by the choices'
        chances; every critic learns towards it (their squared errors summed)."""

        torch, settings = self.torch, self.settings
        with torch.no_grad():
            steering, steer_log_prob, probs, log_probs = self.actor.steering_sample(
                next_observations
            )
            draw = torch.rand(settings.critic_count, generator=self.generator, device=self.device)
            members = draw.argsort()[: settings.target_subset]
            smallest = self._q_modes(
                self.target_critic, next_observations, steering, members
            ).min(dim=0).values
            entropy_share = self.alpha.detach() * (steer_log_prob + log_probs)
            next_value = (probs * (smallest - entropy_share)).sum(dim=1)
            target = rewards + discount * next_value
        current = self.critic(observations, features)
        loss = (current - target).square().mean(dim=1).sum()
        return loss, current, target

    def _after_critic_step(self) -> None:
        torch = self.torch
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target_critic.parameters()),
                list(self.critic.parameters()),
                self.settings.tau,
            )
