"""CrossQ (Bhatt et al., 2024, "CrossQ: Batch Normalization in Deep Reinforcement Learning
for Greater Sample Efficiency and Simplicity") for a GPU league's shared learner.

EXPERIMENTAL: not yet run on a map in this trainer.

CrossQ is SAC without target networks. Its critics batch-renormalise the input of every
layer, and the next state's value is taken by the critics themselves in the same forward pass
as the batch's own rows: (s, a) and (s', a') go through the critics together, so the
normalisation sees both, and the next half is then held fixed as the target. With that it
learns at one update per step of driving, with wide critics, a high learning rate and Adam's
first beta at 0.5.

This is the project's CrossQ (``crossq.py``, ``hybrid_crossq_v1`` of the old live-game
trainer, run alone with a reference-policy guard and one-step rows) brought to the league:

* the same numbers: critics of 2 x 2048 with batch renormalisation before every layer
  (momentum 0.01, epsilon 0.001, plain batch norm for the first 100,000 training forwards,
  then corrections up to r 3 and d 5), the driver learning on every 3rd update, Adam betas
  (0.5, 0.999) and (0.9, 0.999) for the temperature, one update per row; ``crossq.py``'s
  constants are the defaults below;
* the same update: one sampled next action per row (steering and one pedal choice), the
  joint forward of (s, a) and (s', a'), the smaller of the two critics' values minus the
  temperature's share as the target, half the summed squared errors as the loss, and the
  driver judged by the critics in evaluation mode (their running statistics);
* ADAPTED for the league: the driver is the league recipe's (``hidden_sizes``, for example
  256 x 256, CrossQ's own size) rather than the old 64 x 64; there is no reference-policy
  guard and no rollback of driver steps (the league's driver starts from nothing); the rows
  are the recipe's n-step rows (5 in the GPU league's recipes; the paper learns from
  one-step rows), discounted by gamma to each row's own steps as QR-SAC does here; gradients
  are clipped at a norm of 10 (the recipes' value; the paper does not clip); the
  temperature starts at 0.1 as QR-SAC's does (the paper's starts at 1); and the critics'
  normalisation is done for both critics in one batched product, without the read-backs
  from the graphics card that ``crossq.py``'s layer makes in every forward (the learner
  instead checks its losses and gradients once before each step).

The paper's batch is 256 and its learning rate 1e-3 for the driver, the critics and the
temperature; those are the defaults. One update per row is a cap here: ten cars drive about
4,500 rows a second, far more updates than a graphics card makes with critics this wide, so
in a league the learner simply learns as fast as it can.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from tmrl_speedrun.algorithms.crossq import (
    CROSSQ_ACTOR_CRITIC_BETAS,
    CROSSQ_ALPHA_BETAS,
    CROSSQ_BATCH_RENORM_DMAX,
    CROSSQ_BATCH_RENORM_EPSILON,
    CROSSQ_BATCH_RENORM_MOMENTUM,
    CROSSQ_BATCH_RENORM_RMAX,
    CROSSQ_BATCH_RENORM_WARMUP_FORWARDS,
    CROSSQ_CRITIC_HIDDEN_SIZES,
    CROSSQ_POLICY_DELAY,
    CROSSQ_UTD,
)
from tmrl_speedrun.algorithms.league_methods import (
    METHOD_CROSSQ,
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
class CrossQSettings:
    """CrossQ's settings. The defaults are the paper's (and ``crossq.py``'s), except where
    the module's notes say ADAPTED."""

    method: ClassVar[str] = METHOD_CROSSQ
    title: ClassVar[str] = "CrossQ"

    # The critics: two, each two layers of 2048, with batch renormalisation.
    critic_count: int = 2
    critic_hidden: tuple[int, ...] = CROSSQ_CRITIC_HIDDEN_SIZES
    batch_renorm_momentum: float = CROSSQ_BATCH_RENORM_MOMENTUM
    batch_renorm_epsilon: float = CROSSQ_BATCH_RENORM_EPSILON
    batch_renorm_warmup_forwards: int = CROSSQ_BATCH_RENORM_WARMUP_FORWARDS
    batch_renorm_rmax: float = CROSSQ_BATCH_RENORM_RMAX
    batch_renorm_dmax: float = CROSSQ_BATCH_RENORM_DMAX
    # Learning.
    batch_size: int = 256
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    entropy_lr: float = 1e-3
    adam_betas: tuple[float, float] = CROSSQ_ACTOR_CRITIC_BETAS
    alpha_betas: tuple[float, float] = CROSSQ_ALPHA_BETAS
    # The driver (and its temperature) learns on every this-many-th update (policy delay).
    actor_every: int = CROSSQ_POLICY_DELAY
    # At most this many critic updates for each row the cars drove (0: no cap).
    updates_per_row: float = CROSSQ_UTD
    # Rows in the replay before the first update (the paper's 5,000 steps).
    learning_starts: int = 5_000
    gradient_clip_norm: float = 10.0  # ADAPTED: the recipes' value; the paper does not clip
    # The driver goes out to the cars after this many updates.
    publish_every_updates: int = 20

    def __post_init__(self) -> None:
        settle(self)

    def problems(self) -> list[str]:
        found = common_problems(self)
        found += [
            problem
            for problem in (
                number_problem(self, "batch_renorm_momentum", 0.0, 1.0, open_low=True),
                number_problem(self, "batch_renorm_epsilon", 0.0, open_low=True),
                whole_problem(self, "batch_renorm_warmup_forwards", 0),
                number_problem(self, "batch_renorm_rmax", 1.0, open_low=False),
                number_problem(self, "batch_renorm_dmax", 0.0, open_low=False),
            )
            if problem
        ]
        return found

    def to_json(self) -> dict[str, Any]:
        return settings_to_json(self)

    @classmethod
    def from_json(cls, raw: Any) -> CrossQSettings:
        settings: CrossQSettings = settings_from_json(cls, raw)
        return settings

    @classmethod
    def from_toml(cls, path: Any) -> CrossQSettings:
        settings: CrossQSettings = settings_from_toml(cls, path)
        return settings

    def fingerprint(self) -> str:
        return settings_fingerprint(self)


class CrossQLeagueLearner(ActorCriticLeagueLearner):
    """CrossQ's critics (no target copy) with QR-SAC's driver."""

    method = METHOD_CROSSQ
    title = "CrossQ"
    keeps_target = False

    def _renorm(self) -> dict[str, Any]:
        settings = self.settings
        return {
            "momentum": settings.batch_renorm_momentum,
            "epsilon": settings.batch_renorm_epsilon,
            "warmup_forwards": settings.batch_renorm_warmup_forwards,
            "rmax": settings.batch_renorm_rmax,
            "dmax": settings.batch_renorm_dmax,
        }

    def _judge(self, values: Any) -> Any:
        return values.min(dim=0).values  # the more careful critic, as SAC takes it

    def _critic_loss(
        self, observations: Any, features: Any, rewards: Any, next_observations: Any, discount: Any
    ) -> tuple[Any, Any, Any]:
        """The joint forward: the batch's rows and their next states with one sampled next
        action each (steering and one pedal choice, so both halves have one row per row of
        the batch) go through the critics together, in training mode, once per update."""

        torch, functional = self.torch, self.functional
        size = rewards.shape[0]
        with torch.no_grad():
            steering, steer_log_prob, probs, log_probs = self.actor.steering_sample(
                next_observations
            )
            pedal = torch.multinomial(probs, num_samples=1, replacement=True)
            chosen = functional.one_hot(pedal.squeeze(1), num_classes=self.pedal_modes)
            next_features = torch.cat((steering, chosen.to(steering.dtype)), dim=1)
            next_log_prob = (steer_log_prob + log_probs.gather(1, pedal)).squeeze(1)
        self.critic.train()
        joint = self.critic(
            torch.cat((observations, next_observations), dim=0),
            torch.cat((features, next_features), dim=0),
        )
        current, following = joint[:, :size], joint[:, size:]
        with torch.no_grad():
            next_value = self._judge(following.detach()) - self.alpha.detach() * next_log_prob
            target = rewards + discount * next_value
        loss = 0.5 * (current - target).square().mean(dim=1).sum()
        return loss, current, target

    def _actor_step(self, observations: Any) -> None:
        """The driver is judged by the critics with their running statistics, so its step
        does not move the normalisation (one training forward per update)."""

        was_training = bool(self.critic.training)
        self.critic.eval()
        try:
            super()._actor_step(observations)
        finally:
            self.critic.train(was_training)
