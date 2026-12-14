"""The fast learner's update, recorded once on the graphics card and then replayed.

``FastSACLearner`` still hands the card about 2,300 small jobs an update, one at a time,
and waits for it many times: its five grouped checks, plus waits hidden inside torch (the
constants ``quantile_huber_loss`` makes on the processor and copies over, six an update;
the two read-backs inside ``torch.multinomial``; the copy of the n-step counts). Each wait
empties the card's queue, so the card stands idle while the processor queues the next jobs.

Here the update is recorded once as a CUDA/HIP graph, and every later update is a single
replay: the processor hands over the whole update at once and does not wait for it.

To make an update recordable, and so that it learns what ``FastSACLearner`` learns:

- the batch is copied into fixed buffers on the card, which the graph reads;
- Adam runs in its "capturable" form, with its step counters on the card. Saved states
  are written as the plain form writes them, so either learner can load the other's files;
- no check is read during an update. Every check is collected on the card, and if one
  fails the update undoes itself there: the weights, the target critics, the temperature
  and Adam's running averages go back to how they were before it. The error is raised when
  the result is read, two updates later, with the same message as before. A non-finite
  weight is never published or saved, and ``state_dict`` reads every pending result first;
- the metrics come back two updates late (the charts don't mind);
- the entropy target is a number on the card, so ``follow_champion``'s changes reach the
  graph;
- the next pedal choice is drawn the way ``torch.multinomial`` draws one sample (the same
  random numbers and the same result), without its two read-backs;
- the quantile loss is ``quantile_huber_loss`` with its constants kept on the card.

Anything that replaces the learner's tensors (loading a saved state, the optimizers carried
over at a restart) is noticed before the next update, and the graph is recorded again.

On the processor nothing is recorded: the same update runs step by step and gives
``FastSACLearner``'s weights bit for bit (``tests/test_graph_learner.py``). On the card,
Adam's capturable form rounds in a slightly different order, so the weights agree to
rounding only; ``tools/check_graph_learner.py equal`` shows by how much.

Only the update the leagues run is recorded: QR-SAC with four pedal modes, plain layers, no
policy guard and no limit on the driver's step (the shared learner turns that limit off).
Everything else runs exactly as ``FastSACLearner`` runs it. ``algorithms/sac.py`` is not
edited.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics, select_target_quantiles
from tmrl_speedrun.fast_learner import FLAGS_NOT_BINARY, FastSACLearner
from tmrl_speedrun.replay import ReplayBatch

WARM_UP_UPDATES = 3  # updates run step by step before the first recording
READ_SLOTS = 2  # an update's checks and metrics are read this many updates later
STEPS_OUT_OF_RANGE = "replay n_steps are outside the configured return horizon"
BAD_CHOICE_ODDS = (
    "invalid multinomial distribution: probability tensor contains either `inf`, `nan` or "
    "element < 0, or a row of zeros"
)

# What one check is: its message, the error it raises, and a true/false tensor.
Check = tuple[str, type[Exception], Any]


@dataclass
class _Buffers:
    """One batch's place on the card: the graph always reads these same tensors."""

    size: int
    observations: Any
    actions: Any
    rewards: Any
    next_observations: Any
    terminated: Any
    n_steps: Any


@contextlib.contextmanager
def _distribution_checks_off(torch: Any) -> Iterator[None]:
    """``torch.distributions`` checks its numbers by reading them back; the league's learner
    process turns that off for good (``tools/shared_learner.py``), and a recording cannot
    read anything back. The arithmetic is the same either way."""

    distribution = torch.distributions.Distribution
    before = distribution._validate_args
    distribution._validate_args = False
    try:
        yield
    finally:
        distribution._validate_args = before


def as_saved_by_plain_adam(saved: dict[str, Any], torch: Any) -> dict[str, Any]:
    """A capturable Adam's ``state_dict`` written as the plain Adam writes it: step counters
    as numbers on the processor, and ``capturable`` off. The live optimizer is untouched."""

    def entry(values: dict[str, Any]) -> dict[str, Any]:
        return {
            name: (
                value.detach().to("cpu", copy=True)
                if name == "step" and torch.is_tensor(value)
                else value
            )
            for name, value in values.items()
        }

    return {
        "state": {index: entry(values) for index, values in saved["state"].items()},
        "param_groups": [{**group, "capturable": False} for group in saved["param_groups"]],
    }


class GraphSACLearner(FastSACLearner):
    """``FastSACLearner`` whose quantile update is recorded once on the card and replayed."""

    # Set (on a subclass) to run the same update step by step on the card instead.
    use_graphs = True
    # Set to False (on a subclass) for the plain Adam: then nothing can be recorded, and
    # on the card this is the check that the rewritten update is the fast learner's.
    capturable_adam = True
    # Set (on a subclass) to read checks two updates late also when nothing is recorded,
    # with the update undoing itself on a failed check: how the tests reach that part on
    # the processor.
    defer_checks = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        torch = self.torch

        def number(value: float) -> Any:
            return torch.tensor(value, dtype=torch.float32, device=self.device)

        kappa = float(self.config.quantile_huber_kappa)
        # quantile_huber_loss's constants, made once instead of six times an update.
        self._half, self._kappa, self._half_kappa = number(0.5), number(kappa), number(0.5 * kappa)
        self._entropy_target_value = float(self.target_entropy)
        self._entropy_target = number(self._entropy_target_value)
        self._buffers: dict[int, _Buffers] = {}
        self._backups: list[Any] | None = None
        self._backups_key: tuple[Any, ...] | None = None
        self._graph: Any | None = None
        self._graph_size: int | None = None
        self._graph_signature: tuple[Any, ...] | None = None
        self._graph_out: Any | None = None
        self._graph_messages: list[tuple[str, type[Exception]]] = []
        self._graph_backups: list[Any] = []
        self._stream: Any | None = None
        self._slots: list[tuple[Any, Any, list[tuple[str, type[Exception]]]] | None] = [
            None
        ] * READ_SLOTS
        self._hosts: list[Any | None] = [None] * READ_SLOTS
        self._next_slot = 0
        self._metrics: SACMetrics | None = None
        self._warm_ups_left = WARM_UP_UPDATES
        self.graph_captures = 0  # recordings made (more than one: the tensors were replaced)
        self.graph_replays = 0
        self.graph_error: str | None = None  # why recording failed; updates then run as before
        if self._capturable():
            for optimizer in self._optimizers():
                self._make_capturable(optimizer)

    # -- which update runs ------------------------------------------------------------

    def _optimizers(self) -> tuple[Any, Any, Any]:
        return self.actor_optimizer, self.critic_optimizer, self.alpha_optimizer

    def _capturable(self) -> bool:
        return bool(self.capturable_adam) and self.device.type == "cuda"

    def _rewritten(self) -> bool:
        """Is this the update rewritten here (the one the leagues run)?"""

        return (
            not self.crossq
            and self.distributional
            and self.hybrid
            and self.quantile_fractions is not None
            and self.target_critic is not None
            and self.policy_guard is None
            and self.config.max_actor_step_kl is None
            and self.pedal_modes == 4  # three modes read back a check of their own
            and not self.judge_drawn_choice_only
            and getattr(type(self), "network", None) is None  # plain layers only
        )

    def _graphs_wanted(self, generator: Any | None) -> bool:
        return (
            bool(self.use_graphs)
            and generator is None
            and self._capturable()
            and self.graph_error is None
            and hasattr(self.torch.cuda, "CUDAGraph")
        )

    def update(self, batch: ReplayBatch, *, generator: Any | None = None) -> SACMetrics:
        if not self._rewritten():
            self._drain()
            return super().update(batch, generator=generator)
        self._keep_capturable()
        buffers = self._fill(batch)
        self._follow_entropy_target()
        with _distribution_checks_off(self.torch):
            if self._graphs_wanted(generator):
                return self._graph_update(buffers)
            if self.defer_checks and self._optimizer_states_ready():
                state = self._state_tensors()
                out, messages = self._step(
                    buffers, generator, deferred=True, state=state, backups=self._backups_for(state)
                )
                self.updates += 1
                return self._post(out, messages)
            return self._step_now(buffers, generator)

    def _step_now(self, buffers: _Buffers, generator: Any | None) -> SACMetrics:
        self._drain()  # an older update's error comes first
        metrics = self._step(buffers, generator, deferred=False)
        assert isinstance(metrics, SACMetrics)
        self.updates += 1
        self._metrics = metrics
        return metrics

    def critic_only_update(self, *args: Any, **kwargs: Any) -> Any:
        self._drain()
        return super().critic_only_update(*args, **kwargs)

    # -- the recording ------------------------------------------------------------------

    def _graph_update(self, buffers: _Buffers) -> SACMetrics:
        if self._graph is not None and self._graph_signature != self._signature():
            self._drop_graph()  # a load replaced tensors the recording reads
        if self._graph is None:
            if self._warm_ups_left > 0 or not self._optimizer_states_ready():
                self._warm_ups_left = max(0, self._warm_ups_left - 1)
                return self._warm_up(buffers)
            if not self._capture(buffers):
                return self._step_now(buffers, None)
        elif buffers.size != self._graph_size:
            return self._step_now(buffers, None)  # an odd-sized batch runs step by step
        assert self._graph is not None and self._graph_out is not None
        self._graph.replay()
        self.graph_replays += 1
        self.updates += 1
        return self._post(self._graph_out, self._graph_messages)

    def _side_stream(self) -> Any:
        if self._stream is None:
            self._stream = self.torch.cuda.Stream(device=self.device)
        return self._stream

    def _warm_up(self, buffers: _Buffers) -> SACMetrics:
        """An update step by step on the stream the recording will use (torch's recipe: the
        libraries set themselves up there first)."""

        torch = self.torch
        self._drain()
        stream = self._side_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            metrics = self._step(buffers, None, deferred=False)
        torch.cuda.current_stream().wait_stream(stream)
        assert isinstance(metrics, SACMetrics)
        self.updates += 1
        self._metrics = metrics
        return metrics

    def _capture(self, buffers: _Buffers) -> bool:
        """Record one update. Nothing is learned while recording; the caller replays it."""

        torch = self.torch
        self._drain()
        state = self._state_tensors()
        backups = [tensor.detach().clone() for tensor in state]
        graph = torch.cuda.CUDAGraph()
        stream = self._side_stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                out, messages = self._step(
                    buffers, None, deferred=True, state=state, backups=backups
                )
        except Exception as exc:  # any failure: go on without recording
            self.graph_error = f"{type(exc).__name__}: {exc}"
            torch.cuda.synchronize()
            for optimizer in self._optimizers():
                optimizer.zero_grad(set_to_none=True)
            return False
        torch.cuda.current_stream().wait_stream(stream)
        self._graph, self._graph_out, self._graph_messages = graph, out, messages
        self._graph_backups, self._graph_size = backups, buffers.size
        self._graph_signature = self._signature()
        self.graph_captures += 1
        return True

    def _drop_graph(self) -> None:
        if self._graph is None:
            return
        self._drain()
        self.torch.cuda.synchronize()  # nothing of it may still be running
        self._graph = self._graph_out = None
        self._graph_backups, self._graph_messages = [], []
        self._graph_size = self._graph_signature = None

    def _signature(self) -> tuple[Any, ...]:
        """Where every tensor the recording reads lives, and the optimizers' settings."""

        signature: list[Any] = [tensor.data_ptr() for tensor in self._state_tensors()]
        for optimizer in self._optimizers():
            for group in optimizer.param_groups:
                signature.extend(
                    (
                        group["lr"],
                        tuple(group["betas"]),
                        group["eps"],
                        group["weight_decay"],
                        group.get("capturable"),
                        group.get("amsgrad"),
                        group.get("maximize"),
                        group.get("foreach"),
                    )
                )
        return tuple(signature)

    # -- Adam on the card ---------------------------------------------------------------

    def _make_capturable(self, optimizer: Any) -> bool:
        """Adam's capturable form, its step counters on the card. Returns whether anything
        had to change (a load put the plain form back)."""

        torch = self.torch
        changed = False
        for group in optimizer.param_groups:
            if not group.get("capturable", False):
                group["capturable"] = True
                changed = True
        for entry in optimizer.state.values():
            step = entry.get("step")
            if step is None:
                continue
            if (
                not torch.is_tensor(step)
                or step.device.type != self.device.type
                or step.dtype != torch.float32
            ):
                entry["step"] = torch.as_tensor(step, dtype=torch.float32).to(self.device)
                changed = True
        return changed

    def _keep_capturable(self) -> None:
        # The shared learner can load the optimizers by itself (carrying them over at a
        # restart), which brings back the plain form; this puts the capturable one back.
        if self._capturable():
            for optimizer in self._optimizers():
                self._make_capturable(optimizer)

    def _optimizer_to_device(self, optimizer: Any) -> None:
        if not self._capturable():
            super()._optimizer_to_device(optimizer)  # the fast learner's: counters stay home
            return
        SACLearner._optimizer_to_device(self, optimizer)
        self._make_capturable(optimizer)

    def _optimizer_states_ready(self) -> bool:
        """Has every optimizer that steps taken a step yet (Adam makes its state then)?"""

        stepping = [self.actor_optimizer, self.critic_optimizer]
        if self.temperature_control is None:
            stepping.append(self.alpha_optimizer)
        return all(
            "step" in optimizer.state.get(parameter, {})
            for optimizer in stepping
            for group in optimizer.param_groups
            for parameter in group["params"]
        )

    def _state_tensors(self) -> list[Any]:
        """Everything an update changes, in a fixed order."""

        tensors = [
            *self.actor.parameters(),
            *self.critic.parameters(),
            *self.target_critic.parameters(),
            self.log_alpha,
        ]
        torch = self.torch
        for optimizer in self._optimizers():
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    entry = optimizer.state.get(parameter, {})
                    tensors.extend(
                        value for _name, value in sorted(entry.items()) if torch.is_tensor(value)
                    )
        return tensors

    def _backups_for(self, state: list[Any]) -> list[Any]:
        key = tuple((tensor.data_ptr(), tuple(tensor.shape)) for tensor in state)
        if self._backups is None or self._backups_key != key:
            self._backups = [tensor.detach().clone() for tensor in state]
            self._backups_key = key
        return self._backups

    # -- saving and loading -------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        self._drain()  # a failed update raises before anything is saved
        state = super().state_dict()
        if self._capturable():
            for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
                state[name] = as_saved_by_plain_adam(state[name], self.torch)
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._drain()
        if self._graph is not None:
            self._drop_graph()
        super().load_state_dict(state)

    # -- the batch ------------------------------------------------------------------------

    def _fill(self, batch: ReplayBatch) -> _Buffers:
        """Copy ``batch`` into this batch size's buffers, refusing what ``FastSACLearner``
        refuses before it computes anything."""

        torch = self.torch
        rewards = torch.as_tensor(batch.rewards)
        size = int(rewards.shape[0]) if rewards.ndim >= 1 else 0
        parts = {
            "observations": torch.as_tensor(batch.observations),
            "actions": torch.as_tensor(batch.actions),
            "rewards": rewards,
            "next_observations": torch.as_tensor(batch.next_observations),
            "terminated": torch.as_tensor(batch.terminated),
        }
        shapes = {
            "observations": (size, self.observation_dim),
            "actions": (size, self.action_dim),
            "rewards": (size,),
            "next_observations": (size, self.observation_dim),
            "terminated": (size,),
        }
        if size == 0 or any(tuple(parts[name].shape) != shape for name, shape in shapes.items()):
            raise ValueError("QR-SAC replay batch shape mismatch")
        raw_steps = getattr(batch, "n_steps", None)
        steps: Any
        if raw_steps is None:
            steps = None
        elif torch.is_tensor(raw_steps):
            # Drawn on the card: the range is checked on the card with the other checks.
            if tuple(raw_steps.shape) != (size,) or raw_steps.is_floating_point():
                raise ValueError("replay n_steps shape must match rewards")
            steps = raw_steps
        else:
            # As SACLearner._bootstrap_discounts checks them, before anything is computed.
            steps = np.asarray(raw_steps)
            if steps.shape != tuple(np.shape(batch.rewards)):
                raise ValueError("replay n_steps shape must match rewards")
            if not np.issubdtype(steps.dtype, np.integer):
                raise ValueError("replay n_steps must be integers")
            if np.any(steps < 1) or np.any(steps > self.config.n_step):
                raise ValueError(STEPS_OUT_OF_RANGE)
            steps = torch.as_tensor(steps)
        buffers = self._buffers.get(size)
        if buffers is None:
            device, f32 = self.device, torch.float32
            buffers = _Buffers(
                size=size,
                observations=torch.empty((size, self.observation_dim), dtype=f32, device=device),
                actions=torch.empty((size, self.action_dim), dtype=f32, device=device),
                rewards=torch.empty((size,), dtype=f32, device=device),
                next_observations=torch.empty(
                    (size, self.observation_dim), dtype=f32, device=device
                ),
                terminated=torch.empty((size,), dtype=f32, device=device),
                n_steps=torch.empty((size,), dtype=torch.uint8, device=device),
            )
            self._buffers[size] = buffers
        for name, value in parts.items():
            getattr(buffers, name).copy_(value)
        if steps is None:
            buffers.n_steps.fill_(1)
        else:
            buffers.n_steps.copy_(steps)
        return buffers

    def _follow_entropy_target(self) -> None:
        value = float(self.target_entropy)
        if value != self._entropy_target_value:
            self._entropy_target.fill_(value)
            self._entropy_target_value = value

    # -- the update itself --------------------------------------------------------------

    def _huber(self, predictions: Any, targets: Any) -> Any:
        """``quantile_huber_loss`` with its constants kept on the card (same arithmetic)."""

        kappa = float(self.config.quantile_huber_kappa)
        td_error = targets.unsqueeze(1) - predictions.unsqueeze(2)
        absolute_error = td_error.abs()
        huber = self._half * td_error.square()
        linear = self._kappa * (absolute_error - self._half_kappa)
        huber = huber.where(absolute_error <= kappa, linear)
        indicator = (td_error.detach() < 0).to(dtype=predictions.dtype)
        assert self.quantile_fractions is not None
        weights = (self.quantile_fractions.view(1, -1, 1) - indicator).abs()
        return (weights * huber / kappa).mean()

    def _draw_choice(self, probabilities: Any, generator: Any | None) -> Any:
        """One pedal choice a row, drawn as ``torch.multinomial(p, 1, True)`` draws it (its
        one-sample shortcut), without the two read-backs of its checks."""

        torch = self.torch
        odds = torch.empty_like(probabilities).exponential_(1, generator=generator)
        torch.div(probabilities, odds, out=odds)
        return odds.argmax(dim=-1, keepdim=True)

    def _choice_odds_usable(self, probabilities: Any) -> Any:
        torch = self.torch
        usable = (torch.isfinite(probabilities) & (probabilities >= 0)).all()
        return usable & (probabilities.sum(dim=1) != 0).all()

    def _settle(self, checks: list[Check], values: tuple[Any, ...] = ()) -> list[float]:
        """Read ``checks`` and ``values`` now, in one wait; raise for the first failed check."""

        torch = self.torch
        flags = [flag.to(dtype=torch.float32).reshape(()) for _message, _error, flag in checks]
        scalars = [
            torch.as_tensor(value, dtype=torch.float32, device=self.device).detach().reshape(())
            for value in values
        ]
        noted = list(checks)
        checks.clear()
        if not flags and not scalars:
            return []
        self.read_backs += 1
        read = torch.stack([*flags, *scalars]).tolist()
        for (message, error, _flag), passed in zip(noted, read[: len(flags)], strict=True):
            if not passed:
                raise error(message)
        return [float(value) for value in read[len(flags) :]]

    def _step(
        self,
        buffers: _Buffers,
        generator: Any | None,
        *,
        deferred: bool,
        state: list[Any] | None = None,
        backups: list[Any] | None = None,
    ) -> Any:
        """One QR-SAC update in ``FastSACLearner._update_qrsac``'s order and arithmetic.

        ``deferred=False``: checks are read before each optimizer step, as the fast learner
        reads them; returns the metrics. ``deferred=True``: nothing is read; ``state`` is
        copied into ``backups`` first and copied back at the end if any check failed;
        returns (the checks and the metrics as one tensor, the checks' messages).
        """

        torch = self.torch
        isfinite = torch.isfinite
        name = self.config.name
        checks: list[Check] = []

        def note(what: str, *tensors: Any) -> None:
            message = f"non-finite {what} in {name} update"
            checks.extend(
                (message, FloatingPointError, isfinite(tensor).all()) for tensor in tensors
            )

        def note_gradients(what: str, parameters: Any) -> None:
            gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
            message = f"missing or non-finite {what} gradients"
            if not gradients:
                raise FloatingPointError(message)
            checks.extend(
                (message, FloatingPointError, isfinite(gradient).all()) for gradient in gradients
            )

        def settle() -> None:
            if not deferred:
                self._settle(checks)

        if deferred:
            assert state is not None and backups is not None
            with torch.no_grad():
                for backup, tensor in zip(backups, state, strict=True):
                    backup.copy_(tensor)

        obs = buffers.observations
        env_actions = buffers.actions
        rewards = buffers.rewards.unsqueeze(1)
        next_obs = buffers.next_observations
        terminated = buffers.terminated.unsqueeze(1)
        note("replay tensor", obs, env_actions, rewards, next_obs, terminated)
        checks.append(
            (FLAGS_NOT_BINARY, ValueError, ((terminated == 0.0) | (terminated == 1.0)).all())
        )
        n_steps = buffers.n_steps
        checks.append(
            (
                STEPS_OUT_OF_RANGE,
                ValueError,
                ((n_steps >= 1) & (n_steps <= self.config.n_step)).all(),
            )
        )

        critic_actions = self._env_actions_to_critic_features(env_actions)
        step_counts = n_steps.to(torch.float32)
        discounts = (
            torch.full_like(step_counts, float(self.config.gamma)).pow(step_counts).unsqueeze(1)
        )
        with torch.no_grad():
            next_steering, next_steer_logp, next_probs, next_log_probs = self.actor.steering_sample(
                next_obs, generator=generator
            )
            target_q1_modes, target_q2_modes = self._hybrid_q_all_modes(
                self.target_critic, next_obs, next_steering
            )
            selected_target_modes = select_target_quantiles(
                target_q1_modes,
                target_q2_modes,
                drop_top_quantiles=self.config.drop_top_quantiles,
            )
            checks.append((BAD_CHOICE_ODDS, RuntimeError, self._choice_odds_usable(next_probs)))
            next_pedal_index = self._draw_choice(next_probs, generator)
            target_width = selected_target_modes.shape[-1]
            target_values = selected_target_modes.gather(
                1, next_pedal_index.unsqueeze(-1).expand(-1, -1, target_width)
            ).squeeze(1)
            selected_pedal_log_prob = next_log_probs.gather(1, next_pedal_index)
            target_values = target_values - self.alpha.detach() * (
                next_steer_logp + selected_pedal_log_prob
            )
            target_quantiles = rewards + discounts * (1.0 - terminated) * target_values

        current_q1, current_q2 = self.critic(obs, critic_actions)
        expected_shape = (buffers.size, self.num_quantiles)
        if current_q1.shape != expected_shape or current_q2.shape != expected_shape:
            raise RuntimeError("QR-SAC critic output shape mismatch")
        note("critic tensor", current_q1, current_q2, target_quantiles)
        critic_loss = self._huber(current_q1, target_quantiles) + self._huber(
            current_q2, target_quantiles
        )
        note("critic loss", critic_loss)

        # The critics' step (SACLearner._qrsac_critic_optimizer_step).
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        note_gradients("critic", self.critic.parameters())
        critic_gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.gradient_clip_norm
        )
        note("critic gradient norm", torch.as_tensor(critic_gradient_norm))
        settle()
        self.critic_optimizer.step()
        note("critic parameter", *tuple(self.critic.parameters()))

        # The driver's loss and step (no limit on the step: SACLearner's unguarded path).
        steering, steer_log_prob, pedal_probs, pedal_log_probs = self.actor.steering_sample(
            obs, generator=generator
        )
        policy_q1_modes, policy_q2_modes = self._hybrid_q_all_modes(self.critic, obs, steering)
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
        note("actor loss", actor_loss, base_actor_loss, reference_kl)
        settle()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward(inputs=tuple(self.actor.parameters()))
        actor_gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.config.gradient_clip_norm
        )
        self.actor_optimizer.step()

        # The temperature.
        expected_log_prob = steer_log_prob + (pedal_probs * pedal_log_probs).sum(
            dim=1, keepdim=True
        )
        alpha_loss = -(self.log_alpha * (expected_log_prob.detach() + self._entropy_target)).mean()
        note("entropy temperature loss", alpha_loss, expected_log_prob)
        if self.temperature_control is None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            note_gradients("entropy temperature", (self.log_alpha,))
            settle()
            self.alpha_optimizer.step()
            note("entropy temperature", self.log_alpha, self.alpha)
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
            values = (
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
        if not deferred:
            return self._metrics_from(self._settle(checks, values))

        assert state is not None and backups is not None
        with torch.no_grad():
            flags = torch.stack([flag.reshape(()) for _message, _error, flag in checks])
            passed = flags.all()
            # Every check passed: each tensor keeps its new value exactly. Any failed: the
            # update undoes itself, and the error is raised when this is read.
            for tensor, backup in zip(state, backups, strict=True):
                tensor.copy_(torch.where(passed, tensor, backup))
            scalars = torch.stack(
                [
                    torch.as_tensor(value, dtype=torch.float32, device=self.device)
                    .detach()
                    .reshape(())
                    for value in values
                ]
            )
            out = torch.cat((flags.to(dtype=torch.float32), scalars))
        return out, [(message, error) for message, error, _flag in checks]

    # -- reading results late -----------------------------------------------------------

    @staticmethod
    def _metrics_from(values: list[float]) -> SACMetrics:
        (
            critic_loss,
            actor_loss,
            alpha_loss,
            alpha,
            entropy,
            q_mean,
            target_q_mean,
            critic_norm,
            actor_norm,
            base_actor_loss,
            reference_kl,
            weighted_reference_kl,
            quantile_spread,
            critic_disagreement,
        ) = values
        return SACMetrics(
            critic_loss=critic_loss,
            actor_loss=actor_loss,
            entropy_alpha_loss=alpha_loss,
            entropy_alpha=alpha,
            policy_entropy=entropy,
            q_mean=q_mean,
            target_q_mean=target_q_mean,
            critic_gradient_norm=critic_norm,
            actor_gradient_norm=actor_norm,
            base_actor_loss=base_actor_loss,
            reference_kl=reference_kl,
            weighted_reference_kl=weighted_reference_kl,
            actor_update_applied=True,
            quantile_spread=quantile_spread,
            critic_disagreement=critic_disagreement,
            step_kl=0.0,
            actor_update_rolled_back=False,
        )

    def _post(self, out: Any, messages: list[tuple[str, type[Exception]]]) -> SACMetrics:
        """Start copying an update's result back without waiting for it; judge the result
        of the update ``READ_SLOTS`` before (by now long done). Returns the newest metrics
        read so far."""

        torch = self.torch
        slot = self._next_slot
        self._next_slot = (slot + 1) % READ_SLOTS
        previous = self._slots[slot]
        values = self._read(previous) if previous is not None else None
        if out.device.type == "cuda":
            host = self._hosts[slot]
            if host is None or host.numel() != out.numel():
                host = torch.empty(out.numel(), dtype=torch.float32, pin_memory=True)
                self._hosts[slot] = host
            host.copy_(out, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            host, event = out.detach().clone(), None
        self._slots[slot] = (host, event, messages)
        if previous is not None:
            assert values is not None
            self._judge(previous[2], values)
        if self._metrics is None:
            self._drain()
        assert self._metrics is not None
        return self._metrics

    def _read(self, entry: tuple[Any, Any, list[tuple[str, type[Exception]]]]) -> list[float]:
        host, event, _messages = entry
        if event is not None:
            event.synchronize()
        self.read_backs += 1
        return [float(value) for value in host.tolist()]

    def _judge(self, messages: list[tuple[str, type[Exception]]], values: list[float]) -> None:
        for (message, error), passed in zip(messages, values[: len(messages)], strict=True):
            if not passed:
                raise error(message)
        self._metrics = self._metrics_from(values[len(messages) :])

    def _drain(self) -> None:
        """Read every result still on its way back, oldest first."""

        slots = getattr(self, "_slots", None)
        if slots is None:  # still being built
            return
        for offset in range(READ_SLOTS):
            slot = (self._next_slot + offset) % READ_SLOTS
            entry = slots[slot]
            if entry is None:
                continue
            slots[slot] = None
            self._judge(entry[2], self._read(entry))

    def settle(self) -> SACMetrics | None:
        """Read every pending result now (raising for a failed check); the newest metrics."""

        self._drain()
        return self._metrics
