"""Teaching a QR-SAC driver to drive like an IQN champion: the parts with no simulator.

The IQN league's champion on Vacanza drives a faster line than the QR-SAC league's, but it
steers in three steps (full left, straight, full right) and misses the finish on some
starts. QR-SAC steers smoothly and learns steadily. The hand-over teaches a QR-SAC driver
network to choose what the IQN champion chooses, then lets a QR-SAC league train on from it
(``tools/distill_driver.py`` does the driving; this module is the arithmetic).

The owner's ruling of 2026-11-27: copying the AI's OWN driving is fine, because it is all
AI. That is an exception to ADR-001 of the live tree's docs/DECISIONS.md, which otherwise
bans imitation targets. Only an IQN driver of this project may be the teacher; no human
driving, ghost, replay, input list or record line can be one.

Borrowed:
  - policy distillation (Rusu et al. 2016): a student network is fitted to a teacher's
    choices on many states;
  - DAgger (Ross, Gordon and Bagnell 2011): after the first round the states come from the
    student's own driving and are labelled afterwards with the teacher's choice, so the
    student also learns what to do in the places its own mistakes take it.
New here:
  - the mapping of IQN's 12 key-press actions onto QR-SAC's smooth steering and four pedal
    modes (``action_targets``), with the steering goal held just inside full lock, and a
    pre-tanh hold in the copying loss that keeps the steering's mean there (``copy_loss``);
  - the steering spread set after fitting from the recipe's entropy target, with the
    entropy then measured by QR-SAC's own estimator (``realized_entropy``);
  - starting a league from the student with trained critics of a QR-SAC league of the same
    map, recipe and inputs (``seeded_learner_state``), checked by building the shared
    learner exactly as the league does (``verify_seeded_learner``).

Everything here runs on the processor.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from numpy.typing import NDArray

from tmrl_speedrun.algorithms.iqn import METHOD_IQN, PEDAL_PRESSED, ActionSet

STUDENT_KIND = "tmrl_distilled_actor_v1"
STUDENT_SCHEMA_VERSION = 1
# The steering goal is held just inside full lock. The game's level 126 needs |s| of at
# least 0.03 + 0.97 x 126/127 = 0.99236 through the gamepad mapping, and level 127 needs
# |s| of 1.0, which float32's tanh returns from a pre-tanh mean of about 9.1 on. The goal
# 0.993 is a pre-tanh mean of atanh(0.993) = 2.83, where the league's gradient on full-lock
# states is still usable (1 - tanh^2 is 0.014, against 0.0036 at 3.5 and 0.0009 at 4.2).
# A squared error in tanh space alone does NOT keep the mean there: past the goal its
# gradient vanishes, and a ReLU network extends the mean deep inside a full-lock region
# (a probe on 2026-11-27 found a median of 4.2 and 14 % at level 127). The pre-tanh hold
# below (``HOLD_WEIGHT``) is what keeps it at 2.83.
STEER_CLAMP = 0.993
# The pre-tanh hold in the copying loss: on a full-lock label whose steering is already
# past HOLD_BAND on the label's side, the squared error of the mean against
# +-atanh(STEER_CLAMP); on every other label, a one-sided penalty on any mean beyond that
# edge. It sets where the mean sits inside a lock region; nearer the turn-in only the
# tanh-space error acts, so it still decides where the region begins. Chosen on a CPU
# probe (2026-11-27; 80,000 states, a 128 x 128 driver, a smooth left / straight / right
# rule): the deep full-lock means came out at 2.69 / 2.84 / 3.03 (10th / 50th / 90th
# percentile) with agreement 98.1 %, against 4.2 median, 10.0 at the 90th and 98.4 %
# without a hold. A hold on every full-lock label (no band) cost 2 to 6 points of agreement.
HOLD_WEIGHT = 0.3
HOLD_BAND = 0.95
# A goal this close to the clamp is a full-lock label.
LOCK_TOLERANCE = 1e-6
# A little smoothing keeps the pedal choice's logits finite on states where the teacher is
# certain; it makes the copied pedal entropy about 0.09 nats.
LABEL_SMOOTHING = 0.02
# Where the steering spread's constant log-deviation may be set (sigma 0.0067 to 0.37).
SPREAD_LIMITS = (-5.0, -1.0)
HALF_LOG_2PI_E = 0.5 * math.log(2.0 * math.pi * math.e)
MODE_NAMES = ("coast", "gas", "brake", "both")
# Every tenth lap of every round is held out of fitting, to measure the student on states
# it was not fitted to.
HELD_OUT_EVERY = 10
# Two actions whose values are this close are a tie: the batched and the one-state
# arithmetic of the teacher may then pick differently.
TIE_GAP = 1e-5
ROUND_FIELDS = ("obs", "q", "label", "requested", "executed", "lap", "step")


class DistillError(ValueError):
    """Something the hand-over cannot use; the message says why."""


# --------------------------------------------------------------------------------------
# IQN's actions as QR-SAC's
# --------------------------------------------------------------------------------------


def modes_of(commands: Any) -> NDArray[np.int64]:
    """Each (steering, gas, brake) row's pedal mode as QR-SAC numbers it: gas + 2 x brake
    (0 coast, 1 gas, 2 brake, 3 both). The order of its physical pedal logits, of its
    actor's decoding and of its critics' one-hot."""

    values = np.asarray(commands, dtype=np.float32).reshape(-1, 3)
    gas = (values[:, 1] >= PEDAL_PRESSED).astype(np.int64)
    brake = (values[:, 2] >= PEDAL_PRESSED).astype(np.int64)
    return gas + 2 * brake


def commands_of(steering: Any, modes: Any) -> NDArray[np.float32]:
    """(steering, gas, brake) rows from steering values and pedal modes."""

    steer = np.asarray(steering, dtype=np.float32).reshape(-1)
    mode = np.asarray(modes, dtype=np.int64).reshape(-1)
    gas = np.isin(mode, (1, 3)).astype(np.float32)
    brake = np.isin(mode, (2, 3)).astype(np.float32)
    return np.stack((steer, gas, brake), axis=1)


@dataclass(frozen=True)
class Targets:
    """What each of the teacher's actions asks of the student, by action index."""

    steering: NDArray[np.float32]  # the action's own steering (-1, 0, +1 for three levels)
    goal: NDArray[np.float32]  # the steering the student is fitted to (held inside full lock)
    mode: NDArray[np.int64]  # the pedal mode


def action_targets(actions: ActionSet, steer_clamp: float = STEER_CLAMP) -> Targets:
    """The student's goal for every IQN action. Generic: a five-level IQN gives +-0.5 too."""

    if not 0.0 < steer_clamp <= 1.0:
        raise DistillError("the steering clamp must be above 0 and at most 1")
    steering = actions.commands[:, 0].astype(np.float32)
    return Targets(
        steering=steering,
        goal=np.clip(steering, -steer_clamp, steer_clamp).astype(np.float32),
        mode=modes_of(actions.commands),
    )


def target_of(actions: ActionSet, index: int) -> tuple[float, int]:
    """One action's steering and pedal mode."""

    steer, gas, brake = actions.commands[int(index)]
    return float(steer), int(gas >= PEDAL_PRESSED) + 2 * int(brake >= PEDAL_PRESSED)


def greedy_index(actions: ActionSet, steering: Any, modes: Any) -> NDArray[np.int64]:
    """The IQN action nearest to each student choice (nearest steering level, same pedals):
    what "agreeing with the teacher" means."""

    index, _exact = actions.index_of(commands_of(steering, modes))
    return index


def student_choices(
    actor: Any, observations: Any, *, chunk: int = 8192
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """The student's deterministic choice on each state, as a car drives it: steering
    tanh(mean) and the most likely pedal mode (HybridActor.sample with deterministic)."""

    values = np.asarray(observations, dtype=np.float32)
    steering, modes = [], []
    with torch.inference_mode():
        for start in range(0, len(values), chunk):
            part = torch.as_tensor(values[start : start + chunk])
            mean, _log_std, logits = actor.parameters_for_distribution(part)
            steering.append(torch.tanh(mean[:, 0]).numpy())
            probs = functional.log_softmax(logits, dim=-1).exp()
            modes.append(probs.argmax(dim=-1).numpy())
    if not steering:
        return np.zeros(0, np.float32), np.zeros(0, np.int64)
    return (
        np.concatenate(steering).astype(np.float32),
        np.concatenate(modes).astype(np.int64),
    )


# --------------------------------------------------------------------------------------
# The teacher's labels
# --------------------------------------------------------------------------------------


def label_states(
    teacher_actor: Any, observations: Any, *, chunk: int = 512
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """The teacher's action values on each state (fixed quantile fractions, noisy layers on
    their mean weights) and its greedy action: the same values and tie rule as
    ``IQNLearner.act(deterministic=True)``, computed many states at a time."""

    values = np.asarray(observations, dtype=np.float32)
    if values.ndim != 2:
        raise DistillError("states to label must be a table of observations")
    parts = []
    with torch.inference_mode():
        for start in range(0, len(values), chunk):
            part = torch.as_tensor(values[start : start + chunk])
            parts.append(teacher_actor.mean_q(part, fixed=True).cpu().numpy())
    count = int(getattr(teacher_actor, "n_actions", 0))
    q = np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, count), np.float32)
    labels = np.argmax(q.astype(np.float64), axis=1).astype(np.int64)
    return q, labels


def top_two_gap(q: Any) -> NDArray[np.float64]:
    """How far each state's best action is ahead of its second best."""

    values = np.asarray(q, dtype=np.float64)
    if values.shape[1] < 2:
        return np.full(len(values), np.inf)
    ordered = np.sort(values, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def soft_modes(q: Any, targets: Targets, scale: float) -> NDArray[np.float32]:
    """The teacher's pedal choice as shares of the four modes instead of one mode (idea 8
    of the owner's Codex chat, 2026-11-29): every action gets softmax((Q - max Q) / tau),
    tau being ``scale`` times the median gap between the two best values over these states,
    and the shares are added up by pedal mode. Where two pedal choices are worth nearly the
    same the student learns that they are, and a clear choice stays clear. Steering keeps
    its one goal (a soft steering goal would pull a full-lock copy inward)."""

    values = np.asarray(q, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(targets.mode):
        raise DistillError("the values do not match the teacher's actions")
    if not (math.isfinite(scale) and scale > 0.0):
        raise DistillError("the soft pedals' scale must be above 0")
    gaps = top_two_gap(values)
    usable = gaps[np.isfinite(gaps) & (gaps > 0.0)]
    tau = scale * (float(np.median(usable)) if usable.size else 1.0)
    weights = np.exp((values - values.max(axis=1, keepdims=True)) / max(tau, 1e-12))
    weights /= weights.sum(axis=1, keepdims=True)
    shares = np.zeros((len(values), len(MODE_NAMES)), dtype=np.float32)
    for mode in range(len(MODE_NAMES)):
        chosen = targets.mode == mode
        if chosen.any():
            shares[:, mode] = weights[:, chosen].sum(axis=1)
    return shares


def label_mismatch(
    actions: ActionSet, q: Any, labels: Any, requested: Any, *, tie_gap: float = TIE_GAP
) -> dict[str, Any]:
    """On the teacher's own greedy lap: how often the label differs from the action the
    teacher took there (expected about 0; differences on near-ties do not count)."""

    own, exact = actions.index_of(requested)
    differs = own != np.asarray(labels)
    beyond = differs & (top_two_gap(q) >= tie_gap)
    count = len(own)
    return {
        "states": int(count),
        "differ": int(differs.sum()),
        "differ_beyond_ties": int(beyond.sum()),
        "share": float(beyond.mean()) if count else 0.0,
        "not_exact_actions": int((~exact).sum()),
    }


# --------------------------------------------------------------------------------------
# Fitting the student
# --------------------------------------------------------------------------------------


def lock_edge(steer_clamp: float = STEER_CLAMP) -> float | None:
    """The pre-tanh mean whose steering is the held full-lock goal, atanh(clamp); None
    for a clamp of 1, which has no finite one."""

    return None if steer_clamp >= 1.0 else math.atanh(steer_clamp)


def copy_loss(
    actor: Any,
    observations: Any,
    steer_goal: Any,
    mode_goal: Any,
    *,
    label_smoothing: float = LABEL_SMOOTHING,
    steer_clamp: float = STEER_CLAMP,
    hold_weight: float = HOLD_WEIGHT,
    hold_band: float = HOLD_BAND,
) -> tuple[Any, dict[str, float]]:
    """The copying loss: squared error of the deterministic steering tanh(mean) against
    the goal; plus the pre-tanh hold (``hold_weight`` x: on a full-lock label whose
    steering is past ``HOLD_BAND`` on its side, the squared error of the mean against
    +-atanh(clamp); on every other label a penalty on any mean beyond that edge); plus the
    cross-entropy of the four physical pedal logits against the teacher's pedal mode (or,
    with ``mode_goal`` shares of the four modes, against those: ``soft_modes``).

    Why the hold: past the goal the tanh-space error has almost no gradient, so without it
    the mean runs on deep inside a full-lock region (see ``STEER_CLAMP``). The steering
    spread (log_std) is not in the loss: it is set afterwards (``set_constant_spread``).
    The joint-pedal head learns through the cross-entropy, as p(both) =
    sigmoid(joint_head)."""

    mean, _log_std, logits = actor.parameters_for_distribution(observations)
    steer_mean = mean[:, 0]
    steer_loss = (torch.tanh(steer_mean) - steer_goal).square().mean()
    hold = steer_mean.new_zeros(())
    edge = lock_edge(steer_clamp)
    if edge is not None and hold_weight > 0.0:
        lock = steer_goal.abs() >= steer_clamp - LOCK_TOLERANCE
        toward = torch.sign(steer_goal) * steer_mean  # the mean on the label's side
        # With hold_band 0 the hold also pulls a mean that falls short of full lock up to
        # it (a teacher that steers at full lock half the time, as IQN's on Niflheim, is
        # copied as under-steering by the tanh error alone: its gradient fades near 1).
        band = math.atanh(min(max(hold_band, 0.0), steer_clamp))
        apart = torch.where(
            lock,
            torch.where(toward >= band, toward - edge, torch.zeros_like(steer_mean)),
            functional.relu(steer_mean.abs() - edge),
        )
        hold = apart.square().mean()
    pedal_loss = functional.cross_entropy(logits, mode_goal, label_smoothing=label_smoothing)
    return steer_loss + hold_weight * hold + pedal_loss, {
        "steer": float(steer_loss.detach()),
        "hold": float(hold.detach()),
        "pedal": float(pedal_loss.detach()),
    }


def cosine_rate(step: int, steps: int, start: float, end: float) -> float:
    """A learning rate falling from ``start`` to ``end`` along half a cosine."""

    share = step / max(1, steps - 1)
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * min(1.0, share)))


def fit_student(
    actor: Any,
    observations: NDArray[np.float32],
    steer_goal: NDArray[np.float32],
    mode_goal: NDArray[np.int64],
    *,
    steps: int,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    final_rate: float = 1e-4,
    clip: float = 10.0,
    label_smoothing: float = LABEL_SMOOTHING,
    steer_clamp: float = STEER_CLAMP,
    hold_weight: float = HOLD_WEIGHT,
    hold_band: float = HOLD_BAND,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
    log_every: int = 500,
) -> dict[str, Any]:
    """Fit the student to its goals: Adam, batches drawn evenly from all states, the rate
    falling along a cosine, the gradient's norm clipped."""

    count = len(observations)
    if count == 0 or not (count == len(steer_goal) == len(mode_goal)):
        raise DistillError("nothing to fit, or goals that do not match the states")
    if steps < 1 or batch_size < 1:
        raise DistillError("steps and batch size must be at least 1")
    states = torch.from_numpy(np.ascontiguousarray(observations, dtype=np.float32))
    steer = torch.from_numpy(np.ascontiguousarray(steer_goal, dtype=np.float32))
    # One mode per state, or each state's shares of the four modes (soft_modes).
    soft = np.ndim(mode_goal) == 2
    modes = torch.from_numpy(
        np.ascontiguousarray(mode_goal, dtype=np.float32 if soft else np.int64)
    )
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    actor.train()
    began = time.monotonic()
    recent: list[tuple[float, float, float]] = []
    for step in range(steps):
        rate = cosine_rate(step, steps, learning_rate, final_rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        chosen = torch.as_tensor(rng.integers(0, count, size=min(batch_size, count)))
        loss, parts = copy_loss(
            actor, states[chosen], steer[chosen], modes[chosen], label_smoothing=label_smoothing,
            steer_clamp=steer_clamp, hold_weight=hold_weight, hold_band=hold_band,
        )  # fmt: skip
        if not math.isfinite(float(loss.detach())):
            raise DistillError(f"the copying loss stopped being a number at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), clip)
        optimizer.step()
        recent.append((parts["steer"], parts["hold"], parts["pedal"]))
        recent = recent[-100:]
        if log is not None and ((step + 1) % log_every == 0 or step + 1 == steps):
            log(
                f"  step {step + 1}/{steps}: steering loss "
                f"{np.mean([row[0] for row in recent]):.4f}, hold "
                f"{np.mean([row[1] for row in recent]):.4f}, pedal loss "
                f"{np.mean([row[2] for row in recent]):.4f}, rate {rate:.2g}"
            )
    actor.eval()
    return {
        "steps": steps,
        "batch_size": batch_size,
        "states": count,
        "steer_loss": float(np.mean([row[0] for row in recent])),
        "hold_loss": float(np.mean([row[1] for row in recent])),
        "hold_weight": float(hold_weight),
        "hold_band": float(hold_band),
        "pedal_loss": float(np.mean([row[2] for row in recent])),
        "seconds": round(time.monotonic() - began, 1),
    }


# --------------------------------------------------------------------------------------
# The steering spread
# --------------------------------------------------------------------------------------


def target_entropy_of(config: Any) -> float:
    """The recipe's entropy target in nats, as QR-SAC reads it."""

    algorithm = config.algorithm
    if algorithm.target_entropy == "auto":
        return -1.0 + 0.98 * math.log(float(algorithm.pedal_modes))
    return float(algorithm.target_entropy)


def pedal_entropy(actor: Any, observations: Any) -> float:
    """The student's mean pedal entropy (nats) on these states."""

    with torch.inference_mode():
        _mean, _log_std, logits = actor.parameters_for_distribution(
            torch.as_tensor(np.asarray(observations, dtype=np.float32))
        )
        log_probs = functional.log_softmax(logits, dim=-1)
        return float(-(log_probs.exp() * log_probs).sum(dim=1).mean())


def spread_for(
    target_entropy: float,
    pedal_nats: float,
    limits: tuple[float, float] = SPREAD_LIMITS,
) -> tuple[float, bool]:
    """The constant steering log-deviation c = T - H_pedal - 0.5 ln(2 pi e) (the design's
    closed form, a Gaussian's entropy before the tanh), held within ``limits``; and whether
    it had to be held. The tanh's own term is left out on purpose: on full-lock states it
    makes the realized entropy lower, which ``realized_entropy`` measures."""

    raw = float(target_entropy) - float(pedal_nats) - HALF_LOG_2PI_E
    low, high = limits
    held = min(high, max(low, raw))
    return held, held != raw


def set_constant_spread(actor: Any, value: float) -> None:
    """Make the steering's log-deviation ``value`` in every state: its row of the steering
    head reads nothing and its bias is ``value``. A league can later make it depend on the
    state again."""

    with torch.no_grad():
        actor.steering_head.weight[1].zero_()
        actor.steering_head.bias[1].fill_(float(value))


def realized_entropy(
    actor: Any, observations: Any, *, draws: int = 32, seed: int = 0
) -> dict[str, float]:
    """The student's entropy as QR-SAC's own update estimates it (fast_learner.py, the
    temperature's loss): minus the steering's log-probability of a sampled action, with the
    stable tanh Jacobian of sac.py, plus the pedal entropy; averaged over ``draws`` samples
    on every state."""

    generator = torch.Generator().manual_seed(int(seed))
    states = torch.as_tensor(np.asarray(observations, dtype=np.float32))
    steer_log_prob = 0.0
    with torch.no_grad():
        pedal_part = 0.0
        for _ in range(max(1, draws)):
            _steering, steer_lp, probs, log_probs = actor.steering_sample(
                states, generator=generator
            )
            steer_log_prob += float(steer_lp.mean())
            pedal_part = float(-(probs * log_probs).sum(dim=1).mean())
    steering = -steer_log_prob / max(1, draws)
    return {"total": steering + pedal_part, "steering": steering, "pedal": pedal_part}


def match_spread(
    actor: Any,
    observations: Any,
    target_entropy: float,
    *,
    limits: tuple[float, float] = SPREAD_LIMITS,
    draws: int = 16,
    seed: int = 0,
    iterations: int = 24,
) -> tuple[float, bool]:
    """The constant log-deviation at which the realized entropy (``realized_entropy``)
    meets the target, found by halving the interval and held within ``limits``; and whether
    it had to be held at a limit. The actor is left with that spread.

    Not meant for an on-off teacher: most of the shortfall is on full-lock states, where the
    tanh squashes any spread, so meeting the target widens the spread on every other state
    instead (on IQN's 24 % full lock, to the -1 limit: a wobble of about 48 of the game's 127
    steering levels on straights). A fixed-temperature recipe is the remedy there."""

    low, high = limits

    def gap(value: float) -> float:
        set_constant_spread(actor, value)
        return realized_entropy(actor, observations, draws=draws, seed=seed)["total"] - (
            target_entropy
        )

    if gap(low) >= 0.0:
        set_constant_spread(actor, low)
        return low, True
    if gap(high) <= 0.0:
        set_constant_spread(actor, high)
        return high, True
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if gap(middle) < 0.0:
            low = middle
        else:
            high = middle
    chosen = 0.5 * (low + high)
    set_constant_spread(actor, chosen)
    return chosen, False


def wobble_levels(log_std: float) -> float:
    """About how many of the game's 127 steering levels one deviation of the spread moves
    on a state that is not near full lock (through the gamepad mapping's 0.97 slope)."""

    return math.exp(log_std) * 127.0 / 0.97


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------


def steering_levels(steering: Any, mapping: str) -> dict[str, Any]:
    """How often a lap's steering went to the game as straight (level 0), in between,
    level 126 or full lock (127), and the share at 126 or more."""

    from tmrl_speedrun.tickgym_environment import steer_level

    levels = np.asarray([abs(steer_level(float(s), mapping)) for s in np.ravel(steering)])
    count = len(levels)

    def share(mask: NDArray[np.bool_]) -> float:
        return float(mask.mean()) if count else 0.0

    return {
        "decisions": count,
        "straight": share(levels == 0),
        "between": share((levels > 0) & (levels < 126)),
        "level_126": share(levels == 126),
        "level_127": share(levels == 127),
    }


def lock_report(
    actor: Any,
    observations: Any,
    labels: Any,
    targets: Targets,
    mapping: str,
    *,
    steer_clamp: float = STEER_CLAMP,
    chunk: int = 8192,
) -> dict[str, Any]:
    """On the states the teacher labels full lock: where the student's pre-tanh steering
    mean sits (percentiles of |mean|; the goal is atanh(clamp), 2.83 at 0.993), the share
    not steering toward the lock (the other way, or exactly straight), and how its
    deterministic steering reaches the game there (the
    shares at levels 126 and 127; 127 means a mean of about 9 or more)."""

    labels = np.asarray(labels, dtype=np.int64)
    lock = np.abs(targets.steering[labels]) >= 1.0
    count = int(lock.sum())
    report: dict[str, Any] = {"states": count, "goal_mean": lock_edge(steer_clamp)}
    if not count:
        return report
    values = np.asarray(observations, dtype=np.float32)[lock]
    parts = []
    with torch.inference_mode():
        for start in range(0, len(values), chunk):
            mean, _log_std, _logits = actor.parameters_for_distribution(
                torch.as_tensor(values[start : start + chunk])
            )
            parts.append(mean[:, 0].contiguous())
        means = torch.cat(parts)
        steering = torch.tanh(means).numpy()  # float32, as the car computes it
    size = np.abs(means.numpy().astype(np.float64))
    side = np.sign(targets.steering[labels[lock]])
    levels = steering_levels(steering, mapping)
    report.update({
        "abs_mean": {
            "p10": float(np.percentile(size, 10)), "p50": float(np.percentile(size, 50)),
            "p90": float(np.percentile(size, 90)), "p99": float(np.percentile(size, 99)),
            "max": float(size.max()),
        },
        "wrong_side": float(np.mean(np.sign(steering) != side)),
        "level_126": levels["level_126"],
        "level_127": levels["level_127"],
    })  # fmt: skip
    return report


def agreement(
    actions: ActionSet,
    targets: Targets,
    q: Any,
    labels: Any,
    steering: Any,
    modes: Any,
) -> dict[str, Any]:
    """How closely the student's deterministic choices follow the teacher's labels:
    whole actions, steering level and pedals apart, the steering's mean error against the
    goal, and the value given up by the teacher's own estimate (best value minus the value
    of the action the student would take)."""

    labels = np.asarray(labels, dtype=np.int64)
    count = len(labels)
    if count == 0:
        return {"states": 0}
    chosen = greedy_index(actions, steering, modes)
    levels = len(actions.steering)
    values = np.asarray(q, dtype=np.float64)
    rows = np.arange(count)
    given_up = values[rows, labels] - values[rows, chosen]
    return {
        "states": int(count),
        "joint": float(np.mean(chosen == labels)),
        "steer_bin": float(np.mean(chosen % levels == labels % levels)),
        "pedal": float(np.mean(chosen // levels == labels // levels)),
        "steer_mae": float(np.mean(np.abs(np.asarray(steering) - targets.goal[labels]))),
        "value_given_up_mean": float(given_up.mean()),
        "value_given_up_p95": float(np.percentile(given_up, 95)),
    }


# --------------------------------------------------------------------------------------
# Round files
# --------------------------------------------------------------------------------------


def held_out_mask(laps: Any) -> NDArray[np.bool_]:
    """Which states belong to held-out laps (every tenth lap of a round, by number)."""

    return np.asarray(laps, dtype=np.int64) % HELD_OUT_EVERY == HELD_OUT_EVERY - 1


def save_round(path: Path, arrays: Mapping[str, Any]) -> None:
    """One round's states as one .npz file, written whole or not at all."""

    missing = [name for name in ROUND_FIELDS if name not in arrays]
    if missing:
        raise DistillError(f"a round needs {', '.join(missing)}")
    count = len(arrays["obs"])
    if any(len(arrays[name]) != count for name in ROUND_FIELDS):
        raise DistillError("a round's columns differ in length")
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **{name: np.asarray(arrays[name]) for name in ROUND_FIELDS})
    temporary.replace(path)


def load_round(path: Path) -> dict[str, NDArray[Any]]:
    """A round written by ``save_round``."""

    with np.load(Path(path), allow_pickle=False) as data:
        missing = [name for name in ROUND_FIELDS if name not in data.files]
        if missing:
            raise DistillError(f"{path} is not a round file (no {', '.join(missing)})")
        arrays = {name: data[name] for name in ROUND_FIELDS}
    count = len(arrays["obs"])
    if any(len(value) != count for value in arrays.values()):
        raise DistillError(f"{path}: its columns differ in length")
    return arrays


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def cpu_state(module: Any) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def student_payload(
    actor: Any,
    *,
    observation_dim: int,
    hidden_sizes: Any,
    pedal_modes: int,
    distribution: str,
    log_alpha: float,
    distill: Mapping[str, Any],
) -> dict[str, Any]:
    """A student's file: its weights under ``actor`` at the top, as a car's
    ``champion-actor.pt`` holds them, so every tool that reads a QR-SAC driver reads it.
    There is no "method" and no IQN settings in it: it is a QR-SAC driver."""

    return {
        "schema_version": STUDENT_SCHEMA_VERSION,
        "kind": STUDENT_KIND,
        "observation_dim": int(observation_dim),
        "hidden_sizes": [int(size) for size in hidden_sizes],
        "pedal_modes": int(pedal_modes),
        "hybrid_mode_distribution": str(distribution),
        "actor": cpu_state(actor),
        "log_alpha": float(log_alpha),
        "distill": dict(distill),
    }


def fit_actor(fresh_actor: Any, state: Mapping[str, Any], what: str) -> None:
    """Load weights strictly into a newly built actor, and check every one is a number."""

    try:
        fresh_actor.load_state_dict(dict(state), strict=True)
    except RuntimeError as exc:
        shapes = {
            key: tuple(value.shape) for key, value in state.items() if key.endswith("0.weight")
        }
        raise DistillError(
            f"{what} does not fit this recipe's driver network ({shapes}): {exc}"
        ) from exc
    for name, value in fresh_actor.state_dict().items():
        if not bool(torch.isfinite(value).all()):
            raise DistillError(f"{what}: its weight {name} holds values that are not numbers")


def write_student(path: Path, payload: Mapping[str, Any], fresh_actor: Any) -> None:
    """Write a student's file after loading its weights back into a newly built actor."""

    fit_actor(fresh_actor, payload["actor"], "the student")
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary)
    temporary.replace(path)


# --------------------------------------------------------------------------------------
# Starting a league from the student
# --------------------------------------------------------------------------------------


def _iqn_marked(saved: Mapping[str, Any]) -> bool:
    for place in (saved, saved.get("learner"), saved.get("full")):
        if isinstance(place, Mapping) and place.get("method") == METHOD_IQN:
            return True
    actor = saved.get("actor")
    return isinstance(actor, Mapping) and "torso.0.weight" in actor


def read_critics_source(saved: Any, path: Path) -> dict[str, Any]:
    """The trained critics and temperature of a QR-SAC league's shared learner, from its
    ``learner-state.pt``.

    Refused: an IQN file (its "log_alpha" is the log of its exploration chance, and it has
    no QR-SAC critics), a file of another method, a car's or board's file (a champion's
    critic is an untrained placeholder: on clean1-b its last layer's norm is 0.057 against
    51 in the learner's), and a learner that has learned nothing yet.
    """

    if not isinstance(saved, Mapping):
        raise DistillError(f"{path} holds no learner this tool can read")
    if _iqn_marked(saved):
        raise DistillError(
            f"{path} is an IQN learner's file: it has no QR-SAC critics, and its log_alpha is "
            "the log of its exploration chance. Give a QR-SAC league's learner-state.pt"
        )
    method = saved.get("method")
    full = saved.get("full")
    algorithm = full.get("algorithm") if isinstance(full, Mapping) else None
    if (method is not None and method != "qrsac") or algorithm not in (None, "qrsac"):
        raise DistillError(f"{path} is a {method or algorithm} learner's file, not QR-SAC's")
    if not all(isinstance(saved.get(name), Mapping) for name in ("actor", "critic")):
        raise DistillError(
            f"{path} is not a shared learner's own saved state (no critics at its top): a "
            "champion's or board's critic is an untrained placeholder. Give the QR-SAC "
            "league's learner-state.pt"
        )
    if not isinstance(saved.get("target_critic"), Mapping):
        raise DistillError(f"{path} has no target critics")
    updates, rows = saved.get("updates"), saved.get("rows")
    if not (isinstance(updates, int) and updates > 0 and isinstance(rows, int) and rows > 0):
        raise DistillError(
            f"{path} records {updates} updates and {rows} rows: its critics have not learned"
        )
    log_alpha = saved.get("log_alpha")
    value = float(log_alpha) if isinstance(log_alpha, (int, float, torch.Tensor)) else math.nan
    if not math.isfinite(value):
        raise DistillError(f"{path} has no usable temperature (log_alpha)")
    return {
        "critic": dict(saved["critic"]),
        "target_critic": dict(saved["target_critic"]),
        "log_alpha": value,
        "updates": int(updates),
        "rows": int(rows),
        "observation_dim": saved.get("observation_dim"),
        "algorithm": dict(full["config"])
        if isinstance(full, Mapping) and isinstance(full.get("config"), Mapping)
        else None,
    }


def seeded_learner_state(
    actor_state: Mapping[str, Any], critics: Mapping[str, Any], observation_dim: int
) -> dict[str, Any]:
    """A new league's first ``learner-state.pt``: the student as driver, the trained critics
    and their temperature. No "full" (so the learner takes the weights-only path: fresh
    optimisers, the running average started from the student) and no "state_id" (so no
    saved replay is taken as its own). ``rows`` 0 makes the learner wait for 200,000 rows of
    the student's own driving before it learns."""

    return {
        "actor": {key: value.detach().cpu().clone() for key, value in actor_state.items()},
        "critic": {key: value.detach().cpu().clone() for key, value in critics["critic"].items()},
        "target_critic": {
            key: value.detach().cpu().clone() for key, value in critics["target_critic"].items()
        },
        "log_alpha": float(critics["log_alpha"]),
        "observation_dim": int(observation_dim),
        "updates": 0,
        "rows": 0,
    }


def _same(module: Any, state: Mapping[str, Any]) -> bool:
    own = module.state_dict()
    return set(own) == set(state) and all(
        torch.equal(own[key].detach().cpu(), state[key].detach().cpu()) for key in own
    )


def verify_seeded_learner(
    config: Any,
    observation_dim: int,
    state: Mapping[str, Any],
    *,
    critic_warmup: int,
    folder: Path,
    network: str | None = None,
    average_decay: float = 0.995,
) -> dict[str, Any]:
    """Build the shared learner as the league builds it (lean and fast update, running
    average, batch 1024), on the processor, restore the seeded state into it, and check
    what the league would start from. Raises ``DistillError`` on any difference."""

    from tmrl_speedrun.shared_learner import WARM_START_ROWS, SharedLearner

    learner = SharedLearner(
        config,
        observation_dim,
        Path(folder),
        device="cpu",
        batch_size=1024,
        capacity=4096,
        finished_capacity=0,
        average_decay=average_decay,
        lean_update=True,
        fast_update=True,
        critic_warmup_updates=critic_warmup,
        network=network,
        log=lambda _line: None,
    )
    try:
        exact, rows = learner.restore(dict(state))
    except (RuntimeError, KeyError, ValueError) as exc:
        raise DistillError(f"the league's learner cannot take this start: {exc}") from exc
    problems = []
    if exact:
        problems.append("it restored as an exact continuation")
    if rows:
        problems.append(f"it brought back {rows} replay rows")
    if learner.updates != 0:
        problems.append(f"it counts {learner.updates} updates")
    if learner.critic_warmup_left != critic_warmup:
        problems.append(f"its critic warm-up is {learner.critic_warmup_left}, not {critic_warmup}")
    if not _same(learner.learner.actor, state["actor"]):
        problems.append("its driver is not the student")
    if learner.average_actor is None or not _same(learner.average_actor, state["actor"]):
        problems.append("its running average is not the student")
    if not _same(learner.learner.critic, state["critic"]):
        problems.append("its critics are not the given ones")
    if not _same(learner.learner.target_critic, state["target_critic"]):
        problems.append("its target critics are not the given ones")
    log_alpha = float(learner.learner.log_alpha.detach())
    if log_alpha != float(np.float32(state["log_alpha"])):
        problems.append(f"its temperature's log is {log_alpha}, not {state['log_alpha']}")
    if problems:
        raise DistillError(
            "the league's learner would not start as planned: " + "; ".join(problems)
        )
    return {
        "exact": exact,
        "rows_kept": rows,
        "critic_warmup_left": learner.critic_warmup_left,
        "log_alpha": log_alpha,
        "learning_resumes_at_rows": max(learner.warmup_rows, WARM_START_ROWS),
        "fixed_temperature": config.temperature_control is not None,
    }
