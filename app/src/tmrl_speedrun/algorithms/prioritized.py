"""Prioritized experience replay over a replay ring's newest rows (Rainbow's PER).

EXPERIMENTAL, used by an IQN league with ``prioritized_replay`` on (algorithms/iqn.py).
Schaul et al. (2016), as Rainbow (Hessel et al. 2018) uses it: a row is drawn with
probability P(i) = p_i^alpha / sum_k p_k^alpha, and its loss is weighted by
w_i = (N P(i))^-beta divided by the largest w of the batch.

What it changes and what it keeps: an IQN learner draws its batches from the newest rows
only (as many as its memory schedule says), and its replay ring is the shared learner's
(``ReplayBuffer`` in RAM, or ``CardReplayBuffer`` on the learner's device). This table only
changes WHICH rows inside that window are drawn, and weights their loss; N is the rows in
the window. The window, the budget of samples per row and the share of a batch drawn from
finished laps are as without it.

The table holds one number per ring slot, ``priority ** alpha``, on the same device as the
ring's rows (on the graphics card with a replay kept there), so drawing and updating need
no copy between the card and RAM. Rows are not marked as they arrive: before each draw the
table looks at how many rows the ring has taken in since (``total_inserted``) and gives
those slots the largest priority seen so far (Schaul et al.: new rows are drawn at least
once soon). After an update the drawn slots take their rows' loss magnitude plus epsilon.

A draw is an inverse-CDF draw over the window: the window's stretch of the table (one or
two slices, since the newest rows are consecutive slots round the ring), its running sum
(float64, so 200,000 small numbers add up exactly enough), ``count`` uniform numbers and a
binary search. That is one pass over the window per batch (200,000 numbers with the
settings of linesight-v2-g995.toml) and no wait for the card. The priorities are not
saved: after a restart every row kept starts again at the largest priority (1 at first).
"""

from __future__ import annotations

from typing import Any


class PriorityTable:
    """``priority ** alpha`` of every slot of a replay ring of ``capacity`` rows."""

    def __init__(
        self,
        capacity: int,
        *,
        alpha: float,
        epsilon: float,
        device: Any = "cpu",
        seed: int = 0,
    ) -> None:
        import torch

        if capacity <= 0:
            raise ValueError("a priority table needs a ring of at least one row")
        if not 0.0 <= alpha <= 1.0 or not epsilon > 0.0:
            raise ValueError("prioritized replay needs 0 <= alpha <= 1 and epsilon above 0")
        self.torch = torch
        self.capacity = int(capacity)
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)
        self.device = torch.device(device)
        # Every slot starts at priority 1 (Schaul et al.'s first "largest priority").
        self.weighted = torch.ones(self.capacity, dtype=torch.float32, device=self.device)
        # The largest priority seen so far (not raised to alpha); a tensor, so that keeping
        # it up to date never waits for the card.
        self.max_priority = torch.ones((), dtype=torch.float32, device=self.device)
        # How many of the ring's rows (its ``total_inserted``) have been given a priority.
        self.seen = 0
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        self._ages = torch.arange(self.capacity, dtype=torch.long, device=self.device)

    # ----------------------------------------------------------------------------------

    def _newest(self, replay: Any, count: int) -> Any:
        """The slots of the ring's ``count`` newest rows, newest first."""

        return (int(replay.position) - 1 - self._ages[:count]) % self.capacity

    def note_new_rows(self, replay: Any) -> int:
        """Give the rows the ring took in since the last look the largest priority seen so
        far; returns how many slots were marked."""

        total = int(replay.total_inserted)
        new = total - self.seen
        if new == 0:
            return 0
        # Fewer rows than before (another ring loaded) or a whole ring's worth: all of it.
        count = self.capacity if new < 0 or new >= self.capacity else new
        self.weighted[self._newest(replay, count)] = self.max_priority.pow(self.alpha)
        self.seen = total
        return count

    def draw(self, replay: Any, window: int, count: int, beta: float) -> tuple[Any, Any]:
        """``count`` slots from the ring's newest ``window`` rows, each drawn with
        probability proportional to its weight, and their importance-sampling weights
        (float32, the largest 1). Both are tensors on the table's device."""

        torch = self.torch
        if count <= 0:
            raise ValueError("a draw needs at least one row")
        self.note_new_rows(replay)
        window = max(1, min(int(replay.size), int(window), self.capacity))
        # The newest ``window`` rows are the slots from ``first`` on, round the ring: one
        # stretch of the table, or two when it wraps (the order does not matter to a draw).
        first = (int(replay.position) - window) % self.capacity
        if first + window <= self.capacity:
            weighted = self.weighted[first : first + window]
        else:
            wrapped = first + window - self.capacity
            weighted = torch.cat((self.weighted[first:], self.weighted[:wrapped]))
        running = torch.cumsum(weighted, dim=0, dtype=torch.float64)
        total = running[-1]
        targets = (
            torch.rand(count, generator=self.generator, device=self.device, dtype=torch.float64)
            * total
        )
        picks = torch.searchsorted(running, targets, right=True).clamp_(max=window - 1)
        probability = weighted[picks].to(torch.float64) / total
        weights = (window * probability).pow(-float(beta))
        weights = weights / weights.max()
        return (picks + first) % self.capacity, weights.to(torch.float32)

    def update(self, slots: Any, losses: Any) -> None:
        """The drawn rows' new priorities: their loss magnitude plus epsilon. A slot drawn
        more than once in the batch keeps one of its values."""

        torch = self.torch
        priorities = losses.detach().to(device=self.device, dtype=torch.float32).abs()
        priorities = priorities + self.epsilon
        self.max_priority = torch.maximum(self.max_priority, priorities.max())
        self.weighted[slots.to(self.device)] = priorities.pow(self.alpha)

    def priorities(self, slots: Any) -> Any:
        """The priorities (not raised to alpha) of these slots, for tests and status."""

        if self.alpha == 0.0:
            raise ValueError("with alpha 0 the priorities are not kept")
        return self.weighted[slots].pow(1.0 / self.alpha)
