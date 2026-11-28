"""A league's replay kept where the learner computes (the graphics card) instead of in RAM.

``ReplayBuffer`` holds every row in NumPy arrays in the computer's memory, and each batch
is copied to the graphics card before an update. With three million rows of 189 inputs that
is about 4.7 GB of RAM, on a PC where RAM is the tight resource and the card's 24 GB sit
nearly empty (2026-11-21: 2.8 GB in use during a ten-car league).

``CardReplayBuffer`` holds the same rows in tensors on the learner's device. Nothing about
the learning changes:

- the row numbers of a batch are drawn by the same NumPy generator in the same way, so a
  ``CardReplayBuffer`` and a ``ReplayBuffer`` with the same seed and the same rows give the
  same batches;
- the rows are stored in the same types (``float32`` or ``float16`` inputs, and so on) and
  handed to the learner as ``float32``, as ``ReplayBuffer.sample`` hands them;
- the batch is a ``ReplayBatch`` whose arrays are tensors already on the device, which the
  learner's ``torch.as_tensor(..., device=...)`` takes as they are. Only ``n_steps`` stays
  a NumPy array: the learner checks it with NumPy before it uses it, so a copy of that one
  column (a byte a row) is kept in RAM.

Rows go in through ``put_rows`` (``shared_learner.add_chunk`` checks them first, as it does
for the ring in RAM) and come out for saving through ``rows``. It works on any device, the
CPU included, which is how its tests compare it with ``ReplayBuffer``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS

# Every stored column, in the order ``put_rows`` and ``rows`` know them.
FIELDS: tuple[str, ...] = (
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
)


class CardReplayBuffer:
    """``ReplayBuffer``'s ring, with its columns as tensors on ``device``."""

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        *,
        device: Any,
        action_dim: int = 3,
        storage_dtype: str = "float32",
        seed: int | None = None,
        component_names: tuple[str, ...] = REWARD_COMPONENTS,
    ) -> None:
        import torch

        if capacity <= 0 or observation_dim <= 0 or action_dim <= 0:
            raise ValueError("capacity and dimensions must be positive")
        if storage_dtype not in {"float16", "float32"}:
            raise ValueError("storage_dtype must be float16 or float32")
        self.torch = torch
        self.device = torch.device(device)
        self.capacity = capacity
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.storage_dtype = np.dtype(storage_dtype)
        self.component_names = component_names
        stored = torch.float16 if storage_dtype == "float16" else torch.float32

        def column(*shape: int, dtype: Any) -> Any:
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.observations = column(capacity, observation_dim, dtype=stored)
        self.next_observations = column(capacity, observation_dim, dtype=stored)
        self.actions = column(capacity, action_dim, dtype=torch.float32)
        self.rewards = column(capacity, dtype=torch.float32)
        self.terminated = column(capacity, dtype=torch.bool)
        self.truncated = column(capacity, dtype=torch.bool)
        self.n_steps = column(capacity, dtype=torch.uint8)
        self.reward_components = column(capacity, len(component_names), dtype=torch.float32)
        # The learner checks a batch's n_steps with NumPy, so that column is kept here too.
        self._steps = np.empty(capacity, dtype=np.uint8)
        # One row in RAM: ``add`` runs a single row through ``ReplayBuffer.add``'s checks.
        self._row = ReplayBuffer(
            1,
            observation_dim,
            action_dim=action_dim,
            storage_dtype=storage_dtype,
            component_names=component_names,
        )
        self.position = 0
        self.size = 0
        self.total_inserted = 0
        self._rng = np.random.default_rng(seed)

    @property
    def allocated_bytes(self) -> int:
        """Bytes held on the device (the one column kept in RAM as well is not counted)."""

        return sum(
            int(column.element_size()) * int(column.nelement())
            for column in (getattr(self, name) for name in FIELDS)
        )

    def put_rows(self, slots: NDArray[np.integer[Any]], rows: dict[str, NDArray[Any]]) -> None:
        """Write already-checked rows at these ring slots. The ring's counters are the
        caller's to move, as they are when it writes into a ``ReplayBuffer``'s arrays."""

        torch = self.torch
        where = torch.as_tensor(np.asarray(slots, dtype=np.int64), device=self.device)
        for name in FIELDS:
            column = getattr(self, name)
            values = torch.from_numpy(np.ascontiguousarray(rows[name]))
            if values.dtype != column.dtype or values.shape[1:] != column.shape[1:]:
                raise ValueError(f"replay rows: {name} has another type or shape than the ring")
            column.index_copy_(0, where, values.to(self.device))
        self._steps[np.asarray(slots)] = rows["n_steps"]

    def add(
        self,
        observation: NDArray[np.floating[Any]],
        action: NDArray[np.floating[Any]] | tuple[float, ...],
        reward: float,
        next_observation: NDArray[np.floating[Any]],
        terminated: bool,
        truncated: bool,
        components: dict[str, float],
        *,
        n_steps: int = 1,
    ) -> None:
        """One row, refused for the same reasons as ``ReplayBuffer.add`` refuses it."""

        row = self._row
        row.add(
            observation, action, reward, next_observation, terminated, truncated, components,
            n_steps=n_steps,
        )  # fmt: skip
        self.put_rows(np.array([self.position]), {name: getattr(row, name)[:1] for name in FIELDS})
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total_inserted += 1

    def sample(self, batch_size: int) -> ReplayBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size < batch_size:
            raise ValueError(f"requested {batch_size} samples from replay of size {self.size}")
        return self.rows_at(self._rng.integers(0, self.size, size=batch_size))

    def rows_at(self, indices: Any) -> ReplayBatch:
        """The batch made of these ring slots (``sample`` draws them evenly; an IQN learner
        draws from the newest rows only).

        Slots given as a tensor (an IQN learner's prioritized draw, made on the device)
        stay on the device, and ``n_steps`` then comes from the device's own column as a
        tensor, so the batch needs no copy back to RAM; the IQN learner reads it as it is.
        """

        torch = self.torch
        if torch.is_tensor(indices):
            where = indices.to(device=self.device, dtype=torch.long)
            n_steps: Any = self.n_steps.index_select(0, where)
        else:
            indices = np.asarray(indices, dtype=np.int64)
            where = torch.as_tensor(indices, device=self.device)
            n_steps = self._steps[indices]
        return ReplayBatch(
            observations=self.observations.index_select(0, where).to(torch.float32),
            actions=self.actions.index_select(0, where),
            rewards=self.rewards.index_select(0, where),
            next_observations=self.next_observations.index_select(0, where).to(torch.float32),
            terminated=self.terminated.index_select(0, where).to(torch.float32),
            truncated=self.truncated.index_select(0, where).to(torch.float32),
            reward_components=self.reward_components.index_select(0, where),
            n_steps=n_steps,
        )

    def rows(self, name: str) -> NDArray[Any]:
        """The occupied rows of one column, copied back to RAM (for saving)."""

        if name not in FIELDS:
            raise KeyError(name)
        rows: NDArray[Any] = getattr(self, name)[: self.size].cpu().numpy()
        return rows


def stored_rows(replay: Any, name: str) -> NDArray[Any]:
    """The occupied rows of one column of either kind of replay, as a NumPy array."""

    if isinstance(replay, CardReplayBuffer):
        return replay.rows(name)
    rows: NDArray[Any] = getattr(replay, name)[: replay.size]
    return rows


def join_card_batches(*batches: ReplayBatch) -> ReplayBatch:
    """``concatenate_replay_batches`` for batches drawn from a ``CardReplayBuffer``."""

    import torch

    if not batches:
        raise ValueError("at least one replay batch is required")

    def joined(name: str) -> Any:
        return torch.cat([getattr(batch, name) for batch in batches], dim=0)

    steps = [
        np.ones(tuple(batch.rewards.shape), dtype=np.uint8) if batch.n_steps is None
        else batch.n_steps
        for batch in batches
    ]  # fmt: skip
    on_device = [part for part in steps if torch.is_tensor(part)]
    if on_device:
        # A prioritized draw's n_steps stays on the device (``rows_at``): all of it goes there.
        device = on_device[0].device
        n_steps: Any = torch.cat(
            [torch.as_tensor(part).to(device=device, dtype=torch.uint8) for part in steps]
        )
    else:
        n_steps = np.concatenate(steps, axis=0)
    return ReplayBatch(
        observations=joined("observations"),
        actions=joined("actions"),
        rewards=joined("rewards"),
        next_observations=joined("next_observations"),
        terminated=joined("terminated"),
        truncated=joined("truncated"),
        reward_components=joined("reward_components"),
        n_steps=n_steps,
    )
