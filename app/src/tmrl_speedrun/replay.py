"""Memory-bounded NumPy replay with separate termination/truncation semantics."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.reward import REWARD_COMPONENTS

# The columns of a replay, in the order its saved state lists them.
ROW_ARRAYS = (
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
)


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    observations: NDArray[np.floating[Any]]
    actions: NDArray[np.float32]
    rewards: NDArray[np.float32]
    next_observations: NDArray[np.floating[Any]]
    terminated: NDArray[np.float32]
    truncated: NDArray[np.float32]
    reward_components: NDArray[np.float32]
    # ``None`` keeps manually constructed legacy one-step test/benchmark batches valid.
    # ReplayBuffer samples always carry an explicit uint8 horizon.
    n_steps: NDArray[np.uint8] | None = None


def concatenate_replay_batches(*batches: ReplayBatch) -> ReplayBatch:
    """Concatenate already-sampled replay batches without changing their contents."""

    if not batches:
        raise ValueError("at least one replay batch is required")
    return ReplayBatch(
        observations=np.concatenate([batch.observations for batch in batches], axis=0),
        actions=np.concatenate([batch.actions for batch in batches], axis=0),
        rewards=np.concatenate([batch.rewards for batch in batches], axis=0),
        next_observations=np.concatenate(
            [batch.next_observations for batch in batches], axis=0
        ),
        terminated=np.concatenate([batch.terminated for batch in batches], axis=0),
        truncated=np.concatenate([batch.truncated for batch in batches], axis=0),
        reward_components=np.concatenate(
            [batch.reward_components for batch in batches], axis=0
        ),
        n_steps=np.concatenate(
            [
                (
                    np.ones(batch.rewards.shape, dtype=np.uint8)
                    if batch.n_steps is None
                    else batch.n_steps
                )
                for batch in batches
            ],
            axis=0,
        ),
    )


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        *,
        action_dim: int = 3,
        storage_dtype: str = "float32",
        seed: int | None = None,
        component_names: tuple[str, ...] = REWARD_COMPONENTS,
    ) -> None:
        if capacity <= 0 or observation_dim <= 0 or action_dim <= 0:
            raise ValueError("capacity and dimensions must be positive")
        if storage_dtype not in {"float16", "float32"}:
            raise ValueError("storage_dtype must be float16 or float32")
        self.capacity = capacity
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.storage_dtype = np.dtype(storage_dtype)
        self.component_names = component_names
        self.observations = np.empty((capacity, observation_dim), dtype=self.storage_dtype)
        self.next_observations = np.empty((capacity, observation_dim), dtype=self.storage_dtype)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty(capacity, dtype=np.bool_)
        self.n_steps = np.empty(capacity, dtype=np.uint8)
        self.reward_components = np.empty(
            (capacity, len(component_names)), dtype=np.float32
        )
        self.position = 0
        self.size = 0
        self.total_inserted = 0
        self._rng = np.random.default_rng(seed)

    @property
    def allocated_bytes(self) -> int:
        return sum(
            array.nbytes
            for array in (
                self.observations,
                self.next_observations,
                self.actions,
                self.rewards,
                self.terminated,
                self.truncated,
                self.n_steps,
                self.reward_components,
            )
        )

    @staticmethod
    def estimate_bytes(
        capacity: int,
        observation_dim: int,
        *,
        action_dim: int = 3,
        observation_bytes: int = 4,
        reward_components: int = len(REWARD_COMPONENTS),
    ) -> int:
        per_transition = (
            2 * observation_dim * observation_bytes
            + action_dim * 4
            + 4
            + 2
            + 1
            + reward_components * 4
        )
        return capacity * per_transition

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
        try:
            obs = np.asarray(observation)
            next_obs = np.asarray(next_observation)
            act = np.asarray(action)
            if obs.shape != (self.observation_dim,) or next_obs.shape != (self.observation_dim,):
                raise ValueError("observation dimension mismatch")
            if act.shape != (self.action_dim,):
                raise ValueError("action dimension mismatch")
            if not np.isfinite(obs).all() or not np.isfinite(next_obs).all():
                raise ValueError("non-finite observation cannot enter replay")
            if not np.isfinite(act).all() or not np.isfinite(reward):
                raise ValueError("non-finite action/reward cannot enter replay")
        except (TypeError, OverflowError) as error:
            raise ValueError("invalid numeric replay transition") from error
        if set(components) != set(self.component_names):
            raise ValueError("reward component schema mismatch")
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or not 1 <= n_steps <= 255:
            raise ValueError("n_steps must be an integer in [1, 255]")

        # Validate the actual stored representation before touching an occupied ring slot.
        # A finite float64 can overflow float32, and a finite float32 can overflow float16.
        # Component conversion must also finish before any otherwise valid row is overwritten.
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                stored_obs = np.asarray(obs, dtype=self.storage_dtype)
                stored_next_obs = np.asarray(next_obs, dtype=self.storage_dtype)
                stored_act = np.asarray(act, dtype=np.float32)
                stored_reward = np.asarray(reward, dtype=np.float32)
                stored_components = np.asarray(
                    [components[name] for name in self.component_names], dtype=np.float32
                )
                stored_terminated = np.asarray(terminated, dtype=np.bool_)
                stored_truncated = np.asarray(truncated, dtype=np.bool_)
        except (TypeError, OverflowError) as error:
            raise ValueError("invalid replay storage conversion") from error
        if not np.isfinite(stored_obs).all() or not np.isfinite(stored_next_obs).all():
            raise ValueError("non-finite observation after storage conversion cannot enter replay")
        if not np.isfinite(stored_act).all() or not np.isfinite(stored_reward).all():
            raise ValueError(
                "non-finite action/reward after storage conversion cannot enter replay"
            )
        if not np.isfinite(stored_components).all():
            raise ValueError("non-finite reward components cannot enter replay")
        if stored_reward.shape != () or stored_components.shape != (len(self.component_names),):
            raise ValueError("reward and components must be scalars")
        if stored_terminated.shape != () or stored_truncated.shape != ():
            raise ValueError("terminal flags must be scalars")

        index = self.position
        self.observations[index] = stored_obs
        self.next_observations[index] = stored_next_obs
        self.actions[index] = stored_act
        self.rewards[index] = stored_reward
        self.terminated[index] = stored_terminated
        self.truncated[index] = stored_truncated
        self.n_steps[index] = n_steps
        self.reward_components[index] = stored_components
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.total_inserted += 1

    def sample(self, batch_size: int) -> ReplayBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size < batch_size:
            raise ValueError(f"requested {batch_size} samples from replay of size {self.size}")
        indices = self._rng.integers(0, self.size, size=batch_size)
        return self.rows_at(indices)

    def rows_at(self, indices: NDArray[np.integer[Any]]) -> ReplayBatch:
        """The batch made of these ring slots (``sample`` draws them evenly; an IQN learner
        draws from the newest rows only)."""

        return ReplayBatch(
            observations=self.observations[indices].astype(np.float32, copy=False),
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_observations=self.next_observations[indices].astype(np.float32, copy=False),
            terminated=self.terminated[indices].astype(np.float32),
            truncated=self.truncated[indices].astype(np.float32),
            reward_components=self.reward_components[indices],
            n_steps=self.n_steps[indices],
        )

    def drop_rows_over_horizon(self, max_n_steps: int) -> int:
        """Leave out every row whose return looks more than ``max_n_steps`` decisions ahead;
        returns how many rows went.

        A run continued from one trained with longer n-step returns (a 10-step recipe
        continued with a 5-step one) would otherwise crash at its first update, because the
        update refuses a batch that holds such a row. The rows that stay keep their order,
        oldest first, from the start of the ring, so the next row goes in after the newest
        of them and the oldest is the first to be overwritten once the ring is full again.
        The sampler's random stream is left as it was.
        """

        if isinstance(max_n_steps, bool) or not isinstance(max_n_steps, int) or max_n_steps < 1:
            raise ValueError("max_n_steps must be a positive integer")
        if self.size == 0:
            return 0
        if self.size < self.capacity:
            order = np.arange(self.size)
        else:  # a full ring: its oldest row is the one at ``position``
            order = (self.position + np.arange(self.capacity)) % self.capacity
        keep = order[self.n_steps[order] <= max_n_steps]
        dropped = self.size - len(keep)
        if dropped == 0:
            return 0
        for name in ROW_ARRAYS:
            column = getattr(self, name)
            column[: len(keep)] = column[keep]  # one column's kept rows at a time in memory
        self.size = len(keep)
        self.position = self.size  # fewer rows than the ring holds now, so never the end
        return dropped

    def state_dict(self, *, include_data: bool = False) -> dict[str, Any]:
        """Return replay metadata and, when requested, the exact resumable contents.

        Only the occupied physical prefix is copied.  Before the buffer fills, insertion is
        contiguous and ``position == size``; after it fills, every physical slot is occupied.
        Keeping physical ring order (rather than chronological order) preserves both the next
        overwrite position and the indices selected by the restored sampler RNG.
        """

        state: dict[str, Any] = {
            "schema_version": 2,
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "storage_dtype": self.storage_dtype.name,
            "component_names": self.component_names,
            "position": self.position,
            "size": self.size,
            "total_inserted": self.total_inserted,
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }
        if include_data:
            occupied = self.size
            state["data"] = {
                "observations": self.observations[:occupied].copy(),
                "next_observations": self.next_observations[:occupied].copy(),
                "actions": self.actions[:occupied].copy(),
                "rewards": self.rewards[:occupied].copy(),
                "terminated": self.terminated[:occupied].copy(),
                "truncated": self.truncated[:occupied].copy(),
                "n_steps": self.n_steps[:occupied].copy(),
                "reward_components": self.reward_components[:occupied].copy(),
            }
        return state

    def file_state(self) -> dict[str, Any]:
        """``state_dict(include_data=True)`` made for ``torch.save``: the rows are tensors
        that share this replay's own memory, which torch writes straight into the file.

        Saved as NumPy arrays, each column was first copied, and torch's default pickle
        format then wrote every byte of it out as text: about six times the replay in extra
        memory for as long as one was being saved (a 143 MB column took 956 MB more in a
        test). A 16 GB PC running a CPU league ran out of memory when every car saved at
        the same moment. Saved this way it takes no extra memory and the file is no larger
        than the rows. ``load_state_dict`` reads both kinds, so replays saved before load as
        they always did. Nothing may add rows while the returned state is in use, as the
        tensors are this replay's memory, not a copy.
        """

        import torch

        state = self.state_dict()
        occupied = self.size
        state["data"] = {
            name: torch.from_numpy(getattr(self, name)[:occupied]) for name in ROW_ARRAYS
        }
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore an exact full replay snapshot, rejecting metadata-only checkpoints."""

        if state.get("schema_version") != 2:
            if "data" not in state:
                raise ValueError(
                    "checkpoint replay is metadata-only and cannot be continued exactly"
                )
            raise ValueError("incompatible replay checkpoint schema")
        expected_metadata: dict[str, Any] = {
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "storage_dtype": self.storage_dtype.name,
            "component_names": self.component_names,
        }
        for name, expected in expected_metadata.items():
            observed = state.get(name)
            if name == "component_names" and isinstance(observed, list):
                observed = tuple(observed)
            if observed != expected:
                raise ValueError(
                    f"replay checkpoint {name} mismatch: expected {expected!r}, "
                    f"observed {observed!r}"
                )

        try:
            position = int(state["position"])
            size = int(state["size"])
            total_inserted = int(state["total_inserted"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid replay checkpoint counters") from exc
        if not 0 <= size <= self.capacity:
            raise ValueError("replay checkpoint size is outside capacity")
        if size < self.capacity:
            if position != size:
                raise ValueError("partially filled replay checkpoint has invalid position")
        elif not 0 <= position < self.capacity:
            raise ValueError("full replay checkpoint has invalid position")
        if total_inserted < size:
            raise ValueError("replay checkpoint total_inserted is smaller than size")

        data = state.get("data")
        if not isinstance(data, dict):
            raise ValueError(
                "checkpoint replay has no transition arrays and cannot be continued exactly"
            )
        array_specs = {
            "observations": (self.observations, (size, self.observation_dim)),
            "next_observations": (
                self.next_observations,
                (size, self.observation_dim),
            ),
            "actions": (self.actions, (size, self.action_dim)),
            "rewards": (self.rewards, (size,)),
            "terminated": (self.terminated, (size,)),
            "truncated": (self.truncated, (size,)),
            "n_steps": (self.n_steps, (size,)),
            "reward_components": (
                self.reward_components,
                (size, len(self.component_names)),
            ),
        }
        restored: dict[str, NDArray[Any]] = {}
        for name, (destination, shape) in array_specs.items():
            if name not in data:
                if name == "n_steps":
                    # Replay schema v2 predates explicit multi-step horizons. Every such
                    # row is definitionally a one-step SAC transition.
                    restored[name] = np.ones(shape, dtype=np.uint8)
                    continue
                raise ValueError(f"replay checkpoint is missing {name} array")
            array = np.asarray(data[name])
            if array.shape != shape:
                raise ValueError(
                    f"replay checkpoint {name} shape mismatch: expected {shape}, "
                    f"observed {array.shape}"
                )
            if array.dtype != destination.dtype:
                raise ValueError(
                    f"replay checkpoint {name} dtype mismatch: expected "
                    f"{destination.dtype}, observed {array.dtype}"
                )
            if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                raise ValueError(f"replay checkpoint {name} contains non-finite values")
            if name == "n_steps" and np.any(array < 1):
                raise ValueError("replay checkpoint n_steps contains a zero horizon")
            restored[name] = array

        rng_state = state.get("rng_state")
        if not isinstance(rng_state, dict):
            raise ValueError("replay checkpoint has invalid RNG state")
        expected_bit_generator = self._rng.bit_generator.state.get("bit_generator")
        if rng_state.get("bit_generator") != expected_bit_generator:
            raise ValueError("replay checkpoint bit-generator mismatch")
        try:
            # Validate before mutating any replay contents.
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = copy.deepcopy(rng_state)
        except (TypeError, ValueError) as exc:
            raise ValueError("replay checkpoint has invalid RNG state") from exc

        for name, (destination, _shape) in array_specs.items():
            destination[:size] = restored[name]
        self.position = position
        self.size = size
        self.total_inserted = total_inserted
        self._rng.bit_generator.state = copy.deepcopy(rng_state)
