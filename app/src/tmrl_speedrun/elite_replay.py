"""Shared episode-aware protected replay for the FIFO-versus-elite experiment.

Both arms use this archive, exact checkpoint schema, and episode-uniform sampler. The active
retention policy is deliberately excluded from archive state: migrations can therefore start
with identical episode metadata, physical layout, replay RNG, and sampler RNG. Only the rule
applied to future authenticated successful episodes differs between control and treatment.

Historical schema4 retains its exclusive-pedal contract and exact digest domain. Independent
pedals require an explicit constructor opt-in and distinct schema5 contract/digest domains;
loading never infers or upgrades this capability from historical rows.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.async_ipc import TransitionRecord
from tmrl_speedrun.episode_returns import (
    EpisodeReturnError,
    complete_episode_n_step_arrays,
)
from tmrl_speedrun.replay import ReplayBatch, ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS

FIFO_SUCCESS_POLICY: Final = "fifo_success_v1"
ELITE_TOP_K_SUCCESS_POLICY: Final = "elite_top_k_success_v1"
EpisodeRetentionPolicy = Literal["fifo_success_v1", "elite_top_k_success_v1"]
EPISODE_RETENTION_POLICIES = frozenset({FIFO_SUCCESS_POLICY, ELITE_TOP_K_SUCCESS_POLICY})
EXCLUSIVE_PEDALS_ACTION_CONTRACT: Final = "exclusive_pedals_v1"
INDEPENDENT_PEDALS_ACTION_CONTRACT: Final = "independent_pedals_v1"
EpisodeActionContract = Literal["exclusive_pedals_v1", "independent_pedals_v1"]
_ACTION_CONTRACTS = frozenset(
    {EXCLUSIVE_PEDALS_ACTION_CONTRACT, INDEPENDENT_PEDALS_ACTION_CONTRACT}
)
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
TRANSITION_V2_TIME_ATTESTATION: Literal["transition_record_v2"] = "transition_record_v2"
LEGACY_EVENT_TIME_ATTESTATION: Literal["legacy_metrics_event_chain_v1"] = (
    "legacy_metrics_event_chain_v1"
)
EpisodeTimeAttestationKind = Literal["transition_record_v2", "legacy_metrics_event_chain_v1"]
_TIME_ATTESTATION_KINDS = frozenset({TRANSITION_V2_TIME_ATTESTATION, LEGACY_EVENT_TIME_ATTESTATION})

_ARRAY_NAMES = (
    "observations",
    "next_observations",
    "actions",
    "rewards",
    "terminated",
    "truncated",
    "n_steps",
    "reward_components",
)
_RAW_ARRAY_NAMES = _ARRAY_NAMES
N_STEP_RETURN_KIND = "complete_episode_n_step_v1"
N_STEP_REWARD_ACCUMULATION = "python_float_left_to_right_then_float32"
_STATE_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "capacity",
        "observation_dim",
        "action_dim",
        "storage_dtype",
        "component_names",
        "return_semantics",
        "samples_per_batch",
        "top_k_episodes",
        "source_checkpoint_sha256",
        "observed",
        "retained",
        "raw_episodes",
        "sampling",
        "sampler_rng_state",
        "replay",
        "integrity_sha256",
    }
)


class EliteReplayError(ValueError):
    """Raised when elite replay input or persisted state is not self-consistent."""


@dataclass(frozen=True, slots=True)
class EliteEpisodeMetadata:
    """Ranking and integrity metadata for one retained complete episode."""

    episode_id: str
    episode_time_ms: int
    terminal_transition_id: int
    length: int
    time_attestation_kind: EpisodeTimeAttestationKind
    terminal_transition_sha256: str
    time_evidence_sha256: str | None
    raw_episode_content_sha256: str
    derived_replay_content_sha256: str

    @property
    def content_sha256(self) -> str:
        """Compatibility alias: retention ranks only authenticated raw episodes."""

        return self.raw_episode_content_sha256

    @property
    def rank_key(self) -> tuple[int, int, str]:
        return (
            self.episode_time_ms,
            self.terminal_transition_id,
            self.raw_episode_content_sha256,
        )

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "episode_time_ms": self.episode_time_ms,
            "terminal_transition_id": self.terminal_transition_id,
            "length": self.length,
            "time_attestation": {
                "schema_version": 1,
                "kind": self.time_attestation_kind,
                "terminal_transition_sha256": self.terminal_transition_sha256,
                "evidence_sha256": self.time_evidence_sha256,
            },
            "raw_episode_content_sha256": self.raw_episode_content_sha256,
            "derived_replay_content_sha256": self.derived_replay_content_sha256,
        }


@dataclass(frozen=True, slots=True)
class EpisodeConsideration:
    """Auditable result emitted after every authenticated successful episode."""

    episode_id: str
    authenticated_finish_time_ms: int
    terminal_transition_id: int
    entered_protected_replay: bool
    displaced_episode_ids: tuple[str, ...]
    elite_rank: int | None

    def __bool__(self) -> bool:
        return self.entered_protected_replay

    def to_state_dict(self) -> dict[str, Any]:
        displaced = list(self.displaced_episode_ids)
        return {
            "episode_id": self.episode_id,
            "authenticated_finish_time_ms": self.authenticated_finish_time_ms,
            "terminal_transition_id": self.terminal_transition_id,
            "entered_protected_replay": self.entered_protected_replay,
            "displaced_episode_id": displaced[0] if len(displaced) == 1 else None,
            "displaced_episode_ids": displaced,
            "elite_rank": self.elite_rank,
        }


@dataclass(frozen=True, slots=True)
class _RetainedEpisode:
    metadata: EliteEpisodeMetadata
    raw_arrays: dict[str, NDArray[Any]]
    transition_ids: NDArray[np.int64]
    transition_sha256: tuple[str, ...]
    previous_transition_sha256: tuple[str, ...]
    arrays: dict[str, NDArray[Any]]


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EliteReplayError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise EliteReplayError(f"{name} must be a SHA-256 digest")
    normalized = value.lower()
    if len(normalized) != 64 or any(char not in "0123456789abcdef" for char in normalized):
        raise EliteReplayError(f"{name} must be a SHA-256 digest")
    return normalized


def _episode_identifier(value: Any) -> str:
    if not isinstance(value, str) or _EPISODE_ID.fullmatch(value) is None:
        raise EliteReplayError("episode_id must be a safe non-empty identifier")
    return value


def _time_attestation(
    *,
    kind: Any,
    terminal_transition_sha256: Any,
    evidence_sha256: Any,
) -> tuple[EpisodeTimeAttestationKind, str, str | None]:
    if kind not in _TIME_ATTESTATION_KINDS or not isinstance(kind, str):
        raise EliteReplayError("episode finish-time attestation kind is invalid")
    terminal_sha = _sha256(terminal_transition_sha256, "terminal transition attestation")
    if kind == TRANSITION_V2_TIME_ATTESTATION:
        if evidence_sha256 is not None:
            raise EliteReplayError("transition-v2 finish time cannot carry legacy evidence")
        return TRANSITION_V2_TIME_ATTESTATION, terminal_sha, None
    evidence_sha = _sha256(evidence_sha256, "legacy finish-time evidence")
    return LEGACY_EVENT_TIME_ATTESTATION, terminal_sha, evidence_sha


def _update_digest(hasher: Any, value: Any) -> None:
    """Hash the small checkpoint value domain without pickle or platform text formats."""

    if value is None:
        hasher.update(b"none\x00")
        return
    if isinstance(value, (bool, np.bool_)):
        hasher.update(b"bool\x00\x01" if bool(value) else b"bool\x00\x00")
        return
    if isinstance(value, (int, np.integer)):
        encoded = str(int(value)).encode("ascii")
        hasher.update(b"int\x00" + struct.pack(">Q", len(encoded)) + encoded)
        return
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise EliteReplayError("elite replay digest cannot contain non-finite floats")
        hasher.update(b"float\x00" + struct.pack(">d", number))
        return
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        hasher.update(b"str\x00" + struct.pack(">Q", len(encoded)) + encoded)
        return
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        dtype = contiguous.dtype.str.encode("ascii")
        hasher.update(b"ndarray\x00" + struct.pack(">Q", len(dtype)) + dtype)
        hasher.update(struct.pack(">Q", contiguous.ndim))
        for dimension in contiguous.shape:
            hasher.update(struct.pack(">Q", dimension))
        payload = contiguous.tobytes(order="C")
        hasher.update(struct.pack(">Q", len(payload)) + payload)
        return
    if isinstance(value, Mapping):
        hasher.update(b"mapping\x00")
        if any(not isinstance(key, str) for key in value):
            raise EliteReplayError("elite replay digest mappings require string keys")
        for key in sorted(value):
            _update_digest(hasher, key)
            _update_digest(hasher, value[key])
        hasher.update(b"mapping_end\x00")
        return
    if isinstance(value, (list, tuple)):
        hasher.update(b"sequence\x00")
        for item in value:
            _update_digest(hasher, item)
        hasher.update(b"sequence_end\x00")
        return
    raise EliteReplayError(f"unsupported elite replay digest type: {type(value).__name__}")


def elite_state_digest(value: Any) -> str:
    """Return a deterministic digest for elite replay metadata, arrays, and RNG state."""

    hasher = hashlib.sha256()
    _update_digest(hasher, value)
    return hasher.hexdigest()


def _raw_episode_digest(
    *,
    episode_id: str,
    episode_time_ms: int,
    terminal_transition_id: int,
    time_attestation_kind: EpisodeTimeAttestationKind,
    terminal_transition_sha256: str,
    time_evidence_sha256: str | None,
    transition_ids: NDArray[np.int64],
    transition_sha256: tuple[str, ...],
    previous_transition_sha256: tuple[str, ...],
    arrays: Mapping[str, NDArray[Any]],
    action_contract: EpisodeActionContract = "exclusive_pedals_v1",
) -> str:
    return elite_state_digest(
        {
            "schema_version": 5 if action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT else 4,
            **(
                {"action_contract": action_contract}
                if action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
                else {}
            ),
            "representation": "authenticated_raw_one_step_episode",
            "episode_id": episode_id,
            "episode_time_ms": episode_time_ms,
            "terminal_transition_id": terminal_transition_id,
            "time_attestation": {
                "schema_version": 1,
                "kind": time_attestation_kind,
                "terminal_transition_sha256": terminal_transition_sha256,
                "evidence_sha256": time_evidence_sha256,
            },
            "transition_chain": {
                "transition_ids": transition_ids,
                "transition_sha256": transition_sha256,
                "previous_transition_sha256": previous_transition_sha256,
            },
            "arrays": {name: arrays[name] for name in _RAW_ARRAY_NAMES},
        }
    )


def _derived_episode_digest(
    *,
    raw_episode_content_sha256: str,
    return_semantics: Mapping[str, Any],
    arrays: Mapping[str, NDArray[Any]],
    action_contract: EpisodeActionContract = "exclusive_pedals_v1",
) -> str:
    return elite_state_digest(
        {
            "schema_version": 5 if action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT else 4,
            **(
                {"action_contract": action_contract}
                if action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
                else {}
            ),
            "representation": "derived_n_step_replay_episode",
            "raw_episode_content_sha256": raw_episode_content_sha256,
            "return_semantics": dict(return_semantics),
            "arrays": {name: arrays[name] for name in _ARRAY_NAMES},
        }
    )


class EpisodeSuccessReplayArchive:
    """Keep complete successful episodes and sample episodes without length weighting."""

    SCHEMA_VERSION = 4
    INDEPENDENT_PEDALS_SCHEMA_VERSION = 5
    KIND = "episode_success_replay"

    def __init__(
        self,
        capacity: int,
        observation_dim: int,
        *,
        retention_policy: EpisodeRetentionPolicy,
        top_k_episodes: int,
        source_checkpoint_sha256: str,
        samples_per_batch: int = 4,
        action_dim: int = 3,
        storage_dtype: str = "float32",
        seed: int | None = None,
        component_names: tuple[str, ...] = REWARD_COMPONENTS,
        n_step: int = 1,
        gamma: float = 0.99,
        action_contract: EpisodeActionContract = "exclusive_pedals_v1",
    ) -> None:
        if retention_policy not in EPISODE_RETENTION_POLICIES:
            raise EliteReplayError("unsupported successful-episode retention policy")
        normalized_capacity = _integer(capacity, "capacity", minimum=1)
        normalized_observation_dim = _integer(observation_dim, "observation_dim", minimum=1)
        normalized_action_dim = _integer(action_dim, "action_dim", minimum=1)
        if not isinstance(action_contract, str) or action_contract not in _ACTION_CONTRACTS:
            raise EliteReplayError("unsupported protected episode action contract")
        if action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT and normalized_action_dim != 3:
            raise EliteReplayError("independent-pedal action contract requires three action fields")
        normalized_top_k = _integer(top_k_episodes, "top_k_episodes", minimum=1)
        normalized_samples = _integer(samples_per_batch, "samples_per_batch", minimum=1)
        normalized_n_step = _integer(n_step, "n_step", minimum=1)
        if normalized_n_step not in {1, 3, 5, 10}:
            raise EliteReplayError("n_step must be one of 1, 3, 5, or 10")
        if (
            isinstance(gamma, bool)
            or not isinstance(gamma, (int, float))
            or not math.isfinite(float(gamma))
            or not 0.0 < float(gamma) <= 1.0
        ):
            raise EliteReplayError("gamma must be finite and in (0, 1]")
        if (
            not component_names
            or len(set(component_names)) != len(component_names)
            or "finish" not in component_names
        ):
            raise EliteReplayError("component_names must be non-empty and unique")
        self.retention_policy = retention_policy
        self.capacity = normalized_capacity
        self.observation_dim = normalized_observation_dim
        self.action_dim = normalized_action_dim
        self._action_contract = action_contract
        self.storage_dtype = np.dtype(storage_dtype)
        if self.storage_dtype.name not in {"float16", "float32"}:
            raise EliteReplayError("storage_dtype must be float16 or float32")
        self.top_k_episodes = normalized_top_k
        self.samples_per_batch = normalized_samples
        self.source_checkpoint_sha256 = _sha256(source_checkpoint_sha256, "source checkpoint")
        self.component_names = tuple(component_names)
        self.n_step = normalized_n_step
        self.gamma = float(gamma)
        self.seed = seed
        self.replay = ReplayBuffer(
            self.capacity,
            self.observation_dim,
            action_dim=self.action_dim,
            storage_dtype=self.storage_dtype.name,
            seed=seed,
            component_names=self.component_names,
        )
        self._sampler_rng = np.random.default_rng(seed)
        self.successful_episodes_observed = 0
        self.successful_transitions_observed = 0
        self.last_terminal_transition_id = 0
        self.sampling_update_batches = 0
        self.sampling_total_training_samples = 0
        self.protected_samples_drawn = 0
        self._sampling_batch_size: int | None = None
        self.episode_sample_counts: dict[str, int] = {}
        self.last_consideration: EpisodeConsideration | None = None
        self.consideration_history: list[dict[str, Any]] = []
        self._episodes: list[_RetainedEpisode] = []

    @property
    def action_contract(self) -> EpisodeActionContract:
        """Explicit constructor-owned admission contract, not a load-time inference."""

        return self._action_contract

    @property
    def schema_version(self) -> int:
        """The opt-in action contract is never inferred from historical stored rows."""

        return (
            self.INDEPENDENT_PEDALS_SCHEMA_VERSION
            if self.action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
            else self.SCHEMA_VERSION
        )

    @property
    def return_semantics(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": N_STEP_RETURN_KIND,
            "n_step": self.n_step,
            "gamma": self.gamma,
            "component_names": list(self.component_names),
            "reward_accumulation": N_STEP_REWARD_ACCUMULATION,
            "boundary_rule": "complete_episode_no_crossing_terminal_tail",
        }

    @property
    def size(self) -> int:
        return self.replay.size

    @property
    def total_inserted(self) -> int:
        return self.replay.total_inserted

    @property
    def retained_metadata(self) -> tuple[EliteEpisodeMetadata, ...]:
        return tuple(episode.metadata for episode in self._episodes)

    def _retained_metadata_after_candidate(
        self, candidates: list[EliteEpisodeMetadata]
    ) -> list[EliteEpisodeMetadata]:
        retained = list(candidates)
        if self.retention_policy == FIFO_SUCCESS_POLICY:
            while retained and sum(item.length for item in retained) > self.capacity:
                retained.pop(0)
            return retained
        retained.sort(key=lambda item: item.rank_key)
        retained = retained[: self.top_k_episodes]
        while retained and sum(item.length for item in retained) > self.capacity:
            retained.pop()
        retained.sort(key=lambda item: item.terminal_transition_id)
        return retained

    def record_main_only_batch(self, total_batch_size: int) -> None:
        total = _integer(total_batch_size, "total_batch_size", minimum=1)
        self._record_sampling_batch_size(total)
        self.sampling_update_batches += 1
        self.sampling_total_training_samples += total

    def _record_sampling_batch_size(self, total_batch_size: int) -> None:
        if total_batch_size <= self.samples_per_batch:
            raise EliteReplayError(
                "training batch must contain main replay rows beyond protected samples"
            )
        if self._sampling_batch_size is None:
            self._sampling_batch_size = total_batch_size
        elif self._sampling_batch_size != total_batch_size:
            raise EliteReplayError("training batch size changed during protected sampling")

    def sample(
        self,
        batch_size: int | None = None,
        *,
        total_batch_size: int,
    ) -> ReplayBatch:
        """Sample an episode uniformly, then a row uniformly within that episode."""

        count = self.samples_per_batch if batch_size is None else batch_size
        count = _integer(count, "batch_size", minimum=1)
        if count != self.samples_per_batch:
            raise EliteReplayError("protected sample count must equal configured samples_per_batch")
        if not self._episodes:
            raise EliteReplayError(
                f"requested {count} protected samples from archive of size {self.size}"
            )
        total = _integer(total_batch_size, "total_batch_size", minimum=count)
        self._record_sampling_batch_size(total)
        episode_indices = self._sampler_rng.integers(0, len(self._episodes), size=count)
        offsets = np.cumsum(
            np.asarray(
                [0, *[episode.metadata.length for episode in self._episodes]],
                dtype=np.int64,
            )
        )
        replay_indices = np.empty(count, dtype=np.int64)
        for sample_index, episode_index_raw in enumerate(episode_indices):
            episode_index = int(episode_index_raw)
            episode = self._episodes[episode_index]
            row = int(self._sampler_rng.integers(0, episode.metadata.length))
            replay_indices[sample_index] = offsets[episode_index] + row
            episode_id = episode.metadata.episode_id
            self.episode_sample_counts[episode_id] = (
                self.episode_sample_counts.get(episode_id, 0) + 1
            )
        self.sampling_update_batches += 1
        self.sampling_total_training_samples += total
        self.protected_samples_drawn += count
        replay = self.replay
        return ReplayBatch(
            observations=replay.observations[replay_indices].astype(np.float32, copy=False),
            actions=replay.actions[replay_indices],
            rewards=replay.rewards[replay_indices],
            next_observations=replay.next_observations[replay_indices].astype(
                np.float32, copy=False
            ),
            terminated=replay.terminated[replay_indices].astype(np.float32),
            truncated=replay.truncated[replay_indices].astype(np.float32),
            reward_components=replay.reward_components[replay_indices],
            n_steps=replay.n_steps[replay_indices],
        )

    def _validated_raw_arrays(
        self,
        *,
        observations: Any,
        actions: Any,
        rewards: Any,
        next_observations: Any,
        terminated: Any,
        truncated: Any,
        n_steps: Any,
        reward_components: Any,
    ) -> dict[str, NDArray[Any]]:
        try:
            raw_terminated = np.asarray(terminated)
            raw_truncated = np.asarray(truncated)
            raw_n_steps = np.asarray(n_steps)
        except (TypeError, ValueError) as exc:
            raise EliteReplayError("episode terminal or n-step arrays are invalid") from exc
        if raw_terminated.dtype.kind != "b" or raw_truncated.dtype.kind != "b":
            raise EliteReplayError("episode terminal flags must contain exact booleans")
        if raw_n_steps.dtype.kind not in {"i", "u"} or raw_n_steps.dtype.kind == "b":
            raise EliteReplayError("episode n_steps must contain exact integers")
        if np.any(raw_n_steps != 1):
            raise EliteReplayError("elite protected replay requires raw one-step transitions")
        try:
            arrays: dict[str, NDArray[Any]] = {
                "observations": np.asarray(observations, dtype=self.storage_dtype),
                "next_observations": np.asarray(next_observations, dtype=self.storage_dtype),
                "actions": np.asarray(actions, dtype=np.float32),
                # Preserve decoded JSON / TransitionRecord Python-float values.  The
                # canonical n-step reducer casts only the completed return to float32.
                "rewards": np.asarray(rewards, dtype=np.float64),
                "terminated": raw_terminated.astype(np.bool_, copy=False),
                "truncated": raw_truncated.astype(np.bool_, copy=False),
                "n_steps": raw_n_steps.astype(np.uint8, copy=False),
                "reward_components": np.asarray(reward_components, dtype=np.float64),
            }
        except (TypeError, ValueError, OverflowError) as exc:
            raise EliteReplayError("successful episode arrays are invalid") from exc
        length = arrays["rewards"].shape[0] if arrays["rewards"].ndim == 1 else -1
        shapes = {
            "observations": (length, self.observation_dim),
            "next_observations": (length, self.observation_dim),
            "actions": (length, self.action_dim),
            "rewards": (length,),
            "terminated": (length,),
            "truncated": (length,),
            "n_steps": (length,),
            "reward_components": (length, len(self.component_names)),
        }
        if length <= 0:
            raise EliteReplayError("successful episode must contain at least one transition")
        if length > self.capacity:
            raise EliteReplayError("one successful episode exceeds elite replay capacity")
        for name, expected in shapes.items():
            if arrays[name].shape != expected:
                raise EliteReplayError(
                    f"elite episode {name} shape mismatch: expected {expected}, "
                    f"observed {arrays[name].shape}"
                )
            if (
                np.issubdtype(arrays[name].dtype, np.floating)
                and not np.isfinite(arrays[name]).all()
            ):
                raise EliteReplayError(f"elite episode {name} contains non-finite values")
            arrays[name] = np.ascontiguousarray(arrays[name]).copy()
        if np.any(arrays["terminated"][:-1]) or not bool(arrays["terminated"][-1]):
            raise EliteReplayError("elite episode must terminate exactly on its final row")
        if np.any(arrays["truncated"]):
            raise EliteReplayError("truncated episodes are not eligible for elite replay")
        actions_array = arrays["actions"]
        if self.action_dim == 3 and (
            np.any(actions_array[:, 0] < -1.0)
            or np.any(actions_array[:, 0] > 1.0)
            or np.any(actions_array[:, 1:] < 0.0)
            or np.any(actions_array[:, 1:] > 1.0)
        ):
            raise EliteReplayError("protected episode action is outside controller bounds")
        if (
            self.action_contract == EXCLUSIVE_PEDALS_ACTION_CONTRACT
            and self.action_dim == 3
            and np.any((actions_array[:, 1] > 0.0) & (actions_array[:, 2] > 0.0))
        ):
            raise EliteReplayError("joint gas+brake rows cannot enter protected replay")
        if length > 1 and not np.array_equal(
            arrays["next_observations"][:-1], arrays["observations"][1:]
        ):
            raise EliteReplayError("protected episode observations are not transition-continuous")
        component_sums = arrays["reward_components"].sum(axis=1, dtype=np.float64)
        if not np.allclose(arrays["rewards"], component_sums, rtol=0.0, atol=1.0e-5):
            raise EliteReplayError("protected episode reward differs from reward-component sum")
        finish_index = self.component_names.index("finish")
        finish_rewards = arrays["reward_components"][:, finish_index]
        if np.any(finish_rewards[:-1] != 0.0) or float(finish_rewards[-1]) <= 0.0:
            raise EliteReplayError("elite episode requires one positive final finish reward")
        return arrays

    def _derive_arrays(self, raw_arrays: Mapping[str, NDArray[Any]]) -> dict[str, NDArray[Any]]:
        components = [
            {
                name: float(raw_arrays["reward_components"][row, index])
                for index, name in enumerate(self.component_names)
            }
            for row in range(int(raw_arrays["rewards"].shape[0]))
        ]
        try:
            derived = complete_episode_n_step_arrays(
                observations=raw_arrays["observations"],
                actions=raw_arrays["actions"],
                rewards=[float(value) for value in raw_arrays["rewards"]],
                next_observations=raw_arrays["next_observations"],
                terminated=raw_arrays["terminated"],
                truncated=raw_arrays["truncated"],
                reward_components=components,
                n_step=self.n_step,
                gamma=self.gamma,
                observation_dim=self.observation_dim,
                action_dim=self.action_dim,
                component_names=self.component_names,
                storage_dtype=self.storage_dtype.name,
            )
        except EpisodeReturnError as exc:
            raise EliteReplayError(f"could not derive protected n-step returns: {exc}") from exc
        length = int(raw_arrays["rewards"].shape[0])
        expected_horizons = np.asarray(
            [min(self.n_step, length - index) for index in range(length)],
            dtype=np.uint8,
        )
        if not np.array_equal(derived["n_steps"], expected_horizons):
            raise EliteReplayError("derived protected n-step horizons are invalid")
        return derived

    @staticmethod
    def _validated_transition_chain(
        *,
        length: int,
        terminal_transition_id: int,
        terminal_transition_sha256: str,
        transition_ids: Any,
        transition_sha256: Any,
        previous_transition_sha256: Any,
    ) -> tuple[NDArray[np.int64], tuple[str, ...], tuple[str, ...]]:
        raw_ids = np.asarray(transition_ids)
        if (
            raw_ids.dtype.kind not in {"i", "u"}
            or raw_ids.dtype.kind == "b"
            or raw_ids.shape != (length,)
        ):
            raise EliteReplayError("raw episode transition IDs are invalid")
        ids = np.ascontiguousarray(raw_ids, dtype=np.int64).copy()
        if (
            int(ids[0]) < 1
            or int(ids[-1]) != terminal_transition_id
            or (length > 1 and not np.all(ids[1:] == ids[:-1] + 1))
        ):
            raise EliteReplayError("raw episode transition IDs are not consecutive")
        try:
            hashes = tuple(_sha256(value, "raw episode transition") for value in transition_sha256)
            previous = tuple(
                _sha256(value, "raw episode previous transition")
                for value in previous_transition_sha256
            )
        except TypeError as exc:
            raise EliteReplayError("raw episode transition chain is invalid") from exc
        if len(hashes) != length or len(previous) != length:
            raise EliteReplayError("raw episode transition chain length is invalid")
        if hashes[-1] != terminal_transition_sha256 or (length > 1 and previous[1:] != hashes[:-1]):
            raise EliteReplayError("raw episode transition hash chain is broken")
        return ids, hashes, previous

    def consider_transition_v2_episode(
        self,
        *,
        transitions: Sequence[TransitionRecord],
    ) -> EpisodeConsideration:
        """Admit one runtime success from its full verified ordered transition chain."""

        records = tuple(transitions)
        if not records:
            raise EliteReplayError("runtime protected episode transition chain is empty")
        for record in records:
            record.verify_content_hash()
        terminal_transition = records[-1]
        if (
            any(record.schema_version != 2 for record in records)
            or terminal_transition.episode_finish_time_ms is None
            or any(
                record.collector_session_id != terminal_transition.collector_session_id
                or record.collector.episodes_started
                != terminal_transition.collector.episodes_started
                for record in records
            )
        ):
            raise EliteReplayError(
                "runtime protected episode requires one verified schema-v2 sequence"
            )
        return self._consider_episode(
            episode_id=(
                f"{terminal_transition.collector_session_id}:{terminal_transition.transition_id}"
            ),
            episode_time_ms=terminal_transition.episode_finish_time_ms,
            terminal_transition_id=terminal_transition.transition_id,
            time_attestation_kind=TRANSITION_V2_TIME_ATTESTATION,
            terminal_transition_sha256=terminal_transition.content_sha256,
            time_evidence_sha256=None,
            terminal_transition=terminal_transition,
            transition_ids=[record.transition_id for record in records],
            transition_sha256=[record.content_sha256 for record in records],
            previous_transition_sha256=[record.previous_transition_sha256 for record in records],
            observations=[record.observation for record in records],
            actions=[record.replay_action for record in records],
            rewards=[record.reward for record in records],
            next_observations=[record.next_observation for record in records],
            terminated=[record.terminated for record in records],
            truncated=[record.truncated for record in records],
            n_steps=[1 for _record in records],
            reward_components=[
                [record.reward_components[name] for name in self.component_names]
                for record in records
            ],
        )

    def import_legacy_episode(
        self,
        *,
        episode_id: str,
        episode_time_ms: int,
        terminal_transition_id: int,
        terminal_transition_sha256: str,
        time_evidence_sha256: str,
        transition_ids: Any,
        transition_sha256: Any,
        previous_transition_sha256: Any,
        observations: Any,
        actions: Any,
        rewards: Any,
        next_observations: Any,
        terminated: Any,
        truncated: Any,
        n_steps: Any,
        reward_components: Any,
    ) -> EpisodeConsideration:
        """Import one historical lap with a separately pinned event-chain attestation."""

        return self._consider_episode(
            episode_id=episode_id,
            episode_time_ms=episode_time_ms,
            terminal_transition_id=terminal_transition_id,
            time_attestation_kind=LEGACY_EVENT_TIME_ATTESTATION,
            terminal_transition_sha256=terminal_transition_sha256,
            time_evidence_sha256=time_evidence_sha256,
            terminal_transition=None,
            transition_ids=transition_ids,
            transition_sha256=transition_sha256,
            previous_transition_sha256=previous_transition_sha256,
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            terminated=terminated,
            truncated=truncated,
            n_steps=n_steps,
            reward_components=reward_components,
        )

    def _consider_episode(
        self,
        *,
        episode_id: str,
        episode_time_ms: int,
        terminal_transition_id: int,
        time_attestation_kind: EpisodeTimeAttestationKind,
        terminal_transition_sha256: str,
        time_evidence_sha256: str | None,
        terminal_transition: TransitionRecord | None,
        transition_ids: Any,
        transition_sha256: Any,
        previous_transition_sha256: Any,
        observations: Any,
        actions: Any,
        rewards: Any,
        next_observations: Any,
        terminated: Any,
        truncated: Any,
        n_steps: Any,
        reward_components: Any,
    ) -> EpisodeConsideration:
        """Observe one attested success and apply only the configured retention rule."""

        normalized_id = _episode_identifier(episode_id)
        normalized_time = _integer(episode_time_ms, "episode_time_ms", minimum=1)
        terminal_id = _integer(terminal_transition_id, "terminal_transition_id", minimum=1)
        attestation_kind, terminal_sha, evidence_sha = _time_attestation(
            kind=time_attestation_kind,
            terminal_transition_sha256=terminal_transition_sha256,
            evidence_sha256=time_evidence_sha256,
        )
        if terminal_id <= self.last_terminal_transition_id:
            raise EliteReplayError(
                "successful episode terminal transition IDs must increase strictly"
            )
        if normalized_id in self.episode_sample_counts or any(
            episode.metadata.episode_id == normalized_id for episode in self._episodes
        ):
            raise EliteReplayError("duplicate successful episode insertion is forbidden")
        if any(
            entry["time_attestation"]["terminal_transition_sha256"] == terminal_sha
            for entry in self.consideration_history
        ):
            raise EliteReplayError("duplicate terminal transition attestation is forbidden")
        raw_arrays = self._validated_raw_arrays(
            observations=observations,
            actions=actions,
            rewards=rewards,
            next_observations=next_observations,
            terminated=terminated,
            truncated=truncated,
            n_steps=n_steps,
            reward_components=reward_components,
        )
        length = int(raw_arrays["rewards"].shape[0])
        ids, hashes, previous_hashes = self._validated_transition_chain(
            length=length,
            terminal_transition_id=terminal_id,
            terminal_transition_sha256=terminal_sha,
            transition_ids=transition_ids,
            transition_sha256=transition_sha256,
            previous_transition_sha256=previous_transition_sha256,
        )
        if terminal_transition is not None:
            terminal_components = np.asarray(
                [terminal_transition.reward_components[name] for name in self.component_names],
                dtype=np.float32,
            )
            if (
                not np.array_equal(
                    raw_arrays["observations"][-1],
                    np.asarray(terminal_transition.observation, dtype=self.storage_dtype),
                )
                or not np.array_equal(
                    raw_arrays["actions"][-1],
                    np.asarray(terminal_transition.replay_action, dtype=np.float32),
                )
                or not math.isclose(
                    float(raw_arrays["rewards"][-1]),
                    terminal_transition.reward,
                    rel_tol=0.0,
                    abs_tol=1.0e-5,
                )
                or not np.array_equal(
                    raw_arrays["next_observations"][-1],
                    np.asarray(
                        terminal_transition.next_observation,
                        dtype=self.storage_dtype,
                    ),
                )
                or bool(raw_arrays["terminated"][-1]) != terminal_transition.terminated
                or bool(raw_arrays["truncated"][-1]) != terminal_transition.truncated
                or not np.allclose(
                    raw_arrays["reward_components"][-1],
                    terminal_components,
                    rtol=0.0,
                    atol=1.0e-5,
                )
            ):
                raise EliteReplayError(
                    "protected episode terminal row contradicts transition-v2 attestation"
                )
        arrays = self._derive_arrays(raw_arrays)
        raw_content_sha256 = _raw_episode_digest(
            episode_id=normalized_id,
            episode_time_ms=normalized_time,
            terminal_transition_id=terminal_id,
            time_attestation_kind=attestation_kind,
            terminal_transition_sha256=terminal_sha,
            time_evidence_sha256=evidence_sha,
            transition_ids=ids,
            transition_sha256=hashes,
            previous_transition_sha256=previous_hashes,
            arrays=raw_arrays,
            action_contract=self.action_contract,
        )
        derived_content_sha256 = _derived_episode_digest(
            raw_episode_content_sha256=raw_content_sha256,
            return_semantics=self.return_semantics,
            arrays=arrays,
            action_contract=self.action_contract,
        )
        metadata = EliteEpisodeMetadata(
            episode_id=normalized_id,
            episode_time_ms=normalized_time,
            terminal_transition_id=terminal_id,
            length=length,
            time_attestation_kind=attestation_kind,
            terminal_transition_sha256=terminal_sha,
            time_evidence_sha256=evidence_sha,
            raw_episode_content_sha256=raw_content_sha256,
            derived_replay_content_sha256=derived_content_sha256,
        )
        self.successful_episodes_observed += 1
        self.successful_transitions_observed += length
        self.last_terminal_transition_id = terminal_id
        self.episode_sample_counts[normalized_id] = 0

        all_candidates = [
            *self._episodes,
            _RetainedEpisode(
                metadata,
                raw_arrays,
                ids,
                hashes,
                previous_hashes,
                arrays,
            ),
        ]
        selected_metadata = self._retained_metadata_after_candidate(
            [episode.metadata for episode in all_candidates]
        )
        candidate_by_id = {episode.metadata.episode_id: episode for episode in all_candidates}
        candidates = [candidate_by_id[item.episode_id] for item in selected_metadata]
        retained_ids = {episode.metadata.episode_id for episode in candidates}
        retained = normalized_id in retained_ids
        displaced = tuple(
            episode.metadata.episode_id
            for episode in self._episodes
            if episode.metadata.episode_id not in retained_ids
        )
        if [item.metadata for item in candidates] != [item.metadata for item in self._episodes]:
            self._episodes = candidates
            self._rebuild_replay()
        else:
            # Match ReplayBuffer's lifetime insertion counter even when this successful
            # episode is slower than every retained elite. Arrays and sampler RNG stay exact.
            self.replay.total_inserted = self.successful_transitions_observed
        rank = None
        if retained:
            ranking = sorted(
                (episode.metadata for episode in self._episodes),
                key=lambda item: item.rank_key,
            )
            rank = next(
                index
                for index, item in enumerate(ranking, start=1)
                if item.episode_id == normalized_id
            )
        result = EpisodeConsideration(
            episode_id=normalized_id,
            authenticated_finish_time_ms=normalized_time,
            terminal_transition_id=terminal_id,
            entered_protected_replay=retained,
            displaced_episode_ids=displaced,
            elite_rank=rank,
        )
        self.last_consideration = result
        self.consideration_history.append(
            self._consideration_audit(result=result, metadata=metadata)
        )
        return result

    def _consideration_audit(
        self,
        *,
        result: EpisodeConsideration,
        metadata: EliteEpisodeMetadata,
    ) -> dict[str, Any]:
        retained = self.retained_metadata
        total_samples = self.sampling_total_training_samples
        protected_batches = self.protected_samples_drawn // self.samples_per_batch
        return {
            "schema_version": 2,
            "consideration": result.to_state_dict(),
            "time_attestation": metadata.to_state_dict()["time_attestation"],
            "candidate_length": metadata.length,
            "candidate_raw_episode_content_sha256": (metadata.raw_episode_content_sha256),
            "candidate_derived_replay_content_sha256": (metadata.derived_replay_content_sha256),
            "retained_episode_ids": [item.episode_id for item in retained],
            "retained_lap_times_ms": [item.episode_time_ms for item in retained],
            "retained_terminal_transition_ids": [item.terminal_transition_id for item in retained],
            "rows_per_retained_episode": [item.length for item in retained],
            "total_protected_rows": self.size,
            "protected_samples_drawn": self.protected_samples_drawn,
            "sampling_update_batches": self.sampling_update_batches,
            "protected_sampling_batches": protected_batches,
            "main_only_sampling_batches": (self.sampling_update_batches - protected_batches),
            "training_batch_size": self._sampling_batch_size,
            "training_samples_observed": total_samples,
            "protected_sampling_fraction_observed": (
                0.0 if total_samples == 0 else self.protected_samples_drawn / total_samples
            ),
            "protected_samples_by_episode": dict(sorted(self.episode_sample_counts.items())),
        }

    def _rebuild_replay(self) -> None:
        prior = self.replay.state_dict(include_data=False)
        if self._episodes:
            data = {
                name: np.concatenate([episode.arrays[name] for episode in self._episodes], axis=0)
                for name in _ARRAY_NAMES
            }
        else:
            data = {
                "observations": np.empty((0, self.observation_dim), dtype=self.storage_dtype),
                "next_observations": np.empty((0, self.observation_dim), dtype=self.storage_dtype),
                "actions": np.empty((0, self.action_dim), dtype=np.float32),
                "rewards": np.empty(0, dtype=np.float32),
                "terminated": np.empty(0, dtype=np.bool_),
                "truncated": np.empty(0, dtype=np.bool_),
                "n_steps": np.empty(0, dtype=np.uint8),
                "reward_components": np.empty((0, len(self.component_names)), dtype=np.float32),
            }
        size = sum(episode.metadata.length for episode in self._episodes)
        state = {
            "schema_version": 2,
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "storage_dtype": self.storage_dtype.name,
            "component_names": self.component_names,
            "position": 0 if size == self.capacity else size,
            "size": size,
            "total_inserted": self.successful_transitions_observed,
            "rng_state": copy.deepcopy(prior["rng_state"]),
            "data": data,
        }
        rebuilt = ReplayBuffer(
            self.capacity,
            self.observation_dim,
            action_dim=self.action_dim,
            storage_dtype=self.storage_dtype.name,
            seed=self.seed,
            component_names=self.component_names,
        )
        rebuilt.load_state_dict(state)
        self.replay = rebuilt

    def diagnostics(self) -> dict[str, Any]:
        retained = self.retained_metadata
        total_samples = self.sampling_total_training_samples
        protected_batches = self.protected_samples_drawn // self.samples_per_batch
        return {
            "retention_policy": self.retention_policy,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "archive_schema_version": self.schema_version,
            **(
                {"action_contract": self.action_contract}
                if self.action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
                else {}
            ),
            "return_semantics": self.return_semantics,
            "successful_episodes_observed": self.successful_episodes_observed,
            "successful_transitions_observed": self.successful_transitions_observed,
            "last_success": (
                None if self.last_consideration is None else self.last_consideration.to_state_dict()
            ),
            "elite_episode_ids": [item.episode_id for item in retained],
            "elite_lap_times_ms": [item.episode_time_ms for item in retained],
            "rows_per_retained_episode": [item.length for item in retained],
            "retained_raw_episode_content_sha256": [
                item.raw_episode_content_sha256 for item in retained
            ],
            "retained_derived_replay_content_sha256": [
                item.derived_replay_content_sha256 for item in retained
            ],
            "total_protected_rows": self.size,
            "protected_samples_drawn": self.protected_samples_drawn,
            "protected_sampling_batches": protected_batches,
            "main_only_sampling_batches": self.sampling_update_batches - protected_batches,
            "training_batch_size": self._sampling_batch_size,
            "training_samples_observed": total_samples,
            "protected_sampling_fraction_observed": (
                0.0 if total_samples == 0 else self.protected_samples_drawn / total_samples
            ),
            "protected_samples_by_episode": {
                item.episode_id: self.episode_sample_counts[item.episode_id] for item in retained
            },
            "protected_samples_by_all_observed_episode": dict(
                sorted(self.episode_sample_counts.items())
            ),
            "successful_episode_considerations": copy.deepcopy(self.consideration_history),
        }

    def state_dict(self, *, include_data: bool = True) -> dict[str, Any]:
        if not include_data:
            raise EliteReplayError("episode archive state is always an exact full snapshot")
        retained = [episode.metadata.to_state_dict() for episode in self._episodes]
        raw_episodes = {
            "schema_version": 1,
            "episodes": [
                {
                    "episode_id": episode.metadata.episode_id,
                    "transition_chain": {
                        "transition_ids": episode.transition_ids.copy(),
                        "transition_sha256": list(episode.transition_sha256),
                        "previous_transition_sha256": list(episode.previous_transition_sha256),
                    },
                    "arrays": {name: episode.raw_arrays[name].copy() for name in _RAW_ARRAY_NAMES},
                }
                for episode in self._episodes
            ],
        }
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            **(
                {"action_contract": self.action_contract}
                if self.action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
                else {}
            ),
            "kind": self.KIND,
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "storage_dtype": self.storage_dtype.name,
            "component_names": self.component_names,
            "return_semantics": self.return_semantics,
            "samples_per_batch": self.samples_per_batch,
            "top_k_episodes": self.top_k_episodes,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "observed": {
                "successful_episodes": self.successful_episodes_observed,
                "successful_transitions": self.successful_transitions_observed,
                "last_terminal_transition_id": self.last_terminal_transition_id,
                "last_consideration": (
                    None
                    if self.last_consideration is None
                    else self.last_consideration.to_state_dict()
                ),
                "consideration_history": copy.deepcopy(self.consideration_history),
            },
            "retained": {
                "episode_count": len(retained),
                "transition_count": self.replay.size,
                "episodes": retained,
            },
            "raw_episodes": raw_episodes,
            "sampling": {
                "update_batches": self.sampling_update_batches,
                "total_training_samples": self.sampling_total_training_samples,
                "protected_samples": self.protected_samples_drawn,
                "by_episode": dict(sorted(self.episode_sample_counts.items())),
            },
            "sampler_rng_state": copy.deepcopy(self._sampler_rng.bit_generator.state),
            "replay": self.replay.state_dict(include_data=True),
        }
        payload["integrity_sha256"] = elite_state_digest(payload)
        return payload

    @staticmethod
    def _consideration_from_state(value: Any) -> EpisodeConsideration | None:
        if value is None:
            return None
        expected = {
            "episode_id",
            "authenticated_finish_time_ms",
            "terminal_transition_id",
            "entered_protected_replay",
            "displaced_episode_id",
            "displaced_episode_ids",
            "elite_rank",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise EliteReplayError("last episode consideration is invalid")
        displaced = value["displaced_episode_ids"]
        if not isinstance(displaced, list):
            raise EliteReplayError("displaced episode IDs must be a list")
        displaced_ids = tuple(_episode_identifier(item) for item in displaced)
        if value["displaced_episode_id"] != (displaced_ids[0] if len(displaced_ids) == 1 else None):
            raise EliteReplayError("singular displaced episode ID is inconsistent")
        entered = value["entered_protected_replay"]
        if not isinstance(entered, bool):
            raise EliteReplayError("entered_protected_replay must be boolean")
        raw_rank = value["elite_rank"]
        rank = None if raw_rank is None else _integer(raw_rank, "elite rank", minimum=1)
        return EpisodeConsideration(
            episode_id=_episode_identifier(value["episode_id"]),
            authenticated_finish_time_ms=_integer(
                value["authenticated_finish_time_ms"],
                "authenticated finish time",
                minimum=1,
            ),
            terminal_transition_id=_integer(
                value["terminal_transition_id"],
                "last consideration terminal transition",
                minimum=1,
            ),
            entered_protected_replay=entered,
            displaced_episode_ids=displaced_ids,
            elite_rank=rank,
        )

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        expected_fields = (
            _STATE_FIELDS | {"action_contract"}
            if self.action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
            else _STATE_FIELDS
        )
        if set(state) != expected_fields:
            raise EliteReplayError("elite replay state fields do not match schema")
        raw_schema = state.get("schema_version")
        if (
            isinstance(raw_schema, bool)
            or not isinstance(raw_schema, int)
            or raw_schema != self.schema_version
            or state.get("kind") != self.KIND
        ):
            raise EliteReplayError("elite replay schema/kind mismatch")
        if (
            self.action_contract == INDEPENDENT_PEDALS_ACTION_CONTRACT
            and state.get("action_contract") != self.action_contract
        ):
            raise EliteReplayError("elite replay action contract drifted")
        expected = {
            "capacity": self.capacity,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "storage_dtype": self.storage_dtype.name,
            "component_names": self.component_names,
            "samples_per_batch": self.samples_per_batch,
            "top_k_episodes": self.top_k_episodes,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
        }
        exact_integer_fields = {
            "capacity",
            "observation_dim",
            "action_dim",
            "samples_per_batch",
            "top_k_episodes",
        }
        for name, value in expected.items():
            observed = state.get(name)
            if name == "component_names" and isinstance(observed, list):
                observed = tuple(observed)
            if name in exact_integer_fields:
                observed = _integer(observed, f"elite replay {name}", minimum=1)
            if observed != value:
                raise EliteReplayError(f"elite replay {name} drifted")
        raw_return_semantics = state.get("return_semantics")
        if (
            not isinstance(raw_return_semantics, Mapping)
            or dict(raw_return_semantics) != self.return_semantics
        ):
            raise EliteReplayError("elite replay return semantics drifted")
        integrity = _sha256(state.get("integrity_sha256"), "elite replay integrity")
        without_integrity = {
            key: value for key, value in state.items() if key != "integrity_sha256"
        }
        if elite_state_digest(without_integrity) != integrity:
            raise EliteReplayError("elite replay integrity SHA-256 mismatch")

        observed = state.get("observed")
        retained = state.get("retained")
        sampling = state.get("sampling")
        replay_state = state.get("replay")
        if not isinstance(observed, Mapping) or set(observed) != {
            "successful_episodes",
            "successful_transitions",
            "last_terminal_transition_id",
            "last_consideration",
            "consideration_history",
        }:
            raise EliteReplayError("elite replay observed metadata is invalid")
        if not isinstance(retained, Mapping) or set(retained) != {
            "episode_count",
            "transition_count",
            "episodes",
        }:
            raise EliteReplayError("elite replay retained metadata is invalid")
        if not isinstance(sampling, Mapping) or set(sampling) != {
            "update_batches",
            "total_training_samples",
            "protected_samples",
            "by_episode",
        }:
            raise EliteReplayError("elite replay sampling metadata is invalid")
        if not isinstance(replay_state, dict):
            raise EliteReplayError("elite replay buffer state is invalid")
        observed_episodes = _integer(observed["successful_episodes"], "successful_episodes")
        observed_transitions = _integer(
            observed["successful_transitions"], "successful_transitions"
        )
        last_terminal = _integer(
            observed["last_terminal_transition_id"], "last_terminal_transition_id"
        )
        raw_metadata_entries = retained["episodes"]
        if not isinstance(raw_metadata_entries, list):
            raise EliteReplayError("elite retained episode metadata must be a list")
        retained_episode_count = _integer(retained["episode_count"], "retained episode count")
        if retained_episode_count != len(raw_metadata_entries):
            raise EliteReplayError("elite retained episode count is inconsistent")
        if len(raw_metadata_entries) > observed_episodes:
            raise EliteReplayError("elite retained episode count exceeds its bounds")
        if (
            self.retention_policy == ELITE_TOP_K_SUCCESS_POLICY
            and len(raw_metadata_entries) > self.top_k_episodes
        ):
            raise EliteReplayError("elite retained episode count exceeds top-K")

        rebuilt = ReplayBuffer(
            self.capacity,
            self.observation_dim,
            action_dim=self.action_dim,
            storage_dtype=self.storage_dtype.name,
            seed=self.seed,
            component_names=self.component_names,
        )
        try:
            rebuilt.load_state_dict(copy.deepcopy(replay_state))
        except ValueError as exc:
            raise EliteReplayError(f"elite replay buffer is invalid: {exc}") from exc
        if rebuilt.total_inserted != observed_transitions:
            raise EliteReplayError("elite replay observed transition count is inconsistent")
        if _integer(retained["transition_count"], "retained transition count") != rebuilt.size:
            raise EliteReplayError("elite replay retained transition count is inconsistent")

        raw_episode_state = state.get("raw_episodes")
        if (
            not isinstance(raw_episode_state, Mapping)
            or set(raw_episode_state) != {"schema_version", "episodes"}
            or raw_episode_state.get("schema_version") != 1
            or not isinstance(raw_episode_state.get("episodes"), list)
        ):
            raise EliteReplayError("raw authenticated episode state is invalid")
        raw_episode_entries = raw_episode_state["episodes"]
        if len(raw_episode_entries) != len(raw_metadata_entries):
            raise EliteReplayError("raw authenticated episode count is inconsistent")
        data = replay_state["data"]
        episodes: list[_RetainedEpisode] = []
        offset = 0
        seen_ids: set[str] = set()
        for raw, raw_episode in zip(raw_metadata_entries, raw_episode_entries, strict=True):
            if not isinstance(raw, Mapping) or set(raw) != {
                "episode_id",
                "episode_time_ms",
                "terminal_transition_id",
                "length",
                "time_attestation",
                "raw_episode_content_sha256",
                "derived_replay_content_sha256",
            }:
                raise EliteReplayError("elite retained episode metadata is invalid")
            episode_id = _episode_identifier(raw["episode_id"])
            if episode_id in seen_ids:
                raise EliteReplayError("retained episode IDs are not unique")
            seen_ids.add(episode_id)
            episode_time = _integer(raw["episode_time_ms"], "episode_time_ms", minimum=1)
            terminal_id = _integer(
                raw["terminal_transition_id"], "terminal_transition_id", minimum=1
            )
            length = _integer(raw["length"], "elite episode length", minimum=1)
            raw_attestation = raw["time_attestation"]
            if not isinstance(raw_attestation, Mapping) or set(raw_attestation) != {
                "schema_version",
                "kind",
                "terminal_transition_sha256",
                "evidence_sha256",
            }:
                raise EliteReplayError("episode finish-time attestation is invalid")
            if (
                isinstance(raw_attestation["schema_version"], bool)
                or not isinstance(raw_attestation["schema_version"], int)
                or raw_attestation["schema_version"] != 1
            ):
                raise EliteReplayError("episode finish-time attestation schema is invalid")
            attestation_kind, terminal_sha, evidence_sha = _time_attestation(
                kind=raw_attestation["kind"],
                terminal_transition_sha256=raw_attestation["terminal_transition_sha256"],
                evidence_sha256=raw_attestation["evidence_sha256"],
            )
            raw_digest = _sha256(raw["raw_episode_content_sha256"], "raw elite episode content")
            derived_digest = _sha256(
                raw["derived_replay_content_sha256"],
                "derived elite replay content",
            )
            if not isinstance(raw_episode, Mapping) or set(raw_episode) != {
                "episode_id",
                "transition_chain",
                "arrays",
            }:
                raise EliteReplayError("raw authenticated episode payload is invalid")
            if _episode_identifier(raw_episode["episode_id"]) != episode_id:
                raise EliteReplayError("raw authenticated episode ID drifted")
            raw_chain = raw_episode["transition_chain"]
            raw_data = raw_episode["arrays"]
            if (
                not isinstance(raw_chain, Mapping)
                or set(raw_chain)
                != {
                    "transition_ids",
                    "transition_sha256",
                    "previous_transition_sha256",
                }
                or not isinstance(raw_data, Mapping)
                or set(raw_data) != set(_RAW_ARRAY_NAMES)
            ):
                raise EliteReplayError("raw authenticated episode payload is invalid")
            raw_arrays = self._validated_raw_arrays(
                observations=raw_data["observations"],
                actions=raw_data["actions"],
                rewards=raw_data["rewards"],
                next_observations=raw_data["next_observations"],
                terminated=raw_data["terminated"],
                truncated=raw_data["truncated"],
                n_steps=raw_data["n_steps"],
                reward_components=raw_data["reward_components"],
            )
            if int(raw_arrays["rewards"].shape[0]) != length:
                raise EliteReplayError("raw authenticated episode length drifted")
            ids, hashes, previous_hashes = self._validated_transition_chain(
                length=length,
                terminal_transition_id=terminal_id,
                terminal_transition_sha256=terminal_sha,
                transition_ids=raw_chain["transition_ids"],
                transition_sha256=raw_chain["transition_sha256"],
                previous_transition_sha256=raw_chain["previous_transition_sha256"],
            )
            expected_raw_digest = _raw_episode_digest(
                episode_id=episode_id,
                episode_time_ms=episode_time,
                terminal_transition_id=terminal_id,
                time_attestation_kind=attestation_kind,
                terminal_transition_sha256=terminal_sha,
                time_evidence_sha256=evidence_sha,
                transition_ids=ids,
                transition_sha256=hashes,
                previous_transition_sha256=previous_hashes,
                arrays=raw_arrays,
                action_contract=self.action_contract,
            )
            if expected_raw_digest != raw_digest:
                raise EliteReplayError("raw authenticated episode content SHA-256 mismatch")
            expected_arrays = self._derive_arrays(raw_arrays)
            stop = offset + length
            if stop > rebuilt.size:
                raise EliteReplayError("elite episode slices exceed replay size")
            arrays = {
                name: np.ascontiguousarray(np.asarray(data[name])[offset:stop]).copy()
                for name in _ARRAY_NAMES
            }
            for name in _ARRAY_NAMES:
                if (
                    arrays[name].dtype != expected_arrays[name].dtype
                    or arrays[name].shape != expected_arrays[name].shape
                    or not np.array_equal(arrays[name], expected_arrays[name])
                ):
                    raise EliteReplayError(
                        f"derived protected replay {name} contradicts raw episode"
                    )
            expected_derived_digest = _derived_episode_digest(
                raw_episode_content_sha256=raw_digest,
                return_semantics=self.return_semantics,
                arrays=arrays,
                action_contract=self.action_contract,
            )
            if expected_derived_digest != derived_digest:
                raise EliteReplayError("derived elite replay content SHA-256 mismatch")
            metadata = EliteEpisodeMetadata(
                episode_id,
                episode_time,
                terminal_id,
                length,
                attestation_kind,
                terminal_sha,
                evidence_sha,
                raw_digest,
                derived_digest,
            )
            episodes.append(
                _RetainedEpisode(
                    metadata,
                    raw_arrays,
                    ids,
                    hashes,
                    previous_hashes,
                    arrays,
                )
            )
            offset = stop
        if offset != rebuilt.size:
            raise EliteReplayError("elite episode slices do not cover replay size")
        terminal_ids = [episode.metadata.terminal_transition_id for episode in episodes]
        if terminal_ids != sorted(terminal_ids) or len(terminal_ids) != len(set(terminal_ids)):
            raise EliteReplayError("retained episodes are not in chronological order")
        terminal_shas = [episode.metadata.terminal_transition_sha256 for episode in episodes]
        if len(terminal_shas) != len(set(terminal_shas)):
            raise EliteReplayError("retained terminal transition attestations are not unique")
        if episodes and last_terminal < max(
            episode.metadata.terminal_transition_id for episode in episodes
        ):
            raise EliteReplayError("elite last terminal transition precedes retained state")

        raw_counts = sampling["by_episode"]
        if not isinstance(raw_counts, Mapping):
            raise EliteReplayError("episode sample counts must be a mapping")
        sample_counts: dict[str, int] = {}
        for raw_id, raw_count in raw_counts.items():
            episode_id = _episode_identifier(raw_id)
            sample_counts[episode_id] = _integer(raw_count, "episode sample count")
        if len(sample_counts) != observed_episodes or not seen_ids.issubset(sample_counts):
            raise EliteReplayError(
                "episode sample counters must cover every observed successful episode"
            )
        sampled = _integer(sampling["protected_samples"], "protected samples")
        if sum(sample_counts.values()) != sampled:
            raise EliteReplayError("episode sample counts do not match protected total")
        batches = _integer(sampling["update_batches"], "sampling update batches")
        total_training = _integer(sampling["total_training_samples"], "total training samples")
        if batches == 0:
            if total_training != 0 or sampled != 0:
                raise EliteReplayError("protected sampling totals are inconsistent")
            sampling_batch_size: int | None = None
        else:
            if total_training == 0 or total_training % batches != 0:
                raise EliteReplayError("protected sampling totals are inconsistent")
            sampling_batch_size = total_training // batches
            if sampling_batch_size <= self.samples_per_batch:
                raise EliteReplayError("protected sampling batch size is inconsistent")
            if sampled % self.samples_per_batch != 0:
                raise EliteReplayError("protected sample total is not whole batches")
            protected_batches = sampled // self.samples_per_batch
            if protected_batches > batches:
                raise EliteReplayError("protected sample batches exceed update batches")
        if sampled > total_training:
            raise EliteReplayError("protected sampling totals are inconsistent")
        sampler_state = state["sampler_rng_state"]
        if not isinstance(sampler_state, dict):
            raise EliteReplayError("episode sampler RNG state is invalid")
        try:
            probe_rng = np.random.default_rng()
            probe_rng.bit_generator.state = copy.deepcopy(sampler_state)
        except (TypeError, ValueError) as exc:
            raise EliteReplayError("episode sampler RNG state is invalid") from exc

        raw_history = observed["consideration_history"]
        if not isinstance(raw_history, list) or len(raw_history) != observed_episodes:
            raise EliteReplayError("successful-episode consideration history is incomplete")
        history: list[dict[str, Any]] = []
        history_ids: set[str] = set()
        history_terminal_shas: set[str] = set()
        prior_terminal_id = 0
        prior_retained_ids: tuple[str, ...] = ()
        prior_sample_counts: dict[str, int] = {}
        prior_audit_training_samples = 0
        prior_audit_update_batches = 0
        established_audit_batch_size: int | None = None
        policy_retained_metadata: list[EliteEpisodeMetadata] = []
        history_candidate_metadata: dict[str, EliteEpisodeMetadata] = {}
        history_transition_count = 0
        history_attestations: dict[str, tuple[EpisodeTimeAttestationKind, str, str | None]] = {}
        expected_history_fields = {
            "schema_version",
            "consideration",
            "time_attestation",
            "candidate_length",
            "candidate_raw_episode_content_sha256",
            "candidate_derived_replay_content_sha256",
            "retained_episode_ids",
            "retained_lap_times_ms",
            "retained_terminal_transition_ids",
            "rows_per_retained_episode",
            "total_protected_rows",
            "protected_samples_drawn",
            "sampling_update_batches",
            "protected_sampling_batches",
            "main_only_sampling_batches",
            "training_batch_size",
            "training_samples_observed",
            "protected_sampling_fraction_observed",
            "protected_samples_by_episode",
        }
        for raw_entry in raw_history:
            if not isinstance(raw_entry, Mapping) or set(raw_entry) != expected_history_fields:
                raise EliteReplayError("successful-episode audit entry is invalid")
            raw_history_schema = raw_entry["schema_version"]
            if (
                isinstance(raw_history_schema, bool)
                or not isinstance(raw_history_schema, int)
                or raw_history_schema != 2
            ):
                raise EliteReplayError("successful-episode audit schema is invalid")
            consideration = self._consideration_from_state(raw_entry["consideration"])
            if consideration is None:
                raise EliteReplayError("successful-episode audit consideration is missing")
            if (
                consideration.episode_id in history_ids
                or consideration.terminal_transition_id <= prior_terminal_id
            ):
                raise EliteReplayError("successful-episode audit order is invalid")
            history_ids.add(consideration.episode_id)
            prior_terminal_id = consideration.terminal_transition_id

            raw_attestation = raw_entry["time_attestation"]
            if not isinstance(raw_attestation, Mapping) or set(raw_attestation) != {
                "schema_version",
                "kind",
                "terminal_transition_sha256",
                "evidence_sha256",
            }:
                raise EliteReplayError("successful-episode audit attestation is invalid")
            raw_attestation_schema = raw_attestation["schema_version"]
            if (
                isinstance(raw_attestation_schema, bool)
                or not isinstance(raw_attestation_schema, int)
                or raw_attestation_schema != 1
            ):
                raise EliteReplayError("successful-episode audit attestation is invalid")
            history_attestation = _time_attestation(
                kind=raw_attestation["kind"],
                terminal_transition_sha256=raw_attestation["terminal_transition_sha256"],
                evidence_sha256=raw_attestation["evidence_sha256"],
            )
            if history_attestation[1] in history_terminal_shas:
                raise EliteReplayError("successful-episode audit terminal SHA is duplicated")
            history_terminal_shas.add(history_attestation[1])
            history_attestations[consideration.episode_id] = history_attestation
            candidate_length = _integer(
                raw_entry["candidate_length"], "successful episode candidate length", minimum=1
            )
            if candidate_length > self.capacity:
                raise EliteReplayError("successful episode candidate exceeds protected capacity")
            candidate_raw_content_sha256 = _sha256(
                raw_entry["candidate_raw_episode_content_sha256"],
                "successful episode candidate raw content",
            )
            candidate_derived_content_sha256 = _sha256(
                raw_entry["candidate_derived_replay_content_sha256"],
                "successful episode candidate derived content",
            )
            candidate_metadata = EliteEpisodeMetadata(
                episode_id=consideration.episode_id,
                episode_time_ms=consideration.authenticated_finish_time_ms,
                terminal_transition_id=consideration.terminal_transition_id,
                length=candidate_length,
                time_attestation_kind=history_attestation[0],
                terminal_transition_sha256=history_attestation[1],
                time_evidence_sha256=history_attestation[2],
                raw_episode_content_sha256=candidate_raw_content_sha256,
                derived_replay_content_sha256=candidate_derived_content_sha256,
            )
            history_candidate_metadata[consideration.episode_id] = candidate_metadata
            history_transition_count += candidate_length

            raw_retained_ids = raw_entry["retained_episode_ids"]
            raw_times = raw_entry["retained_lap_times_ms"]
            raw_terminal_ids = raw_entry["retained_terminal_transition_ids"]
            raw_rows = raw_entry["rows_per_retained_episode"]
            if not all(
                isinstance(value, list)
                for value in (
                    raw_retained_ids,
                    raw_times,
                    raw_terminal_ids,
                    raw_rows,
                )
            ):
                raise EliteReplayError("successful-episode retained audit is invalid")
            retained_ids = tuple(_episode_identifier(value) for value in raw_retained_ids)
            retained_times = tuple(
                _integer(value, "audit retained lap time", minimum=1) for value in raw_times
            )
            retained_terminal_ids = tuple(
                _integer(value, "audit retained terminal ID", minimum=1)
                for value in raw_terminal_ids
            )
            retained_rows = tuple(
                _integer(value, "audit retained episode rows", minimum=1) for value in raw_rows
            )
            if (
                not (
                    len(retained_ids)
                    == len(retained_times)
                    == len(retained_terminal_ids)
                    == len(retained_rows)
                )
                or len(retained_ids) != len(set(retained_ids))
                or retained_terminal_ids != tuple(sorted(retained_terminal_ids))
                or not set(retained_ids).issubset(history_ids)
            ):
                raise EliteReplayError("successful-episode retained audit is inconsistent")
            policy_retained_metadata = self._retained_metadata_after_candidate(
                [*policy_retained_metadata, candidate_metadata]
            )
            if (
                retained_ids != tuple(item.episode_id for item in policy_retained_metadata)
                or retained_times
                != tuple(item.episode_time_ms for item in policy_retained_metadata)
                or retained_terminal_ids
                != tuple(item.terminal_transition_id for item in policy_retained_metadata)
                or retained_rows != tuple(item.length for item in policy_retained_metadata)
            ):
                raise EliteReplayError(
                    "successful-episode audit contradicts configured retention policy"
                )
            entered = consideration.episode_id in retained_ids
            if consideration.entered_protected_replay != entered:
                raise EliteReplayError("successful-episode admission audit is inconsistent")
            expected_displaced = tuple(
                episode_id for episode_id in prior_retained_ids if episode_id not in retained_ids
            )
            if consideration.displaced_episode_ids != expected_displaced:
                raise EliteReplayError("successful-episode displacement audit is inconsistent")
            if entered:
                current_index = retained_ids.index(consideration.episode_id)
                if (
                    retained_times[current_index] != consideration.authenticated_finish_time_ms
                    or retained_terminal_ids[current_index] != consideration.terminal_transition_id
                ):
                    raise EliteReplayError("successful-episode retained audit is inconsistent")
                ranked = sorted(
                    range(len(retained_ids)),
                    key=lambda index: (
                        retained_times[index],
                        retained_terminal_ids[index],
                        retained_ids[index],
                    ),
                )
                expected_rank = ranked.index(current_index) + 1
                if consideration.elite_rank != expected_rank:
                    raise EliteReplayError("successful-episode rank audit is inconsistent")
            elif consideration.elite_rank is not None:
                raise EliteReplayError("rejected successful-episode rank is inconsistent")

            audit_total_rows = _integer(raw_entry["total_protected_rows"], "audit protected rows")
            if audit_total_rows != sum(retained_rows) or audit_total_rows > self.capacity:
                raise EliteReplayError("successful-episode row audit is inconsistent")
            audit_protected = _integer(
                raw_entry["protected_samples_drawn"], "audit protected samples"
            )
            audit_training = _integer(
                raw_entry["training_samples_observed"], "audit training samples"
            )
            audit_batches = _integer(raw_entry["sampling_update_batches"], "audit update batches")
            audit_protected_batches = _integer(
                raw_entry["protected_sampling_batches"],
                "audit protected sampling batches",
            )
            audit_main_batches = _integer(
                raw_entry["main_only_sampling_batches"],
                "audit main-only sampling batches",
            )
            raw_audit_batch_size = raw_entry["training_batch_size"]
            if raw_audit_batch_size is None:
                audit_batch_size: int | None = None
            else:
                audit_batch_size = _integer(
                    raw_audit_batch_size, "audit training batch size", minimum=1
                )
            if (
                audit_training < prior_audit_training_samples
                or audit_batches < prior_audit_update_batches
            ):
                raise EliteReplayError("successful-episode batch audit regressed")
            if audit_batches != audit_protected_batches + audit_main_batches:
                raise EliteReplayError("successful-episode sampling batch audit is inconsistent")
            if audit_protected != audit_protected_batches * self.samples_per_batch:
                raise EliteReplayError(
                    "successful-episode protected sample audit is not whole batches"
                )
            if audit_batches == 0:
                if audit_training != 0 or audit_protected != 0 or audit_batch_size is not None:
                    raise EliteReplayError("successful-episode zero-batch audit is inconsistent")
            elif (
                audit_batch_size is None
                or audit_batch_size <= self.samples_per_batch
                or audit_training != audit_batches * audit_batch_size
                or audit_protected_batches > audit_batches
            ):
                raise EliteReplayError("successful-episode whole-batch audit is inconsistent")
            if audit_batch_size is not None:
                if established_audit_batch_size is None:
                    established_audit_batch_size = audit_batch_size
                elif established_audit_batch_size != audit_batch_size:
                    raise EliteReplayError("successful-episode training batch size changed")
            raw_audit_counts = raw_entry["protected_samples_by_episode"]
            if not isinstance(raw_audit_counts, Mapping):
                raise EliteReplayError("successful-episode sample audit is invalid")
            audit_counts = {
                _episode_identifier(raw_id): _integer(raw_count, "audit episode sample count")
                for raw_id, raw_count in raw_audit_counts.items()
            }
            if set(audit_counts) != history_ids or sum(audit_counts.values()) != audit_protected:
                raise EliteReplayError("successful-episode sample audit is inconsistent")
            if any(
                audit_counts.get(episode_id, 0) < count
                for episode_id, count in prior_sample_counts.items()
            ):
                raise EliteReplayError("successful-episode sample audit regressed")
            raw_fraction = raw_entry["protected_sampling_fraction_observed"]
            if isinstance(raw_fraction, bool) or not isinstance(raw_fraction, (int, float)):
                raise EliteReplayError("successful-episode sample fraction is invalid")
            expected_fraction = 0.0 if audit_training == 0 else audit_protected / audit_training
            if (
                audit_protected > audit_training
                or not math.isfinite(float(raw_fraction))
                or not math.isclose(
                    float(raw_fraction), expected_fraction, rel_tol=0.0, abs_tol=1.0e-15
                )
            ):
                raise EliteReplayError("successful-episode sample fraction is inconsistent")
            prior_retained_ids = retained_ids
            prior_sample_counts = audit_counts
            prior_audit_training_samples = audit_training
            prior_audit_update_batches = audit_batches
            history.append(copy.deepcopy(dict(raw_entry)))

        if history_transition_count != observed_transitions:
            raise EliteReplayError(
                "successful-episode audit lengths do not match observed transitions"
            )
        raw_last = observed["last_consideration"]
        last_consideration = self._consideration_from_state(raw_last)
        if observed_episodes == 0:
            if last_consideration is not None or last_terminal != 0 or sample_counts or history:
                raise EliteReplayError("empty observed archive has inconsistent diagnostics")
        elif (
            last_consideration is None
            or last_consideration.episode_id not in sample_counts
            or last_consideration.terminal_transition_id != last_terminal
            or not history
            or self._consideration_from_state(history[-1]["consideration"]) != last_consideration
        ):
            raise EliteReplayError("last successful episode diagnostics are inconsistent")
        current_retained = tuple(episode.metadata for episode in episodes)
        if prior_retained_ids != tuple(item.episode_id for item in current_retained):
            raise EliteReplayError("final successful-episode retained audit drifted")
        if history and (
            tuple(history[-1]["retained_lap_times_ms"])
            != tuple(item.episode_time_ms for item in current_retained)
            or tuple(history[-1]["retained_terminal_transition_ids"])
            != tuple(item.terminal_transition_id for item in current_retained)
            or tuple(history[-1]["rows_per_retained_episode"])
            != tuple(item.length for item in current_retained)
        ):
            raise EliteReplayError("final successful-episode retained audit drifted")
        if any(
            sample_counts[episode_id] < count for episode_id, count in prior_sample_counts.items()
        ):
            raise EliteReplayError("current sample counters precede success audit history")
        if (
            total_training < prior_audit_training_samples
            or batches < prior_audit_update_batches
            or (
                established_audit_batch_size is not None
                and sampling_batch_size != established_audit_batch_size
            )
        ):
            raise EliteReplayError("current batch counters precede success audit history")
        for item in current_retained:
            if history_candidate_metadata[item.episode_id] != item:
                raise EliteReplayError("retained episode metadata drifted from consideration audit")
            if history_attestations[item.episode_id] != (
                item.time_attestation_kind,
                item.terminal_transition_sha256,
                item.time_evidence_sha256,
            ):
                raise EliteReplayError("retained finish-time attestation audit drifted")
        if last_consideration is not None:
            retained_id_set = {episode.metadata.episode_id for episode in episodes}
            displaced_ids = last_consideration.displaced_episode_ids
            if (
                len(set(displaced_ids)) != len(displaced_ids)
                or last_consideration.episode_id in displaced_ids
            ):
                raise EliteReplayError("displaced episode diagnostics are inconsistent")
            if last_consideration.entered_protected_replay:
                if last_consideration.episode_id not in retained_id_set:
                    raise EliteReplayError("retained last success is absent from archive")
                retained_last = next(
                    episode.metadata
                    for episode in episodes
                    if episode.metadata.episode_id == last_consideration.episode_id
                )
                if (
                    retained_last.episode_time_ms != last_consideration.authenticated_finish_time_ms
                    or retained_last.terminal_transition_id
                    != last_consideration.terminal_transition_id
                ):
                    raise EliteReplayError("last success retained metadata is inconsistent")
                ranked_metadata = sorted(
                    (episode.metadata for episode in episodes),
                    key=lambda item: item.rank_key,
                )
                expected_rank = next(
                    index
                    for index, item in enumerate(ranked_metadata, start=1)
                    if item.episode_id == last_consideration.episode_id
                )
                if last_consideration.elite_rank != expected_rank:
                    raise EliteReplayError("last success elite rank is inconsistent")
            elif (
                last_consideration.episode_id in retained_id_set
                or last_consideration.elite_rank is not None
            ):
                raise EliteReplayError("rejected last success diagnostics are inconsistent")
            if any(
                episode_id in retained_id_set or episode_id not in sample_counts
                for episode_id in last_consideration.displaced_episode_ids
            ):
                raise EliteReplayError("displaced episode diagnostics are inconsistent")
        # Commit only after every metadata, array, integrity, counter, and RNG check passes.
        self.replay = rebuilt
        self._sampler_rng.bit_generator.state = copy.deepcopy(sampler_state)
        self.successful_episodes_observed = observed_episodes
        self.successful_transitions_observed = observed_transitions
        self.last_terminal_transition_id = last_terminal
        self.sampling_update_batches = batches
        self.sampling_total_training_samples = total_training
        self.protected_samples_drawn = sampled
        self._sampling_batch_size = sampling_batch_size
        self.episode_sample_counts = sample_counts
        self.last_consideration = last_consideration
        self.consideration_history = history
        self._episodes = episodes


class EliteSuccessReplayArchive(EpisodeSuccessReplayArchive):
    """Compatibility constructor for the original isolated top-K primitive."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("retention_policy", ELITE_TOP_K_SUCCESS_POLICY)
        super().__init__(*args, **kwargs)
