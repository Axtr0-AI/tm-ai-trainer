"""Bounded multi-step returns for the durable distributed replay boundary."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tmrl_speedrun.async_ipc import TransitionRecord
from tmrl_speedrun.episode_returns import discounted_window_return


class NStepAccumulatorError(ValueError):
    """Raised when ordered records cannot form an unambiguous return sequence."""


@dataclass(frozen=True, slots=True)
class NStepReplayTransition:
    """One replay row derived from one or more consecutive collector records."""

    observation: tuple[float, ...]
    action: tuple[float, ...]
    reward: float
    next_observation: tuple[float, ...]
    terminated: bool
    truncated: bool
    reward_components: dict[str, float]
    n_steps: int
    first_transition_id: int
    last_transition_id: int


@dataclass(frozen=True, slots=True)
class _SequenceKey:
    collector_session_id: str
    episode: int

    @classmethod
    def from_record(cls, record: TransitionRecord) -> _SequenceKey:
        return cls(record.collector_session_id, record.collector.episodes_started)

    def to_state_dict(self) -> dict[str, str | int]:
        return {
            "collector_session_id": self.collector_session_id,
            "episode": self.episode,
        }

    @classmethod
    def from_state_dict(cls, value: Any, context: str) -> _SequenceKey:
        if not isinstance(value, Mapping) or set(value) != {
            "collector_session_id",
            "episode",
        }:
            raise NStepAccumulatorError(f"{context} has an invalid sequence key")
        session = value["collector_session_id"]
        episode = value["episode"]
        if not isinstance(session, str) or not session:
            raise NStepAccumulatorError(f"{context} collector session is invalid")
        if isinstance(episode, bool) or not isinstance(episode, int) or episode < 1:
            raise NStepAccumulatorError(f"{context} episode is invalid")
        return cls(session, episode)


class NStepAccumulator:
    """Convert an ordered one-step stream into bounded discounted replay rows.

    A sequence is identified by both the durable collector session and the collector's
    monotonically increasing episode counter.  A change of either value closes the old
    sequence as an interruption before accepting the next record.  The collector separately
    fails closed on a live map/session identity change, so its final pending prefix is flushed
    at shutdown rather than being joined to a later map or telemetry generation.
    """

    SCHEMA_VERSION = 1
    ALLOWED_N_STEPS = frozenset({1, 3, 5, 10})

    def __init__(
        self,
        *,
        n_step: int,
        gamma: float,
        observation_dim: int,
        action_dim: int,
        component_names: tuple[str, ...],
    ) -> None:
        if isinstance(n_step, bool) or n_step not in self.ALLOWED_N_STEPS:
            raise ValueError("n_step must be one of 1, 3, 5, or 10")
        if not math.isfinite(gamma) or not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be finite and in (0, 1]")
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("accumulator dimensions must be positive")
        if not component_names or len(set(component_names)) != len(component_names):
            raise ValueError("reward component names must be non-empty and unique")
        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.component_names = tuple(component_names)
        self._pending: deque[TransitionRecord] = deque()
        self._active_key: _SequenceKey | None = None
        self._closed_key: _SequenceKey | None = None

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def active_sequence(self) -> tuple[str, int] | None:
        key = self._active_key
        return None if key is None else (key.collector_session_id, key.episode)

    def append(self, record: TransitionRecord) -> tuple[NStepReplayTransition, ...]:
        """Accept exactly one ordered source record and return every newly complete row."""

        record.verify_content_hash()
        key = _SequenceKey.from_record(record)
        emitted: list[NStepReplayTransition] = []
        if self._active_key is None:
            if key == self._closed_key:
                raise NStepAccumulatorError("record arrived after its sequence was closed")
            self._active_key = key
        elif key != self._active_key:
            emitted.extend(self._flush_interrupted())
            if key == self._closed_key:
                raise NStepAccumulatorError("record would reopen a closed sequence")
            self._active_key = key

        if self._pending and record.transition_id != self._pending[-1].transition_id + 1:
            raise NStepAccumulatorError("pending transition IDs are not consecutive")
        self._pending.append(record)

        if record.terminated or record.truncated:
            while self._pending:
                emitted.append(self._emit_oldest(force_truncated=False))
            self._closed_key = key
            self._active_key = None
        elif len(self._pending) >= self.n_step:
            emitted.append(self._emit_oldest(force_truncated=False))
        return tuple(emitted)

    def flush_interrupted(self) -> tuple[NStepReplayTransition, ...]:
        """Close an unfinished sequence and retain its tail as truncated replay rows."""

        return tuple(self._flush_interrupted())

    def _flush_interrupted(self) -> list[NStepReplayTransition]:
        key = self._active_key
        emitted: list[NStepReplayTransition] = []
        while self._pending:
            emitted.append(self._emit_oldest(force_truncated=True))
        if key is not None:
            self._closed_key = key
        self._active_key = None
        return emitted

    def _emit_oldest(self, *, force_truncated: bool) -> NStepReplayTransition:
        if not self._pending:
            raise NStepAccumulatorError("cannot emit from an empty accumulator")
        window: list[TransitionRecord] = []
        for record in self._pending:
            window.append(record)
            if record.terminated or record.truncated or len(window) == self.n_step:
                break
        last = window[-1]
        reward, components = discounted_window_return(
            [record.reward for record in window],
            [record.reward_components for record in window],
            gamma=self.gamma,
            component_names=self.component_names,
        )
        first = self._pending.popleft()
        terminated = bool(last.terminated)
        truncated = bool(last.truncated)
        if force_truncated and not terminated:
            truncated = True
        return NStepReplayTransition(
            observation=first.observation,
            action=first.replay_action,
            reward=reward,
            next_observation=last.next_observation,
            terminated=terminated,
            truncated=truncated,
            reward_components=components,
            n_steps=len(window),
            first_transition_id=first.transition_id,
            last_transition_id=last.transition_id,
        )

    def state_dict(self) -> dict[str, Any]:
        """Return exact pending state suitable for an atomic learner checkpoint."""

        return {
            "schema_version": self.SCHEMA_VERSION,
            "n_step": self.n_step,
            "gamma": self.gamma,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "component_names": self.component_names,
            "active_sequence": (
                None if self._active_key is None else self._active_key.to_state_dict()
            ),
            "closed_sequence": (
                None if self._closed_key is None else self._closed_key.to_state_dict()
            ),
            "pending": [record.to_payload() for record in self._pending],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate a complete accumulator snapshot before replacing current state."""

        expected = {
            "schema_version",
            "n_step",
            "gamma",
            "observation_dim",
            "action_dim",
            "component_names",
            "active_sequence",
            "closed_sequence",
            "pending",
        }
        if not isinstance(state, Mapping) or set(state) != expected:
            raise NStepAccumulatorError("n-step accumulator fields do not match schema")
        if state["schema_version"] != self.SCHEMA_VERSION:
            raise NStepAccumulatorError("n-step accumulator schema mismatch")
        expected_config = {
            "n_step": self.n_step,
            "gamma": self.gamma,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
        }
        for name, expected_value in expected_config.items():
            if state[name] != expected_value:
                raise NStepAccumulatorError(f"n-step accumulator {name} drifted")
        observed_components = state["component_names"]
        if isinstance(observed_components, list):
            observed_components = tuple(observed_components)
        if observed_components != self.component_names:
            raise NStepAccumulatorError("n-step reward component schema drifted")

        active_raw = state["active_sequence"]
        closed_raw = state["closed_sequence"]
        active = (
            None
            if active_raw is None
            else _SequenceKey.from_state_dict(active_raw, "active sequence")
        )
        closed = (
            None
            if closed_raw is None
            else _SequenceKey.from_state_dict(closed_raw, "closed sequence")
        )
        if active is not None and active == closed:
            raise NStepAccumulatorError("active sequence is already closed")
        raw_pending = state["pending"]
        if not isinstance(raw_pending, list):
            raise NStepAccumulatorError("n-step pending state must be a list")
        if len(raw_pending) >= self.n_step:
            raise NStepAccumulatorError("n-step pending state exceeds its bounded tail")
        restored: deque[TransitionRecord] = deque()
        for raw_record in raw_pending:
            if not isinstance(raw_record, Mapping):
                raise NStepAccumulatorError("n-step pending record is invalid")
            record = TransitionRecord.from_payload(
                raw_record,
                observation_dim=self.observation_dim,
                action_dim=self.action_dim,
                component_names=self.component_names,
            )
            if record.terminated or record.truncated:
                raise NStepAccumulatorError("terminal record cannot remain pending")
            if active is None or _SequenceKey.from_record(record) != active:
                raise NStepAccumulatorError("pending record crossed a sequence boundary")
            if restored and record.transition_id != restored[-1].transition_id + 1:
                raise NStepAccumulatorError("pending transition IDs are not consecutive")
            restored.append(record)
        if restored and active is None:
            raise NStepAccumulatorError("pending records require an active sequence")

        self._pending = restored
        self._active_key = active
        self._closed_key = closed
