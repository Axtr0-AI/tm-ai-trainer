"""Fresh stochastic own-game trajectories for the isolated episodic PPO experiment.

This is not the production replay protocol and not deterministic evaluation evidence.
The established fixed-policy episode loop is reused solely for its guarded control,
finish recovery and neutral shutdown. Sampling and recording stay in memory while
controls are active; no file I/O, checkpoint hashing or optimizer runs in a step.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.environment import EnvironmentStep, ResetResult
from tmrl_speedrun.episodic_ppo import (
    EpisodicPPOEpisode,
    EpisodicPPORow,
    sample_action,
)
from tmrl_speedrun.evaluation import (
    DeterministicEvaluationSummary,
    EvaluationAttempt,
    FrozenDeterministicSACPolicy,
)
from tmrl_speedrun.training import _unsafe_live_boundary_reason
from tmrl_speedrun.types import Action

ROLLOUT_KIND = "tmrl_fresh_stochastic_episodic_ppo_rollout_v1"
TIME_SEMANTICS = "first_current_generation_terminal_race_timer_not_official_pb_v1"
SAFE_FAILURES = frozenset({"stuck", "sustained_backward", "respawn", "episode_timeout"})


class RolloutError(ValueError):
    """Incomplete, off-policy or unsafe evidence is never eligible for an update."""


class FrozenStochasticPolicy:
    """One actor, a private sampling stream, and exactly one unacknowledged action."""

    def __init__(self, policy: FrozenDeterministicSACPolicy, *, seed: int) -> None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise RolloutError("private rollout seed must be an integer in [0, 2**63)")
        if (
            policy.pedal_modes != 4
            or policy.hybrid_mode_distribution != "joint_residual_v1"
            or policy.model_layout is not None
        ):
            raise RolloutError("rollout requires the admitted four-mode base hybrid actor")
        self.frozen = policy
        self.torch = policy.torch
        self.generator = self.torch.Generator(device="cpu").manual_seed(seed)
        self.seed = seed
        self.initial_rng_state = self.generator.get_state().clone()
        self.pending: dict[str, Any] | None = None
        self.draws = 0
        self.require_unchanged()

    def require_unchanged(self) -> str:
        return self.frozen.require_unchanged()

    def act(self, observation: Sequence[float] | NDArray[np.floating[Any]]) -> Action:
        if self.pending is not None:
            raise RolloutError("unacknowledged sampled action cannot be overwritten")
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (self.frozen.observation_dim,) or not np.isfinite(obs).all():
            raise RolloutError("invalid stochastic policy observation")
        with self.torch.inference_mode():
            sample = sample_action(
                self.frozen.actor,
                self.torch.from_numpy(obs.copy()).unsqueeze(0),
                generator=self.generator,
            )
        if (
            tuple(sample.requested_action.shape) != (1, 3)
            or tuple(sample.steering_pretanh.shape) != (1, 1)
            or tuple(sample.pedal_index.shape) != (1, 1)
            or tuple(sample.joint_log_prob.shape) != (1,)
        ):
            raise RolloutError("behavior sample has an invalid shape")
        action_values = sample.requested_action.reshape(-1).tolist()
        action = Action(*(float(value) for value in action_values))
        raw = float(sample.steering_pretanh.item())
        pedal = int(sample.pedal_index.item())
        log_prob = float(sample.joint_log_prob.item())
        if not all(math.isfinite(value) for value in (*action.as_tuple(), raw, log_prob)):
            raise RolloutError("nonfinite behavior sample")
        if (
            sample.pedal_index.dtype != self.torch.int64
            or pedal not in range(4)
            or action.as_tuple()[1:] != (float(pedal in (1, 3)), float(pedal in (2, 3)))
            or not -1.0 <= action.steering <= 1.0
            or action.steering != float(self.torch.tanh(sample.steering_pretanh).item())
        ):
            raise RolloutError("behavior sample disagrees with raw steering or pedal category")
        self.draws += 1
        self.pending = {
            "observation": obs.copy(),
            "steering_pretanh": raw,
            "pedal_index": pedal,
            "old_joint_log_prob": log_prob,
            "requested_action": action,
            "sample_index": self.draws,
        }
        return action


class RecordingEnvironment:
    """Capture the accepted pre-reset transition, not a later results-screen snapshot."""

    def __init__(
        self,
        environment: Any,
        policy: FrozenStochasticPolicy,
        *,
        baseline: ResetResult,
        attempts: int,
        max_rows: int = 100_000,
    ) -> None:
        if type(attempts) is not int or not 1 <= attempts <= 32:
            raise RolloutError("rollout attempts must be bounded in [1, 32]")
        if type(max_rows) is not int or not 1 <= max_rows <= 100_000:
            raise RolloutError("rollout row capacity must be bounded")
        self.inner = environment
        self.policy = policy
        self.attempts = attempts
        self.max_rows = max_rows
        self.current = baseline
        self.session_id = baseline.frame.session_id
        self.map_fingerprint = baseline.frame.map_uid_fingerprint
        self.episode_id = 0
        self.rows: list[dict[str, Any]] = []
        self.episodes: list[dict[str, Any]] = []
        self.resets: list[dict[str, Any]] = []
        self.acknowledged = 0
        self.closed = False
        self._terminal_pending = False

    def __getattr__(self, name: str) -> Any:
        # Preserve the established loop's read-only reset/watchdog audit surface.
        return getattr(self.inner, name)

    @property
    def observation_dim(self) -> int:
        return int(self.inner.observation_dim)

    def start(self) -> None:
        self.inner.start()

    def neutral(self) -> None:
        self.inner.neutral()

    def close(self) -> None:
        self.inner.close()
        self.closed = True

    def reset(
        self,
        *,
        perform_restart: bool,
        timeout_s: float,
        restart_intent: str | None = None,
    ) -> ResetResult:
        if self.policy.pending is not None:
            raise RolloutError("reset cannot discard an unacknowledged behavior sample")
        if perform_restart and self.episode_id and not self._terminal_pending:
            raise RolloutError("restart without a sealed policy terminal")
        result: ResetResult = self.inner.reset(
            perform_restart=perform_restart,
            timeout_s=timeout_s,
            restart_intent=restart_intent,
        )
        if perform_restart:
            self.episode_id += 1
            self._terminal_pending = False
        self.current = result
        self.resets.append(
            {
                "episode_id_after_reset": self.episode_id,
                "perform_restart": perform_restart,
                "restart_intent": restart_intent,
                "frame": dataclasses.asdict(result.frame),
            }
        )
        return result

    def step(self, requested: Action) -> EnvironmentStep:
        pending = self.policy.pending
        if (
            pending is None
            or requested != pending["requested_action"]
            or not 1 <= self.episode_id <= self.attempts
            or self._terminal_pending
            or len(self.rows) >= self.max_rows
            or self.acknowledged != len(self.rows)
        ):
            raise RolloutError("sample/step identity, ordering or capacity violation")
        if not np.array_equal(pending["observation"], self.current.observation):
            raise RolloutError("sample observation differs from the current environment state")
        before = self.current.frame
        result: EnvironmentStep = self.inner.step(requested)
        after = result.frame
        unsafe = _unsafe_live_boundary_reason(
            result,
            expected_session_id=self.session_id,
            expected_map_uid_fingerprint=self.map_fingerprint,
        )
        if unsafe is not None:
            raise RolloutError("unsafe rollout boundary: " + unsafe)
        if (
            after.sequence <= before.sequence
            or after.received_monotonic_ns <= before.received_monotonic_ns
            or after.receive_generation != before.receive_generation
            or after.start_time_ms != before.start_time_ms
            or after.race_time_ms < before.race_time_ms
        ):
            raise RolloutError("rollout telemetry continuity or race generation changed")
        watchdog = result.info.get("watchdog_status", {})
        if not isinstance(watchdog, dict) or watchdog.get("failure_type"):
            raise RolloutError("watchdog interruption is not an ordinary failed driving episode")
        terminal = result.terminated or result.truncated
        if terminal and result.reason not in {"finish", *SAFE_FAILURES}:
            raise RolloutError("unsupported driving terminal")
        row = {
            **pending,
            "requested_action": requested.as_tuple(),
            "episode_id": self.episode_id,
            "next_observation": result.observation.copy(),
            "executed_action": result.executed_action.as_tuple(),
            "input_frame": dataclasses.asdict(before),
            "frame": dataclasses.asdict(after),
            "terminated": result.terminated,
            "truncated": result.truncated,
            "reason": result.reason,
            "reward": result.reward,
            "watchdog_status": dict(watchdog),
        }
        self.rows.append(row)
        self.policy.pending = None
        self._terminal_pending = terminal
        self.current = ResetResult(result.observation, after, result.projection)
        return result

    def acknowledge(
        self,
        attempt: int,
        total_steps: int,
        requested: Action,
        result: EnvironmentStep,
    ) -> None:
        """Memory-only step sink; terminal result.info may already describe a later reset."""
        if total_steps != self.acknowledged + 1 or total_steps != len(self.rows):
            raise RolloutError("missing, duplicated or reordered rollout acknowledgement")
        row = self.rows[-1]
        if (
            row["episode_id"] != attempt
            or row["requested_action"] != requested.as_tuple()
            or row["frame"] != dataclasses.asdict(result.frame)
            or row["terminated"] != result.terminated
            or row["truncated"] != result.truncated
            or row["reason"] != result.reason
        ):
            raise RolloutError("rollout acknowledgement does not match the original step")
        self.acknowledged += 1

    def finish_attempt(self, attempt: EvaluationAttempt) -> None:
        if (
            attempt.attempt != len(self.episodes) + 1
            or attempt.control_interruptions != 0
            or not self.rows
            or self.acknowledged != len(self.rows)
        ):
            raise RolloutError("incomplete or interrupted episode cannot train PPO")
        episode_rows = [row for row in self.rows if row["episode_id"] == attempt.attempt]
        terminal = episode_rows[-1]
        if len(episode_rows) != attempt.steps or terminal["reason"] != attempt.reason:
            raise RolloutError("attempt and raw trajectory coverage differ")
        frame = terminal["frame"]
        finish_ms = frame["race_time_ms"] if attempt.reason == "finish" else None
        if finish_ms is not None and (
            type(finish_ms) is not int
            or not 0 < finish_ms < 120_000
            or frame["finished"] is not True
            or terminal["terminated"] is not True
            or terminal["truncated"] is not False
        ):
            raise RolloutError("finish lacks its own valid current-generation terminal timer")
        self.episodes.append(
            {
                "episode_id": attempt.attempt,
                "steps": attempt.steps,
                "reason": attempt.reason,
                "finished": attempt.reason == "finish",
                "finish_time_ms": finish_ms,
                "time_semantics": TIME_SEMANTICS,
                "official_pb_claimed": False,
                "control_interruptions": attempt.control_interruptions,
                "max_control_interval_s": attempt.max_control_interval_s,
            }
        )

    def training_episodes(
        self, summary: DeterministicEvaluationSummary
    ) -> tuple[EpisodicPPOEpisode, ...]:
        if (
            not self.closed
            or len(self.episodes) != self.attempts
            or summary.attempts_completed != self.attempts
            or summary.total_environment_steps != len(self.rows)
            or self.acknowledged != len(self.rows)
            or self.policy.draws != len(self.rows)
            or summary.control_interruptions != 0
            or self.policy.pending is not None
            or len(self.resets) != self.attempts + 1
            or not all(reset["perform_restart"] for reset in self.resets)
        ):
            raise RolloutError("rollout was not fully collected, recovered and closed")
        self.policy.require_unchanged()
        result = []
        for episode in self.episodes:
            rows = tuple(
                EpisodicPPORow(
                    episode_id=episode["episode_id"] - 1,
                    observation=tuple(float(value) for value in row["observation"]),
                    steering_pretanh=row["steering_pretanh"],
                    pedal_index=row["pedal_index"],
                    old_joint_log_prob=row["old_joint_log_prob"],
                )
                for row in self.rows
                if row["episode_id"] == episode["episode_id"]
            )
            result.append(
                EpisodicPPOEpisode(
                    episode_id=episode["episode_id"] - 1,
                    finished=episode["finished"],
                    finish_time_s=(
                        None
                        if episode["finish_time_ms"] is None
                        else episode["finish_time_ms"] / 1000.0
                    ),
                    rows=rows,
                )
            )
        return tuple(result)
