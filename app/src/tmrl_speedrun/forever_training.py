"""Unattended QR-SAC training that cannot lose its best driver.

The trainer drives the real game through the same guarded ``RealtimeTrackmaniaEnvironment``
as every other live tool, learns on the CPU between 20 Hz decisions, and keeps going until a
stop is requested. Every start resumes from the latest saved state.

Longer plain QR-SAC continuations from mature checkpoints have historically regressed, while
short ones occasionally helped. The trainer therefore works as a ratchet: every few training
episodes the current learner (the candidate) races the champion in alternating deterministic
laps within the same session.

* A candidate that beats the champion in one block is re-tested at once and promoted only if
  it also wins the combined comparison by ``promote_margin_ms`` while finishing every lap.
* A candidate that falls clearly behind, or fails to beat the champion for several blocks,
  is rolled back to the champion's full learner state. Collected replay is kept.

Lap times use the first terminal race timer of the current lap. They are diagnostic and are
not official personal-best evidence.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun.algorithms.sac import SACLearner, SACMetrics
from tmrl_speedrun.config import ProjectConfig, RewardConfig, config_summary
from tmrl_speedrun.environment import EnvironmentStep, ResetResult
from tmrl_speedrun.episode_returns import discounted_window_return
from tmrl_speedrun.forever_files import (
    BUSY_TIMEOUT_S,
    STATUS_BUSY_TIMEOUT_S,
    atomic_json,
    replace_file,
)
from tmrl_speedrun.kill_blocks import (
    KillBlock,
    KillBlockError,
    kill_blocks_from_json,
    laps_still_allowed,
)
from tmrl_speedrun.replay import ReplayBuffer
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.safe_load import load_state
from tmrl_speedrun.scout import (
    FAST_DECISIONS,
    STUCK_ENDINGS,
    STUCK_LEAD_S,
    Detour,
    PracticeBook,
    SplitTimes,
)
from tmrl_speedrun.shared_learner import RemoteLearnerLink, critics_trained_by, keep_as_backup
from tmrl_speedrun.start_tries import StartTries
from tmrl_speedrun.timebase import (
    LEGACY_TIMEBASE,
    REWARD_DT_RACE_TIME_V1,
    TimebaseConfig,
    host_clock_info,
    parse_timebase,
    race_time_step_dt_s,
    timebase_summary,
)
from tmrl_speedrun.training import _live_identity_change_reason, _unsafe_live_boundary_reason
from tmrl_speedrun.types import Action, TelemetryFrame
from tmrl_speedrun.weight_noise import ChangedDriver, NoiseRace, WeightNoise

TRAINER_KIND = "tmrl_forever_qrsac_trainer_v1"
STATE_SCHEMA_VERSION = 1
STATE_FILE = "trainer-state.pt"
# Left in a car's folder by its league when the map's kill blocks changed: the time
# its champion was given no longer counts, so the champion is untimed until its next
# test. The car removes the file once it has saved that.
CHAMPION_UNTIMED_FILE = "champion-untimed"
STATE_BACKUP_FILE = "trainer-state.bak.pt"
REPLAY_FILE = "replay.pt"
# Where a saved replay names the kill blocks its races ended under (``replay_blocks_verdict``).
REPLAY_BLOCKS_KEY = "kill_blocks"
CHAMPION_ACTOR_FILE = "champion-actor.pt"
STATUS_FILE = "status.json"
EVENTS_FILE = "events.jsonl"
STOP_FILE = "STOP"
SESSION_LIMITS_FILE = "session-limits.json"
RUN_FILE = "run.json"  # which config file a run was created with
# The score of a test lap that does not finish, in a run whose races are limited to two
# minutes or less (every lap-made track up to now, and the first no-lap tracks). A run with
# longer races scores such a lap as its race limit (``nonfinish_score_ms``), so that it is
# never better than a finished lap; status.json says which ("nonfinish_score_ms").
NONFINISH_SCORE_MS = 120_000
MAX_UPDATE_BACKLOG = 200
TIME_SEMANTICS = "first_current_generation_terminal_race_timer_not_official_pb_v1"
BACKWARD_EXIT_PENALTY = "reward_stuck_on_sustained_backward_v1"
# Start variant ``n`` of a test lap waits ``n`` ticks with no input before the first
# decision (``_drive_lap``); variant 0 waits none: the unchanged, real start of the race
# (a gym refuses a delay of 0 ticks as "the standard start").
STANDARD_START_VARIANT = 0
# The record board's test protocol (``LeagueLink.record_protocol``). Its records were first
# kept under the champion board's "start_variants_v1x<laps per side>", though a record is one
# lap from the standard start whatever the laps per side: such a record counts as this one.
RECORD_PROTOCOL = "standard_start_v1"
LEGACY_RECORD_PROTOCOL_PREFIX = "start_variants_v1x"
# A driver's own test lap from the real start that finished (``_keep_test_lap``), kept in its
# car's folder under the driver's fingerprint (``actor_fingerprint``): its inputs as TICK input
# text, and a small record written last. The champion's is copied beside the champion
# (``write_champion_lap``): in a car's or a single run's folder, and in a league's beside its
# board, so that the champion's own lap from the start can be watched and handed out too.
TEST_LAP_PREFIX = "test-lap-"
TEST_LAP_KIND = "tmrl_test_lap_v1"
CHAMPION_LAP_RECORD = "champion-lap.json"
CHAMPION_LAP_INPUTS = "champion-lap-inputs.txt"
CHAMPION_LAP_KIND = "tmrl_champion_lap_v1"
LAP_PROTOCOL = (
    "the driver's own deterministic test lap from the standard start (start variant 0, no "
    "delay), its inputs exported from the simulator and their finish time checked against "
    "the lap's"
)


class ForeverTrainingError(RuntimeError):
    """Raised when the trainer cannot continue safely or consistently."""


class StopRequested(Exception):
    """Internal signal that an operator stop was accepted at a decision boundary."""


class ChampionBoard(Protocol):
    """Where the trainers of one league keep the fastest champion any of them has found."""

    def read(self) -> dict[str, Any] | None: ...

    def load(self) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def publish(
        self,
        *,
        member: str,
        time_ms: float,
        learner: dict[str, Any],
        actor_payload: dict[str, Any],
        protocol: str,
        lap_from: Path | None = None,
        details: dict[str, Any] | None = None,
    ) -> bool: ...


class RecordBoard(Protocol):
    """Where the trainers of one league keep the driver fastest from the standard start.

    Only a file is kept: nothing a league promotes, adopts or drives depends on it.
    """

    def read(self) -> dict[str, Any] | None: ...

    def offer(
        self,
        *,
        member: str,
        time_ms: float,
        actor_payload: dict[str, Any],
        protocol: str,
        details: dict[str, Any] | None = None,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class LeagueLink:
    """One trainer's membership of a league that shares its best champion.

    Champion times are only comparable between members that measure them the same way:
    repeatable laps (a headless gym), identical action, observation and reward settings,
    and the same test ``protocol`` (which starts a champion's time is averaged over).
    """

    member: str
    board: ChampionBoard
    adopt_margin_ms: float = 100.0
    protocol: str = "single_start_v1"
    # Set: after each test the faster of the two drivers' laps from the standard start is
    # offered here, with that driver's weights (see ``FileRecordBoard``).
    record_board: RecordBoard | None = None
    # How the record board's times are measured: one finished lap from the standard start,
    # whatever the number of starts a champion's time is averaged over (``_offer_record``).
    record_protocol: str = RECORD_PROTOCOL


class LiveEnvironment(Protocol):
    @property
    def observation_dim(self) -> int: ...

    def start(self) -> None: ...

    def reset(
        self,
        *,
        perform_restart: bool,
        timeout_s: float,
        restart_intent: str | None = None,
    ) -> ResetResult: ...

    def step(self, requested: Action) -> EnvironmentStep: ...

    def neutral(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ForeverSettings:
    """Ratchet and persistence settings; learning hyperparameters live in the TOML config."""

    run_root: Path
    eval_every_episodes: int = 10
    eval_laps_per_side: int = 3
    promote_margin_ms: float = 100.0
    rollback_margin_ms: float = 750.0
    rollback_after_stale_blocks: int = 3
    critic_warmup_updates: int = 20_000
    reset_timeout_s: float = 10.0
    save_every_episodes: int = 5
    max_update_seconds_per_step: float = 0.03
    # False lets the learner run on after a lost test: the champion is then simply the best
    # driver tested so far. A learner starting from nothing needs this, because a rollback
    # would return it to a champion that cannot drive yet.
    rollback_enabled: bool = True
    # Recorded in run.json and the saved state whenever it is not the legacy one.
    timebase: TimebaseConfig = LEGACY_TIMEBASE
    # Where laps are exactly repeatable (a gym): a champion's time is its average over this
    # many fresh starts that no test chose it on (``_time_champion``); 0 keeps the old way,
    # the average over the first test block, which the candidate won on and so flatters it.
    champion_timing_laps: int = 0
    # A re-test promotes only when the candidate is faster by the margin plus this many
    # standard errors of the start-by-start difference. 0 keeps the fixed margin alone.
    promote_noise_factor: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.timebase, TimebaseConfig):
            raise ValueError("timebase must be a TimebaseConfig")
        positive_ints = {
            "eval_every_episodes": self.eval_every_episodes,
            "eval_laps_per_side": self.eval_laps_per_side,
            "rollback_after_stale_blocks": self.rollback_after_stale_blocks,
            "save_every_episodes": self.save_every_episodes,
        }
        for name, value in positive_ints.items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.critic_warmup_updates, bool)
            or not isinstance(self.critic_warmup_updates, int)
            or self.critic_warmup_updates < 0
        ):
            raise ValueError("critic_warmup_updates must be a non-negative integer")
        for name, number in (
            ("promote_margin_ms", self.promote_margin_ms),
            ("rollback_margin_ms", self.rollback_margin_ms),
            ("reset_timeout_s", self.reset_timeout_s),
            ("max_update_seconds_per_step", self.max_update_seconds_per_step),
        ):
            if not math.isfinite(number) or number <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(self.champion_timing_laps, bool)
            or not isinstance(self.champion_timing_laps, int)
            or self.champion_timing_laps < 0
        ):
            raise ValueError("champion_timing_laps must be a non-negative integer")
        if not math.isfinite(self.promote_noise_factor) or self.promote_noise_factor < 0:
            raise ValueError("promote_noise_factor must be finite and not negative")


@dataclass(frozen=True, slots=True)
class SessionLimits:
    """When one training session stops by itself. Re-read live from the run folder.

    Laps and minutes count from the start of the current session. ``stop_below_ms`` stops
    once the champion's latest test average is at or below that time.
    ``polish_after_stall_minutes`` is for leagues: once the league has a champion and has
    gone that many minutes of this session without a faster one, training stops and the
    champion is fine-tuned on lap time (``tools/auto_polish.py``).
    ``blocks_after_stall_minutes`` is for leagues with one learner: after that many minutes
    without a faster champion, training stops and a kill block is tried on the driver's own
    approach to its slowest corners (``tools/auto_detour.py``); the league then trains on.
    It comes before the fine-tuning when both are due.
    """

    max_training_laps: int | None = None
    max_minutes: float | None = None
    stop_below_ms: int | None = None
    polish_after_stall_minutes: float | None = None
    blocks_after_stall_minutes: float | None = None

    def stall_minutes(self) -> float | None:
        """After how many minutes without a faster champion a league stops by itself."""

        asked = [
            minutes
            for minutes in (self.polish_after_stall_minutes, self.blocks_after_stall_minutes)
            if minutes is not None
        ]
        return min(asked) if asked else None

    @classmethod
    def load(cls, path: Path) -> SessionLimits:
        """Read limits, ignoring a missing file and any invalid value (fail open to 'none')."""

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(raw, dict):
            return cls()

        def positive_int(value: Any) -> int | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            number = int(value)
            return number if number > 0 else None

        def positive_minutes(value: Any) -> float | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return float(value) if math.isfinite(value) and value > 0 else None

        return cls(
            max_training_laps=positive_int(raw.get("max_training_laps")),
            max_minutes=positive_minutes(raw.get("max_minutes")),
            stop_below_ms=positive_int(raw.get("stop_below_ms")),
            polish_after_stall_minutes=positive_minutes(raw.get("polish_after_stall_minutes")),
            blocks_after_stall_minutes=positive_minutes(raw.get("blocks_after_stall_minutes")),
        )

    def to_json(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "max_training_laps": self.max_training_laps,
            "max_minutes": self.max_minutes,
            "stop_below_ms": self.stop_below_ms,
            "polish_after_stall_minutes": self.polish_after_stall_minutes,
        }
        # Written only when asked for, so a file without the block step is as it was.
        if self.blocks_after_stall_minutes is not None:
            record["blocks_after_stall_minutes"] = self.blocks_after_stall_minutes
        return record

    def write(self, path: Path) -> None:
        atomic_json(path, self.to_json())

    def describe(self) -> str:
        parts = []
        if self.max_training_laps is not None:
            parts.append(f"stop after {self.max_training_laps} training laps")
        if self.max_minutes is not None:
            parts.append(f"stop after {self.max_minutes:g} minutes")
        if self.stop_below_ms is not None:
            parts.append(f"stop when the champion reaches {self.stop_below_ms / 1000:.3f}s")
        if self.polish_after_stall_minutes is not None:
            parts.append(
                f"fine-tune after {self.polish_after_stall_minutes:g} minutes without a "
                "faster champion"
            )
        if self.blocks_after_stall_minutes is not None:
            parts.append(
                f"try a kill block after {self.blocks_after_stall_minutes:g} minutes without "
                "a faster champion"
            )
        return ", ".join(parts) if parts else "none (train until stopped)"


@dataclass(slots=True)
class ForeverCounters:
    environment_steps: int = 0
    training_steps: int = 0
    online_updates: int = 0
    training_episodes: int = 0
    training_finishes: int = 0
    episodes_since_eval: int = 0
    eval_blocks: int = 0
    promotions: int = 0
    rollbacks: int = 0
    stale_blocks: int = 0
    best_training_finish_ms: int | None = None
    sessions: int = 0
    adoptions: int = 0


@dataclass(frozen=True, slots=True)
class LapResult:
    role: str
    reason: str
    steps: int
    finish_time_ms: int | None
    # What the lap scores if it does not finish: its run's (``nonfinish_score_ms``).
    nonfinish_ms: int = NONFINISH_SCORE_MS

    @property
    def finished(self) -> bool:
        return self.finish_time_ms is not None

    @property
    def score_ms(self) -> int:
        return self.finish_time_ms if self.finish_time_ms is not None else self.nonfinish_ms


@dataclass(frozen=True, slots=True)
class ReplayRow:
    observation: NDArray[np.float32]
    action: tuple[float, ...]
    reward: float
    next_observation: NDArray[np.float32]
    terminated: bool
    truncated: bool
    components: dict[str, float]
    n_steps: int
    # Set by a PPO car only (algorithms/ppo.py): the action's log-probability under the
    # driver that drew it, that driver's version, and the steering before tanh squashed it.
    log_prob: float | None = None
    driver_version: int | None = None
    steering_latent: float | None = None


@dataclass(frozen=True, slots=True)
class _Step:
    observation: NDArray[np.float32]
    action: tuple[float, ...]
    reward: float
    next_observation: NDArray[np.float32]
    terminated: bool
    truncated: bool
    components: dict[str, float]
    # False when an IQN driver explored at this step (algorithms/iqn.py); a QR-SAC car
    # never sets it.
    greedy: bool = True
    # Set by a PPO car only (see ReplayRow).
    log_prob: float | None = None
    driver_version: int | None = None
    steering_latent: float | None = None


LAP_MARKS = tuple(round(0.1 * step, 1) for step in range(1, 10))


class LapMarks:
    """What a lap looked like at nine points round it: the car's speed and how far to the
    side of the reward line it was when it first got 10 %, 20 % ... 90 % of the way.

    Laps on different lines look alike in their times until one is clearly faster; this
    shows which line a lap took, for example whether it carried the speed of a boost.
    """

    def __init__(self, started_at: float = 0.0) -> None:
        # Marks behind the starting point (a race taken up at a saved point) stay empty.
        behind = sum(1 for mark in LAP_MARKS if mark <= started_at)
        self._speed_kmh: list[int | None] = [None] * behind
        self._side_m: list[int | None] = [None] * behind

    def see(self, result: EnvironmentStep) -> None:
        progress = result.info.get("progress_fraction")
        if not isinstance(progress, (int, float)):
            return
        while len(self._speed_kmh) < len(LAP_MARKS) and progress >= LAP_MARKS[len(self._speed_kmh)]:
            self._speed_kmh.append(round(float(result.frame.speed_mps) * 3.6))
            self._side_m.append(round(float(result.projection.signed_lateral_m)))

    def record(self) -> dict[str, list[int | None]]:
        """Speeds in km/h and side offsets in metres, one per mark the lap reached."""

        return {"speed_kmh": list(self._speed_kmh), "side_m": list(self._side_m)}


class NStepWindow:
    """Turn one live episode's ordered steps into bounded discounted replay rows.

    Rows never cross an episode boundary. A terminal step drains the window; a stop or safety
    abort drains it as truncated rows so they still bootstrap from their last observation.

    With ``cut_at_exploration`` (IQN, as Linesight does) a row also stops before a later
    step whose action was an exploring one (``_Step.greedy`` False): the steps after it are
    not what the driver would have done.
    """

    def __init__(
        self,
        *,
        n_step: int,
        gamma: float,
        component_names: tuple[str, ...],
        cut_at_exploration: bool = False,
    ) -> None:
        if isinstance(n_step, bool) or not isinstance(n_step, int) or n_step <= 0:
            raise ValueError("n_step must be a positive integer")
        if not math.isfinite(gamma) or not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be finite and in (0, 1]")
        self.n_step = n_step
        self.gamma = gamma
        self.component_names = component_names
        self.cut_at_exploration = cut_at_exploration
        self._pending: deque[_Step] = deque()

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def append(self, step: _Step) -> list[ReplayRow]:
        self._pending.append(step)
        rows: list[ReplayRow] = []
        if step.terminated or step.truncated:
            while self._pending:
                rows.append(self._emit(force_truncated=False))
        elif len(self._pending) >= self.n_step:
            rows.append(self._emit(force_truncated=False))
        return rows

    def flush_truncated(self) -> list[ReplayRow]:
        rows: list[ReplayRow] = []
        while self._pending:
            rows.append(self._emit(force_truncated=True))
        return rows

    def _emit(self, *, force_truncated: bool) -> ReplayRow:
        window: list[_Step] = []
        for step in self._pending:
            if self.cut_at_exploration and window and not step.greedy:
                break
            window.append(step)
            if step.terminated or step.truncated or len(window) == self.n_step:
                break
        reward, components = discounted_window_return(
            [step.reward for step in window],
            [step.components for step in window],
            gamma=self.gamma,
            component_names=self.component_names,
        )
        first = self._pending.popleft()
        last = window[-1]
        terminated = bool(last.terminated)
        truncated = bool(last.truncated) or (force_truncated and not terminated)
        return ReplayRow(
            observation=first.observation,
            action=first.action,
            reward=reward,
            next_observation=last.next_observation,
            terminated=terminated,
            truncated=truncated,
            components=components,
            n_steps=len(window),
            log_prob=first.log_prob,
            driver_version=first.driver_version,
            steering_latent=first.steering_latent,
        )


def backward_exit_penalized(result: EnvironmentStep, penalty: float) -> EnvironmentStep:
    """Charge the stuck penalty when an episode ends by sustained reversing.

    The shared episode logic ends sustained reversing as a terminal with no penalty of its
    own, so reversing out of a slow state is cheaper than driving on. The forever trainer
    closes that gap in its own replay without changing the shared (sealed) runtime sources.
    """

    if result.reason != "sustained_backward" or penalty == 0.0:
        return result
    components = dict(result.reward_components)
    components["stuck"] = components.get("stuck", 0.0) + penalty
    return dataclasses.replace(result, reward=result.reward + penalty, reward_components=components)


# Larger than two coarse host ticks, far smaller than any skipped stretch of race.
RACE_DT_AGREEMENT_S = 0.035


def race_time_charged(
    result: EnvironmentStep, previous: TelemetryFrame | None, reward: RewardConfig
) -> EnvironmentStep:
    """Charge the reward's time terms with the game time between the two observed frames.

    The shared pipeline charges the receive-stamp difference, which this PC's 15.6 ms
    monotonic clock turns into 46/47 or 62/63 ms per 50 ms step. Progress is measured
    between exactly these two frames, so their race-time difference is the interval to
    charge. Like the backward-exit penalty, this is applied in the forever trainer's own
    replay without changing the shared (sealed) runtime sources.

    The step keeps the pipeline's charge when its reward is suppressed, when the frames
    span races, or when the two clocks disagree by more than two host ticks. The last case
    means the pipeline did not step from ``previous``, as after a same-race rebaseline.
    """

    dt_s = result.info.get("dt_s")
    if (
        previous is None
        or result.info.get("reward_suppressed", True)
        or isinstance(dt_s, bool)
        or not isinstance(dt_s, (int, float))
    ):
        return result
    race_dt_s = race_time_step_dt_s(previous, result.frame)
    if abs(race_dt_s - dt_s) > RACE_DT_AGREEMENT_S:
        return result
    # An environment may have waived the charge for being far from the line (a car past
    # the end of a no-lap league's own trail has no line to be near): it stays waived.
    # Until 2026-11-25 this put -0.5 a second back on such cars (found in a review).
    off_track = (result.projection.off_track or result.frame.is_in_offzone) and not result.info.get(
        "off_track_waived"
    )
    charged = {
        "time": reward.time_per_s * race_dt_s,
        "off_track": reward.off_track_per_s * race_dt_s if off_track else 0.0,
    }
    components = dict(result.reward_components)
    delta = sum(charged[name] - components.get(name, 0.0) for name in charged)
    components.update(charged)
    return dataclasses.replace(
        result,
        reward=result.reward + delta,
        reward_components=components,
        info={**result.info, "dt_s": race_dt_s, "received_dt_s": float(dt_s)},
    )


def _end_place(result: EnvironmentStep) -> dict[str, Any]:
    """Where a race ended and how fast the car was going, for its event (empty when the
    last step carries no frame)."""

    frame = getattr(result, "frame", None)
    try:
        position = [round(float(value), 1) for value in frame.position]  # type: ignore[union-attr]
        speed = round(float(frame.speed_mps) * 3.6, 1)  # type: ignore[union-attr]
    except (AttributeError, TypeError, ValueError):
        return {}
    return {"end_position": position, "end_speed_kmh": speed}


def _torch() -> Any:
    import torch

    return torch


def _now_utc() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_run_config(run_root: Path) -> str | None:
    """The config path (relative to the project) recorded when the run was created."""

    try:
        raw = json.loads((run_root / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = raw.get("config") if isinstance(raw, dict) else None
    return value if isinstance(value, str) and value else None


def _read_run_record(run_root: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads((run_root / RUN_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def read_run_timebase(run_root: Path) -> TimebaseConfig | None:
    """The timebase recorded for the run; ``None`` if no run file exists.

    Run files written before timebases existed have no entry and mean the legacy one.
    """

    raw = _read_run_record(run_root)
    if raw is None:
        return None
    try:
        return parse_timebase(raw.get("timebase"))
    except (TypeError, ValueError) as exc:
        raise ForeverTrainingError(f"{RUN_FILE} records an invalid timebase: {exc}") from exc


def record_run_timebase(run_root: Path, timebase: TimebaseConfig) -> TimebaseConfig:
    """Change an existing run's timebase from its next start; returns the previous one.

    The trainer applies the change when it resumes and logs a ``timebase_changed`` event,
    so the run's history shows exactly where the reward's time charge changed.
    """

    raw = _read_run_record(run_root)
    if raw is None:
        raise ForeverTrainingError(f"no {RUN_FILE} in {run_root}; start the run once first")
    previous = read_run_timebase(run_root) or LEGACY_TIMEBASE
    if summary := timebase_summary(timebase):
        raw["timebase"] = summary
    else:
        raw.pop("timebase", None)
    raw["timebase_recorded_at_utc"] = _now_utc()
    atomic_json(run_root / RUN_FILE, raw)
    return previous


def write_run_config(
    run_root: Path, config_path: str, timebase: TimebaseConfig = LEGACY_TIMEBASE
) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "schema_version": 1,
        "config": config_path,
        "recorded_at_utc": _now_utc(),
    }
    # Legacy runs keep their exact historical run file.
    if summary := timebase_summary(timebase):
        record["timebase"] = summary
    atomic_json(run_root / RUN_FILE, record)


def config_fingerprint(config: ProjectConfig) -> str:
    """Hash every learning-relevant setting; the config file's location is ignored."""

    summary = config_summary(config)
    summary.pop("source_path", None)
    return hashlib.sha256(
        json.dumps(summary, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _cpu_config(config: ProjectConfig) -> ProjectConfig:
    return dataclasses.replace(
        config, algorithm=dataclasses.replace(config.algorithm, device="cpu")
    )


def _require_supported(config: ProjectConfig) -> None:
    algorithm = config.algorithm
    if algorithm.name != "qrsac" or algorithm.pedal_modes != 4:
        raise ForeverTrainingError("forever training supports the four-mode QR-SAC actor only")
    if config.observation.geometry_preview != "disabled":
        raise ForeverTrainingError("forever training does not support geometry preview")
    if config.replay.action_semantics != "requested_command_v2":
        raise ForeverTrainingError("forever training requires requested_command_v2 replay")


def _require_iqn_recipe(config: ProjectConfig, iqn: Any | None) -> None:
    """An IQN car's recipe must build the rows its IQN settings learn from."""

    if iqn is None:
        return
    from tmrl_speedrun.algorithms.iqn import recipe_problems

    problems = recipe_problems(config, iqn)
    if problems:
        raise ForeverTrainingError("this recipe cannot drive for IQN: " + "; ".join(problems))


def _iqn_settings_of(learner: Any) -> Any | None:
    """The IQN settings of an IQN driver; ``None`` for a QR-SAC learner."""

    return learner.settings if getattr(learner, "method", None) == "iqn" else None


def _require_ppo_recipe(config: ProjectConfig, ppo: Any | None) -> None:
    """A PPO car's recipe must be one whose driver PPO can learn (algorithms/ppo.py)."""

    if ppo is None:
        return
    from tmrl_speedrun.algorithms.ppo import recipe_problems

    problems = recipe_problems(config)
    if problems:
        raise ForeverTrainingError("this recipe cannot drive for PPO: " + "; ".join(problems))


def _ppo_settings_of(learner: Any) -> Any | None:
    """The PPO settings of a PPO driver; ``None`` for any other learner."""

    return learner.settings if getattr(learner, "method", None) == "ppo" else None


def _atomic_torch_save(path: Path, payload: Any, *, backup: Path | None = None) -> None:
    """Write ``payload`` to a temporary file, flush it to the disk, and only then put it in
    place of ``path``. With ``backup`` the file it replaces is kept there.

    The old file becomes the backup by a second name (a hard link, ``keep_as_backup``), not
    a copy: a copy wrote every car's state a second time at each save, terabytes a day in a
    10-car league. Nor is it renamed: ``path`` must exist at every moment of a save, as the
    panel and a league's start look only for it. Where the disk has no hard links, it is
    copied as before.
    """

    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    if backup is not None and path.exists():
        keep_as_backup(path, backup)
    replace_file(temporary, path)


def _mean(values: list[int]) -> float:
    return sum(values) / len(values)


def _standard_error(values: Sequence[float]) -> float | None:
    """How far an average of these laps may lie from the driver's true average (one
    standard error), or ``None`` for fewer than two laps."""

    if len(values) < 2:
        return None
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1) / math.sqrt(len(values)))


def _board_details(record: dict[str, Any]) -> dict[str, Any]:
    """What the league's board keeps beside a champion's time: whether it finishes every
    lap, and how its time was measured (the panel shows both)."""

    details: dict[str, Any] = {"finished_all": bool(record.get("finished_all", True))}
    if record.get("timed_on_fresh_starts"):
        details["timed_on_fresh_starts"] = True
        for key in ("timing_laps", "timing_spread_ms"):
            if isinstance(record.get(key), (int, float)):
                details[key] = record[key]
    return details


def nonfinish_score_ms(race_limit_s: float) -> int:
    """The score of a test lap that does not finish, in a run whose races are limited to
    ``race_limit_s`` (its config's episode timeout): ``NONFINISH_SCORE_MS``, or the limit
    itself where races may last longer. A finished lap is then never scored worse than one
    that does not finish, however long the map's laps are."""

    limit = float(race_limit_s)
    if not math.isfinite(limit) or limit <= 0:
        return NONFINISH_SCORE_MS
    return max(NONFINISH_SCORE_MS, math.ceil(limit * 1000))


def run_nonfinish_score_ms(status: Any) -> int:
    """A run's non-finish score as its status.json says, or ``NONFINISH_SCORE_MS`` for a
    run that wrote none (every run from before it was written: all scored it so)."""

    value = status.get("nonfinish_score_ms") if isinstance(status, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return NONFINISH_SCORE_MS
    return max(NONFINISH_SCORE_MS, int(value))


def nonfinish_protocol(score_ms: int) -> str:
    """What a champion's or a record's test protocol adds for a run whose non-finish score
    is not the usual one: a time scored that way is never compared as if it were the same.
    Nothing for the usual one, so every protocol string from before stays as it was."""

    return "" if int(score_ms) == NONFINISH_SCORE_MS else f"_nf{int(score_ms)}"


def replay_blocks_verdict(
    saved: Any,
    kill_blocks: Sequence[KillBlock] | None,
    *,
    what: str,
    saved_file: Path | None = None,
    track_record: Path | None = None,
) -> tuple[bool, str | None]:
    """Whether a saved replay (``what``, in words) may be learned from under the map's kill
    blocks as they are now, and a line to log, if any: the shared learner's rule
    (``SharedLearner._replay_blocks_allow``).

    A replay that names its blocks is taken only under the same boxes, both ways: each
    block now was there then, and each block then is there now (a block taken away counts
    too: the replay holds races that ended in it). One saved before blocks were named with
    it, on a map that has blocks now, is taken only if it was written after the track's
    record (``track_record``, which holds the blocks) last was, so the blocks have not
    changed since; a replay inside a package (no ``saved_file`` of its own) cannot show
    that, and is left out. ``kill_blocks`` ``None``: not known here, taken as before."""

    if kill_blocks is None or not isinstance(saved, dict):
        return True, None
    rows = saved.get("size")
    counted = f" ({rows:,} rows)" if isinstance(rows, int) and not isinstance(rows, bool) else ""
    if REPLAY_BLOCKS_KEY in saved:
        try:
            recorded: tuple[KillBlock, ...] | None = kill_blocks_from_json(saved[REPLAY_BLOCKS_KEY])
        except KillBlockError:
            recorded = None
        if (
            recorded is not None
            and laps_still_allowed(recorded, kill_blocks)
            and laps_still_allowed(kill_blocks, recorded)
        ):
            return True, None
        return False, (
            f"The map's kill blocks changed since {what}{counted} was written: it is left "
            "out, as its races ended under the old blocks. This run learns from an empty "
            "replay, filled under the blocks as they are now."
        )
    if not kill_blocks:
        return True, None
    newer = False
    if saved_file is not None and track_record is not None:
        try:
            newer = saved_file.stat().st_mtime > track_record.stat().st_mtime
        except OSError:
            newer = False
    if newer:
        return True, (
            f"{what[0].upper()}{what[1:]}{counted} was saved before the map's kill blocks were "
            "saved with it, but after the track's record was last written, so they have not "
            "changed since: it is taken back, and its next save names them."
        )
    return False, (
        f"{what[0].upper()}{what[1:]}{counted} was saved before the map's kill blocks were "
        "saved with it, and nothing shows they have not changed since (the track's record "
        "was written later, or cannot be compared): it is left out. This run learns from an "
        "empty replay, filled under the blocks as they are now."
    )


def same_record_protocol(recorded: Any, wanted: str) -> bool:
    """Whether a record kept under ``recorded`` was measured as ``wanted`` measures. A
    record of the first kind ("start_variants_v1x<n>", of a run with the usual non-finish
    score) is one finished lap from the standard start, as ``RECORD_PROTOCOL``'s are."""

    if recorded == wanted:
        return True
    if wanted != RECORD_PROTOCOL or not isinstance(recorded, str):
        return False
    laps = recorded.removeprefix(LEGACY_RECORD_PROTOCOL_PREFIX)
    return laps != recorded and laps.isdigit()


def actor_fingerprint(actor_state: Any) -> str:
    """The SHA-256 of a driver's weights: every tensor's name, type, shape and values. Two
    drivers with the same fingerprint drive the same, so a lap kept under it is that
    driver's own."""

    digest = hashlib.sha256()
    if not isinstance(actor_state, dict):
        return digest.hexdigest()
    for name in sorted(actor_state):
        value = actor_state[name]
        if hasattr(value, "detach"):
            tensor = value.detach().cpu().contiguous()
            try:
                array = tensor.numpy()
            except TypeError:  # a type NumPy has no name for
                array = tensor.float().numpy()
        else:
            array = np.asarray(value)
        digest.update(f"{name}|{array.dtype}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def driver_lap_files(root: Path, fingerprint: str) -> tuple[Path, Path]:
    """Where a car keeps the test lap from the real start of the driver ``fingerprint``:
    (its record, its inputs)."""

    stem = f"{TEST_LAP_PREFIX}{fingerprint[:16]}"
    return root / f"{stem}.json", root / f"{stem}-inputs.txt"


def read_driver_lap(root: Path, fingerprint: str) -> tuple[dict[str, Any], Path] | None:
    """The kept test lap of exactly this driver (its record, its inputs file); ``None`` when
    the car kept none of it, or the record is not whole."""

    record_file, inputs = driver_lap_files(root, fingerprint)
    try:
        record = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    finish = record.get("finish_ms") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or record.get("kind") != TEST_LAP_KIND
        or record.get("driver") != fingerprint
        or record.get("start_variant") != STANDARD_START_VARIANT
        or isinstance(finish, bool)
        or not isinstance(finish, int)
        or finish <= 0
        or not inputs.is_file()
    ):
        return None
    return record, inputs


def remove_champion_lap(root: Path) -> None:
    """Take away the champion lap kept in ``root``: its record first, so that no reader pairs
    a record with inputs that are not its lap's."""

    for name in (CHAMPION_LAP_RECORD, CHAMPION_LAP_INPUTS):
        (root / name).unlink(missing_ok=True)


def write_champion_lap(
    source_root: Path | None, target_root: Path, fingerprint: str, *, champion: dict[str, Any]
) -> bool:
    """Put the champion's own lap from the real start beside it in ``target_root``: the test
    lap the car in ``source_root`` kept of exactly the driver ``fingerprint`` (the champion's
    weights). Its inputs go in place whole, and its record last, naming the champion it
    belongs to (``champion``: the board's sequence, or the run's promotion time). Without
    such a lap nothing is written and a lap kept there before is taken away, so that a lap
    of another driver never stands beside a new champion. Whether a lap was put there."""

    lap = None if source_root is None else read_driver_lap(source_root, fingerprint)
    record_file = target_root / CHAMPION_LAP_RECORD
    inputs_file = target_root / CHAMPION_LAP_INPUTS
    if lap is None:
        remove_champion_lap(target_root)
        return False
    kept, inputs = lap
    record = {
        "kind": CHAMPION_LAP_KIND,
        "driver": fingerprint,
        "finish_ms": kept["finish_ms"],
        "start_variant": STANDARD_START_VARIANT,
        "inputs": CHAMPION_LAP_INPUTS,
        "seed": kept.get("seed"),
        "map_path": kept.get("map_path"),
        "member": kept.get("member"),
        "champion": champion,
        "protocol": LAP_PROTOCOL,
        "time_semantics": TIME_SEMANTICS,
    }
    try:
        current = json.loads(record_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = None
    if current == record and inputs_file.is_file():
        return True  # already there
    target_root.mkdir(parents=True, exist_ok=True)
    record_file.unlink(missing_ok=True)
    scratch = target_root / f".{CHAMPION_LAP_INPUTS}.{os.getpid()}.tmp"
    try:
        shutil.copyfile(inputs, scratch)
        replace_file(scratch, inputs_file)
    finally:
        scratch.unlink(missing_ok=True)
    atomic_json(record_file, record)
    return True


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats so status/event records stay strict JSON."""

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class _ActorDriver:
    """Deterministic (mean steering, most likely pedal) driving through one actor module."""

    def __init__(self, actor: Any) -> None:
        self.actor = actor
        self.torch = _torch()

    def act(self, observation: NDArray[np.floating[Any]]) -> Action:
        with self.torch.inference_mode():
            tensor = self.torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
            action, _ = self.actor.sample(tensor, deterministic=True)
        return Action(*(float(value) for value in action.squeeze(0).tolist()))


class ForeverTrainer:
    """One QR-SAC learner, its replay, and the protected champion it is compared against."""

    def __init__(
        self,
        *,
        config: ProjectConfig,
        settings: ForeverSettings,
        learner: SACLearner,
        replay: ReplayBuffer,
        champion_state: dict[str, Any],
        champion_record: dict[str, Any],
        counters: ForeverCounters,
        source: dict[str, Any],
        log: Callable[[str], None] = print,
        kill_blocks: Sequence[KillBlock] | None = None,
    ) -> None:
        self.config = _cpu_config(config)
        _require_supported(self.config)
        self.settings = settings
        self.learner = learner
        self.replay = replay
        # The map's kill blocks as this run drives under them; saved with the replay, so
        # that a replay driven under other blocks is never learned from again (``None``:
        # not known here, as for a live-game run, and nothing is saved or checked).
        self.kill_blocks = None if kill_blocks is None else tuple(kill_blocks)
        self.champion_state = champion_state
        self.champion_record = champion_record
        self._champion_untimed = False  # an old champion time was just dropped
        self.counters = counters
        self.source = source
        self.log = log
        self.root = settings.run_root
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = config_fingerprint(self.config)
        # A test lap that does not finish scores this run's race limit, at least 120 s; it
        # is part of the config, so it never changes within a run.
        self.nonfinish_ms = nonfinish_score_ms(self.config.episode.timeout_s)
        self.last_metrics: SACMetrics | None = None
        self.last_eval: dict[str, Any] | None = None
        self.recent_training_finishes: deque[int] = deque(maxlen=20)
        self.status_note = "idle"
        self._identity: tuple[int, int] | None = None
        self.limits = SessionLimits()
        self._limits_mtime: int | None = None
        self.session_started_monotonic: float | None = None
        self.session_started_utc: str | None = None
        self.session_start_episodes = counters.training_episodes
        self.stop_reason: str | None = None
        self.league: LeagueLink | None = None
        # With a shared learner this car only drives: its rows go to that learner and its
        # driver comes from it. Nothing is learned in this process.
        self.remote: RemoteLearnerLink | None = None
        # Set on a scouting car: its training laps each take one detour (see ``scout.py``),
        # and with a practice book most of its races start from a moment it saved.
        self.detour: Detour | None = None
        # Set on a car of a league that asks for it: some of its training laps begin with
        # pedals picked at random (see ``start_tries.py``).
        self.start_tries: StartTries | None = None
        # Set on a noise scout: each of its training races is driven by a copy of the
        # driver whose weights were changed a little for that race (see
        # ``weight_noise.py``). The driver itself, and so every test lap, is left alone.
        self.weight_noise: WeightNoise | None = None
        self._changed_driver: ChangedDriver | None = None
        self.practice: PracticeBook | None = None
        self.splits: SplitTimes | None = None
        # Updates still to come that teach only the critics, the driver held as it is: set
        # when a run starts from a source without the rows to fit its critics up front (see
        # ``seed_from_source``). Saved with the state, so a restart carries on with it.
        self.critic_warmup_left = 0
        # The champion's test laps by start variant. Only filled where a lap is exactly
        # repeatable, and emptied whenever the champion changes.
        self._champion_laps: dict[int, LapResult] = {}
        self._champion_actor = copy.deepcopy(self.learner.actor)
        self._champion_actor.load_state_dict(champion_state["actor"], strict=True)
        self._champion_actor.eval()
        for parameter in self._champion_actor.parameters():
            parameter.requires_grad_(False)

    # ----------------------------------------------------------------------------------
    # Construction and persistence
    # ----------------------------------------------------------------------------------

    @classmethod
    def open(
        cls,
        config: ProjectConfig,
        settings: ForeverSettings,
        *,
        source_path: Path | None,
        expected_source_sha256: str | None,
        alpha_multiplier: float = 1.0,
        fresh: bool = False,
        extra_observation_dim: int = 0,
        network: str | None = None,
        iqn: Any | None = None,
        log: Callable[[str], None] = print,
        ppo: Any | None = None,
        kill_blocks: Sequence[KillBlock] | None = None,
        track_record: Path | None = None,
    ) -> ForeverTrainer:
        """Resume the run in ``settings.run_root``, or seed a new one from the source, or
        (``fresh``) start a new one from an untrained learner. ``extra_observation_dim``
        is what the run's environment adds to the recipe's inputs (a gym's sight);
        ``network`` is the run's recorded network (networks.py). ``iqn`` (IQN settings)
        makes the car's driver an IQN one (algorithms/iqn.py); such a car only drives for
        its league's shared learner, so it always starts fresh. ``ppo`` (PPO settings) does
        the same for a PPO driver (algorithms/ppo.py). ``kill_blocks`` are the map's blocks
        now, and ``track_record`` the track's record file that holds them: a saved or a
        source's replay driven under other blocks is left out (``replay_blocks_verdict``)."""

        state_path = settings.run_root / STATE_FILE
        backup_path = settings.run_root / STATE_BACKUP_FILE
        if state_path.exists() or backup_path.exists():
            return cls.resume(
                config,
                settings,
                network=network,
                iqn=iqn,
                log=log,
                ppo=ppo,
                kill_blocks=kill_blocks,
                track_record=track_record,
            )
        if fresh:
            return cls.seed_fresh(
                config,
                settings,
                extra_observation_dim=extra_observation_dim,
                network=network,
                iqn=iqn,
                ppo=ppo,
                log=log,
                kill_blocks=kill_blocks,
            )
        if iqn is not None:
            raise ForeverTrainingError(
                "an IQN car starts fresh: its league's shared learner holds the driver"
            )
        if ppo is not None:
            raise ForeverTrainingError(
                "a PPO car starts fresh: its league's shared learner holds the driver"
            )
        if source_path is None:
            raise ForeverTrainingError("no saved run exists and no source checkpoint was given")
        return cls.seed_from_source(
            config,
            settings,
            source_path=source_path,
            expected_source_sha256=expected_source_sha256,
            alpha_multiplier=alpha_multiplier,
            network=network,
            log=log,
            kill_blocks=kill_blocks,
        )

    @classmethod
    def seed_from_source(
        cls,
        config: ProjectConfig,
        settings: ForeverSettings,
        *,
        source_path: Path,
        expected_source_sha256: str | None,
        alpha_multiplier: float = 1.0,
        network: str | None = None,
        log: Callable[[str], None] = print,
        kill_blocks: Sequence[KillBlock] | None = None,
    ) -> ForeverTrainer:
        """Copy the source actor and critics, re-fit the critics, and save the first state.

        Optimizers start fresh because the discount and temperature objective may differ from
        the source. The source's replay is reused when compatible so the critics can adapt
        before the car moves, and when it was driven under the map's kill blocks as they are
        now (``replay_blocks_verdict``). The actor stays frozen for the configured guard
        window. ``alpha_multiplier`` scales the source's entropy temperature, which a
        fixed-source config then keeps for the whole run.
        """

        torch = _torch()
        config = _cpu_config(config)
        _require_supported(config)
        if (settings.run_root / STATE_FILE).exists():
            raise ForeverTrainingError("refusing to seed over an existing run")
        source_path = Path(source_path)
        log(f"Checking source checkpoint {source_path} ...")
        source_sha = sha256_file(source_path)
        if expected_source_sha256 is not None and source_sha != expected_source_sha256.lower():
            raise ForeverTrainingError(
                f"source checkpoint SHA-256 {source_sha} does not match the expected "
                f"{expected_source_sha256}"
            )
        payload = load_state(source_path)
        if not isinstance(payload, dict) or not isinstance(payload.get("learner"), dict):
            raise ForeverTrainingError("source checkpoint has no learner state")
        source_learner = payload["learner"]
        observation_dim = int(source_learner["observation_dim"])
        learner = _new_learner(config, observation_dim, network)
        try:
            learner.actor.load_state_dict(source_learner["actor"], strict=True)
            learner.critic.load_state_dict(source_learner["critic"], strict=True)
            learner.target_critic.load_state_dict(source_learner["target_critic"], strict=True)
        except (KeyError, RuntimeError) as exc:
            raise ForeverTrainingError(
                "source actor/critic shapes do not match the configured QR-SAC learner"
            ) from exc
        if not math.isfinite(alpha_multiplier) or alpha_multiplier <= 0:
            raise ForeverTrainingError("alpha_multiplier must be finite and positive")
        with torch.no_grad():
            learner.log_alpha.copy_(source_learner["log_alpha"].to(learner.log_alpha.dtype))
            learner.log_alpha.add_(math.log(alpha_multiplier))
        replay = _new_replay(config, observation_dim)
        source_replay = payload.get("replay")
        allowed, said = replay_blocks_verdict(
            source_replay, kill_blocks, what="the source's replay"
        )
        if said is not None:
            log(said)
        if isinstance(source_replay, dict) and allowed:
            try:
                replay.load_state_dict(source_replay)
                log(f"Reused {replay.size} replay rows from the source checkpoint.")
            except ValueError as exc:
                replay = _new_replay(config, observation_dim)
                log(f"Source replay is not reusable ({exc}); starting with empty replay.")
        # Rows of a source trained with longer n-step returns than this recipe's would end
        # the first update with an error, and the run with it, at every start.
        too_long = replay.drop_rows_over_horizon(int(config.algorithm.n_step))
        if too_long:
            log(
                f"Left out {too_long:,} of the source's replay rows: they look further ahead "
                f"than this recipe's {config.algorithm.n_step}-step returns "
                f"({replay.size:,} rows kept)."
            )
        warmup = settings.critic_warmup_updates if replay.size >= config.replay.batch_size else 0
        # Without rows to fit them from first, the critics are fitted on this run's own
        # first rows instead, with the driver held as it is (``_train_owed_updates``). A
        # car of a league with a shared learner never learns itself, so a champion
        # packaged from one carries critics that never learned and no replay; updating
        # its good driver against them would unlearn its driving within minutes. A package
        # that says its critics were trained by such a league's learner (and holds no
        # replay on purpose) needs none of this.
        critics_from = critics_trained_by(payload)
        warmup_online = settings.critic_warmup_updates if not warmup and critics_from is None else 0
        if warmup_online:
            log(
                f"The source has too few replay rows ({replay.size:,}) to fit its critics "
                "first, and nothing says they were trained; it may come from a car of a "
                "league with a shared learner, whose critics never learned. This run's "
                f"first {warmup_online:,} updates teach only the critics, with the driver "
                "held as it is."
            )
        elif not warmup and critics_from is not None:
            log(
                f"The source's critics were trained by a league's learner ({critics_from}), "
                "so they are used as they are, with no critic warm-up."
            )
        elif not warmup:
            log(
                "Critic warm-up is off (0 updates), so the source's critics are not fitted "
                "to this run's reward and discount before the driver learns."
            )
        if warmup:
            log(f"Re-fitting critics for the new objective: {warmup} offline updates ...")
            started = time.perf_counter()
            last_q = float("nan")
            for index in range(1, warmup + 1):
                metrics = learner.critic_only_update(replay.sample(config.replay.batch_size))
                last_q = metrics.q_mean
                if index % 2000 == 0 or index == warmup:
                    log(
                        f"  critic warm-up {index}/{warmup}  q_mean={last_q:.2f}  "
                        f"{time.perf_counter() - started:.0f}s"
                    )
        if config.policy_guard is not None:
            learner.configure_reference_policy(
                learner.actor_state_cpu(), anchor_start_updates=learner.updates
            )
        champion_state = copy.deepcopy(learner.state_dict())
        champion_record = {
            "origin": "source",
            "promoted_at_utc": _now_utc(),
            "promoted_at_training_episode": 0,
            "evidence": None,
        }
        source = {
            "path": str(source_path),
            "sha256": source_sha,
            "entropy_alpha": float(learner.alpha.detach().cpu()),
            "critic_warmup_updates": warmup,
            "seeded_at_utc": _now_utc(),
        }
        if warmup_online:
            source["critic_warmup_online_updates"] = warmup_online
        trainer = cls(
            config=config,
            settings=settings,
            learner=learner,
            replay=replay,
            champion_state=champion_state,
            champion_record=champion_record,
            counters=ForeverCounters(),
            source=source,
            log=log,
            kill_blocks=kill_blocks,
        )
        trainer.critic_warmup_left = warmup_online
        trainer.save(include_replay=True)
        trainer._save_champion_actor()
        trainer._event("seeded", source=source)
        log(
            f"New run created in {settings.run_root} (entropy alpha {source['entropy_alpha']:.3g})."
        )
        return trainer

    @classmethod
    def seed_fresh(
        cls,
        config: ProjectConfig,
        settings: ForeverSettings,
        *,
        extra_observation_dim: int = 0,
        network: str | None = None,
        iqn: Any | None = None,
        log: Callable[[str], None] = print,
        ppo: Any | None = None,
        kill_blocks: Sequence[KillBlock] | None = None,
    ) -> ForeverTrainer:
        """Start a run from an untrained learner and an empty replay.

        The first champion is that untrained driver. It is replaced by the first driver
        that finishes every test lap, so until then there is nothing worth rolling back to.
        """

        config = _cpu_config(config)
        _require_supported(config)
        if (settings.run_root / STATE_FILE).exists():
            raise ForeverTrainingError("refusing to seed over an existing run")
        from tmrl_speedrun.observation_factory import make_observation_builder
        from tmrl_speedrun.progress import Centerline

        centerline = Centerline.from_csv(config.progress.centerline_path)
        observation_dim = make_observation_builder(config.observation, centerline).spec.dimension
        observation_dim += max(0, int(extra_observation_dim))
        _require_iqn_recipe(config, iqn)
        _require_ppo_recipe(config, ppo)
        learner = _new_learner(config, observation_dim, network, iqn, ppo)
        if config.policy_guard is not None:
            learner.configure_reference_policy(
                learner.actor_state_cpu(), anchor_start_updates=learner.updates
            )
        trainer = cls(
            config=config,
            settings=settings,
            learner=learner,
            replay=_new_replay(config, observation_dim),
            champion_state=copy.deepcopy(learner.state_dict()),
            champion_record={
                "origin": "fresh",
                "promoted_at_utc": _now_utc(),
                "promoted_at_training_episode": 0,
                "evidence": None,
            },
            counters=ForeverCounters(),
            source={"path": None, "fresh": True, "seeded_at_utc": _now_utc()},
            log=log,
            kill_blocks=kill_blocks,
        )
        trainer.save(include_replay=True)
        trainer._save_champion_actor()
        trainer._event("seeded", source=trainer.source)
        log(
            f"New run created in {settings.run_root}: an untrained driver with "
            f"{observation_dim} inputs."
        )
        return trainer

    @classmethod
    def resume(
        cls,
        config: ProjectConfig,
        settings: ForeverSettings,
        *,
        network: str | None = None,
        iqn: Any | None = None,
        log: Callable[[str], None] = print,
        ppo: Any | None = None,
        kill_blocks: Sequence[KillBlock] | None = None,
        track_record: Path | None = None,
    ) -> ForeverTrainer:
        _torch()  # PyTorch has to be installed before a state is read
        config = _cpu_config(config)
        _require_supported(config)
        _require_iqn_recipe(config, iqn)
        _require_ppo_recipe(config, ppo)
        state_path = settings.run_root / STATE_FILE
        backup_path = settings.run_root / STATE_BACKUP_FILE
        try:
            state = load_state(state_path)
        except (OSError, RuntimeError, EOFError, ValueError) as exc:
            if not backup_path.exists():
                raise ForeverTrainingError(f"saved run state is unreadable: {exc}") from exc
            log(f"Latest saved state is unreadable ({exc}); using the backup copy.")
            state = load_state(backup_path)
        if (
            not isinstance(state, dict)
            or state.get("kind") != TRAINER_KIND
            or state.get("schema_version") != STATE_SCHEMA_VERSION
        ):
            raise ForeverTrainingError("saved run state has an unknown format")
        if state["config_fingerprint"] != config_fingerprint(config):
            raise ForeverTrainingError(
                "the config file changed since this run started. Revert the change, or start "
                "a separate run with a different --run-name so the old one stays consistent."
            )
        try:
            recorded_timebase = parse_timebase(state.get("timebase"))
        except (TypeError, ValueError) as exc:
            raise ForeverTrainingError(f"saved run state has an invalid timebase: {exc}") from exc
        observation_dim = int(state["observation_dim"])
        saved_method = (
            state["learner"].get("method", "qrsac")
            if isinstance(state["learner"], dict)
            else "qrsac"
        )
        wanted_method = "qrsac" if iqn is None else "iqn"
        if ppo is not None:
            wanted_method = "ppo"
        if saved_method != wanted_method:
            raise ForeverTrainingError(
                f"this car's saved driver learns by {saved_method}, but its league now asks for "
                f"{wanted_method}; start a new league for the other method"
            )
        learner = _new_learner(config, observation_dim, network, iqn, ppo)
        learner.load_state_dict(state["learner"])
        replay = _new_replay(config, observation_dim)
        replay_path = settings.run_root / REPLAY_FILE
        if replay_path.exists():
            try:
                saved_replay = load_state(replay_path)
                # Not a replay whose races ended under other kill blocks than the map's now
                # (the league's note that the blocks changed clears only the champion's time).
                allowed, said = replay_blocks_verdict(
                    saved_replay,
                    kill_blocks,
                    what="the saved replay",
                    saved_file=replay_path,
                    track_record=track_record,
                )
                if said is not None:
                    log(said)
                if allowed:
                    replay.load_state_dict(saved_replay)
                del saved_replay
            except (OSError, RuntimeError, EOFError, ValueError) as exc:
                replay = _new_replay(config, observation_dim)
                log(f"Saved replay is unreadable ({exc}); continuing with empty replay.")
        counters = ForeverCounters(**state["counters"])
        trainer = cls(
            config=config,
            settings=settings,
            learner=learner,
            replay=replay,
            champion_state=state["champion"]["learner"],
            champion_record=state["champion"]["record"],
            counters=counters,
            source=state["source"],
            log=log,
            kill_blocks=kill_blocks,
        )
        trainer.recent_training_finishes.extend(state.get("recent_training_finishes", []))
        trainer.last_eval = state.get("last_eval")
        warmup_left = state.get("critic_warmup_left")
        if isinstance(warmup_left, int) and not isinstance(warmup_left, bool) and warmup_left > 0:
            trainer.critic_warmup_left = warmup_left
            log(
                f"Critic warm-up: {warmup_left:,} updates still teach only the critics before "
                "the driver learns."
            )
        if (settings.run_root / CHAMPION_UNTIMED_FILE).exists():
            trainer.champion_record = {
                key: value for key, value in trainer.champion_record.items() if key != "time_ms"
            }
            trainer.last_eval = None
            trainer._champion_untimed = True
            log(
                "The map's kill blocks changed: this car's champion has no time until its "
                "next test."
            )
        # The champion's driver file is only a copy of what the saved state holds, written
        # at a promotion. Cut off by a power cut, it would stay broken until the next one,
        # and the tools that drive or fine-tune the champion read it.
        try:
            readable = isinstance(load_state(settings.run_root / CHAMPION_ACTOR_FILE), dict)
        except Exception:  # missing, cut off, or not a saved driver at all
            readable = False
        if not readable:
            trainer._save_champion_actor()
            log(
                f"{CHAMPION_ACTOR_FILE} was missing or would not load; it is written again "
                "from the saved state."
            )
        if recorded_timebase != settings.timebase:
            # Only an explicit record_run_timebase (run.json) reaches here with a change.
            before = timebase_summary(recorded_timebase) or {"reward_dt": "legacy"}
            after = timebase_summary(settings.timebase) or {"reward_dt": "legacy"}
            log(f"Timebase changes from {before} to {after} from this session on.")
            trainer._event(
                "timebase_changed",
                previous=timebase_summary(recorded_timebase),
                current=timebase_summary(settings.timebase),
                training_episodes=counters.training_episodes,
                online_updates=counters.online_updates,
                replay_rows=replay.size,
            )
        log(
            f"Resumed run: {counters.training_episodes} training episodes, "
            f"{counters.online_updates} updates, {replay.size} replay rows, "
            f"{counters.promotions} promotions, {counters.rollbacks} rollbacks."
        )
        return trainer

    def save(self, *, include_replay: bool) -> None:
        payload = {
            "schema_version": STATE_SCHEMA_VERSION,
            "kind": TRAINER_KIND,
            "saved_at_utc": _now_utc(),
            "config_fingerprint": self.fingerprint,
            "config_summary": config_summary(self.config),
            "observation_dim": self.learner.observation_dim,
            "learner": self.learner.state_dict(),
            "champion": {"learner": self.champion_state, "record": self.champion_record},
            "counters": dataclasses.asdict(self.counters),
            "source": self.source,
            "recent_training_finishes": list(self.recent_training_finishes),
            "last_eval": self.last_eval,
            "time_semantics": TIME_SEMANTICS,
            "backward_exit_penalty": BACKWARD_EXIT_PENALTY,
        }
        # Legacy runs keep their exact historical state keys.
        if timebase := timebase_summary(self.settings.timebase):
            payload["timebase"] = timebase
        if self.critic_warmup_left > 0:  # only while one is under way, as for the timebase
            payload["critic_warmup_left"] = self.critic_warmup_left
        _atomic_torch_save(self.root / STATE_FILE, payload, backup=self.root / STATE_BACKUP_FILE)
        if self._champion_untimed:
            # The saved state no longer holds the old time, so the note has done its work.
            (self.root / CHAMPION_UNTIMED_FILE).unlink(missing_ok=True)
            self._champion_untimed = False
        if include_replay and self.remote is None:
            # The rows go to the file straight from the replay's memory (``file_state``):
            # pickled as arrays they needed about six times the replay in extra memory, too
            # much when every car of a CPU league saves at the same moment.
            saved = self.replay.file_state()
            if self.kill_blocks is not None:
                # The blocks its races ended under (``replay_blocks_verdict``); a package of
                # this run's champion carries them along (tools/package_forever_source.py).
                saved[REPLAY_BLOCKS_KEY] = [block.to_json() for block in self.kill_blocks]
            _atomic_torch_save(self.root / REPLAY_FILE, saved)

    def _champion_actor_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": 1,
            "kind": "tmrl_forever_champion_actor_v1",
            "observation_dim": self.learner.observation_dim,
            "hidden_sizes": list(self.config.algorithm.hidden_sizes),
            "pedal_modes": self.config.algorithm.pedal_modes,
            "hybrid_mode_distribution": self.config.algorithm.hybrid_mode_distribution,
            "actor": {
                key: value.detach().cpu().clone()
                for key, value in self.champion_state["actor"].items()
            },
            "record": self.champion_record,
            "time_semantics": TIME_SEMANTICS,
        }
        iqn = _iqn_settings_of(self.learner)
        if iqn is not None:
            # The recipe's sizes above do not describe this driver; tools that cannot drive
            # an IQN driver refuse it by this mark, and those that can rebuild it from these.
            payload["method"] = "iqn"
            payload["iqn_settings"] = iqn.to_json()
        ppo = _ppo_settings_of(self.learner)
        if ppo is not None:
            # A PPO driver is the recipe's QR-SAC driver network (the sizes above hold), so
            # tools that drive a QR-SAC champion drive it; the mark says how it learned.
            payload["method"] = "ppo"
            payload["ppo_settings"] = ppo.to_json()
        return payload

    def _actor_payload(self, actor_state: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        """A driver's weights in the champion actor file's format (``_champion_actor_payload``),
        so the tools that drive or fine-tune a champion can load it."""

        return {
            **self._champion_actor_payload(),
            "actor": {key: value.detach().cpu().clone() for key, value in actor_state.items()},
            "record": record,
        }

    def _save_champion_actor(self) -> None:
        _atomic_torch_save(self.root / CHAMPION_ACTOR_FILE, self._champion_actor_payload())

    # ----------------------------------------------------------------------------------
    # Live loop
    # ----------------------------------------------------------------------------------

    def run(self, environment: LiveEnvironment, *, stop_requested: Callable[[], bool]) -> str:
        """Train until a stop is accepted; always neutralize and save before returning."""

        if environment.observation_dim != self.learner.observation_dim:
            raise ForeverTrainingError(
                f"live observation has {environment.observation_dim} values but the learner "
                f"expects {self.learner.observation_dim}"
            )
        self.counters.sessions += 1
        outcome = "error"
        try:
            environment.start()
            baseline = environment.reset(
                perform_restart=False, timeout_s=self.settings.reset_timeout_s
            )
            self._identity = (baseline.frame.session_id, baseline.frame.map_uid_fingerprint)
            self.session_started_monotonic = time.monotonic()
            self.session_started_utc = _now_utc()
            self.session_start_episodes = self.counters.training_episodes
            self.stop_reason = None
            self._reload_limits()
            self._event(
                "session_start",
                replay_rows=self.replay.size,
                limits=self.limits.to_json(),
                # The legacy clock is whatever time.monotonic is on this interpreter.
                host_clocks=host_clock_info(),
                timebase=timebase_summary(self.settings.timebase),
            )
            reset = self._restart(environment, "training_start")
            while True:
                if self.counters.episodes_since_eval >= self.settings.eval_every_episodes:
                    reset = self._evaluation_cycle(environment, reset, stop_requested)
                    self._check_session_limits()
                reset = self._training_episode(environment, reset, stop_requested)
                self._check_session_limits()
        except StopRequested:
            outcome = "stopped" if self.stop_reason is None else f"stopped ({self.stop_reason})"
        except BaseException as exc:
            outcome = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            # The caller also closes the environment, which neutralizes again; a failure
            # here must not prevent the learner state from being saved.
            with contextlib.suppress(Exception):
                environment.neutral()
            if self.remote is not None:
                self.remote.flush()
                self.remote.close()
            self.save(include_replay=True)
            self.status_note = outcome
            self._write_status(running=False)
            self._event("session_end", outcome=outcome)
        return outcome

    def champion_mean_ms(self) -> float | None:
        """The champion's most recent test average (the promoted driver's after a promotion)."""

        recorded = self.champion_record.get("time_ms")
        if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
            return float(recorded)
        evidence = self.last_eval
        if not evidence:
            return None
        key = "candidate_mean_ms" if evidence.get("decision") == "promote" else "champion_mean_ms"
        value = evidence.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    def _reload_limits(self) -> None:
        path = self.root / SESSION_LIMITS_FILE
        try:
            mtime: int | None = path.stat().st_mtime_ns
        except OSError:
            mtime = None
        if mtime == self._limits_mtime:
            return
        self._limits_mtime = mtime
        limits = SessionLimits.load(path)
        if limits != self.limits:
            self.limits = limits
            self.log(f"Session limits: {limits.describe()}")

    def _check_session_limits(self) -> None:
        """Stop between episodes once a session limit (re-read live) has been reached."""

        self._reload_limits()
        limits = self.limits
        laps = self.counters.training_episodes - self.session_start_episodes
        if limits.max_training_laps is not None and laps >= limits.max_training_laps:
            self._stop_automatically(f"lap limit reached after {laps} training laps")
        if limits.max_minutes is not None and self.session_started_monotonic is not None:
            minutes = (time.monotonic() - self.session_started_monotonic) / 60
            if minutes >= limits.max_minutes:
                self._stop_automatically(f"time limit reached after {minutes:.0f} min")
        if limits.stop_below_ms is not None:
            champion = self.champion_mean_ms()
            if champion is not None and champion <= limits.stop_below_ms:
                self._stop_automatically(
                    f"champion reached {champion / 1000:.3f}s (target "
                    f"{limits.stop_below_ms / 1000:.3f}s)"
                )

    def _stop_automatically(self, reason: str) -> None:
        self.stop_reason = reason
        self.log(f"Stopping automatically: {reason}.")
        raise StopRequested

    def _restart(self, environment: LiveEnvironment, intent: str) -> ResetResult:
        reset = environment.reset(
            perform_restart=True,
            timeout_s=self.settings.reset_timeout_s,
            restart_intent=intent,
        )
        assert self._identity is not None
        change = _live_identity_change_reason(
            reset.frame,
            expected_session_id=self._identity[0],
            expected_map_uid_fingerprint=self._identity[1],
        )
        if change is not None:
            raise ForeverTrainingError(f"race restart changed the live game identity: {change}")
        return reset

    def _require_safe(self, environment: LiveEnvironment, result: EnvironmentStep) -> None:
        assert self._identity is not None
        reason = _unsafe_live_boundary_reason(
            result,
            expected_session_id=self._identity[0],
            expected_map_uid_fingerprint=self._identity[1],
        )
        if reason is not None:
            environment.neutral()
            raise ForeverTrainingError(f"unsafe live boundary: {reason}")

    def _add_rows(self, rows: list[ReplayRow]) -> None:
        if self.remote is not None:
            self.remote.send(rows)
            return
        for row in rows:
            self.replay.add(
                row.observation,
                row.action,
                row.reward,
                row.next_observation,
                row.terminated,
                row.truncated,
                row.components,
                n_steps=row.n_steps,
            )

    def _metrics_record(self) -> dict[str, Any] | None:
        """The last learning step's numbers: this car's own, or the shared learner's."""

        if self.last_metrics is not None:
            return dataclasses.asdict(self.last_metrics)
        return None if self.remote is None else self.remote.metrics

    def _take_remote_driver(self, stop_requested: Callable[[], bool] | None = None) -> None:
        """With a shared learner: drive its newest driver from here on.

        Before the first one arrives the car waits. Driving its own untrained driver
        meanwhile would fill the learner's replay with rows no car of the league drives.
        """

        remote = self.remote
        if remote is None:
            return
        if remote.sync(self.learner):
            self.counters.online_updates = remote.updates
            return
        if remote.version > 0:
            return  # nothing newer yet; keep the one it has
        self.status_note = "waiting for the shared learner"
        self._write_status(running=True)
        self.log("Waiting for the shared learner's first driver ...")
        deadline = time.monotonic() + remote.first_driver_wait_s
        while not remote.sync(self.learner):
            if stop_requested is not None and stop_requested():
                raise StopRequested
            if time.monotonic() >= deadline:
                raise ForeverTrainingError(
                    "the shared learner sent no driver within "
                    f"{remote.first_driver_wait_s:.0f} s; see learner-console.log in the "
                    "league's folder"
                )
            time.sleep(0.25)
        self.counters.online_updates = remote.updates
        self.log(f"Got the shared learner's driver (version {remote.version}).")

    def _driver_changed_for(self, race: NoiseRace) -> ChangedDriver:
        """A noise scout's driver for one race: a copy of the driver this car holds now,
        its weights changed for ``race``. The car's own driver is not touched, so what it
        saves, reports and is tested with never holds a change, and the next race's copy
        is made from the unchanged driver again."""

        assert self.weight_noise is not None
        changed = self._changed_driver
        if changed is None or changed.learner is not self.learner:
            changed = self._changed_driver = ChangedDriver(self.learner)
        changed.take(self.weight_noise, race)
        return changed

    def _train_owed_updates(self) -> None:
        if self.remote is not None:
            return
        batch_size = self.config.replay.batch_size
        if self.replay.size < batch_size:
            return
        desired = int(self.counters.training_steps * self.config.algorithm.updates_per_env_step)
        owed = desired - self.counters.online_updates
        if owed > MAX_UPDATE_BACKLOG:
            # The CPU could not keep up; drop the excess instead of stalling the controls.
            self.counters.online_updates = desired - MAX_UPDATE_BACKLOG
            owed = MAX_UPDATE_BACKLOG
        deadline = time.perf_counter() + self.settings.max_update_seconds_per_step
        while owed > 0:
            batch = self.replay.sample(batch_size)
            if self.critic_warmup_left > 0:
                # Only the critics learn (they score the driver as it is); the driver and
                # its temperature stay as they are, as in ``seed_from_source``'s warm-up.
                self.learner.critic_only_update(batch)
                self.critic_warmup_left -= 1
                if self.critic_warmup_left == 0:
                    self._critic_warmup_done()
            else:
                self.last_metrics = self.learner.update(batch)
            self.counters.online_updates += 1
            owed -= 1
            if time.perf_counter() >= deadline:
                break

    def _critic_warmup_done(self) -> None:
        """At the end of a warm-up done while driving: the champion takes the fitted
        critics. Its driver is the learner's own (nothing but the critics has learned since
        it was made champion), and a rollback must not bring back critics that never
        learned."""

        self.champion_state = copy.deepcopy(self.learner.state_dict())
        done = self.source.get("critic_warmup_online_updates")
        self.log(
            "Critic warm-up done"
            + (f" ({done:,} updates)" if isinstance(done, int) else "")
            + ": the champion keeps these critics, and the driver learns from here."
        )
        self._event("critic_warmup_done", online_updates=self.counters.online_updates)

    def _training_episode(
        self,
        environment: LiveEnvironment,
        reset: ResetResult,
        stop_requested: Callable[[], bool],
    ) -> ResetResult:
        self._take_remote_driver(stop_requested)
        # A scouting car takes most of its races up from a moment it saved earlier.
        book = self.practice
        if book is not None:
            before = book.loaded
            kept_before, missed_before = book.stuck_kept, book.stuck_missed
            driven = book.take_shared(environment)
            # The moment before where the last race got stuck, driven again and kept.
            driven += book.take_stuck(environment)
            if driven:
                # Rebuilding points drove the simulator: start afresh.
                reset = self._restart(environment, "practice points rebuilt")
            if book.loaded > before:
                self.log(
                    f"Rebuilt {book.loaded - before} promising point(s) another car wrote "
                    f"down; {len(book.promising)} held."
                )
            if book.stuck_kept > kept_before:
                self.log(
                    f"Kept the moment {STUCK_LEAD_S:g} s before where a race got stuck, to "
                    f"practise from; {len(book.stuck)} held, {book.stuck_cleared} got past "
                    "and let go so far."
                )
            if book.stuck_missed > missed_before:
                self.log(
                    "Drove a stuck race again to keep a moment before it, but it did not "
                    "repeat; nothing kept."
                )
        practised = None if book is None else book.choose()
        if practised is not None:
            reset = environment.restore_point(practised.point)  # type: ignore[attr-defined]
        # Every action of this race from its start, so that a moment of it can be rebuilt
        # by another car: a race taken up at a saved point begins with that point's.
        race_actions: list[tuple[float, float, float]] = (
            [] if practised is None else list(practised.actions)
        )
        # An IQN driver explores by its own rule; its rows stop before an exploring action
        # (Linesight), and it takes the learner's newer driver now and then during a race.
        iqn = _iqn_settings_of(self.learner)
        window = NStepWindow(
            n_step=self.config.algorithm.n_step,
            gamma=self.config.algorithm.gamma,
            component_names=REWARD_COMPONENTS,
            cut_at_exploration=iqn is not None and iqn.cut_n_steps_at_exploration,
        )
        refresh_every = 0 if iqn is None or self.remote is None else iqn.refresh_every_decisions
        # A PPO driver (algorithms/ppo.py) sends one row per decision, each with the
        # probability its driver drew it with and that driver's version, and within a race
        # it sends its rows and takes the learner's newer driver now and then: PPO learns
        # only from rows of the newest drivers.
        ppo = _ppo_settings_of(self.learner)
        if ppo is not None:
            window = NStepWindow(
                n_step=1, gamma=self.config.algorithm.gamma, component_names=REWARD_COMPONENTS
            )
            refresh_every = 0 if self.remote is None else ppo.refresh_every_decisions
        observation = reset.observation
        previous_frame = reset.frame
        charge_race_time = self.settings.timebase.reward_dt == REWARD_DT_RACE_TIME_V1
        steps = 0
        total_reward = 0.0
        started = time.perf_counter()
        detour = self.detour
        if detour is not None:
            recent = sorted(self.recent_training_finishes)
            if book is not None and not book.exploring:
                # From a promising point the driver is mostly left alone: what is practised
                # is finishing from there by its own driving.
                detour.rest()
            else:
                detour.new_lap(
                    recent[len(recent) // 2] / 1000 if recent else None,
                    from_s=max(0.0, int(reset.frame.race_time_ms) / 1000),
                    soon=practised is not None,
                )
        # Only a whole lap has a beginning to try another way.
        start_try = (
            None
            if self.start_tries is None or practised is not None
            else self.start_tries.new_lap()
        )
        # A noise scout's race is driven by a changed copy of the driver it holds now (the
        # one just taken from the learner). The copy decides every input of the race.
        noise_race: NoiseRace | None = None
        changed: ChangedDriver | None = None
        if self.weight_noise is not None:
            noise_race = self.weight_noise.race(self.counters.training_episodes + 1)
            changed = self._driver_changed_for(noise_race)
        started_at = float(reset.projection.progress_fraction) if practised is not None else 0.0
        promising_start = practised is not None and practised.promising
        explored = book is not None and book.exploring and detour is not None
        marks = LapMarks(started_at)
        # A whole lap is timed to each point of the lap; a practice race is then judged by
        # those times (see ``SplitTimes``).
        splits = self.splits
        started_s = int(reset.frame.race_time_ms) / 1000
        if splits is not None and practised is None:
            splits.start()
        # Whether, and since when, this race is clearly faster than the car's whole laps
        # are at the same point of the lap (a boost they do not take does that): it must be
        # so for some decisions in a row.
        fast_since_s: float | None = None
        fast_run = 0
        fast_run_from_s = 0.0
        while True:
            if stop_requested():
                environment.neutral()
                self._add_rows(window.flush_truncated())
                raise StopRequested
            if refresh_every and steps and steps % refresh_every == 0:
                assert self.remote is not None
                if ppo is not None:
                    self.remote.flush()  # the rows so far, before the driver changes
                self.remote.sync(self.learner)  # nothing newer, or unreachable: drive on
            # A noise race is driven by a changed copy of the driver (never with IQN, whose
            # leagues take no noise scouts).
            raw = (
                self.learner.act(observation, deterministic=False)
                if changed is None
                else changed.act(observation, deterministic=False)
            )
            greedy = iqn is None or bool(self.learner.last_greedy)
            drawn: dict[str, Any] = {}
            if ppo is not None:
                drawn = {
                    "log_prob": float(self.learner.last_log_prob),
                    "driver_version": 0 if self.remote is None else int(self.remote.version),
                    "steering_latent": float(self.learner.last_steering_latent),
                }
            requested = Action(*(float(value) for value in raw))
            if detour is not None:
                # What is driven is what is recorded, so the learner learns from the detour.
                requested = detour.apply(requested, int(previous_frame.race_time_ms) / 1000)
            if start_try is not None:
                # As with a detour: what is driven is what is recorded.
                requested = start_try.apply(requested, steps)
            result = environment.step(requested)
            race_actions.append(requested.as_tuple())
            try:
                self._require_safe(environment, result)
            except ForeverTrainingError:
                self._add_rows(window.flush_truncated())
                raise
            if charge_race_time:
                result = race_time_charged(result, previous_frame, self.config.reward)
            previous_frame = result.frame
            result = backward_exit_penalized(result, self.config.reward.stuck)
            marks.see(result)
            steps += 1
            fast_now = False
            seen = result.info.get("progress_fraction")
            if splits is not None and isinstance(seen, (int, float)):
                now_s = int(result.frame.race_time_ms) / 1000
                speed = float(result.frame.speed_mps)
                if practised is None:
                    splits.see(float(seen), now_s, speed)
                if splits.is_fast(float(seen), speed):
                    fast_run_from_s = now_s if fast_run == 0 else fast_run_from_s
                    fast_run += 1
                    fast_now = fast_run >= FAST_DECISIONS
                    if fast_now and fast_since_s is None:
                        fast_since_s = fast_run_from_s
                else:
                    fast_run = 0
            if book is not None:
                book.offer(environment, result, steps, fast=fast_now, actions=race_actions)
            self.counters.environment_steps += 1
            self.counters.training_steps += 1
            total_reward += result.reward
            step = _Step(
                observation=np.asarray(observation, dtype=np.float32),
                action=requested.as_tuple(),
                reward=float(result.reward),
                next_observation=np.asarray(result.observation, dtype=np.float32),
                terminated=bool(result.terminated),
                truncated=bool(result.truncated),
                components=dict(result.reward_components),
                greedy=greedy,
                **drawn,
            )
            observation = result.observation
            terminal = result.terminated or result.truncated
            next_reset: ResetResult | None = None
            if terminal:
                # Finish the results/new-race lifecycle before replay writes and updates.
                next_reset = self._restart(environment, result.reason or "terminal")
            self._add_rows(window.append(step))
            self._train_owed_updates()
            if next_reset is not None:
                break
        finish_ms = int(result.frame.race_time_ms) if result.reason == "finish" else None
        # What the race counts as among lap times: a whole lap its own time, a practice
        # race the time it would have had with the usual way to where it started.
        worth_ms = finish_ms
        if finish_ms is not None and practised is not None:
            worth_ms = (
                None
                if splits is None
                else splits.lap_worth_ms(started_at, started_s, finish_ms / 1000)
            )
        elif finish_ms is not None and splits is not None:
            splits.finish()
        was_fast = fast_since_s is not None
        if book is not None:
            book.end_race(
                environment,
                practised,
                fast_from_s=fast_since_s,
                finished=result.reason == "finish",
                # Not a race ended by a kill block: those end where they are put on purpose.
                stuck=result.reason in STUCK_ENDINGS and not result.info.get("kill_block"),
            )
        if self.remote is not None:
            # The rows waiting are this race's: the learner keeps a finished lap apart too,
            # and that is how a faster way found from a saved point gets learned from.
            self.remote.flush(
                finished=worth_ms is not None, lap_ms=worth_ms, practice=practised is not None
            )
        counters = self.counters
        counters.training_episodes += 1
        counters.episodes_since_eval += 1
        # A race taken up at a saved point is practice, not a lap: its time (the saved
        # moment's plus what was driven since) is not among this run's lap times.
        practice_finish_ms = finish_ms if practised is not None else None
        if practised is not None:
            finish_ms = None
        if finish_ms is not None:
            counters.training_finishes += 1
            self.recent_training_finishes.append(finish_ms)
            if (
                counters.best_training_finish_ms is None
                or finish_ms < counters.best_training_finish_ms
            ):
                counters.best_training_finish_ms = finish_ms
        progress = result.info.get("progress_fraction")
        progress = float(progress) if isinstance(progress, (int, float)) else None
        outcome = (
            f"{finish_ms / 1000:.3f}s"
            if finish_ms is not None
            else str(result.reason) + ("" if progress is None else f" at {progress:.0%}")
        )
        if practised is not None:
            outcome = f"practice from {started_at:.0%}: " + (
                outcome
                if practice_finish_ms is None
                else f"finished at {practice_finish_ms / 1000:.3f}s"
            )
        alpha = float(self.learner.alpha.detach().cpu())
        # An IQN driver's "alpha" is its chance of a random action (algorithms/iqn.py).
        randomness = "alpha" if iqn is None else "epsilon"
        if ppo is not None:
            randomness = "pedal entropy bonus"  # a PPO driver's "alpha" (algorithms/ppo.py)
        self.log(
            f"[train {counters.training_episodes}] {outcome}  steps={steps}  "
            f"reward={total_reward:.1f}  updates={counters.online_updates}  "
            f"replay={self.replay.size}  {randomness}={alpha:.3g}  "
            f"next test in {self.settings.eval_every_episodes - counters.episodes_since_eval} "
            f"episodes" + ("" if noise_race is None else f"  weight noise={noise_race.size:g}")
        )
        self._event(
            "training_episode",
            episode=counters.training_episodes,
            reason=result.reason,
            finish_time_ms=finish_ms,
            progress_fraction=(
                1.0 if finish_ms is not None or practice_finish_ms is not None else progress
            ),
            steps=steps,
            reward=total_reward,
            duration_s=time.perf_counter() - started,
            online_updates=counters.online_updates,
            metrics=self._metrics_record(),
            marks=marks.record(),
            scout=detour is not None,
            # What "stuck" hides: a kill block the car drove into, or a fall under the route
            # (otherwise a car that stopped). And where the race ended.
            **(
                {"kill_block": str(result.info["kill_block"])}
                if result.info.get("kill_block")
                else {}
            ),
            **({"fell_below_route": True} if result.info.get("fell_below_route") else {}),
            **_end_place(result),
            **({} if start_try is None else {"start_try": start_try.record()}),
            # A noise race, and the size its weights were changed by.
            **({} if noise_race is None else {"weight_noise": noise_race.size}),
            **({} if splits is None else {"fast": was_fast}),
            **(
                {}
                if practised is None
                else {
                    "practice_from": started_at,
                    "practice_finish_ms": practice_finish_ms,
                    "practice_worth_ms": worth_ms,
                    "practice_promising": promising_start,
                    "practice_explored": explored,
                }
            ),
        )
        self.status_note = "training"
        self._write_status(running=True)
        if counters.training_episodes % self.settings.save_every_episodes == 0:
            self.save(include_replay=False)
        assert next_reset is not None
        return next_reset

    def _drive_lap(
        self,
        environment: LiveEnvironment,
        reset: ResetResult,
        driver: _ActorDriver,
        role: str,
        stop_requested: Callable[[], bool],
        *,
        variant: int = 0,
    ) -> tuple[LapResult, ResetResult]:
        """Drive one deterministic lap. Start variant ``n`` waits ``n`` ticks before the
        first decision where the environment can (a gym); the lap is timed from there."""

        delayed = False
        delay_ms = 0
        if variant and _start_variants_supported(environment):
            reset = environment.delay_start(variant)  # type: ignore[attr-defined]
            delay_ms = variant * int(environment.tick_ms)  # type: ignore[attr-defined]
            delayed = True
        observation = reset.observation
        steps = 0
        # With a shared learner, a test lap from the real start that reaches the finish is
        # sent to it like a training lap that does: while finishes are rare, each one is
        # worth learning from. A lap from a later start is not sent, whatever the league's
        # method: its first ticks were driven with the controls let go, which the driver
        # never chose, and no input forced on a car goes into training. Such a lap is only
        # timed, as every test lap is.
        window: NStepWindow | None = None
        if self.remote is not None and not delayed:
            window = NStepWindow(
                n_step=self.config.algorithm.n_step,
                gamma=self.config.algorithm.gamma,
                component_names=REWARD_COMPONENTS,
            )
        if _ppo_settings_of(self.learner) is not None:
            # PPO learns only from decisions drawn from its driver, with their probability:
            # a test lap's most-likely actions are not such rows, so none are sent.
            window = None
        rows: list[ReplayRow] = []
        previous_frame = reset.frame
        charge_race_time = self.settings.timebase.reward_dt == REWARD_DT_RACE_TIME_V1
        while True:
            if stop_requested():
                environment.neutral()
                raise StopRequested
            action = driver.act(observation)
            result = environment.step(action)
            self._require_safe(environment, result)
            steps += 1
            self.counters.environment_steps += 1
            if window is not None:
                scored = (
                    race_time_charged(result, previous_frame, self.config.reward)
                    if charge_race_time
                    else result
                )
                scored = backward_exit_penalized(scored, self.config.reward.stuck)
                previous_frame = result.frame
                rows += window.append(
                    _Step(
                        observation=np.asarray(observation, dtype=np.float32),
                        action=action.as_tuple(),
                        reward=float(scored.reward),
                        next_observation=np.asarray(result.observation, dtype=np.float32),
                        terminated=bool(scored.terminated),
                        truncated=bool(scored.truncated),
                        components=dict(scored.reward_components),
                    )
                )
            observation = result.observation
            if result.terminated or result.truncated:
                finish_ms = (
                    int(result.frame.race_time_ms) - delay_ms if result.reason == "finish" else None
                )
                if not delayed and variant == STANDARD_START_VARIANT:
                    # Before the restart: the simulator gives the inputs since the reset.
                    self._keep_test_lap(environment, driver, role, finish_ms)
                next_reset = self._restart(environment, result.reason or "terminal")
                if finish_ms is not None and self.remote is not None and rows:
                    self.remote.send(rows)
                    self.remote.flush(finished=True, lap_ms=finish_ms)
                return (
                    LapResult(role, str(result.reason), steps, finish_ms, self.nonfinish_ms),
                    next_reset,
                )

    def _keep_test_lap(
        self, environment: Any, driver: _ActorDriver, role: str, finish_ms: int | None
    ) -> None:
        """Keep the inputs of a test lap the driver just drove from the real start, under the
        driver's fingerprint (``driver_lap_files``), where the simulator can give them (a gym)
        and the lap finished. Kept only when the inputs it gives finish in the lap's own
        time; written whole, the record last. A lap of this driver that did not finish now,
        or whose inputs do not give its time, takes away what was kept of it before. Only
        this, the AI's own deterministic lap, is kept: never one from a later start."""

        export = getattr(environment, "export_lap", None)
        if not callable(export) or not _start_variants_supported(environment):
            return
        try:
            fingerprint = actor_fingerprint(driver.actor.state_dict())
            record_file, inputs = driver_lap_files(self.root, fingerprint)
            record_file.unlink(missing_ok=True)  # what was kept of this driver is replaced
            if finish_ms is None:
                inputs.unlink(missing_ok=True)
                return
            scratch = self.root / f".{inputs.name}.{os.getpid()}.tmp"
            try:
                exported = export(scratch)
                if exported is None or int(exported) != int(finish_ms):
                    inputs.unlink(missing_ok=True)
                    self.log(
                        f"  [test lap] its inputs give {exported} ms, not the lap's {finish_ms} "
                        "ms: not kept"
                    )
                    return
                replace_file(scratch, inputs)
            finally:
                scratch.unlink(missing_ok=True)
            settings = getattr(environment, "settings", None)
            map_path = getattr(settings, "map_path", None)
            atomic_json(
                record_file,
                {
                    "kind": TEST_LAP_KIND,
                    "driver": fingerprint,
                    "role": role,
                    "finish_ms": int(finish_ms),
                    "start_variant": STANDARD_START_VARIANT,
                    "inputs": inputs.name,
                    "seed": getattr(settings, "seed", None),
                    "map_path": None if map_path is None else str(map_path),
                    "member": self.root.name,
                    "training_episode": self.counters.training_episodes,
                    "at_utc": _now_utc(),
                    "protocol": LAP_PROTOCOL,
                },
            )
        except Exception as exc:  # keeping a lap must never stop the training
            self.log(f"  [test lap] its inputs could not be kept: {type(exc).__name__}: {exc}")

    def _sync_champion_lap(self) -> None:
        """After a test: the champion's own lap from the real start beside it in this run's
        folder (``write_champion_lap``), or none when this car kept no lap of exactly these
        weights; and the kept laps of drivers that are neither the champion nor the one
        learning now are let go."""

        try:
            champion = actor_fingerprint(self.champion_state["actor"])
            write_champion_lap(
                self.root,
                self.root,
                champion,
                champion={"promoted_at_utc": self.champion_record.get("promoted_at_utc")},
            )
            keep = {
                path.name
                for fingerprint in (champion, actor_fingerprint(self.learner.actor.state_dict()))
                for path in driver_lap_files(self.root, fingerprint)
            }
            for path in self.root.glob(f"{TEST_LAP_PREFIX}*"):
                if path.name not in keep:
                    path.unlink(missing_ok=True)
        except Exception as exc:  # an extra file must never stop the training
            self.log(f"The champion's lap could not be kept beside it: {type(exc).__name__}: {exc}")

    def _eval_block(
        self,
        environment: LiveEnvironment,
        reset: ResetResult,
        stop_requested: Callable[[], bool],
        *,
        first_variant: int = 0,
    ) -> tuple[list[LapResult], list[LapResult], ResetResult]:
        """Each driver's laps for one test block.

        In the live game every lap differs a little by itself. A gym lap is exactly
        repeatable, so there lap ``n`` of a block uses start variant ``first_variant + n``:
        both drivers face the same set of slightly different starts, and the champion's
        lap for a variant is driven once and remembered until the champion changes.
        """

        drivers = {
            "candidate": _ActorDriver(self.learner.actor),
            "champion": _ActorDriver(self._champion_actor),
        }
        # Alternate who drives first from block to block to cancel slow session drift.
        order = (
            ("champion", "candidate")
            if (self.counters.eval_blocks % 2 == 0)
            else ("candidate", "champion")
        )
        repeatable = _start_variants_supported(environment)
        laps: dict[str, list[LapResult]] = {"candidate": [], "champion": []}
        for index in range(self.settings.eval_laps_per_side):
            variant = first_variant + index if repeatable else 0
            for role in order:
                remembered = self._champion_laps.get(variant) if role == "champion" else None
                if remembered is not None:
                    lap = remembered
                else:
                    lap, reset = self._drive_lap(
                        environment, reset, drivers[role], role, stop_requested, variant=variant
                    )
                    if role == "champion" and repeatable:
                        self._champion_laps[variant] = lap
                laps[role].append(lap)
                shown = (
                    f"{lap.finish_time_ms / 1000:.3f}s"
                    if lap.finish_time_ms is not None
                    else f"no finish ({lap.reason})"
                )
                note = f"  (start {variant})" if repeatable else ""
                self.log(f"  [test lap] {role:9s} {shown}{note}")
        self.counters.eval_blocks += 1
        return laps["candidate"], laps["champion"], reset

    def _evaluation_cycle(
        self,
        environment: LiveEnvironment,
        reset: ResetResult,
        stop_requested: Callable[[], bool],
    ) -> ResetResult:
        self.status_note = "testing candidate against champion"
        self._write_status(running=True)
        self._take_remote_driver(stop_requested)
        self.log(
            f"Testing the current driver against the champion "
            f"({self.settings.eval_laps_per_side} laps each) ..."
        )
        candidate, champion, reset = self._eval_block(environment, reset, stop_requested)
        per_block = len(candidate)
        decision = self.decide(candidate, champion, confirmation=None)
        if decision == "confirm":
            self.log("Candidate won the first test; re-testing before promotion ...")
            # In a gym the re-test uses fresh starts; repeating the same ones would only
            # repeat the same laps.
            more_candidate, more_champion, reset = self._eval_block(
                environment, reset, stop_requested, first_variant=per_block
            )
            decision = self.decide(
                candidate + more_candidate, champion + more_champion, confirmation=True
            )
            candidate += more_candidate
            champion += more_champion
        # While both drivers are still the ones that drove (a rollback or an adoption below
        # replaces them). It only keeps a file; the decision is not touched.
        self._offer_record(
            candidate[:per_block],
            champion[:per_block],
            repeatable=_start_variants_supported(environment),
        )
        candidate_mean = _mean([lap.score_ms for lap in candidate])
        champion_mean = _mean([lap.score_ms for lap in champion])
        evidence: dict[str, Any] = {
            "decision": decision,
            "candidate_ms": [lap.finish_time_ms for lap in candidate],
            "champion_ms": [lap.finish_time_ms for lap in champion],
            "candidate_mean_ms": candidate_mean,
            "champion_mean_ms": champion_mean,
            "training_episode": self.counters.training_episodes,
            "online_updates": self.counters.online_updates,
            "at_utc": _now_utc(),
            "time_semantics": TIME_SEMANTICS,
        }
        if decision == "promote":
            self._promote(evidence)
            if _start_variants_supported(environment):
                # The candidate's laps are the new champion's: laps repeat exactly, so
                # driving it again on the same starts would only give the same times.
                self._champion_laps = {
                    index: dataclasses.replace(lap, role="champion")
                    for index, lap in enumerate(candidate)
                }
        elif not self.settings.rollback_enabled:
            evidence["decision"] = "keep"
        elif decision == "rollback":
            self._rollback(evidence)
        else:
            self.counters.stale_blocks += 1
            if self.counters.stale_blocks >= self.settings.rollback_after_stale_blocks:
                evidence["decision"] = "rollback_stale"
                self._rollback(evidence)
        self.counters.episodes_since_eval = 0
        self.last_eval = evidence
        first_candidate, first_champion = candidate[:per_block], champion[:per_block]
        if self.settings.champion_timing_laps > 0 and _start_variants_supported(environment):
            # A champion's time is its average over fresh starts that no test chose it on:
            # the starts it won on flatter it (on a 7-minute race by seconds). Timed once
            # per champion; its laps are remembered like every champion lap.
            if evidence["decision"] == "promote" or not self.champion_record.get(
                "timed_on_fresh_starts"
            ):
                timing, reset = self._time_champion(environment, reset, stop_requested)
                finished = sum(1 for lap in timing if lap.finished)
                self.champion_record = {
                    **self.champion_record,
                    "time_ms": _mean([lap.score_ms for lap in timing]),
                    "timed_on_fresh_starts": True,
                    "timing_finished": finished,
                    "timing_laps": len(timing),
                    "timing_spread_ms": _standard_error([lap.score_ms for lap in timing]),
                    "finished_all": finished == len(timing),
                }
                evidence["timing_ms"] = [lap.finish_time_ms for lap in timing]
        # Otherwise a champion's time is its average over the first block's starts, the set
        # every test (and every league member) measures, whatever the re-test added.
        elif evidence["decision"] == "promote":
            self.champion_record = {
                **self.champion_record,
                "time_ms": _mean([lap.score_ms for lap in first_candidate]),
                "finished_all": all(lap.finished for lap in first_candidate),
            }
        elif all(lap.finished for lap in first_champion):
            self.champion_record = {
                **self.champion_record,
                "time_ms": _mean([lap.score_ms for lap in first_champion]),
                "finished_all": True,
            }
        self.log(
            f"Test result: candidate {candidate_mean / 1000:.3f}s vs champion "
            f"{champion_mean / 1000:.3f}s ({candidate_mean - champion_mean:+.0f} ms) -> "
            f"{evidence['decision']}"
        )
        # Publish before logging the test, so the league's board is never behind a test.
        self._league_sync(promoted=evidence["decision"] == "promote")
        self._sync_champion_lap()  # the champion as it now stands (promoted, adopted or kept)
        self._event(
            "evaluation",
            **evidence,
            # Where it is not the usual 120 s, what a lap that did not finish was scored.
            **(
                {}
                if self.nonfinish_ms == NONFINISH_SCORE_MS
                else {"nonfinish_score_ms": self.nonfinish_ms}
            ),
        )
        self.save(include_replay=False)
        self.status_note = "training"
        self._write_status(running=True)
        return reset

    def decide(
        self,
        candidate: list[LapResult],
        champion: list[LapResult],
        *,
        confirmation: bool | None,
    ) -> str:
        """Return ``promote``, ``confirm``, ``rollback`` or ``keep`` for one comparison."""

        candidate_mean = _mean([lap.score_ms for lap in candidate])
        champion_mean = _mean([lap.score_ms for lap in champion])
        delta = candidate_mean - champion_mean
        candidate_all_finished = all(lap.finished for lap in candidate)
        champion_all_finished = all(lap.finished for lap in champion)
        # A champion that cannot finish every lap is beaten by one that finishes more of
        # them: before 2026-12-04 the first champion had to finish every lap even when the
        # one it replaced finished none, and on a 10-lap map an IQN driver that finished 15
        # of 16 was never promoted (85 tests), so the hand-over threw it away.
        finishes_more = not champion_all_finished and sum(
            1 for lap in candidate if lap.finished
        ) > sum(1 for lap in champion if lap.finished)
        if confirmation:
            if finishes_more and delta < 0:
                return "promote"
            if candidate_all_finished and delta <= -self._promote_margin(candidate, champion):
                return "promote"
            return "keep"
        if (candidate_all_finished or finishes_more) and delta < 0:
            return "confirm"
        if delta > self.settings.rollback_margin_ms or (
            champion_all_finished and not candidate_all_finished
        ):
            return "rollback"
        return "keep"

    def _promote_margin(self, candidate: list[LapResult], champion: list[LapResult]) -> float:
        """How much faster a candidate must be over the whole re-test to be promoted: the
        fixed margin, plus ``promote_noise_factor`` standard errors of the start-by-start
        difference. On a 7-minute race one start's difference swings by about 6.5 s, so a
        10 ms lead over 16 starts is luck about one time in three; on a 15-second map the
        spread is tens of milliseconds and the margin hardly changes."""

        margin = float(self.settings.promote_margin_ms)
        factor = float(self.settings.promote_noise_factor)
        differences = [a.score_ms - b.score_ms for a, b in zip(candidate, champion, strict=False)]
        if factor <= 0 or len(differences) < 2:
            return margin
        mean = sum(differences) / len(differences)
        spread = math.sqrt(sum((d - mean) ** 2 for d in differences) / (len(differences) - 1))
        return max(margin, factor * spread / math.sqrt(len(differences)))

    def _time_champion(
        self,
        environment: LiveEnvironment,
        reset: ResetResult,
        stop_requested: Callable[[], bool],
    ) -> tuple[list[LapResult], ResetResult]:
        """The champion's laps on the timing starts: the ``champion_timing_laps`` starts that
        follow a test's two blocks, which no test ever chooses a driver on. Each is driven
        once and remembered with the champion's other laps."""

        driver = _ActorDriver(self._champion_actor)
        first = 2 * self.settings.eval_laps_per_side
        laps: list[LapResult] = []
        for index in range(self.settings.champion_timing_laps):
            variant = first + index
            lap = self._champion_laps.get(variant)
            if lap is None:
                lap, reset = self._drive_lap(
                    environment, reset, driver, "champion", stop_requested, variant=variant
                )
                self._champion_laps[variant] = lap
            laps.append(lap)
        finished = [lap for lap in laps if lap.finished]
        shown = (
            f"{_mean([lap.score_ms for lap in laps]) / 1000:.3f}s"
            if len(finished) == len(laps)
            else f"{len(finished)} of {len(laps)} finished"
        )
        self.log(f"  [timing] champion on {len(laps)} fresh starts: {shown}")
        return laps, reset

    def _promote(self, evidence: dict[str, Any]) -> None:
        actor_state = self.learner.actor_state_cpu()
        if self.config.policy_guard is not None:
            # Tether further learning to the new champion instead of the original source.
            freeze = self.config.policy_guard.actor_freeze_updates
            self.learner.configure_reference_policy(
                actor_state, anchor_start_updates=max(0, self.learner.updates - freeze)
            )
        self.champion_state = copy.deepcopy(self.learner.state_dict())
        self._champion_actor.load_state_dict(actor_state, strict=True)
        self._champion_laps.clear()
        self.counters.promotions += 1
        self.counters.stale_blocks = 0
        self.champion_record = {
            "origin": "promotion",
            "promoted_at_utc": _now_utc(),
            "promoted_at_training_episode": self.counters.training_episodes,
            "evidence": evidence,
        }
        self._save_champion_actor()
        self.log("New champion promoted and saved.")

    def _rollback(self, evidence: dict[str, Any]) -> None:
        if self.critic_warmup_left > 0 and self.remote is None:
            # During a critic warm-up the driver is the champion's own, unchanged: there is
            # nothing to roll back, and the champion's critics are the unfitted ones.
            self.counters.stale_blocks = 0
            self.log("No rollback during the critic warm-up: the driver has not changed.")
            return
        self.learner.load_state_dict(copy.deepcopy(self.champion_state))
        # Restoring the learner also restores its saved RNG streams; re-seed so the next
        # stretch explores differently from the stretch that was just discarded.
        seed = (self.config.experiment.seed * 1_000_003 + self.counters.rollbacks + 1) % 2**31
        random.seed(seed)
        np.random.seed(seed)
        _torch().manual_seed(seed)
        self.counters.rollbacks += 1
        self.counters.stale_blocks = 0
        self.log("Rolled the learner back to the champion (replay data kept).")

    def _league_sync(self, *, promoted: bool) -> None:
        """After a test: offer this champion to the league, or take a clearly faster one."""

        league = self.league
        if league is None:
            return
        if self.critic_warmup_left > 0 and self.remote is None:
            # The champion's critics are still the ones that never learned. Offered now,
            # they would stay on the board after this car's warm-up (only its own champion
            # takes the fitted critics), and a member that took that champion would update
            # a good driver against them. Nor is another member's champion taken in the
            # middle of it: the warm-up fits this car's critics to the driver it holds, and
            # its end makes them the champion's (``_critic_warmup_done``).
            self.log(
                f"League: this champion is neither offered nor compared until its critic "
                f"warm-up is done ({self.critic_warmup_left:,} updates left)."
            )
            return
        timed = self.champion_record.get("time_ms")
        own = float(timed) if isinstance(timed, (int, float)) else None
        record = league.board.read()
        # A time measured another way says nothing about this one.
        if record is not None and record.get("protocol") != league.protocol:
            record = None
        best = None if record is None else record.get("time_ms")
        if not isinstance(best, (int, float)):
            best = None
        if own is not None and (best is None or own < best):
            if league.board.publish(
                member=league.member,
                time_ms=own,
                learner=self.champion_state,
                actor_payload=self._champion_actor_payload(),
                protocol=league.protocol,
                # The champion's own lap from the real start goes beside it, if this car
                # kept one of exactly these weights (``write_champion_lap``).
                lap_from=self.root,
                # A champion that does not finish every lap is still the best so far, but
                # the shared learner keeps exploring until one does (``follow_champion``).
                details=_board_details(self.champion_record),
            ):
                self.log(
                    f"League: this champion ({own / 1000:.3f}s) is the fastest so far"
                    if promoted
                    else f"League: registered this champion ({own / 1000:.3f}s)"
                )
            return
        if record is None or best is None or record.get("member") == league.member:
            return
        # A champion that cannot finish every test lap yet is behind any that can.
        own_score = float(self.nonfinish_ms) if own is None else own
        if best > own_score - league.adopt_margin_ms:
            return
        state, loaded = league.board.load()
        loaded_time = loaded.get("time_ms")
        if (
            loaded.get("member") == league.member
            or loaded.get("protocol") != league.protocol
            or not isinstance(loaded_time, (int, float))
            or loaded_time > own_score - league.adopt_margin_ms
        ):
            return
        if self.remote is not None:
            # Every car already drives the one shared learner's driver: only the champion
            # this tester compares it with changes. Before 2026-12-04 the two testers kept
            # chains of their own, and one's champion 2.9 s faster over the same 16 starts
            # stayed off the board.
            self._adopt_champion(state, member=str(loaded.get("member")), record=loaded)
            return
        self._adopt(state, member=str(loaded.get("member")), time_ms=float(loaded_time))

    def _adopt_champion(
        self, state: dict[str, Any], *, member: str, record: dict[str, Any]
    ) -> None:
        """With a shared learner: test against the league's fastest champion from now on.
        The car's own driver stays the shared learner's."""

        try:
            self._champion_actor.load_state_dict(state["actor"], strict=True)
        except (KeyError, RuntimeError) as exc:
            self.log(f"League: the champion of {member} does not fit this car ({exc}).")
            return
        self.champion_state = copy.deepcopy(state)
        self._champion_laps.clear()
        self.counters.adoptions += 1
        self.counters.stale_blocks = 0
        time_ms = float(record["time_ms"])
        self.champion_record = {
            "origin": "adopted",
            "from_member": member,
            "time_ms": time_ms,
            "promoted_at_utc": _now_utc(),
            "promoted_at_training_episode": self.counters.training_episodes,
            "evidence": None,
            # Timed on the board the way this car times its own (the same protocol).
            "timed_on_fresh_starts": self.settings.champion_timing_laps > 0,
            "finished_all": bool(record.get("finished_all", True)),
            **{
                key: record[key]
                for key in ("timing_laps", "timing_spread_ms")
                if isinstance(record.get(key), (int, float))
            },
        }
        self._save_champion_actor()
        self.log(
            f"League: testing against {member}'s champion ({time_ms / 1000:.3f}s) from now on, "
            "the fastest so far"
        )

    def _offer_record(
        self,
        candidate: list[LapResult],
        champion: list[LapResult],
        *,
        repeatable: bool,
    ) -> None:
        """After a test: offer the faster driver from the standard start to the league.

        ``candidate`` and ``champion`` are the first test block's laps. The board's champion
        is chosen on the mean over every start, so the driver fastest from the real start
        could otherwise be lost. Only a finished lap from the standard start is offered,
        and only where laps are exactly repeatable (a gym), so the time is the driver's.
        Nothing here changes what the league promotes, adopts or drives; a record that
        cannot be written is only reported.
        """

        league = self.league
        board = None if league is None else league.record_board
        if league is None or board is None or not repeatable:
            return
        offers: list[tuple[int, str, Any]] = []
        for role, laps, actor in (
            ("candidate", candidate, self.learner.actor),
            ("champion", champion, self._champion_actor),
        ):
            lap = standard_start_lap(laps)
            if lap is not None and lap.finish_time_ms is not None:
                offers.append((lap.finish_time_ms, role, actor))
        if not offers:
            return
        time_ms, role, actor = min(offers, key=lambda offer: offer[0])  # a tie: the candidate
        try:
            current = board.read()
            best = None if current is None else current.get("time_ms")
            if (
                current is not None
                and same_record_protocol(current.get("protocol"), league.record_protocol)
                and isinstance(best, (int, float))
                and best <= time_ms
            ):
                # Not faster: no need to copy the weights. (A record of the first kind is
                # not replaced by a slower lap only because the board now names it apart.)
                return
            details = {
                "driver": role,
                "training_episode": self.counters.training_episodes,
                "online_updates": self.counters.online_updates,
            }
            kept = board.offer(
                member=league.member,
                time_ms=float(time_ms),
                actor_payload=self._actor_payload(actor.state_dict(), details),
                protocol=league.record_protocol,
                details=details,
            )
        except Exception as exc:  # an extra file must never stop the training
            self.log(f"League: could not keep the fastest driver from the real start ({exc}).")
            return
        if kept:
            self.log(
                f"League: fastest from the real start so far ({time_ms / 1000:.3f}s, the {role})"
            )

    def _adopt(self, state: dict[str, Any], *, member: str, time_ms: float) -> None:
        """Continue from another league member's champion, keeping this run's own replay,
        learning settings and entropy temperature. Optimizers start fresh, as when seeding."""

        torch = _torch()
        own_time = self.champion_record.get("time_ms")
        learner = _new_learner(
            self.config,
            self.learner.observation_dim,
            getattr(self.learner, "network", None),
            _iqn_settings_of(self.learner),
        )
        try:
            learner.actor.load_state_dict(state["actor"], strict=True)
            learner.critic.load_state_dict(state["critic"], strict=True)
            learner.target_critic.load_state_dict(state["target_critic"], strict=True)
        except (KeyError, RuntimeError) as exc:
            self.log(f"League: the champion of {member} does not fit this learner ({exc}).")
            return
        with torch.no_grad():
            learner.log_alpha.copy_(self.learner.log_alpha)
        if self.config.policy_guard is not None:
            learner.configure_reference_policy(
                learner.actor_state_cpu(), anchor_start_updates=learner.updates
            )
        self.learner = learner
        self.champion_state = copy.deepcopy(learner.state_dict())
        self._champion_actor.load_state_dict(self.champion_state["actor"], strict=True)
        self._champion_laps.clear()
        self.counters.adoptions += 1
        self.counters.stale_blocks = 0
        # A new learner restarts its random streams; move on like after a rollback.
        seed = (
            self.config.experiment.seed * 1_000_003
            + self.counters.rollbacks
            + 7_919 * self.counters.adoptions
        ) % 2**31
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.champion_record = {
            "origin": "adopted",
            "from_member": member,
            "time_ms": time_ms,
            "promoted_at_utc": _now_utc(),
            "promoted_at_training_episode": self.counters.training_episodes,
            "evidence": None,
        }
        self._save_champion_actor()
        previous = f"{own_time / 1000:.3f}s" if isinstance(own_time, (int, float)) else "its own"
        self.log(
            f"League: adopted the champion of {member} ({time_ms / 1000:.3f}s, was {previous})."
        )
        self._event(
            "adopted",
            from_member=member,
            time_ms=time_ms,
            previous_time_ms=own_time,
            training_episode=self.counters.training_episodes,
        )

    # ----------------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------------

    def _event(self, kind: str, **values: Any) -> None:
        record = _json_safe({"at_utc": _now_utc(), "event": kind, **values})
        with (self.root / EVENTS_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def status(self, *, running: bool) -> dict[str, Any]:
        counters = self.counters
        recent = list(self.recent_training_finishes)
        return {
            "schema_version": 1,
            "kind": "tmrl_forever_status_v1",
            "updated_at_utc": _now_utc(),
            "running": running,
            "note": self.status_note,
            "counters": dataclasses.asdict(counters),
            "training_finish_rate": (
                counters.training_finishes / counters.training_episodes
                if counters.training_episodes
                else None
            ),
            "recent_training_finish_ms": recent,
            "recent_training_mean_ms": _mean(recent) if recent else None,
            "replay_rows": self.replay.size,
            # Updates still to come that teach only the critics (``seed_from_source``).
            "critic_warmup_left": self.critic_warmup_left if self.remote is None else 0,
            "entropy_alpha": float(self.learner.alpha.detach().cpu()),
            "last_metrics": self._metrics_record(),
            "champion": self.champion_record,
            "champion_mean_ms": self.champion_mean_ms(),
            # What a test lap that does not finish scores in this run: a mean at or above
            # it holds such a lap (``run_nonfinish_score_ms`` reads it, 120 s if missing).
            "nonfinish_score_ms": self.nonfinish_ms,
            "last_evaluation": self.last_eval,
            "eval_every_episodes": self.settings.eval_every_episodes,
            "session": {
                "started_at_utc": self.session_started_utc,
                "training_laps": counters.training_episodes - self.session_start_episodes,
                "elapsed_s": (
                    None
                    if self.session_started_monotonic is None
                    else time.monotonic() - self.session_started_monotonic
                ),
                "limits": self.limits.to_json(),
                "stop_reason": self.stop_reason,
            },
            "source": self.source,
            "time_semantics": TIME_SEMANTICS,
        }

    def _write_status(self, *, running: bool) -> None:
        # The status is rewritten after every lap, so one that cannot be written because a
        # reader holds the file is skipped; it must never end the training.
        with contextlib.suppress(PermissionError):
            atomic_json(
                self.root / STATUS_FILE,
                _json_safe(self.status(running=running)),
                timeout_s=STATUS_BUSY_TIMEOUT_S if running else BUSY_TIMEOUT_S,
            )


def _start_variants_supported(environment: Any) -> bool:
    """Whether laps are exactly repeatable and can be started in several ways (a gym)."""

    return callable(getattr(environment, "delay_start", None)) and hasattr(environment, "tick_ms")


def standard_start_lap(laps: list[LapResult], *, first_variant: int = 0) -> LapResult | None:
    """The lap of one test block that was driven from the standard start, if any.

    Lap ``n`` of a block starts from variant ``first_variant + n`` (``_eval_block``). A test's
    first block begins at variant 0, so its first lap is the one from the real start; a
    re-test's block begins after the first block's starts and has none.
    """

    index = STANDARD_START_VARIANT - first_variant
    return laps[index] if 0 <= index < len(laps) else None


def _new_learner(
    config: ProjectConfig,
    observation_dim: int,
    network: str | None = None,
    iqn: Any | None = None,
    ppo: Any | None = None,
) -> Any:
    """A learner for ``config``; ``network`` is the run's recorded network (networks.py).
    With ``iqn`` (IQN settings, algorithms/iqn.py) it is an IQN driver instead: the recipe
    then only sets the inputs, reward and rows. With ``ppo`` (PPO settings,
    algorithms/ppo.py) it is the recipe's driver network learning by PPO."""

    from tmrl_speedrun.networks import learner_class

    if ppo is not None:
        from tmrl_speedrun.algorithms.ppo import PPOLearner

        if network is not None:
            raise ForeverTrainingError(
                f"a PPO driver is built of plain layers, not as a {network} network"
            )
        return PPOLearner(
            observation_dim, ppo, config.algorithm, device="cpu", seed=config.experiment.seed
        )

    if iqn is not None:
        from tmrl_speedrun.algorithms.iqn import IQNLearner

        if network is not None:
            raise ForeverTrainingError(
                f"an IQN driver is built of plain layers, not as a {network} network"
            )
        return IQNLearner(observation_dim, iqn, device="cpu", seed=config.experiment.seed)
    options: dict[str, Any] = {}
    if config.temperature_control is not None:
        options["temperature_control"] = config.temperature_control
    learner: SACLearner = learner_class(network)(
        observation_dim,
        config.algorithm,
        seed=config.experiment.seed,
        policy_guard=config.policy_guard,
        **options,
    )
    return learner


def _new_replay(config: ProjectConfig, observation_dim: int) -> ReplayBuffer:
    return ReplayBuffer(
        config.replay.capacity,
        observation_dim,
        storage_dtype=config.replay.storage_dtype,
        seed=config.experiment.seed,
    )


@dataclass(slots=True)
class StopSignal:
    """Thread-safe-enough stop flag plus an optional stop file checked at each decision."""

    stop_file: Path | None = None
    _requested: bool = field(default=False)
    reason: str | None = None

    def request(self, reason: str) -> None:
        if not self._requested:
            self.reason = reason
        self._requested = True

    def __call__(self) -> bool:
        if self._requested:
            return True
        if self.stop_file is not None and self.stop_file.exists():
            self.request("stop file")
            return True
        return False
