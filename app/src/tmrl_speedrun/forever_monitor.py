"""Read a forever-training run's status and event log for live dashboards.

This module is GUI-free so it can be tested without a display. It tails the run's
``events.jsonl`` incrementally (tolerating a partially written last line and a file that is
replaced) and re-reads ``status.json`` when it changes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tmrl_speedrun.forever_training import (
    EVENTS_FILE,
    NONFINISH_SCORE_MS,
    STATUS_FILE,
    run_nonfinish_score_ms,
)

PB_MS = 49_314  # the user's human personal best on TMRL-TRAIN
DECISION_PERIOD_S = 0.05  # every forever config decides 20 times per second of race time


@dataclass(frozen=True, slots=True)
class TrainingLap:
    episode: int
    finish_ms: int | None
    reason: str
    q_mean: float | None
    critic_loss: float | None
    steps: int | None = None
    duration_s: float | None = None  # wall-clock time the lap took, learning included
    progress: float | None = None  # how far round the lap got, 0 to 1 (1 for a finish)


@dataclass(frozen=True, slots=True)
class TestBlock:
    number: int
    training_episode: int
    decision: str
    candidate_mean_ms: float
    champion_mean_ms: float
    candidate_ms: tuple[int | None, ...]
    champion_ms: tuple[int | None, ...]
    at_s: float | None = None  # when the test ended, in seconds since 1970
    # A test lap that does not reach the finish is scored as its run's non-finish score
    # (120 s, or a longer race limit: ``forever_training.nonfinish_score_ms``), so an
    # average with such a lap in it is a ranking number, not a lap time.
    nonfinish_ms: int = NONFINISH_SCORE_MS

    @property
    def candidate_finished(self) -> bool:
        return _all_finished(self.candidate_ms, self.candidate_mean_ms, self.nonfinish_ms)

    @property
    def champion_finished(self) -> bool:
        return _all_finished(self.champion_ms, self.champion_mean_ms, self.nonfinish_ms)

    @property
    def standing_laps(self) -> tuple[int | None, ...]:
        """The test laps of the driver that is champion after this test."""

        return self.candidate_ms if self.decision == "promote" else self.champion_ms

    @property
    def standing_champion_s(self) -> float | None:
        """The champion's time after this test; ``None`` while that driver does not finish
        every test lap."""

        if self.decision == "promote":
            return self.candidate_mean_ms / 1000 if self.candidate_finished else None
        return self.champion_mean_ms / 1000 if self.champion_finished else None


def _all_finished(
    laps: tuple[int | None, ...], mean_ms: float, nonfinish_ms: int = NONFINISH_SCORE_MS
) -> bool:
    return all(lap is not None for lap in laps) and mean_ms < nonfinish_ms


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _epoch(value: Any) -> float | None:
    """An event's time ("2026-11-18T16:11:55.034326+00:00") as seconds since 1970."""

    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return int(value)


@dataclass
class RunMonitor:
    """Incrementally mirrors one run folder; call :meth:`poll` periodically."""

    run_root: Path
    laps: list[TrainingLap] = field(default_factory=list)
    tests: list[TestBlock] = field(default_factory=list)
    status: dict[str, Any] | None = None
    last_session_outcome: str | None = None
    _offset: int = 0
    _partial: bytes = b""
    _status_mtime_ns: int | None = None
    # The series a dashboard draws, extended as laps arrive: asked for every second, they
    # must not cost more the longer a run has been going.
    _derived_laps: int = 0
    _finished: list[tuple[int, float]] = field(default_factory=list)
    _metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    _rolling: dict[int, tuple[list[tuple[int, float]], float]] = field(default_factory=dict)
    _best_finish_ms: int | None = None

    def poll(self) -> bool:
        """Read anything new; return True when the visible data changed."""

        return self._poll_status() | self._poll_events()

    def _poll_status(self) -> bool:
        path = self.run_root / STATUS_FILE
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return False
        if mtime == self._status_mtime_ns:
            return False
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False  # mid-replace; try again next poll
        if not isinstance(loaded, dict):
            return False
        self._status_mtime_ns = mtime
        self.status = loaded
        return True

    def _poll_events(self) -> bool:
        path = self.run_root / EVENTS_FILE
        try:
            size = path.stat().st_size
        except OSError:
            return False
        if size < self._offset:
            self._reset_events()
        if size == self._offset:
            return False
        try:
            with path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read(size - self._offset)
        except OSError:
            return False
        self._offset += len(chunk)
        data = self._partial + chunk
        lines = data.split(b"\n")
        self._partial = lines.pop()
        changed = False
        for line in lines:
            if line.strip():
                changed |= self._ingest(line)
        return changed

    def _reset_events(self) -> None:
        self._offset = 0
        self._partial = b""
        self.laps.clear()
        self.tests.clear()
        self.last_session_outcome = None

    def _ingest(self, line: bytes) -> bool:
        try:
            event = json.loads(line)
        except ValueError:
            return False
        if not isinstance(event, dict):
            return False
        kind = event.get("event")
        if kind == "training_episode":
            episode = _optional_int(event.get("episode"))
            if episode is None:
                return False
            raw_metrics = event.get("metrics")
            metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
            self.laps.append(
                TrainingLap(
                    episode=episode,
                    finish_ms=_optional_int(event.get("finish_time_ms")),
                    reason=str(event.get("reason")),
                    q_mean=_finite(metrics.get("q_mean")),
                    critic_loss=_finite(metrics.get("critic_loss")),
                    steps=_optional_int(event.get("steps")),
                    duration_s=_finite(event.get("duration_s")),
                    progress=_finite(event.get("progress_fraction")),
                )
            )
            return True
        if kind == "evaluation":
            candidate_mean = _finite(event.get("candidate_mean_ms"))
            champion_mean = _finite(event.get("champion_mean_ms"))
            if candidate_mean is None or champion_mean is None:
                return False
            self.tests.append(
                TestBlock(
                    number=len(self.tests) + 1,
                    training_episode=_optional_int(event.get("training_episode")) or 0,
                    decision=str(event.get("decision")),
                    candidate_mean_ms=candidate_mean,
                    champion_mean_ms=champion_mean,
                    candidate_ms=tuple(
                        _optional_int(value) for value in event.get("candidate_ms") or ()
                    ),
                    champion_ms=tuple(
                        _optional_int(value) for value in event.get("champion_ms") or ()
                    ),
                    at_s=_epoch(event.get("at_utc")),
                    # The test's own word where it has one, else the run's status.
                    nonfinish_ms=run_nonfinish_score_ms(
                        event if "nonfinish_score_ms" in event else self.status
                    ),
                )
            )
            return True
        if kind == "session_end":
            self.last_session_outcome = str(event.get("outcome"))
            return True
        if kind == "session_start":
            self.last_session_outcome = None
            return True
        return False

    # ----------------------------------------------------------------------------------
    # Derived series
    # ----------------------------------------------------------------------------------

    # The lists these return are the monitor's own and grow with the run: read them, and
    # copy one before changing it.

    def _catch_up(self) -> None:
        """Take the laps that arrived since the last call into the derived series."""

        if len(self.laps) < self._derived_laps:  # the log was replaced
            self._derived_laps = 0
            self._finished = []
            self._metrics = {}
            self._rolling = {}
            self._best_finish_ms = None
        if len(self.laps) == self._derived_laps:
            return
        q_mean = self._metrics.setdefault("q_mean", [])
        critic_loss = self._metrics.setdefault("critic_loss", [])
        for lap in self.laps[self._derived_laps :]:
            if lap.finish_ms:
                self._finished.append((lap.episode, lap.finish_ms / 1000))
                if self._best_finish_ms is None or lap.finish_ms < self._best_finish_ms:
                    self._best_finish_ms = lap.finish_ms
            if lap.q_mean is not None:
                q_mean.append((lap.episode, lap.q_mean))
            if lap.critic_loss is not None:
                critic_loss.append((lap.episode, lap.critic_loss))
        self._derived_laps = len(self.laps)

    def finished_laps(self) -> list[tuple[int, float]]:
        self._catch_up()
        return self._finished

    def rolling_mean(self, window: int = 20) -> list[tuple[int, float]]:
        points = self.finished_laps()
        result, total = self._rolling.get(window, ([], 0.0))
        if len(result) > len(points):
            result, total = [], 0.0
        for index in range(len(result), len(points)):
            episode, seconds = points[index]
            total += seconds
            if index >= window:
                total -= points[index - window][1]
            result.append((episode, total / min(index + 1, window)))
        self._rolling[window] = (result, total)
        return result

    def metric_series(self, name: str) -> list[tuple[int, float]]:
        self._catch_up()
        return self._metrics.setdefault("q_mean" if name == "q_mean" else "critic_loss", [])

    def recent_finish_rate(self, window: int = 50) -> float | None:
        recent = self.laps[-window:]
        if not recent:
            return None
        return sum(1 for lap in recent if lap.finish_ms) / len(recent)

    def best_training_lap_s(self) -> float | None:
        self._catch_up()
        return None if self._best_finish_ms is None else self._best_finish_ms / 1000

    def training_speed(self, window: int = 20) -> float | None:
        """Race time driven per second of real time over the last training laps.

        1.0 is real time. A lap's wall-clock time includes its learning updates and the
        restart that follows it, so this is the speed training actually progresses at.
        """

        game_s = wall_s = 0.0
        for lap in self.laps[-window:]:
            if lap.steps and lap.duration_s and lap.duration_s > 0:
                game_s += lap.steps * DECISION_PERIOD_S
                wall_s += lap.duration_s
        return game_s / wall_s if wall_s > 0 else None

    def recent_progress(self, window: int = 20) -> tuple[float, float] | None:
        """(average, furthest) fraction of the lap reached over the last training laps."""

        values = [lap.progress for lap in self.laps[-window:] if lap.progress is not None]
        return (sum(values) / len(values), max(values)) if values else None

    def latest_champion_mean_s(self) -> float | None:
        """The champion's time, once a champion finishes every test lap."""

        return self.tests[-1].standing_champion_s if self.tests else None

    def first_champion_mean_s(self) -> float | None:
        """The time of the first champion that finished every test lap."""

        for test in self.tests:
            seconds = test.standing_champion_s
            if seconds is not None:
                return seconds
        return None

    def latest_champion_finishes(self) -> tuple[int, int] | None:
        """(test laps the champion finished, test laps driven) in the newest test."""

        if not self.tests:
            return None
        laps = self.tests[-1].standing_laps
        return sum(1 for lap in laps if lap is not None), len(laps)


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round axis ticks spanning [low, high] (1/2/2.5/5 x 10^n steps)."""

    if not (math.isfinite(low) and math.isfinite(high)) or count < 2:
        return []
    if high <= low:
        high = low + 1.0
    raw = (high - low) / (count - 1)
    magnitude = 10 ** math.floor(math.log10(raw))
    fraction = raw / magnitude
    # Round to the nearest nice step so roughly ``count`` ticks land inside the range.
    if fraction < 1.5:
        factor = 1.0
    elif fraction < 2.25:
        factor = 2.0
    elif fraction < 3.5:
        factor = 2.5
    elif fraction < 7.5:
        factor = 5.0
    else:
        factor = 10.0
    step = factor * magnitude
    first = math.floor(low / step) * step
    ticks = []
    value = first
    while value <= high + step * 1e-9:
        if value >= low - step * 1e-9:
            ticks.append(round(value, 10))
        value += step
    return ticks
