from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tmrl_speedrun.bridge.mock import MockTrackmania
from tmrl_speedrun.config import load_config
from tmrl_speedrun.environment import (
    EnvironmentStep,
    MockResearchEnvironment,
    ResetResult,
    _Pipeline,
)
from tmrl_speedrun.progress import Centerline
from tmrl_speedrun.reward import REWARD_COMPONENTS
from tmrl_speedrun.timebase import LEGACY_TIMEBASE, RACE_TIME_TIMEBASE
from tmrl_speedrun.types import Action

torch = pytest.importorskip("torch")

import tmrl_speedrun.forever_training as forever  # noqa: E402
from tmrl_speedrun.algorithms.sac import SACLearner  # noqa: E402
from tmrl_speedrun.replay import ReplayBuffer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOREVER_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-v1.toml"
PEDALS_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-speed-vnext-independent-pedals-v1.toml"
OBS_DIM = 8
STEPS_PER_LAP = 4


@pytest.fixture
def forever_config() -> Any:
    return load_config(FOREVER_CONFIG)


def _components(progress: float = 0.0) -> dict[str, float]:
    values = {name: 0.0 for name in REWARD_COMPONENTS}
    values["progress"] = progress
    return values


class ScriptedGame:
    """In-memory live game: fixed-length laps whose finish times come from a script."""

    def __init__(
        self,
        project_config: Any,
        lap_times_ms: Callable[[int], int | None],
        *,
        nonfinish_reason: str = "stuck",
    ) -> None:
        self.nonfinish_reason = nonfinish_reason
        initial = MockResearchEnvironment(project_config).reset()
        self.projection = initial.projection
        self.frame = dataclasses.replace(
            initial.frame,
            sequence=10,
            session_id=77,
            map_uid_fingerprint=101,
            received_monotonic_ns=1_000_000_000,
            race_time_ms=10,
            start_time_ms=1_000,
            spawn_status=2,
            race_state=1,
            finished=False,
            end_time_ms=0,
        )
        self.lap_times_ms = lap_times_ms
        self.lap = 0
        self.lap_steps = 0
        self.steps = 0
        self.neutral_calls = 0
        self.started = False
        self.restart_intents: list[str | None] = []
        self.rng = np.random.default_rng(5)

    @property
    def observation_dim(self) -> int:
        return OBS_DIM

    def _observation(self) -> np.ndarray:
        return self.rng.normal(size=OBS_DIM).astype(np.float32)

    def start(self) -> None:
        self.started = True

    def reset(
        self, *, perform_restart: bool, timeout_s: float, restart_intent: str | None = None
    ) -> ResetResult:
        assert timeout_s > 0
        if perform_restart:
            self.lap += 1
            self.restart_intents.append(restart_intent)
        self.lap_steps = 0
        self.frame = dataclasses.replace(
            self.frame,
            sequence=self.frame.sequence + 10,
            received_monotonic_ns=self.frame.received_monotonic_ns + 10_000_000,
            race_time_ms=10,
            start_time_ms=1_000 + 100_000 * self.lap,
            finished=False,
        )
        return ResetResult(self._observation(), self.frame, self.projection)

    def step(self, requested: Action) -> EnvironmentStep:
        self.steps += 1
        self.lap_steps += 1
        terminal = self.lap_steps == STEPS_PER_LAP
        finish_ms = self.lap_times_ms(self.lap) if terminal else None
        reason = (
            None if not terminal else ("finish" if finish_ms is not None else self.nonfinish_reason)
        )
        finished = reason == "finish"
        self.frame = dataclasses.replace(
            self.frame,
            sequence=self.frame.sequence + 1,
            received_monotonic_ns=self.frame.received_monotonic_ns + 50_000_000,
            race_time_ms=finish_ms if finished else 10 + 50 * self.lap_steps,
            finished=finished,
        )
        return EnvironmentStep(
            observation=self._observation(),
            reward=0.1,
            terminated=terminal,
            truncated=False,
            executed_action=requested,
            frame=self.frame,
            projection=self.projection,
            reward_components=_components(0.1),
            reason=reason,
            info={"needs_reset": terminal and not finished},
        )

    def neutral(self) -> None:
        self.neutral_calls += 1


def _write_source(config: Any, path: Path) -> str:
    """A small but structurally real QR-SAC learner checkpoint with replay data."""

    cpu = dataclasses.replace(config, algorithm=dataclasses.replace(config.algorithm, device="cpu"))
    learner = SACLearner(
        OBS_DIM,
        cpu.algorithm,
        seed=cpu.experiment.seed,
        policy_guard=cpu.policy_guard,
        temperature_control=cpu.temperature_control,
    )
    learner.configure_reference_policy(learner.actor_state_cpu())
    replay = ReplayBuffer(cpu.replay.capacity, OBS_DIM, seed=3)
    rng = np.random.default_rng(1)
    for _ in range(64):
        replay.add(
            rng.normal(size=OBS_DIM).astype(np.float32),
            (0.0, 1.0, 0.0),
            0.5,
            rng.normal(size=OBS_DIM).astype(np.float32),
            False,
            False,
            _components(0.5),
            n_steps=5,
        )
    torch.save(
        {"learner": learner.state_dict(), "replay": replay.state_dict(include_data=True)}, path
    )
    return forever.sha256_file(path)


def _settings(root: Path, **overrides: Any) -> forever.ForeverSettings:
    values: dict[str, Any] = {
        "run_root": root,
        "eval_every_episodes": 2,
        "eval_laps_per_side": 2,
        "critic_warmup_updates": 3,
        "save_every_episodes": 1,
    }
    values.update(overrides)
    return forever.ForeverSettings(**values)


def _seed(config: Any, tmp_path: Path, **overrides: Any) -> forever.ForeverTrainer:
    source = tmp_path / "source.pt"
    sha = _write_source(config, source)
    return forever.ForeverTrainer.open(
        config,
        _settings(tmp_path / "run", **overrides),
        source_path=source,
        expected_source_sha256=sha,
        log=lambda _message: None,
    )


def test_nstep_window_discounts_within_episode_and_drains_terminal() -> None:
    window = forever.NStepWindow(n_step=3, gamma=0.5, component_names=REWARD_COMPONENTS)
    obs = [np.full(2, index, dtype=np.float32) for index in range(5)]

    def step(index: int, *, terminal: bool = False) -> Any:
        return forever._Step(
            observation=obs[index],
            action=(0.0, 1.0, 0.0),
            reward=1.0,
            next_observation=obs[index + 1],
            terminated=terminal,
            truncated=False,
            components=_components(1.0),
        )

    assert window.append(step(0)) == []
    assert window.append(step(1)) == []
    first = window.append(step(2))
    assert len(first) == 1
    assert first[0].reward == pytest.approx(1.0 + 0.5 + 0.25)
    assert first[0].n_steps == 3 and not first[0].terminated
    np.testing.assert_array_equal(first[0].next_observation, obs[3])
    tail = window.append(step(3, terminal=True))
    assert [row.n_steps for row in tail] == [3, 2, 1]
    assert all(row.terminated for row in tail)
    assert window.pending_count == 0


def test_nstep_window_stop_flush_marks_rows_truncated() -> None:
    window = forever.NStepWindow(n_step=5, gamma=0.9, component_names=REWARD_COMPONENTS)
    for index in range(2):
        window.append(
            forever._Step(
                observation=np.zeros(2, dtype=np.float32),
                action=(0.0, 0.0, 0.0),
                reward=float(index),
                next_observation=np.ones(2, dtype=np.float32),
                terminated=False,
                truncated=False,
                components=_components(),
            )
        )
    rows = window.flush_truncated()
    assert [row.n_steps for row in rows] == [2, 1]
    assert all(row.truncated and not row.terminated for row in rows)


def test_forever_config_changes_only_the_intended_learning_settings(
    forever_config: Any,
) -> None:
    base = load_config(PEDALS_CONFIG)
    assert forever_config.algorithm.gamma == 0.995
    assert forever_config.temperature_control is not None
    assert forever_config.reward == base.reward
    assert forever_config.episode == base.episode
    assert forever_config.observation == base.observation
    assert forever_config.action == base.action
    assert forever_config.policy_guard == base.policy_guard
    assert (
        dataclasses.replace(
            forever_config.algorithm, gamma=base.algorithm.gamma, device=base.algorithm.device
        )
        == base.algorithm
    )


def _terminal(project_config: Any, reason: str) -> EnvironmentStep:
    reset = MockResearchEnvironment(project_config).reset()
    return EnvironmentStep(
        observation=reset.observation,
        reward=-0.4,
        terminated=True,
        truncated=False,
        executed_action=Action.neutral(),
        frame=reset.frame,
        projection=reset.projection,
        reward_components=_components(),
        reason=reason,
        info={"needs_reset": True},
    )


def test_backward_exit_pays_the_stuck_penalty(project_config: Any) -> None:
    penalized = forever.backward_exit_penalized(
        _terminal(project_config, "sustained_backward"), -10.0
    )
    assert penalized.reward == pytest.approx(-10.4)
    assert penalized.reward_components["stuck"] == pytest.approx(-10.0)
    other = _terminal(project_config, "respawn")
    assert forever.backward_exit_penalized(other, -10.0) is other


def lap(role: str, finish: int | None) -> forever.LapResult:
    return forever.LapResult(role, "finish" if finish else "stuck", 10, finish)


def test_decide_requires_a_confirmed_margin_and_rolls_back_clear_losses(
    forever_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    champion = [lap("champion", 54_000)] * 3
    assert trainer.decide([lap("candidate", 53_900)] * 3, champion, confirmation=None) == (
        "confirm"
    )
    assert trainer.decide([lap("candidate", 53_950)] * 3, champion, confirmation=True) == "keep"
    assert trainer.decide([lap("candidate", 53_850)] * 3, champion, confirmation=True) == (
        "promote"
    )
    assert trainer.decide([lap("candidate", 54_900)] * 3, champion, confirmation=None) == (
        "rollback"
    )
    assert trainer.decide([lap("candidate", 54_100)] * 3, champion, confirmation=None) == "keep"
    mixed = [lap("candidate", 53_000), lap("candidate", None), lap("candidate", 53_000)]
    assert trainer.decide(mixed, champion, confirmation=None) == "rollback"


def test_seed_copies_source_networks_and_refits_critics(
    forever_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    assert trainer.source["critic_warmup_updates"] == 3
    assert trainer.replay.size == 64
    assert (tmp_path / "run" / forever.STATE_FILE).exists()
    assert (tmp_path / "run" / forever.REPLAY_FILE).exists()
    assert (tmp_path / "run" / forever.CHAMPION_ACTOR_FILE).exists()
    for name, value in trainer.champion_state["actor"].items():
        torch.testing.assert_close(value, trainer.learner.actor.state_dict()[name])


def test_seed_rejects_wrong_source_hash(forever_config: Any, tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    _write_source(forever_config, source)
    with pytest.raises(forever.ForeverTrainingError, match="SHA-256"):
        forever.ForeverTrainer.open(
            forever_config,
            _settings(tmp_path / "run"),
            source_path=source,
            expected_source_sha256="0" * 64,
            log=lambda _message: None,
        )


def test_training_rolls_back_stale_candidates_and_resumes(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, rollback_after_stale_blocks=1)
    game = ScriptedGame(project_config, lambda _lap: 54_000)
    outcome = trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 2)
    assert outcome == "stopped"
    counters = trainer.counters
    assert counters.training_episodes >= 4
    assert counters.rollbacks >= 1 and counters.promotions == 0
    assert counters.online_updates > 0
    assert game.neutral_calls >= 1
    assert trainer.replay.size > 64

    resumed = forever.ForeverTrainer.open(
        forever_config,
        trainer.settings,
        source_path=None,
        expected_source_sha256=None,
        log=lambda _message: None,
    )
    assert resumed.counters == counters
    assert resumed.replay.size == trainer.replay.size
    for name, value in trainer.learner.actor.state_dict().items():
        torch.testing.assert_close(resumed.learner.actor.state_dict()[name], value)


def test_faster_candidate_is_confirmed_then_promoted(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)

    # Laps 1-2 train. Block 0 drives champion first, block 1 candidate first.
    def times(lap_number: int) -> int:
        if lap_number <= 2:
            return 55_000
        position = lap_number - 3
        block, index = divmod(position, 4)
        champion_first = block % 2 == 0
        is_champion = (index % 2 == 0) == champion_first
        return 54_000 if is_champion else 53_500

    game = ScriptedGame(project_config, times)
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 2)
    assert trainer.counters.promotions == 1
    assert trainer.champion_record["origin"] == "promotion"
    assert trainer.last_eval is not None and trainer.last_eval["decision"] == "promote"
    for name, value in trainer.learner.actor.state_dict().items():
        torch.testing.assert_close(trainer.champion_state["actor"][name], value)


def test_training_replay_charges_the_backward_exit(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, eval_every_episodes=50)
    game = ScriptedGame(project_config, lambda _lap: None, nonfinish_reason="sustained_backward")
    trainer.run(game, stop_requested=lambda: trainer.counters.training_episodes >= 2)
    stuck_column = REWARD_COMPONENTS.index("stuck")
    new_rows = trainer.replay.reward_components[64 : trainer.replay.size, stuck_column]
    assert new_rows.min() == pytest.approx(forever_config.reward.stuck)
    assert trainer.counters.training_finishes == 0


def test_resume_refuses_a_changed_config(forever_config: Any, tmp_path: Path) -> None:
    trainer = _seed(forever_config, tmp_path)
    changed = dataclasses.replace(
        forever_config, algorithm=dataclasses.replace(forever_config.algorithm, gamma=0.99)
    )
    with pytest.raises(forever.ForeverTrainingError, match="config file changed"):
        forever.ForeverTrainer.open(
            changed,
            trainer.settings,
            source_path=None,
            expected_source_sha256=None,
            log=lambda _message: None,
        )


def test_unsafe_boundary_neutralizes_saves_and_raises(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    game = ScriptedGame(project_config, lambda _lap: 54_000)
    original_step = game.step

    def drifting_step(requested: Action) -> EnvironmentStep:
        result = original_step(requested)
        if game.steps == 2:
            frame = dataclasses.replace(result.frame, map_uid_fingerprint=999)
            return dataclasses.replace(result, frame=frame)
        return result

    game.step = drifting_step  # type: ignore[method-assign]
    with pytest.raises(forever.ForeverTrainingError, match="map_changed"):
        trainer.run(game, stop_requested=lambda: False)
    assert game.neutral_calls >= 1
    status = (tmp_path / "run" / forever.STATUS_FILE).read_text(encoding="utf-8")
    assert '"running": false' in status


def test_stop_signal_honours_stop_file(tmp_path: Path) -> None:
    stop = forever.StopSignal(stop_file=tmp_path / forever.STOP_FILE)
    assert not stop()
    (tmp_path / forever.STOP_FILE).write_text("now", encoding="utf-8")
    assert stop() and stop.reason == "stop file"


def test_session_lap_limit_stops_between_episodes(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, eval_every_episodes=50)
    forever.SessionLimits(max_training_laps=3).write(
        trainer.settings.run_root / forever.SESSION_LIMITS_FILE
    )
    game = ScriptedGame(project_config, lambda _lap: 54_000)
    outcome = trainer.run(game, stop_requested=lambda: False)
    assert outcome.startswith("stopped (lap limit reached")
    assert trainer.counters.training_episodes == 3
    status = json.loads((trainer.settings.run_root / forever.STATUS_FILE).read_text())
    assert status["session"]["training_laps"] == 3
    assert status["session"]["stop_reason"].startswith("lap limit")


def test_session_limits_are_reloaded_while_training(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, eval_every_episodes=50)
    limits_path = trainer.settings.run_root / forever.SESSION_LIMITS_FILE

    def stop_requested() -> bool:
        if trainer.counters.training_episodes == 1 and not limits_path.exists():
            forever.SessionLimits(max_training_laps=2).write(limits_path)
        return trainer.counters.training_episodes > 10

    outcome = trainer.run(
        ScriptedGame(project_config, lambda _lap: 54_000), stop_requested=stop_requested
    )
    assert "lap limit" in outcome and trainer.counters.training_episodes == 2


def test_session_stops_when_champion_reaches_target_and_on_time_limit(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    limits_path = trainer.settings.run_root / forever.SESSION_LIMITS_FILE
    forever.SessionLimits(stop_below_ms=60_000).write(limits_path)
    outcome = trainer.run(
        ScriptedGame(project_config, lambda _lap: 54_000), stop_requested=lambda: False
    )
    assert "champion reached 54.000s" in outcome
    assert trainer.counters.eval_blocks == 1

    forever.SessionLimits(max_minutes=1e-6).write(limits_path)
    outcome = trainer.run(
        ScriptedGame(project_config, lambda _lap: 54_000), stop_requested=lambda: False
    )
    assert "time limit" in outcome


def test_session_limits_ignore_invalid_values(tmp_path: Path) -> None:
    path = tmp_path / "limits.json"
    path.write_text(
        json.dumps({"max_training_laps": -3, "max_minutes": "soon", "stop_below_ms": 53_000.7}),
        encoding="utf-8",
    )
    assert forever.SessionLimits.load(path) == forever.SessionLimits(stop_below_ms=53_000)
    assert forever.SessionLimits.load(tmp_path / "missing.json") == forever.SessionLimits()
    assert "until stopped" in forever.SessionLimits().describe()


def _load_trainer_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_timebase", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def _pipeline(project_config: Any) -> _Pipeline:
    return _Pipeline(project_config, Centerline.from_csv(project_config.progress.centerline_path))


def _quantized_steps(project_config: Any, count: int) -> list[tuple[Any, EnvironmentStep]]:
    """Real pipeline steps whose receive stamps tick like GetTickCount64 (15.625 ms)."""

    pipeline = _pipeline(project_config)
    game = MockTrackmania()
    true_ns = 230_939_546_321_987

    def observed(frame: Any) -> Any:
        coarse_ms = (true_ns // 15_625_000) * 15_625_000 // 1_000_000
        return dataclasses.replace(
            frame,
            protocol="v1",
            race_time_ms=frame.race_time_ms + 1_000,
            received_monotonic_ns=coarse_ms * 1_000_000,
        )

    previous = observed(game.reset())
    pipeline.reset(previous)
    steps = []
    for _ in range(count):
        true_ns += 50_000_000  # an exactly 50 ms control step
        frame = observed(game.step(Action(0.0, 1.0, 0.0)))
        steps.append((previous, pipeline.transition(frame, Action(0.0, 1.0, 0.0))))
        previous = frame
    return steps


def test_race_time_charge_replaces_the_quantized_receive_dt(project_config: Any) -> None:
    reward = project_config.reward
    legacy_dts = set()
    changed = {"time", "off_track"}
    for previous, result in _quantized_steps(project_config, 40):
        charged = forever.race_time_charged(result, previous, reward)
        legacy_dts.add(round(result.info["dt_s"], 3))
        assert charged.info["dt_s"] == pytest.approx(0.05)
        assert charged.info["received_dt_s"] == result.info["dt_s"]
        assert charged.reward_components["time"] == pytest.approx(reward.time_per_s * 0.05)
        assert all(
            charged.reward_components[name] == result.reward_components[name]
            for name in REWARD_COMPONENTS
            if name not in changed
        )
        assert charged.reward - result.reward == pytest.approx(
            sum(charged.reward_components[n] - result.reward_components[n] for n in changed)
        )
    # The same values the live collector logs show for this PC's receive clock.
    assert legacy_dts <= {0.046, 0.047, 0.062, 0.063}
    assert len(legacy_dts) >= 2


def test_race_time_charge_recomputes_the_off_track_term(project_config: Any) -> None:
    pipeline = _pipeline(project_config)
    game = MockTrackmania()
    first = dataclasses.replace(game.reset(), race_time_ms=1_000)
    pipeline.reset(first)
    frame = dataclasses.replace(
        game.step(Action(0.0, 1.0, 0.0)),
        race_time_ms=1_060,
        is_in_offzone=True,
        received_monotonic_ns=first.received_monotonic_ns + 47_000_000,
    )
    result = pipeline.transition(frame, Action(0.0, 1.0, 0.0))
    charged = forever.race_time_charged(result, first, project_config.reward)
    off_track_per_s = project_config.reward.off_track_per_s
    assert result.reward_components["off_track"] == pytest.approx(off_track_per_s * 0.047)
    assert charged.reward_components["off_track"] == pytest.approx(off_track_per_s * 0.06)


def test_race_time_charge_keeps_steps_it_cannot_pair(project_config: Any) -> None:
    ((previous, result),) = _quantized_steps(project_config, 1)
    reward = project_config.reward
    suppressed = dataclasses.replace(result, info={**result.info, "reward_suppressed": True})
    assert forever.race_time_charged(suppressed, previous, reward) is suppressed
    assert forever.race_time_charged(result, None, reward) is result
    timeout = dataclasses.replace(result, info={"needs_reset": False})
    assert forever.race_time_charged(timeout, previous, reward) is timeout
    # The pipeline did not step from this frame (a same-race rebaseline in between).
    older = dataclasses.replace(previous, race_time_ms=previous.race_time_ms - 500)
    assert forever.race_time_charged(result, older, reward) is result


class _QuantizedClockGame(ScriptedGame):
    """Steps carry the pipeline's 47 ms receive-stamp time charge for a 50 ms race step."""

    def step(self, requested: Action) -> EnvironmentStep:
        result = super().step(requested)
        components = dict(result.reward_components)
        components["time"] = -0.047
        return dataclasses.replace(
            result,
            reward=result.reward - 0.047,
            reward_components=components,
            info={**result.info, "dt_s": 0.047, "reward_suppressed": False},
        )


@pytest.mark.parametrize("timebase", [LEGACY_TIMEBASE, RACE_TIME_TIMEBASE])
def test_trainer_charges_race_time_only_when_the_run_says_so(
    forever_config: Any, project_config: Any, tmp_path: Path, timebase: Any
) -> None:
    trainer = _seed(forever_config, tmp_path, eval_every_episodes=50, timebase=timebase)
    forever.SessionLimits(max_training_laps=1).write(
        trainer.settings.run_root / forever.SESSION_LIMITS_FILE
    )
    game = _QuantizedClockGame(project_config, lambda _lap: 54_000)
    trainer.run(game, stop_requested=lambda: False)
    events = [
        json.loads(line)
        for line in (trainer.settings.run_root / forever.EVENTS_FILE).read_text().splitlines()
    ]
    episode = next(event for event in events if event["event"] == "training_episode")
    start = next(event for event in events if event["event"] == "session_start")
    assert set(start["host_clocks"]) == {"monotonic", "perf_counter"}
    time_per_s = forever_config.reward.time_per_s
    if timebase.is_legacy:
        assert start["timebase"] == {}
        assert episode["reward"] == pytest.approx(STEPS_PER_LAP * (0.1 - 0.047))
    else:
        assert start["timebase"] == {"reward_dt": "race_time_v1"}
        # The finish step jumps to the final race timer, so it keeps the pipeline's charge.
        expected = (STEPS_PER_LAP - 1) * (0.1 + time_per_s * 0.05) + (0.1 - 0.047)
        assert episode["reward"] == pytest.approx(expected)


def test_legacy_runs_keep_their_historical_run_file_and_state(
    forever_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    state = torch.load(
        trainer.settings.run_root / forever.STATE_FILE, map_location="cpu", weights_only=False
    )
    assert "timebase" not in state
    forever.write_run_config(tmp_path / "legacy", "configs/x.toml")
    run_file = json.loads((tmp_path / "legacy" / forever.RUN_FILE).read_text())
    assert set(run_file) == {"schema_version", "config", "recorded_at_utc"}
    assert forever.read_run_timebase(tmp_path / "legacy") == LEGACY_TIMEBASE
    assert forever.read_run_timebase(tmp_path / "missing") is None


def test_an_existing_run_switches_timebase_at_its_next_start(
    forever_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    root = trainer.settings.run_root
    forever.write_run_config(root, "configs/x.toml")
    assert forever.record_run_timebase(root, RACE_TIME_TIMEBASE) == LEGACY_TIMEBASE
    run_file = json.loads((root / forever.RUN_FILE).read_text())
    assert run_file["config"] == "configs/x.toml"
    assert run_file["timebase"] == {"reward_dt": "race_time_v1"}
    assert forever.read_run_timebase(root) == RACE_TIME_TIMEBASE

    def reopen(timebase: Any) -> forever.ForeverTrainer:
        return forever.ForeverTrainer.open(
            forever_config,
            dataclasses.replace(trainer.settings, timebase=timebase),
            source_path=None,
            expected_source_sha256=None,
            log=lambda _message: None,
        )

    def changes() -> list[dict[str, Any]]:
        lines = (root / forever.EVENTS_FILE).read_text().splitlines()
        return [event for event in map(json.loads, lines) if event["event"] == "timebase_changed"]

    switched = reopen(RACE_TIME_TIMEBASE)
    assert [(e["previous"], e["current"]) for e in changes()] == [
        ({}, {"reward_dt": "race_time_v1"})
    ]
    switched.save(include_replay=False)
    state = torch.load(root / forever.STATE_FILE, map_location="cpu", weights_only=False)
    assert state["timebase"] == {"reward_dt": "race_time_v1"}
    assert state["config_fingerprint"] == forever.config_fingerprint(switched.config)
    reopen(RACE_TIME_TIMEBASE)
    assert len(changes()) == 1

    assert forever.record_run_timebase(root, LEGACY_TIMEBASE) == RACE_TIME_TIMEBASE
    assert "timebase" not in json.loads((root / forever.RUN_FILE).read_text())


def test_cli_defaults_new_runs_to_race_time_and_switches_runs_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    monkeypatch.setattr(tool, "LOCK_FILE", runs / "driver.lock")
    parser = tool.build_parser()
    assert parser.parse_args(["train"]).reward_dt is None
    with pytest.raises(SystemExit):
        parser.parse_args(["train", "--reward-dt", "perf_counter"])

    assert tool.resolve_timebase(runs / "new", None) == RACE_TIME_TIMEBASE
    assert tool.resolve_timebase(runs / "new", "received_monotonic_v1") == LEGACY_TIMEBASE
    old = runs / "old"
    old.mkdir(parents=True)
    (old / forever.STATE_FILE).write_bytes(b"state from before timebases")
    assert tool.resolve_timebase(old, None) == LEGACY_TIMEBASE

    regular = runs / "v2"
    forever.write_run_config(regular, "configs/x.toml")
    assert tool.resolve_timebase(regular, None) == LEGACY_TIMEBASE
    with pytest.raises(SystemExit, match="set-timebase --run-name v2"):
        tool.resolve_timebase(regular, "race_time_v1")

    args = parser.parse_args(["set-timebase", "--run-name", "v2", "--reward-dt", "race_time_v1"])
    assert args.function(args) == 0
    assert "from its next start" in capsys.readouterr().out
    assert tool.resolve_timebase(regular, None) == RACE_TIME_TIMEBASE
    assert args.function(args) == 0
    assert "already charges" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        parser.parse_args(["set-timebase", "--run-name", "v2"])
    missing = parser.parse_args(
        ["set-timebase", "--run-name", "nope", "--reward-dt", "race_time_v1"]
    )
    with pytest.raises(SystemExit, match=r"no run\.json"):
        missing.function(missing)


def test_a_new_run_can_start_from_another_runs_champion(
    forever_config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    lines: list[str] = []
    with pytest.raises(SystemExit, match="no saved champion"):
        tool.package_source_run("first", lines.append)

    source = tmp_path / "source.pt"
    first = forever.ForeverTrainer.open(
        forever_config,
        _settings(runs / "first"),
        source_path=source,
        expected_source_sha256=_write_source(forever_config, source),
        log=lambda _message: None,
    )
    packaged, sha = tool.package_source_run("first", lines.append)
    assert packaged.parent == runs / "sources" and packaged.name.startswith("first-champion-")
    assert sha == forever.sha256_file(packaged)
    assert "Packaging the champion of run 'first'" in lines[-1]
    # The same champion is packaged once.
    assert tool.package_source_run("first", lines.append) == (packaged, sha)
    assert "already packaged" in lines[-1]

    second = forever.ForeverTrainer.open(
        forever_config,
        _settings(runs / "second"),
        source_path=packaged,
        expected_source_sha256=sha,
        log=lambda _message: None,
    )
    for name, value in first.champion_state["actor"].items():
        torch.testing.assert_close(value, second.champion_state["actor"][name])
    assert second.replay.size == first.replay.size
    assert tool.build_parser().parse_args(["train", "--source-run", "first"]).source_run == "first"


def _league_member(
    config: Any, tmp_path: Path, name: str, seed_offset: int, board: Any, **overrides: Any
) -> forever.ForeverTrainer:
    source = tmp_path / "source.pt"
    sha = forever.sha256_file(source) if source.exists() else _write_source(config, source)
    member_config = dataclasses.replace(
        config,
        experiment=dataclasses.replace(
            config.experiment, seed=config.experiment.seed + seed_offset
        ),
    )
    trainer = forever.ForeverTrainer.open(
        member_config,
        _settings(tmp_path / name),
        source_path=source,
        expected_source_sha256=sha,
        log=lambda _message: None,
        **overrides,
    )
    trainer.league = forever.LeagueLink(member=name, board=board, adopt_margin_ms=100.0)
    return trainer


def _block_times(champion_ms: int, candidate_ms: int) -> Callable[[int], int]:
    """Laps 1-2 train; test blocks alternate which driver goes first."""

    def times(lap_number: int) -> int:
        if lap_number <= 2:
            return 55_000
        block, index = divmod(lap_number - 3, 4)
        champion_first = block % 2 == 0
        return champion_ms if (index % 2 == 0) == champion_first else candidate_ms

    return times


def test_league_members_publish_and_adopt_the_fastest_champion(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard

    (tmp_path / "league").mkdir()
    board = FileChampionBoard(tmp_path / "league")

    fast = _league_member(forever_config, tmp_path, "fast", 1, board)
    fast.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: fast.counters.eval_blocks >= 2,
    )
    assert fast.counters.promotions == 1 and fast.counters.adoptions == 0
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"]) == ("fast", 53_500.0)
    assert fast.champion_mean_ms() == 53_500.0

    # A member whose champion is clearly slower continues from the league's champion,
    # with its own replay, its own entropy temperature and fresh optimizers.
    slow = _league_member(forever_config, tmp_path, "slow", 2, board, alpha_multiplier=2.0)
    own_alpha = float(slow.learner.alpha.detach())
    assert own_alpha == pytest.approx(2.0 * float(fast.learner.alpha.detach()), rel=1e-5)
    replay_rows = slow.replay.size
    slow.run(
        ScriptedGame(project_config, _block_times(54_000, 54_200)),
        stop_requested=lambda: slow.counters.eval_blocks >= 1,
    )
    assert slow.counters.adoptions == 1 and slow.counters.promotions == 0
    assert slow.champion_record["origin"] == "adopted"
    assert slow.champion_record["from_member"] == "fast"
    assert slow.champion_mean_ms() == 53_500.0
    for name, value in fast.champion_state["actor"].items():
        torch.testing.assert_close(slow.champion_state["actor"][name], value)
        torch.testing.assert_close(slow.learner.actor.state_dict()[name], value)
    assert float(slow.learner.alpha.detach()) == pytest.approx(own_alpha)
    assert slow.replay.size >= replay_rows
    events = (tmp_path / "slow" / forever.EVENTS_FILE).read_text(encoding="utf-8")
    assert '"event": "adopted"' in events and '"from_member": "fast"' in events
    assert (board.read() or {})["member"] == "fast"  # adopting publishes nothing

    # The adopted state survives a save and resume.
    resumed = forever.ForeverTrainer.resume(
        slow.config, _settings(tmp_path / "slow"), log=lambda _message: None
    )
    assert resumed.counters.adoptions == 1 and resumed.champion_mean_ms() == 53_500.0

    # Within the margin a member keeps its own champion.
    near = _league_member(forever_config, tmp_path, "near", 3, board)
    near.run(
        ScriptedGame(project_config, _block_times(53_550, 53_700)),
        stop_requested=lambda: near.counters.eval_blocks >= 1,
    )
    assert near.counters.adoptions == 0 and near.champion_record["origin"] == "source"
    assert near.champion_mean_ms() == 53_550.0

    # A faster member takes the board over; the old leader then adopts in turn.
    faster = _league_member(forever_config, tmp_path, "faster", 4, board)
    faster.run(
        ScriptedGame(project_config, _block_times(53_400, 53_100)),
        stop_requested=lambda: faster.counters.eval_blocks >= 2,
    )
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"], record["sequence"]) == ("faster", 53_100.0, 2)

    # When the map's kill blocks change, the league leaves a note in each car's folder. The
    # car's champion then has no time until its next test (so the old time is not offered
    # to the league again), and the note goes once that is saved.
    note = tmp_path / "near" / forever.CHAMPION_UNTIMED_FILE
    note.touch()
    untimed = forever.ForeverTrainer.resume(
        near.config, _settings(tmp_path / "near"), log=lambda _message: None
    )
    assert "time_ms" not in untimed.champion_record and untimed.champion_mean_ms() is None
    assert note.exists()
    untimed.save(include_replay=False)
    assert not note.exists()
    again = forever.ForeverTrainer.resume(
        near.config, _settings(tmp_path / "near"), log=lambda _message: None
    )
    assert again.champion_mean_ms() is None


def test_a_trainer_outside_a_league_never_touches_a_board(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    assert trainer.league is None
    trainer.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: trainer.counters.eval_blocks >= 2,
    )
    assert trainer.counters.promotions == 1 and trainer.counters.adoptions == 0
    assert trainer.champion_record["time_ms"] == 53_500.0


class RepeatableGame(ScriptedGame):
    """A scripted game whose laps can start late, as a headless gym's can."""

    tick_ms = 10

    def __init__(self, project_config: Any, base_times_ms: dict[int, int]) -> None:
        super().__init__(project_config, lambda lap: base_times_ms.get(lap, 55_000) + self.late_ms)
        self.late_ms = 0
        self.delays: list[int] = []
        self.finished_laps: list[int] = []

    def reset(self, **kwargs: Any) -> ResetResult:
        self.late_ms = 0
        return super().reset(**kwargs)

    def delay_start(self, ticks: int) -> ResetResult:
        assert ticks > 0 and self.lap_steps == 0
        self.delays.append(ticks)
        self.late_ms = ticks * self.tick_ms
        return ResetResult(self._observation(), self.frame, self.projection)

    def step(self, requested: Action) -> EnvironmentStep:
        result = super().step(requested)
        if result.reason == "finish":
            self.finished_laps.append(self.lap)
        return result


def test_repeatable_laps_are_tested_from_several_starts(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)  # two test laps per driver
    lines: list[str] = []
    trainer.log = lines.append
    game = RepeatableGame(
        project_config,
        {
            # Test 1 (champion first): start 0, then start 1.
            3: 54_000, 4: 53_900, 5: 54_200, 6: 54_000,
            # The candidate led, so the re-test uses fresh starts 2 and 3 (candidate first).
            7: 54_100, 8: 54_050, 9: 53_800, 10: 54_150,
            # Test 2 against the new champion: its laps on starts 0 and 1 are the ones it
            # drove as the candidate (laps repeat exactly), so only the candidate drives.
            13: 54_300, 14: 54_300,
            # Test 3: the same; only the candidate drives.
            17: 54_250, 18: 54_350,
        },
    )  # fmt: skip
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 4)

    events = [
        json.loads(line)
        for line in (tmp_path / "run" / forever.EVENTS_FILE).read_text().splitlines()
    ]
    tests = [event for event in events if event["event"] == "evaluation"]
    assert [test["decision"] for test in tests] == ["promote", "keep", "keep"]
    # Both drivers faced starts 0-1, then 2-3; each lap is timed from its own start.
    assert game.delays == [1, 1, 2, 2, 3, 3, 1, 1]
    assert tests[0]["candidate_ms"] == [53_900, 54_000, 54_100, 53_800]
    assert tests[0]["champion_ms"] == [54_000, 54_200, 54_050, 54_150]
    assert tests[0]["candidate_mean_ms"] == 53_950 and tests[0]["champion_mean_ms"] == 54_100
    # The champion's time is its average over the first block's starts.
    assert trainer.counters.promotions == 1
    assert trainer.champion_record["time_ms"] == pytest.approx(53_950.0)
    assert tests[1]["champion_ms"] == [53_900, 54_000]
    assert tests[1]["candidate_ms"] == [54_300, 54_300]
    # Tests 2 and 3 reused the champion's laps: 18 laps were driven, not 22.
    assert tests[2]["champion_ms"] == [53_900, 54_000]
    assert tests[2]["candidate_ms"] == [54_250, 54_350]
    assert game.finished_laps == list(range(1, 19))
    assert any("(start 1)" in line for line in lines)


def test_a_new_champion_is_timed_on_fresh_starts_no_test_chose_it_on(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, champion_timing_laps=2)
    game = RepeatableGame(
        project_config,
        {
            # Test 1 (champion first): starts 0 and 1; the candidate leads.
            3: 54_000, 4: 53_900, 5: 54_200, 6: 54_000,
            # Re-test on starts 2 and 3 (candidate first): promoted.
            7: 54_100, 8: 54_050, 9: 53_800, 10: 54_150,
            # The new champion alone on the timing starts 4 and 5.
            11: 54_400, 12: 54_600,
        },
    )  # fmt: skip
    trainer.run(game, stop_requested=lambda: len(game.finished_laps) >= 12)

    events = [
        json.loads(line)
        for line in (tmp_path / "run" / forever.EVENTS_FILE).read_text().splitlines()
    ]
    tests = [event for event in events if event["event"] == "evaluation"]
    assert tests[0]["decision"] == "promote"
    assert tests[0]["timing_ms"] == [54_400, 54_600]
    assert game.delays[-2:] == [4, 5]
    # Its time is the fresh starts' average, not the 53,950 ms of the starts it won on.
    assert trainer.champion_record["time_ms"] == pytest.approx(54_500.0)
    assert trainer.champion_record["timed_on_fresh_starts"] is True
    assert trainer.champion_record["finished_all"] is True


def test_a_champion_that_finishes_more_laps_replaces_one_that_finishes_none(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard
    from tmrl_speedrun.shared_learner import CHAMPION_RECORD_FILE, champion_finishes_all

    (tmp_path / "league").mkdir()
    board = FileChampionBoard(tmp_path / "league")
    trainer = _league_member(forever_config, tmp_path, "m01", 1, board)
    script = {
        # Test 1 (champion first): the champion finishes nothing, the candidate one of two.
        3: None, 4: 54_000, 5: None, 6: None,
        # Re-test (candidate first): the candidate finishes one more, the champion none.
        7: 54_500, 8: None, 9: None, 10: None,
    }  # fmt: skip
    game = ScriptedGame(project_config, lambda lap: script.get(lap, 55_000))
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 2)

    assert trainer.counters.promotions == 1  # before 2026-12-04: never, it missed laps
    assert trainer.champion_record["finished_all"] is False
    record = board.read()
    assert record is not None and record["finished_all"] is False
    # The shared learner keeps exploring until a champion finishes every lap.
    assert not champion_finishes_all(tmp_path / "league" / CHAMPION_RECORD_FILE)


def test_a_re_test_must_win_by_more_than_the_start_to_start_noise(
    forever_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, promote_margin_ms=10.0, promote_noise_factor=1.0)

    def laps(*times: int) -> list[Any]:
        return [forever.LapResult("x", "finish", 10, ms) for ms in times]

    champion = laps(430_000, 430_000, 430_000, 430_000)
    # A 7-minute race: 300 ms ahead on average, but each start swings by seconds.
    noisy = laps(424_000, 436_000, 425_000, 433_800)
    assert trainer._promote_margin(noisy, champion) > 2_000
    assert trainer.decide(noisy, champion, confirmation=True) == "keep"
    # Steadily ahead by 300 ms on every start: promoted.
    steady = laps(429_700, 429_690, 429_710, 429_700)
    assert trainer.decide(steady, champion, confirmation=True) == "promote"
    # Without the noise factor the fixed margin alone decides, as before.
    (tmp_path / "plain").mkdir()
    plain = _seed(forever_config, tmp_path / "plain", promote_margin_ms=10.0)
    assert plain.decide(noisy, champion, confirmation=True) == "promote"


def test_a_tester_of_a_shared_learner_tests_against_the_leagues_fastest_champion(
    forever_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard

    (tmp_path / "league").mkdir()
    board = FileChampionBoard(tmp_path / "league")
    fast = _league_member(forever_config, tmp_path, "m01", 1, board)
    with torch.no_grad():
        for parameter in fast._champion_actor.parameters():
            parameter.add_(0.25)
    fast.champion_state = {
        **fast.champion_state,
        "actor": {k: v.clone() for k, v in fast._champion_actor.state_dict().items()},
    }
    fast.champion_record = {"time_ms": 53_000.0, "finished_all": True}
    fast._league_sync(promoted=True)

    slow = _league_member(forever_config, tmp_path, "m02", 2, board)
    slow.champion_record = {"time_ms": 54_000.0, "finished_all": True}
    slow.remote = object()  # its driver is a shared learner's
    driver_before = {k: v.clone() for k, v in slow.learner.actor.state_dict().items()}
    slow._league_sync(promoted=False)

    assert slow.counters.adoptions == 1
    assert slow.champion_record["origin"] == "adopted"
    assert slow.champion_record["time_ms"] == 53_000.0
    for key, value in fast._champion_actor.state_dict().items():
        assert torch.equal(slow._champion_actor.state_dict()[key], value)
    # The car's own driver is still the shared learner's, untouched.
    for key, value in driver_before.items():
        assert torch.equal(slow.learner.actor.state_dict()[key], value)


def test_league_members_only_compare_times_measured_the_same_way(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard

    (tmp_path / "league").mkdir()
    board = FileChampionBoard(tmp_path / "league")
    old = _league_member(forever_config, tmp_path, "old", 1, board)
    old.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: old.counters.eval_blocks >= 2,
    )
    assert (board.read() or {})["time_ms"] == 53_500.0

    # A member that averages over more starts neither adopts that time nor defers to it.
    new = _league_member(forever_config, tmp_path, "new", 2, board)
    assert new.league is not None
    new.league = dataclasses.replace(new.league, protocol="start_variants_v1x5")
    new.run(
        ScriptedGame(project_config, _block_times(54_000, 54_200)),
        stop_requested=lambda: new.counters.eval_blocks >= 1,
    )
    assert new.counters.adoptions == 0
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"], record["protocol"]) == (
        "new", 54_000.0, "start_variants_v1x5",
    )  # fmt: skip


def test_a_fresh_run_starts_from_an_untrained_driver(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-big-b.toml")
    config = dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
    )
    lines: list[str] = []
    trainer = forever.ForeverTrainer.open(
        config,
        _settings(tmp_path / "fresh", rollback_enabled=False),
        source_path=None,
        expected_source_sha256=None,
        fresh=True,
        log=lines.append,
    )
    # 9 look-ahead points instead of 4: 15 more values per frame, two frames of history.
    assert trainer.learner.observation_dim == 136
    assert trainer.replay.size == 0 and trainer.counters.training_episodes == 0
    assert trainer.champion_record["origin"] == "fresh"
    assert trainer.source == {
        "path": None, "fresh": True, "seeded_at_utc": trainer.source["seeded_at_utc"],
    }  # fmt: skip
    assert trainer.champion_mean_ms() is None
    assert trainer.config.policy_guard is None and trainer.config.temperature_control is None
    assert (tmp_path / "fresh" / forever.STATE_FILE).exists()
    assert (tmp_path / "fresh" / forever.CHAMPION_ACTOR_FILE).exists()
    assert "an untrained driver with 136 inputs" in lines[-1]
    # Starting again resumes the same run; a source is still required without --fresh.
    again = forever.ForeverTrainer.open(
        config, _settings(tmp_path / "fresh"), source_path=None, expected_source_sha256=None,
        fresh=True, log=lines.append,
    )  # fmt: skip
    assert again.champion_record["origin"] == "fresh"
    with pytest.raises(forever.ForeverTrainingError, match="no source checkpoint"):
        forever.ForeverTrainer.open(
            config, _settings(tmp_path / "other"), source_path=None, expected_source_sha256=None
        )


def test_free_learning_never_rolls_back(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path, rollback_enabled=False)
    before = {name: value.clone() for name, value in trainer.champion_state["actor"].items()}
    # Two training laps, then a four-lap test whose first driver alternates. The candidate
    # loses every test by two seconds, far beyond the rollback margin.
    times: dict[int, int] = {}
    lap_number = 1
    for block in range(5):
        lap_number += 2
        order = ("champion", "candidate") if block % 2 == 0 else ("candidate", "champion")
        for role in order * 2:
            times[lap_number] = 54_000 if role == "champion" else 56_000
            lap_number += 1
    trainer.run(
        ScriptedGame(project_config, lambda lap: times.get(lap, 55_000)),
        stop_requested=lambda: trainer.counters.eval_blocks >= 5,
    )
    assert trainer.counters.rollbacks == 0 and trainer.counters.stale_blocks == 0
    assert trainer.counters.promotions == 0
    events = (tmp_path / "run" / forever.EVENTS_FILE).read_text(encoding="utf-8")
    assert '"decision": "keep"' in events and "rollback" not in events
    for name, value in before.items():
        torch.testing.assert_close(trainer.champion_state["actor"][name], value)
    # ... but a faster driver is still promoted.
    (tmp_path / "w").mkdir()
    winner = _seed(forever_config, tmp_path / "w", rollback_enabled=False)
    winner.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: winner.counters.eval_blocks >= 2,
    )
    assert winner.counters.promotions == 1


def test_a_member_that_cannot_finish_yet_adopts_the_leagues_champion(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard

    (tmp_path / "league").mkdir()
    board = FileChampionBoard(tmp_path / "league")
    leader = _league_member(forever_config, tmp_path, "leader", 1, board)
    leader.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: leader.counters.eval_blocks >= 2,
    )
    assert (board.read() or {})["member"] == "leader"

    # Neither of this member's drivers finishes a test lap, so it has no time of its own.
    learner = _league_member(forever_config, tmp_path, "learner", 2, board)
    learner.settings = dataclasses.replace(learner.settings, rollback_enabled=False)
    learner.run(
        ScriptedGame(project_config, lambda lap: 55_000 if lap <= 2 else None),
        stop_requested=lambda: learner.counters.eval_blocks >= 1,
    )
    assert learner.counters.adoptions == 1
    assert learner.champion_record["from_member"] == "leader"
    assert learner.champion_mean_ms() == 53_500.0

    # With an empty board such a member just keeps learning.
    (tmp_path / "empty").mkdir()
    alone = _league_member(
        forever_config, tmp_path, "alone", 3, FileChampionBoard(tmp_path / "empty")
    )
    alone.run(
        ScriptedGame(project_config, lambda lap: 55_000 if lap <= 2 else None),
        stop_requested=lambda: alone.counters.eval_blocks >= 1,
    )
    assert alone.counters.adoptions == 0
    assert FileChampionBoard(tmp_path / "empty").read() is None


def test_a_car_with_a_shared_learner_only_drives(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    import io
    import time

    from tmrl_speedrun.shared_learner import LearnerServer, RemoteLearnerLink, read_chunk

    trainer = _seed(forever_config, tmp_path)
    replay_before = trainer.replay.size
    own_driver = [parameter.clone() for parameter in trainer.learner.actor.parameters()]
    # The shared learner has a driver out already: the car takes it before its first lap.
    shared = SACLearner(
        OBS_DIM, trainer.config.algorithm, seed=trainer.config.experiment.seed,
        policy_guard=trainer.config.policy_guard,
        temperature_control=trainer.config.temperature_control,
    )  # fmt: skip
    with torch.no_grad():
        for parameter in shared.actor.parameters():
            parameter.add_(0.25)
    packed = io.BytesIO()
    torch.save(
        {
            "version": 1, "actor": shared.actor.state_dict(), "log_alpha": -2.0, "updates": 400,
            "metrics": {"q_mean": 12.5, "critic_loss": 0.03},
        },
        packed,
    )  # fmt: skip
    server = LearnerServer()
    try:
        server.set_actor(1, packed.getvalue())
        address = (server.host, server.port)
        trainer.remote = RemoteLearnerLink(tmp_path / "league", "league-m01", address=address)
        trainer.run(
            ScriptedGame(project_config, lambda lap: 55_000),
            stop_requested=lambda: trainer.counters.training_episodes >= 2,
        )
        assert trainer.counters.training_episodes == 2
        # Nothing was learned or stored here ...
        assert trainer.replay.size == replay_before
        assert trainer.counters.online_updates == 400  # the shared learner's count, shown
        # Its laps carry the learner's numbers, so the panel's critic charts have data.
        laps = [
            json.loads(line)
            for line in (tmp_path / "run" / forever.EVENTS_FILE).read_text("utf-8").splitlines()
            if '"training_episode"' in line
        ]
        assert [lap["metrics"] for lap in laps] == [{"q_mean": 12.5, "critic_loss": 0.03}] * 2
        # ... the rows went to the learner, one chunk per lap ...
        deadline = time.monotonic() + 5.0
        while len(server._chunks) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        rows = [read_chunk(chunk) for chunk, _finished in server.take_chunks()]
        assert [len(chunk["rewards"]) for chunk in rows] == [STEPS_PER_LAP, STEPS_PER_LAP]
        assert rows[0]["observations"].shape == (STEPS_PER_LAP, OBS_DIM)
        # Each row looks ahead to the end of this short lap, as in the car's own replay.
        assert rows[0]["n_steps"].tolist() == [4, 3, 2, 1] and rows[0]["terminated"].all()
        assert trainer.remote.rows_sent == 2 * STEPS_PER_LAP
        # ... and the car drives the learner's driver, not its own.
        for ours, theirs, before in zip(
            trainer.learner.actor.parameters(), shared.actor.parameters(), own_driver, strict=True
        ):
            assert torch.equal(ours, theirs) and not torch.equal(ours, before)
        assert float(trainer.learner.log_alpha) == pytest.approx(-2.0)

        # A stop in the middle of a lap still sends the rows driven so far.
        (tmp_path / "second").mkdir()
        stopper = _seed(forever_config, tmp_path / "second")
        stopper.remote = RemoteLearnerLink(tmp_path / "other", "league-m02", address=address)
        game = ScriptedGame(project_config, lambda lap: 55_000)
        stopper.run(game, stop_requested=lambda: game.steps >= STEPS_PER_LAP + 2)
        assert stopper.remote.rows_sent == STEPS_PER_LAP + 2
    finally:
        server.close()


class _KeptRemote:
    """Stands in for a car's link to its shared learner and keeps what it is given."""

    def __init__(self) -> None:
        self.rows: list[Any] = []
        self.flushes: list[tuple[bool, int | None]] = []

    def send(self, rows: Any) -> None:
        self.rows += list(rows)

    def flush(
        self, *, finished: bool = False, lap_ms: int | None = None, practice: bool = False
    ) -> bool:
        self.flushes.append((finished, lap_ms))
        return True


def test_only_a_test_lap_from_the_real_start_is_sent_to_the_shared_learner(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    remote = _KeptRemote()
    trainer.remote = remote  # type: ignore[assignment]
    game = RepeatableGame(project_config, {})  # every lap 55.000 s from its own start
    reset = game.reset(perform_restart=False, timeout_s=1.0)
    trainer._identity = (reset.frame.session_id, reset.frame.map_uid_fingerprint)
    driver = forever._ActorDriver(trainer.learner.actor)

    # Start variant 0 is the race's real start: the finished lap goes to the learner.
    lap, reset = trainer._drive_lap(game, reset, driver, "candidate", lambda: False, variant=0)
    assert lap == forever.LapResult("candidate", "finish", STEPS_PER_LAP, 55_000)
    assert game.delays == []
    assert len(remote.rows) == STEPS_PER_LAP and remote.flushes == [(True, 55_000)]

    # Start variant 3 lets go of the controls for three ticks first. The lap is driven and
    # timed from its own start as before, but none of it goes into training, whatever the
    # league's method.
    lap, reset = trainer._drive_lap(game, reset, driver, "champion", lambda: False, variant=3)
    assert lap == forever.LapResult("champion", "finish", STEPS_PER_LAP, 55_000)
    assert game.delays == [3]
    assert len(remote.rows) == STEPS_PER_LAP and remote.flushes == [(True, 55_000)]


def test_training_laps_can_begin_with_pedals_picked_at_random(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.start_tries import StartTries

    class Watched(ScriptedGame):
        """Keeps the pedals driven at each decision of each lap."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.driven: dict[int, list[tuple[float, float]]] = {}

        def step(self, requested: Action) -> EnvironmentStep:
            self.driven.setdefault(self.lap, []).append((requested.throttle, requested.brake))
            return super().step(requested)

    trainer = _seed(forever_config, tmp_path)
    # The driver itself always coasts here, so any other pedal is the beginning's.
    trainer.learner.act = lambda observation, deterministic=False: np.array([0.3, 0.0, 0.0])
    trainer.start_tries = StartTries(seed=3, share=1.0, max_decisions=3)
    game = Watched(project_config, lambda lap: 55_000)
    trainer.run(game, stop_requested=lambda: trainer.counters.training_episodes >= 6)
    records = [
        json.loads(line)
        for line in (tmp_path / "run" / forever.EVENTS_FILE).read_text("utf-8").splitlines()
    ]
    plans = [record["start_try"] for record in records if record.get("event") == "training_episode"]
    assert len(plans) == 6 and trainer.start_tries.laps == 6
    assert len({tuple(plan) for plan in plans}) > 1  # not one beginning every time
    # Each training lap in turn: the beginning's pedals for its decisions, then the
    # driver's own. (Test laps lie between them and are the driver's throughout.)
    laps = iter(sorted(game.driven))
    for throttle, brake, decisions in plans:
        wanted = [(throttle, brake)] * int(decisions) + [(0.0, 0.0)] * (
            STEPS_PER_LAP - int(decisions)
        )
        assert any(game.driven[lap] == wanted for lap in laps), (throttle, brake, decisions)

    # Without the setting nothing is changed and nothing is recorded.
    (tmp_path / "plain").mkdir()
    plain = _seed(forever_config, tmp_path / "plain")
    plain.learner.act = lambda observation, deterministic=False: np.array([0.3, 0.0, 0.0])
    plain.run(
        ScriptedGame(project_config, lambda lap: 55_000),
        stop_requested=lambda: plain.counters.training_episodes >= 2,
    )
    events = (tmp_path / "plain" / "run" / forever.EVENTS_FILE).read_text("utf-8")
    assert '"training_episode"' in events and "start_try" not in events


def test_a_car_waits_for_the_shared_learners_first_driver(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    import io
    import threading

    from tmrl_speedrun.shared_learner import LearnerServer, RemoteLearnerLink

    trainer = _seed(forever_config, tmp_path)
    shared = SACLearner(
        OBS_DIM, trainer.config.algorithm, seed=trainer.config.experiment.seed,
        policy_guard=trainer.config.policy_guard,
        temperature_control=trainer.config.temperature_control,
    )  # fmt: skip
    with torch.no_grad():
        for parameter in shared.actor.parameters():
            parameter.add_(0.25)
    packed = io.BytesIO()
    torch.save(
        {"version": 1, "actor": shared.actor.state_dict(), "log_alpha": -2.0, "updates": 7},
        packed,
    )
    lines: list[str] = []
    trainer.log = lines.append
    server = LearnerServer()
    try:
        address = (server.host, server.port)
        trainer.remote = RemoteLearnerLink(tmp_path / "league", "league-m01", address=address)
        game = ScriptedGame(project_config, lambda lap: 55_000)
        # The learner is up but has no driver out yet; it comes a moment later.
        timer = threading.Timer(0.4, lambda: server.set_actor(1, packed.getvalue()))
        timer.start()
        trainer.run(game, stop_requested=lambda: trainer.counters.training_episodes >= 1)
        timer.join()
        assert any("Waiting for the shared learner" in line for line in lines)
        assert any("Got the shared learner's driver (version 1)" in line for line in lines)
        # Nothing was driven with the car's own untrained driver.
        assert trainer.remote.rows_sent == STEPS_PER_LAP and game.lap == 2
        for ours, theirs in zip(
            trainer.learner.actor.parameters(), shared.actor.parameters(), strict=True
        ):
            assert torch.equal(ours, theirs)

        # A learner that never sends one ends the car with a clear error ...
        (tmp_path / "second").mkdir()
        waiting = _seed(forever_config, tmp_path / "second")
        waiting.remote = RemoteLearnerLink(tmp_path / "none", "league-m02", address=address)
        waiting.remote.first_driver_wait_s = 0.3
        server.set_actor(0, b"")
        idle = ScriptedGame(project_config, lambda lap: 55_000)
        with pytest.raises(forever.ForeverTrainingError, match="sent no driver within"):
            waiting.run(idle, stop_requested=lambda: False)
        assert idle.steps == 0
        # ... and a stop while waiting is a normal stop.
        (tmp_path / "third").mkdir()
        stopped = _seed(forever_config, tmp_path / "third")
        stopped.remote = RemoteLearnerLink(tmp_path / "none", "league-m03", address=address)
        calls = {"count": 0}

        def stop() -> bool:
            calls["count"] += 1
            return calls["count"] > 3

        assert stopped.run(ScriptedGame(project_config, lambda lap: 55_000), stop_requested=stop)
        assert stopped.counters.training_episodes == 0
    finally:
        server.close()


def test_lap_marks_show_speed_and_side_at_nine_points() -> None:
    from types import SimpleNamespace

    from tmrl_speedrun.forever_training import LAP_MARKS, LapMarks

    def step(progress: float, speed: float, side: float) -> Any:
        return SimpleNamespace(
            info={"progress_fraction": progress},
            frame=SimpleNamespace(speed_mps=speed),
            projection=SimpleNamespace(signed_lateral_m=side),
        )

    assert LAP_MARKS == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    marks = LapMarks()
    marks.see(step(0.05, 30.0, 1.0))
    marks.see(step(0.11, 50.0, -3.4))
    marks.see(step(0.34, 100.0, 12.6))  # passes 20 % and 30 % in one step
    assert marks.record() == {"speed_kmh": [180, 360, 360], "side_m": [-3, 13, 13]}
    marks.see(SimpleNamespace(info={}, frame=None, projection=None))  # no progress known
    assert len(marks.record()["speed_kmh"]) == 3
    # A race taken up 45 % of the way round has nothing to say about the marks behind it.
    later = LapMarks(0.45)
    later.see(step(0.52, 100.0, 0.0))
    assert later.record()["speed_kmh"] == [None, None, None, None, 360]


def _watched_changes(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], dict[str, int]]:
    """Keep what each noise race's changed copy held, and count the decisions it made."""

    from tmrl_speedrun.weight_noise import ChangedDriver

    taken: list[Any] = []
    decisions = {"changed": 0}

    class Watched(ChangedDriver):
        def take(self, noise: Any, race: Any) -> None:
            super().take(noise, race)
            held = {key: value.clone() for key, value in self.actor.state_dict().items()}
            taken.append((race, held))

        def act(self, observation: Any, *, deterministic: bool = False) -> Any:
            assert deterministic is False  # as the driver's own training decisions
            decisions["changed"] += 1
            return super().act(observation, deterministic=deterministic)

    monkeypatch.setattr(forever, "ChangedDriver", Watched)
    return taken, decisions


def test_a_noise_scout_drives_its_training_races_with_changed_copies_of_its_driver(
    forever_config: Any, project_config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.weight_noise import WeightNoise

    sizes = (0.01, 0.02, 0.04)
    trainer = _seed(forever_config, tmp_path)
    # Nothing is learned in this test, so the car's own driver must come out as it went in.
    trainer._train_owed_updates = lambda: None  # type: ignore[method-assign]
    own = {key: value.clone() for key, value in trainer.learner.actor.state_dict().items()}
    noise = trainer.weight_noise = WeightNoise(seed=9, sizes=sizes)
    taken, decisions = _watched_changes(monkeypatch)
    # The driver's own decisions in training races, and whose weights drive the test laps.
    own_decisions: list[int] = []
    own_act = trainer.learner.act

    def counted(observation: Any, deterministic: bool = False) -> Any:
        own_decisions.append(1)
        return own_act(observation, deterministic=deterministic)

    trainer.learner.act = counted  # type: ignore[method-assign]
    tested: list[Any] = []
    test_act = forever._ActorDriver.act

    def test_lap(self: Any, observation: Any) -> Action:
        tested.append(self.actor)
        return test_act(self, observation)

    monkeypatch.setattr(forever._ActorDriver, "act", test_lap)
    game = ScriptedGame(project_config, lambda lap: 55_000)
    trainer.run(game, stop_requested=lambda: trainer.counters.training_episodes >= 6)

    assert trainer.counters.training_episodes == 6 and trainer.counters.eval_blocks >= 2
    # Every decision of every training race was the changed copy's own; none was the
    # unchanged driver's, and none was made for it.
    assert decisions["changed"] == 6 * STEPS_PER_LAP and own_decisions == []
    # One change per race, each made on the car's unchanged weights: nothing adds up.
    assert [race.number for race, _held in taken] == [1, 2, 3, 4, 5, 6] and noise.races == 6
    for race, held in taken:
        assert race.size in sizes
        expected = noise.changed(own, race)
        assert all(torch.equal(held[key], expected[key]) for key in own)
        assert not torch.equal(held["trunk.0.weight"], own["trunk.0.weight"])
        spread = held["steering_head.weight"][1]
        assert torch.equal(spread, own["steering_head.weight"][1])
    assert len({race.size for race, _held in taken}) > 1  # drawn afresh for each race
    # The test laps in between were driven by the driver itself and by the champion.
    changed = trainer._changed_driver
    assert changed is not None and changed.actor is not trainer.learner.actor
    assert len(tested) >= 2 * 4 * STEPS_PER_LAP
    assert {id(actor) for actor in tested} == {
        id(trainer.learner.actor),
        id(trainer._champion_actor),
    }
    # The car's own driver, its champion and everything it saved hold no change.
    assert all(
        torch.equal(value, own[key]) for key, value in trainer.learner.actor.state_dict().items()
    )
    saved = torch.load(tmp_path / "run" / forever.STATE_FILE, weights_only=False)
    champion = torch.load(tmp_path / "run" / forever.CHAMPION_ACTOR_FILE, weights_only=False)
    for state in (
        saved["learner"]["actor"],
        saved["champion"]["learner"]["actor"],
        champion["actor"],
        trainer._champion_actor.state_dict(),
    ):
        assert all(torch.equal(state[key], own[key]) for key in own)
    # Each training race's record says that it was a noise race, and with which size.
    records = [
        json.loads(line)
        for line in (tmp_path / "run" / forever.EVENTS_FILE).read_text("utf-8").splitlines()
    ]
    laps = [record for record in records if record["event"] == "training_episode"]
    assert [lap["episode"] for lap in laps] == [1, 2, 3, 4, 5, 6]
    assert [lap["weight_noise"] for lap in laps] == [race.size for race, _held in taken]
    assert all(lap["scout"] is False and "start_try" not in lap for lap in laps)
    assert any(record["event"] == "evaluation" for record in records)
    assert all(
        "weight_noise" not in record for record in records if record["event"] != "training_episode"
    )

    # The same car draws the same changes again; without the setting nothing is changed
    # and nothing is recorded.
    again = WeightNoise(seed=9, sizes=sizes)
    assert [again.race(number) for number in range(1, 7)] == [race for race, _held in taken]
    (tmp_path / "plain").mkdir()
    plain = _seed(forever_config, tmp_path / "plain")
    plain.run(
        ScriptedGame(project_config, lambda lap: 55_000),
        stop_requested=lambda: plain.counters.training_episodes >= 2,
    )
    assert plain._changed_driver is None and len(taken) == 6
    events = (tmp_path / "plain" / "run" / forever.EVENTS_FILE).read_text("utf-8")
    assert '"training_episode"' in events and "weight_noise" not in events


def test_a_noise_scout_starts_each_race_from_the_driver_the_learner_last_sent(
    forever_config: Any, project_config: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import time

    from tmrl_speedrun.shared_learner import LearnerServer, RemoteLearnerLink, read_chunk
    from tmrl_speedrun.weight_noise import WeightNoise

    class Watched(ScriptedGame):
        """Keeps every action it was given, in order."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.driven: list[tuple[float, float, float]] = []

        def step(self, requested: Action) -> EnvironmentStep:
            self.driven.append(requested.as_tuple())
            return super().step(requested)

    # No tests in this one: every lap is a training race.
    trainer = _seed(forever_config, tmp_path, eval_every_episodes=50)
    noise = trainer.weight_noise = WeightNoise(seed=4, sizes=(0.03,))
    taken, decisions = _watched_changes(monkeypatch)

    def sent(version: int, shift: float) -> tuple[bytes, dict[str, Any]]:
        shared = SACLearner(
            OBS_DIM, trainer.config.algorithm, seed=trainer.config.experiment.seed,
            policy_guard=trainer.config.policy_guard,
            temperature_control=trainer.config.temperature_control,
        )  # fmt: skip
        with torch.no_grad():
            for parameter in shared.actor.parameters():
                parameter.add_(shift)
        packed = io.BytesIO()
        torch.save(
            {
                "version": version, "actor": shared.actor.state_dict(), "log_alpha": -2.0,
                "updates": 100 * version,
            },
            packed,
        )  # fmt: skip
        weights = {key: value.clone() for key, value in shared.actor.state_dict().items()}
        return packed.getvalue(), weights

    first, first_weights = sent(1, 0.25)
    second, second_weights = sent(2, -0.5)
    server = LearnerServer()
    try:
        server.set_actor(1, first)
        address = (server.host, server.port)
        trainer.remote = RemoteLearnerLink(tmp_path / "league", "league-m09", address=address)
        game = Watched(project_config, lambda lap: 55_000)

        def stop() -> bool:
            # The learner's next driver comes out while the second race is being driven.
            if trainer.counters.training_episodes == 1 and server._actor[0] == 1:
                server.set_actor(2, second)
            return trainer.counters.training_episodes >= 4

        trainer.run(game, stop_requested=stop)
        assert trainer.counters.training_episodes == 4
        assert decisions["changed"] == 4 * STEPS_PER_LAP
        # The second race went on with the copy it began with; the third and fourth were
        # made from the newer driver, unchanged, not from a copy changed before. (The
        # stop came as a fifth race was about to begin: its copy was made and not driven.)
        assert [race.number for race, _held in taken] == [1, 2, 3, 4, 5]
        sources = [first_weights, first_weights, second_weights, second_weights]
        for (race, held), source in zip(taken[:4], sources, strict=True):
            expected = noise.changed(source, race)
            assert all(torch.equal(held[key], expected[key]) for key in source)
        # The car's own driver is the learner's newest, exactly as it was sent.
        assert trainer.remote.version == 2
        own = trainer.learner.actor.state_dict()
        assert all(torch.equal(own[key], second_weights[key]) for key in second_weights)
        # What was driven went to the learner like any other training lap: one finished
        # lap per race, each row holding the action the game was given.
        deadline = time.monotonic() + 5.0
        while len(server._chunks) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        chunks = server.take_chunks()
        assert [finished for _chunk, finished in chunks] == [True] * 4
        rows = [read_chunk(chunk) for chunk, _finished in chunks]
        assert [len(chunk["rewards"]) for chunk in rows] == [STEPS_PER_LAP] * 4
        assert len(game.driven) == 4 * STEPS_PER_LAP
        np.testing.assert_allclose(
            np.concatenate([chunk["actions"] for chunk in rows]),
            np.asarray(game.driven, dtype=np.float32),
        )
        assert trainer.remote.rows_sent == 4 * STEPS_PER_LAP
    finally:
        server.close()


def test_the_standard_start_is_the_first_lap_of_a_tests_first_block() -> None:
    assert forever.STANDARD_START_VARIANT == 0
    first = [lap("candidate", 16_800), lap("candidate", 16_700), lap("candidate", None)]
    assert forever.standard_start_lap(first) is first[0]
    # A re-test's block begins after the first block's starts: it has no real start.
    assert forever.standard_start_lap(first, first_variant=3) is None
    assert forever.standard_start_lap([]) is None


class RecordSpy:
    """A record board that notes every offer the trainer makes to it."""

    def __init__(self, root: Path) -> None:
        from tmrl_speedrun.forever_league import FileRecordBoard

        self.board = FileRecordBoard(root)
        self.offers: list[tuple[float, str, bool]] = []

    def read(self) -> dict[str, Any] | None:
        return self.board.read()

    def offer(self, **values: Any) -> bool:
        kept = self.board.offer(**values)
        self.offers.append((values["time_ms"], values["details"]["driver"], kept))
        return kept


def _record_member(
    config: Any, tmp_path: Path, name: str, record_board: Any
) -> forever.ForeverTrainer:
    from tmrl_speedrun.forever_league import FileChampionBoard

    (tmp_path / f"{name}-league").mkdir()
    trainer = _league_member(
        config, tmp_path, name, 1, FileChampionBoard(tmp_path / f"{name}-league")
    )
    assert trainer.league is not None
    trainer.league = dataclasses.replace(
        trainer.league, protocol="start_variants_v1x2", record_board=record_board
    )
    return trainer


def _record_game(project_config: Any) -> RepeatableGame:
    game = RepeatableGame(
        project_config,
        {
            # Test 1 (champion first): start 0, start 0, start 1, start 1. The champion has
            # the better mean (53,750 against 54,050) but the candidate is faster from the
            # real start, and the fastest lap of all (53,500) is from start 1.
            3: 54_000, 4: 53_900, 5: 53_500, 6: 54_200,
            # Test 2 (candidate first; the champion's laps are remembered): no finish from
            # the real start, and a very fast lap from start 1 that does not count.
            10: 53_000,
            # Test 3: faster from the real start again, though slower on the mean.
            13: 53_800, 14: 54_400,
        },
    )  # fmt: skip
    timed = game.lap_times_ms
    game.lap_times_ms = lambda lap_number: None if lap_number == 9 else timed(lap_number)
    return game


def test_each_test_offers_the_driver_fastest_from_the_real_start(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import RECORD_ACTOR_FILE

    spy = RecordSpy(tmp_path / "with-league")
    trainer = _record_member(forever_config, tmp_path, "with", spy)
    game = _record_game(project_config)
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 3)

    tests = [
        json.loads(line)
        for line in (tmp_path / "with" / forever.EVENTS_FILE).read_text().splitlines()
        if '"evaluation"' in line
    ]
    assert [test["decision"] for test in tests] == ["keep", "rollback", "keep"]
    assert game.delays == [1, 1, 1, 1]  # only the start-1 laps waited
    # Test 1 kept the candidate that lost on the mean; test 2 had no finish from the real
    # start and the champion's (54,000) was slower, so nothing was copied; test 3 was
    # faster again. Neither 53,500 nor 53,000 counts: both were driven from start 1.
    assert spy.offers == [(53_900.0, "candidate", True), (53_800.0, "candidate", True)]
    record = spy.read()
    assert record is not None
    # Kept under the record's own protocol: one lap from the standard start, whatever the
    # laps per side of the champion's tests.
    assert (record["member"], record["time_ms"], record["protocol"], record["sequence"]) == (
        "with", 53_800.0, forever.RECORD_PROTOCOL, 2,
    )  # fmt: skip
    assert (record["driver"], record["start_variant"]) == ("candidate", 0)
    assert record["time_semantics"] == forever.TIME_SEMANTICS
    # The exact weights that drove it (test 3 kept the candidate and training stopped).
    payload = torch.load(tmp_path / "with-league" / RECORD_ACTOR_FILE, weights_only=False)
    assert payload["kind"] == "tmrl_forever_champion_actor_v1" and payload["record"] == record
    assert payload["observation_dim"] == OBS_DIM
    actor = trainer.learner.actor.state_dict()
    assert set(payload["actor"]) == set(actor)
    for name, value in actor.items():
        torch.testing.assert_close(payload["actor"][name], value)
    # The league's champion is chosen as before: on the mean, from its own board.
    champion = (trainer.league.board.read() or {}) if trainer.league else {}
    assert champion.get("time_ms") == 53_750.0

    # The same car without a record board trains exactly the same.
    plain = _record_member(forever_config, tmp_path, "plain", None)
    plain_game = _record_game(project_config)
    plain.run(plain_game, stop_requested=lambda: plain.counters.eval_blocks >= 3)
    plain_tests = [
        json.loads(line)
        for line in (tmp_path / "plain" / forever.EVENTS_FILE).read_text().splitlines()
        if '"evaluation"' in line
    ]
    keys = ("decision", "candidate_ms", "champion_ms", "candidate_mean_ms", "champion_mean_ms")
    assert [[test[key] for key in keys] for test in plain_tests] == [
        [test[key] for key in keys] for test in tests
    ]
    assert dataclasses.asdict(plain.counters) == dataclasses.asdict(trainer.counters)
    assert plain.champion_record["time_ms"] == trainer.champion_record["time_ms"]
    for name, value in plain.learner.actor.state_dict().items():
        torch.testing.assert_close(actor[name], value)
    assert not (tmp_path / "plain-league" / RECORD_ACTOR_FILE).exists()


def test_the_champion_is_offered_too_and_only_repeatable_laps_count(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    # The champion (here the source driver) is faster from the real start than the
    # candidate: it is the one kept, with its own weights.
    spy = RecordSpy(tmp_path / "gym-league")
    trainer = _record_member(forever_config, tmp_path, "gym", spy)
    game = RepeatableGame(project_config, {3: 53_700, 4: 53_900, 5: 54_000, 6: 54_000})
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 1)
    assert spy.offers == [(53_700.0, "champion", True)]
    payload = spy.board.load()
    for name, value in trainer._champion_actor.state_dict().items():
        torch.testing.assert_close(payload["actor"][name], value)

    # In the live game no two laps are the same, so its test laps are never offered.
    live = RecordSpy(tmp_path / "live-league")
    car = _record_member(forever_config, tmp_path, "live", live)
    car.run(
        ScriptedGame(project_config, _block_times(54_000, 53_500)),
        stop_requested=lambda: car.counters.eval_blocks >= 1,
    )
    assert car.counters.eval_blocks >= 1 and live.offers == [] and live.read() is None

    # A record that cannot be written is reported, and the car trains on.
    class Broken(RecordSpy):
        def offer(self, **values: Any) -> bool:
            raise OSError("disk full")

    lines: list[str] = []
    broken = _record_member(forever_config, tmp_path, "broken", Broken(tmp_path / "x"))
    broken.log = lines.append
    broken.run(
        RepeatableGame(project_config, {3: 53_700, 4: 53_900, 5: 54_000, 6: 54_000}),
        stop_requested=lambda: broken.counters.eval_blocks >= 1,
    )
    assert any("could not keep the fastest driver from the real start" in line for line in lines)
    assert broken.counters.eval_blocks == 1 and broken.champion_record["time_ms"] == 53_850.0


def test_a_record_kept_under_the_first_protocol_is_not_replaced_by_a_slower_lap(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    # The record's protocol leaves out the laps per side; a record kept before under the
    # champion board's "start_variants_v1x<n>" counts as the same.
    assert forever.same_record_protocol("start_variants_v1x8", forever.RECORD_PROTOCOL)
    assert forever.same_record_protocol(forever.RECORD_PROTOCOL, forever.RECORD_PROTOCOL)
    assert not forever.same_record_protocol("start_variants_v1x", forever.RECORD_PROTOCOL)
    assert not forever.same_record_protocol(
        "start_variants_v1x8", forever.RECORD_PROTOCOL + "_nf300000"
    )
    assert not forever.same_record_protocol("single_start_v1", forever.RECORD_PROTOCOL)
    spy = RecordSpy(tmp_path / "old-records")
    spy.board.offer(
        member="before", time_ms=53_850.0, actor_payload={"actor": {}},
        protocol="start_variants_v1x8", details={"driver": "candidate"},
    )  # fmt: skip
    trainer = _record_member(forever_config, tmp_path, "old", spy)
    trainer.run(
        _record_game(project_config), stop_requested=lambda: trainer.counters.eval_blocks >= 3
    )
    # 53,900 (test 1) is slower than the record and is not offered; 53,800 (test 3) is
    # faster and takes its place, now under the record's own protocol.
    assert spy.offers == [(53_800.0, "candidate", True)]
    record = spy.read()
    assert record is not None and (record["time_ms"], record["protocol"]) == (
        53_800.0, forever.RECORD_PROTOCOL,
    )  # fmt: skip


def test_a_long_maps_run_scores_a_lap_that_does_not_finish_as_its_race_limit(
    forever_config: Any, tmp_path: Path
) -> None:
    assert forever.nonfinish_score_ms(60.0) == forever.nonfinish_score_ms(120.0) == 120_000
    assert forever.nonfinish_score_ms(300.0) == 300_000
    assert forever.nonfinish_score_ms(float("nan")) == 120_000
    assert forever.nonfinish_protocol(120_000) == ""
    assert forever.nonfinish_protocol(300_000) == "_nf300000"
    assert forever.run_nonfinish_score_ms(None) == forever.run_nonfinish_score_ms({}) == 120_000
    assert forever.run_nonfinish_score_ms({"nonfinish_score_ms": 300_000}) == 300_000
    for odd in (True, "300000", float("inf"), 5_000):
        assert forever.run_nonfinish_score_ms({"nonfinish_score_ms": odd}) == 120_000, odd
    # Every run so far keeps 120 s, and says so in its status.
    for folder in ("usual", "long"):
        (tmp_path / folder).mkdir()
    usual = _seed(forever_config, tmp_path / "usual")
    assert usual.nonfinish_ms == 120_000
    usual._write_status(running=False)
    status = json.loads((tmp_path / "usual" / "run" / forever.STATUS_FILE).read_text("utf-8"))
    assert status["nonfinish_score_ms"] == 120_000
    # A map whose races may last 300 s: laps of 150 s against a driver that crashes. Scored
    # as 120 s, the crash ranked ahead of every finish, and the finishing driver lost.
    long_config = dataclasses.replace(
        forever_config, episode=dataclasses.replace(forever_config.episode, timeout_s=300.0)
    )
    trainer = _seed(long_config, tmp_path / "long")
    assert trainer.nonfinish_ms == 300_000
    finishes = [forever.LapResult("candidate", "finish", 1, 150_000, trainer.nonfinish_ms)] * 2
    crashes = [forever.LapResult("champion", "stuck", 1, None, trainer.nonfinish_ms)] * 2
    assert crashes[0].score_ms == 300_000 > finishes[0].score_ms
    assert trainer.decide(finishes, crashes, confirmation=None) == "confirm"
    assert trainer.decide(crashes, finishes, confirmation=None) == "rollback"
    old = [forever.LapResult("champion", "stuck", 1, None)] * 2  # the fixed 120 s
    assert trainer.decide(finishes, old, confirmation=None) != "confirm"
    trainer._write_status(running=False)
    status = json.loads((tmp_path / "long" / "run" / forever.STATUS_FILE).read_text("utf-8"))
    assert status["nonfinish_score_ms"] == 300_000


def test_a_cars_replay_is_kept_with_the_maps_kill_blocks(
    forever_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.kill_blocks import KillBlock

    first = KillBlock("Block 1", (500.0, 10.0, 700.0), 10.0, 10.0, 8.0)
    moved = KillBlock("Block 1", (560.0, 10.0, 700.0), 10.0, 10.0, 8.0)
    source = tmp_path / "source.pt"
    sha = _write_source(forever_config, source)
    lines: list[str] = []

    def open_run(blocks: Any, **values: Any) -> forever.ForeverTrainer:
        return forever.ForeverTrainer.open(
            forever_config,
            _settings(tmp_path / "run"),
            source_path=source,
            expected_source_sha256=sha,
            log=lines.append,
            kill_blocks=blocks,
            **values,
        )

    # A source package whose replay names no blocks, on a map with a block: nothing shows
    # the block was there when it was driven, so its replay is left out.
    trainer = open_run((first,))
    assert trainer.replay.size == 0
    assert any("the source's replay (64 rows)" in line.lower() for line in lines)
    # This run's own replay is saved with the blocks, and taken back under the same ones.
    rng = np.random.default_rng(3)
    for _ in range(40):
        trainer.replay.add(
            rng.normal(size=OBS_DIM).astype(np.float32), (0.0, 1.0, 0.0), 0.5,
            rng.normal(size=OBS_DIM).astype(np.float32), False, False, _components(0.5),
            n_steps=5,
        )  # fmt: skip
    trainer.save(include_replay=True)
    saved = torch.load(tmp_path / "run" / forever.REPLAY_FILE, weights_only=False)
    assert saved[forever.REPLAY_BLOCKS_KEY] == [first.to_json()]
    lines.clear()
    assert open_run((first,)).replay.size == 40 and lines[-1].startswith("Resumed run")
    # A block moved, or taken away: left out, with one line that says why.
    for blocks in ((moved,), ()):
        lines.clear()
        assert open_run(blocks).replay.size == 0
        assert sum("kill blocks changed since the saved replay" in line for line in lines) == 1
    # A run that does not know the blocks (the live game) takes it, as before.
    assert open_run(None).replay.size == 40
    # A replay saved before blocks were kept with it: taken back only if it was written
    # after the track's record (which holds the blocks) last was.
    del saved[forever.REPLAY_BLOCKS_KEY]
    torch.save(saved, tmp_path / "run" / forever.REPLAY_FILE)
    record = tmp_path / "track.json"
    record.write_text("{}", encoding="utf-8")
    os.utime(record, (1_000_000_000, 1_000_000_000))
    assert open_run((first,), track_record=record).replay.size == 40
    os.utime(record, None)  # written after the replay
    os.utime(tmp_path / "run" / forever.REPLAY_FILE, (1_000_000_000, 1_000_000_000))
    assert open_run((first,), track_record=record).replay.size == 0
    assert open_run(()).replay.size == 40  # a map with no blocks: nothing to check


def test_a_source_replay_named_with_the_same_blocks_is_reused(
    forever_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.kill_blocks import KillBlock

    block = KillBlock("Block 1", (500.0, 10.0, 700.0), 10.0, 10.0, 8.0)
    source = tmp_path / "source.pt"
    _write_source(forever_config, source)
    payload = torch.load(source, weights_only=False)
    payload["replay"][forever.REPLAY_BLOCKS_KEY] = [block.to_json()]
    torch.save(payload, source)
    lines: list[str] = []
    trainer = forever.ForeverTrainer.open(
        forever_config,
        _settings(tmp_path / "run"),
        source_path=source,
        expected_source_sha256=forever.sha256_file(source),
        log=lines.append,
        kill_blocks=(block,),
    )
    assert trainer.replay.size == 64
    assert any("Reused 64 replay rows" in line for line in lines)


class ExportingGame(RepeatableGame):
    """A repeatable game that gives a race's inputs since its reset, as a gym does."""

    def __init__(self, project_config: Any, base_times_ms: dict[int, int]) -> None:
        super().__init__(project_config, base_times_ms)
        self.export_gives_ms: int | None = None  # set: the inputs give another time

    def export_lap(self, path: Path) -> int | None:
        Path(path).write_text(f"lap {self.lap} late {self.late_ms}\n", encoding="utf-8")
        if not self.frame.finished:
            return None
        return self.export_gives_ms or int(self.frame.race_time_ms)


# Test 1 (champion first): start 0 (laps 3-4), start 1 (5-6); the candidate leads, so the
# re-test drives starts 2 and 3 (laps 7-10), and the candidate is promoted.
_LAP_TIMES = {3: 54_000, 4: 53_900, 5: 54_200, 6: 54_000, 7: 54_100, 8: 54_050, 9: 53_800,
              10: 54_150}  # fmt: skip


def _kept_laps(root: Path) -> dict[str, str]:
    """The inputs of the test laps a car keeps, by driver."""

    laps = {}
    for record in root.glob(f"{forever.TEST_LAP_PREFIX}*.json"):
        kept = json.loads(record.read_text(encoding="utf-8"))
        laps[kept["driver"]] = (root / kept["inputs"]).read_text(encoding="utf-8")
    return laps


def test_the_winning_drivers_test_lap_from_the_real_start_becomes_the_champion_lap(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    game = ExportingGame(project_config, _LAP_TIMES)
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 2)
    assert trainer.counters.promotions == 1
    run = tmp_path / "run"
    champion = forever.actor_fingerprint(trainer.champion_state["actor"])
    # Its own lap from the real start (lap 4, 53.9 s) stands beside the new champion: the
    # inputs the simulator gave, and a record that names this very driver.
    record = json.loads((run / forever.CHAMPION_LAP_RECORD).read_text(encoding="utf-8"))
    assert (record["driver"], record["finish_ms"], record["start_variant"]) == (champion, 53_900, 0)
    assert record["champion"] == {"promoted_at_utc": trainer.champion_record["promoted_at_utc"]}
    assert record["kind"] == forever.CHAMPION_LAP_KIND and "start variant 0" in record["protocol"]
    assert (run / forever.CHAMPION_LAP_INPUTS).read_text(encoding="utf-8") == "lap 4 late 0\n"
    # Only laps from the real start were kept (never one of the later starts, laps 5-10),
    # and only the champion's (which is the learner's too, just after the promotion).
    assert _kept_laps(run) == {champion: "lap 4 late 0\n"}
    assert not list(run.glob(".*.tmp"))


def test_a_lap_whose_inputs_do_not_give_its_time_is_not_kept(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    trainer = _seed(forever_config, tmp_path)
    lines: list[str] = []
    trainer.log = lines.append
    game = ExportingGame(project_config, _LAP_TIMES)
    game.export_gives_ms = 1  # the inputs would finish in another time
    trainer.run(game, stop_requested=lambda: trainer.counters.eval_blocks >= 2)
    run = tmp_path / "run"
    assert _kept_laps(run) == {}
    assert not (run / forever.CHAMPION_LAP_RECORD).exists()
    assert any("not kept" in line for line in lines)


def test_a_league_champion_gets_its_own_lap_and_never_another_drivers(
    forever_config: Any, project_config: Any, tmp_path: Path
) -> None:
    from tmrl_speedrun.forever_league import FileChampionBoard

    league = tmp_path / "league"
    league.mkdir()
    board = FileChampionBoard(league)
    car = _league_member(forever_config, tmp_path, "a", 1, board)
    car.run(
        ExportingGame(project_config, _LAP_TIMES),
        stop_requested=lambda: car.counters.eval_blocks >= 2,
    )
    published = board.read()
    assert published is not None and published["member"] == "a"
    record = json.loads((league / forever.CHAMPION_LAP_RECORD).read_text(encoding="utf-8"))
    assert record["champion"] == {"sequence": published["sequence"], "member": "a"}
    assert record["driver"] == forever.actor_fingerprint(car.champion_state["actor"])
    assert record["finish_ms"] == 53_900 and record["member"] == "a"
    assert (league / forever.CHAMPION_LAP_INPUTS).read_text(encoding="utf-8") == "lap 4 late 0\n"
    # A car that kept a lap, but of another driver (a remembered lap of an earlier champion,
    # say), hands nothing over: the lap beside the board is taken away with the champion.
    other = {"w": torch.ones(2)}
    assert board.publish(
        member="b", time_ms=50_000.0, learner={}, actor_payload={"actor": other},
        protocol=published["protocol"], lap_from=tmp_path / "a",
    )  # fmt: skip
    assert not (league / forever.CHAMPION_LAP_RECORD).exists()
    assert not (league / forever.CHAMPION_LAP_INPUTS).exists()
    # Its own lap, kept by its car, goes beside it.
    fingerprint = forever.actor_fingerprint(other)
    kept, inputs = forever.driver_lap_files(tmp_path / "b", fingerprint)
    kept.parent.mkdir()
    inputs.write_text("lap b\n", encoding="utf-8")
    kept.write_text(json.dumps({
        "kind": forever.TEST_LAP_KIND, "driver": fingerprint, "finish_ms": 49_000,
        "start_variant": 0, "inputs": inputs.name,
    }), encoding="utf-8")  # fmt: skip
    assert board.publish(
        member="b", time_ms=49_500.0, learner={}, actor_payload={"actor": other},
        protocol=published["protocol"], lap_from=tmp_path / "b",
    )  # fmt: skip
    record = json.loads((league / forever.CHAMPION_LAP_RECORD).read_text(encoding="utf-8"))
    assert record["finish_ms"] == 49_000 and record["champion"]["member"] == "b"
    assert (league / forever.CHAMPION_LAP_INPUTS).read_text(encoding="utf-8") == "lap b\n"
    # A champion published with no car's lap at all leaves no lap of the one before.
    assert board.publish(
        member="c", time_ms=40_000.0, learner={}, actor_payload={"actor": {"w": torch.zeros(2)}},
        protocol=published["protocol"],
    )  # fmt: skip
    assert not (league / forever.CHAMPION_LAP_RECORD).exists()
