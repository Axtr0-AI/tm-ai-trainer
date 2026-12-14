from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import tmrl_speedrun.forever_training as forever
import tmrl_speedrun.tickgym_environment as gym_env
from tmrl_speedrun.config import load_config
from tmrl_speedrun.map_geometry import TMRL_TRAIN_UID
from tmrl_speedrun.progress import Centerline, CenterlineError
from tmrl_speedrun.types import Action, RacePhase

ROOT = Path(__file__).resolve().parents[1]
GYM_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-v1.toml"
V3_CONFIG = ROOT / "configs" / "tmrl-train-qrsac-forever-v3-steer16-explore.toml"
FAKE_SPEED_MPS = 400.0  # 20 m per decision, inside the progress tracker's jump limit


@pytest.fixture
def gym_config() -> Any:
    config = load_config(GYM_CONFIG)
    return dataclasses.replace(
        config,
        progress=dataclasses.replace(
            config.progress,
            centerline_path=str(ROOT / "tracks" / "tmrl-train" / "centerline.csv"),
        ),
    )


class FakeGym:
    """A car that follows the centerline at a fixed speed, in tickgym's sample layout."""

    def __init__(self, centerline: Centerline, map_uid: str = TMRL_TRAIN_UID) -> None:
        self.centerline = centerline
        self.id = 7
        self.map = SimpleNamespace(map_uid=map_uid)
        self.info = SimpleNamespace(server_version="fake")
        self.calls: list[dict[str, Any]] = []
        self.resets: list[int] = []
        self.closed = False
        self.tick = -1
        self.arc = 0.0
        self.steer = 0
        self.held = 0
        self.finish_ms: int | None = None

    def reset(self, seed: int = 0) -> Any:
        self.resets.append(seed)
        self.tick, self.arc, self.steer, self.held, self.finish_ms = -1, 0.0, 0, 0, None
        return self._sample()

    def step(self, ticks: int, *, steer: int, accelerate: bool, brake: bool) -> Any:
        assert self.finish_ms is None, "stepped a finished race"
        self.calls.append(
            {"ticks": ticks, "steer": steer, "accelerate": accelerate, "brake": brake}
        )
        self.steer, self.held = steer, int(accelerate) | (2 * int(brake))
        for _ in range(ticks):
            self.tick += 1
            self.arc += FAKE_SPEED_MPS * 0.01
            if self.arc >= self.centerline.total_length_m:
                # The game reports the finish between ticks, in whole milliseconds.
                self.finish_ms = self.tick * 10 + 4
                break
        return self._sample()

    def export(self) -> Any:
        import tickgym

        return SimpleNamespace(
            finish_ms=self.finish_ms,
            actions=(tickgym.Action.seed(0, 1), tickgym.Action.accelerate(0)),
        )

    def close(self) -> None:
        self.closed = True

    def _sample(self) -> Any:
        point, _, _ = self.centerline.sample(self.arc)
        finished = self.finish_ms is not None
        return SimpleNamespace(
            race_tick=self.tick,
            finished=finished,
            race=SimpleNamespace(
                race_time_ms=self.finish_ms if finished else self.tick * 10,
                lap_time_ms=max(0, self.tick * 10),
                lap=0,
                checkpoints_taken=int(finished),
            ),
            vehicle=SimpleNamespace(
                position=tuple(float(value) for value in point),
                rotation=(0.0, 0.0, 0.0, 1.0),
                linear_velocity=(0.0, 0.0, FAKE_SPEED_MPS if self.tick >= 0 else 0.0),
                speed=FAKE_SPEED_MPS if self.tick >= 0 else 0.0,
                in_water=False,
            ),
            drivetrain=SimpleNamespace(gear=2, steer=self.steer, held=self.held),
            wheels=SimpleNamespace(
                contact=(True, True, True, True), slipping=(False, True, False, False)
            ),
        )


class FakeClient:
    def __init__(self, gym: FakeGym) -> None:
        self.gym = gym
        self.opened: list[Path] = []
        self.session_closed = False

    def open_map(self, path: Path) -> Any:
        self.opened.append(Path(path))
        return SimpleNamespace(id=3, connect=lambda groups: self.gym, close=self._close)

    def _close(self) -> None:
        self.session_closed = True


def _environment(
    config: Any, tmp_path: Path, *, steering: str = gym_env.LIVE_GAMEPAD_STEERING, **kwargs: Any
) -> tuple[gym_env.TickGymEnvironment, FakeGym, FakeClient]:
    pytest.importorskip("tickgym")
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    centerline = Centerline.from_csv(config.progress.centerline_path)
    fake = FakeGym(centerline, **kwargs)
    client = FakeClient(fake)
    environment = gym_env.TickGymEnvironment(
        config,
        gym_env.TickGymSettings(map_path=map_file, seed=5, steering=steering),
        centerline=centerline,
        client=client,
        best_lap_dir=tmp_path / "run",
        log=lambda _message: None,
    )
    return environment, fake, client


def test_gym_config_keeps_the_v3_learning_settings() -> None:
    gym_config, v3 = load_config(GYM_CONFIG), load_config(V3_CONFIG)
    assert gym_config.experiment.name == "tmrl-qrsac-forever-tickgym-v1"
    same = dataclasses.replace(
        gym_config, experiment=v3.experiment, source_path=v3.source_path
    )
    assert same == v3


def test_live_gamepad_steering_reproduces_the_dead_zone_and_truncation() -> None:
    live, direct = gym_env.LIVE_GAMEPAD_STEERING, gym_env.DIRECT_STEERING
    assert [gym_env.steer_level(value, live) for value in (0.0, 0.02, 0.03, -0.03)] == [0, 0, 0, 0]
    assert gym_env.steer_level(1.0, live) == 127
    assert gym_env.steer_level(-1.0, live) == -127
    assert gym_env.steer_level(-7.0, live) == -127
    # (0.5 - 0.03) / 0.97 * 127 = 61.5 -> truncated
    assert gym_env.steer_level(0.5, live) == 61
    assert gym_env.steer_level(-0.5, live) == -61
    assert gym_env.steer_level(0.5, direct) == 64
    assert gym_env.steer_level(0.02, direct) == 3
    with pytest.raises(ValueError):
        gym_env.steer_level(0.1, "wheel")


def test_full_lock_steering_reaches_level_127_short_of_an_exact_one() -> None:
    v1, v2 = gym_env.LIVE_GAMEPAD_STEERING, gym_env.FULL_LOCK_STEERING
    assert v2 == gym_env.DEFAULT_STEERING  # what a new run gets
    # Out of a tanh the driver's steering is never exactly 1: under v1 it stopped at 126.
    assert gym_env.steer_level(0.999, v1) == 126
    assert gym_env.steer_level(0.999, v2) == 127
    assert gym_env.steer_level(-0.995, v2) == -127
    # Short of 0.995 the two are the same, the game's dead zone and truncation included.
    for value in (0.0, 0.03, 0.5, -0.5, 0.9, 0.994):
        assert gym_env.steer_level(value, v2) == gym_env.steer_level(value, v1)


def test_live_play_of_a_full_lock_driver_gives_a_full_stick() -> None:
    from tmrl_speedrun.types import Action

    sent: list[Action] = []
    game = types.SimpleNamespace(step=lambda action: sent.append(action) or "stepped", name="g")
    wrapped = gym_env.FullLockSteering(game)
    assert wrapped.step(Action(0.997, 1.0, 0.0)) == "stepped"
    wrapped.step(Action(-0.996, 0.0, 1.0))
    wrapped.step(Action(0.5, 1.0, 0.0))
    assert [action.steering for action in sent] == [1.0, -1.0, 0.5]
    assert sent[0].throttle == 1.0 and sent[1].brake == 1.0
    assert wrapped.name == "g"  # everything else is the game's


def test_rotation_axes_are_left_up_forward_in_a_right_handed_frame() -> None:
    assert gym_env.rotation_axes((0.0, 0.0, 0.0, 1.0)) == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    half = math.sqrt(0.5)
    left, up, forward = gym_env.rotation_axes((0.0, half, 0.0, half))  # 90 degrees about up
    assert forward == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)
    assert up == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)
    assert left == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)
    cross = (
        up[1] * forward[2] - up[2] * forward[1],
        up[2] * forward[0] - up[0] * forward[2],
        up[0] * forward[1] - up[1] * forward[0],
    )
    assert left == pytest.approx(cross, abs=1e-9)


def test_engine_rpm_is_rebuilt_from_gear_and_speed() -> None:
    assert gym_env.estimate_engine_rpm(2, 30.0) == pytest.approx(184.243 * 30.0 + 1312.8)
    assert gym_env.estimate_engine_rpm(5, 60.0) == gym_env.estimate_engine_rpm(4, 60.0)
    assert gym_env.estimate_engine_rpm(0, 5.0) == gym_env.estimate_engine_rpm(1, 5.0)
    assert gym_env.estimate_engine_rpm(1, 500.0) == gym_env.ENGINE_RPM_MAX


def test_settings_round_trip_through_the_run_file(tmp_path: Path) -> None:
    run_file = tmp_path / forever.RUN_FILE
    assert gym_env.read_run_backend(run_file) is None
    forever.write_run_config(tmp_path, "configs/x.toml")
    assert gym_env.read_run_backend(run_file) is None  # a live run
    settings = gym_env.TickGymSettings(
        map_path=tmp_path / "a.Map.Gbx", seed=9, steering=gym_env.DIRECT_STEERING
    )
    gym_env.record_run_backend(run_file, settings)
    assert gym_env.read_run_backend(run_file) == settings
    assert forever.read_run_config(tmp_path) == "configs/x.toml"
    raw = json.loads(run_file.read_text(encoding="utf-8"))
    raw["backend"] = {"kind": "tickgym"}
    run_file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(gym_env.TickGymError):
        gym_env.read_run_backend(run_file)
    with pytest.raises(ValueError):
        gym_env.TickGymSettings(map_path=tmp_path / "a.Map.Gbx", steering="wheel")


def test_reset_is_active_before_the_first_tick_and_steps_run_on_race_time(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, client = _environment(gym_config, tmp_path)
    with pytest.raises(RuntimeError):
        environment.reset()
    environment.start()
    environment.start()  # idempotent
    assert len(client.opened) == 1
    assert environment.ticks_per_step == 5
    with pytest.raises(RuntimeError):
        environment.step(Action(0.0, 1.0, 0.0))  # not reset yet

    reset = environment.reset(perform_restart=False, timeout_s=1.0)
    assert fake.resets == [5]
    assert reset.observation.shape == (environment.observation_dim,)
    assert reset.frame.race_time_ms == -10
    assert reset.frame.race_phase is RacePhase.ACTIVE
    assert reset.frame.left == (1.0, 0.0, 0.0) and reset.frame.forward == (0.0, 0.0, 1.0)

    result = environment.step(Action(-1.0, 1.0, 1.0))
    # 16/s steering limit over 50 ms, then the live dead zone and truncation.
    assert result.executed_action.steering == pytest.approx(-0.8)
    assert fake.calls[0] == {
        "ticks": 5,
        "steer": gym_env.steer_level(-0.8, gym_env.LIVE_GAMEPAD_STEERING),
        "accelerate": True,
        "brake": True,
    }
    assert result.frame.race_time_ms == 40
    assert result.info["dt_s"] == pytest.approx(0.05)
    assert result.reward_components["time"] == pytest.approx(gym_config.reward.time_per_s * 0.05)
    assert result.frame.input_steer == pytest.approx(fake.calls[0]["steer"] / 127)
    assert (result.frame.input_gas, result.frame.input_brake) == (1.0, 1.0)
    assert result.frame.wheels_contact_count == 4 and result.frame.wheels_skidding_count == 1
    assert result.frame.engine_rpm == gym_env.estimate_engine_rpm(2, FAKE_SPEED_MPS)
    assert not result.frame.is_touching_ground and not result.frame.is_in_air
    assert result.frame.sequence > reset.frame.sequence
    assert not (result.terminated or result.truncated)

    coast = environment.step(Action(0.0, 0.0, 0.0))
    assert fake.calls[1]["accelerate"] is False and fake.calls[1]["brake"] is False
    assert coast.info["dt_s"] == pytest.approx(0.05)
    environment.close()
    assert fake.closed and client.session_closed


def test_a_finished_lap_is_terminal_sealed_and_kept_as_tick_inputs(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, _ = _environment(gym_config, tmp_path)
    environment.start()
    first_episode = environment.reset()
    steps = 0
    while True:
        result = environment.step(Action(0.0, 1.0, 0.0))
        steps += 1
        if result.terminated or result.truncated:
            break
    assert result.reason == "finish" and result.terminated and result.frame.finished
    assert result.frame.race_phase is RacePhase.FINISHED
    assert result.frame.race_time_ms == fake.finish_ms
    assert result.frame.race_time_ms % 10 == 4  # the exact finish, not a tick boundary
    assert steps == math.ceil(fake.centerline.total_length_m / (FAKE_SPEED_MPS * 0.05))
    assert result.reward_components["finish"] == gym_config.reward.finish
    # The last step is charged only the game time that actually passed.
    assert 0.0 < result.info["dt_s"] <= 0.05
    with pytest.raises(RuntimeError):
        environment.step(Action(0.0, 1.0, 0.0))

    run = tmp_path / "run"
    record = json.loads((run / gym_env.BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
    assert record["finish_ms"] == fake.finish_ms and record["seed"] == 5
    assert "accel" in (run / gym_env.BEST_LAP_INPUTS_FILE).read_text(encoding="utf-8")
    # Where the car was at each decision of that lap is kept too, for the panel's map.
    from tmrl_speedrun.kill_blocks import read_line_points

    path = read_line_points(run / gym_env.BEST_LAP_PATH_FILE)
    assert len(path) == steps
    assert path[-1] == pytest.approx(result.frame.position, abs=0.01)

    # A new race restarts the clock; an equal lap does not replace the kept one.
    second_episode = environment.reset()
    assert second_episode.frame.start_time_ms == first_episode.frame.start_time_ms + 1
    assert second_episode.frame.received_monotonic_ns > result.frame.received_monotonic_ns
    (run / gym_env.BEST_LAP_INPUTS_FILE).write_text("kept", encoding="utf-8")
    while not (result := environment.step(Action(0.0, 1.0, 0.0))).terminated:
        pass
    assert (run / gym_env.BEST_LAP_INPUTS_FILE).read_text(encoding="utf-8") == "kept"


def test_a_lap_from_a_later_start_is_never_kept_as_the_fastest_lap(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, _ = _environment(gym_config, tmp_path)
    environment.start()
    run = tmp_path / "run"
    # A champion's test lap from a start variant: its first ticks with the controls let go,
    # and that wait in its time. It finishes, but no driver drove it: not kept.
    environment.reset()
    environment.delay_start(3)
    while not (result := environment.step(Action(0.0, 1.0, 0.0))).terminated:
        pass
    assert result.reason == "finish" and not run.exists()
    # The same lap from the real start is kept: the inputs and the path are each written
    # whole under a name of their own first, then put in place, and the record last.
    exported: list[Path] = []
    real_export = environment.export_lap

    def export(path: Path) -> int | None:
        exported.append(Path(path))
        return real_export(path)

    environment.export_lap = export  # type: ignore[method-assign]
    environment.reset()
    while not (result := environment.step(Action(0.0, 1.0, 0.0))).terminated:
        pass
    record = json.loads((run / gym_env.BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
    assert record["finish_ms"] == fake.finish_ms
    assert len(exported) == 1 and exported[0].name != gym_env.BEST_LAP_INPUTS_FILE
    assert "accel" in (run / gym_env.BEST_LAP_INPUTS_FILE).read_text(encoding="utf-8")
    assert sorted(path.name for path in run.iterdir()) == sorted(
        (gym_env.BEST_LAP_RECORD_FILE, gym_env.BEST_LAP_INPUTS_FILE, gym_env.BEST_LAP_PATH_FILE)
    )  # nothing half-written is left


def test_a_gym_on_another_map_is_refused(gym_config: Any, tmp_path: Path) -> None:
    environment, fake, client = _environment(gym_config, tmp_path, map_uid="SomeOtherMapUid")
    with pytest.raises(CenterlineError):
        environment.start()
    assert fake.closed and client.session_closed


def test_a_missing_map_file_is_reported(gym_config: Any, tmp_path: Path) -> None:
    pytest.importorskip("tickgym")
    environment = gym_env.TickGymEnvironment(
        gym_config,
        gym_env.TickGymSettings(map_path=tmp_path / "missing.Map.Gbx"),
        log=lambda _message: None,
    )
    with pytest.raises(gym_env.TickGymError, match="map file not found"):
        environment.start()


def _load_trainer_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_tickgym", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_cli_backend_is_chosen_once_per_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    parser = tool.build_parser()
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")

    assert tool.resolve_backend(runs / "new", parser.parse_args(["train"])) is None
    with pytest.raises(SystemExit, match="needs --map"):
        tool.resolve_backend(runs / "new", parser.parse_args(["train", "--backend", "tickgym"]))
    with pytest.raises(SystemExit, match="map file not found"):
        tool.resolve_backend(
            runs / "new",
            parser.parse_args(["train", "--backend", "tickgym", "--map", str(tmp_path / "no")]),
        )
    chosen = tool.resolve_backend(
        runs / "new",
        parser.parse_args(
            ["train", "--backend", "tickgym", "--map", str(map_file), "--gym-seed", "4"]
        ),
    )
    # A new run takes full-lock steering; a recorded run keeps its own (below).
    assert chosen == gym_env.TickGymSettings(
        map_path=map_file.resolve(), seed=4, steering=gym_env.DEFAULT_STEERING
    )

    gym_run = runs / "gym"
    forever.write_run_config(gym_run, "configs/x.toml")
    gym_env.record_run_backend(gym_run / forever.RUN_FILE, chosen)
    # Later starts need no flags, and play has none: the recorded backend is used.
    assert tool.resolve_backend(gym_run, parser.parse_args(["train"])) == chosen
    assert tool.resolve_backend(gym_run, parser.parse_args(["play"])) == chosen
    with pytest.raises(SystemExit, match="drives the tickgym backend"):
        tool.resolve_backend(gym_run, parser.parse_args(["train", "--backend", "live"]))

    live_run = runs / "live"
    forever.write_run_config(live_run, "configs/x.toml")
    assert tool.resolve_backend(live_run, parser.parse_args(["train"])) is None
    with pytest.raises(SystemExit, match="drives the live backend"):
        tool.resolve_backend(
            live_run, parser.parse_args(["train", "--backend", "tickgym", "--map", str(map_file)])
        )


def test_fast_gym_config_only_regroups_learning_into_larger_steps() -> None:
    base = load_config(GYM_CONFIG)
    fast = load_config(ROOT / "configs" / "tmrl-train-qrsac-forever-tickgym-v2-fast.toml")
    assert base.policy_guard is not None and fast.policy_guard is not None
    # The same number of samples is learned per decision.
    per_decision = base.replay.batch_size * base.algorithm.updates_per_env_step
    assert fast.replay.batch_size * fast.algorithm.updates_per_env_step == per_decision == 32
    regroup = base.algorithm.updates_per_env_step / fast.algorithm.updates_per_env_step
    assert regroup == 8
    # Lengths counted in updates keep their length in decisions.
    assert fast.algorithm.tau == pytest.approx(base.algorithm.tau * regroup)
    assert fast.policy_guard.actor_freeze_updates * regroup == (
        base.policy_guard.actor_freeze_updates
    )
    assert fast.policy_guard.actor_update_interval == 1
    same_algorithm = dataclasses.replace(
        fast.algorithm,
        updates_per_env_step=base.algorithm.updates_per_env_step,
        tau=base.algorithm.tau,
        actor_lr=base.algorithm.actor_lr,
        critic_lr=base.algorithm.critic_lr,
        max_actor_step_kl=base.algorithm.max_actor_step_kl,
    )
    assert same_algorithm == base.algorithm
    assert dataclasses.replace(
        fast.policy_guard,
        actor_freeze_updates=base.policy_guard.actor_freeze_updates,
        actor_update_interval=base.policy_guard.actor_update_interval,
    ) == base.policy_guard
    assert dataclasses.replace(fast.replay, batch_size=base.replay.batch_size) == base.replay
    for section in ("reward", "episode", "observation", "action", "progress"):
        assert getattr(fast, section) == getattr(base, section)
    assert fast.temperature_control == base.temperature_control


def test_learner_threads_and_warmup_follow_the_batch_size() -> None:
    tool = _load_trainer_tool()
    assert tool.learner_threads(32, None) == 1
    assert tool.learner_threads(128, None) == 2 and tool.learner_threads(256, None) == 2
    assert tool.learner_threads(1024, None) is None
    assert tool.learner_threads(32, 4) == 4
    assert tool.learner_threads(32, 0) is None  # 0 asks for every core
    assert tool.default_warmup_updates(32) == 20_000
    assert tool.default_warmup_updates(256) == 2_500
    parser = tool.build_parser()
    assert parser.parse_args(["train"]).warmup_updates is None
    assert tool.settings_from_args(parser.parse_args(["train"])).critic_warmup_updates == 20_000
    explicit = parser.parse_args(["train", "--warmup-updates", "7", "--torch-threads", "3"])
    assert tool.settings_from_args(explicit).critic_warmup_updates == 7
    assert explicit.torch_threads == 3


def test_a_start_can_be_delayed_only_directly_after_a_reset(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, _ = _environment(gym_config, tmp_path)
    environment.start()
    assert environment.tick_ms == 10
    with pytest.raises(RuntimeError):
        environment.delay_start(2)  # no race yet
    standard = environment.reset()
    delayed = environment.delay_start(3)
    assert fake.calls[-1] == {"ticks": 3, "steer": 0, "accelerate": False, "brake": False}
    assert (standard.frame.race_time_ms, delayed.frame.race_time_ms) == (-10, 20)
    assert delayed.frame.race_phase is RacePhase.ACTIVE
    assert delayed.observation.shape == standard.observation.shape
    # The delayed race then runs like any other, on the race clock.
    result = environment.step(Action(0.0, 1.0, 0.0))
    assert result.frame.race_time_ms == 70 and result.info["dt_s"] == pytest.approx(0.05)
    with pytest.raises(RuntimeError, match="directly after a reset"):
        environment.delay_start(1)
    environment.reset()
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            environment.delay_start(bad)


def test_a_car_far_under_the_route_ends_its_race(tmp_path: Path, gym_config: Any) -> None:
    from tmrl_speedrun.training import _boundary_restart_is_safe

    config = gym_config
    environment, fake, _client = _environment(config, tmp_path)
    follow = fake._sample
    drop = {"m": 0.0}

    def dropped() -> Any:
        sample = follow()
        x, y, z = sample.vehicle.position
        sample.vehicle.position = (x, y - drop["m"], z)
        return sample

    fake._sample = dropped  # type: ignore[method-assign]
    environment.fall_below_m = 6.0
    environment.start()
    environment.reset()
    on_the_road = environment.step(Action(0.0, 1.0, 0.0))
    assert not on_the_road.terminated and on_the_road.reward_components["progress"] > 0
    drop["m"] = 5.0  # under the line, as a car is that takes a jump lower
    assert not environment.step(Action(0.0, 1.0, 0.0)).terminated
    drop["m"] = 7.0  # fallen off
    fallen = environment.step(Action(0.0, 1.0, 0.0))
    assert fallen.terminated and not fallen.truncated and fallen.reason == "stuck"
    assert fallen.info["needs_reset"] is True and fallen.info["fell_below_route"] is True
    # The fall earns no progress and costs what getting stuck costs.
    assert fallen.reward_components["progress"] == 0.0
    assert fallen.reward_components["new_max_progress"] == 0.0
    assert fallen.reward_components["stuck"] == config.reward.stuck < 0
    assert fallen.reward == pytest.approx(sum(fallen.reward_components.values()))
    assert _boundary_restart_is_safe(fallen)  # the trainer restarts after it as after a stuck car
    with pytest.raises(RuntimeError, match="reset before stepping"):
        environment.step(Action(0.0, 1.0, 0.0))
    # Without the rule the same car drives on, as on a track that has none.
    environment.fall_below_m = None
    environment.reset()
    assert not environment.step(Action(0.0, 1.0, 0.0)).terminated
    with pytest.raises(ValueError, match="positive"):
        gym_env.TickGymEnvironment(
            config, environment.settings, centerline=environment.centerline, fall_below_m=0.0
        )


def test_a_race_can_be_taken_up_again_from_a_saved_point(tmp_path: Path, gym_config: Any) -> None:
    import numpy as np

    environment, fake, _client = _environment(gym_config, tmp_path)
    saves: dict[int, tuple[Any, ...]] = {}

    def snapshot() -> Any:
        number = len(saves) + 1
        saves[number] = (fake.tick, fake.arc, fake.steer, fake.held, fake.finish_ms)
        return SimpleNamespace(id=number, tick=fake.tick)

    def restore(saved: Any) -> Any:
        fake.tick, fake.arc, fake.steer, fake.held, fake.finish_ms = saves[saved.id]
        return fake._sample()

    discarded: list[int] = []
    fake.snapshot, fake.restore = snapshot, restore  # type: ignore[attr-defined]
    fake.discard = lambda saved: discarded.append(saved.id)  # type: ignore[attr-defined]

    environment.start()
    reset = environment.reset()
    with pytest.raises(RuntimeError, match="nothing to save"):
        environment._terminal_sealed = True
        environment.save_point(reset)
    environment._terminal_sealed = False
    for _ in range(6):
        last = environment.step(Action(0.2, 1.0, 0.0))
    point = environment.save_point(last)
    after = [environment.step(Action(-0.3, 1.0, 0.0)) for _ in range(8)]

    # Back at the point, the same inputs give the same race: the same frames, the same
    # observations and rewards, and the progress carries on from where it was.
    start = environment.restore_point(point)
    assert np.array_equal(start.observation, last.observation)
    assert start.frame == last.frame and start.projection == last.projection
    again = [environment.step(Action(-0.3, 1.0, 0.0)) for _ in range(8)]
    for first, second in zip(after, again, strict=True):
        assert np.array_equal(first.observation, second.observation)
        assert first.reward == pytest.approx(second.reward)
        assert first.frame.race_time_ms == second.frame.race_time_ms
        assert first.frame.position == second.frame.position
        assert first.info["progress_m"] == pytest.approx(second.info["progress_m"])
        assert not second.terminated and not second.truncated
    assert again[0].info["progress_m"] > start.projection.arc_length_m
    # The point is still there: other inputs from it give another race.
    environment.restore_point(point)
    other = environment.step(Action(0.9, 0.0, 1.0))
    assert not np.array_equal(other.observation, again[0].observation)

    # A race taken up at a saved point is not a lap from the start: finishing it leaves
    # the fastest-lap file alone. A whole lap afterwards writes it as before.
    environment.restore_point(point)
    while not (result := environment.step(Action(0.0, 1.0, 0.0))).terminated:
        pass
    assert result.reason == "finish"
    assert not (tmp_path / "run" / gym_env.BEST_LAP_RECORD_FILE).exists()
    environment.reset()
    while not (result := environment.step(Action(0.0, 1.0, 0.0))).terminated:
        pass
    assert (tmp_path / "run" / gym_env.BEST_LAP_RECORD_FILE).exists()
    environment.discard_point(point)
    assert discarded == [point.snapshot.id]


def test_a_car_that_enters_a_kill_block_ends_its_race(tmp_path: Path, gym_config: Any) -> None:
    from tmrl_speedrun.kill_blocks import KillBlock
    from tmrl_speedrun.training import _boundary_restart_is_safe

    config = gym_config
    environment, _fake, _client = _environment(config, tmp_path)
    environment.start()
    environment.reset()
    first = environment.step(Action(0.0, 1.0, 0.0))
    second = environment.step(Action(0.0, 1.0, 0.0))
    assert not first.terminated and not second.terminated
    x, y, z = second.frame.position
    before, now = first.frame.position, second.frame.position
    ahead = tuple(2 * b - a for a, b in zip(before, now, strict=True))
    # One block well away from the road, one around where the car gets to next.
    environment.kill_blocks = (
        KillBlock("Far away", (x + 500.0, y, z + 500.0), 40.0, 40.0, 16.0),
        KillBlock("On the road", ahead, 6.0, 6.0, 8.0),
    )
    environment.reset()
    assert not environment.step(Action(0.0, 1.0, 0.0)).terminated
    assert not environment.step(Action(0.0, 1.0, 0.0)).terminated
    entered = environment.step(Action(0.0, 1.0, 0.0))
    assert entered.terminated and not entered.truncated and entered.reason == "stuck"
    assert entered.info["needs_reset"] is True and entered.info["kill_block"] == "On the road"
    # Driving in earns no progress and costs what getting stuck costs.
    assert entered.reward_components["progress"] == 0.0
    assert entered.reward_components["new_max_progress"] == 0.0
    assert entered.reward_components["stuck"] == config.reward.stuck < 0
    assert entered.reward == pytest.approx(sum(entered.reward_components.values()))
    assert _boundary_restart_is_safe(entered)  # the trainer restarts as after a stuck car
    with pytest.raises(RuntimeError, match="reset before stepping"):
        environment.step(Action(0.0, 1.0, 0.0))
    # With no blocks the same race goes on.
    environment.kill_blocks = ()
    environment.reset()
    for _ in range(3):
        assert not environment.step(Action(0.0, 1.0, 0.0)).terminated


# --------------------------------------------------------------------------------------
# The furthest run: kept while the car has not finished yet
# --------------------------------------------------------------------------------------

FURTHEST_FILES = (
    gym_env.FURTHEST_RUN_RECORD_FILE,
    gym_env.FURTHEST_RUN_INPUTS_FILE,
    gym_env.FURTHEST_RUN_PATH_FILE,
)


def _falls_at(environment: Any, fake: FakeGym) -> dict[str, float]:
    """Make the car fall off the road (and its race end) once it is so many metres along;
    the metres are in the dict returned, to be changed between races."""

    at = {"m": math.inf}
    follow = fake._sample

    def sample() -> Any:
        drawn = follow()
        if fake.arc >= at["m"]:
            x, y, z = drawn.vehicle.position
            drawn.vehicle.position = (x, y - 10.0, z)
        return drawn

    fake._sample = sample  # type: ignore[method-assign]
    environment.fall_below_m = 6.0
    return at


def _drive(environment: Any, *, reset: bool = True) -> Any:
    if reset:
        environment.reset()
    while True:
        result = environment.step(Action(0.0, 1.0, 0.0))
        if result.terminated or result.truncated:
            return result


def test_a_race_that_gets_further_than_the_cars_furthest_is_kept_with_its_inputs(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, _ = _environment(gym_config, tmp_path)
    length = fake.centerline.total_length_m
    near = 25.0 / length  # a step is 20 m
    falls_at = _falls_at(environment, fake)
    environment.start()
    run = tmp_path / "run"

    def kept() -> dict[str, Any]:
        return json.loads((run / gym_env.FURTHEST_RUN_RECORD_FILE).read_text("utf-8"))

    falls_at["m"] = 0.3 * length
    ended = _drive(environment)
    assert ended.reason == "stuck" and ended.info["fell_below_route"]
    # Kept as the fastest lap is: the inputs and the path each written whole under a name of
    # their own first, and the record last, saying how far the race got and on what.
    record = kept()
    assert record["compare"] == gym_env.COMPARE_SHARE
    assert record["share"] == pytest.approx(0.3, abs=near)
    assert record["line_m"] == pytest.approx(record["share"] * length, abs=0.5)
    assert record["race_ms"] == ended.frame.race_time_ms and record["checkpoints"] == 0
    assert record["reason"] == "stuck" and record["ended_by"] == "a fall below the route"
    assert record["line"] == {"kind": "the track's line", "length_m": round(length, 1)}
    assert record["inputs"] == gym_env.FURTHEST_RUN_INPUTS_FILE and record["seed"] == 5
    assert "accel" in (run / gym_env.FURTHEST_RUN_INPUTS_FILE).read_text(encoding="utf-8")
    assert sorted(path.name for path in run.iterdir()) == sorted(FURTHEST_FILES)
    # A race that does not get as far is not kept.
    (run / gym_env.FURTHEST_RUN_INPUTS_FILE).write_text("kept", encoding="utf-8")
    falls_at["m"] = 0.2 * length
    _drive(environment)
    assert kept() == record
    assert (run / gym_env.FURTHEST_RUN_INPUTS_FILE).read_text(encoding="utf-8") == "kept"
    # One that gets further is.
    falls_at["m"] = 0.6 * length
    _drive(environment)
    further = kept()
    assert further["share"] == pytest.approx(0.6, abs=near)
    assert "accel" in (run / gym_env.FURTHEST_RUN_INPUTS_FILE).read_text(encoding="utf-8")
    # A car started again on the same folder knows how far the run it kept got.
    again, again_fake, _ = _environment(gym_config, tmp_path)
    again_falls_at = _falls_at(again, again_fake)
    again.start()
    again_falls_at["m"] = 0.5 * length
    _drive(again)
    assert kept() == further
    # Once the car has finished a lap, its fastest lap is what counts: a race further than
    # the furthest is no longer kept.
    falls_at["m"] = math.inf
    assert _drive(environment).reason == "finish"
    assert (run / gym_env.BEST_LAP_RECORD_FILE).is_file()
    falls_at["m"] = 0.9 * length
    _drive(environment)
    assert kept() == further


def test_races_from_a_later_start_or_a_saved_point_are_never_kept_as_the_furthest(
    gym_config: Any, tmp_path: Path
) -> None:
    environment, fake, _ = _environment(gym_config, tmp_path)
    length = fake.centerline.total_length_m
    falls_at = _falls_at(environment, fake)
    saves: dict[int, tuple[Any, ...]] = {}

    def snapshot() -> Any:
        saves[len(saves) + 1] = (fake.tick, fake.arc, fake.steer, fake.held, fake.finish_ms)
        return SimpleNamespace(id=len(saves))

    def restore(saved: Any) -> Any:
        fake.tick, fake.arc, fake.steer, fake.held, fake.finish_ms = saves[saved.id]
        return fake._sample()

    fake.snapshot, fake.restore = snapshot, restore  # type: ignore[attr-defined]
    environment.start()
    run = tmp_path / "run"
    falls_at["m"] = 0.3 * length
    # A test lap from a start variant: its first ticks with the controls let go.
    environment.reset()
    environment.delay_start(3)
    assert _drive(environment, reset=False).reason == "stuck"
    assert not run.exists()
    # A race from the real start, saved on the way: kept.
    environment.reset()
    for _ in range(3):
        last = environment.step(Action(0.0, 1.0, 0.0))
    point = environment.save_point(last)
    _drive(environment, reset=False)
    record = json.loads((run / gym_env.FURTHEST_RUN_RECORD_FILE).read_text("utf-8"))
    assert record["share"] == pytest.approx(0.3, abs=25.0 / length)
    # Practice from the saved point gets further, but was not driven from the start.
    falls_at["m"] = 0.6 * length
    environment.restore_point(point)
    assert _drive(environment, reset=False).reason == "stuck"
    assert json.loads((run / gym_env.FURTHEST_RUN_RECORD_FILE).read_text("utf-8")) == record
    # The same distance from the real start is kept.
    _drive(environment)
    further = json.loads((run / gym_env.FURTHEST_RUN_RECORD_FILE).read_text("utf-8"))
    assert further["share"] == pytest.approx(0.6, abs=25.0 / length)


def test_a_finished_race_is_paid_the_rest_of_the_line_when_the_recipe_asks() -> None:
    from tmrl_speedrun.config import RewardConfig
    from tmrl_speedrun.environment import EnvironmentStep
    from tmrl_speedrun.types import Action

    reward = RewardConfig(
        progress_per_m=0.05, new_max_progress_per_m=0.0, checkpoint=0.0, finish=0.0,
        time_per_s=-0.1, backward_per_m=-0.08, off_track_per_s=0.0, stuck=-5.0,
        invalid_reset=0.0, control_jerk=0.0, max_progress_delta_m=25.0,
        finish_rest_of_line=1.0,
    )  # fmt: skip
    env = types.SimpleNamespace(
        config=types.SimpleNamespace(reward=reward),
        centerline=types.SimpleNamespace(total_length_m=1000.0),
    )

    def crossed_at(metres: float) -> EnvironmentStep:
        return EnvironmentStep(
            observation=None, reward=1.0, terminated=True, truncated=False,  # type: ignore[arg-type]
            executed_action=Action(0.0, 1.0, 0.0), frame=None,  # type: ignore[arg-type]
            projection=types.SimpleNamespace(max_arc_length_m=metres),  # type: ignore[arg-type]
            reward_components={"progress": 1.0, "finish": 0.0}, reason="finish", info={},
        )  # fmt: skip

    wide = gym_env.TickGymEnvironment._paid_to_the_end(env, crossed_at(985.0))  # type: ignore[arg-type]
    near = gym_env.TickGymEnvironment._paid_to_the_end(env, crossed_at(995.0))  # type: ignore[arg-type]
    # 15 m and 5 m short of the line's end: each is paid to the end, so both are paid alike.
    assert wide.reward_components["finish"] == pytest.approx(0.75)
    assert near.reward_components["finish"] == pytest.approx(0.25)
    assert wide.reward - near.reward == pytest.approx(0.5)
    assert wide.reward == pytest.approx(sum(wide.reward_components.values()))
