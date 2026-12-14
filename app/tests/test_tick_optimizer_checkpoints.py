"""TICK's own brute force, checkpoint by checkpoint (src/tmrl_speedrun/tick_optimizer.py):
on a made-up gym with one checkpoint before the finish, a round first takes the checkpoint
sooner (only changing inputs before it, the car there at least as fast and where it was),
moves the later inputs up by the ticks won, fits the rest to the finish, and keeps the lap
only when it is faster at the finish and plays the same from the race start."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

tickgym = pytest.importorskip("tickgym")
if not hasattr(tickgym.Gym, "optimize"):  # pragma: no cover - tickgym before 1.2
    pytest.skip("tickgym 1.2 or newer is needed", allow_module_level=True)

from tickgym import optimization as opt  # noqa: E402

from tmrl_speedrun.brute_force import (  # noqa: E402
    TICK_MS,
    Find,
    LapInputs,
    input_text,
    lap_from_changes,
)
from tmrl_speedrun.tick_optimizer import TickSearch, TickSearchSettings  # noqa: E402

CHECKPOINT = 1000.0  # where the made-up track's one checkpoint is
GOAL = 2000.0  # and its finish
KIND_NAMES = {"STEER": "steer", "ACCELERATE": "accel", "BRAKE": "brake"}
VARIABLES = {"SPEED": "speed_kmh", "X": "x", "Y": "y", "Z": "z"}


def target_steer(tick: int) -> int:
    """One bend before the checkpoint: steering 60 from tick 100 to 159 keeps the speed."""

    return 60 if 100 <= tick < 160 else 0


class Car:
    """The made-up car: x along the track, v per tick (a unit is a metre, so m/s is 100 v)."""

    def __init__(self, trap_kmh: float | None = None) -> None:
        self.trap_kmh = trap_kmh
        self.x = self.v = 0.0
        self.tick = 0
        self.taken = 0
        self.passages: list[tuple[float, int, float, float]] = []  # (ms, tick, x, km/h)
        self.held = {"steer": 0, "accel": 0, "brake": 0}

    def step(self) -> None:
        tick, held = self.tick, self.held
        accel, brake = bool(held["accel"]), bool(held["brake"])
        self.v += (0.05 if accel and not brake else 0.0) - (0.2 if brake else 0.0)
        self.v *= 1.0 - 0.004 * abs(int(held["steer"]) - target_steer(tick)) / 127
        self.v = max(self.v, 0.0)
        for line in (CHECKPOINT, GOAL)[self.taken :]:
            if self.v > 0 and self.x + self.v >= line:
                ms = (tick + (line - self.x) / self.v) * TICK_MS
                self.passages.append((ms, tick, self.x + self.v, self.v * 360.0))
                self.taken += 1
                if (
                    line == CHECKPOINT
                    and self.trap_kmh is not None
                    and self.v * 360 > self.trap_kmh
                ):
                    self.v *= 0.3  # too fast into the next bend: the car slides
            else:
                break
        self.x += self.v
        self.tick += 1

    @property
    def finished(self) -> bool:
        return self.taken >= 2


def drive(lap: LapInputs, ticks: int, trap_kmh: float | None) -> Car:
    car = Car(trap_kmh)
    for tick in range(min(ticks, lap.ticks)):
        for kind in ("steer", "accel", "brake"):
            car.held[kind] = int(lap.array(kind)[tick])
        car.step()
        if car.finished:
            break
    return car


def lap_of(actions: Any, ticks: int) -> LapInputs:
    seed, changes = 1, []
    for action in actions:
        name = action.kind.name
        if name == "SEED":
            seed = int(action.value)
        else:
            changes.append((int(action.tick), KIND_NAMES[name], int(action.value)))
    return lap_from_changes(changes, seed, ticks)


def actions_of(lap: LapInputs, last_tick: int) -> tuple[Any, ...]:
    return tuple(tickgym.InputText.parse(input_text(lap, last_tick)))


def straight_lap(ticks: int = 700) -> LapInputs:
    return lap_from_changes([(0, "accel", 1), (0, "steer", 0), (0, "brake", 0)], 1, ticks)


def holds(row: Any, passage: dict[str, float]) -> bool:
    value = passage[VARIABLES[row.variable.name]]
    return {
        "AT_LEAST": value >= row.value, "AT_MOST": value <= row.value,
        "GREATER_THAN": value > row.value, "LESS_THAN": value < row.value,
    }[row.comparator.name]  # fmt: skip


class FakeRun:
    """A TICK run on the made-up car: each poll tries ``per_poll`` steering changes inside
    the window and keeps the best by the target (a checkpoint's passage, the finish's being
    the last), counting only passages by the deadline that meet the conditions."""

    def __init__(self, gym: FakeGym, target: Any, passes: list[Any], conditions: Any,
                 stop: Any, source: Any) -> None:  # fmt: skip
        self.gym = gym
        self.target = target
        self.low, self.high = passes[0].from_tick, passes[0].to_tick
        self.deadline = target.stop_tick or self.high
        self.conditions = list(conditions)
        self.limit = stop.attempts if stop is not None else None
        self.lap = lap_of(source, max(self.deadline, self.high) + 400)
        self.source_lap = self.lap.copy()
        initial = self.measure(self.lap)
        self.score = initial.score if initial.qualified else float("inf")
        self._state = SimpleNamespace(
            running=True, attempts=0, failure=None, initial=initial,
            best=SimpleNamespace(revision=0, metrics=initial, actions=source),
        )  # fmt: skip

    def measure(self, lap: LapInputs) -> Any:
        car = drive(lap, self.deadline + 1, self.gym.trap_kmh)
        index = self.target.checkpoint - 1
        if len(car.passages) <= index:
            return SimpleNamespace(score=float("inf"), qualified=False, race_time_ms=0,
                                   speed_kmh=0.0)  # fmt: skip
        ms, tick, x, kmh = car.passages[index]
        passage = {"speed_kmh": kmh, "x": x, "y": 0.0, "z": 0.0}
        met = not self.conditions or any(
            all(holds(row, passage) for row in table.rows) for table in self.conditions
        )
        return SimpleNamespace(
            score=ms, qualified=tick <= self.deadline and met, race_time_ms=int(ms),
            speed_kmh=kmh,
        )  # fmt: skip

    @property
    def state(self) -> Any:
        return self._state

    def poll(self) -> Any:
        state = self._state
        if not state.running:
            return state
        rng = self.gym.rng
        for _ in range(self.gym.per_poll):
            state.attempts += 1
            lap = self.lap.copy()
            tick = int(rng.integers(self.low, self.high + 1))
            span = int(rng.integers(1, 30))
            end = min(tick + span, self.high + 1)
            lap.steer[tick:end] = np.clip(lap.steer[tick:end] + int(rng.integers(-20, 21)),
                                          -127, 127)  # fmt: skip
            result = self.measure(lap)
            if result.qualified and result.score < self.score:
                self.lap, self.score = lap, result.score
                state.best = SimpleNamespace(
                    revision=state.best.revision + 1, metrics=result,
                    actions=actions_of(lap, lap.ticks - 1),
                )  # fmt: skip
            if self.limit is not None and state.attempts >= self.limit:
                state.running = False
                break
        return state

    def wait(self, timeout: float | None = None) -> Any:
        while self.poll().running:
            pass
        return self._state

    def stop(self) -> Any:
        self._state.running = False
        return self._state


class FakeGym:
    """A tickgym gym on the made-up track: reset/step drive the car tick by tick (with the
    race and vehicle telemetry the search reads), ``optimize`` is TICK's brute force."""

    def __init__(self, trap_kmh: float | None = None) -> None:
        self.map = SimpleNamespace(checkpoint_count=2)
        self.rng = np.random.default_rng(5)
        self.per_poll = 60
        self.trap_kmh = trap_kmh
        self.runs: list[FakeRun] = []
        self.car = Car(trap_kmh)

    def reset(self, seed: int) -> None:
        self.car = Car(self.trap_kmh)

    def step(self, ticks: int, actions: list[Any], *, restore: Any = None) -> Any:
        car = self.car
        changes = sorted(
            (int(action.tick), KIND_NAMES[action.kind.name], int(action.value))
            for action in actions
            if action.kind.name in KIND_NAMES
        )
        for _ in range(ticks):
            for tick, kind, value in changes:
                if tick == car.tick:
                    car.held[kind] = value
            car.step()
            if car.finished:
                break
        finish = car.passages[1][0] if car.finished else 0.0
        return SimpleNamespace(
            finished=car.finished,
            race=SimpleNamespace(race_time_ms=int(finish), checkpoints_taken=car.taken),
            vehicle=SimpleNamespace(
                position=(car.x, 0.0, 0.0),
                linear_velocity=(car.v * 100, 0.0, 0.0),
                speed=car.v * 100,
            ),
        )

    def optimize(self, target, passes, *, conditions=(), workers=None, restart=None,
                 stop=None, seed=None, source=None) -> FakeRun:  # fmt: skip
        run = FakeRun(self, target, list(passes), conditions, stop, source)
        self.runs.append(run)
        return run


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# The made-up car moves metres a tick, so "where it was" is a wide box here.
SETTINGS = TickSearchSettings(
    back_s=(1.0,), stall_s=4.0, stage_s=60.0, checkpoints=True, cp_stall_s=4.0,
    cp_stage_s=60.0, refit_stall_s=4.0, refit_stage_s=60.0, cp_position_m=25.0,
)  # fmt: skip


def test_the_checkpoint_stage_is_off_unless_asked_for() -> None:
    # Off since 2026-12-07: it found nothing on Jingle or map 5 and held up the windows.
    assert TickSearchSettings().checkpoints is False


def search_on(gym: FakeGym, finds: list[Find], **kwargs: Any) -> TickSearch:
    clock = Clock()
    return TickSearch(
        gym, straight_lap(), kwargs.pop("settings", SETTINGS), clock=clock, sleep=clock.sleep,
        on_find=finds.append, **kwargs,
    )  # fmt: skip


def test_the_best_laps_checkpoint_is_found_where_it_is_taken() -> None:
    gym = FakeGym()
    search = search_on(gym, [])
    search.check_start()
    passages = search._passages()
    assert len(passages) == 1
    tick, state = passages[0]
    car = drive(search.best, search.best.ticks, None)
    assert tick == car.passages[0][1]  # the tick it is taken in
    assert state.taken == 1 and state.position[0] >= CHECKPOINT


def test_the_car_at_the_checkpoint_is_kept_about_as_fast_and_where_it_was() -> None:
    search = search_on(FakeGym(), [], settings=TickSearchSettings())
    (table,) = search._keep_state(250.0, (10.0, 20.0, 30.0))
    words = {(row.variable.name, row.comparator.name): row.value for row in table.rows}
    assert words[("SPEED", "AT_LEAST")] == pytest.approx(249.5)
    assert words[("X", "AT_LEAST")] == pytest.approx(8.5)
    assert words[("X", "AT_MOST")] == pytest.approx(11.5)
    assert words[("Z", "AT_MOST")] == pytest.approx(31.5)
    assert isinstance(table, opt.AtTarget)


def test_inputs_after_the_checkpoint_move_up_by_the_ticks_won() -> None:
    search = search_on(FakeGym(), [])
    best = straight_lap(50)
    best.steer[:] = np.arange(50)  # each tick's steering tells which tick it was
    search.best = best
    found = straight_lap(50)
    found.steer[:] = -1
    lap = search._carried_on(actions_of(found, 49), 20, 3)
    assert lap is not None and lap.ticks == 50
    cut = 20 - 3 + 1
    assert lap.steer[:cut].tolist() == [-1] * cut  # TICK's lap up to the checkpoint
    assert lap.steer[cut : cut + 5].tolist() == [21, 22, 23, 24, 25]  # then 3 ticks sooner
    nothing_won = search._carried_on(actions_of(found, 49), 20, 0)
    assert nothing_won is not None and nothing_won.steer[21:24].tolist() == [21, 22, 23]


def test_a_checkpoint_taken_sooner_is_carried_to_a_faster_finish() -> None:
    gym = FakeGym()
    finds: list[Find] = []
    search = search_on(gym, finds)
    start = search.check_start()
    search._checkpoint_step(1, SETTINGS.styles[0])
    targets = [(run.target.checkpoint, run.low, run.high) for run in gym.runs[1:]]
    passage = drive(straight_lap(), 700, None).passages[0][1]
    # The probe and the run at the checkpoint change only inputs before it.
    assert targets[0] == (1, 0, passage) and targets[1] == (1, 0, passage)
    assert gym.runs[2].conditions and gym.runs[2].state.best.revision > 0
    # Then the rest of the lap is fitted to the finish.
    assert targets[2][0] == 2 and targets[2][1] > 0
    assert finds and search.progress.best_ms < start
    for find in finds:  # every kept lap plays to its time from the race start
        car = drive(find.lap, find.lap.ticks, None)
        assert car.finished and int(car.passages[1][0]) == find.finish_ms
    assert search.progress.stage.startswith("checkpoint 1 of 1")


def test_a_checkpoint_taken_sooner_that_loses_at_the_finish_is_not_kept() -> None:
    # Any faster than the straight lap at the checkpoint, and the car slides into the next
    # bend and loses far more than it won.
    straight = drive(straight_lap(), 700, None)
    gym = FakeGym(trap_kmh=straight.passages[0][3] + 1.0)
    finds: list[Find] = []
    search = search_on(gym, finds)
    start = search.check_start()
    search._checkpoint_step(1, SETTINGS.styles[0])
    assert gym.runs[2].state.best.revision > 0  # the checkpoint was taken sooner
    assert len(gym.runs) == 4  # and the rest of the lap fitted to the finish
    assert finds == [] and search.progress.best_ms == start  # but nothing was kept


def test_a_round_takes_the_checkpoints_before_its_windows() -> None:
    gym = FakeGym()
    search = search_on(gym, [], should_stop=lambda: len(gym.runs) >= 6)
    search.check_start()
    assert search.run() == "stopped"
    assert gym.runs[1].target.checkpoint == 1  # right after the start check
    later = [run.target.checkpoint for run in gym.runs[4:]]
    assert later and all(checkpoint == 2 for checkpoint in later)  # then windows to the finish


def test_the_checkpoints_can_be_left_out() -> None:
    gym = FakeGym()
    settings = TickSearchSettings(back_s=(1.0,), stall_s=4.0, checkpoints=False)
    search = search_on(gym, [], settings=settings, should_stop=lambda: len(gym.runs) >= 3)
    search.check_start()
    search.run()
    assert all(run.target.checkpoint == 2 for run in gym.runs)
