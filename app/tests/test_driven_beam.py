"""The beam search where the network drives every try (src/tmrl_speedrun/driven_beam.py), on a
made-up simulator stepped a decision (5 ticks) at a time: it finds time, keeps only laps that
finish the same from the race start, never ends slower than its start lap, lets every save
point go, stops when told, starts from a lap it is given, and the network drives the cars
together."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from tmrl_speedrun.brute_force import CarState
from tmrl_speedrun.driven_beam import CarStep, DrivenBeam, DrivenFind, DrivenSettings, Inputs

GOAL = 2000.0
TICKS = 5


def bend_steer(x: float) -> int:
    """The made-up track has one bend, by place: steering 60 there keeps the speed."""

    return 60 if 400.0 <= x < 900.0 else 0


def one_tick(x: float, v: float, level: int, gas: bool, brake: bool) -> tuple[float, float, bool]:
    v += (0.05 if gas and not brake else 0.0) - (0.2 if brake else 0.0)
    v *= 1.0 - 0.004 * abs(level - bend_steer(x)) / 127
    v = max(v, 0.0)
    return x + v, v, x + v >= GOAL


class FakeSession:
    def __init__(self) -> None:
        self.points: dict[int, tuple[float, float, int]] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()


class FakeCar:
    """A car on a straight line, a decision at a time. ``cheat_ms``: from a save point it
    says every finish is that much sooner than it is (a broken save point)."""

    def __init__(self, session: FakeSession, cheat_ms: int = 0) -> None:
        self.session = session
        self.cheat_ms = cheat_ms
        self.x = self.v = 0.0
        self.tick = 0
        self.restored = False

    def _seen(self) -> np.ndarray:
        return np.array([self.x / 1000.0, self.v, float(bend_steer(self.x) != 0)], np.float32)

    def _state(self, finish: int | None) -> CarState:
        return CarState(finish, (self.x, 0.0, 0.0), self.v, 0, (self.v, 0.0, 0.0))

    def reset(self) -> np.ndarray:
        self.x = self.v = 0.0
        self.tick = 0
        self.restored = False
        return self._seen()

    def restore(self, point: Any) -> np.ndarray:
        with self.session.lock:
            self.x, self.v, self.tick = self.session.points[point]
        self.restored = True
        return self._seen()

    def step(self, action: np.ndarray) -> CarStep:
        level = round(float(np.clip(action[0], -1.0, 1.0)) * 127)
        gas, brake = bool(action[1] >= 0.5), bool(action[2] >= 0.5)
        finish = None
        for _ in range(TICKS):
            before = self.x
            self.x, self.v, done = one_tick(self.x, self.v, level, gas, brake)
            if done:
                share = (GOAL - before) / max(self.v, 1e-9)
                finish = int((self.tick + share) * 10) - (self.cheat_ms if self.restored else 0)
                break
            self.tick += 1
        sent = (TICKS, level, gas, brake)
        return CarStep(self._seen(), self._state(finish), finish is not None, sent)

    def save(self) -> Any:
        with self.session.lock:
            handle = next(self.session.ids)
            self.session.points[handle] = (self.x, self.v, self.tick)
        return handle

    def drop(self, point: Any) -> None:
        with self.session.lock:
            self.session.points.pop(point, None)

    @staticmethod
    def _ticks(inputs: Sequence[Inputs]):
        for ticks, level, gas, brake in inputs:
            for _ in range(ticks):
                yield level, gas, brake

    def replay(self, inputs: Sequence[Inputs]) -> int | None:
        return next(
            (state.finish_ms for state in self.trace(inputs) if state.finish_ms is not None), None
        )

    def trace(self, inputs: Sequence[Inputs]) -> list[CarState]:
        x = v = 0.0
        states = []
        for tick, (level, gas, brake) in enumerate(self._ticks(inputs)):
            before = x
            x, v, done = one_tick(x, v, level, gas, brake)
            finish = int((tick + (GOAL - before) / max(v, 1e-9)) * 10) if done else None
            states.append(CarState(finish, (x, 0.0, 0.0), v, 0, (v, 0.0, 0.0)))
            if done:
                break
        return states


class FakeNetwork:
    """Steers 30 in the bend (60 is right), full gas; its random choices turn the wheel a
    little. Remembers how many cars it was asked about at once."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(7)
        self.most = 0

    def __call__(self, observations: np.ndarray, deterministic: bool) -> np.ndarray:
        self.most = max(self.most, len(observations))
        actions = np.zeros((len(observations), 3))
        actions[:, 0] = observations[:, 2] * 30.0 / 127
        actions[:, 1] = 1.0
        if not deterministic:
            actions[:, 0] += self.rng.normal(0.0, 0.1, len(observations))
        return actions


SMALL = DrivenSettings(width=6, chunk=2, judge=8, late_ticks=20, lead_slots=1, seed=3)


def search_on(cars, settings: DrivenSettings = SMALL, **kwargs) -> DrivenBeam:
    return DrivenBeam(cars, kwargs.pop("network", FakeNetwork()), settings, **kwargs)


def test_it_finds_time_and_the_lap_finishes_the_same_from_the_start() -> None:
    session = FakeSession()
    finds: list[DrivenFind] = []
    network = FakeNetwork()
    search = search_on([FakeCar(session) for _ in range(3)], network=network,
                       on_find=finds.append)  # fmt: skip
    start = search.check_start()
    result = search.run(rounds=1)
    search.close()
    best = search.progress.best_ms
    assert result == "done"
    assert best < start - 20, (start, best)
    assert finds and finds[-1].finish_ms == best
    assert [find.finish_ms for find in finds] == sorted({f.finish_ms for f in finds}, reverse=True)
    # The lap's inputs play from the race start, with no network, to the same time.
    lap = finds[-1].lap
    sent = [
        (1, int(s), bool(a), bool(b))
        for s, a, b in zip(lap.steer, lap.accel, lap.brake, strict=True)
    ]
    assert FakeCar(FakeSession()).replay(sent) == best
    assert search.progress.mismatches == 0
    assert network.most > 1  # the cars were driven together
    assert not session.points  # every save point was let go


def test_with_no_changes_to_try_it_ends_where_it_began() -> None:
    session = FakeSession()
    plain = DrivenSettings(
        width=3, chunk=2, judge=8, late_ticks=20, steer_offsets=(), first_offsets=(),
        lift=False, brake=False, samples=0, random_tries=0, lead_slots=0,
    )  # fmt: skip
    marks: list[float | None] = []
    search = search_on([FakeCar(session)], plain,
                       on_progress=lambda progress: marks.append(progress.pure_mark))  # fmt: skip
    start = search.check_start()
    assert search.run(rounds=2) == "dry"
    search.close()
    assert search.progress.best_ms == start
    kept = [mark for mark in marks if mark is not None and mark < 1000]
    assert len(kept) >= 10
    assert all(abs(mark) < 1e-6 for mark in kept)  # the start lap's own run, on its own path
    assert not session.points


def test_a_faster_finish_that_does_not_play_the_same_from_the_start_is_not_kept() -> None:
    session = FakeSession()
    search = search_on([FakeCar(session, cheat_ms=5) for _ in range(2)])
    start = search.check_start()
    search.run(rounds=1)
    search.close()
    assert search.progress.mismatches > 0
    assert search.progress.best_ms == start
    assert not session.points


def test_it_stops_when_told_and_lets_its_save_points_go() -> None:
    session = FakeSession()
    box: list[DrivenBeam] = []
    search = search_on(
        [FakeCar(session) for _ in range(2)],
        should_stop=lambda: bool(box) and box[0].progress.tries >= 200,
    )
    box.append(search)
    search.check_start()
    assert search.run(rounds=3) == "stopped"
    search.close()
    assert 200 <= search.progress.tries < 1000
    assert not session.points


def test_it_starts_from_a_lap_it_is_given_and_a_second_round_from_what_it_found() -> None:
    session = FakeSession()
    first = search_on([FakeCar(session) for _ in range(2)])
    first.check_start()
    first.run(rounds=1)
    first.close()
    found = first.best_actions
    assert found is not None
    again = search_on([FakeCar(session) for _ in range(2)], anchor=found)
    assert again.check_start() == first.progress.best_ms
    again.close()
    finds: list[DrivenFind] = []
    two = search_on([FakeCar(session) for _ in range(2)], on_find=finds.append)
    two.check_start()
    two.run(rounds=2)
    two.close()
    assert two.progress.round == 2
    assert two.progress.best_ms <= first.progress.best_ms
    assert not session.points


def test_the_network_drives_on_after_a_change() -> None:
    """A try's stretch is changed; after it the network chooses, at the car's own place."""

    session = FakeSession()
    search = search_on([FakeCar(session)])
    search.check_start()
    root = search._root(30)  # in the bend
    tries = [made for made in search._tries(root) if made.label.startswith("wheel +0.35")]
    search._drive_all(tries)
    search._release([root])
    made = tries[0]
    assert abs(made.actions[0][0] - (30.0 / 127 + 0.35)) < 1e-6
    after = [float(action[0]) for action in made.actions[made.stretch :]]
    # The network's own choice at the car's place: 30 in the bend, straight after it.
    assert abs(after[0] - 30.0 / 127) < 1e-6
    assert all(abs(value - 30.0 / 127) < 1e-6 or value == 0.0 for value in after)
    assert not session.points


def test_near_the_finish_tries_are_judged_by_it_and_some_hold_their_wheel_to_it() -> None:
    session = FakeSession()
    settings = DrivenSettings(width=4, chunk=2, judge=4, late_ticks=20, finish_s=1.0)
    search = search_on([FakeCar(session)], settings)
    search.check_start()
    early = search._root(10)
    late = search._root(search.finish_tick // TICKS - 15)  # 0.75 s before the finish
    assert not any(made.by_finish for made in search._tries(early))
    tries = search._tries(late)
    assert all(made.by_finish for made in tries)
    held = [made for made in tries if made.label == "wheel +0.15 held"]
    search._drive_all(held)
    search._release([early, late])
    made = held[0]
    assert made.state is not None and made.state.finish_ms is not None  # driven to the finish
    assert len(made.actions) > made.stretch
    assert all(abs(action[0] - 0.15) < 1e-6 for action in made.actions)  # past the bend
    assert not session.points
