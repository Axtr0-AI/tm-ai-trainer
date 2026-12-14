"""TICK's own brute force as the panel's Brute force (src/tmrl_speedrun/tick_optimizer.py,
tools/brute_force.py): on a made-up gym whose ``optimize`` behaves like TICK's (it searches a
window of the lap and hands back better laps, timed to fractions of a millisecond), the
search keeps only laps that play the same from the race start, its windows reach further
back each time, a TICK that refuses it is told apart, and the tool keeps sub-millisecond
gains as the map's best without announcing each one."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

tickgym = pytest.importorskip("tickgym")
if not hasattr(tickgym.Gym, "optimize"):  # pragma: no cover - tickgym before 1.2
    pytest.skip("tickgym 1.2 or newer is needed", allow_module_level=True)

from tmrl_speedrun.brute_force import (  # noqa: E402
    TICK_MS,
    BruteForceError,
    Find,
    LapInputs,
    Progress,
    input_text,
    lap_from_changes,
)
from tmrl_speedrun.tick_optimizer import (  # noqa: E402
    PassStyle,
    TickSearch,
    TickSearchSettings,
    TickUnavailable,
)

ROOT = Path(__file__).resolve().parents[1]
found = importlib.util.spec_from_file_location(
    "brute_force_tool_tick", ROOT / "tools" / "brute_force.py"
)
assert found is not None and found.loader is not None
tool = importlib.util.module_from_spec(found)
sys.modules[found.name] = tool
found.loader.exec_module(tool)

GOAL = 2000.0
PASS_STYLE = PassStyle()
KIND_NAMES = {"STEER": "steer", "ACCELERATE": "accel", "BRAKE": "brake"}


def target_steer(tick: int) -> int:
    """The made-up track has one bend: steering 60 from tick 100 to 159 keeps the speed."""

    return 60 if 100 <= tick < 160 else 0


def exact_finish(lap: LapInputs, ticks: int | None = None) -> float | None:
    """The made-up car's finish in ms, to fractions of one (as TICK times it)."""

    x = v = 0.0
    for tick in range(min(lap.ticks, ticks or lap.ticks)):
        accel, brake = bool(lap.accel[tick]), bool(lap.brake[tick])
        v += (0.05 if accel and not brake else 0.0) - (0.2 if brake else 0.0)
        v *= 1.0 - 0.004 * abs(int(lap.steer[tick]) - target_steer(tick)) / 127
        v = max(v, 0.0)
        if x + v >= GOAL:
            return (tick + (GOAL - x) / v) * TICK_MS
        x += v
    return None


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


def straight_lap(ticks: int = 600) -> LapInputs:
    """Full gas, wheel straight: it loses speed in the bend."""

    return lap_from_changes([(0, "accel", 1), (0, "steer", 0), (0, "brake", 0)], 1, ticks)


def wiggly_lap(ticks: int = 600) -> LapInputs:
    """Full gas with the wheel nudged every 20 ticks: steering inputs all along the lap, as a
    real lap has (TICK refuses a window with none of a pass's inputs in it)."""

    changes = [(0, "accel", 1), (0, "brake", 0)]
    changes += [(tick, "steer", (tick // 20) % 2) for tick in range(0, ticks, 20)]
    return lap_from_changes(changes, 1, ticks)


def metrics(score: float, race_ms: int | None = None) -> Any:
    return SimpleNamespace(
        score=score, qualified=True, race_time_ms=int(score) if race_ms is None else race_ms
    )


class FakeRun:
    """A TICK run: each poll tries ``per_poll`` changes of the steering inside the window and
    keeps the fastest lap. ``lie_ms`` makes it time its better laps that much too good (a lap
    that would not play the same from the race start)."""

    def __init__(self, gym: FakeGym, passes: list[Any], stop: Any, source: Any) -> None:
        self.gym = gym
        self.low, self.high = passes[0].from_tick, passes[0].to_tick
        self.limit = stop.attempts if stop is not None else None
        self.lap = lap_of(source, self.high + 400)
        self.source_lap = self.lap.copy()
        start = exact_finish(self.lap)
        assert start is not None
        self.score = start
        initial = metrics(start)
        self._state = SimpleNamespace(
            running=True, attempts=0, failure=None, initial=initial,
            best=SimpleNamespace(revision=0, metrics=initial, actions=source),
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
            lap.steer[tick : tick + span] = np.clip(
                lap.steer[tick : tick + span] + int(rng.integers(-20, 21)), -127, 127
            )
            score = exact_finish(lap)
            if score is not None and score < self.score:
                self.lap, self.score = lap, score
                shown = score - self.gym.lie_ms
                state.best = SimpleNamespace(
                    revision=state.best.revision + 1, metrics=metrics(shown),
                    actions=actions_of(lap, int(score) // TICK_MS + 1),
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
    """Stands in for a tickgym gym: the made-up car for reset/step (how the search plays a
    lap from the race start), and TICK's brute force (``optimize``)."""

    def __init__(self, *, lie_ms: float = 0.0, refuse: Exception | None = None) -> None:
        self.map = SimpleNamespace(checkpoint_count=1)
        self.rng = np.random.default_rng(3)
        self.per_poll = 60
        self.lie_ms = lie_ms
        self.refuse = refuse
        self.runs: list[FakeRun] = []
        self.pushed: list[Any] = []

    def reset(self, seed: int) -> None:
        pass

    def step(self, ticks: int, actions: list[Any], *, restore: Any = None) -> Any:
        finish = exact_finish(lap_of(actions, ticks))
        return SimpleNamespace(
            finished=finish is not None, race=SimpleNamespace(race_time_ms=int(finish or 0))
        )

    def optimize(self, target, passes, *, conditions=(), workers=None, restart=None,
                 stop=None, seed=None, source=None) -> FakeRun:  # fmt: skip
        if self.refuse is not None:
            raise self.refuse
        assert target.checkpoint == self.map.checkpoint_count
        run = FakeRun(self, list(passes), stop, source)
        self.runs.append(run)
        return run

    def push_revision(self, actions, *, name=None, make_current=True) -> Any:  # fmt: skip
        self.pushed.append((tuple(actions), name, make_current))
        return SimpleNamespace(revision_number=len(self.pushed))


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


SETTINGS = TickSearchSettings(back_s=(1.0, 2.0), stall_s=4.0, stage_s=60.0, round_gain_ms=0.5)


def search_on(gym: FakeGym, finds: list[Find] | None = None, **kwargs: Any) -> TickSearch:
    clock = Clock()
    return TickSearch(
        gym, straight_lap(), kwargs.pop("settings", SETTINGS), clock=clock, sleep=clock.sleep,
        on_find=(finds.append if finds is not None else lambda find: None), **kwargs,
    )  # fmt: skip


def test_it_finds_time_and_keeps_laps_that_play_the_same_from_the_start() -> None:
    gym = FakeGym()
    finds: list[Find] = []
    search = search_on(gym, finds)
    start = search.check_start()
    assert search.start_score is not None and int(search.start_score) == start
    assert search.run() == "done"
    assert finds and search.progress.best_ms < start
    assert search.best_score is not None and search.best_score < search.start_score
    scores = [find.score_ms for find in finds]
    assert all(score is not None for score in scores)
    assert scores == sorted(scores, reverse=True)  # each find is faster than the last
    for find in finds:  # every kept lap plays to its time from the race start
        assert int(exact_finish(find.lap) or 0) == find.finish_ms
    assert search.best.same_as(finds[-1].lap) and search.progress.finds == len(finds)
    assert search.progress.mismatches == 0 and search.progress.tries > 0


def test_a_better_lap_that_does_not_play_the_same_is_not_kept() -> None:
    gym = FakeGym(lie_ms=50.0)  # TICK's times for its better laps are 50 ms too good
    finds: list[Find] = []
    search = search_on(gym, finds)
    start = search.check_start()
    search.run()
    assert finds == [] and search.progress.best_ms == start
    assert search.progress.mismatches > 0


def test_windows_end_at_the_finish_and_reach_further_back_each_time() -> None:
    search = search_on(FakeGym(), settings=TickSearchSettings(back_s=(3.0, 6.0, 12.0, 24.0)))
    search.progress = Progress(start_ms=20_004, best_ms=20_004)
    assert search._starts() == [1700, 1400, 800, 0]
    assert search._high() == 2001  # inputs after the finish tick change nothing
    search.progress = Progress(start_ms=9_000, best_ms=9_000)
    assert search._starts() == [600, 300, 0]  # windows past the race start are the whole lap


def test_it_stops_when_told_and_each_stage_starts_from_the_best_so_far() -> None:
    gym = FakeGym()
    kept: list[tuple[int, Find]] = []  # (TICK runs so far, the find)
    # The probe, two windows, then Stop as the third window starts.
    # Windows from 2 s before the finish (the made-up bend is in it), then the whole lap.
    settings = TickSearchSettings(back_s=(2.0,), stall_s=4.0, stage_s=60.0)
    clock = Clock()
    search = TickSearch(
        gym, wiggly_lap(), settings, clock=clock, sleep=clock.sleep,
        should_stop=lambda: len(gym.runs) >= 4,
    )  # fmt: skip
    search.on_find = lambda find: kept.append((len(gym.runs), find))
    search.check_start()
    assert search.run() == "stopped"
    assert len(gym.runs) == 4 and all(not run.state.running for run in gym.runs)
    # The second window's run started from the lap the first one ended with.
    first, second = gym.runs[1], gym.runs[2]
    last_of_first = [find for runs, find in kept if runs == 2][-1]
    high = first.high
    assert second.source_lap.steer[:high].tolist() == last_of_first.lap.steer[:high].tolist()
    assert second.low < first.low and second.high <= first.high


def test_a_window_with_none_of_a_passs_inputs_leaves_that_pass_out() -> None:
    search = search_on(FakeGym())
    search.check_start()
    lap = straight_lap(400)  # gas, brake and steering set once, at the start
    source = tickgym.InputText.parse(input_text(lap, 300))
    assert [type(one).__name__ for one in search._passes(0, 100, PASS_STYLE, source)] == [
        "SteeringPass", "AccelerationPass", "BrakePass",
    ]  # fmt: skip
    assert search._passes(50, 100, PASS_STYLE, source) == []
    wiggly = tickgym.InputText.parse(input_text(wiggly_lap(400), 300))
    assert [type(one).__name__ for one in search._passes(50, 100, PASS_STYLE, wiggly)] == [
        "SteeringPass"
    ]


def test_a_tick_that_refuses_its_brute_force_is_told_apart() -> None:
    search = search_on(FakeGym(refuse=tickgym.ProtocolError("unknown message")))
    with pytest.raises(TickUnavailable):
        search.check_start()


def test_a_start_lap_timed_differently_by_tick_is_refused() -> None:
    gym = FakeGym()
    search = search_on(gym)
    real_optimize = gym.optimize

    def off_by_one(*args: Any, **kwargs: Any) -> FakeRun:
        run = real_optimize(*args, **kwargs)
        run._state.initial = metrics(run.score, race_ms=int(run.score) + 1)
        return run

    gym.optimize = off_by_one  # type: ignore[method-assign]
    with pytest.raises(BruteForceError, match="times the start lap"):
        search.check_start()


def test_a_lap_that_does_not_finish_is_refused() -> None:
    gym = FakeGym()
    search = TickSearch(gym, straight_lap(100))  # too short to reach the goal
    with pytest.raises(BruteForceError, match="does not finish"):
        search.check_start()


# ---------------------------------------------------------------- the tool's records


def recorder(root: Path) -> Any:
    return tool.Recorder(
        root, map_uid="UID", map_name="Map", run_name="run", start_words=tool.MAP_BEST_WORDS
    )


def test_a_fraction_of_a_millisecond_is_kept_but_not_announced(tmp_path: Path, capsys) -> None:
    root = tmp_path / "brute" / "UID"
    root.mkdir(parents=True)
    lap = straight_lap(400)
    (root / tool.BEST_INPUTS).write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")
    (root / tool.BEST_RECORD).write_text(
        json.dumps({"finish_ms": 15_600, "score_ms": 15_600.4}), encoding="utf-8"
    )
    keeper = recorder(root)
    keeper.progress = Progress(start_ms=15_600, best_ms=15_600)
    capsys.readouterr()
    keeper.find(Find(lap, 15_600, (10, 59), 100, score_ms=15_600.2))
    best = json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))
    assert best["finish_ms"] == 15_600 and best["score_ms"] == 15_600.2
    assert not (root / tool.FINDS_LOG).exists() and capsys.readouterr().err == ""
    # Slower to the fraction: not the map's best.
    keeper.find(Find(lap, 15_600, (10, 59), 150, score_ms=15_600.3))
    assert json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))["score_ms"] == 15_600.2
    # A whole millisecond: said, logged and kept.
    keeper.find(Find(lap, 15_599, (10, 59), 200, score_ms=15_599.9))
    lines = (root / tool.FINDS_LOG).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["score_ms"] for line in lines] == [15_599.9]
    assert "15.599 s (exactly 15599.90 ms)" in capsys.readouterr().err
    assert json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))["finish_ms"] == 15_599


def test_a_map_best_with_no_exact_time_is_not_replaced_by_the_same_millisecond(
    tmp_path: Path,
) -> None:
    root = tmp_path / "brute" / "UID"
    root.mkdir(parents=True)
    (root / tool.BEST_INPUTS).write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")
    (root / tool.BEST_RECORD).write_text(json.dumps({"finish_ms": 15_600}), encoding="utf-8")
    keeper = recorder(root)
    keeper.find(Find(straight_lap(400), 15_600, (10, 59), 100, score_ms=15_600.2))
    assert "score_ms" not in json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))
    # Once the start lap (the map's best) is timed exactly, the same find counts.
    keeper.map_best_score = 15_600.5
    keeper.find(Find(straight_lap(400), 15_600, (10, 59), 100, score_ms=15_600.2))
    assert json.loads((root / tool.BEST_RECORD).read_text(encoding="utf-8"))["score_ms"] == 15_600.2


def test_the_best_lap_goes_into_tick_and_a_missing_collection_is_explained() -> None:
    gym = FakeGym()
    search = search_on(gym)
    search.check_start()
    search.run()
    words = tool.push_to_tick(search)
    assert words.startswith("the lap is in TICK too, as revision 1")
    actions, name, current = gym.pushed[0]
    assert actions == search.best_actions and current is False
    assert name == f"Brute force {search.progress.best_ms / 1000:.3f} s"

    def no_collection(*args: Any, **kwargs: Any) -> Any:
        raise tickgym.GymError.of(tickgym.ErrorCode.NO_INPUT_COLLECTION, "none is opened")

    gym.push_revision = no_collection  # type: ignore[method-assign]
    assert "open an input collection of this map in TICK" in tool.push_to_tick(search)


def test_a_test_run_of_the_brute_force_is_not_a_tick_user(monkeypatch) -> None:
    def process(pid: int, words: list[str]) -> Any:
        return SimpleNamespace(info={"pid": pid, "name": "python.exe", "cmdline": words})

    running = [
        process(11, ["python", "-m", "pytest", "tests/test_brute_force.py"]),
        process(12, ["python", "C:/project/tools/brute_force.py", "run", "--map-uid", "UID"]),
    ]
    fake = SimpleNamespace(
        Process=lambda pid: SimpleNamespace(parents=lambda: []),
        process_iter=lambda attrs: iter(running),
    )
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert tool.tick_users(own_pid=1) == ["brute_force.py (UID)"]
    running.pop()
    assert tool.tick_users(own_pid=1) == []
