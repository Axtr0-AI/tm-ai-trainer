"""The whole-lap beam search (src/tmrl_speedrun/beam_search.py, tools/beam_search.py) on the
made-up simulator of tests/test_brute_force.py: it finds time, keeps only laps that finish
the same from the race start, never ends slower than its start lap, lets every save point
go, stops when told, and the tool keeps the map's brute-force best only when faster."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from tmrl_speedrun.beam_search import FINISH_MARK, BeamSearch, BeamSettings, Run, Try
from tmrl_speedrun.brute_force import CarState, Find, LapInputs

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    found = importlib.util.spec_from_file_location(name, path)
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[name] = module
    found.loader.exec_module(module)
    return module


fake = _load("brute_force_tests_for_beam", ROOT / "tests" / "test_brute_force.py")
beam_tool = _load("beam_search_tool", ROOT / "tools" / "beam_search.py")

SMALL = BeamSettings(width=8, chunk_ticks=10, judge_ticks=30, late_ticks=30, random_tries=2, seed=3)


def search_on(drivers, lap: LapInputs, settings: BeamSettings = SMALL, **kwargs) -> BeamSearch:
    return BeamSearch(drivers, lap, settings, **kwargs)


def test_it_finds_time_and_the_lap_finishes_the_same_from_the_start() -> None:
    session = fake.FakeSession()
    finds: list[Find] = []
    search = search_on([fake.FakeDriver(session) for _ in range(3)], fake.straight_lap(),
                       on_find=finds.append)  # fmt: skip
    start = search.check_start()
    result = search.run(rounds=2)
    search.close()
    best = search.progress.best_ms
    assert result in {"done", "dry"}
    assert best < start - 5, (start, best)
    assert finds and finds[-1].finish_ms == best
    assert [find.finish_ms for find in finds] == sorted(
        {find.finish_ms for find in finds}, reverse=True
    )
    # The best lap plays from the race start in a fresh simulator to the same time.
    again = fake.FakeDriver(fake.FakeSession()).drive(search.best, None, search.best.ticks - 1)
    assert again == best
    assert search.best.steer[100:160].mean() > 5  # the wheel toward the bend's line
    assert search.progress.mismatches == 0
    assert not session.points  # every save point was let go


def test_with_only_the_start_laps_own_inputs_it_ends_where_it_began() -> None:
    session = fake.FakeSession()
    plain = BeamSettings(
        width=3, chunk_ticks=10, judge_ticks=30, late_ticks=30, shifts=(), nudges=(),
        half_nudges=(), lift_ticks=0, brake_ticks=0, random_tries=0,
    )  # fmt: skip
    marks: list[float | None] = []
    search = search_on([fake.FakeDriver(session)], fake.straight_lap(), plain,
                       on_progress=lambda progress: marks.append(progress.pure_mark))  # fmt: skip
    start = search.check_start()
    assert search.run(rounds=3) == "dry"
    search.close()
    assert search.progress.best_ms == start
    # The start lap's own run is kept to its finish, on its own path (a mark of 0 ticks).
    kept = [mark for mark in marks if mark is not None]
    assert len(kept) >= 20
    assert all(abs(mark) < 1e-6 or abs(mark - FINISH_MARK) < 1e-6 for mark in kept)
    assert not session.points


def test_a_faster_finish_that_does_not_play_the_same_from_the_start_is_not_kept() -> None:
    session = fake.FakeSession()
    # From a save point this made-up simulator says every lap is 5 ms faster than it is.
    search = search_on([fake.FakeDriver(session, cheat_ms=5)], fake.straight_lap())
    start = search.check_start()
    search.run(rounds=1)
    search.close()
    assert search.progress.mismatches > 0
    assert search.progress.best_ms <= start
    finish = fake.FakeDriver(fake.FakeSession()).drive(search.best, None, search.best.ticks - 1)
    assert finish == search.progress.best_ms
    assert not session.points


def test_it_stops_when_told_and_lets_its_save_points_go() -> None:
    session = fake.FakeSession()
    box: list[BeamSearch] = []
    search = search_on(
        [fake.FakeDriver(session) for _ in range(2)], fake.straight_lap(),
        should_stop=lambda: bool(box) and box[0].progress.tries >= 300,
    )  # fmt: skip
    box.append(search)
    search.check_start()
    assert search.run(rounds=3) == "stopped"
    search.close()
    assert 300 <= search.progress.tries < 2000
    assert not session.points


def test_the_tool_keeps_the_maps_best_only_when_faster(tmp_path: Path) -> None:
    root = tmp_path / "runs" / "brute" / "uid"
    keeper = beam_tool.Keeper(root, map_uid="uid", map_name="Map", run_name="run",
                              start_words="the AI's lap")  # fmt: skip
    lap = fake.straight_lap(400)
    (root / "best-inputs.txt").write_text("old\n", encoding="utf-8")
    (root / "best.json").write_text(json.dumps({"finish_ms": 2500}), encoding="utf-8")
    keeper.find(Find(lap, 2600, (10, 19), 50))  # slower than the map's best
    assert (root / "best-inputs.txt").read_text(encoding="utf-8") == "old\n"
    assert (root / "beam" / "best-inputs.txt").is_file()
    keeper.find(Find(lap, 2400, (10, 19), 90))
    record = json.loads((root / "best.json").read_text(encoding="utf-8"))
    assert record["finish_ms"] == 2400 and "beam" in record["engine"]
    assert (root / "best-inputs.txt").read_text(encoding="utf-8") != "old\n"
    lines = (root / "beam" / "finds.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["finish_ms"] for line in lines] == [2600, 2400]


def test_the_start_laps_inputs_are_held_on_when_the_lap_is_short() -> None:
    session = fake.FakeSession()
    lap = fake.straight_lap(300)  # finishes at about tick 283: too short to judge past it
    search = search_on([fake.FakeDriver(session)], lap)
    search.check_start()
    search._prepare()
    assert search.ticks > 300
    assert np.all(search.lap.accel[300:]) and np.all(search.lap.steer[300:] == 0)


# ---------------------------------------------------------------- runs that are ahead


def a_run(lead: float | None = None, tick: int = 50) -> Run:
    empty = np.zeros(1, dtype=np.int16)
    return Run(tick, None, None, empty, empty.astype(bool), empty.astype(bool), 0, False, 0.0, lead)


def a_try(run: Run, x: float, mark: float, lead: float, speed: float = 10.0) -> Try:
    made = Try(run, fake.straight_lap(50), 10, 40, 0, False, "t", mark=mark, lead=lead)
    made.state = CarState(None, (x, 0.0, 0.0), speed, 0, (speed, 0.0, 0.0))
    return made


def test_the_run_furthest_ahead_is_kept_whatever_its_mark() -> None:
    parent = a_run()
    fast = a_try(parent, 100.0, mark=5.0, lead=0.1)  # brief speed: a high mark
    faster = a_try(parent, 101.0, mark=4.0, lead=0.2)
    ahead = a_try(parent, 102.0, mark=1.0, lead=3.0)  # 3 ticks ahead, slower just now
    drivers = [fake.FakeDriver(fake.FakeSession())]
    plain = search_on(drivers, fake.straight_lap(), BeamSettings(width=2))
    assert plain._select([fast, faster, ahead]) == [fast, faster]
    slots = search_on(drivers, fake.straight_lap(), BeamSettings(width=2, lead_slots=1))
    assert slots._select([fast, faster, ahead]) == [ahead, fast]


def test_the_runs_furthest_ahead_get_more_and_bigger_tries() -> None:
    settings = BeamSettings(width=4, judge_ticks=30, late_ticks=30, lead_slots=1, lead_tries=7)
    search = search_on([fake.FakeDriver(fake.FakeSession())], fake.straight_lap(), settings)
    search.check_start()
    search._prepare()
    behind, ahead = a_run(lead=0.5), a_run(lead=2.0)
    search._mark_leaders([behind, ahead])
    assert (behind.leader, ahead.leader) == (False, True)
    tries = [search._tries(run) for run in (behind, ahead)]
    assert len(tries[1]) - len(tries[0]) == 7
    assert sum(made.label == "leader" for made in tries[1]) == 7


def test_a_car_a_little_off_the_line_counts_when_the_limit_allows() -> None:
    for off_m, counts in ((6.0, False), (12.0, True)):
        settings = BeamSettings(judge_ticks=30, late_ticks=30, off_m=off_m)
        search = search_on([fake.FakeDriver(fake.FakeSession())], fake.straight_lap(), settings)
        search.check_start()
        search._prepare()
        x, speed = float(search.ghost.positions[100][0]), float(search.ghost.speeds[100])
        mark, lead = search._mark(100, CarState(None, (x, 8.0, 0.0), speed, 0, (speed, 0, 0)))
        assert (mark is not None) == counts
        if counts:
            assert lead is not None and abs(lead) < 0.5


def test_tries_are_judged_by_their_place_until_the_finish_is_close() -> None:
    settings = BeamSettings(judge_ticks=100, late_ticks=30, finish_judged_ticks=50)
    search = search_on([fake.FakeDriver(fake.FakeSession())], fake.straight_lap(), settings)
    search.check_start()
    search._prepare()
    finish = search.finish_tick
    assert search._judge_tick(finish - 300) == (finish - 200, False)
    assert search._judge_tick(finish - 100) == (finish - 3, False)  # not past the path's end
    assert search._judge_tick(finish - 40) == (finish + 30, True)
    old = search_on([fake.FakeDriver(fake.FakeSession())], fake.straight_lap(),
                    BeamSettings(judge_ticks=100, late_ticks=30))  # fmt: skip
    old.check_start()
    old._prepare()
    assert old._judge_tick(finish - 100) == (finish + 30, True)


def test_with_runs_kept_for_being_ahead_it_still_finds_time_and_lets_points_go() -> None:
    session = fake.FakeSession()
    settings = BeamSettings(
        width=8, chunk_ticks=10, judge_ticks=30, late_ticks=30, random_tries=2, seed=5,
        speed_weight_s=0.3, off_m=12.0, across_share=0.25, lead_slots=3, lead_tries=5,
        finish_judged_ticks=20,
    )  # fmt: skip
    search = search_on([fake.FakeDriver(session) for _ in range(2)], fake.straight_lap(), settings)
    start = search.check_start()
    search.run(rounds=1)
    search.close()
    assert search.progress.best_ms < start
    again = fake.FakeDriver(fake.FakeSession()).drive(search.best, None, search.best.ticks - 1)
    assert again == search.progress.best_ms
    assert not session.points
