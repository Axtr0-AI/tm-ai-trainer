from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

import tmrl_speedrun.forever_league as league
from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_monitor import RunMonitor
from tmrl_speedrun.forever_training import (
    CHAMPION_ACTOR_FILE,
    EVENTS_FILE,
    RUN_FILE,
    SESSION_LIMITS_FILE,
    STATE_FILE,
    STATUS_FILE,
    SessionLimits,
    write_run_config,
)
from tmrl_speedrun.tickgym_environment import (
    BEST_LAP_INPUTS_FILE,
    BEST_LAP_PATH_FILE,
    BEST_LAP_RECORD_FILE,
    COMPARE_CHECKPOINTS,
    COMPARE_SHARE,
    DEFAULT_STEERING,
    FURTHEST_RUN_INPUTS_FILE,
    FURTHEST_RUN_PATH_FILE,
    FURTHEST_RUN_RECORD_FILE,
    TickGymSettings,
    read_run_backend,
    record_run_backend,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_trainer_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_league", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_default_members_get_their_own_names_seeds_and_recipes() -> None:
    members = league.default_members("lg", 12)
    assert [member.name for member in members[:3]] == ["lg-m01", "lg-m02", "lg-m03"]
    assert len({member.seed_offset for member in members}) == 12
    assert all(member.seed_offset > 0 for member in members)
    recipe = league.DEFAULT_RECIPE
    assert [(member.config, member.alpha_multiplier) for member in members[:10]] == list(recipe)
    assert (members[10].config, members[10].alpha_multiplier) == recipe[0]  # wraps around
    same = league.default_members("lg", 2, recipe=((league.FAST_CONFIG, 1.0),))
    assert {member.config for member in same} == {league.FAST_CONFIG}
    for bad in (0, league.MAX_MEMBERS + 1, True):
        with pytest.raises(league.LeagueError):
            league.default_members("lg", bad)


def test_every_recipe_config_exists_and_can_share_a_league() -> None:
    names = sorted({config for config, _ in league.DEFAULT_RECIPE})
    configs = {name: load_config(ROOT / name) for name in names}
    league.check_compatible(configs)
    first = configs[names[0]]
    other_reward = dataclasses.replace(
        first, reward=dataclasses.replace(first.reward, finish=first.reward.finish + 1)
    )
    with pytest.raises(league.LeagueError, match=r"differ in \[reward\]"):
        league.check_compatible({"a": first, "b": other_reward})
    other_net = dataclasses.replace(
        first, algorithm=dataclasses.replace(first.algorithm, gamma=0.9)
    )
    with pytest.raises(league.LeagueError, match=r"algorithm\.gamma"):
        league.check_compatible({"a": first, "b": other_net})
    with pytest.raises(league.LeagueError):
        league.check_compatible({})


def test_league_and_membership_are_recorded_in_the_run_file(tmp_path: Path) -> None:
    run_file = tmp_path / RUN_FILE
    assert league.read_league_spec(run_file) is None
    assert league.read_member_record(run_file) is None
    write_run_config(tmp_path, "configs/x.toml")
    backend = TickGymSettings(map_path=tmp_path / "a.Map.Gbx")
    record_run_backend(run_file, backend)
    spec = league.LeagueSpec(members=league.default_members("lg", 3), source_run="seed-run")
    league.record_league_spec(run_file, spec)
    assert league.read_league_spec(run_file) == spec
    assert read_run_backend(run_file) == backend  # the rest of the record is kept
    member = league.MemberRecord(league="lg", seed_offset=4, alpha_multiplier=2.0)
    league.record_member(run_file, member)
    assert league.read_member_record(run_file) == member
    raw = json.loads(run_file.read_text(encoding="utf-8"))
    raw["league"] = {"members": []}
    run_file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(league.LeagueError):
        league.read_league_spec(run_file)


def test_board_keeps_only_the_fastest_champion(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    board = league.FileChampionBoard(tmp_path)
    assert board.read() is None

    def publish(member: str, time_ms: float, marker: float) -> bool:
        return board.publish(
            member=member,
            time_ms=time_ms,
            learner={"actor": {"w": torch.tensor([marker])}},
            actor_payload={"marker": marker},
        )

    assert publish("a", 53_000.0, 1.0)
    assert (board.read() or {})["protocol"] == "single_start_v1"
    assert not publish("b", 53_000.0, 2.0)  # a tie keeps the first
    assert not publish("b", 53_400.0, 2.0)
    assert publish("b", 52_900.0, 3.0)
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"], record["sequence"]) == ("b", 52_900.0, 2)
    state, loaded = board.load()
    assert loaded == record and float(state["actor"]["w"][0]) == 3.0
    actor_file = torch.load(tmp_path / CHAMPION_ACTOR_FILE, weights_only=False)
    assert actor_file == {"marker": 3.0}
    # A time measured another way replaces the champion even when it is slower.
    assert board.publish(
        member="c", time_ms=53_300.0, learner={}, actor_payload={}, protocol="start_variants_v1x5"
    )
    record = board.read()
    assert record is not None
    assert (record["member"], record["protocol"], record["sequence"]) == (
        "c", "start_variants_v1x5", 3,
    )  # fmt: skip
    assert not board.publish(
        member="d", time_ms=53_400.0, learner={}, actor_payload={}, protocol="start_variants_v1x5"
    )


def test_a_member_stops_when_its_controller_goes_quiet(tmp_path: Path) -> None:
    heartbeat = tmp_path / league.HEARTBEAT_FILE
    league.touch(heartbeat)
    now = heartbeat.stat().st_mtime
    reasons: list[str] = []
    stopped = [False]
    clock = [now + 5.0]
    watch = league.ControllerWatch(
        lambda: stopped[0], reasons.append, heartbeat, stale_s=60.0, every=3,
        clock=lambda: clock[0],
    )  # fmt: skip
    assert [watch() for _ in range(6)] == [False] * 6
    clock[0] = now + 61.0
    assert [watch(), watch()] == [False, False]  # only every third call looks
    assert watch() is True
    assert reasons == ["the league controller is no longer running"]
    stopped[0] = True
    assert watch() is True and len(reasons) == 1  # an ordinary stop wins
    missing = league.ControllerWatch(lambda: False, reasons.append, tmp_path / "gone", every=1)
    assert missing() is True


# ----------------------------------------------------------------------------------------
# Merging the members into one run folder
# ----------------------------------------------------------------------------------------


def _append(path: Path, *events: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _lap(number: int, finish_ms: int | None) -> dict[str, Any]:
    return {
        "event": "training_episode",
        "episode": number,
        "finish_time_ms": finish_ms,
        "reason": "finish" if finish_ms else "stuck",
        "steps": 1_000,
        "duration_s": 5.0,
        "metrics": {"q_mean": 100.0, "critic_loss": 0.02},
    }


def _test(decision: str, candidate: float, champion: float, episode: int) -> dict[str, Any]:
    return {
        "event": "evaluation",
        "decision": decision,
        "candidate_mean_ms": candidate,
        "champion_mean_ms": champion,
        "candidate_ms": [int(candidate)],
        "champion_ms": [int(champion)],
        "training_episode": episode,
    }


def _member_status(root: Path, **counters: Any) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / STATUS_FILE).write_text(
        json.dumps(
            {
                "counters": {"online_updates": 50, "episodes_since_eval": 3, **counters},
                "replay_rows": 1_000,
                "champion_mean_ms": 53_000.0,
                "champion": {"origin": "source"},
            }
        ),
        encoding="utf-8",
    )


def _aggregator(tmp_path: Path, clock: list[float], lines: list[str]) -> Any:
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    root = tmp_path / "lg"
    root.mkdir(exist_ok=True)
    return league.LeagueAggregator(
        root, tmp_path, spec, eval_every_episodes=10, log=lines.append, clock=lambda: clock[0]
    )


def test_a_leagues_status_says_what_its_cars_score_a_lap_that_does_not_finish(
    tmp_path: Path,
) -> None:
    # 2026-12-04: a league's status left it out, so the panel read a 7:39.853 finish on a
    # ten-lap map as a lap that did not finish (over the usual 120 s).
    clock, lines = [100.0], []
    aggregator = _aggregator(tmp_path, clock, lines)
    aggregator.start_session()
    for car in ("lg-m01", "lg-m02"):
        _member_status(tmp_path / car)
        status_file = tmp_path / car / STATUS_FILE
        car_status = json.loads(status_file.read_text(encoding="utf-8"))
        status_file.write_text(json.dumps({**car_status, "nonfinish_score_ms": 990_000}))
    aggregator.poll(active={"lg-m01", "lg-m02"})

    status = json.loads((tmp_path / "lg" / STATUS_FILE).read_text(encoding="utf-8"))
    assert status["nonfinish_score_ms"] == 990_000


def test_aggregator_merges_laps_and_tests_into_one_run(tmp_path: Path) -> None:
    clock, lines = [100.0], []
    first, second = tmp_path / "lg-m01", tmp_path / "lg-m02"
    # History from before this session is not merged again.
    _append(first / EVENTS_FILE, _lap(1, 54_000))
    aggregator = _aggregator(tmp_path, clock, lines)
    aggregator.start_session()
    assert aggregator.note == "preparing"

    _append(first / EVENTS_FILE, _lap(2, 53_500), _lap(3, None))
    _append(second / EVENTS_FILE, _lap(1, 53_200), _lap(2, 53_800))
    _member_status(first, promotions=1, adoptions=0, rollbacks=2)
    _member_status(second, promotions=0, adoptions=1, rollbacks=0)
    clock[0] = 110.0
    aggregator.poll(active={"lg-m01", "lg-m02"})
    assert aggregator.note == "training"
    merged = RunMonitor(tmp_path / "lg")
    merged.poll()
    assert [lap.episode for lap in merged.laps] == [1, 2, 3, 4]
    assert sum(1 for lap in merged.laps if lap.finish_ms) == 3
    # Four laps of 50 s of racing arrived in 10 s of real time: 20x combined.
    assert merged.training_speed() == pytest.approx(20.0)
    status = json.loads((tmp_path / "lg" / STATUS_FILE).read_text(encoding="utf-8"))
    assert status["running"] is True
    assert status["counters"]["training_episodes"] == 4
    assert status["counters"]["training_finishes"] == 3
    assert status["counters"]["best_training_finish_ms"] == 53_200
    assert status["counters"]["online_updates"] == 100 and status["replay_rows"] == 2_000
    assert status["counters"]["rollbacks"] == 2 and status["counters"]["adoptions"] == 1
    assert status["session"]["training_laps"] == 4
    assert status["league"]["running_members"] == 2
    assert [row["name"] for row in status["league"]["members"]] == ["lg-m01", "lg-m02"]
    assert status["eval_every_episodes"] == 10

    assert "nonfinish_score_ms" not in status  # no car says: a league's status as before

    # The league's champion is whatever the members' board says. The first publication
    # only establishes the starting time.
    pytest.importorskip("torch")
    board = league.FileChampionBoard(tmp_path / "lg")

    def publish(member: str, time_ms: float, protocol: str = "p") -> None:
        assert board.publish(
            member=member, time_ms=time_ms, learner={}, actor_payload={}, protocol=protocol
        )

    publish("lg-m01", 53_000.0)
    _append(first / EVENTS_FILE, _test("keep", 53_300.0, 53_000.0, 3))
    clock[0] = 111.0
    aggregator.poll(active={"lg-m01", "lg-m02"})
    assert aggregator.best_time_ms == 53_000.0 and aggregator.promotions == 0
    assert any("champion timed at 53.000s by lg-m01" in line for line in lines)
    # A faster champion on the board is a league promotion, shown on the test that found it.
    publish("lg-m02", 52_950.0)
    _append(second / EVENTS_FILE, _test("promote", 52_960.0, 53_010.0, 2))
    clock[0] = 111.5
    aggregator.poll(active={"lg-m01", "lg-m02"})
    assert aggregator.best_time_ms == 52_950.0 and aggregator.best_member == "lg-m02"
    assert aggregator.promotions == 1
    # A member's own promotion that is not the league's fastest is not a league promotion.
    _append(first / EVENTS_FILE, _test("promote", 52_990.0, 53_000.0, 4))
    clock[0] = 112.0
    aggregator.poll(active={"lg-m01"})
    merged.poll()
    assert [test.decision for test in merged.tests] == ["keep", "promote", "keep"]
    assert merged.tests[1].candidate_mean_ms == 52_950.0  # the board's time for it
    assert merged.tests[1].champion_mean_ms == 53_000.0
    assert merged.tests[2].champion_mean_ms == 52_950.0
    assert merged.latest_champion_mean_s() == pytest.approx(52.95)
    assert aggregator.promotions == 1
    assert any("lg-m02 found a faster champion: 52.950s" in line for line in lines)
    # A champion timed with another protocol replaces the time without being a promotion.
    publish("lg-m01", 53_100.0, protocol="q")
    clock[0] = 112.5
    aggregator.poll(active={"lg-m01"})
    assert aggregator.best_time_ms == 53_100.0 and aggregator.promotions == 1
    publish("lg-m02", 52_950.0, protocol="p")
    clock[0] = 113.0
    aggregator.poll(active={"lg-m01"})
    assert aggregator.best_time_ms == 52_950.0 and aggregator.promotions == 1

    aggregator.end_session("stopped (stop file)")
    merged.poll()
    assert merged.last_session_outcome == "stopped (stop file)"
    status = json.loads((tmp_path / "lg" / STATUS_FILE).read_text(encoding="utf-8"))
    assert status["running"] is False and status["champion_mean_ms"] == 52_950.0

    # A later session continues the totals instead of starting again.
    again = _aggregator(tmp_path, clock, lines)
    assert (again.total_laps, again.total_tests, again.promotions) == (4, 3, 1)
    assert again.best_training_finish_ms == 53_200


def test_aggregator_applies_session_limits_and_keeps_the_fastest_lap(tmp_path: Path) -> None:
    clock, lines = [0.0], []
    aggregator = _aggregator(tmp_path, clock, lines)
    aggregator.start_session()
    limits_file = tmp_path / "lg" / SESSION_LIMITS_FILE
    assert aggregator.limit_reached(limits_file) is None
    SessionLimits(max_training_laps=2).write(limits_file)
    _append(tmp_path / "lg-m01" / EVENTS_FILE, _lap(1, 53_500), _lap(2, 53_400))
    for name, time_ms in (("lg-m01", 53_400), ("lg-m02", 53_100)):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / BEST_LAP_INPUTS_FILE).write_text(f"inputs of {name}", encoding="utf-8")
        (tmp_path / name / BEST_LAP_PATH_FILE).write_text(f"path of {name}", encoding="utf-8")
        (tmp_path / name / BEST_LAP_RECORD_FILE).write_text(
            json.dumps({"finish_ms": time_ms}), encoding="utf-8"
        )
    clock[0] = 5.0
    aggregator.poll(active={"lg-m01"})
    reason = aggregator.limit_reached(limits_file) or ""
    assert "lap limit reached after 2 training laps" in reason
    kept = json.loads((tmp_path / "lg" / BEST_LAP_RECORD_FILE).read_text(encoding="utf-8"))
    assert kept == {"finish_ms": 53_100, "member": "lg-m02"}
    assert (tmp_path / "lg" / BEST_LAP_INPUTS_FILE).read_text(encoding="utf-8") == (
        "inputs of lg-m02"
    )

    SessionLimits(max_minutes=1.0).write(limits_file)
    assert aggregator.limit_reached(limits_file) is None
    clock[0] = 61.0
    assert "time limit" in (aggregator.limit_reached(limits_file) or "")
    SessionLimits(stop_below_ms=53_000).write(limits_file)
    assert aggregator.limit_reached(limits_file) is None
    aggregator.best_time_ms = 52_999.0
    assert "champion reached 52.999s" in (aggregator.limit_reached(limits_file) or "")


def test_a_cars_fastest_lap_is_copied_only_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    aggregator = _aggregator(tmp_path, [0.0], [])
    car, root = tmp_path / "lg-m01", tmp_path / "lg"
    car.mkdir()

    def write_lap(time_ms: int, *, path: bool = True, moved_s: float = 0.0) -> None:
        # As a car writes its lap: inputs, path, and its record last.
        files = [(BEST_LAP_INPUTS_FILE, f"inputs {time_ms}")]
        files += [(BEST_LAP_PATH_FILE, f"path {time_ms}")] if path else []
        files += [(BEST_LAP_RECORD_FILE, json.dumps({"finish_ms": time_ms}))]
        for name, text in files:
            (car / name).write_text(text, encoding="utf-8")
            if moved_s:
                when = (car / name).stat().st_mtime + moved_s
                os.utime(car / name, (when, when))

    def kept() -> int | None:
        try:
            return json.loads((root / BEST_LAP_RECORD_FILE).read_text("utf-8"))["finish_ms"]
        except OSError:
            return None

    def leftovers() -> list[str]:
        return [path.name for path in root.iterdir() if path.name.endswith(".tmp")]

    # No path (the car is still writing it): nothing is copied, and the best is not moved.
    write_lap(53_400, path=False)
    aggregator._keep_best_lap()
    assert kept() is None and not (root / BEST_LAP_INPUTS_FILE).exists()
    # A path of another lap, a minute older than the record: not this lap's.
    (car / BEST_LAP_PATH_FILE).write_text("path of another lap", encoding="utf-8")
    earlier = (car / BEST_LAP_RECORD_FILE).stat().st_mtime - 60
    os.utime(car / BEST_LAP_PATH_FILE, (earlier, earlier))
    aggregator._keep_best_lap()
    assert kept() is None
    # A new lap's inputs and path whose record is not written yet: the record is the
    # older lap's, so nothing is copied either.
    write_lap(53_300)
    os.utime(car / BEST_LAP_RECORD_FILE, (earlier, earlier))
    aggregator._keep_best_lap()
    assert kept() is None
    # The three written together: copied, and no file of the copying is left.
    write_lap(53_300)
    aggregator._keep_best_lap()
    assert kept() == 53_300 and (root / BEST_LAP_PATH_FILE).read_text("utf-8") == "path 53300"
    assert (root / BEST_LAP_INPUTS_FILE).read_text("utf-8") == "inputs 53300"
    assert leftovers() == []
    # A lap the car writes while the league copies the one before: left for the next look.
    write_lap(53_100)
    real_copy = shutil.copyfile

    def car_writes_meanwhile(source: Any, target: Any) -> None:
        real_copy(source, target)
        write_lap(53_000, moved_s=2.0)

    monkeypatch.setattr(league.shutil, "copyfile", car_writes_meanwhile)
    aggregator._keep_best_lap()
    assert kept() == 53_300 and leftovers() == []
    assert (root / BEST_LAP_PATH_FILE).read_text("utf-8") == "path 53300"
    monkeypatch.undo()
    aggregator._keep_best_lap()
    assert kept() == 53_000 and (root / BEST_LAP_PATH_FILE).read_text("utf-8") == "path 53000"


def test_the_league_keeps_the_furthest_run_of_its_cars(tmp_path: Path) -> None:
    aggregator = _aggregator(tmp_path, [0.0], [])
    root = tmp_path / "lg"

    def write_run(name: str, share: float, **more: Any) -> None:
        # As a car keeps its furthest run: inputs, path, and its record last.
        car = tmp_path / name
        car.mkdir(exist_ok=True)
        (car / FURTHEST_RUN_INPUTS_FILE).write_text(f"inputs {name} {share}", "utf-8")
        (car / FURTHEST_RUN_PATH_FILE).write_text(f"path {name} {share}", "utf-8")
        record = {"compare": COMPARE_SHARE, "share": share, "checkpoints": 2, **more}
        (car / FURTHEST_RUN_RECORD_FILE).write_text(json.dumps(record), "utf-8")

    def kept() -> dict[str, Any]:
        return json.loads((root / FURTHEST_RUN_RECORD_FILE).read_text("utf-8"))

    write_run("lg-m01", 0.41)
    write_run("lg-m02", 0.63)
    aggregator._keep_furthest_run()
    # The furthest of the two, its inputs and path with it, and nothing half-written left.
    assert kept() == {"compare": COMPARE_SHARE, "share": 0.63, "checkpoints": 2, "member": "lg-m02"}
    assert (root / FURTHEST_RUN_INPUTS_FILE).read_text("utf-8") == "inputs lg-m02 0.63"
    assert (root / FURTHEST_RUN_PATH_FILE).read_text("utf-8") == "path lg-m02 0.63"
    assert not [path.name for path in root.iterdir() if path.name.endswith(".tmp")]
    # A car that gets further than before, but not as far as the league's: left where it is.
    write_run("lg-m01", 0.55)
    aggregator._keep_furthest_run()
    assert kept()["member"] == "lg-m02"
    # One that gets further than every run so far is copied.
    write_run("lg-m01", 0.7)
    aggregator._keep_furthest_run()
    assert kept()["member"] == "lg-m01" and kept()["share"] == 0.7
    assert (root / FURTHEST_RUN_INPUTS_FILE).read_text("utf-8") == "inputs lg-m01 0.7"
    # The cars' own rule decides: on a no-lap map checkpoints first, then metres.
    write_run("lg-m02", 0.1, compare=COMPARE_CHECKPOINTS, checkpoints=3, line_m=50.0)
    aggregator._keep_furthest_run()
    assert kept()["member"] == "lg-m02" and kept()["compare"] == COMPARE_CHECKPOINTS
    write_run("lg-m01", 0.9, compare=COMPARE_CHECKPOINTS, checkpoints=2, line_m=900.0)
    aggregator._keep_furthest_run()
    assert kept()["member"] == "lg-m02"


def test_a_league_stalls_after_enough_minutes_without_a_faster_champion(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    clock, lines = [0.0], []
    aggregator = _aggregator(tmp_path, clock, lines)
    aggregator.start_session()
    limits_file = tmp_path / "lg" / SESSION_LIMITS_FILE
    SessionLimits(polish_after_stall_minutes=10.0).write(limits_file)
    board = league.FileChampionBoard(tmp_path / "lg")

    def publish(member: str, time_ms: float) -> None:
        assert board.publish(
            member=member, time_ms=time_ms, learner={}, actor_payload={}, protocol="p"
        )

    # Without any champion there is nothing to fine-tune, however long it takes.
    clock[0] = 3_600.0
    assert aggregator.limit_reached(limits_file) is None
    # The first champion starts the count; a faster one starts it again.
    publish("lg-m01", 53_000.0)
    aggregator.poll(active={"lg-m01", "lg-m02"})
    clock[0] += 9 * 60.0
    assert aggregator.limit_reached(limits_file) is None
    publish("lg-m02", 52_900.0)
    aggregator.poll(active={"lg-m01", "lg-m02"})
    clock[0] += 9 * 60.0
    assert aggregator.limit_reached(limits_file) is None
    clock[0] += 61.0
    reason = aggregator.limit_reached(limits_file) or ""
    assert reason.startswith(league.STALL_REASON) and "10 min" in reason
    # A new session counts from its own start, not from the champion's age.
    aggregator.start_session()
    assert aggregator.limit_reached(limits_file) is None
    # Switched off, a stalled league trains on.
    clock[0] += 3_600.0
    SessionLimits().write(limits_file)
    assert aggregator.limit_reached(limits_file) is None


# ----------------------------------------------------------------------------------------
# The trainer tool
# ----------------------------------------------------------------------------------------


def test_cli_creates_a_league_once_and_refuses_bad_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    parser = tool.build_parser()
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    base = ["train", "--run-name", "lg", "--league-members", "3"]

    with pytest.raises(SystemExit, match="headless gyms"):
        tool.create_league(runs / "lg", parser.parse_args(base))
    gym = [*base, "--backend", "tickgym", "--map", str(map_file), "--source-run", "seed"]
    spec = tool.create_league(runs / "lg", parser.parse_args(gym))
    assert [member.name for member in spec.members] == ["lg-m01", "lg-m02", "lg-m03"]
    assert spec.source_run == "seed"
    run_file = runs / "lg" / RUN_FILE
    assert league.read_league_spec(run_file) == spec
    backend = read_run_backend(run_file)
    assert backend is not None and backend.map_path == map_file.resolve()
    # The league's first config is what tools that expect one config per run show.
    assert json.loads(run_file.read_text(encoding="utf-8"))["config"] == spec.members[0].config
    with pytest.raises(SystemExit, match="already exists"):
        tool.create_league(runs / "lg", parser.parse_args(gym))

    one_config = [*gym, "--league-config", str(ROOT / league.STEADY_CONFIG)]
    one_config[2] = "same"
    same = tool.create_league(runs / "same", parser.parse_args(one_config))
    assert {member.config for member in same.members} == {league.STEADY_CONFIG}

    (runs / "single").mkdir()
    (runs / "single" / STATE_FILE).write_bytes(b"")
    single = [*gym]
    single[2] = "single"
    with pytest.raises(SystemExit, match="already exists as a single run"):
        tool.create_league(runs / "single", parser.parse_args(single))

    # Members are started with options the parser accepts, and are not leagues themselves.
    member_args = parser.parse_args(
        [
            "train", "--run-name", "lg-m01", "--league", "lg", "--league-heartbeat",
            "--torch-threads", "1", "--member-seed-offset", "1", "--alpha-multiplier", "2.0",
        ]
    )  # fmt: skip
    assert (member_args.league, member_args.league_heartbeat) == ("lg", True)
    assert member_args.alpha_multiplier == 2.0 and member_args.league_members is None


def test_a_from_scratch_league_is_recorded_and_passed_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    parser = tool.build_parser()
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    args = parser.parse_args(
        [
            "train", "--run-name", "big", "--league-members", "10", "--league-recipe", "big",
            "--backend", "tickgym", "--map", str(map_file),
            "--fresh", "--no-rollback", "--adopt-margin-ms", "300",
        ]
    )  # fmt: skip
    spec = tool.create_league(runs / "big", args)
    assert (spec.fresh, spec.rollback, spec.adopt_margin_ms, spec.source_run) == (
        True, False, 300.0, None,
    )  # fmt: skip
    assert [(member.config, member.alpha_multiplier) for member in spec.members] == list(
        league.BIG_RECIPE
    )
    assert league.read_league_spec(runs / "big" / RUN_FILE) == spec
    # Every recipe in the big family shares one network, so its cars can swap champions.
    configs = {name: load_config(ROOT / name) for name, _ in league.BIG_RECIPE}
    league.check_compatible(configs)
    assert {config.algorithm.hidden_sizes for config in configs.values()} == {(256, 256)}
    assert all(config.policy_guard is None for config in configs.values())
    # An older record without the new keys is an ordinary league.
    plain = league.LeagueSpec.from_json({"members": [spec.members[0].to_json()]})
    assert (plain.fresh, plain.rollback, plain.adopt_margin_ms) == (False, True, None)

    # A single run records the choice once and keeps it on later starts.
    single = runs / "solo"
    plain_args = parser.parse_args(["train", "--run-name", "solo"])
    free_args = parser.parse_args(["train", "--run-name", "solo", "--no-rollback"])
    assert tool.rollback_enabled(single, plain_args) is True
    assert tool.rollback_enabled(single, free_args) is False
    write_run_config(single, "configs/x.toml")
    tool.record_run_choice(single, "rollback", False)
    assert tool.rollback_enabled(single, plain_args) is False
    play = parser.parse_args(["play", "--run-name", "solo", "--no-demo"])
    assert play.no_demo is True and play.laps == tool.PLAY_UNTIL_STOPPED_LAPS


def test_a_live_lap_that_cannot_start_says_what_to_change_in_the_game() -> None:
    from tmrl_speedrun.evaluation_startup_diagnostics import StartupNeutralSettleError

    tool = _load_trainer_tool()

    def failure(**evidence: object) -> StartupNeutralSettleError:
        return StartupNeutralSettleError(
            "startup neutral telemetry did not settle within two seconds",
            {"failure_type": "TimeoutError", **evidence},
        )

    silent = tool.explain_live_start_failure(failure(received_frame_count=0))
    assert "TMRLSpeedrunBridge plugin is not running" in silent[0]
    assert "Signature Mode > Developer" in silent[1]
    assert tool.explain_live_start_failure(failure()) == silent  # nothing was ever read
    held = tool.explain_live_start_failure(
        failure(received_frame_count=40, nonneutral_prefix_or_interruption_frames=40)
    )
    assert len(held) == 1 and held[0].startswith("The car's controls were not at rest.")
    slow = tool.explain_live_start_failure(failure(received_frame_count=3))
    assert slow == ["Telemetry arrived too slowly to start. Be in a race on the map and try again."]
    # Other failures already say what is wrong, so nothing is added to them.
    other = StartupNeutralSettleError("wrong map", {"failure_type": "RuntimeError"})
    assert tool.explain_live_start_failure(other) == []
    assert tool.explain_live_start_failure(RuntimeError("no evidence")) == []


def test_the_calm_recipe_only_lowers_the_entropy_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = {name: load_config(ROOT / name) for name, _ in league.CALM_RECIPE}
    league.check_compatible(configs)
    base = configs["configs/tmrl-train-qrsac-forever-tickgym-big-a.toml"]
    targets = {}
    for name, config in configs.items():
        targets[name.rsplit("-", 1)[1].removesuffix(".toml")] = config.algorithm.target_entropy
        # Apart from the target (and the label) a calm car is a big-a car.
        same = dataclasses.replace(
            config,
            source_path=base.source_path,
            experiment=base.experiment,
            algorithm=dataclasses.replace(config.algorithm, target_entropy="auto"),
        )
        assert same == base
    assert targets == {"a": "auto", "calm1": -1.0, "calm2": -2.0, "calm3": -3.0}
    used = [name.rsplit("-", 1)[1].removesuffix(".toml") for name, _ in league.CALM_RECIPE]
    assert {label: used.count(label) for label in targets} == {
        "a": 2, "calm1": 3, "calm2": 3, "calm3": 2,
    }  # fmt: skip

    # It continues from another league's champion and keeps learning freely.
    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    map_file = tmp_path / "track.Map.Gbx"
    map_file.write_bytes(b"map")
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "calm", "--league-members", "10", "--league-recipe", "calm",
            "--backend", "tickgym", "--map", str(map_file),
            "--source-run", "tickgym-big", "--no-rollback", "--adopt-margin-ms", "300",
        ]
    )  # fmt: skip
    spec = tool.create_league(runs / "calm", args)
    assert (spec.source_run, spec.fresh, spec.rollback, spec.adopt_margin_ms) == (
        "tickgym-big", False, False, 300.0,
    )  # fmt: skip
    assert [member.config for member in spec.members] == [name for name, _ in league.CALM_RECIPE]


def test_records_made_before_new_kill_blocks_are_set_aside(tmp_path: Path) -> None:
    """A champion that may drive through a new block is put away, not kept as the best."""

    from tmrl_speedrun.forever_training import CHAMPION_UNTIMED_FILE
    from tmrl_speedrun.kill_blocks import KillBlock
    from tmrl_speedrun.tickgym_environment import BEST_LAP_PATH_FILE

    runs = tmp_path / "runs"
    root = runs / "lg"
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    said: list[str] = []
    league_files = (
        league.BOARD_RECORD_FILE, league.BOARD_STATE_FILE, CHAMPION_ACTOR_FILE,
        BEST_LAP_RECORD_FILE, BEST_LAP_INPUTS_FILE, BEST_LAP_PATH_FILE,
        FURTHEST_RUN_RECORD_FILE, FURTHEST_RUN_INPUTS_FILE, FURTHEST_RUN_PATH_FILE,
    )  # fmt: skip
    lap_files = (BEST_LAP_RECORD_FILE, BEST_LAP_INPUTS_FILE, BEST_LAP_PATH_FILE)
    lap_files += (FURTHEST_RUN_RECORD_FILE, FURTHEST_RUN_INPUTS_FILE, FURTHEST_RUN_PATH_FILE)

    def write_records() -> None:
        for folder, names in [(root, league_files)] + [
            (runs / member.name, lap_files) for member in spec.members
        ]:
            folder.mkdir(parents=True, exist_ok=True)
            for name in names:
                (folder / name).write_text("old", encoding="utf-8")
            # The fastest lap drives straight along x at z = 200.
            (folder / BEST_LAP_PATH_FILE).write_text(
                "# x,y,z\n" + "".join(f"{x:.1f},40.0,200.0\n" for x in range(0, 300, 5)),
                encoding="utf-8",
            )

    def check(blocks: tuple[KillBlock, ...]) -> bool:
        return league.set_aside_records(root, runs, spec, blocks, said.append)

    def recorded() -> list[dict[str, Any]]:
        return json.loads((root / league.KILL_BLOCKS_RECORD_FILE).read_text(encoding="utf-8"))

    on_the_lap = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    beside_it = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)

    # A league with no records yet only notes the blocks it starts under.
    root.mkdir(parents=True)
    assert not check((beside_it,)) and recorded() == [beside_it.to_json()]
    # Records made under those blocks stand while the blocks stay, and when one goes.
    write_records()
    assert not check((beside_it,)) and not check(()) and said == []
    assert (root / league.BOARD_RECORD_FILE).read_text(encoding="utf-8") == "old"

    # A new block: everything made before is moved into a dated folder, and each car is
    # told that its champion's time no longer counts.
    assert check((on_the_lap,))
    assert "kill blocks changed" in said[-1] and "set aside" in said[-1]
    folders = list((root / league.SET_ASIDE_FOLDER).iterdir())
    assert len(folders) == 1
    for name in league_files:
        assert not (root / name).exists() and (folders[0] / name).is_file()
    for member in spec.members:
        for name in lap_files:
            assert not (runs / member.name / name).exists()
            assert (folders[0] / member.name / name).is_file()
        assert (runs / member.name / CHAMPION_UNTIMED_FILE).is_file()
    assert recorded() == [on_the_lap.to_json()]
    # With nothing left to put away, the same blocks are no news.
    assert not check((on_the_lap,)) and len(said) == 1

    # A league from before blocks were noted: its records stand unless its fastest lap
    # passes through a block that is there now.
    (root / league.KILL_BLOCKS_RECORD_FILE).unlink()
    write_records()
    assert not check((beside_it,))
    (root / league.KILL_BLOCKS_RECORD_FILE).unlink()
    assert check((beside_it, on_the_lap))
    assert "passes through kill block 'Block 1'" in said[-1]
    assert len(list((root / league.SET_ASIDE_FOLDER).iterdir())) == 2


def test_a_stalled_league_hands_its_champion_to_the_fine_tuner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_trainer_tool()
    fake = tmp_path / "fake_polish.py"
    fake.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "run = args[args.index('--run') + 1]\n"
        "print('fake fine-tuning of', run, flush=True)\n"
        "print('stop file there:', Path(args[args.index('--stop-file') + 1]).exists())\n"
        "sys.exit(3 if run.endswith('fail') else 0)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tool, "AUTO_POLISH_SCRIPT", fake)
    root = tmp_path / "lg"
    root.mkdir()
    # A stop request left over from the league's own stop must not end the fine-tuning.
    (root / tool.STOP_FILE).write_text("left over\n", encoding="utf-8")
    assert tool.fine_tune_champion(root) == 0
    text = (root / "console.log").read_text(encoding="utf-8")
    assert "fine-tuned on lap time" in text
    assert "fake fine-tuning of lg" in text and "stop file there: False" in text
    assert not (root / tool.STOP_FILE).exists()
    failing = tmp_path / "lg-fail"
    failing.mkdir()
    assert tool.fine_tune_champion(failing) == 1
    assert "exit code 3" in (failing / "console.log").read_text(encoding="utf-8")
    # A run with no finished fine-tuning is not taken for a polished one.
    assert tool.champion_polished(root) is False
    parser = tool.build_parser()
    assert parser.parse_args(["train"]).polish_when_stalled is None
    assert parser.parse_args(["train", "--polish-when-stalled", "120"]).polish_when_stalled == 120.0


def test_record_board_keeps_only_the_fastest_driver_from_the_real_start(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    board = league.FileRecordBoard(tmp_path)
    assert board.read() is None

    def offer(member: str, time_ms: float, marker: float, protocol: str = "start_variants_v1x8"):
        return board.offer(
            member=member,
            time_ms=time_ms,
            actor_payload={
                "kind": "tmrl_forever_champion_actor_v1",
                "actor": {"w": torch.tensor([marker])},
                "record": {"driver": "candidate"},
            },
            protocol=protocol,
            details={"driver": "candidate", "training_episode": 40},
        )

    assert offer("a", 16_800.0, 1.0)
    record = board.read()
    assert record is not None
    assert record == {
        "driver": "candidate", "training_episode": 40, "member": "a", "time_ms": 16_800.0,
        "protocol": "start_variants_v1x8", "start_variant": 0, "sequence": 1,
        "published_at_utc": record["published_at_utc"], "time_semantics": league.TIME_SEMANTICS,
    }  # fmt: skip
    assert not offer("b", 16_800.0, 2.0)  # a tie keeps the first
    assert not offer("b", 16_900.0, 2.0)
    assert offer("b", 16_735.0, 3.0)
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"], record["sequence"]) == ("b", 16_735.0, 2)
    # The weights carry the record that belongs to them, in the champion actor's format.
    payload = board.load()
    assert payload["record"] == record and float(payload["actor"]["w"][0]) == 3.0
    assert payload["kind"] == "tmrl_forever_champion_actor_v1"
    # A time measured another way replaces the record even when it is slower.
    assert offer("c", 17_000.0, 4.0, protocol="start_variants_v1x5")
    record = board.read()
    assert record is not None
    assert (record["member"], record["protocol"], record["sequence"]) == (
        "c", "start_variants_v1x5", 3,
    )  # fmt: skip
    assert not offer("d", 17_100.0, 5.0, protocol="start_variants_v1x5")
    assert float(board.load()["actor"]["w"][0]) == 4.0
    # The league's champion board is a separate set of files and is left alone.
    for name in (league.BOARD_RECORD_FILE, league.BOARD_STATE_FILE, CHAMPION_ACTOR_FILE):
        assert not (tmp_path / name).exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(os.name != "nt", reason="the lock between threads is tried on Windows only")
def test_cars_offering_at_the_same_moment_keep_the_fastest(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    times = [16_900.0, 16_700.0, 16_800.0, 16_750.0, 16_720.0, 16_710.0]
    start = threading.Barrier(len(times))
    kept: dict[int, bool] = {}

    def car(index: int) -> None:
        board = league.FileRecordBoard(tmp_path)  # each car has its own handle on the files
        start.wait()
        kept[index] = board.offer(
            member=f"m{index}",
            time_ms=times[index],
            actor_payload={"actor": {"w": torch.tensor([times[index]])}},
            protocol="p",
        )

    threads = [threading.Thread(target=car, args=(index,)) for index in range(len(times))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(kept) == len(times) and kept[1] is True
    board = league.FileRecordBoard(tmp_path)
    record = board.read()
    assert record is not None
    assert (record["member"], record["time_ms"]) == ("m1", 16_700.0)
    assert record["sequence"] == sum(kept.values())  # each kept offer counted once
    assert float(board.load()["actor"]["w"][0]) == 16_700.0
    assert not list(tmp_path.glob("*.tmp"))


def test_the_league_line_shows_the_fastest_driver_from_the_real_start(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    clock, lines = [0.0], []
    aggregator = _aggregator(tmp_path, clock, lines)
    aggregator.start_session()
    _append(tmp_path / "lg-m01" / EVENTS_FILE, _lap(1, 16_900))
    clock[0] = 61.0
    aggregator.poll(active={"lg-m01"})
    assert lines[-1].startswith("[league] 1 laps") and "real start" not in lines[-1]
    league.FileRecordBoard(tmp_path / "lg").offer(
        member="lg-m02", time_ms=16_735.0, actor_payload={}, protocol="p"
    )
    _append(tmp_path / "lg-m01" / EVENTS_FILE, _lap(2, 16_950))
    clock[0] = 122.0
    aggregator.poll(active={"lg-m01"})
    assert lines[-1].startswith(
        "[league] 2 laps, 0 tests, best champion -, fastest from the real start 16.735s"
    )


def test_the_fastest_driver_from_the_real_start_is_set_aside_with_the_champion(
    tmp_path: Path,
) -> None:
    from tmrl_speedrun.kill_blocks import KillBlock

    runs = tmp_path / "runs"
    root = runs / "lg"
    root.mkdir(parents=True)
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    said: list[str] = []
    first = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    second = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)
    assert not league.set_aside_records(root, runs, spec, (first,), said.append)
    # A league that keeps no record board: the line says what it always said.
    (root / league.BOARD_RECORD_FILE).write_text("old", encoding="utf-8")
    assert league.set_aside_records(root, runs, spec, (second,), said.append)
    assert "(1 files)." in said[-1] and "real start" not in said[-1]
    # One that keeps it: the driver from the real start stands for a route too and goes.
    record_files = (league.RECORD_FILE, league.RECORD_ACTOR_FILE)
    for name in (league.BOARD_RECORD_FILE, *record_files):
        (root / name).write_text("old", encoding="utf-8")
    assert league.set_aside_records(root, runs, spec, (first,), said.append)
    assert "(3 files, the fastest driver from the real start among them)." in said[-1]
    folder = sorted((root / league.SET_ASIDE_FOLDER).iterdir())[-1]
    for name in record_files:
        assert not (root / name).exists() and (folder / name).read_text("utf-8") == "old"


def test_a_set_aside_stopped_half_way_is_finished_at_the_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.forever_training import CHAMPION_UNTIMED_FILE
    from tmrl_speedrun.kill_blocks import KillBlock

    runs = tmp_path / "runs"
    root = runs / "lg"
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    cars = [runs / member.name for member in spec.members]
    lap = "# x,y,z\n" + "".join(f"{x:.1f},40.0,200.0\n" for x in range(0, 300, 5))
    on_the_lap = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    beside_it = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)
    said: list[str] = []

    def write_records() -> None:
        for folder in (root, *cars):
            folder.mkdir(parents=True, exist_ok=True)
            for name in (BEST_LAP_RECORD_FILE, BEST_LAP_INPUTS_FILE):
                (folder / name).write_text("old", encoding="utf-8")
            (folder / BEST_LAP_PATH_FILE).write_text(lap, encoding="utf-8")
        (root / league.BOARD_RECORD_FILE).write_text("old", encoding="utf-8")

    def recorded() -> list[dict[str, Any]]:
        return json.loads((root / league.KILL_BLOCKS_RECORD_FILE).read_text(encoding="utf-8"))

    real = league.replace_file

    def stop_at_the_leagues_own(after: int) -> list[str]:
        """The PC goes off at the league's own ``after``-th file (counted from 0)."""

        moved: list[str] = []

        def move(source: Any, target: Any, **how: Any) -> None:
            if Path(source).parent == root:
                if len(moved) == after:
                    raise OSError("the PC went off")
                moved.append(Path(source).name)
            real(source, target, **how)

        monkeypatch.setattr(league, "replace_file", move)
        return moved

    root.mkdir(parents=True)
    assert not league.set_aside_records(root, runs, spec, (beside_it,), said.append)
    write_records()
    # Stopped before the league's own files: every car was told first, and their laps are
    # put away, while everything of the league's is still there, the blocks record too.
    stop_at_the_leagues_own(0)
    with pytest.raises(OSError):
        league.set_aside_records(root, runs, spec, (beside_it, on_the_lap), said.append)
    for car in cars:
        assert (car / CHAMPION_UNTIMED_FILE).is_file()
        assert not (car / BEST_LAP_RECORD_FILE).exists()
    assert (root / league.BOARD_RECORD_FILE).is_file() and (root / BEST_LAP_PATH_FILE).is_file()
    assert recorded() == [beside_it.to_json()]
    # The next start finds the same reason and finishes the work.
    monkeypatch.undo()
    assert league.set_aside_records(root, runs, spec, (beside_it, on_the_lap), said.append)
    assert "kill blocks changed" in said[-1]
    for name in (league.BOARD_RECORD_FILE, BEST_LAP_RECORD_FILE, BEST_LAP_PATH_FILE):
        assert not (root / name).exists()
    assert recorded() == [beside_it.to_json(), on_the_lap.to_json()]

    # A league from before blocks were noted, stopped among its own files: its reason is
    # read from its fastest lap's path, which is the last to go, so it is found again.
    (root / league.KILL_BLOCKS_RECORD_FILE).unlink()
    for car in cars:
        (car / CHAMPION_UNTIMED_FILE).unlink()
    write_records()
    moved = stop_at_the_leagues_own(2)
    with pytest.raises(OSError):
        league.set_aside_records(root, runs, spec, (on_the_lap,), said.append)
    assert len(moved) == 2 and BEST_LAP_PATH_FILE not in moved
    assert all((car / CHAMPION_UNTIMED_FILE).is_file() for car in cars)
    assert (root / BEST_LAP_PATH_FILE).is_file()
    monkeypatch.undo()
    assert league.set_aside_records(root, runs, spec, (on_the_lap,), said.append)
    assert "passes through kill block 'Block 1'" in said[-1]
    assert not (root / BEST_LAP_PATH_FILE).exists() and not (root / BEST_LAP_INPUTS_FILE).exists()
    assert recorded() == [on_the_lap.to_json()]


def test_a_league_record_names_only_folders_of_its_own_cars(tmp_path: Path) -> None:
    from tmrl_speedrun.forever_training import CHAMPION_UNTIMED_FILE
    from tmrl_speedrun.kill_blocks import KillBlock

    for bad in ("..", ".", "../outside", "a/b", "a\\b", "C:x", "", "a b", 7):
        with pytest.raises(ValueError):
            league.LeagueMember.from_json({"name": bad, "config": "c.toml", "seed_offset": 1})
    run_file = tmp_path / RUN_FILE
    write_run_config(tmp_path, "configs/x.toml")
    league.record_league_spec(run_file, league.LeagueSpec(members=league.default_members("lg", 1)))
    raw = json.loads(run_file.read_text(encoding="utf-8"))
    raw["league"]["members"][0]["name"] = "../../somewhere"
    run_file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(league.LeagueError, match="not a car's folder name"):
        league.read_league_spec(run_file)
    # A car whose name is not one the league gives its cars: its records are left alone.
    runs = tmp_path / "runs"
    root = runs / "lg"
    own = league.default_members("lg", 1)[0]
    other = dataclasses.replace(own, name="someone-elses-run")
    spec = league.LeagueSpec(members=(own, other))
    for folder in (root, runs / own.name, runs / other.name):
        folder.mkdir(parents=True)
        (folder / BEST_LAP_RECORD_FILE).write_text("old", encoding="utf-8")
    said: list[str] = []
    first = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    second = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)
    assert not league.set_aside_records(root, runs, spec, (first,), said.append)
    assert league.set_aside_records(root, runs, spec, (second,), said.append)
    assert (runs / own.name / CHAMPION_UNTIMED_FILE).is_file()
    assert not (runs / own.name / BEST_LAP_RECORD_FILE).exists()
    assert (runs / other.name / BEST_LAP_RECORD_FILE).read_text("utf-8") == "old"
    assert not (runs / other.name / CHAMPION_UNTIMED_FILE).exists()
    assert any("'someone-elses-run' is not one of this league's own" in line for line in said)


def _folder_link(link: Path, target: Path) -> bool:
    """A link from ``link`` to the folder ``target``: a symbolic link, or on Windows a
    junction (which needs no special rights). False when neither can be made here."""

    try:
        link.symlink_to(target, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        pass
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return True
        except (ImportError, AttributeError, OSError):
            pass
    return False


def test_a_cars_folder_that_leads_elsewhere_is_left_alone(tmp_path: Path) -> None:
    from tmrl_speedrun.forever_training import CHAMPION_UNTIMED_FILE
    from tmrl_speedrun.kill_blocks import KillBlock

    runs = tmp_path / "runs"
    root = runs / "lg"
    root.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / BEST_LAP_RECORD_FILE).write_text("not the league's", encoding="utf-8")
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    if not _folder_link(runs / "lg-m02", elsewhere):
        pytest.skip("no folder link can be made here")
    (root / BEST_LAP_RECORD_FILE).write_text("old", encoding="utf-8")
    said: list[str] = []
    first = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    second = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)
    assert not league.set_aside_records(root, runs, spec, (first,), said.append)
    assert league.set_aside_records(root, runs, spec, (second,), said.append)
    assert (elsewhere / BEST_LAP_RECORD_FILE).read_text("utf-8") == "not the league's"
    assert not (elsewhere / CHAMPION_UNTIMED_FILE).exists()
    assert any("'lg-m02' is not one of this league's own" in line for line in said)


@pytest.mark.usefixtures("big_pc")
def test_a_league_without_the_new_options_starts_its_cars_and_learner_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without noise scouts, the block step and the record board, every command a GPU league
    starts with is word for word what it was before they were added; with them, they are
    on the cars they are for and nowhere else."""

    from tmrl_speedrun.this_pc import LEARNER_HERE, ThisPC

    tool = _load_trainer_tool()
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", runs)
    # The learner started where the trainer runs: the same command on every PC.
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)

    class Awake:
        """The PC's sleep is left alone (on Linux the real one starts a program)."""

        def start(self) -> str:
            return "kept awake (test)"

        def stop(self) -> None:
            pass

    monkeypatch.setattr(tool, "KeepAwake", Awake)
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: None)  # any PC's disks
    started: list[list[str]] = []

    class Process:
        """A car or learner that is started and has stopped at once."""

        returncode = 0

        def __init__(self, command: list[str], **_how: Any) -> None:
            started.append([str(part) for part in command])

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(tool.subprocess, "Popen", Process)
    map_file = tmp_path / "m.Map.Gbx"
    map_file.write_bytes(b"map")
    parser = tool.build_parser()
    tests = [
        "--eval-every", "10", "--laps-per-side", "3", "--promote-margin-ms", "100",
        "--rollback-after", "3", "--polish-when-stalled", "120",
    ]  # fmt: skip
    gpu = [
        "--backend", "tickgym", "--map", str(map_file), "--shared-learner", "cuda",
        "--learner-lean", "--learner-replay-on-card", "--learner-fast", "--fresh",
    ]  # fmt: skip

    def league_commands(name: str, *more: str) -> list[list[str]]:
        started.clear()
        args = parser.parse_args(["train", "--run-name", name, *tests, *more])
        assert tool.command_train(args) == 1  # every car "stopped by itself": all were made
        return list(started)

    python, script = sys.executable, str(ROOT / "tools" / "train_forever.py")
    recipe = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"

    def car(number: int, test_every: str) -> list[str]:
        return [
            python, "-u", script, "train", "--run-name", f"lgx-m{number:02d}", "--league", "lgx",
            "--league-heartbeat", "--torch-threads", "1", "--eval-every", test_every,
            "--laps-per-side", "3", "--promote-margin-ms", "100.0", "--rollback-after", "3",
            "--no-rollback", "--remote-learner", "--config", str(ROOT / recipe),
            "--backend", "tickgym", "--map", str(map_file.resolve()),
            "--gym-steering", DEFAULT_STEERING, "--gym-seed", "1", "--gym-no-sight",
            "--member-seed-offset", str(number), "--alpha-multiplier", "1.0", "--fresh",
        ]  # fmt: skip

    learner = [
        python, "-u", str(ROOT / "tools" / "shared_learner.py"), "--run", str(runs / "lgx"),
        "--config", recipe, "--device", "cuda", "--batch", "4096", "--explore",
        "--lean-update", "--fast-update", "--replay-on-card",
    ]  # fmt: skip
    cars = [car(1, "10"), car(2, "10"), *(car(number, "1000000") for number in range(3, 7))]
    plain = league_commands("lgx", *gpu, "--league-members", "6", "--learner-scouts", "1")
    assert plain == [*cars[:5], [*cars[5][:21], "--scout", *cars[5][21:]], learner]
    limits = json.loads((runs / "lgx" / SESSION_LIMITS_FILE).read_text(encoding="utf-8"))
    assert "blocks_after_stall_minutes" not in limits
    # Started again, the cars made: as before too.
    for member in league.read_league_spec(runs / "lgx" / RUN_FILE).members:
        (runs / member.name / STATE_FILE).write_bytes(b"")
    again = league_commands("lgx")
    assert again == [*(command[:21] for command in cars[:5]), [*cars[5][:21], "--scout"], learner]

    # With them: the cars that test keep the record board, the cars before the detour scout
    # are noise scouts, and the league's limits have the block step.
    tried = league_commands(
        "lgy", *gpu, "--league-members", "6", "--learner-scouts", "1",
        "--learner-noise-scouts", "2", "--learner-noise-sizes", "0.01,0.03",
        "--blocks-when-stalled", "60", "--record-board",
    )  # fmt: skip
    new_words = {
        command[command.index("--run-name") + 1]: [
            word for word in command if word in ("--record-board", "--noise-scout", "0.01,0.03")
        ]
        for command in tried[:-1]
    }
    assert new_words == {
        "lgy-m01": ["--record-board"], "lgy-m02": ["--record-board"], "lgy-m03": [],
        "lgy-m04": ["--noise-scout", "0.01,0.03"], "lgy-m05": ["--noise-scout", "0.01,0.03"],
        "lgy-m06": [],
    }  # fmt: skip
    left = [[word for word in command if word not in new_words["lgy-m04"] + ["--record-board"]]
            for command in tried]  # fmt: skip
    assert json.dumps(left).replace("lgy", "lgx") == json.dumps(plain)
    assert SessionLimits.load(runs / "lgy" / SESSION_LIMITS_FILE).blocks_after_stall_minutes == 60
    shared = league.read_league_spec(runs / "lgy" / RUN_FILE).shared_learner
    assert shared is not None and (shared.noise_scouts, shared.noise_sizes) == (2, (0.01, 0.03))

    # Practice with no detour scouts: every car that neither tests nor is a noise scout
    # practises from saved moments, and none takes detours.
    practising = league_commands(
        "lgz", *gpu, "--league-members", "6", "--learner-practice",
        "--learner-noise-scouts", "1", "--learner-noise-sizes", "0.01",
    )  # fmt: skip
    flags = {
        command[command.index("--run-name") + 1]: [
            word for word in command if word in ("--scout", "--scout-practice", "--noise-scout")
        ]
        for command in practising[:-1]
    }
    assert flags == {
        "lgz-m01": [], "lgz-m02": [], "lgz-m03": ["--scout-practice"],
        "lgz-m04": ["--scout-practice"], "lgz-m05": ["--scout-practice"],
        "lgz-m06": ["--noise-scout"],
    }  # fmt: skip


def test_play_takes_a_fine_tuned_driver_only_of_this_champion_and_only_when_faster(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")

    champion = {"w": torch.tensor([1.0, 2.0]), "b": torch.tensor([0.5])}
    root = tmp_path / "runs" / "forever" / "hilly-1"
    root.mkdir(parents=True)
    folder = tmp_path / "runs" / "polish" / "auto" / "hilly-1" / "champion-23"
    folder.mkdir(parents=True)
    assert league.fine_tuned_champion(root, champion) is None  # no fine-tune yet
    tuned = {"w": torch.tensor([1.1, 2.0]), "b": torch.tensor([0.4])}
    torch.save({"learner": {"actor": champion}}, folder / "champion.pt")
    torch.save({"kind": "polished_actor_v1", "actor": tuned}, folder / "polished-actor.pt")
    check = {"a_mean_ms": 17915.4, "b_mean_ms": 17901.9, "a_finished": 100, "b_finished": 100}
    result = folder / "result.json"
    result.write_text(json.dumps({"check": check}), encoding="utf-8")

    found = league.fine_tuned_champion(root, champion)
    assert found is not None
    assert found.path == folder / "polished-actor.pt"
    assert (found.usual_ms, found.champion_ms) == (17901.9, 17915.4)
    assert torch.equal(found.actor["w"], tuned["w"])
    # A newer champion: the fine-tune was of the one before it.
    newer = {"w": torch.tensor([1.0, 2.5]), "b": torch.tensor([0.5])}
    assert league.fine_tuned_champion(root, newer) is None
    # Not faster on the fine-tune's own check, or finishing fewer laps: the champion drives.
    for worse in ({**check, "b_mean_ms": 17916.0}, {**check, "b_finished": 99}):
        result.write_text(json.dumps({"check": worse}), encoding="utf-8")
        assert league.fine_tuned_champion(root, champion) is None
    # Not finished (no result yet): the champion drives.
    result.unlink()
    assert league.fine_tuned_champion(root, champion) is None


def test_play_takes_a_fine_tuned_driver_only_when_faster_by_more_than_luck() -> None:
    # A 7-minute race: a lower mean by luck alone, no clear gain start by start.
    lucky = {
        "difference_ms": -300.0, "give_or_take_ms": 1300.0, "b_faster_on": 52, "b_slower_on": 48
    }
    assert not league.clearly_faster(lucky)
    # Faster beyond its own give-or-take, or faster on clearly more starts.
    assert league.clearly_faster({**lucky, "give_or_take_ms": 250.0})
    clear = {"difference_ms": -40.5, "give_or_take_ms": 56.6, "b_faster_on": 78, "b_slower_on": 20}
    assert league.clearly_faster(clear)
    # Slower or level start by start: never, whatever the means say.
    assert not league.clearly_faster({**lucky, "difference_ms": 0.0, "give_or_take_ms": 1.0})
    # A check from before these numbers were kept is judged by its means, as before.
    assert league.clearly_faster({"a_mean_ms": 17915.4, "b_mean_ms": 17901.9})


def test_a_stalled_league_with_long_races_trains_on_instead_of_fine_tuning() -> None:
    assert league.fine_tune_too_long(429_042.0)  # G - Sanded Scree, 10 laps
    assert not league.fine_tune_too_long(15_504.0)  # Vacanza
    assert not league.fine_tune_too_long(None)  # no champion yet
