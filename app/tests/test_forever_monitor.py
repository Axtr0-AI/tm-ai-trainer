from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun.forever_monitor import RunMonitor, nice_ticks
from tmrl_speedrun.forever_training import EVENTS_FILE, STATUS_FILE

ROOT = Path(__file__).resolve().parents[1]


def _load_tool() -> Any:
    spec = importlib.util.spec_from_file_location(
        "train_forever_tool", ROOT / "tools" / "train_forever.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _episode(number: int, finish_ms: int | None, q_mean: float = 50.0) -> dict[str, Any]:
    return {
        "event": "training_episode",
        "episode": number,
        "finish_time_ms": finish_ms,
        "reason": "finish" if finish_ms else "stuck",
        "metrics": {"q_mean": q_mean, "critic_loss": 0.25},
    }


def _write_lines(path: Path, events: list[dict[str, Any]], *, mode: str = "a") -> None:
    with path.open(mode, encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def test_monitor_reads_new_events_incrementally_and_tolerates_partial_lines(
    tmp_path: Path,
) -> None:
    monitor = RunMonitor(tmp_path)
    assert monitor.poll() is False
    events = tmp_path / EVENTS_FILE
    _write_lines(events, [_episode(1, 54_000), _episode(2, None)])
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_episode(3, 53_500))[:20])  # half-written line
    assert monitor.poll() is True
    assert [lap.episode for lap in monitor.laps] == [1, 2]
    with events.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_episode(3, 53_500))[20:] + "\n")
    assert monitor.poll() is True
    assert [lap.finish_ms for lap in monitor.laps] == [54_000, None, 53_500]
    assert monitor.poll() is False
    assert monitor.finished_laps() == [(1, 54.0), (3, 53.5)]
    assert monitor.best_training_lap_s() == 53.5
    assert monitor.recent_finish_rate() == pytest.approx(2 / 3)
    assert monitor.metric_series("q_mean") == [(1, 50.0), (2, 50.0), (3, 50.0)]


def test_monitor_tracks_tests_status_and_a_replaced_event_file(tmp_path: Path) -> None:
    events = tmp_path / EVENTS_FILE
    _write_lines(
        events,
        [
            {"event": "session_start"},
            _episode(1, 55_000),
            {
                "event": "evaluation",
                "decision": "promote",
                "training_episode": 1,
                "candidate_mean_ms": 53_500.0,
                "champion_mean_ms": 54_000.0,
                "candidate_ms": [53_500, 53_500],
                "champion_ms": [54_000, None],
            },
            {"event": "session_end", "outcome": "stopped"},
        ],
    )
    (tmp_path / STATUS_FILE).write_text(json.dumps({"running": False}), encoding="utf-8")
    monitor = RunMonitor(tmp_path)
    assert monitor.poll() is True
    assert monitor.status == {"running": False}
    assert len(monitor.tests) == 1 and monitor.tests[0].champion_ms == (54_000, None)
    assert monitor.latest_champion_mean_s() == pytest.approx(53.5)  # the promoted driver
    assert monitor.last_session_outcome == "stopped"
    _write_lines(events, [_episode(1, 56_000)], mode="w")  # file replaced and shorter
    assert monitor.poll() is True
    assert [lap.finish_ms for lap in monitor.laps] == [56_000]
    assert monitor.tests == []


def test_rolling_mean_uses_only_finished_laps() -> None:
    monitor = RunMonitor(Path("unused"))
    monitor._ingest(json.dumps(_episode(1, 50_000)).encode())
    monitor._ingest(json.dumps(_episode(2, None)).encode())
    monitor._ingest(json.dumps(_episode(3, 52_000)).encode())
    monitor._ingest(json.dumps(_episode(4, 54_000)).encode())
    assert monitor.rolling_mean(2) == [(1, 50.0), (3, 51.0), (4, 53.0)]


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (53.1, 55.9, [53.5, 54.0, 54.5, 55.0, 55.5]),
        (0.0, 100.0, [0.0, 25.0, 50.0, 75.0, 100.0]),
        (1.0, 1.0, [1.0, 1.25, 1.5, 1.75, 2.0]),
    ],
)
def test_nice_ticks(low: float, high: float, expected: list[float]) -> None:
    assert nice_ticks(low, high, 5) == pytest.approx(expected)


def test_wait_for_game_foreground_polls_without_changing_focus() -> None:
    tool = _load_tool()
    messages: list[str] = []
    answers = iter([False, False, True])
    tool.wait_for_game_foreground(
        messages.append, lambda: False, lambda: next(answers), timeout_s=5, poll_s=0.001
    )
    assert any("Click on the Trackmania window" in message for message in messages)
    with pytest.raises(tool.StoppedBeforeDriving):
        tool.wait_for_game_foreground(
            messages.append, lambda: True, lambda: False, timeout_s=5, poll_s=0.001
        )
    with pytest.raises(RuntimeError, match="never came to the front"):
        tool.wait_for_game_foreground(
            messages.append, lambda: False, lambda: False, timeout_s=0.01, poll_s=0.001
        )


def test_training_speed_is_race_time_per_second_of_real_time(tmp_path: Path) -> None:
    monitor = RunMonitor(tmp_path)
    assert monitor.training_speed() is None
    events = []
    for number in range(1, 4):
        event = _episode(number, 53_000)
        # 1,000 decisions are 50 s of race time; this lap took 10 s of real time.
        event.update(steps=1_000, duration_s=10.0)
        events.append(event)
    events.append(_episode(4, 53_000))  # an older log line without timing is skipped
    _write_lines(tmp_path / EVENTS_FILE, events)
    assert monitor.poll()
    assert monitor.training_speed() == pytest.approx(5.0)
    slow = _episode(5, 53_000)
    slow.update(steps=1_000, duration_s=50.0)
    _write_lines(tmp_path / EVENTS_FILE, [slow])
    assert monitor.poll()
    assert monitor.training_speed(window=1) == pytest.approx(1.0)
    assert monitor.training_speed() == pytest.approx(200.0 / 80.0)


def test_monitor_reports_how_far_unfinished_laps_get(tmp_path: Path) -> None:
    monitor = RunMonitor(tmp_path)
    assert monitor.recent_progress() is None
    events = []
    for number, progress in enumerate((0.03, 0.10, 0.25), start=1):
        event = _episode(number, None)
        event["progress_fraction"] = progress
        events.append(event)
    events.append(_episode(4, None))  # an older log line without progress is skipped
    _write_lines(tmp_path / EVENTS_FILE, events)
    assert monitor.poll()
    average, furthest = monitor.recent_progress() or (0.0, 0.0)
    assert average == pytest.approx(0.38 / 3) and furthest == 0.25
    assert monitor.best_training_lap_s() is None
    assert (monitor.recent_progress(window=2) or (0.0, 0.0))[1] == 0.25


def test_the_series_a_dashboard_draws_only_read_new_laps(tmp_path: Path) -> None:
    monitor = RunMonitor(tmp_path)
    events = tmp_path / EVENTS_FILE
    _write_lines(
        events,
        [
            _episode(n, 50_000 + 100 * n if n % 3 else None, q_mean=float(n))
            for n in range(1, 61)
        ],
    )
    assert monitor.poll() is True
    finished = monitor.finished_laps()
    rolling = monitor.rolling_mean(20)
    q_values = monitor.metric_series("q_mean")
    assert len(finished) == 40 and len(rolling) == 40 and len(q_values) == 60
    # More laps extend the same lists; what was worked out before is not worked out again.
    _write_lines(events, [_episode(n, 49_000 + n, q_mean=float(n)) for n in range(61, 101)])
    assert monitor.poll() is True
    assert monitor.finished_laps() is finished and len(finished) == 80
    assert monitor.rolling_mean(20) is rolling and len(rolling) == 80
    assert monitor.metric_series("q_mean") is q_values and len(q_values) == 100
    # They are what working them out from every lap gives.
    expected = [(lap.episode, lap.finish_ms / 1000) for lap in monitor.laps if lap.finish_ms]
    assert finished == expected
    for index, (episode, mean) in enumerate(rolling):
        window = [seconds for _, seconds in expected[max(0, index - 19) : index + 1]]
        assert episode == expected[index][0]
        assert mean == pytest.approx(sum(window) / len(window))
    assert monitor.best_training_lap_s() == min(seconds for _, seconds in expected)
    last_five = [seconds for _, seconds in expected[-5:]]
    assert monitor.rolling_mean(5)[-1][1] == pytest.approx(sum(last_five) / 5)
    # A log that was replaced starts every series again.
    _write_lines(events, [_episode(1, 60_000)], mode="w")
    assert monitor.poll() is True
    assert monitor.finished_laps() == [(1, 60.0)]
    assert monitor.rolling_mean(20) == [(1, 60.0)]
    assert monitor.metric_series("critic_loss") == [(1, 0.25)]
    assert monitor.best_training_lap_s() == 60.0


def _test_event(
    candidate: list[int | None], champion: list[int | None], decision: str = "keep"
) -> dict[str, Any]:
    def mean(laps: list[int | None]) -> float:
        return sum(120_000 if lap is None else lap for lap in laps) / len(laps)

    return {
        "event": "evaluation",
        "training_episode": 10,
        "decision": decision,
        "candidate_ms": candidate,
        "champion_ms": champion,
        "candidate_mean_ms": mean(candidate),
        "champion_mean_ms": mean(champion),
    }


def test_a_champion_has_a_time_only_once_it_finishes_every_test_lap() -> None:
    monitor = RunMonitor(Path("unused"))
    assert monitor.latest_champion_mean_s() is None
    assert monitor.latest_champion_finishes() is None
    nothing: list[int | None] = [None] * 8
    monitor._ingest(json.dumps(_test_event(nothing, nothing)).encode())
    # An unfinished lap is scored as 120 s, so this average is exactly 120 s: no lap time.
    assert monitor.tests[0].champion_mean_ms == 120_000
    assert monitor.latest_champion_mean_s() is None
    assert monitor.latest_champion_finishes() == (0, 8)
    some: list[int | None] = [15_000, None, 15_200, None, None, 15_100, None, None]
    monitor._ingest(json.dumps(_test_event(some, nothing, "promote")).encode())
    assert monitor.latest_champion_mean_s() is None  # 3 of 8 is still no time
    assert monitor.latest_champion_finishes() == (3, 8)
    assert not monitor.tests[1].candidate_finished
    every: list[int | None] = [15_000, 15_100, 15_200, 15_300, 15_000, 15_100, 15_200, 15_300]
    monitor._ingest(json.dumps(_test_event(every, some, "promote")).encode())
    assert monitor.latest_champion_mean_s() == pytest.approx(15.15)
    assert monitor.first_champion_mean_s() == pytest.approx(15.15)
    assert monitor.latest_champion_finishes() == (8, 8)
    # A slower driver is kept out: the champion's own laps are the standing ones.
    monitor._ingest(json.dumps(_test_event([15_400] * 8, every)).encode())
    assert monitor.latest_champion_mean_s() == pytest.approx(15.15)
    assert monitor.tests[3].candidate_finished and monitor.tests[3].champion_finished
    assert [test.standing_champion_s is None for test in monitor.tests] == [
        True, True, False, False,
    ]  # fmt: skip


def test_a_long_maps_champion_time_counts_up_to_its_runs_own_nonfinish_score() -> None:
    # A test with no lap list (an odd record) is judged by its mean alone: under 120 s for
    # a run from before the score was written, under the run's own on a long map.
    old = RunMonitor(Path("unused"))
    event = _test_event([1], [1]) | {
        "candidate_ms": [], "champion_ms": [],
        "candidate_mean_ms": 150_000.0, "champion_mean_ms": 150_000.0,
    }  # fmt: skip
    old._ingest(json.dumps(event).encode())
    assert old.tests[0].nonfinish_ms == 120_000 and old.tests[0].champion_finished is False
    # From the run's status, or from the test's own record.
    long = RunMonitor(Path("unused"))
    long.status = {"nonfinish_score_ms": 300_000}
    long._ingest(json.dumps(event).encode())
    assert long.tests[0].nonfinish_ms == 300_000 and long.tests[0].champion_finished
    assert long.latest_champion_mean_s() == pytest.approx(150.0)
    own = RunMonitor(Path("unused"))
    own._ingest(json.dumps(event | {"nonfinish_score_ms": 300_000}).encode())
    assert own.tests[0].champion_finished
    # A lap that did not finish stays no time, however long the map.
    laps: list[int | None] = [150_000, None]
    long._ingest(json.dumps(_test_event(laps, laps) | {"nonfinish_score_ms": 300_000}).encode())
    assert not long.tests[1].champion_finished
