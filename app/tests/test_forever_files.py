"""File writes that wait for a reader instead of failing (Windows cannot replace an open file)."""

from __future__ import annotations

import itertools
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from tmrl_speedrun import forever_files, forever_league
from tmrl_speedrun.forever_files import atomic_json, replace_file, retry_while_busy

windows_only = pytest.mark.skipif(os.name != "nt", reason="only Windows refuses the replace")


def test_a_busy_file_is_tried_again_until_it_is_free() -> None:
    now, waits, calls = [0.0], [], []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    def action() -> str:
        calls.append(now[0])
        if len(calls) < 4:
            raise PermissionError(13, "Access is denied")
        return "done"

    assert retry_while_busy(action, sleep=sleep, clock=lambda: now[0]) == "done"
    assert len(calls) == 4 and waits == [0.01, 0.02, 0.04]


def test_a_file_that_stays_busy_fails_after_the_timeout() -> None:
    now, calls = [0.0], []

    def sleep(seconds: float) -> None:
        now[0] += seconds

    def action() -> None:
        calls.append(now[0])
        raise PermissionError(13, "Access is denied")

    with pytest.raises(PermissionError):
        retry_while_busy(action, timeout_s=1.0, sleep=sleep, clock=lambda: now[0])
    assert calls[-1] >= 1.0 and len(calls) > 5
    # Waits grow but stay short, and other errors are not retried.
    assert max(b - a for a, b in itertools.pairwise(calls)) <= 0.25 + 1e-9
    attempts = []

    def missing() -> None:
        attempts.append(1)
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        retry_while_busy(missing, sleep=sleep, clock=lambda: now[0])
    assert attempts == [1]


def test_atomic_json_writes_the_whole_file_and_leaves_nothing_behind(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "status.json"
    atomic_json(target, {"b": 2, "a": 1})
    atomic_json(target, {"a": 3})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 3}
    assert [path.name for path in target.parent.iterdir()] == ["status.json"]
    with pytest.raises(ValueError):
        atomic_json(target, {"a": float("nan")})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 3}
    assert [path.name for path in target.parent.iterdir()] == ["status.json"]


@windows_only
def test_a_reader_holding_the_file_delays_the_write_instead_of_breaking_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "status.json"
    target.write_text('{"lap": 1}', encoding="utf-8")
    reader = target.open("rb")
    try:
        # This is the failure that ended a league: the reader blocks a plain replace.
        spare = tmp_path / "spare.tmp"
        spare.write_text("{}", encoding="utf-8")
        with pytest.raises(PermissionError):
            os.replace(spare, target)
        with pytest.raises(PermissionError):
            replace_file(spare, target, timeout_s=0.05)
        timer = threading.Timer(0.2, reader.close)
        timer.start()
        atomic_json(target, {"lap": 2})
        timer.join()
    finally:
        reader.close()
    assert json.loads(target.read_text(encoding="utf-8")) == {"lap": 2}


def test_a_status_that_cannot_be_written_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = forever_league.LeagueSpec(members=forever_league.default_members("lg", 2))
    root = tmp_path / "lg"
    root.mkdir()
    aggregator = forever_league.LeagueAggregator(
        root, tmp_path, spec, eval_every_episodes=10, log=lambda line: None, clock=lambda: 0.0
    )
    aggregator.start_session()
    timeouts: list[float] = []

    def busy(path: Any, value: Any, *, timeout_s: float) -> None:
        timeouts.append(timeout_s)
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(forever_league, "atomic_json", busy)
    aggregator.write_status(running=True, active={"lg-m01"})
    aggregator.write_status(running=False, active=set())
    # A running status gives up quickly; the final one waits longer before it is skipped.
    assert timeouts == [forever_files.STATUS_BUSY_TIMEOUT_S, forever_files.BUSY_TIMEOUT_S]
