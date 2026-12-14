from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun.forever_training import _board_details, _standard_error

ROOT = Path(__file__).resolve().parents[1]


def _panel():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "forever_control_panel_board", ROOT / "tools" / "forever_control_panel.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_timed_champion_takes_its_spread_and_lap_count_to_the_board() -> None:
    assert _standard_error([1000.0]) is None
    assert _standard_error([1000.0, 1002.0, 1004.0, 1006.0]) == pytest.approx(2.582 / 2, abs=0.01)
    timed = {
        "time_ms": 427_000.0,
        "timed_on_fresh_starts": True,
        "timing_laps": 4,
        "timing_spread_ms": 1290.0,
        "finished_all": True,
    }
    assert _board_details(timed) == {
        "finished_all": True,
        "timed_on_fresh_starts": True,
        "timing_laps": 4,
        "timing_spread_ms": 1290.0,
    }
    # A champion timed the old way says only whether it finishes.
    assert _board_details({"time_ms": 1.0, "finished_all": False}) == {"finished_all": False}


def test_the_hero_tile_reads_the_boards_honest_time(tmp_path: Path) -> None:
    panel = _panel()
    run = tmp_path / "league"
    run.mkdir()
    board = run / panel.LEAGUE_BEST_FILE

    assert panel.board_timing(run) is None  # no board: not a league
    board.write_text(json.dumps({"time_ms": 427_959.75, "finished_all": True}), "utf-8")
    assert panel.board_timing(run) is None  # an older board, timed on the tests' starts

    board.write_text(
        json.dumps(
            {
                "time_ms": 431_200.0,
                "finished_all": True,
                "timed_on_fresh_starts": True,
                "timing_laps": 20,
                "timing_spread_ms": 410.0,
            }
        ),
        "utf-8",
    )
    panel._board_cache.clear()
    timing = panel.board_timing(run)
    assert timing is not None
    assert timing.seconds == pytest.approx(431.2)
    assert timing.words() == "timed on 20 fresh starts ± 0.41 s"
