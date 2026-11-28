"""The automatic polish: its rules, and the files it keeps (no simulator needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import auto_polish as auto
import polish_driver as polish


def row(size: float, mean_ms: float | None, finished: int = 16, copies: int = 16) -> dict:
    return {"size": size, "copies": copies, "finished_all": finished, "mean_ms": mean_ms}


def test_the_size_is_the_largest_one_whose_copies_stay_close() -> None:
    # tmrl-train's champion (2026-11-19): 0.01 cost nothing, 0.02 cost 36 ms.
    rows = [row(0.02, 36.0), row(0.005, -6.0), row(0.01, -7.0), row(0.04, 76.0)]
    assert auto.choose_size(rows, cost_ms=23.0) == 0.01
    # A size is only reached through the smaller ones: a lucky large size does not count.
    assert auto.choose_size([row(0.005, 4.0), row(0.01, 30.0), row(0.02, 2.0)], 10.0) == 0.005
    # One copy in sixteen may fail a start; more than that rules the size out.
    assert auto.choose_size([row(0.005, 4.0, finished=15), row(0.01, 5.0, finished=14)], 10.0) == (
        0.005
    )
    # What the smallest size loses is taken as given; sizes are judged by what they add.
    # A lab league's champion (2026-11-19): 37 ms lost to the smallest change already.
    lab = [row(0.002, 37.4), row(0.003, 52.9), row(0.005, 71.7), row(0.007, 69.0)]
    assert auto.choose_size(lab, cost_ms=23.7) == 0.003
    assert auto.choose_size([row(0.004, 26.0), row(0.007, 289.0)], 10.0) == 0.004
    # Even the smallest size is too much: half of it.
    assert auto.choose_size([row(0.004, 40.0), row(0.007, 41.0)], 10.0) == 0.002
    assert auto.choose_size([row(0.004, None, finished=1)], 10.0) == 0.002
    with pytest.raises(ValueError):
        auto.choose_size([], 10.0)


def test_the_thresholds_follow_the_lap_length() -> None:
    assert auto.allowed_cost_ms(15_500.0) == 8.0  # the floor, on a short lap
    assert auto.allowed_cost_ms(47_000.0) == pytest.approx(23.5)
    assert auto.flat_ms_for(10_000.0) == 2.0
    assert auto.flat_ms_for(47_000.0) == pytest.approx(7.05)


def test_a_search_is_flat_once_two_windows_of_rounds_no_longer_differ() -> None:
    falling = [15_600.0 - 2.0 * index for index in range(40)]
    assert not polish.is_flat(falling, window=20, least_ms=3.0)
    assert not polish.is_flat(falling[:39], window=20, least_ms=3.0)  # too few rounds to say
    level = [*falling, *([15_520.0, 15_523.0] * 20)]
    assert not polish.is_flat(level[:60], window=20, least_ms=3.0)  # still below the window before
    assert polish.is_flat(level, window=20, least_ms=3.0)
    assert not polish.is_flat(level, window=0, least_ms=3.0)  # 0 turns the rule off


def test_a_pass_gain_is_its_first_rounds_less_its_last() -> None:
    assert auto.pass_gain([15_600.0, 15_590.0], window=50) is None
    times = [15_600.0] * 10 + [15_580.0] * 10
    assert auto.pass_gain(times, window=50) == pytest.approx(20.0)
    assert auto.pass_gain(times, window=5) == pytest.approx(20.0)
    assert auto.pass_gain(list(reversed(times)), window=5) == pytest.approx(-20.0)


def test_only_the_last_part_goes_through_smaller_sizes() -> None:
    assert [auto.sizes_for(index, 2, 3) for index in range(2)] == [1, 3]
    assert [auto.sizes_for(index, 3, 2) for index in range(3)] == [1, 1, 2]
    assert auto.sizes_for(0, 1, 3) == 3  # a single part is the last one
    assert auto.sizes_for(1, 2, 0) == 1


def test_the_starting_driver_is_kept_unless_another_is_faster() -> None:
    assert auto.pick_driver({"start": 15_600.0, "best": 15_590.0, "last": 15_595.0}) == "best"
    assert auto.pick_driver({"start": 15_600.0, "best": 15_600.0, "average": 15_601.0}) == "start"
    assert auto.pick_driver({"start": 15_600.0}) == "start"


def test_two_drivers_are_compared_start_by_start() -> None:
    a = [(16, 15_600, 1.0), (17, 15_620, 1.0), (18, None, 0.4), (19, 15_610, 1.0)]
    b = [(16, 15_590, 1.0), (17, 15_600, 1.0), (18, 15_580, 1.0), (19, 15_615, 1.0)]
    check = auto.paired(a, b)
    assert (check["starts"], check["a_finished"], check["b_finished"]) == (4, 3, 4)
    assert check["a_mean_ms"] == pytest.approx(15_610.0)
    # Only the three starts both finished count for the difference.
    assert check["difference_ms"] == pytest.approx((-10 - 20 + 5) / 3)
    assert (check["b_faster_on"], check["b_slower_on"]) == (2, 1)
    assert check["give_or_take_ms"] > 0
    nothing = auto.paired([(16, None, 0.1)], [(16, None, 0.2)])
    assert nothing["difference_ms"] is None and nothing["give_or_take_ms"] is None


def test_the_starts_for_choosing_are_apart_from_all_the_others() -> None:
    sets = [
        set(polish.VALIDATION_NUMBERS), set(polish.HELD_OUT_NUMBERS),
        set(polish.SEARCH_NUMBERS), set(polish.PICK_NUMBERS),
    ]  # fmt: skip
    assert sum(len(numbers) for numbers in sets) == len(set().union(*sets)) == 264
    assert tuple(range(16, 116)) == polish.HELD_OUT_NUMBERS  # what compare_drivers.py uses
    # Every one of them is a different nudge.
    nudges = [polish.start_nudges(polish.NUDGED + number) for number in range(1, 264)]
    assert len(set(nudges)) == len(nudges) and all(any(nudge[2:]) for nudge in nudges)


def test_a_champion_is_polished_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auto, "AUTO_ROOT", tmp_path / "polish" / "auto")
    run_root = tmp_path / "forever" / "lg"
    run_root.mkdir(parents=True)
    assert auto.champion_number(run_root) == 0  # no board yet
    assert not auto.already_polished("lg", run_root)
    (run_root / auto.BOARD_FILE).write_text(json.dumps({"sequence": 26}), encoding="utf-8")
    assert auto.champion_number(run_root) == 26
    folder = auto.folder_for("lg", 26)
    assert folder == tmp_path / "polish" / "auto" / "lg" / "champion-26"
    folder.mkdir(parents=True)
    assert not auto.already_polished("lg", run_root)  # started, not finished
    auto.write_json(folder / auto.RESULT_FILE, {"kind": "auto_polish_result_v1"})
    assert auto.already_polished("lg", run_root)
    # A faster champion is a new one to polish.
    (run_root / auto.BOARD_FILE).write_text(json.dumps({"sequence": 27}), encoding="utf-8")
    assert not auto.already_polished("lg", run_root)
    # A driver named by hand never takes a champion's folder.
    named = auto.folder_for("lg", 27, tmp_path / "some-driver.pt")
    assert named.parent == folder.parent and named.name.startswith("driver-some-driver-")
    (run_root / auto.BOARD_FILE).write_text("not json", encoding="utf-8")
    assert auto.champion_number(run_root) == 0


def test_the_last_rounds_of_a_log_are_read_back(tmp_path: Path) -> None:
    log = tmp_path / polish.LOG_FILE
    assert auto.center_times(log, 5) == [] and auto.last_round(log) is None
    lines = [json.dumps({"round": index, "center_ms": 15_600.0 - index}) for index in range(1, 7)]
    log.write_text("\n".join(lines) + "\nhalf a li", encoding="utf-8")
    assert auto.last_round(log) == {"round": 6, "center_ms": 15_594.0}
    # The unfinished last line is skipped, and only this pass's rounds are asked for.
    assert auto.center_times(log, 3) == [15_595.0, 15_594.0]
    assert auto.center_times(log, 0) == []


def test_the_quick_settings_and_the_commands_parse() -> None:
    parser = auto.build_parser()
    args = parser.parse_args(["run", "--run", "lg"])
    assert args.parts == "steer,biases" and args.copies == 40 and args.flat_rounds == 100
    assert [float(text) for text in args.sizes.split(",")] == list(auto.SCAN_SIZES)
    assert parser.parse_args(["stop", "--run", "lg"]).command == "stop"
    with pytest.raises(SystemExit):
        auto.main(["run", "--run", "lg", "--copies", "5"])
