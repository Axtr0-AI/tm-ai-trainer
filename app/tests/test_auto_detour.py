"""The automatic block step: its rules and the files it keeps (no simulator needed)."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import auto_detour as auto

from tmrl_speedrun.forever_league import (
    LeagueSpec,
    SharedLearnerSpec,
    default_members,
    record_league_spec,
)
from tmrl_speedrun.forever_training import RUN_FILE, write_run_config
from tmrl_speedrun.shared_learner import LEARNER_STATE_FILE
from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend
from tmrl_speedrun.tracks import record_run_track, valid_track_id

ROOT = Path(__file__).resolve().parents[1]
STEP = auto.detour.PATH_STEP_S
# The track the trainer comes with; its line is replaced by each test's own (``League``).
TRACK = "tmrl-train"
RECIPE = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2-short.toml"


def lap_path() -> np.ndarray:
    """A lap heading west with a hard corner (40 down to 20 m/s, from 3.0 s) and a light one
    (40 down to 30 m/s, from 8.5 s), one row a twentieth of a second."""

    speeds: list[float] = []
    turns: list[float] = []

    def stretch(seconds: float, first: float, last: float, turn: float = 0.0) -> None:
        rows = round(seconds / STEP)
        for row in range(rows):
            speeds.append(first + (last - first) * (row + 1) / rows)
            turns.append(turn / rows)

    stretch(3.0, 40, 40)
    stretch(1.0, 40, 20)
    stretch(0.5, 20, 20, 90.0)
    stretch(1.0, 20, 40)
    stretch(3.0, 40, 40)
    stretch(0.5, 40, 30)
    stretch(0.3, 30, 30, -30.0)
    stretch(0.5, 30, 40)
    stretch(3.0, 40, 40)
    heading, x, z = math.radians(270.0), 500.0, 500.0
    rows = [(x, 50.0, z)]
    for speed, turn in zip(speeds, turns, strict=True):
        heading += math.radians(turn)
        x += speed * STEP * math.sin(heading)
        z += speed * STEP * math.cos(heading)
        rows.append((x, 50.0, z))
    return np.asarray(rows)


def line_off_the_hard_corner_only() -> np.ndarray:
    """A reward line that is the lap itself, but up to the end of the hard corner, where it
    runs 20 m to the side of the lap's approach: one corner with a box that spares it."""

    points = lap_path()
    line = points.copy()
    side = math.radians(360.0)
    line[:100] = points[:100] + np.asarray([20.0 * math.sin(side), 0.0, 20.0 * math.cos(side)])
    return line


def _driver(value: float) -> dict[str, Any]:
    """A driver's weights, all ``value``."""

    import torch

    return {"layer.weight": torch.full((2, 3), value), "layer.bias": torch.full((2,), value)}


def _trial_learner() -> dict[str, Any]:
    """A trial's saved learner (as shared_learner.SharedLearner.save writes one): its own
    driver at the end, the average of it, its critics and its full state."""

    import torch

    critic = {"q.weight": torch.full((3, 3), 7.0)}
    return {
        "actor": _driver(0.0), "average_actor": _driver(0.5), "critic": critic,
        "log_alpha": -2.0, "updates": 900, "state_id": "trial-save",
        "full": {"actor": _driver(0.0), "critic": critic, "updates": 900},
    }  # fmt: skip


def _save(path: Path, payload: Any) -> bytes:
    import torch

    torch.save(payload, path)
    return path.read_bytes()


def spec_of(name: str = "lg", cars: int = 2) -> LeagueSpec:
    return LeagueSpec(
        members=default_members(name, cars, recipe=((RECIPE, 1.0),)),
        shared_learner=SharedLearnerSpec(
            device="cuda",
            batch_size=1024,
            lean_update=True,
            fast_update=True,
            replay_on_card=True,
        ),
    )


class League:
    """A league's files in a folder of the test's own, and what the step did to them."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: np.ndarray) -> None:
        self.runs = tmp_path / "runs" / "forever"
        self.tracks = tmp_path / "tracks"
        self.root = self.runs / "lg"
        self.root.mkdir(parents=True)
        shutil.copytree(ROOT / "tracks" / TRACK, self.tracks / TRACK)
        write_run_config(self.root, RECIPE)
        record_run_backend(
            self.root / RUN_FILE, TickGymSettings(map_path=Path("m.Map.Gbx"), sight="rays-v1")
        )
        record_run_track(self.root / RUN_FILE, TRACK)
        record_league_spec(self.root / RUN_FILE, spec_of())
        (self.root / auto.BOARD_FILE).write_text(
            json.dumps({"sequence": 4, "time_ms": 18_500.0}), encoding="utf-8"
        )
        (self.root / auto.BOARD_DRIVER).write_bytes(b"champion")
        (self.root / LEARNER_STATE_FILE).write_bytes(b"league learner")
        (self.root / auto.LAP_PATH_FILE).write_text(
            "# x,y,z\n" + "".join(f"{x:.2f},{y:.2f},{z:.2f}\n" for x, y, z in lap_path()),
            encoding="utf-8",
        )
        self.forgotten: list[str] = []
        self.trials: list[str] = []
        self.commands: list[list[str]] = []
        self.finishes = True
        self.ended = "completed"  # how each trial's league ends (forever_league.SESSION_*)
        self.champion_bytes = b""
        self.stop_file = tmp_path / "stop"
        self.stop_after_trial = False
        self.paired: dict[str, Any] = {
            "first": {"finished": 100, "starts": 100, "mean_s": 17.80},
            "second": {"finished": 100, "starts": 100, "mean_s": 18.60},
            "starts_both_finished": 100, "difference_s": 0.8, "give_or_take_s": 0.01,
        }  # fmt: skip
        monkeypatch.setattr(auto, "RUNS_ROOT", self.runs)
        monkeypatch.setattr(auto, "TRACKS_ROOT", self.tracks)
        monkeypatch.setattr(auto, "AUTO_ROOT", tmp_path / "auto")
        monkeypatch.setattr(auto.detour, "track_line", lambda _root, _track: line)
        monkeypatch.setattr(auto, "forget_replay", self.forgotten.append)
        monkeypatch.setattr(auto, "run_trial", self.run_trial)
        monkeypatch.setattr(auto, "compare_champions", self.compare)

    def run_trial(
        self, step: Any, command: list[str], trial: str, **_how: Any
    ) -> tuple[str, float]:
        self.trials.append(trial)
        self.commands.append(command)
        # The trial's league and its copy of the track are there, as a real one leaves them.
        track_id = command[command.index("--track") + 1]
        assert (self.tracks / track_id / auto.MARKER).is_file()
        for folder in (self.runs / trial, self.runs / f"{trial}-m01"):
            folder.mkdir()
            # As the real run_trial leaves it, in the league's folder and its cars'.
            (folder / auto.MARKER).write_text("trial\n", encoding="utf-8")
        root = self.runs / trial
        # Its learner at the end drives another driver (0.0) than the champion it timed (1.0).
        _save(root / LEARNER_STATE_FILE, _trial_learner())
        if self.finishes:
            (root / auto.BOARD_FILE).write_text(json.dumps({"time_ms": 17_810.0}), "utf-8")
            self.champion_bytes = _save(
                root / auto.BOARD_DRIVER,
                {"learner": {"actor": _driver(1.0)}, "record": {"time_ms": 17_810.0}},
            )
            (root / auto.LAP_PATH_FILE).write_text("# x,y,z\n", encoding="utf-8")
        if self.stop_after_trial:
            self.stop_file.write_text("stop\n", encoding="utf-8")
        return self.ended, 12.0

    def compare(self, run: str, first: Path, second: Path, *, track: str) -> dict[str, Any]:
        assert first == self.runs / run / auto.BOARD_DRIVER
        assert second == self.root / auto.BOARD_DRIVER and track == TRACK
        return self.paired

    def step(self, *more: str) -> int:
        return auto.main(["run", "--run", "lg", "--stop-file", str(self.stop_file), *more])

    def result(self) -> dict[str, Any]:
        return json.loads((auto.folder_for("lg", 4) / auto.RESULT_FILE).read_text("utf-8"))

    def nothing_of_a_trial_is_left(self) -> bool:
        return sorted(path.name for path in self.runs.iterdir()) == ["lg"] and sorted(
            path.name for path in self.tracks.iterdir()
        ) == [TRACK]


def test_a_trials_names_tell_it_from_the_league_and_from_other_leagues() -> None:
    assert auto.trial_name("2-vacanza-1", 2) == "2-vacanza-1-blk2"
    for league in ("lg", "4-two-taps-four-luck-1", "a-league-with-a-very-long-name-indeed"):
        first, second = auto.trial_track(TRACK, league, 1), auto.trial_track(TRACK, league, 2)
        assert valid_track_id(first) and valid_track_id(second) and first != second
    assert auto.trial_track(TRACK, "lg", 1) != auto.trial_track(TRACK, "lh", 1)


def test_a_trial_league_is_started_like_the_league_itself() -> None:
    backend = TickGymSettings(map_path=Path("m.Map.Gbx"), sight="rays-v1", seed=3)
    command = auto.trial_command("lg", spec_of(cars=10), backend, "lg-blk1", "copy-d1", 30.0)

    def value(flag: str) -> str:
        return command[command.index(flag) + 1]

    assert value("--run-name") == "lg-blk1" and value("--track") == "copy-d1"
    assert value("--source-run") == "lg" and value("--max-minutes") == "30.0"
    assert value("--league-members") == "10" and value("--learner-batch") == "1024"
    assert value("--league-config").replace("\\", "/").endswith(RECIPE)
    assert value("--shared-learner") == "cuda" and value("--gym-sight") == "rays-v1"
    assert value("--gym-seed") == "3"
    for flag in ("--learner-lean", "--learner-fast", "--learner-replay-on-card"):
        assert flag in command
    # Nothing the league does not have: no forced start pedals, no scouts, no fresh driver.
    for flag in ("--learner-start-tries", "--learner-scouts", "--fresh", "--gym-network"):
        assert flag not in command
    plain = LeagueSpec(
        members=default_members("lg", 2, recipe=((RECIPE, 1.0),)),
        shared_learner=SharedLearnerSpec(device="cpu", average_decay=0.995, start_tries=0.2),
    )
    command = auto.trial_command("lg", plain, backend, "lg-blk1", "copy-d1", 30.0)
    assert value("--learner-average") == "0.995" and value("--learner-start-tries") == "0.2"
    assert "--learner-lean" not in command and "--learner-replay-on-card" not in command
    # A league that sees no lidar: its trial is told so, rather than left to pick its own.
    blind = TickGymSettings(map_path=Path("m.Map.Gbx"), seed=3)
    command = auto.trial_command("lg", spec_of(cars=10), blind, "lg-blk1", "copy-d1", 30.0)
    assert "--gym-no-sight" in command and "--gym-sight" not in command


def test_a_trial_learns_as_its_league_does_with_noise_scouts() -> None:
    backend = TickGymSettings(map_path=Path("m.Map.Gbx"), sight="rays-v1", seed=3)
    spec = LeagueSpec(
        members=default_members("lg", 10, recipe=((RECIPE, 1.0),)),
        shared_learner=SharedLearnerSpec(device="cuda", batch_size=1024, noise_scouts=3),
    )
    command = auto.trial_command("lg", spec, backend, "lg-blk1", "copy-d1", 30.0)

    def value(flag: str) -> str:
        return command[command.index(flag) + 1]

    assert value("--learner-noise-scouts") == "3"
    assert value("--learner-noise-sizes") == "0.01,0.02,0.04"
    # Its cars are not forced to do anything the league's are not.
    assert "--learner-start-tries" not in command
    # The trainer takes the command as it is and records the same scouts.
    trainer = _trainer()
    args = trainer.build_parser().parse_args(command[3:])
    assert args.learner_noise_scouts == 3 and args.learner_noise_sizes == "0.01,0.02,0.04"
    assert args.gym_sight == "rays-v1" and args.source_run == "lg"
    own = LeagueSpec(
        members=spec.members,
        shared_learner=SharedLearnerSpec(device="cuda", noise_scouts=2, noise_sizes=(0.02,)),
    )
    command = auto.trial_command("lg", own, backend, "lg-blk1", "copy-d1", 30.0)
    assert value("--learner-noise-scouts") == "2" and value("--learner-noise-sizes") == "0.02"
    # Without noise scouts nothing of them is passed.
    command = auto.trial_command("lg", spec_of(cars=10), backend, "lg-blk1", "copy-d1", 30.0)
    assert not any("noise" in part for part in command)


def _trainer() -> Any:
    import importlib.util

    found = importlib.util.spec_from_file_location(
        "train_forever_detour_trial", ROOT / "tools" / "train_forever.py"
    )
    assert found is not None and found.loader is not None
    module = importlib.util.module_from_spec(found)
    sys.modules[found.name] = module
    found.loader.exec_module(module)
    return module


def test_a_time_limit_cuts_the_trials_to_fit_and_a_step_without_room_stays_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time as real_time
    from types import SimpleNamespace

    clock = [1000.0]
    monkeypatch.setattr(
        auto,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0], time=real_time.time, sleep=real_time.sleep,
            strftime=real_time.strftime,
        ),
    )  # fmt: skip

    def league_with_two_boxes(name: str) -> League:
        side = line_off_the_hard_corner_only()
        side[140:] = lap_path()[140:] + np.asarray([20.0, 0.0, 0.0])
        league = League(tmp_path / name, monkeypatch, side)
        league.paired = league.paired | {"difference_s": -0.2}
        trial = league.run_trial

        def twelve_minutes(*args: Any, **how: Any) -> tuple[str, float]:
            clock[0] += 12 * 60.0
            return trial(*args, **how)

        monkeypatch.setattr(auto, "run_trial", twelve_minutes)
        return league

    def minutes(command: list[str]) -> str:
        return command[command.index("--max-minutes") + 1]

    # Room for both trials; each is cut to what is left less the reserve for its timing.
    league = league_with_two_boxes("roomy")
    assert league.step("--max-minutes", "40") == 0
    assert [minutes(command) for command in league.commands] == ["30.0", "25.0"]
    assert league.result()["outcome"] == "not kept" and "out_of_time" not in league.result()
    # Room for one: the second is not begun, and the step is over (the first box was tried).
    league = league_with_two_boxes("one")
    assert league.step("--max-minutes", "20") == 0
    assert [minutes(command) for command in league.commands] == ["17.0"]
    assert league.result()["out_of_time"] is True and auto.already_tried("lg", league.root)
    assert league.nothing_of_a_trial_is_left()
    # No room at all: nothing is tried or written down, so the step is due again.
    league = league_with_two_boxes("none")
    assert league.step("--max-minutes", "8") == 0 and league.commands == []
    assert not auto.already_tried("lg", league.root)
    status = json.loads((auto.folder_for("lg", 4) / auto.STATUS_FILE).read_text("utf-8"))
    assert status["state"] == auto.OUT_OF_TIME
    # Without a limit the trials are as long as asked.
    league = league_with_two_boxes("free")
    assert league.step("--trial-minutes", "50") == 0
    assert [minutes(command) for command in league.commands] == ["50.0", "50.0"]


def test_a_comparison_is_read_from_what_the_timing_tool_prints() -> None:
    text = (
        "A (league-best.pt): finished 100 of 100; mean 17.796 s, middle 17.790 s, "
        "fastest 17.701 s, slowest 18.102 s\n"
        "B (league-best.pt): finished 99 of 100; mean 18.405 s, middle 18.400 s, "
        "fastest 18.311 s, slowest 18.900 s\n"
        "same-start difference (B minus A) over 99 starts: +0.609 s, give or take 0.011 s\n"
    )
    read = auto.read_comparison(text)
    assert read["first"]["mean_s"] == 17.796 and read["second"]["finished"] == 99
    assert read["difference_s"] == 0.609 and read["give_or_take_s"] == 0.011
    assert read["starts_both_finished"] == 99
    assert "error" in auto.read_comparison("Traceback: no such track")


def test_a_trials_driver_is_kept_only_if_it_is_clearly_faster_and_finishes() -> None:
    def paired(difference: float | None, doubt: float = 0.01, finished: int = 100) -> dict:
        report: dict[str, Any] = {
            "first": {"finished": finished, "starts": 100, "mean_s": 17.8},
            "second": {"finished": 100, "starts": 100, "mean_s": 18.6},
            "give_or_take_s": doubt,
        }
        if difference is not None:
            report["difference_s"] = difference
        return report

    assert auto.verdict(paired(0.8), 0.02) == (
        True, "faster by 0.800 s on the same starts (17.800 s against 18.600 s)",
    )  # fmt: skip
    # Not by less than the least gain asked for, nor by less than the timing's own doubt.
    assert auto.verdict(paired(0.02), 0.02)[0] is False
    assert auto.verdict(paired(0.05, doubt=0.06), 0.02)[0] is False
    assert auto.verdict(paired(-0.3), 0.02)[1].startswith("not faster")
    # Two failed starts more are let pass, three are not.
    assert auto.verdict(paired(0.8, finished=98), 0.02)[0] is True
    assert auto.verdict(paired(0.8, finished=97), 0.02) == (
        False, "finishes less often (97 against 100 of 100 starts)",
    )  # fmt: skip
    assert auto.verdict(paired(None), 0.02) == (False, "too few starts finished by both")
    assert auto.verdict({"error": "x"}, 0.02) == (False, "the comparison failed")


def test_a_faster_trial_gives_the_league_its_learner_and_leaves_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    track_before = (league.tracks / TRACK / "track.json").read_bytes()
    assert not auto.already_tried("lg", league.root)
    assert league.step() == 0
    result = league.result()
    assert result["kept"] is True and result["outcome"] == "kept" and result["kept_trial"] == 1
    assert result["corners"] == 2 and result["boxes"] == 1 and result["champion"] == 4
    (trial,) = result["trials"]
    assert trial["run"] == "lg-blk1" and trial["why"].startswith("faster by 0.800 s")
    assert trial["block"]["name"] == "Block trial" and trial["corner"]["lost_s"] > 0.5
    # The league has the trial's learner, driving the very champion that was timed (not the
    # driver the learner had at its end); its own is kept beside it; its replay is cleared.
    import torch

    from tmrl_speedrun.safe_load import load_state

    handed = load_state(league.root / LEARNER_STATE_FILE)
    for driver in (handed["actor"], handed["average_actor"], handed["full"]["actor"]):
        assert all(torch.equal(driver[key], value) for key, value in _driver(1.0).items())
    # Everything else is the trial learner's own.
    assert torch.equal(handed["critic"]["q.weight"], torch.full((3, 3), 7.0))
    assert handed["updates"] == 900 and handed["state_id"] == "trial-save"
    assert handed["full"]["updates"] == 900
    aside = league.root / "learner-state.before-block-4.pt"
    assert aside.read_bytes() == b"league learner" and result["learner_as_it_was"] == aside.name
    assert league.forgotten == ["lg", "lg-blk1"]
    kept = (auto.folder_for("lg", 4) / auto.KEPT_DRIVER).read_bytes()
    assert kept == league.champion_bytes != b""
    # The champion's file and the league's track are as they were: the league's own tests
    # put the new driver on its board, and the block is not on its track.
    assert (league.root / auto.BOARD_DRIVER).read_bytes() == b"champion"
    assert (league.tracks / TRACK / "track.json").read_bytes() == track_before
    assert league.nothing_of_a_trial_is_left()
    # The same champion is not tried twice.
    assert auto.already_tried("lg", league.root)
    assert league.step() == 0 and league.trials == ["lg-blk1"]
    assert league.step("--again") == 0 and league.trials == ["lg-blk1", "lg-blk1"]


def test_a_trial_that_is_not_faster_changes_nothing_about_the_league(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A line 20 m to the side of the lap at both corners: each has a box that spares it.
    side = line_off_the_hard_corner_only()
    side[140:] = lap_path()[140:] + np.asarray([20.0, 0.0, 0.0])
    league = League(tmp_path, monkeypatch, side)
    league.paired = league.paired | {"difference_s": -0.2}
    assert league.step() == 0
    result = league.result()
    assert result["kept"] is False and result["outcome"] == "not kept" and result["boxes"] == 2
    assert [trial["run"] for trial in result["trials"]] == ["lg-blk1", "lg-blk2"]
    assert all(trial["why"].startswith("not faster") for trial in result["trials"])
    # The costliest corner is tried first.
    first, second = (trial["corner"]["lost_s"] for trial in result["trials"])
    assert first > second
    assert (league.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert not list(league.root.glob("learner-state.before-block-*"))
    assert "lg" not in league.forgotten and league.nothing_of_a_trial_is_left()
    assert auto.already_tried("lg", league.root)


def test_a_box_that_is_a_dead_end_is_dropped_without_a_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    league.finishes = False
    monkeypatch.setattr(auto, "compare_champions", lambda *_a, **_k: pytest.fail("timed"))
    assert league.step("--trials", "1") == 0
    (trial,) = league.result()["trials"]
    assert trial["kept"] is False and trial["why"] == "no finished lap in 6 minutes"
    assert (league.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert league.nothing_of_a_trial_is_left()


def test_a_driver_on_the_lines_own_way_has_nothing_to_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, lap_path())
    assert league.step() == 0
    result = league.result()
    assert result["outcome"] == "nothing to try" and result["trials"] == []
    assert result["corners"] == 2 and result["boxes"] == 0
    assert "the reward line's own way at all 2 corner(s)" in result["why"]
    assert league.trials == [] and league.forgotten == [] and league.nothing_of_a_trial_is_left()
    # It costs nothing and is not asked again for this champion.
    assert auto.already_tried("lg", league.root)
    assert auto.main(["check", "--run", "lg"]) == 0


def test_a_stop_request_clears_the_trial_and_leaves_the_step_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    league.stop_after_trial = True
    monkeypatch.setattr(auto, "compare_champions", lambda *_a, **_k: pytest.fail("timed"))
    assert league.step() == 0
    assert not (auto.folder_for("lg", 4) / auto.RESULT_FILE).exists()
    assert not auto.already_tried("lg", league.root)
    assert (league.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert league.nothing_of_a_trial_is_left()


def test_only_folders_with_the_tools_mark_are_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    # A league and a track of the player's own that happen to have a trial's names.
    theirs = league.runs / "lg-blk1"
    theirs.mkdir()
    (theirs / "trainer-state.pt").write_bytes(b"theirs")
    copy = league.tracks / auto.trial_track(TRACK, "lg", 1)
    copy.mkdir()
    left = auto.remove_trial("lg-blk1", copy.name)
    assert len(left) == 2 and all("not made by this tool" in item for item in left)
    assert (theirs / "trainer-state.pt").read_bytes() == b"theirs" and copy.is_dir()
    # The step does not begin on top of them, and the league is as it was.
    assert league.step() == 1
    assert league.trials == [] and league.forgotten == []
    assert (league.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert (theirs / "trainer-state.pt").read_bytes() == b"theirs"


def test_only_the_trials_own_cars_are_removed_and_one_in_the_way_stops_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    # A run of the player's own that happens to look like a car of a bigger trial: the
    # league has 2 cars, so its trial's cars are lg-blk1-m01 and lg-blk1-m02 only.
    theirs = league.runs / "lg-blk1-m15"
    theirs.mkdir()
    (theirs / "trainer-state.pt").write_bytes(b"theirs")
    assert auto.car_names("lg-blk1", 2) == ["lg-blk1-m01", "lg-blk1-m02"]
    assert league.step("--trials", "1") == 0 and league.trials == ["lg-blk1"]
    assert (theirs / "trainer-state.pt").read_bytes() == b"theirs"
    assert not (league.runs / "lg-blk1").exists() and not (league.runs / "lg-blk1-m01").exists()
    # A folder with the name of one of the trial's own cars that this tool did not make is
    # in the way: nothing is begun, and it is left as it is.
    shutil.rmtree(auto.AUTO_ROOT)
    car = league.runs / "lg-blk1-m02"
    car.mkdir()
    (car / "trainer-state.pt").write_bytes(b"theirs too")
    left = auto.remove_trial("lg-blk1", auto.trial_track(TRACK, "lg", 1), 2)
    assert left == ["runs/forever/lg-blk1-m02 (not made by this tool)"]
    assert league.step("--trials", "1") == 1 and league.trials == ["lg-blk1"]
    assert (car / "trainer-state.pt").read_bytes() == b"theirs too"
    assert (theirs / "trainer-state.pt").read_bytes() == b"theirs"
    # The cars a trial's own league record names count too; a name that is not one of its
    # cars, whatever a record says, is never touched.
    shutil.rmtree(car)
    root = league.runs / "lg-blk1"
    root.mkdir()
    (root / auto.MARKER).write_text("trial\n", encoding="utf-8")
    write_run_config(root, RECIPE)
    members = (*default_members("lg-blk1", 3), *default_members("lg", 1))
    record_league_spec(root / RUN_FILE, LeagueSpec(members=members))
    assert auto.car_names("lg-blk1") == ["lg-blk1-m01", "lg-blk1-m02", "lg-blk1-m03"]
    for name in ("lg-blk1-m03", "lg-m01"):
        (league.runs / name).mkdir()
        (league.runs / name / auto.MARKER).write_text("trial\n", encoding="utf-8")
    assert auto.remove_trial("lg-blk1", "no-such-track", 2) == []
    assert not root.exists() and not (league.runs / "lg-blk1-m03").exists()
    assert (league.runs / "lg-m01").is_dir() and theirs.is_dir()


def test_a_trial_that_never_ends_after_a_stop_is_asked_again_then_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time as real_time
    from types import SimpleNamespace

    clock = [1000.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(
        auto, "time",
        SimpleNamespace(time=lambda: clock[0], sleep=sleep, strftime=real_time.strftime),
    )  # fmt: skip
    monkeypatch.setattr(auto, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(auto, "stop_grace_s", lambda: 300.0)
    asked: list[float] = []
    ended: list[str] = []
    monkeypatch.setattr(auto, "stop_league", lambda run: asked.append(clock[0]))
    monkeypatch.setattr(auto, "end_frozen", lambda run, process: ended.append(run))

    class NeverEnds:
        pid = 1

        def __init__(self, command: list[str], **_how: Any) -> None:
            pass

        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> int:
            raise AssertionError("waited on a trial that never ends")

    monkeypatch.setattr(auto.subprocess, "Popen", NeverEnds)
    # The stop is asked for before the trial's session began (its own stop file would be
    # deleted when the session begins): it is asked again every minute, and the trial is
    # ended once the time a stopping league is given is over.
    stop_file = tmp_path / "stop"
    stop_file.write_text("stop\n", encoding="utf-8")
    step = auto.Step("lg", tmp_path / "step", stop_file)
    state, minutes = auto.run_trial(
        step, ["train"], "lg-blk1", minutes=30.0, within=6.0, label="Block trial 1", cars=2
    )
    assert state == auto.SESSION_INTERRUPTED and ended == ["lg-blk1"]
    # Asked at once, then once a minute until the 300 s were over.
    assert asked == [1010.0, 1070.0, 1130.0, 1190.0, 1250.0, 1310.0]
    assert 5.0 < minutes < 6.0
    log = (tmp_path / "step" / auto.LOG_FILE).read_text(encoding="utf-8")
    assert "has not stopped 5 min after it was asked to; it is ended" in log
    # The time it is given is the trainer's own wait for a stopping learner, and some.
    monkeypatch.undo()
    trainer = auto.trainer_module()
    assert auto.stop_grace_s() == (
        trainer.LEARNER_STOP_WAIT_S + trainer.LEARNER_SAVE_MAX_S + auto.CARS_STOP_MINUTES * 60
    )


def test_a_league_the_step_is_not_for_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    with pytest.raises(auto.StepError, match="not a league"):
        auto.league_facts("no-such-league")
    # Cars that each learn for themselves have no one learner to hand over.
    record_league_spec(league.root / RUN_FILE, LeagueSpec(members=default_members("lg", 2)))
    with pytest.raises(auto.StepError, match="one learner"):
        auto.league_facts("lg")
    assert league.step() == 1 and league.trials == []


def test_a_map_added_with_no_lap_has_no_line_to_judge_a_box_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.trail import EXPLORE_SOURCE

    league = League(tmp_path, monkeypatch, line_off_the_hard_corner_only())
    file = league.tracks / TRACK / "track.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    file.write_text(json.dumps({**record, "source": EXPLORE_SOURCE}), encoding="utf-8")
    with pytest.raises(auto.StepError, match="no lap"):
        auto.league_facts("lg")
    assert league.step() == 1 and league.trials == [] and league.nothing_of_a_trial_is_left()
    assert not auto.already_tried("lg", league.root)


def test_a_name_that_is_not_one_is_never_handed_to_a_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, LEARNER_WSL, ThisPC

    ran: list[Any] = []
    monkeypatch.setattr(auto.subprocess, "call", lambda *a, **_k: ran.append(a) or 0)
    monkeypatch.setattr(auto, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(auto, "THIS_PC", ThisPC(gpu_learner=LEARNER_WSL))
    with pytest.raises(auto.StepError, match="hand to a shell"):
        auto.forget_replay("x; rm -rf ~")
    assert ran == []
    if os.name == "nt":  # WSL's paths are made from a Windows drive
        auto.forget_replay("2-vacanza-1-blk1")
        (command,) = ran[0]
        # No Linux shell, and only the folder named after this copy's own league folder:
        # never the one kept under the name alone, which may be another copy's league.
        league = auto.trainer_module().wsl_path(tmp_path / "2-vacanza-1-blk1")
        folder = auto.wsl_replay_folder(league)
        assert folder.startswith("tmrl-runs/shared-learner/2-vacanza-1-blk1-")
        assert command == [
            "wsl.exe", "-d", auto.WSL_DISTRO, "--cd", "~", "--exec", "rm", "-rf", "--", folder,
        ]  # fmt: skip
    # A learner that runs where the trainer does keeps the replay in the league's folder.
    ran.clear()
    monkeypatch.setattr(auto, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    kept = tmp_path / "lg" / auto.NATIVE_REPLAY_FOLDER
    kept.mkdir(parents=True)
    (kept / "rows.pt").write_bytes(b"rows")
    (tmp_path / "lg" / "trainer-state.pt").write_bytes(b"kept")
    auto.forget_replay("lg")
    assert ran == [] and not kept.exists()
    assert (tmp_path / "lg" / "trainer-state.pt").read_bytes() == b"kept"


def test_a_champion_that_does_not_fit_the_trials_learner_is_not_handed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(auto, "forget_replay", lambda _run: None)
    league_root, trial_root = tmp_path / "lg", tmp_path / "lg-blk1"
    league_root.mkdir()
    trial_root.mkdir()
    (league_root / LEARNER_STATE_FILE).write_bytes(b"league learner")
    _save(trial_root / LEARNER_STATE_FILE, _trial_learner())
    # Another shape of driver: refused, and nothing of the league's changes.
    other = {"layer.weight": torch.zeros(4, 3), "layer.bias": torch.zeros(4)}
    _save(trial_root / auto.BOARD_DRIVER, {"learner": {"actor": other}})
    with pytest.raises(auto.StepError, match="not built like"):
        auto.adopt(league_root, trial_root, 4)
    assert (league_root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert sorted(path.name for path in league_root.iterdir()) == [LEARNER_STATE_FILE]
    # A handed-over file that would not be that driver after all is refused too.
    _save(trial_root / auto.BOARD_DRIVER, {"learner": {"actor": _driver(1.0)}})
    monkeypatch.setattr(auto, "drives_the_champion", lambda path, champion: False)
    with pytest.raises(auto.StepError, match="does not drive the timed champion"):
        auto.adopt(league_root, trial_root, 4)
    assert (league_root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    assert sorted(path.name for path in league_root.iterdir()) == [LEARNER_STATE_FILE]


def test_a_trial_whose_league_failed_is_not_kept_and_one_interrupted_is_as_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its league ended with an error: the block is dropped, and the step has its result.
    failed = League(tmp_path / "failed", monkeypatch, line_off_the_hard_corner_only())
    failed.ended = "failed"
    assert failed.step() == 0
    (trial,) = failed.result()["trials"]
    assert trial["kept"] is False and trial["why"] == "its league ended with an error"
    assert failed.result()["outcome"] == "not kept" and failed.nothing_of_a_trial_is_left()
    assert (failed.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"
    # It stopped early (too little disk space, a frozen learner): nothing is known of the
    # block, so nothing is written down and the step is due again, as after a stop.
    cut = League(tmp_path / "cut", monkeypatch, line_off_the_hard_corner_only())
    cut.ended = "interrupted"
    assert cut.step() == 0
    assert not (auto.folder_for("lg", 4) / auto.RESULT_FILE).exists()
    assert not auto.already_tried("lg", cut.root) and cut.nothing_of_a_trial_is_left()
    status = json.loads((auto.folder_for("lg", 4) / auto.STATUS_FILE).read_text("utf-8"))
    assert status["state"] == "stopped"
    assert (cut.root / LEARNER_STATE_FILE).read_bytes() == b"league learner"


def test_a_trials_ending_is_read_from_the_trainers_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auto, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(auto, "POLL_S", 0.0)
    step = auto.Step("lg", tmp_path / "step", None)

    def ending_with(code: int) -> Any:
        class Ended:
            def __init__(self, command: list[str], **_how: Any) -> None:
                pass

            def poll(self) -> int:
                return code

            def wait(self, timeout: float | None = None) -> int:
                return code

        return Ended

    for code, wanted in ((0, "completed"), (1, "failed"), (75, "interrupted"), (2, "failed")):
        monkeypatch.setattr(auto.subprocess, "Popen", ending_with(code))
        ended, _minutes = auto.run_trial(
            step, ["train"], "lg-blk1", minutes=30.0, within=6.0, label="Block trial 1"
        )
        assert ended == wanted


@pytest.mark.skipif(os.name != "nt", reason="WSL's paths are made from a Windows drive")
def test_a_frozen_trials_learner_in_wsl_is_ended_by_its_exact_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import re

    from tmrl_speedrun.this_pc import LEARNER_WSL, ThisPC

    calls: list[list[str]] = []
    monkeypatch.setattr(auto.subprocess, "call", lambda command, **_how: calls.append(command))
    monkeypatch.setattr(auto, "RUNS_ROOT", tmp_path / "copy" / "runs" / "forever")
    monkeypatch.setattr(auto, "THIS_PC", ThisPC(gpu_learner=LEARNER_WSL))

    class Done:
        pid = 1

        def wait(self, timeout: float | None = None) -> int:
            return 0

    auto.end_frozen("lg-blk1", Done())  # type: ignore[arg-type]
    # The trainer's own way (end_wsl_learner): straight to pkill, with no Linux shell to
    # split the pattern (through one, pkill took "--run" for its own option and ended
    # nothing), and matched by this copy's folder of the trial exactly.
    pkill = next(command for command in calls if "pkill" in command)
    trainer = auto.trainer_module()
    assert pkill[:5] == ["wsl.exe", "-d", trainer.WSL_DISTRO, "--exec", "pkill"]
    here = trainer.wsl_path(auto.RUNS_ROOT / "lg-blk1")
    line = f"python -u /x/tools/shared_learner.py --run {here} --config c"
    assert re.search(pkill[-1], line)
    assert not re.search(pkill[-1], line.replace("lg-blk1", "lg-blk12"))
    assert not re.search(pkill[-1], line.replace(here, "/mnt/d/other/runs/forever/lg-blk1"))
