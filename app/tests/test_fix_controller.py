"""The league controller's fixes from the code check of 27 November 2026.

A frozen learner is stopped (item 1); the league watches its drives' free space (item 2);
the PC is kept awake while it trains (item 3); a PC that slept does not count as training
time (item 4); a run continued from a GPU league gets that league's trained critics or is
refused (item 9); a league of learning cars on a no-lap map gets the no-lap recipe (item
13); a new run that would see or be built otherwise than its source is refused before
anything is made (item 19); and a league's start reads only the end of the event logs
(item 26).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

import tmrl_speedrun.forever_league as league
from tmrl_speedrun.config import load_config
from tmrl_speedrun.forever_monitor import RunMonitor
from tmrl_speedrun.forever_training import (
    EVENTS_FILE,
    RUN_FILE,
    SESSION_LIMITS_FILE,
    STATE_FILE,
    STATUS_FILE,
    STOP_FILE,
    SessionLimits,
    write_run_config,
)
from tmrl_speedrun.tickgym_environment import TickGymSettings, record_run_backend

ROOT = Path(__file__).resolve().parents[1]
FOREVER_CONFIG = "configs/tmrl-train-qrsac-forever-v1.toml"
IQN_CARS = ROOT / "configs" / "iqn" / "cars-short.toml"
OBS_DIM = 8


def _load_tool(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "train_forever.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    tool = _load_tool(f"train_forever_fix_{tmp_path.name}")
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    # Never the player's game files, nor this PC's sleep or disks, unless a test says so.
    monkeypatch.setenv(tool.NO_GAME_KILL_BLOCKS_ENV, "1")
    monkeypatch.setattr(tool, "KeepAwake", FakeAwake)
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (folders[0], 500.0))
    return tool


class FakeAwake:
    started: ClassVar[list[str]] = []
    stopped: ClassVar[list[str]] = []

    def start(self) -> str:
        FakeAwake.started.append("start")
        return "This PC is kept awake while it trains (test)."

    def stop(self) -> None:
        FakeAwake.stopped.append("stop")


def _map(tmp_path: Path) -> Path:
    map_file = tmp_path / "Map With Spaces é.Map.Gbx"
    map_file.write_bytes(b"map")
    return map_file


def _no_lap_track(tool: Any, map_file: Path) -> Any:
    from tmrl_speedrun import tracks, trail

    return tracks.Track(
        id="no-lap", name="No lap", map_path=map_file, map_uid="uid_1",
        centerline="tracks/no-lap/centerline.csv", fall_below_m=15.0,
        source=trail.EXPLORE_SOURCE,
    )  # fmt: skip


def _plain_track(map_file: Path) -> Any:
    from tmrl_speedrun import tracks

    return tracks.Track(
        id="driven", name="Driven", map_path=map_file, map_uid="uid_1",
        centerline="tracks/driven/centerline.csv", fall_below_m=6.0,
    )  # fmt: skip


def _record_run(
    root: Path, map_file: Path, *, sight: str | None = None, network: str | None = None,
    spec: league.LeagueSpec | None = None, config: str = FOREVER_CONFIG,
) -> None:  # fmt: skip
    root.mkdir(parents=True, exist_ok=True)
    write_run_config(root, config)
    record_run_backend(
        root / RUN_FILE, TickGymSettings(map_path=map_file, sight=sight, network=network)
    )
    if spec is not None:
        league.record_league_spec(root / RUN_FILE, spec)


# --------------------------------------------------------------------------------------
# A league session with fake cars and learner
# --------------------------------------------------------------------------------------


class Harness:
    """Cars that drive until told to stop, and a learner that writes its status once and
    then never again (frozen) unless ``learner_alive``. A learner with ``slow_save`` is
    still writing its replay (``saved_bytes`` grows) for that many waits after its stop
    file, then stops."""

    def __init__(
        self, tool: Any, runs: Path, *, learner_alive: bool = True, slow_save: int = 0
    ) -> None:
        self.tool = tool
        self.runs = runs
        self.learner_alive = learner_alive
        self.slow_save = slow_save
        self.saved_bytes = 0
        self.killed: list[str] = []
        harness = self

        class Process:
            def __init__(self, command: list[str], **_how: Any) -> None:
                self.command = [str(part) for part in command]
                self.returncode: int | None = None
                self.is_learner = any("shared_learner" in part for part in self.command)
                if self.is_learner:
                    folder = Path(self.command[self.command.index("--run") + 1])
                    (folder / "learner-status.json").write_text("{}", encoding="utf-8")
                    harness.learner_root = folder
                else:
                    self.root = runs / self.command[self.command.index("--run-name") + 1]

            def poll(self) -> int | None:
                if self.returncode is not None:
                    return self.returncode
                if self.is_learner:
                    stopped = (harness.learner_root / "learner-stop").exists()
                    if stopped and harness.learner_alive and harness.slow_save <= 0:
                        self.returncode = 0
                    return self.returncode
                if (self.root / STOP_FILE).exists():
                    self.returncode = 0
                return self.returncode

            def wait(self, timeout: float | None = None) -> int:
                if self.poll() is None:
                    if self.is_learner and harness.slow_save > 0:
                        harness.slow_save -= 1
                        harness.saved_bytes += 250_000_000  # its replay, still being written
                        raise subprocess.TimeoutExpired(self.command, timeout or 0)
                    if self.is_learner and not harness.learner_alive:
                        raise subprocess.TimeoutExpired(self.command, timeout or 0)
                    self.returncode = 0
                return int(self.returncode or 0)

            def kill(self) -> None:
                harness.killed.append("learner" if self.is_learner else self.root.name)
                self.returncode = -9

        self.Process = Process


def _gpu_league_args(tool: Any, tmp_path: Path, name: str, *extra: str) -> Any:
    return tool.build_parser().parse_args(
        [
            "train", "--run-name", name, "--league-members", "3", "--backend", "tickgym",
            "--map", str(_map(tmp_path)), "--fresh", "--shared-learner", "cuda", *extra,
        ]
    )  # fmt: skip


def test_a_frozen_learner_stops_the_league_and_is_ended_in_wsl(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_WSL, ThisPC

    runs = tmp_path / "runs"
    harness = Harness(tool, runs, learner_alive=False)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_WSL))
    monkeypatch.setattr(tool, "check_gpu_learner", lambda shared: None)
    # The learner as WSL would start it; the test only needs its folder.
    monkeypatch.setattr(
        tool, "shared_learner_command",
        lambda root, spec, track, source: ["wsl.exe", "shared_learner.py", "--run", str(root)],
    )  # fmt: skip
    monkeypatch.setattr(tool, "LearnerWatch", lambda path: league.LearnerWatch(path, frozen_s=0.2))
    ended: list[Path] = []
    monkeypatch.setattr(tool, "end_wsl_learner", ended.append)
    args = _gpu_league_args(tool, tmp_path, "frozen")
    # Not an error, nor done: stopped to be carried on (version 0.5.1), and recorded so.
    assert tool.command_train(args) == league.EXIT_INTERRUPTED == 75
    ended_as = league.read_session_end(tmp_path / "runs" / "frozen")
    assert ended_as is not None and ended_as["state"] == league.SESSION_INTERRUPTED
    assert ended_as["exit_code"] == 75 and "seems frozen" in ended_as["outcome"]
    text = (runs / "frozen" / "console.log").read_text(encoding="utf-8")
    assert "the shared learner has written nothing for 0 min, so it seems frozen" in text
    assert "Start the league again to go on from its last save" in text
    assert "The shared learner did not stop in time and was ended." in text
    # wsl.exe was ended, and so was the Linux process behind it.
    assert harness.killed == ["learner"] and ended == [runs / "frozen"]
    assert "This PC is kept awake while it trains (test)." in text


def test_a_learner_that_has_not_written_yet_or_keeps_writing_is_not_frozen(
    tmp_path: Path,
) -> None:
    status = tmp_path / "learner-status.json"
    status.write_text("old session", encoding="utf-8")  # left from an earlier session
    clock = [0.0]
    # Looked at only now and then here, not every half second as the controller does: the
    # gaps between looks are not sleeps of the PC (jump_s; that rule has its own test).
    watch = league.LearnerWatch(
        status, frozen_s=240.0, jump_s=float("inf"), clock=lambda: clock[0]
    )
    clock[0] = 3_600.0  # an hour loading its replay: no first write yet, so not frozen
    assert watch.quiet_minutes() is None
    status.write_text("first write of this session", encoding="utf-8")
    assert watch.quiet_minutes() is None
    clock[0] += 239.0
    assert watch.quiet_minutes() is None
    status.write_text("written again, longer", encoding="utf-8")  # a change resets
    assert watch.quiet_minutes() is None  # (the controller looks twice a second)
    clock[0] += 239.0
    assert watch.quiet_minutes() is None
    clock[0] += 1.0
    assert watch.quiet_minutes() == pytest.approx(4.0)
    # A PC that slept: the sleep is not the learner's silence.
    fresh = league.LearnerWatch(status, frozen_s=240.0, clock=lambda: clock[0])
    status.write_text("x", encoding="utf-8")
    assert fresh.quiet_minutes() is None
    clock[0] += 7_200.0
    fresh.skip_time(7_190.0)
    assert fresh.quiet_minutes() is None


def _look_for(watch: Any, clock: list[float], seconds: float) -> float | None:
    """Ask the learner watch every half second for ``seconds``, as the controller's passes
    do; what the last look says (every look before it must have said nothing)."""

    said = None
    for _pass in range(round(seconds / 0.5)):
        assert said is None
        clock[0] += 0.5
        said = watch.quiet_minutes()
    return said


def test_a_sleep_in_the_middle_of_a_pass_is_not_taken_for_a_frozen_learner(
    tmp_path: Path,
) -> None:
    # The controller's pass: JumpWatch at the top (then skip_time), the cars' logs read,
    # then the learner watch asked. Here the PC sleeps while the logs are read, so the top
    # of the same pass saw nothing and only the next pass's top sees the gap.
    status = tmp_path / "learner-status.json"
    clock = [0.0]
    watch = league.LearnerWatch(status, frozen_s=240.0, clock=lambda: clock[0])
    status.write_text("first write of this session", encoding="utf-8")
    assert watch.quiet_minutes() is None
    assert _look_for(watch, clock, 0.5) is None
    clock[0] += 3 * 3600.0  # asleep while the pass read the logs
    assert watch.quiet_minutes() is None  # the same pass: the watch saw its own gap
    clock[0] += 0.5
    watch.skip_time(3 * 3600.0 + 0.5)  # the next pass's top sees the same sleep
    assert watch.quiet_minutes() is None
    # Not left out twice: a learner that stays silent after the wake is still called
    # frozen 240 s after it, not three hours later.
    assert _look_for(watch, clock, 239.5) == pytest.approx(4.0)
    # The other way round: the controller noticed the sleep first, and the watch's own
    # look afterwards does not leave it out again.
    other = league.LearnerWatch(status, frozen_s=240.0, clock=lambda: clock[0])
    status.write_text("written again", encoding="utf-8")
    assert other.quiet_minutes() is None
    clock[0] += 5 * 3600.0
    other.skip_time(5 * 3600.0)
    assert _look_for(other, clock, 240.0) == pytest.approx(4.0)
    # Passes that come at their usual pace leave nothing out.
    steady = league.LearnerWatch(status, frozen_s=240.0, clock=lambda: clock[0])
    status.write_text("and again", encoding="utf-8")
    assert steady.quiet_minutes() is None
    assert _look_for(steady, clock, 240.0) == pytest.approx(4.0)


def test_champion_numbers_carry_on_after_a_set_aside(tmp_path: Path) -> None:
    board = league.FileChampionBoard(tmp_path)
    aside = tmp_path / league.SET_ASIDE_FOLDER / "2026-11-18-084249"
    aside.mkdir(parents=True)
    (aside / league.BOARD_RECORD_FILE).write_text(json.dumps({"sequence": 67}), "utf-8")
    assert board._last_sequence(None) == 67
    assert board._last_sequence({"sequence": 3}) == 67
    assert board._last_sequence({"sequence": 70}) == 70


def test_ending_the_learner_in_wsl_names_only_its_own_folder(
    tool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(tool.subprocess, "call", lambda command, **_how: calls.append(command))
    root = Path("C:/Users/Sam Rivers/Trackmania (AI)/runs/forever/lg.1")
    monkeypatch.setattr(tool, "wsl_path", lambda path: "/mnt/c/Users/Sam Rivers/T (AI)/lg.1")
    tool.end_wsl_learner(root)
    command = calls[0]
    assert command[:5] == ["wsl.exe", "-d", tool.WSL_DISTRO, "--exec", "pkill"]
    pattern = command[-1]
    assert pattern == r"shared_learner\.py --run /mnt/c/Users/Sam Rivers/T \(AI\)/lg\.1 "
    import re

    # The same pattern as Python reads it: the learner matches, a longer name does not.
    learner = "python -u /x/shared_learner.py --run /mnt/c/Users/Sam Rivers/T (AI)/lg.1 --config c"
    other = "python -u /x/shared_learner.py --run /mnt/c/Users/Sam Rivers/T (AI)/lg.10 --config c"
    assert re.search(pattern, learner) and not re.search(pattern, other)


def test_a_learner_still_saving_at_the_stop_is_waited_for_not_ended(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_WSL, ThisPC

    runs = tmp_path / "runs"
    # A healthy learner in WSL whose last save (its replay) outlasts the stop wait.
    harness = Harness(tool, runs, slow_save=4)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_WSL))
    monkeypatch.setattr(tool, "check_gpu_learner", lambda shared: None)
    monkeypatch.setattr(
        tool, "shared_learner_command",
        lambda root, spec, track, source: ["wsl.exe", "shared_learner.py", "--run", str(root)],
    )  # fmt: skip
    monkeypatch.setattr(tool, "wsl_replay_bytes", lambda root: harness.saved_bytes)
    ended: list[Path] = []
    monkeypatch.setattr(tool, "end_wsl_learner", ended.append)
    args = _gpu_league_args(tool, tmp_path, "saving", "--max-minutes", "0.0001")
    assert tool.command_train(args) == 0
    text = (runs / "saving" / "console.log").read_text(encoding="utf-8")
    assert "most likely still saving its replay" in text
    assert "The shared learner has finished saving and stopped." in text
    # Neither wsl.exe nor the learner inside WSL was ended: its replay is whole.
    assert harness.killed == [] and ended == []
    assert harness.slow_save == 0


class SlowLearner:
    """A learner process that has not stopped; each wait moves the test's clock on."""

    def __init__(self, clock: list[float], *, stops_at: float | None = None) -> None:
        self.clock = clock
        self.stops_at = stops_at
        self.waits = 0
        self.killed = False
        self.on_wait: list[Any] = []

    def wait(self, timeout: float | None = None) -> int:
        if self.stops_at is not None and self.clock[0] >= self.stops_at:
            return 0
        self.waits += 1
        self.clock[0] += float(timeout or 0.0)
        for action in self.on_wait:
            action()
        raise subprocess.TimeoutExpired(["learner"], timeout or 0)

    def kill(self) -> None:
        self.killed = True


def test_a_learner_is_judged_stuck_only_when_what_it_writes_stops_changing(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runs" / "lg é"
    root.mkdir(parents=True)
    (root / "learner-state.pt").write_bytes(b"state")
    lines: list[str] = []
    replay: list[int | None] = [None]
    monkeypatch.setattr(tool, "wsl_replay_bytes", lambda _root: replay[0])

    def run(learner: SlowLearner, *, in_wsl: bool) -> str:
        return str(
            tool.wait_for_learner_save(
                learner, root, in_wsl=in_wsl, log=lines.append, clock=lambda: learner.clock[0]
            )
        )

    # Nothing it writes changes: stuck once LEARNER_SAVE_QUIET_S has passed, not before.
    clock = [0.0]
    stuck = SlowLearner(clock)
    assert run(stuck, in_wsl=False) == "stuck"
    assert tool.LEARNER_SAVE_QUIET_S <= clock[0] < tool.LEARNER_SAVE_QUIET_S + 2 * 15.0
    assert "most likely still saving" in lines[0]
    # The league's own files (the controller writes them) say nothing about the learner.
    clock[0] = 0.0
    busy_controller = SlowLearner(clock)
    console = root / "console.log"
    busy_controller.on_wait.append(lambda: console.write_text(str(clock[0]), encoding="utf-8"))
    assert run(busy_controller, in_wsl=False) == "stuck"
    # Its saved state growing (written on this side) is a save going on; it then stops.
    clock[0] = 0.0
    writing = SlowLearner(clock, stops_at=600.0)
    state = root / "learner-state.pt.tmp"
    writing.on_wait.append(lambda: state.write_bytes(b"x" * int(clock[0])))
    assert run(writing, in_wsl=False) == "stopped" and clock[0] >= 600.0
    # In WSL its replay grows where only a look inside WSL sees it.
    clock[0] = 0.0
    in_wsl = SlowLearner(clock, stops_at=900.0)
    replay[0] = 0

    def grow() -> None:
        replay[0] = int(clock[0]) * 1_000_000

    in_wsl.on_wait.append(grow)
    assert run(in_wsl, in_wsl=True) == "stopped"
    # A replay that stays the same: stuck. One that could never be looked at: unseen.
    clock[0] = 0.0
    replay[0] = 4_800_000_000
    assert run(SlowLearner(clock), in_wsl=True) == "stuck"
    clock[0] = 0.0
    replay[0] = None
    assert run(SlowLearner(clock), in_wsl=True) == "unseen"
    # Writing for ever (a learner in a loop): ended after LEARNER_SAVE_MAX_S all the same.
    clock[0] = 0.0
    endless = SlowLearner(clock)
    endless.on_wait.append(lambda: state.write_bytes(b"y" * (int(clock[0]) % 7 + 1)))
    assert run(endless, in_wsl=False) == "too long"
    assert tool.LEARNER_SAVE_MAX_S <= clock[0] < tool.LEARNER_SAVE_MAX_S + 15.0


def test_only_a_stuck_learner_is_ended_and_in_wsl_only_when_it_could_be_seen(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "runs" / "lg"
    root.mkdir(parents=True)
    ended: list[Path] = []
    monkeypatch.setattr(tool, "end_wsl_learner", ended.append)
    outcome = ["stopped"]
    asked: list[bool] = []

    def wait_for_save(learner: Any, _root: Path, *, in_wsl: bool, log: Any) -> str:
        asked.append(in_wsl)
        return outcome[0]

    monkeypatch.setattr(tool, "wait_for_learner_save", wait_for_save)

    def stop(*, in_wsl: bool = True, frozen: bool = False) -> tuple[SlowLearner, list[str]]:
        learner, lines = SlowLearner([0.0]), []
        ended.clear()
        asked.clear()
        tool.stop_learner(learner, root, in_wsl=in_wsl, frozen=frozen, log=lines.append)
        return learner, lines

    # Stopped within the first wait: nothing more.
    learner, lines = SlowLearner([0.0], stops_at=0.0), []
    tool.stop_learner(learner, root, in_wsl=True, frozen=False, log=lines.append)
    assert not learner.killed and lines == [] and ended == []
    # Finished its save in the longer wait: not ended.
    learner, lines = stop()
    assert not learner.killed and ended == []
    assert lines == ["The shared learner has finished saving and stopped."]
    # Found frozen while the league ran: ended at once after the first wait, in WSL too.
    learner, lines = stop(frozen=True)
    assert learner.killed and ended == [root] and asked == []
    assert lines == ["The shared learner did not stop in time and was ended."]
    # Stuck at the stop, or writing for far too long: ended, in WSL too.
    for words in ("stuck", "too long"):
        outcome[0] = words
        learner, lines = stop()
        assert learner.killed and ended == [root] and asked == [True]
    assert "still writing 22 min after it was asked to stop" in lines[-1]
    # Its replay could not be looked at: wsl.exe is ended, the save inside WSL is left be.
    outcome[0] = "unseen"
    learner, lines = stop()
    assert learner.killed and ended == []
    assert "may still be finishing its save" in lines[-1] and "wsl --shutdown" in lines[-1]
    # A learner on this side is never looked for inside WSL.
    outcome[0] = "stuck"
    learner, lines = stop(in_wsl=False)
    assert learner.killed and ended == [] and asked == [False]


@pytest.mark.skipif(
    sys.platform != "win32", reason="a learner in WSL is only started from Windows (drive letters)"
)
def test_a_wsl_learners_replay_is_measured_inside_wsl_by_name(
    tool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.wsl_replay_cache import wsl_replay_name

    calls: list[list[str]] = []
    answer: list[Any] = [subprocess.CompletedProcess([], 0, b"4812345678\ttmrl-runs/x\n", b"")]

    def run(command: list[str], **_how: Any) -> Any:
        calls.append(command)
        if isinstance(answer[0], BaseException):
            raise answer[0]
        return answer[0]

    monkeypatch.setattr(tool.subprocess, "run", run)
    assert tool.wsl_replay_bytes(Path("C:/runs/forever/lg é 2")) == 4_812_345_678
    # Named after the league's whole folder as WSL sees it, as the learner names it.
    name = wsl_replay_name("/mnt/c/runs/forever/lg é 2")
    assert name.startswith("lg é 2-") and len(name) == len("lg é 2-") + 10
    assert calls[0] == [
        "wsl.exe", "-d", tool.WSL_DISTRO, "--cd", "~", "--exec",
        "du", "-sb", "--", f"tmrl-runs/shared-learner/{name}",
    ]  # fmt: skip
    for failed in (
        subprocess.CompletedProcess([], 1, b"", b"du: cannot access"),
        subprocess.CompletedProcess([], 0, b"", b""),
        subprocess.CompletedProcess([], 0, b"many\tbytes\n", b""),
        OSError("wsl.exe is not there"),
        subprocess.TimeoutExpired("wsl.exe", 30),
    ):
        answer[0] = failed
        assert tool.wsl_replay_bytes(Path("C:/runs/forever/lg")) is None


# --------------------------------------------------------------------------------------
# Item 2: free space
# --------------------------------------------------------------------------------------


def test_free_space_is_read_on_this_side_for_every_drive_a_league_saves_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_tool("train_forever_fix_space")  # the real free-space reading
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    free = {"a": 30.0, "b": 12.5}

    def usage(path: Path) -> Any:
        if path.name == "broken":
            raise OSError("not readable")
        return dataclasses.make_dataclass("Usage", ["free"])(free[path.name] * 2**30)

    monkeypatch.setattr(tool.shutil, "disk_usage", usage)
    for name in ("a", "b", "broken"):
        (tmp_path / name).mkdir()
    lowest = tool.lowest_free_space([tmp_path / "a", tmp_path / "b", tmp_path / "broken"])
    assert lowest == (tmp_path / "b", pytest.approx(12.5))
    # A folder not made yet is read on the nearest folder that is there.
    assert tool.lowest_free_space([tmp_path / "a" / "new" / "league"])[1] == pytest.approx(30.0)
    assert tool.lowest_free_space([tmp_path / "broken"]) is None
    # WSL's disk counts only for a learner in WSL, and is found on the Windows side.
    assert tool.wsl_disk_folder("no-such-linux-is-installed-here") is None
    monkeypatch.setattr(tool, "wsl_disk_folder", lambda distro: tmp_path / "b")
    assert tool.free_space_folders(False) == [tool.RUNS_ROOT]
    assert tool.free_space_folders(True) == [tool.RUNS_ROOT, tmp_path / "b"]


def test_a_league_with_too_little_room_is_not_started_or_is_warned(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 7.94))
    args = _gpu_league_args(tool, tmp_path, "full")
    with pytest.raises(SystemExit, match=r"was not started: only 7\.9 GB is free on the drive"):
        tool.command_train(args)
    assert not (runs / "full").exists()  # nothing was made
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 15.0))
    assert "Low on disk space: only 15.0 GB is free" in (tool.check_free_space_to_start(False))
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 25.0))
    assert tool.check_free_space_to_start(False) is None


def test_a_league_stops_cleanly_when_its_drive_fills(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, ThisPC

    runs = tmp_path / "runs"
    harness = Harness(tool, runs)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    monkeypatch.setattr(tool, "FREE_SPACE_EVERY_S", 0.0)
    readings = iter([25.0, 18.0, 18.0, 9.5])
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, next(readings, 9.5)))
    # Stopped to be carried on once there is room (version 0.5.1).
    assert tool.command_train(_gpu_league_args(tool, tmp_path, "filling")) == 75
    ended_as = league.read_session_end(runs / "filling")
    assert ended_as is not None and ended_as["state"] == league.SESSION_INTERRUPTED
    text = (runs / "filling" / "console.log").read_text(encoding="utf-8")
    assert text.count("Low on disk space: only 18.0 GB is free") == 1  # once an hour at most
    assert "only 9.5 GB is free on the drive that holds" in text
    assert "so the league stops while every car and the learner can still save" in text
    status = json.loads((runs / "filling" / STATUS_FILE).read_text(encoding="utf-8"))
    assert "9.5 GB" in status["session"]["stop_reason"]
    assert harness.killed == []  # every car and the learner stopped by themselves


def test_a_league_whose_cars_learn_needs_room_only_for_its_cars_replays(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert tool.free_space_floors(True, 10) == (20.0, 10.0)
    assert tool.free_space_floors(False, 10) == (10.0, 5.0)
    assert tool.free_space_floors(False, 3) == pytest.approx((5.8, 2.9))
    assert tool.free_space_floors(False, 40) == (20.0, 10.0)  # never more than a learner's
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 7.0))
    # 7 GB: too little for a league with a learner, enough (said) for 10 learning cars.
    with pytest.raises(SystemExit, match=r"at least 10 GB .*a learner's replay alone"):
        tool.check_free_space_to_start(False)
    warned = tool.check_free_space_to_start(False, shared_learner=False, cars=10) or ""
    assert "Low on disk space: only 7.0 GB" in warned and "falls below 5 GB" in warned
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 4.0))
    with pytest.raises(SystemExit, match=r"at least 5 GB .*each car saves a replay of 0\.2-0\.3"):
        tool.check_free_space_to_start(False, shared_learner=False, cars=10)

    # A league of 3 learning cars started (with a warning) with 5 GB free, stopped at 2.5.
    harness = Harness(tool, runs)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "FREE_SPACE_EVERY_S", 0.0)
    readings = iter([5.0, 4.0, 2.5])
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, next(readings, 2.5)))
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "cars", "--league-members", "3", "--backend", "tickgym",
            "--map", str(_map(tmp_path)), "--fresh",
        ]
    )  # fmt: skip
    assert tool.command_train(args) == league.EXIT_INTERRUPTED  # to be carried on
    text = (runs / "cars" / "console.log").read_text(encoding="utf-8")
    assert "only 5.0 GB is free" in text and "falls below 2.9 GB" in text
    assert "only 2.5 GB is free" in text and "stops while every car can still save" in text
    assert harness.killed == []


# --------------------------------------------------------------------------------------
# Item 3: keeping the PC awake
# --------------------------------------------------------------------------------------


def test_windows_is_asked_to_keep_the_system_awake_but_not_the_screen() -> None:
    calls: list[int] = []

    def set_state(flags: int) -> int:
        calls.append(flags)
        return 1

    real = _load_tool("train_forever_fix_awake").KeepAwake
    keeper = real(windows=True, set_state=set_state)
    assert "kept awake" in keeper.start()
    assert calls == [0x80000000 | 0x00000001]  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, no screen
    keeper.stop()
    keeper.stop()  # a second stop does nothing
    assert calls == [0x80000001, 0x80000000]
    refused = real(windows=True, set_state=lambda flags: 0)
    assert "set the PC's sleep to Never" in refused.start()
    refused.stop()


def test_linux_holds_an_inhibitor_until_training_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    import shutil

    real = _load_tool("train_forever_fix_inhibit").KeepAwake
    # A program that, like systemd-inhibit's, holds on until its pipe is closed.
    waiting = [sys.executable, "-c", "import sys; sys.stdin.read()"]
    keeper = real(windows=False, inhibit=waiting)
    assert "kept from sleeping" in keeper.start()
    process = keeper._process
    assert process is not None and process.poll() is None
    keeper.stop()
    assert process.poll() is not None and keeper._process is None
    # A system that refuses, or has no systemd-inhibit: training goes on, and says so.
    refused = real(windows=False, inhibit=[sys.executable, "-c", "raise SystemExit(1)"])
    refused.SETTLE_S = 60.0  # however slowly Python starts on a busy PC, it ends at once
    assert "refused" in refused.start()
    refused.stop()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert "systemd-inhibit was not found" in real(windows=False).start()


def test_the_pc_is_kept_awake_for_a_whole_league_run(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, ThisPC

    runs = tmp_path / "runs"
    harness = Harness(tool, runs)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    FakeAwake.started.clear()
    FakeAwake.stopped.clear()
    args = _gpu_league_args(tool, tmp_path, "awake", "--max-minutes", "0.0001")
    assert tool.command_train(args) == 0
    assert FakeAwake.started == ["start"] and FakeAwake.stopped == ["stop"]
    text = (runs / "awake" / "console.log").read_text(encoding="utf-8")
    assert "This PC is kept awake while it trains (test)." in text
    # Refused before it starts (IQN cannot learn from this recipe's rows): the PC is let
    # sleep again all the same.
    refused = _gpu_league_args(tool, tmp_path, "awake-iqn", "--learner-method", "iqn")
    with pytest.raises(SystemExit, match="cannot drive for IQN"):
        tool.command_train(refused)
    assert FakeAwake.stopped == ["stop", "stop"]


def test_a_league_tells_by_its_exit_code_and_its_record_how_it_ended(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, ThisPC

    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    # Stopped by its own time limit: completed, with the minutes it trained.
    monkeypatch.setattr(tool.subprocess, "Popen", Harness(tool, runs).Process)
    done = _gpu_league_args(tool, tmp_path, "done", "--max-minutes", "0.0001")
    assert tool.command_train(done) == league.EXIT_COMPLETED == 0
    ended_as = league.read_session_end(runs / "done")
    assert ended_as is not None and ended_as["state"] == league.SESSION_COMPLETED
    assert ended_as["outcome"].startswith("stopped (") and ended_as["minutes"] >= 0.0

    # Its learner ended by itself: nothing asked it to, so the league failed.
    harness = Harness(tool, runs)
    plain = harness.Process

    class Crashing(plain):  # type: ignore[misc, valid-type]
        def poll(self) -> int | None:
            if self.is_learner and self.returncode is None:
                self.returncode = 3
            return super().poll()

    monkeypatch.setattr(tool.subprocess, "Popen", Crashing)
    assert tool.command_train(_gpu_league_args(tool, tmp_path, "lost")) == 1
    ended_as = league.read_session_end(runs / "lost")
    assert ended_as is not None and ended_as["state"] == league.SESSION_FAILED
    assert ended_as["outcome"] == "error: the shared learner stopped (exit code 3)"
    status = json.loads((runs / "lost" / STATUS_FILE).read_text(encoding="utf-8"))
    assert status["note"].startswith("error")  # as the website's helper reads it

    # Refused for too little room to start: to be started again later, not a failure.
    monkeypatch.setattr(tool, "lowest_free_space", lambda folders: (runs, 1.0))
    code = tool.main(
        ["train", "--run-name", "full", "--league-members", "3", "--backend", "tickgym",
         "--map", str(_map(tmp_path)), "--fresh", "--shared-learner", "cuda"]
    )  # fmt: skip
    assert code == league.EXIT_INTERRUPTED and not (runs / "full").exists()
    assert league.session_state_of(2) == league.session_state_of(None) == league.SESSION_FAILED


# --------------------------------------------------------------------------------------
# Item 4: a PC that slept
# --------------------------------------------------------------------------------------


def test_a_jump_in_time_is_noticed_and_left_out_of_the_timers(tmp_path: Path) -> None:
    clock = [0.0]
    jumps = league.JumpWatch(jump_s=60.0, clock=lambda: clock[0])
    assert jumps() == 0.0
    clock[0] += 0.6
    assert jumps() == 0.0
    clock[0] += 8 * 3600.0
    assert jumps() == pytest.approx(8 * 3600.0)

    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    root = tmp_path / "lg"
    root.mkdir()
    lines: list[str] = []
    aggregator = league.LeagueAggregator(
        root, tmp_path, spec, eval_every_episodes=10, log=lines.append, clock=lambda: clock[0]
    )
    aggregator.start_session()
    limits = root / SESSION_LIMITS_FILE
    SessionLimits(max_minutes=120.0, polish_after_stall_minutes=60.0).write(limits)
    aggregator.best_time_ms = 16_000.0  # a champion, so the stall rule counts
    clock[0] += 30 * 60.0  # half an hour of training
    clock[0] += 8 * 3600.0  # a night asleep
    assert (aggregator.limit_reached(limits) or "").startswith("time limit")
    aggregator.skip_time(8 * 3600.0)
    assert aggregator.limit_reached(limits) is None
    assert aggregator.stalled_minutes() == pytest.approx(30.0)
    clock[0] += 31 * 60.0
    assert (aggregator.limit_reached(limits) or "").startswith(league.STALL_REASON)


def test_a_car_waking_from_sleep_waits_for_the_controller_before_stopping(
    tmp_path: Path,
) -> None:
    heartbeat = tmp_path / league.HEARTBEAT_FILE
    league.touch(heartbeat)
    stamp = heartbeat.stat().st_mtime
    reasons: list[str] = []
    clock = [stamp + 1.0]
    watch = league.ControllerWatch(
        lambda: False, reasons.append, heartbeat, stale_s=60.0, every=1,
        clock=lambda: clock[0],
    )  # fmt: skip
    assert watch() is False
    clock[0] += 6 * 3600.0  # the PC slept; the controller has not touched the file yet
    assert watch() is False and reasons == []
    clock[0] += 30.0
    assert watch() is False  # still inside the grace after waking
    league.touch(heartbeat)  # the controller is back
    clock[0] = heartbeat.stat().st_mtime + 5.0
    assert watch() is False
    # A controller that really went away during the sleep is still noticed.
    clock[0] += 6 * 3600.0
    assert watch() is False
    clock[0] += 61.0
    assert watch() is True
    assert reasons == ["the league controller is no longer running"]


def test_the_controller_leaves_a_sleep_out_of_the_session(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tmrl_speedrun.this_pc import LEARNER_HERE, ThisPC

    runs = tmp_path / "runs"
    harness = Harness(tool, runs)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    monkeypatch.setattr(tool, "THIS_PC", ThisPC(gpu_learner=LEARNER_HERE))
    skipped: list[float] = []
    original = league.LeagueAggregator.skip_time

    def skip_time(self: Any, seconds: float) -> None:
        skipped.append(seconds)
        original(self, seconds)
        # Then stop, as a person would after the night.
        (runs / "slept" / STOP_FILE).write_text("stop\n", encoding="utf-8")

    monkeypatch.setattr(league.LeagueAggregator, "skip_time", skip_time)
    gaps = iter([0.0, 0.0, 5 * 3600.0])
    monkeypatch.setattr(tool, "JumpWatch", lambda clock: lambda: next(gaps, 0.0))
    assert tool.command_train(_gpu_league_args(tool, tmp_path, "slept")) == 0
    text = (runs / "slept" / "console.log").read_text(encoding="utf-8")
    assert "held up for 300 min, most likely while the PC slept" in text
    assert skipped == [5 * 3600.0]


# --------------------------------------------------------------------------------------
# Item 9: continuing a GPU league in a run whose cars learn themselves
# --------------------------------------------------------------------------------------


def _sac(config: Any, seed: int) -> Any:
    from tmrl_speedrun.algorithms.sac import SACLearner

    cpu = dataclasses.replace(config, algorithm=dataclasses.replace(config.algorithm, device="cpu"))
    learner = SACLearner(
        OBS_DIM, cpu.algorithm, seed=seed, policy_guard=cpu.policy_guard,
        temperature_control=cpu.temperature_control,
    )  # fmt: skip
    learner.configure_reference_policy(learner.actor_state_cpu())
    return learner


def _gpu_league(tool: Any, tmp_path: Path, *, method: str = "qrsac") -> tuple[Any, Any]:
    """A GPU league 'gpu' whose car gpu-m01 holds the champion (with untrained critics),
    and whose learner saved trained ones. Returns (the car's learner, the learner's)."""

    torch = pytest.importorskip("torch")
    config = load_config(ROOT / FOREVER_CONFIG)
    runs = tmp_path / "runs"
    shared = (
        league.SharedLearnerSpec(method="iqn", iqn_config="configs/iqn/linesight.toml")
        if method == "iqn"
        else league.SharedLearnerSpec()
    )
    spec = league.LeagueSpec(
        members=league.default_members("gpu", 2, recipe=((FOREVER_CONFIG, 1.0),)),
        fresh=True, rollback=False, shared_learner=shared,
    )  # fmt: skip
    _record_run(runs / "gpu", _map(tmp_path), spec=spec)
    (runs / "gpu" / league.BOARD_RECORD_FILE).write_text(
        json.dumps({"member": "gpu-m01", "time_ms": 16_000.0}), encoding="utf-8"
    )
    car, trained = _sac(config, 11), _sac(config, 99)
    (runs / "gpu-m01").mkdir(parents=True)
    torch.save({"champion": {"learner": car.state_dict()}}, runs / "gpu-m01" / STATE_FILE)
    torch.save(
        {
            "actor": trained.actor.state_dict(), "critic": trained.critic.state_dict(),
            "target_critic": trained.target_critic.state_dict(), "log_alpha": -1.25,
            "observation_dim": OBS_DIM, "updates": 4321, "rows": 99_000,
        },
        runs / "gpu" / "learner-state.pt",
    )  # fmt: skip
    return car, trained


def test_a_run_from_a_gpu_league_takes_the_trained_critics_of_its_learner(
    tool: Any, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    import tmrl_speedrun.forever_training as forever

    car, trained = _gpu_league(tool, tmp_path)
    config = load_config(ROOT / FOREVER_CONFIG)
    lines: list[str] = []
    packaged, sha = tool.package_source_run("gpu", lines.append, {"mine": config})
    assert "-critics-" in packaged.name and sha == forever.sha256_file(packaged)
    assert "critics and temperature of the learner (learner-state.pt, 4,321 updates)" in lines[-1]
    payload = torch.load(packaged, weights_only=False)
    assert "replay" not in payload  # the league's replay stays with its learner
    learner = payload["learner"]
    for name, value in car.actor.state_dict().items():  # the champion's own driver
        torch.testing.assert_close(learner["actor"][name], value)
    for name, value in trained.critic.state_dict().items():  # the learner's critics
        torch.testing.assert_close(learner["critic"][name], value)
    assert float(learner["log_alpha"]) == pytest.approx(-1.25)
    # Packaged once; a new run seeded from it has those critics, and so does its champion.
    assert tool.package_source_run("gpu", lines.append, {"mine": config}) == (packaged, sha)
    assert "already packaged" in lines[-1]
    settings = forever.ForeverSettings(
        run_root=tmp_path / "runs" / "single", eval_every_episodes=2, eval_laps_per_side=2,
        critic_warmup_updates=3, save_every_episodes=1,
    )  # fmt: skip
    run = forever.ForeverTrainer.open(
        config, settings, source_path=packaged, expected_source_sha256=sha, log=lambda _: None
    )
    for name, value in trained.critic.state_dict().items():
        torch.testing.assert_close(run.learner.critic.state_dict()[name], value)
        torch.testing.assert_close(run.champion_state["critic"][name], value)


def test_a_cpu_league_from_a_gpu_league_starts_its_cars_with_the_learners_critics(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gpu_league(tool, tmp_path)
    runs = tmp_path / "runs"
    harness = Harness(tool, runs)
    monkeypatch.setattr(tool.subprocess, "Popen", harness.Process)
    started: list[list[str]] = []
    original = harness.Process.__init__

    def record(self: Any, command: list[str], **how: Any) -> None:
        started.append([str(part) for part in command])
        original(self, command, **how)

    monkeypatch.setattr(harness.Process, "__init__", record)
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    monkeypatch.setattr(tool, "LEAGUE_POLL_S", 0.0)
    args = tool.build_parser().parse_args(
        [
            "train", "--run-name", "cpu", "--league-members", "2", "--backend", "tickgym",
            "--map", str(_map(tmp_path)), "--source-run", "gpu",
            "--league-config", str(ROOT / FOREVER_CONFIG), "--max-minutes", "0.0001",
        ]
    )  # fmt: skip
    assert tool.command_train(args) == 0
    sources = {command[command.index("--source") + 1] for command in started}
    assert len(sources) == 1 and "-critics-" in Path(sources.pop()).name
    text = (runs / "cpu" / "console.log").read_text(encoding="utf-8")
    assert "the champion's driver comes with the critics and temperature of the learner" in text


def test_a_gpu_league_whose_critics_cannot_be_taken_is_refused_in_words(
    tool: Any, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    _gpu_league(tool, tmp_path)
    config = load_config(ROOT / FOREVER_CONFIG)
    runs = tmp_path / "runs"
    other_rules = dataclasses.replace(
        config, algorithm=dataclasses.replace(config.algorithm, gamma=0.9)
    )
    with pytest.raises(SystemExit, match=r"trained under other rules.*algorithm\.gamma"):
        tool.package_source_run("gpu", lambda _: None, {"mine": other_rules})
    # Critics of another build than the champion's driver.
    state = torch.load(runs / "gpu" / "learner-state.pt", weights_only=False)
    state["critic"] = {"w": torch.zeros(3)}
    torch.save(state, runs / "gpu" / "learner-state.pt")
    with pytest.raises(SystemExit, match="do not fit the driver of its champion"):
        tool.package_source_run("gpu", lambda _: None, {"mine": config})
    (runs / "gpu" / "learner-state.pt").unlink()
    with pytest.raises(SystemExit, match=r"no saved learner \(learner-state\.pt\)"):
        tool.package_source_run("gpu", lambda _: None, {"mine": config})
    # Nothing with untrained critics was packaged on the way.
    assert not (runs / "sources").exists() or not list((runs / "sources").iterdir())


def test_an_iqn_league_is_not_continued_by_cars_that_learn_by_qrsac(
    tool: Any, tmp_path: Path
) -> None:
    _gpu_league(tool, tmp_path, method="iqn")
    with pytest.raises(SystemExit, match="learns by IQN in one shared learner"):
        tool.package_source_run("gpu", lambda _: None, None)


def _cpu_league_args(tool: Any, tmp_path: Path, name: str, config: str) -> Any:
    return tool.build_parser().parse_args(
        [
            "train", "--run-name", name, "--league-members", "2", "--backend", "tickgym",
            "--map", str(_map(tmp_path)), "--source-run", "gpu",
            "--league-config", str(ROOT / config),
        ]
    )  # fmt: skip


def test_a_cpu_league_that_cannot_take_the_critics_is_refused_before_it_is_made(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    _gpu_league(tool, tmp_path)
    runs = tmp_path / "runs"
    monkeypatch.setattr(tool, "install_stop_handlers", lambda stop, finished: None)
    # Another recipe than the one the league's learner trained under, as the panel's
    # calm-only mix would be: refused in words, and the name is not taken.
    other = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"
    with pytest.raises(SystemExit, match="trained under other rules") as refused:
        tool.command_train(_cpu_league_args(tool, tmp_path, "cpu", other))
    assert f"--league-config {FOREVER_CONFIG}" in str(refused.value)
    assert not (runs / "cpu").exists()
    # The same recipe on another map's line: said as such.
    config = load_config(ROOT / FOREVER_CONFIG)
    elsewhere = dataclasses.replace(
        config,
        progress=dataclasses.replace(config.progress, centerline_path="tracks/x/centerline.csv"),
    )
    with pytest.raises(SystemExit, match="it trained on another map or line"):
        tool.check_source_critics("gpu", {"mine": elsewhere}, recipe_option="--league-config")
    # No saved learner yet: refused before anything is made too.
    state = runs / "gpu" / "learner-state.pt"
    saved = state.read_bytes()
    state.unlink()
    with pytest.raises(SystemExit, match=r"no saved learner \(learner-state\.pt\)"):
        tool.create_league(runs / "cpu", _cpu_league_args(tool, tmp_path, "cpu", FOREVER_CONFIG))
    assert not (runs / "cpu").exists()
    # Critics that do not fit the champion's driver: the same.
    broken = torch.load(io.BytesIO(saved), weights_only=False)
    broken["critic"] = {"w": torch.zeros(3)}
    torch.save(broken, state)
    with pytest.raises(SystemExit, match="do not fit the driver of its champion"):
        tool.create_league(runs / "cpu", _cpu_league_args(tool, tmp_path, "cpu", FOREVER_CONFIG))
    assert not (runs / "cpu").exists() and not (runs / "sources").exists()
    # With the league's own recipe and its learner saved, the same name is made, and only
    # checked: the critics are packaged when the league starts.
    state.write_bytes(saved)
    spec = tool.create_league(runs / "cpu", _cpu_league_args(tool, tmp_path, "cpu", FOREVER_CONFIG))
    assert spec.source_run == "gpu" and spec.shared_learner is None
    assert not (runs / "sources").exists()


def test_a_gpu_league_from_a_gpu_league_with_no_saved_learner_fits_the_critics_itself(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    _gpu_league(tool, tmp_path)
    runs = tmp_path / "runs"
    (runs / "gpu" / "learner-state.pt").unlink()
    packaged: list[Path] = []

    def package_champion(root: Path, out: Path) -> dict[str, Any]:
        packaged.append(root)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"champion")
        return {"sha256": "0" * 64}

    fake = types.ModuleType("package_forever_source")
    fake.package_champion = package_champion  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "package_forever_source", fake)
    # A QR-SAC league with a learner of its own is made, and starts from the car's champion
    # as before: its learner fits the critics first (tools/shared_learner.py).
    args = _gpu_league_args(tool, tmp_path, "next", "--league-config", str(ROOT / FOREVER_CONFIG))
    args.fresh, args.source_run = False, "gpu"
    assert tool.create_league(runs / "next", args).source_run == "gpu"
    config = load_config(ROOT / FOREVER_CONFIG)
    out, _sha = tool.package_source_run("gpu", lambda _: None, {"c": config}, cars_learn=False)
    assert packaged == [runs / "gpu-m01"] and "-critics-" not in out.name
    # Any other method continues the source's learner itself, so it is refused unmade.
    (tmp_path / "iqn").mkdir()
    _gpu_league(tool, tmp_path / "iqn", method="iqn")
    iqn_runs = tmp_path / "iqn" / "runs"
    monkeypatch.setattr(tool, "RUNS_ROOT", iqn_runs)
    (iqn_runs / "gpu" / "learner-state.pt").unlink()
    iqn = _gpu_league_args(
        tool, tmp_path, "iqn-next", "--learner-method", "iqn", "--league-config", str(IQN_CARS)
    )
    iqn.fresh, iqn.source_run = False, "gpu"
    with pytest.raises(SystemExit, match=r"no saved learner .* for this IQN league"):
        tool.create_league(iqn_runs / "iqn-next", iqn)
    assert not (iqn_runs / "iqn-next").exists()


def test_the_critics_come_from_the_save_before_when_the_newest_is_cut_off(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    _car, trained = _gpu_league(tool, tmp_path)
    runs = tmp_path / "runs"
    newest, before = runs / "gpu" / "learner-state.pt", runs / "gpu" / "learner-state.bak.pt"
    good = newest.read_bytes()
    before.write_bytes(good)
    newest.write_bytes(b"cut off by a power cut")
    config = load_config(ROOT / FOREVER_CONFIG)
    lines: list[str] = []
    out, _sha = tool.package_source_run("gpu", lines.append, {"mine": config})
    payload = torch.load(out, weights_only=False)
    assert payload["packaged_from"]["critics_from"] == "learner-state.bak.pt"
    for name, value in trained.critic.state_dict().items():
        torch.testing.assert_close(payload["learner"]["critic"][name], value)
    assert any("taken from the save before it (learner-state.bak.pt)" in line for line in lines)
    # Only read: the source league's files are as they were.
    assert newest.read_bytes() == b"cut off by a power cut" and before.is_file()
    # Neither will load: refused in words, not with the loader's error.
    before.write_bytes(b"also cut off")
    with pytest.raises(SystemExit, match="saved learner of league 'gpu' could not be read"):
        tool.package_source_run("gpu", lines.append, {"mine": config})
    # A car whose save holds no champion (not a crash of the trainer), or a file another
    # program holds (Windows).
    before.unlink()
    newest.write_bytes(good)
    car_file = runs / "gpu-m01" / STATE_FILE
    car = car_file.read_bytes()
    torch.save({"champion": None}, car_file)
    with pytest.raises(SystemExit, match="holds no champion driver"):
        tool.package_source_run("gpu", lines.append, {"mine": config})
    car_file.write_bytes(car)

    def busy(_action: Any) -> Any:
        raise PermissionError("the file is in use by another program")

    monkeypatch.setattr(tool, "retry_while_busy", busy)
    with pytest.raises(SystemExit, match=r"could not be read.*try again in a minute"):
        tool.package_source_run("gpu", lines.append, {"mine": config})


# --------------------------------------------------------------------------------------
# Item 13: a league of learning cars on a no-lap map
# --------------------------------------------------------------------------------------


def test_every_learning_car_on_a_no_lap_map_gets_the_no_lap_recipe(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    map_file = _map(tmp_path)
    no_lap, plain = _no_lap_track(tool, map_file), _plain_track(map_file)
    parser = tool.build_parser()

    def members(track: Any, *extra: str) -> list[tuple[str, float]]:
        args = parser.parse_args(["train", "--run-name", "lg", "--league-members", "4", *extra])
        return [(m.config, m.alpha_multiplier) for m in tool.cpu_league_members("lg", args, track)]

    no_lap_cars = [(tool.NO_LAP_LEAGUE_CONFIG, 1.0)] * 4
    assert members(no_lap, "--fresh") == no_lap_cars
    # Whatever mix was asked for (the panel always names one), as a GPU league there.
    assert members(no_lap, "--fresh", "--league-recipe", "calm") == no_lap_cars
    # A map with a driven lap keeps the mix, and a named recipe is kept on any map.
    assert members(plain, "--fresh") == list(league.DEFAULT_RECIPE[:4])
    assert members(None, "--league-recipe", "big") == list(league.BIG_RECIPE[:4])
    mine = ["--league-config", str(ROOT / league.STEADY_CONFIG)]
    assert {config for config, _ in members(no_lap, "--fresh", *mine)} == {league.STEADY_CONFIG}
    # A league that continues a driver: the no-lap recipe only where that driver was
    # trained under it. One trained under other rules keeps the mix asked for, as before
    # (its critics and replay belong to those rules), and so does one from --source (the
    # 64x64 driver, whose cars the default mix is).
    runs = tmp_path / "runs"
    _record_run(runs / "short", map_file, config=tool.NO_LAP_LEAGUE_CONFIG)
    _record_run(runs / "calm2", map_file, config=league.SHARED_LEARNER_CONFIG)
    calm = ["--league-recipe", "calm"]
    assert members(no_lap, "--source-run", "short", *calm) == no_lap_cars
    assert members(no_lap, "--source-run", "calm2", *calm) == list(league.CALM_RECIPE[:4])
    assert members(no_lap, "--source-run", "not-there", *calm) == list(league.CALM_RECIPE[:4])
    assert members(no_lap) == list(league.DEFAULT_RECIPE[:4])

    # The league as recorded: every car on the no-lap recipe, seeing with lidar.
    monkeypatch.setattr(tool, "resolve_track", lambda root, args: no_lap)
    args = parser.parse_args(
        [
            "train", "--run-name", "nolap", "--league-members", "3", "--backend", "tickgym",
            "--map", str(map_file), "--fresh", "--no-rollback", "--league-recipe", "calm",
        ]
    )  # fmt: skip
    spec = tool.create_league(tmp_path / "runs" / "nolap", args)
    assert spec.shared_learner is None
    assert {member.config for member in spec.members} == {tool.NO_LAP_LEAGUE_CONFIG}
    backend = tool.read_run_backend(tmp_path / "runs" / "nolap" / RUN_FILE)
    assert backend is not None and backend.sight == tool.NO_LAP_SIGHT


# --------------------------------------------------------------------------------------
# Item 19: sight and network against the source, before anything is made
# --------------------------------------------------------------------------------------


def test_a_sight_or_network_that_differs_from_the_source_is_named(
    tool: Any, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    map_file = _map(tmp_path)
    no_lap, plain = _no_lap_track(tool, map_file), _plain_track(map_file)
    _record_run(runs / "lidar", map_file, sight="rays-v1")
    _record_run(runs / "plain", map_file)
    _record_run(runs / "simba", map_file, network="simba-v1")
    without = TickGymSettings(map_path=map_file)
    with_lidar = TickGymSettings(map_path=map_file, sight="rays-v1")
    said = tool.source_run_mismatch("lidar", without, plain) or ""
    assert "the champion of 'lidar' sees with lidar" in said and "--gym-sight rays-v1" in said
    said = tool.source_run_mismatch("plain", with_lidar, no_lap) or ""
    assert "has no lidar" in said and "on by itself on a map added with no lap" in said
    assert "--gym-no-sight" in said
    said = tool.source_run_mismatch("simba", without, plain) or ""
    assert "built as simba-v1" in said and "add --gym-network simba-v1" in said
    assert tool.source_run_mismatch("lidar", with_lidar, no_lap) is None
    assert tool.source_run_mismatch("plain", without, plain) is None
    assert tool.source_run_mismatch("plain", None, None) is None  # the live game: no rays
    assert tool.source_run_mismatch("not-there", with_lidar, no_lap) is None  # said elsewhere


def test_a_new_league_or_run_that_cannot_continue_its_source_is_refused_unmade(
    tool: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    map_file = _map(tmp_path)
    # A no-lap league (with lidar) continued on a map with a driven lap: the cars' Auto
    # sight is none there.
    _record_run(
        runs / "explored", map_file, sight="rays-v1",
        spec=league.LeagueSpec(members=league.default_members("explored", 2), fresh=True),
    )  # fmt: skip
    monkeypatch.setattr(tool, "resolve_track", lambda root, args: _plain_track(map_file))
    parser = tool.build_parser()
    gpu = [
        "train", "--run-name", "next", "--league-members", "3", "--backend", "tickgym",
        "--map", str(map_file), "--shared-learner", "cuda", "--source-run", "explored",
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="sees with lidar"):
        tool.create_league(runs / "next", parser.parse_args(gpu))
    assert not (runs / "next").exists()
    # The same for IQN, continuing another IQN league.
    iqn_spec = league.LeagueSpec(
        members=league.default_members("iqn", 2, recipe=(("configs/iqn/cars-short.toml", 1.0),)),
        fresh=True, rollback=False,
        shared_learner=league.SharedLearnerSpec(
            method="iqn", iqn_config="configs/iqn/linesight.toml", batch_size=512
        ),
    )  # fmt: skip
    _record_run(runs / "iqn", map_file, sight="rays-v1", spec=iqn_spec)
    iqn = [
        "train", "--run-name", "iqn-next", "--league-members", "3", "--backend", "tickgym",
        "--map", str(map_file), "--shared-learner", "cuda", "--source-run", "iqn",
        "--learner-method", "iqn", "--league-config", str(IQN_CARS),
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="sees with lidar"):
        tool.create_league(runs / "iqn-next", parser.parse_args(iqn))
    assert not (runs / "iqn-next").exists()
    # Asked to match, it is made (from the IQN league's saved learner, whose network was made
    # with the same IQN settings, frozen with it as every IQN league's are).
    from tmrl_speedrun.algorithms.iqn import IQNSettings, write_settings_file

    (runs / "iqn" / "learner-state.pt").write_bytes(b"learner")
    write_settings_file(
        runs / "iqn" / "iqn-settings.json",
        IQNSettings.from_toml(ROOT / "configs" / "iqn" / "linesight.toml"),
    )
    matching = parser.parse_args([*iqn, "--gym-sight", "rays-v1"])
    assert tool.create_league(runs / "iqn-next", matching).source_run == "iqn"
    # A single headless run: refused before its log, lock or record.
    single = parser.parse_args(
        [
            "train", "--run-name", "solo", "--backend", "tickgym", "--map", str(map_file),
            "--source-run", "explored",
        ]
    )  # fmt: skip
    with pytest.raises(SystemExit, match="sees with lidar"):
        tool.command_train(single)
    assert not (runs / "solo" / RUN_FILE).exists()
    assert not (runs / "solo" / "console.log").exists()


# --------------------------------------------------------------------------------------
# Item 26: a league's start reads the end of the logs
# --------------------------------------------------------------------------------------


def _lap(number: int, finish_ms: int | None) -> dict[str, Any]:
    return {
        "event": "training_episode", "episode": number, "finish_time_ms": finish_ms,
        "reason": "finish" if finish_ms else "stuck", "steps": 1_000, "duration_s": 5.0,
        "metrics": {"q_mean": 100.0, "critic_loss": 0.02}, "padding": "x" * 300,
    }  # fmt: skip


def _append(path: Path, *events: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _aggregator(tmp_path: Path, lines: list[str] | None = None) -> Any:
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    root = tmp_path / "lg"
    root.mkdir(exist_ok=True)
    clock = [0.0]
    return league.LeagueAggregator(
        root, tmp_path, spec, eval_every_episodes=10,
        log=(lines if lines is not None else []).append, clock=lambda: clock[0],
    )  # fmt: skip


def test_the_league_totals_come_from_the_summary_and_the_lines_after_it(
    tmp_path: Path,
) -> None:
    first = tmp_path / "lg-m01"
    aggregator = _aggregator(tmp_path)
    aggregator.start_session()
    _append(first / EVENTS_FILE, _lap(1, 54_000), _lap(2, None), _lap(3, 53_100))
    aggregator.poll(active={"lg-m01"})
    aggregator.end_session("stopped (test)")
    status = json.loads((tmp_path / "lg" / STATUS_FILE).read_text(encoding="utf-8"))
    summary = status[league.LOG_SUMMARY_KEY]
    events = tmp_path / "lg" / EVENTS_FILE
    assert summary["offset"] == events.stat().st_size
    assert (summary["laps"], summary["finishes"], summary["best_finish_ms"]) == (3, 2, 53_100)

    # The lines the summary covers are not read again: blanked out (same length), they
    # would count as nothing, yet the totals stand.
    data = events.read_bytes()
    events.write_bytes(b"".join(b" " * len(line) + b"\n" for line in data.split(b"\n")[:-1]))
    # A lap merged after the last status (a controller ended hard) is in the log only.
    _append(events, {"event": "training_episode", "episode": 4, "finish_time_ms": 52_900})
    again = _aggregator(tmp_path)
    assert (again.total_laps, again.total_finishes) == (4, 3)
    assert again.best_training_finish_ms == 52_900
    assert list(again.recent_finishes) == [54_000, 53_100, 52_900]

    # A summary that does not fit the log (cut, or not at a line's end) is not trusted: the
    # whole log is read, as for a league from before the summary.
    events.write_bytes(data)
    status[league.LOG_SUMMARY_KEY]["offset"] = summary["offset"] - 3
    (tmp_path / "lg" / STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    whole = _aggregator(tmp_path)
    assert (whole.total_laps, whole.total_finishes) == (3, 2)
    del status[league.LOG_SUMMARY_KEY]
    (tmp_path / "lg" / STATUS_FILE).write_text(json.dumps(status), encoding="utf-8")
    assert _aggregator(tmp_path).total_laps == 3


def test_a_cars_long_log_is_read_from_near_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "lg-m01"
    _append(first / EVENTS_FILE, *(_lap(number, 50_000 + number) for number in range(1, 201)))
    size = (first / EVENTS_FILE).stat().st_size
    monkeypatch.setattr(league, "MEMBER_TAIL_BYTES", 4_000)
    ingested: list[int] = []
    original = RunMonitor._ingest

    def ingest(self: RunMonitor, line: bytes) -> bool:
        if self.run_root == first:
            ingested.append(len(line))
        return bool(original(self, line))

    monkeypatch.setattr(RunMonitor, "_ingest", ingest)
    aggregator = _aggregator(tmp_path)
    view = aggregator.views[0]
    assert sum(ingested) < 4_000 < size  # only the end, whole lines only
    assert 0 < len(view.monitor.laps) < 20 and view.monitor.laps[-1].episode == 200
    assert view.laps_seen == len(view.monitor.laps)
    # The car's own count is shown, not the laps the league happens to hold.
    (first / STATUS_FILE).write_text(
        json.dumps({"counters": {"training_episodes": 200}}), encoding="utf-8"
    )
    view.monitor.poll()
    assert aggregator.member_rows(set())[0]["laps"] == 200
    # New laps are merged once; old ones never.
    aggregator.start_session()
    _append(first / EVENTS_FILE, _lap(201, 49_000), _lap(202, None))
    aggregator.poll(active={"lg-m01"})
    assert aggregator.session_laps == 2 and aggregator.best_training_finish_ms == 49_000


def test_the_league_keeps_only_each_cars_newest_laps_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(league, "MEMBER_KEEP_LAPS", 3)
    first = tmp_path / "lg-m01"
    aggregator = _aggregator(tmp_path)
    aggregator.start_session()
    _append(first / EVENTS_FILE, *(_lap(number, None) for number in range(1, 11)))
    aggregator.poll(active={"lg-m01"})
    view = aggregator.views[0]
    assert aggregator.session_laps == 10
    assert [lap.episode for lap in view.monitor.laps] == [8, 9, 10] and view.laps_seen == 3
    _append(first / EVENTS_FILE, _lap(11, None), _lap(12, 51_000))
    aggregator.poll(active={"lg-m01"})
    assert aggregator.session_laps == 12 and aggregator.total_finishes == 1
    assert [lap.episode for lap in view.monitor.laps] == [10, 11, 12]
