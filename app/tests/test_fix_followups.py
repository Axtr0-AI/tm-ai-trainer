"""Follow-ups to the fixes of the 2026-11-27 code check, in files no fixer owned.

* The shared learner's heartbeat watch does not end the league when the PC wakes from
  sleep before the controller touches its heartbeat, and still notices a controller that is
  gone (report item 4).
* The website helper (PANEL_LINK) tells this folder's sessions from another copy's: it never
  shows one as this PC's own, never writes this folder's stop file for one, and does not
  start while one runs; it starts a GPU league with the Advanced tab's choices, as the panel
  does (items 18 and 17). The panel's picture tool looks for no running trainers.
* The league's champion files are flushed to the disk with the save before kept, and their
  readers fall back to it when the newest will not load; a set-aside takes the backups too
  (item 28).
* The block step gives a league a trial's learner without leaving the league's own save
  before it as a backup, and a new league takes another league's learner from its backup
  when the newest will not load (the learner fixer's notes).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import tmrl_speedrun.forever_league as league  # noqa: E402
from tmrl_speedrun import shared_learner  # noqa: E402
from tmrl_speedrun.forever_training import (  # noqa: E402
    CHAMPION_ACTOR_FILE,
    RUN_FILE,
    STOP_FILE,
    write_run_config,
)
from tmrl_speedrun.kill_blocks import KillBlock  # noqa: E402
from tmrl_speedrun.safe_load import load_state  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BIG = "configs/tmrl-train-qrsac-forever-tickgym-big-calm2.toml"


def _load(name: str, file: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------------------
# Item 4: the learner's heartbeat watch after a sleep
# --------------------------------------------------------------------------------------


learner_tool = _load("shared_learner_tool_followups", ROOT / "tools" / "shared_learner.py")


class Controller:
    """A league folder with the controller's heartbeat, and a clock the watch counts with
    (the learner's own: on Windows it counts the time the PC sleeps)."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.heartbeat = folder / learner_tool.HEARTBEAT_FILE
        self.now = 1000.0
        self.touches = 0
        self.touch()
        self.watch = learner_tool.StopWatch(folder, timeout_s=90.0, clock=lambda: self.now)

    def touch(self) -> None:
        """The controller's pass: a new stamp (only a change of it counts)."""

        self.touches += 1
        self.heartbeat.write_text("", encoding="utf-8")
        os.utime(self.heartbeat, (self.touches, self.touches))

    def wait(self, seconds: float, *, beating: bool) -> bool:
        """``seconds`` of the learner looking once a second; whether it stopped."""

        for _ in range(int(seconds)):
            self.now += 1.0
            if beating:
                self.touch()
            if self.watch():
                return True
        return False


def test_a_learner_that_wakes_first_waits_for_the_controller(tmp_path: Path) -> None:
    league_folder = tmp_path / "Sam Rivers" / "lg"  # paths may hold spaces
    league_folder.mkdir(parents=True)
    side = Controller(league_folder)
    assert not side.wait(30, beating=True)
    # A night asleep: the learner's clock jumped 8 hours; the heartbeat is as old as that.
    side.now += 8 * 3600
    assert not side.watch() and side.watch.reason == ""
    # The controller's next pass comes a moment later, and all is as before.
    assert not side.wait(5, beating=False)
    assert not side.wait(300, beating=True)
    # Asleep again: the controller touched the heartbeat since the last wake, so this wake
    # has its own grace.
    side.now += 3600
    assert not side.wait(60, beating=False)
    assert not side.wait(300, beating=True)


def test_a_controller_that_is_gone_is_still_noticed(tmp_path: Path) -> None:
    # Without a jump, as before: 90 s without a change of the heartbeat.
    side = Controller(tmp_path)
    assert not side.wait(90, beating=False)
    assert side.wait(2, beating=False) and side.watch.reason == "the league controller is gone"
    assert side.watch()  # and it stays stopped

    # Woken, but the controller never touches the heartbeat again: 90 s after the wake.
    side = Controller(tmp_path)
    assert not side.wait(10, beating=True)
    side.now += 8 * 3600
    assert not side.watch()
    assert not side.wait(89, beating=False)
    assert side.wait(2, beating=False)

    # A learner that only ever looks rarely: one grace for the first late look, none for
    # the next, as the heartbeat did not change in between.
    side = Controller(tmp_path)
    assert not side.wait(10, beating=True)
    side.now += 600
    assert not side.watch()
    side.now += 600
    assert side.watch() and side.watch.reason == "the league controller is gone"


def test_the_stop_file_still_stops_the_learner_at_once(tmp_path: Path) -> None:
    side = Controller(tmp_path)
    assert not side.wait(3, beating=True)
    (tmp_path / "learner-stop").write_text("", encoding="utf-8")
    assert not side.watch()  # looked less than a second ago
    side.now += 1.0
    assert side.watch() and side.watch.reason == "stop requested"


# --------------------------------------------------------------------------------------
# Items 18 and 17: the website helper and another copy's sessions
# --------------------------------------------------------------------------------------


_PANEL: list[Any] = []  # the panel's module and the helper's, loaded once


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The website helper with this folder's panel, on runs in ``tmp_path``; what it would
    start is kept in ``site.started``, the sessions it sees in ``site.sessions``."""

    pytest.importorskip("tkinter")
    if not _PANEL:
        _PANEL.append(
            _load("forever_control_panel_followups", ROOT / "tools" / "forever_control_panel.py")
        )
        _PANEL.append(_load("panel_link_followups", ROOT / "tools" / "panel_link.py"))
    panel, link = _PANEL
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(panel, "RUNS_ROOT", runs)
    monkeypatch.setattr(panel, "SETTINGS_FILE", runs / "control-panel.json")
    monkeypatch.setattr(panel, "AUTO_POLISH_ROOT", tmp_path / "auto-polish")
    sessions: list[Any] = []
    monkeypatch.setattr(panel, "find_trainer_processes", lambda: list(sessions))

    def every_copy() -> list[Any]:
        raise AssertionError("the helper must tell its own sessions from other copies'")

    monkeypatch.setattr(panel, "find_driver_processes", every_copy)
    source = link.PanelSource(panel, say=lambda *_words: None)
    started: list[tuple[str, str, list[str]]] = []

    def spawn(kind: str, run: str, arguments: list[str]) -> tuple[bool, str]:
        started.append((kind, run, arguments))
        return True, f"Started {kind} of '{run}'."

    source._spawn = spawn
    return types.SimpleNamespace(
        panel=panel, link=link, source=source, runs=runs, sessions=sessions, started=started
    )


def _settings(site: Any, **values: Any) -> None:
    site.panel.SETTINGS_FILE.write_text(json.dumps({"settings": values}), encoding="utf-8")


def _session(site: Any, pid: int, kind: str, run: str, *, own: bool) -> Any:
    script = site.panel.TRAINER_SCRIPT if own else Path("D:/Other copy/tools/train_forever.py")
    return site.panel.TrainerProcess(pid, kind, run, script, own)


def test_another_copys_session_is_never_shown_or_stopped_as_this_pcs_own(site: Any) -> None:
    write_run_config(site.runs / "mine", BIG)
    _settings(site, run_name="mine")
    site.sessions.append(_session(site, 7, "train", "mine", own=False))  # same name, too
    source = site.source
    assert source.running() == (False, None, None)
    facts, seen = source.facts()
    assert facts.state == ("Busy", "another copy is training", "warning")
    assert seen["training"] is False
    # Stop does not write this folder's stop file: it would not reach the other copy.
    ok, text = source.stop()
    assert not ok and text.startswith("Not stopped: another copy of the trainer on this PC")
    assert "'mine'" in text and "Other copy" not in text  # no folder of this PC is named
    assert not (site.runs / "mine" / STOP_FILE).exists()
    # Start and Play wait for it, as the panel's do.
    ok, text = source.start_training()
    assert not ok and text.startswith("Not started: another copy") and text.endswith("start here.")
    assert not source.play_champion()[0] and site.started == []
    # This folder's own session (another run) is the one shown and stopped.
    site.sessions.append(_session(site, 8, "train", "other", own=True))
    write_run_config(site.runs / "other", BIG)
    assert source.running() == (True, "train", "other")
    assert source.facts()[0].state[0] == "Busy"  # 'other' is training, not the run on screen
    ok, text = source.stop()
    assert ok and (site.runs / "other" / STOP_FILE).is_file()
    assert not (site.runs / "mine" / STOP_FILE).exists()
    # With no session at all, the helper is free again.
    site.sessions.clear()
    assert source.running() == (False, None, None)
    assert source.facts()[0].state == ("Stopped", "ready", "idle")
    assert source.stop() == (False, "Nothing is running.")


def test_a_gpu_league_started_from_the_website_gets_the_advanced_choices(site: Any) -> None:
    """The panel's Start passes the block step and the record board to a GPU league
    (one_learner_arguments); the website's Start does the same."""

    root = site.runs / "gpu"
    write_run_config(root, BIG)
    league.record_league_spec(
        root / RUN_FILE,
        league.LeagueSpec(
            members=league.default_members("gpu", 2), shared_learner=league.SharedLearnerSpec()
        ),
    )
    _settings(site, run_name="gpu", record_board=True)
    assert site.source.start_training()[0]
    kind, run, arguments = site.started[-1]
    assert (kind, run) == ("train", "gpu") and arguments.count("--record-board") == 1
    expected = site.panel.one_learner_arguments(site.source.settings(), "gpu")
    assert expected == ["--record-board"] and arguments[-1:] == expected
    # The test rule is the panel's (champion_test_rule): runs exist here and the settings
    # hold none, so the rule they were made with.
    laps, margin = site.panel.champion_test_rule(site.source.settings(), "gpu")
    assert (laps, margin) == (3, 100) and arguments.count("--laps-per-side") == 1
    assert arguments[arguments.index("--laps-per-side") + 1] == str(laps)
    assert arguments[arguments.index("--promote-margin-ms") + 1] == str(margin)
    # Without the choice, nothing is added.
    _settings(site, run_name="gpu")
    assert site.source.start_training()[0] and "--record-board" not in site.started[-1][2]


def test_the_panels_pictures_look_for_no_running_trainers() -> None:
    text = (ROOT / "tools" / "panel_picture.py").read_text(encoding="utf-8")
    assert "panel.find_trainer_processes = lambda: []" in text
    panel_text = (ROOT / "tools" / "forever_control_panel.py").read_text(encoding="utf-8")
    assert "self._take_processes(find_trainer_processes())" in panel_text


# --------------------------------------------------------------------------------------
# Item 28: the league's champion files
# --------------------------------------------------------------------------------------


def _publish(board: Any, member: str, time_ms: float, marker: float) -> bool:
    published: bool = board.publish(
        member=member,
        time_ms=time_ms,
        learner={"actor": {"w": torch.tensor([marker])}},
        actor_payload={"marker": marker},
    )
    return published


def test_champion_files_are_flushed_and_keep_the_one_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flushed: list[int] = []
    real_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        flushed.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(league.os, "fsync", fsync)
    root = tmp_path / "Sam Rivers" / "lg"
    board = league.FileChampionBoard(root)
    assert _publish(board, "a", 53_000.0, 1.0)
    # league-best.pt and champion-actor.pt, and league-best.json as before (atomic_json).
    assert len(flushed) == 3
    assert not (root / "league-best.bak.pt").exists()  # nothing before the first
    assert _publish(board, "b", 52_900.0, 2.0)
    assert len(flushed) == 6
    older = load_state(root / "league-best.bak.pt")
    assert older["record"]["member"] == "a" and float(older["learner"]["actor"]["w"][0]) == 1.0
    assert load_state(root / "champion-actor.bak.pt") == {"marker": 1.0}
    assert load_state(root / CHAMPION_ACTOR_FILE) == {"marker": 2.0}
    assert not list(root.glob("*.tmp"))
    # The record board's file keeps its own.
    record_board = league.FileRecordBoard(root)
    for time_ms, marker in ((16_800.0, 1.0), (16_700.0, 2.0)):
        assert record_board.offer(
            member="a", time_ms=time_ms, actor_payload={"actor": {"w": torch.tensor([marker])}},
            protocol="p",
        )  # fmt: skip
    assert load_state(root / "record-actor.bak.pt")["record"]["time_ms"] == 16_800.0
    assert not list(root.glob("*.tmp"))


def test_a_cut_off_champion_file_is_read_from_the_one_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    board = league.FileChampionBoard(tmp_path)
    assert _publish(board, "a", 53_000.0, 1.0)
    assert _publish(board, "b", 52_900.0, 2.0)
    newest = tmp_path / league.BOARD_STATE_FILE
    newest.write_bytes(b"cut off by a power cut")
    capsys.readouterr()
    # The older champion, with the record that belongs to its weights (not the board's).
    state, record = board.load()
    assert float(state["actor"]["w"][0]) == 1.0 and record["member"] == "a"
    assert record["time_ms"] == 53_000.0 and (board.recorded() or {})["time_ms"] == 52_900.0
    said = capsys.readouterr().out  # a car's console
    assert "league-best.pt cannot be used" in said and "read league-best.bak.pt" in said
    assert newest.read_bytes() == b"cut off by a power cut"  # nothing is moved by a reader
    lines: list[str] = []
    used, payload = league.read_champion_file(newest, lines.append)
    assert used.name == "league-best.bak.pt" and payload["record"]["member"] == "a"
    # Missing, or holding something else: the one before too.
    newest.unlink()
    assert league.read_champion_file(newest, lines.append)[0].name == "league-best.bak.pt"
    torch.save([1, 2], newest)
    assert league.read_champion_file(newest, lines.append)[0].name == "league-best.bak.pt"
    # The next faster champion puts a whole file in place, and the one before is the cut-off
    # one, which is then not needed.
    assert _publish(board, "c", 52_800.0, 3.0)
    assert float(board.load()[0]["actor"]["w"][0]) == 3.0
    # Neither loads: the newest file's error, as before.
    newest.write_bytes(b"cut off")
    league.champion_backup(newest).write_bytes(b"cut off too")
    with pytest.raises(Exception) as raised:  # torch raises many kinds for one
        board.load()
    assert not isinstance(raised.value, KeyError)
    # No backup: the newest file's error as it is.
    league.champion_backup(newest).unlink()
    with pytest.raises(Exception):  # noqa: B017 - as above
        board.load()
    # An error that says nothing about the file is not hidden by the one before.
    assert _publish(board, "d", 52_700.0, 4.0) and _publish(board, "e", 52_600.0, 5.0)
    monkeypatch.setattr(league, "retry_while_busy", lambda action, **_how: action())

    def held(_path: Any) -> Any:
        raise PermissionError("held by another program")

    monkeypatch.setattr(league, "load_state", held)
    with pytest.raises(PermissionError):
        board.load()


def test_a_board_whose_newest_champion_will_not_load_is_beaten_against_the_one_before(
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    board = league.FileChampionBoard(tmp_path, log=lines.append)
    assert _publish(board, "a", 53_000.0, 1.0)
    assert _publish(board, "b", 52_900.0, 2.0)
    (tmp_path / league.BOARD_STATE_FILE).write_bytes(b"cut off by a power cut")
    # The record names b (52.9 s), but the cars get a (53.0 s): a's time is the one to beat,
    # and what a car compares with. Said once.
    assert (board.recorded() or {})["time_ms"] == 52_900.0
    for _ in range(3):
        assert (board.read() or {})["member"] == "a"
        assert (board.read() or {})["time_ms"] == 53_000.0
    assert len([line for line in lines if "cannot be loaded" in line]) == 1
    # Faster than a, slower than b: taken (before, refused for ever). b's time stays in
    # the record, and the numbers go on from b's.
    assert _publish(board, "c", 52_950.0, 3.0)
    record = board.recorded() or {}
    assert (record["member"], record["sequence"]) == ("c", 3)
    assert (record["fastest_ever"]["member"], record["fastest_ever"]["time_ms"]) == ("b", 52_900.0)
    assert float(board.load()[0]["actor"]["w"][0]) == 3.0
    assert (board.read() or {})["member"] == "c"  # the newest loads again
    assert not _publish(board, "d", 52_960.0, 4.0)  # slower than c: refused as ever
    # Kept on while no faster champion comes; gone once one does.
    assert _publish(board, "e", 52_920.0, 5.0)
    assert (board.recorded() or {})["fastest_ever"]["member"] == "b"
    assert _publish(board, "f", 52_800.0, 6.0)
    assert "fastest_ever" not in (board.recorded() or {})
    # Neither file loads: the next champion becomes the league's, whatever its time.
    (tmp_path / league.BOARD_STATE_FILE).write_bytes(b"cut off")
    league.champion_backup(tmp_path / league.BOARD_STATE_FILE).write_bytes(b"cut off too")
    assert board.read() is None
    assert _publish(board, "g", 60_000.0, 7.0)
    assert (board.recorded() or {})["fastest_ever"]["member"] == "f"


def test_the_record_board_reads_the_driver_before_a_cut_off_one(tmp_path: Path) -> None:
    board = league.FileRecordBoard(tmp_path)
    for time_ms, marker in ((16_800.0, 1.0), (16_700.0, 2.0)):
        assert board.offer(
            member="a", time_ms=time_ms, actor_payload={"actor": {"w": torch.tensor([marker])}},
            protocol="p",
        )  # fmt: skip
    (tmp_path / league.RECORD_ACTOR_FILE).write_bytes(b"")
    lines: list[str] = []
    used, payload = league.read_champion_file(tmp_path / league.RECORD_ACTOR_FILE, lines.append)
    assert used.name == "record-actor.bak.pt" and payload["record"]["time_ms"] == 16_800.0
    assert len(lines) == 1


def test_a_set_aside_takes_the_champions_before_with_it(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    root = runs / "lg"
    spec = league.LeagueSpec(members=league.default_members("lg", 2))
    board = league.FileChampionBoard(root)
    assert _publish(board, "lg-m01", 53_000.0, 1.0) and _publish(board, "lg-m02", 52_900.0, 2.0)
    record_board = league.FileRecordBoard(root)
    for time_ms in (16_800.0, 16_700.0):
        assert record_board.offer(member="a", time_ms=time_ms, actor_payload={}, protocol="p")
    backups = ("league-best.bak.pt", "champion-actor.bak.pt", "record-actor.bak.pt")
    assert all((root / name).is_file() for name in backups)
    said: list[str] = []
    first = KillBlock("Block 1", (150.0, 40.0, 200.0), 10.0, 10.0, 8.0)
    second = KillBlock("Block 2", (150.0, 40.0, 260.0), 10.0, 10.0, 8.0)
    assert not league.set_aside_records(root, runs, spec, (first,), said.append)
    assert league.set_aside_records(root, runs, spec, (second,), said.append)
    # The board's record and the two champion files, the record board's two files, and
    # the three saves before.
    assert "(8 files, the fastest driver from the real start among them)." in said[-1]
    (folder,) = (root / league.SET_ASIDE_FOLDER).iterdir()
    for name in backups:
        assert not (root / name).exists() and (folder / name).is_file()
    # Nothing is left for a reader to fall back to.
    with pytest.raises(FileNotFoundError):
        league.read_champion_file(root / CHAMPION_ACTOR_FILE)
    # A league with only a backup left has records to put away too.
    (root / "champion-actor.bak.pt").write_bytes(b"old")
    third = KillBlock("Block 3", (150.0, 40.0, 320.0), 10.0, 10.0, 8.0)
    assert league.set_aside_records(root, runs, spec, (third,), said.append)
    assert "(1 files)." in said[-1] and not (root / "champion-actor.bak.pt").exists()


# --------------------------------------------------------------------------------------
# The block step's adoption, and a new league taking another league's learner
# --------------------------------------------------------------------------------------


def test_adopting_a_trials_learner_puts_the_leagues_backup_aside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import auto_detour as auto
    finally:
        sys.path.remove(str(ROOT / "tools"))
    forgotten: list[str] = []
    monkeypatch.setattr(auto, "forget_replay", forgotten.append)
    league_root, trial_root = tmp_path / "runs" / "lg", tmp_path / "runs" / "lg-blk1"
    league_root.mkdir(parents=True)
    trial_root.mkdir(parents=True)
    state = league_root / shared_learner.LEARNER_STATE_FILE
    backup = league_root / shared_learner.LEARNER_STATE_BACKUP_FILE
    shared_learner.write_learner_state(league_root, {"learner": "league, older"})
    shared_learner.write_learner_state(league_root, {"learner": "league"})
    assert load_state(backup) == {"learner": "league, older"}
    # The trial's learner, and the champion it timed (handed over as its driver).
    shared_learner.write_learner_state(
        trial_root, {"learner": "trial", "actor": {"w": torch.zeros(2)}}
    )
    torch.save({"learner": {"actor": {"w": torch.ones(2)}}}, trial_root / auto.BOARD_DRIVER)

    def trial_learner(path: Path) -> bool:
        saved = load_state(path)
        return saved["learner"] == "trial" and torch.equal(saved["actor"]["w"], torch.ones(2))

    flushed: list[int] = []
    real_fsync = os.fsync

    def fsync(descriptor: int) -> None:
        flushed.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(auto.os, "fsync", fsync)
    aside = auto.adopt(league_root, trial_root, 4)
    assert flushed  # the trial's learner is on the disk before it is the league's
    assert trial_learner(state) and forgotten == ["lg"]
    assert aside.name == "learner-state.before-block-4.pt"
    assert load_state(aside) == {"learner": "league"}
    assert not backup.exists()
    kept_backup = league_root / "learner-state.before-block-4.bak.pt"
    assert load_state(kept_backup) == {"learner": "league, older"}
    assert not list(league_root.glob("*.new")) and not list(league_root.glob("*.tmp"))
    # The league's learner reads the trial's, and never the learner from before the block.
    assert shared_learner.read_learner_state(league_root, lambda _line: None)["learner"] == (
        "trial"
    )
    state.write_bytes(b"cut off")
    with pytest.raises(Exception):  # noqa: B017 - torch raises many kinds for one
        shared_learner.read_learner_state(league_root, lambda _line: None)
    # Done again for the same champion (a step cut short): what was put aside first stays,
    # and a backup the league made since goes.
    shared_learner.write_learner_state(league_root, {"learner": "league, later"})
    shared_learner.write_learner_state(league_root, {"learner": "league, latest"})
    assert backup.exists()
    auto.adopt(league_root, trial_root, 4)
    assert not backup.exists() and load_state(kept_backup) == {"learner": "league, older"}
    assert load_state(aside) == {"learner": "league"}
    # A league with no backup yet: nothing more to put aside.
    other = tmp_path / "runs" / "lg2"
    shared_learner.write_learner_state(other, {"learner": "league 2"})
    auto.adopt(other, trial_root, 1)
    assert trial_learner(other / shared_learner.LEARNER_STATE_FILE)
    assert not (other / "learner-state.before-block-1.bak.pt").exists()


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    tool = _load(f"train_forever_followups_{tmp_path.name}", ROOT / "tools" / "train_forever.py")
    monkeypatch.setattr(tool, "RUNS_ROOT", tmp_path / "runs")
    return tool


def test_a_new_league_takes_another_leagues_learner_from_its_backup(
    trainer: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tmp_path / "runs"
    gpu = runs / "gpu"
    write_run_config(gpu, BIG)
    league.record_league_spec(
        gpu / RUN_FILE,
        league.LeagueSpec(
            members=league.default_members("gpu", 2), shared_learner=league.SharedLearnerSpec()
        ),
    )
    newest = gpu / shared_learner.LEARNER_STATE_FILE
    backup = gpu / shared_learner.LEARNER_STATE_BACKUP_FILE
    assert trainer.shared_learner_state("gpu") is None
    shared_learner.write_learner_state(gpu, {"updates": 1})
    shared_learner.write_learner_state(gpu, {"updates": 2})
    assert trainer.shared_learner_state("gpu") == newest
    newest.write_bytes(b"cut off by a power cut")
    assert trainer.shared_learner_state("gpu") == backup
    torch.save([1, 2], newest)  # loads, but is no learner's state
    assert trainer.shared_learner_state("gpu") == backup
    newest.unlink()
    assert trainer.shared_learner_state("gpu") == backup
    # Neither loads: the newest, so that the learner says why; with none, nothing.
    backup.write_bytes(b"cut off too")
    assert trainer.shared_learner_state("gpu") is None
    newest.write_bytes(b"cut off")
    assert trainer.shared_learner_state("gpu") == newest
    # A file another program still holds is not taken for a broken one.
    shared_learner.write_learner_state(gpu, {"updates": 3})
    monkeypatch.setattr(trainer, "retry_while_busy", lambda action, **_how: action())

    def held(_path: Any) -> Any:
        raise PermissionError("held")

    monkeypatch.setattr(trainer, "load_state", held)
    assert trainer.shared_learner_state("gpu") == newest


def test_the_copy_of_another_leagues_learner_is_whole_or_absent(
    trainer: Any, tmp_path: Path
) -> None:
    source = tmp_path / "Sam Rivers" / "a league" / "learner-state.bak.pt"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"x" * 3_000_000)
    target = tmp_path / "new league" / "learner-state.pt"
    target.parent.mkdir()
    trainer.copy_flushed(source, target)
    assert target.read_bytes() == source.read_bytes()
    assert not list(target.parent.glob("*.tmp"))
    # A copy that fails half-way leaves nothing that could be taken for a saved state.
    target.unlink()
    with pytest.raises(OSError):
        trainer.copy_flushed(tmp_path / "missing.pt", target)
    assert not target.exists() and not list(target.parent.glob("*.tmp"))
