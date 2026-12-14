"""The panel's and PANEL_LINK's side of the brute force (tools/brute_force.py): a brute
force is seen among the PC's sessions (so Start and Play wait while it runs), its lines in
the log are news and not errors, the status pill and the website say how far it got, Stop
reaches it through its own stop file, and the Maps page reads the map's brute-force time
apart from the AI's. Nothing here opens a window, starts a program or contacts the site."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun.panel_records import BRUTE_LABEL, MapRecord, brute_lap

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"{name}_brute_test", ROOT / "tools" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panel = _load("forever_control_panel")
helper = _load("panel_link")


class FakePsutil(types.ModuleType):
    class NoSuchProcess(Exception):
        pass

    class AccessDenied(Exception):
        pass

    def __init__(self, processes: list[Any]) -> None:
        super().__init__("psutil")
        self.processes = processes

    def process_iter(self, _fields: list[str]) -> list[Any]:
        return self.processes


def _process(pid: int, words: list[str], cwd: str | None = None) -> Any:
    def folder() -> str:
        if cwd is None:
            raise FakePsutil.AccessDenied()
        return cwd

    return types.SimpleNamespace(
        info={"pid": pid, "name": "python.exe", "cmdline": words}, cwd=folder
    )


def test_a_brute_force_is_one_of_the_pcs_sessions(tmp_path: Path, monkeypatch) -> None:
    other = tmp_path / "copy" / "tools" / "brute_force.py"
    other.parent.mkdir(parents=True)
    other.write_text("", encoding="utf-8")
    mine = str(panel.BRUTE_SCRIPT)
    processes = [
        _process(21, ["python", "-u", mine, "run", "--run-name", "haze", "--map-uid", "Mz_5"]),
        _process(22, ["python", str(other), "run", "--map-uid", "Uid2"]),
        _process(23, ["python", mine, "status", "--map-uid", "Mz_5"]),  # only prints
        _process(24, ["python", str(panel.TRAINER_SCRIPT), "train", "--run-name", "big"]),
    ]
    monkeypatch.setitem(sys.modules, "psutil", FakePsutil(processes))
    found = panel.find_trainer_processes()
    assert [(each.pid, each.kind, each.run, each.own, each.map_uid) for each in found] == [
        (21, "brute", "haze", True, "Mz_5"),
        (22, "brute", "main", False, "Uid2"),
        (24, "train", "big", True, ""),
    ]
    assert panel.doing_words("brute") == "brute forcing"
    assert "brute forcing a lap of run 'main'" in panel.other_copy_words(found[1])
    assert "brute forcing a lap of run 'main'" in helper.other_copy_words(found[1])


def test_its_lines_are_news_and_its_refusals_are_errors() -> None:
    assert not panel.is_error_line("Brute force: 15.598 s (0.033 s faster than ...)")
    assert not panel.is_error_line("Brute force on Lost in Haze: starting from ...")
    assert not panel.is_error_line("Brute force stopped. 15.598 s, 0.033 s faster ...")
    assert panel.is_error_line("Brute force not started: TICK is in use by ...")
    assert panel.is_error_line("Brute force ended: TICK could not open the map")
    assert panel.is_error_line("Traceback (most recent call last):")
    assert not panel.is_error_line("IQN + SAC: step 2 of 4")


def test_the_pill_says_the_best_so_far(tmp_path: Path) -> None:
    old = tmp_path / "OldUid" / "status.json"
    new = tmp_path / "NewUid" / "status.json"
    for path, best in ((old, 16_000), (new, 15_598)):
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps({"running": True, "start_ms": 15_631, "best_ms": best}), encoding="utf-8"
        )
    then = time.time() - 60
    os.utime(old, (then, then))
    status = panel.brute_status(tmp_path)
    assert status["best_ms"] == 15_598
    assert panel.brute_status_words(status) == "0:15.598, 0.033 s found"
    assert panel.brute_status_words({"running": True, "start_ms": 15_631, "best_ms": 15_631}) == (
        "0:15.631, no gain yet"
    )
    # TICK's own brute force: a gain of a fraction of a millisecond, to its exact times.
    exact = {"running": True, "start_ms": 15_631, "best_ms": 15_631}
    exact.update(start_score_ms=15_631.8, best_score_ms=15_631.35)
    assert panel.brute_status_words(exact) == "0:15.631, 0.45 ms found"
    assert panel.brute_status_words({}) == "starting"
    assert panel.brute_status(tmp_path / "none") == {}


def test_the_maps_brute_force_time_is_read_apart(tmp_path: Path) -> None:
    folder = tmp_path / "runs" / "brute" / "Mz_5"
    folder.mkdir(parents=True)
    assert brute_lap(tmp_path, "Mz_5") is None  # nothing kept yet
    (folder / "best.json").write_text(json.dumps({"finish_ms": 15_598}), encoding="utf-8")
    assert brute_lap(tmp_path, "Mz_5") is None  # no inputs beside it
    (folder / "best-inputs.txt").write_text("0 seed 1\n0 accel 1\n", encoding="utf-8")
    lap = brute_lap(tmp_path, "Mz_5")
    assert lap is not None and lap.seconds == 15.598 and lap.source == BRUTE_LABEL and not lap.run
    assert brute_lap(tmp_path, "../Mz_5") is None  # a map id never leaves the folder
    record = MapRecord("Lost in Haze", ("3-lost",), None, None, None, None, 1)
    assert record.brute is None  # the AI's records have no brute force in them


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    runs = tmp_path / "forever"
    runs.mkdir()
    monkeypatch.setattr(panel, "RUNS_ROOT", runs)
    monkeypatch.setattr(panel, "SETTINGS_FILE", runs / "control-panel.json")
    monkeypatch.setattr(panel, "BRUTE_ROOT", tmp_path / "brute")
    return tmp_path


def test_the_website_sees_it_waits_for_it_and_stops_it(folders: Path, monkeypatch) -> None:
    brute = panel.TrainerProcess(21, "brute", "big", panel.BRUTE_SCRIPT, True, "Mz_5")
    monkeypatch.setattr(panel, "find_trainer_processes", lambda: [brute])
    panel.save_panel_file(settings={"run_name": "big"})
    status = folders / "brute" / "Mz_5" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(
        json.dumps({"running": True, "start_ms": 15_631, "best_ms": 15_598}), encoding="utf-8"
    )
    source = helper.PanelSource(panel, say=lambda *_words: None)
    started: list[Any] = []
    source._spawn = lambda *parts: started.append(parts) or (True, "started")
    assert source.running() == (True, "brute", "big")
    facts, _seen = source.facts()
    assert facts.state == ("Brute forcing", "0:15.598, 0.033 s found", "good")
    for answer in (source.start_training(), source.play_champion()):
        assert answer == (False, "Not started: 'big' is already brute forcing on this PC.")
    assert started == []
    ok, text = source.stop()
    assert ok and "brute force" in text
    assert (folders / "brute" / "stop").is_file()
    assert not (folders / "forever" / "big" / panel.STOP_FILE).exists()  # no run is stopped


def test_the_button_starts_the_brute_force_of_the_chosen_map(folders: Path, monkeypatch) -> None:
    started: list[list[str]] = []

    class Child:
        stderr = None

        def __init__(self, command: list[str], **_options: Any) -> None:
            started.append(command)

        def poll(self) -> None:
            return None

    monkeypatch.setattr(panel.subprocess, "Popen", Child)
    monkeypatch.setattr(
        panel.threading, "Thread", lambda **_options: types.SimpleNamespace(start=lambda: None)
    )
    track = types.SimpleNamespace(id="3-lost", map_uid="Mz_5")
    monkeypatch.setattr(
        panel, "find_track", lambda track_id: track if track_id == "3-lost" else None
    )
    (folders / "brute").mkdir()
    (folders / "brute" / "stop").write_text("old", encoding="utf-8")  # a stop left over
    log: list[tuple[str, bool]] = []
    view = types.SimpleNamespace(
        settings=panel.PanelSettings(track="3-lost"), run_name="big", others=[], child=None,
        _update_state="", run_root=folders / "forever" / "big",
        _act_on_the_chosen_run=lambda: None, _stop_capture=lambda: None,
        _tick_missing=lambda _what: False,
        _refresh_status=lambda: None, _refresh_footer=lambda: None, _headless=lambda: True,
        _append_log=lambda text, error=False: log.append((text, error)),
        _running=lambda: (False, None, None), _read_stderr=lambda child: None,
    )  # fmt: skip
    view._spawn = types.MethodType(panel.ControlPanel._spawn, view)
    panel.ControlPanel.start_brute_force(view)
    assert len(started) == 1
    command = started[0]
    assert command[2:] == [str(panel.BRUTE_SCRIPT), "run", "--run-name", "big", "--map-uid", "Mz_5"]
    assert view.child_kind == "brute"
    assert not (folders / "brute" / "stop").exists()
    assert not view.run_root.exists()  # a brute force makes no run folder
    assert log and log[-1][0].startswith("Starting the brute force") and not log[-1][1]
    # No map chosen: nothing starts.
    view.settings = panel.PanelSettings(track="nowhere")
    panel.ControlPanel.start_brute_force(view)
    assert len(started) == 1 and log[-1] == (
        "Brute force needs a map: choose a run of a map in Settings first.",
        True,
    )
