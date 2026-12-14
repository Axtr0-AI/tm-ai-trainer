"""Auto TAS (tools/auto_tas.py and the panel's Auto TAS button), without TICK: Stop reaches
every step, the time is shared out, the panel's button starts it through the brute-force
tool, and the status pill says which step runs. Nothing here opens a window, starts a program
or drives TICK."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, as_name: str) -> Any:
    if as_name in sys.modules:
        return sys.modules[as_name]
    spec = importlib.util.spec_from_file_location(as_name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


auto = _load("auto_tas", "auto_tas_test")
tool = auto.tool


def test_stop_is_a_stop_file_written_after_it_started(tmp_path: Path) -> None:
    root = tmp_path / "brute" / "Mz_5"
    root.mkdir(parents=True)
    old = root.parent / tool.STOP_FILE
    old.write_text("stop\n", encoding="utf-8")
    then = time.time() - 60
    os.utime(old, (then, then))
    # Started a second ago: Windows can stamp a file just written a few ms before time.time().
    stopper = auto.Stopper(root, clock=lambda: time.time() - 1)
    assert not stopper()  # a stop left over from before
    (root / tool.STOP_FILE).write_text("stop\n", encoding="utf-8")
    assert stopper()
    (root / tool.STOP_FILE).unlink()
    assert stopper()  # once seen it stays seen


def test_stop_is_passed_on_to_a_tool_with_its_own_stop_file(tmp_path: Path) -> None:
    root = tmp_path / "brute" / "Mz_5"
    root.mkdir(parents=True)
    stopper = auto.Stopper(root)
    theirs = root / "beam" / tool.STOP_FILE
    with auto.passing_stop(stopper, theirs, every_s=0.01):
        time.sleep(0.05)
        assert not theirs.exists()
        (root.parent / tool.STOP_FILE).write_text("stop\n", encoding="utf-8")
        for _ in range(200):
            if theirs.exists():
                break
            time.sleep(0.01)
    assert theirs.is_file()


def test_the_time_is_shared_out_and_quiet_lines_stay_out(capsys) -> None:
    minutes = auto.budgets(5.0)
    assert list(minutes) == ["brute", "beam", "driven", "follow", "final"]
    assert sum(minutes.values()) == pytest.approx(300.0)
    assert minutes["follow"] == pytest.approx(135.0)
    auto.relay("Beam round 1 at 3.20 s: 15.861 s")
    auto.relay("Driven beam round 2 at 4.00 s")
    auto.relay("Beam search found 15.830 s")
    lines = capsys.readouterr().err.splitlines()
    assert lines == ["Brute force (auto): Beam search found 15.830 s"]


def test_it_does_not_start_while_tick_is_in_use(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(auto, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(tool, "brute_root", lambda root, uid: tmp_path / "brute" / uid)
    monkeypatch.setattr(tool, "tick_users", lambda: ["train_forever.py train run big"])
    args = argparse.Namespace(map_uid="Mz_5", run_name="big", hours=5.0, workers=4)
    assert auto.run_auto(args) == tool.EXIT_BUSY
    err = capsys.readouterr().err
    assert err.startswith("Brute force not started (Auto TAS): TICK is in use by train_forever")


def test_the_brute_force_tool_hands_auto_over(monkeypatch) -> None:
    seen: list[argparse.Namespace] = []
    fake = types.ModuleType("auto_tas")
    fake.run_auto = lambda args: seen.append(args) or 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "auto_tas", fake)
    assert tool.main(["run", "--map-uid", "Mz_5", "--run-name", "big", "--auto"]) == 0
    assert len(seen) == 1 and seen[0].map_uid == "Mz_5" and seen[0].run_name == "big"
    assert seen[0].hours == 5.0 and seen[0].workers >= 1
    assert "auto_tas.py" in tool.TICK_USERS  # the panel sees it as using TICK


# ---------------------------------------------------------------- the panel

pytest.importorskip("tkinter")
panel = _load("forever_control_panel", "forever_control_panel_auto_test")


def test_the_driven_beam_drives_the_runs_champion_without_a_lap_driver(
    tmp_path: Path, monkeypatch
) -> None:
    driven_beam = _load("driven_beam", "driven_beam")
    compare = _load("compare_drivers", "compare_drivers")
    run = tmp_path / "runs" / "forever" / "map5"
    run.mkdir(parents=True)
    tuned = tmp_path / "lap-driver.pt"
    kinds = {"iqn": False}
    monkeypatch.setattr(compare, "driver_settings", lambda _p: {"n": 8} if kinds["iqn"] else None)
    # A fine-tuned lap driver comes first.
    monkeypatch.setattr(driven_beam, "fastest_lap_driver", lambda _run: tuned)
    assert auto.beam_driver("map5", tmp_path) == (tuned, "the fine-tuned lap driver")
    # None: the run's champion, if it has one (map 5 had only its champion).
    monkeypatch.setattr(driven_beam, "fastest_lap_driver", lambda _run: None)
    assert auto.beam_driver("map5", tmp_path) is None
    champion = run / "champion-actor.pt"
    champion.write_bytes(b"made up")
    driver, words = auto.beam_driver("map5", tmp_path)
    assert driver == champion and words.startswith("the run's champion")
    # The driven beam drives no IQN network.
    kinds["iqn"] = True
    assert auto.beam_driver("map5", tmp_path) is None


def test_the_pill_says_the_step_and_the_best_so_far(tmp_path: Path) -> None:
    status = {
        "running": True, "start_ms": 15_861, "best_ms": 15_658, "engine": "auto",
        "auto_step_number": 2, "auto_steps": 5,
    }  # fmt: skip
    assert panel.auto_status_words(status) == "step 2/5, 0:15.658, 0.203 s found"
    assert panel.auto_status_words({"running": True}) == "starting"
    path = tmp_path / "Mz_5" / "status.json"
    path.parent.mkdir()
    path.write_text(json.dumps(status), encoding="utf-8")
    assert panel.brute_status(tmp_path)["auto_step_number"] == 2


def test_the_button_starts_auto_tas_on_the_chosen_map(tmp_path: Path, monkeypatch) -> None:
    runs = tmp_path / "forever"
    runs.mkdir()
    monkeypatch.setattr(panel, "RUNS_ROOT", runs)
    monkeypatch.setattr(panel, "SETTINGS_FILE", runs / "control-panel.json")
    monkeypatch.setattr(panel, "BRUTE_ROOT", tmp_path / "brute")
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
    track = types.SimpleNamespace(id="4-jingle", map_uid="Mz_5")
    monkeypatch.setattr(
        panel, "find_track", lambda track_id: track if track_id == "4-jingle" else None
    )
    (tmp_path / "brute").mkdir()
    (tmp_path / "brute" / "stop").write_text("old", encoding="utf-8")  # a stop left over
    log: list[tuple[str, bool]] = []
    view = types.SimpleNamespace(
        settings=panel.PanelSettings(track="4-jingle"), run_name="big", others=[], child=None,
        _update_state="", run_root=runs / "big",
        _act_on_the_chosen_run=lambda: None, _stop_capture=lambda: None,
        _tick_missing=lambda _what: False,
        _refresh_status=lambda: None, _refresh_footer=lambda: None, _headless=lambda: True,
        _append_log=lambda text, error=False: log.append((text, error)),
        _running=lambda: (False, None, None), _read_stderr=lambda child: None,
    )  # fmt: skip
    view._spawn = types.MethodType(panel.ControlPanel._spawn, view)
    panel.ControlPanel.start_auto_tas(view)
    assert len(started) == 1
    assert started[0][2:] == [
        str(panel.BRUTE_SCRIPT), "run", "--run-name", "big", "--map-uid", "Mz_5", "--auto",
    ]  # fmt: skip
    assert view.child_kind == "brute"  # Stop and the pill treat it as a brute force
    assert not (tmp_path / "brute" / "stop").exists()
    assert log and log[-1][0].startswith("Starting Auto TAS") and not log[-1][1]
    # No map chosen: nothing starts.
    view.settings = panel.PanelSettings(track="nowhere")
    panel.ControlPanel.start_auto_tas(view)
    assert len(started) == 1 and log[-1] == (
        "Auto TAS needs a map: choose a run of a map in Settings first.",
        True,
    )
    # The brute force's own start words are unchanged.
    view.settings = panel.PanelSettings(track="4-jingle")
    panel.ControlPanel.start_brute_force(view)
    assert started[-1][-1] == "Mz_5" and log[-1][0].startswith("Starting the brute force")
