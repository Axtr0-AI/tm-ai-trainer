"""The control panel's side of updating the trainer: its setting, when it asks the website,
what it shows, and what it refuses. No window is opened and no network is asked: the
panel's methods run on a stand-in that records what would be shown."""

from __future__ import annotations

import dataclasses
import importlib.util
import queue
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tkinter")

from tmrl_speedrun import updates
from tmrl_speedrun.this_pc import launcher

ROOT = Path(__file__).resolve().parents[1]


def _load() -> Any:
    name = "forever_control_panel_for_updates"
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "forever_control_panel.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


panel = _load()
OFFER = updates.Update(
    version="0.3", size_bytes=2_101_878, sha256="ab" * 32, notes="A faster learner."
)


class Boxes:
    """Stands in for the message boxes: records each, and answers a question as told."""

    def __init__(self, yes: bool = True) -> None:
        self.yes = yes
        self.shown: list[tuple[str, str, str]] = []

    def _show(self, kind: str, title: str, text: str, **_options: Any) -> bool:
        self.shown.append((kind, title, text))
        return self.yes

    def askyesno(self, title: str, text: str, **options: Any) -> bool:
        return self._show("question", title, text, **options)

    def showwarning(self, title: str, text: str, **options: Any) -> None:
        self._show("warning", title, text, **options)

    def showinfo(self, title: str, text: str, **options: Any) -> None:
        self._show("info", title, text, **options)

    def showerror(self, title: str, text: str, **options: Any) -> None:
        self._show("error", title, text, **options)

    def kinds(self) -> list[str]:
        return [kind for kind, _title, _text in self.shown]


class ThreadAtOnce:
    """Stands in for a thread: the work is done when it is started."""

    def __init__(self, target: Any, **options: Any) -> None:
        self.target, self.options = target, options

    def start(self) -> None:
        self.target()


def make_view(**changes: Any) -> Any:
    """What the panel's update methods use of the panel, with what is shown written down."""

    view = types.SimpleNamespace(
        root=None,
        settings=panel.PanelSettings(),
        events=queue.Queue(),
        lines=[],  # (text, button, options) of the line above the footer, as last set
        log=[],
        _update=None,
        _update_state="",
        _update_looking=False,
        _update_problem_said=False,
        _next_update_check=12_345.0,
        _running=lambda: (False, None, None),
    )
    view._show_update = lambda text, button=None, **options: view.lines.append(
        (text, button, options)
    )
    view._append_log = lambda text, **options: view.log.append(text)
    view._update_refused = lambda: panel.ControlPanel._update_refused(view)
    for name, value in changes.items():
        setattr(view, name, value)
    return view


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> Boxes:
    """Message boxes, threads and the look at the trainer's locks, all without a window."""

    fake = Boxes()
    monkeypatch.setattr(panel, "messagebox", fake)
    monkeypatch.setattr(panel, "threading", types.SimpleNamespace(Thread=ThreadAtOnce))
    monkeypatch.setattr(panel.trainer_updates, "busy", lambda _root: [])
    return fake


def test_the_look_for_new_versions_is_a_setting_that_is_on_by_default() -> None:
    assert panel.PanelSettings().check_updates is True
    # Settings saved by a version without the setting, or with nonsense in it, mean "on".
    assert panel.PanelSettings.from_json({}).check_updates is True
    assert panel.PanelSettings.from_json({"check_updates": "no"}).check_updates is True
    assert panel.PanelSettings.from_json({"check_updates": 0}).check_updates is True
    assert panel.PanelSettings.from_json({"check_updates": False}).check_updates is False
    saved = dataclasses.asdict(panel.PanelSettings(check_updates=False))
    assert saved["check_updates"] is False
    assert panel.PanelSettings.from_json(saved).check_updates is False
    # The website cannot switch it: it is not among the settings the link helper lists.
    helper = (ROOT / "tools" / "panel_link.py").read_text(encoding="utf-8")
    assert "check_updates" not in helper
    # The tool that takes pictures of the panel asks the website nothing.
    pictures = (ROOT / "tools" / "panel_picture.py").read_text(encoding="utf-8")
    assert "panel.ControlPanel._look_for_update = lambda self: None" in pictures


def test_the_website_is_asked_when_the_panel_opens_and_then_once_a_day() -> None:
    due = panel.update_check_due
    assert due(True, 0.5, 0.0, False)  # the panel has just opened
    assert not due(False, 0.5, 0.0, False)  # the setting is off: never
    assert not due(True, 100.0, 86_400.0, False)  # asked a moment ago
    assert due(True, 86_400.0, 86_400.0, False)  # a day later
    assert not due(True, 99_999.0, 86_400.0, True)  # a look or an update is under way
    assert panel.UPDATE_CHECK_EVERY_S == 24 * 3600


def test_the_look_runs_on_a_thread_and_comes_back_through_the_queue(
    boxes: Boxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Path] = []
    found = updates.CheckResult("0.2", update=OFFER)

    def check(root: Path) -> updates.CheckResult:
        asked.append(root)
        return found

    monkeypatch.setattr(panel.trainer_updates, "check", check)
    view = make_view()
    panel.ControlPanel._look_for_update(view)
    assert view._update_looking is True
    assert asked == [panel.PROJECT_ROOT]  # this folder, and no other argument
    assert view.events.get_nowait() == ("update_checked", found)

    # Even a look that breaks comes back as an answer, never as a crash of the panel.
    def broken(_root: Path) -> updates.CheckResult:
        raise RuntimeError("a bug")

    monkeypatch.setattr(panel.trainer_updates, "check", broken)
    panel.ControlPanel._look_for_update(view)
    kind, result = view.events.get_nowait()
    assert kind == "update_checked" and result.update is None and "a bug" in result.problem


def test_a_newer_version_is_shown_as_one_quiet_line_with_a_button() -> None:
    checked = panel.ControlPanel._on_update_checked
    view = make_view(_update_looking=True)
    checked(view, updates.CheckResult("0.2", update=OFFER))
    assert view._update_looking is False
    assert (view._update, view._update_state) == (OFFER, "offered")
    assert view.lines[-1] == (
        "Version 0.3 is available (this is 0.2).  A faster learner.",
        "Update",
        {},
    )
    assert len(view.log) == 1 and "Version 0.3" in view.log[0]
    # The next day's look finds the same version: nothing new is said.
    checked(view, updates.CheckResult("0.2", update=OFFER))
    assert len(view.log) == 1 and view._update_state == "offered"
    # No internet on a later look: the offer stays, and the failure is mentioned once.
    for _day in range(3):
        checked(view, updates.CheckResult("0.2", problem="The website could not be reached."))
    assert view._update_state == "offered" and view.lines[-1][1] == "Update"
    assert len(view.log) == 2 and "could not be reached" in view.log[1]
    # The website no longer offers it: the line goes away.
    checked(view, updates.CheckResult("0.2"))
    assert (view._update, view._update_state) == (None, "")
    assert view.lines[-1][0] == ""

    # Nothing newer, or no internet, from the start: no line at all.
    quiet = make_view()
    checked(quiet, updates.CheckResult("0.2"))
    checked(quiet, updates.CheckResult("0.2", problem="No answer in time."))
    assert all(text == "" for text, _button, _options in quiet.lines)
    assert quiet._update_state == ""
    # While an update is being put in place, or is done, a look changes nothing on screen.
    for state in ("working", "done"):
        busy = make_view(_update_state=state, _update=OFFER)
        checked(busy, updates.CheckResult("0.2"))
        assert busy._update_state == state and busy.lines == []

    assert panel.update_line(dataclasses.replace(OFFER, notes=""), "") == (
        "Version 0.3 is available."
    )


def test_the_question_before_an_update_says_what_happens() -> None:
    text = panel.update_question(OFFER)
    assert "Version 0.3 (2.1 MB)" in text
    assert "Training must be stopped" in text
    assert "Your runs, your maps and this PC's setup are kept" in text
    assert "The old code is kept as a backup" in text and "rollback" in text
    assert launcher("UPDATE") in text
    done = panel.update_done_text("0.3")
    assert "Close this panel and open it again" in done and launcher("SETUP") in done
    assert panel.update_refusal(False, []) == ""
    assert "run 'main'" in panel.update_refusal(False, ["run 'main'"])
    assert "Training is running" in panel.update_refusal(True, [])
    intact = updates.UpdateError("The download's fingerprint (SHA-256) is not the announced one.")
    assert panel.update_failed_text(intact).endswith("The trainer's files are as they were.")
    broken = updates.UpdateError("Move these back by hand: src", intact=False)
    assert panel.update_failed_text(broken) == "Move these back by hand: src"


def test_an_update_is_refused_with_a_clear_message_while_training_runs(
    boxes: Boxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    installs: list[Any] = []
    monkeypatch.setattr(
        panel.trainer_updates, "install", lambda *args, **options: installs.append(args)
    )
    press = panel.ControlPanel.update_now

    # A run that holds its lock (started here, by a queue, or from a command window).
    monkeypatch.setattr(panel.trainer_updates, "busy", lambda _root: ["run 'league-1'"])
    view = make_view(_update=OFFER, _update_state="offered")
    press(view)
    assert boxes.kinds() == ["warning"]
    assert "Training is running (run 'league-1')" in boxes.shown[0][2]
    assert "Stop it first" in boxes.shown[0][2]
    # A session the panel itself has just started, before it holds its lock.
    monkeypatch.setattr(panel.trainer_updates, "busy", lambda _root: [])
    boxes.shown.clear()
    press(make_view(_update=OFFER, _update_state="offered", _running=lambda: (True, "train", "m")))
    assert boxes.kinds() == ["warning"]
    # Training that starts while the question is on screen.
    answers = iter([[], ["run 'main'"]])
    monkeypatch.setattr(panel.trainer_updates, "busy", lambda _root: next(answers))
    boxes.shown.clear()
    view = make_view(_update=OFFER, _update_state="offered")
    press(view)
    assert boxes.kinds() == ["question", "warning"]
    # In none of these was anything downloaded or changed, and the offer stands.
    assert installs == [] and view._update_state == "offered" and view.lines == []


def test_the_update_button_asks_works_and_then_tells_to_reopen_the_panel(
    boxes: Boxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, ...]] = []

    def install(update: updates.Update, root: Path, *, say: Any) -> Any:
        calls.append((update, root))
        say("Downloading version 0.3 (2.1 MB) ...")
        say("Putting the new version in place ...")
        return types.SimpleNamespace(version="0.3")

    monkeypatch.setattr(panel.trainer_updates, "install", install)
    press = panel.ControlPanel.update_now

    # Nothing is offered: the button does nothing.
    idle = make_view()
    press(idle)
    assert boxes.shown == [] and calls == []
    # The person says no: nothing happens.
    boxes.yes = False
    view = make_view(_update=OFFER, _update_state="offered")
    press(view)
    assert boxes.kinds() == ["question"] and boxes.shown[0][2] == panel.update_question(OFFER)
    assert calls == [] and view._update_state == "offered" and view.lines == []
    # The person says yes: a visible working state, and the work on a thread.
    boxes.yes = True
    press(view)
    assert calls == [(OFFER, panel.PROJECT_ROOT)]
    assert view._update_state == "working"
    assert view.lines == [("Updating to version 0.3 ...", "Working ...", {"usable": False})]
    assert view.events.get_nowait() == ("update_step", "Downloading version 0.3 (2.1 MB) ...")
    assert view.events.get_nowait() == ("update_step", "Putting the new version in place ...")
    assert view.events.get_nowait() == ("update_done", (True, "0.3"))
    # A second press while it works does nothing.
    press(view)
    assert len(calls) == 1
    # Done: the line and a message say to close and reopen the panel (and SETUP if needed).
    boxes.shown.clear()
    panel.ControlPanel._on_update_done(view, True, "0.3")
    assert view._update_state == "done"
    text, button, _options = view.lines[-1]
    assert text == panel.update_done_text("0.3") and button is None
    assert boxes.shown == [("info", "Updated", text)] and view.log[-1] == text
    press(view)
    assert len(calls) == 1


def test_a_failed_update_shows_its_reason_and_can_be_tried_again(
    boxes: Boxes, monkeypatch: pytest.MonkeyPatch
) -> None:
    reason = "The download's fingerprint (SHA-256) is not the announced one."
    failures: list[BaseException] = [
        updates.UpdateError(reason),
        updates.UpdateError("Move these back by hand: src", intact=False),
        RuntimeError("a bug"),
    ]

    def install(*_args: Any, **_options: Any) -> Any:
        raise failures.pop(0)

    monkeypatch.setattr(panel.trainer_updates, "install", install)
    view = make_view(_update=OFFER, _update_state="offered")
    panel.ControlPanel.update_now(view)
    kind, (ok, text) = view.events.get_nowait()
    assert (kind, ok) == ("update_done", False)
    assert text == f"{reason} The trainer's files are as they were."
    boxes.shown.clear()
    panel.ControlPanel._on_update_done(view, ok, text)
    assert view._update_state == "failed"
    assert view.lines[-1] == (f"Not updated: {text}", "Try again", {"error": True})
    assert boxes.shown == [("error", "Not updated", text)]
    assert view.log[-1] == f"The trainer was not updated: {text}"
    # "Try again" starts the same update again; a failure that left folders half moved
    # does not claim that nothing was changed, and neither does an unexpected one.
    panel.ControlPanel.update_now(view)
    assert view.events.get_nowait() == ("update_done", (False, "Move these back by hand: src"))
    view._update_state = "failed"
    panel.ControlPanel.update_now(view)
    assert view.events.get_nowait() == ("update_done", (False, "RuntimeError: a bug"))


def test_nothing_is_started_and_the_panel_is_not_closed_in_the_middle_of_an_update(
    boxes: Boxes,
) -> None:
    # Start and Play: refused while the files are being replaced, and afterwards until
    # the panel has been opened again (this window still runs the old code).
    for state, words in (("working", "is being updated"), ("done", "open it again first")):
        view = make_view(_update_state=state)
        panel.ControlPanel._spawn(view, "train", [])
        assert len(view.log) == 1 and view.log[0].startswith("Not started:")
        assert words in view.log[0]
    # Closing the window waits for the update: the folders are not left half moved.
    view = make_view(_update_state="working")
    panel.ControlPanel.on_close(view)
    assert boxes.kinds() == ["info"] and "is being updated" in boxes.shown[0][2]
    source = (ROOT / "tools" / "forever_control_panel.py").read_text(encoding="utf-8")
    assert 'threading.Thread(target=work, name="panel-update").start()' in source  # no daemon


def test_switching_the_look_on_looks_now_and_switching_it_off_takes_the_line_away() -> None:
    changed = panel.ControlPanel._update_setting_changed
    view = make_view(_update=OFFER, _update_state="offered")
    changed(view, True)
    assert view._next_update_check == 0.0 and view._update_state == "offered"
    changed(view, False)
    assert (view._update, view._update_state) == (None, "") and view.lines[-1][0] == ""
    # An update that is under way or done is not hidden by the switch.
    for state in ("working", "done"):
        view = make_view(_update=OFFER, _update_state=state)
        changed(view, False)
        assert view._update_state == state and view.lines == []
