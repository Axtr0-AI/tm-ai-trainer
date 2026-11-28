"""The starter (tools/starter.py): which screen to show, the command behind each button,
how the setup's printed lines become steps and a bar, the look at TICK, the file the
starter remembers things in, the look for a newer version and the Desktop shortcut.

No window is opened, nothing is asked over the network, and the real setup never runs: a
small stand-in script plays its part.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
import urllib.error
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("tkinter")

ROOT = Path(__file__).resolve().parents[1]
ON_WINDOWS = os.name == "nt"


def _load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


starter = _load("starter")
Folder, Launch = starter.Folder, starter.Launch

WIN = Folder(r"C:\Games\tm-ai-trainer", windows=True, system_root=r"C:\Windows")
LINUX = Folder("/home/sam/tm-ai-trainer", windows=False)
CMD = r"C:\Windows\System32\cmd.exe"
# A folder name full of the marks a shell would act on.
NASTY = r"C:\Users\A & B\tm (1) %PATH% ^ ; $(calc) `x` 'y'"

# What the real setup prints, in order (SETUP.cmd, then tools/pc_setup.py with pip below it).
REAL_LINES = (
    "Fetching this folder's own Python 3.12.16 (22 MB, from github.com/astral-sh/x) ...",
    "Making this folder's own Python environment (.venv) ...",
    "AI trainer: looking at this PC",
    "==================================",
    "System       Windows",
    "Graphics     NVIDIA GeForce RTX 4070",
    "",
    "Installing the trainer's packages into .venv (a few minutes) ...",
    "Collecting numpy<3,>=1.26",
    "Successfully installed numpy-2.3.4 pillow-12.0.0 psutil-7.1.3 tickgym-1.1.0",
    "Installing PyTorch 2.9.1 (cu128; a download of several GB) ...",
    "Collecting torch==2.9.1",
    "Successfully installed torch-2.9.1+cu128",
    "",
    "PyTorch      2.9.1+cu128   tickgym 1.1.0   numpy 2.3.4",
    "Learner      on the graphics card (NVIDIA GeForce RTX 4070)",
    "TICK         does NOT answer: start TICK before training",
    "",
    "Saved in this-pc.json. This PC is set up.",
    "Next: start TICK, then open the control panel: FOREVER_CONTROL_PANEL.cmd (README, step 4).",
)


class Clock:
    """A clock a test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _script(folder: Path, name: str, body: str) -> Any:
    """A stand-in program in ``folder``, as the launch that runs it out of sight."""

    file = folder / name
    file.write_text(textwrap.dedent(body), encoding="utf-8")
    return Launch((sys.executable, str(file)), str(folder))


def _make_set_up(root: Path, *, windows: bool) -> None:
    python = Path(Folder(str(root), windows=windows).python())
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    (root / "this-pc.json").write_text('{"kind": "this_pc_v1"}', encoding="utf-8")


# ----------------------------------------------------------------------- which screen


@pytest.mark.parametrize("windows", [True, False])
def test_a_folder_is_set_up_only_with_its_environment_and_its_record(
    tmp_path: Path, windows: bool
) -> None:
    folder = Folder(str(tmp_path), windows=windows)
    assert not starter.is_set_up(folder)  # a fresh folder
    _make_set_up(tmp_path, windows=windows)
    assert starter.is_set_up(folder)
    (tmp_path / "this-pc.json").unlink()  # a setup that stopped half way
    assert not starter.is_set_up(folder)
    (tmp_path / "this-pc.json").write_text("{}", encoding="utf-8")
    Path(folder.python()).unlink()  # the environment was deleted
    assert not starter.is_set_up(folder)


def test_the_environments_python_is_where_each_system_puts_it() -> None:
    assert WIN.python() == r"C:\Games\tm-ai-trainer\.venv\Scripts\python.exe"
    assert WIN.python(window=True) == r"C:\Games\tm-ai-trainer\.venv\Scripts\pythonw.exe"
    assert LINUX.python() == LINUX.python(window=True) == "/home/sam/tm-ai-trainer/.venv/bin/python"


def test_the_version_and_the_pcs_words_come_from_their_files(tmp_path: Path) -> None:
    folder = Folder(str(tmp_path))
    assert starter.version_of(folder) == ""  # no version.json
    (tmp_path / "version.json").write_text("not json", encoding="utf-8")
    assert starter.version_of(folder) == ""
    for odd in ('{"version": 3}', '{"version": "<b>1</b>"}', '{"version": ""}', "[1]"):
        (tmp_path / "version.json").write_text(odd, encoding="utf-8")
        assert starter.version_of(folder) == ""
    (tmp_path / "version.json").write_text('{"version": "0.2", "made": "x"}', encoding="utf-8")
    assert starter.version_of(folder) == "0.2"

    words = starter.pc_words
    assert (
        words({"gpu_learner": "here", "cars": 10}) == "Trains on the graphics card, 10 cars at once"
    )
    assert words({"gpu_learner": "wsl", "cars": 8}) == "Trains on the graphics card, 8 cars at once"
    assert words({"gpu_learner": "none", "cars": 4}) == "Trains on the processor, 4 cars at once"
    assert words({"gpu_learner": "none"}) == "Trains on the processor"
    assert words({"cars": True}) == "" and words({}) == "" and words({"cars": "many"}) == ""


def test_the_lights_words() -> None:
    assert starter.tick_words(True)[:2] == (starter.GOOD, "TICK is running")
    assert starter.tick_words(False)[:2] == (starter.WARNING, "TICK is not running")
    assert starter.tick_words(None)[1] == "Looking for TICK ..."
    assert starter.home_hint(None) == ""
    assert "start TICK" in starter.home_hint(False)
    assert "control panel" in starter.home_hint(True)


# ----------------------------------------------------------------------- the commands


def test_the_windows_command_behind_each_button() -> None:
    root, python = WIN.root, r"C:\Games\tm-ai-trainer\.venv\Scripts\python.exe"
    tools = r"C:\Games\tm-ai-trainer\tools"
    assert WIN.setup() == Launch((CMD, "/d", "/c", r".\SETUP.cmd"), root, starter.HIDDEN)
    assert WIN.check() == Launch((python, tools + r"\pc_setup.py", "--check"), root)
    assert WIN.control_panel() == Launch(
        (r"C:\Games\tm-ai-trainer\.venv\Scripts\pythonw.exe", tools + r"\forever_control_panel.py"),
        root,
        starter.APART,
    )
    assert WIN.panel_link() == Launch((CMD, "/d", "/c", r".\PANEL_LINK.cmd"), root, starter.CONSOLE)
    assert WIN.update_check() == Launch((python, tools + r"\update.py", "check"), root)
    assert WIN.update_apply() == Launch((python, tools + r"\update.py", "apply", "--yes"), root)
    assert WIN.tick(r"D:\TICK 3\TICK.exe") == Launch(
        (r"D:\TICK 3\TICK.exe",), r"D:\TICK 3", starter.CONSOLE
    )
    assert WIN.setup_file() == r"C:\Games\tm-ai-trainer\SETUP.cmd"


def test_the_linux_command_behind_each_button() -> None:
    root, python = LINUX.root, "/home/sam/tm-ai-trainer/.venv/bin/python"
    tools = "/home/sam/tm-ai-trainer/tools"
    assert LINUX.setup() == Launch(("bash", "setup.sh"), root, starter.HIDDEN)
    assert LINUX.check() == Launch((python, tools + "/pc_setup.py", "--check"), root)
    assert LINUX.control_panel() == Launch(
        (python, tools + "/forever_control_panel.py"), root, starter.APART
    )
    assert LINUX.update_check() == Launch((python, tools + "/update.py", "check"), root)
    assert LINUX.update_apply() == Launch((python, tools + "/update.py", "apply", "--yes"), root)
    assert LINUX.tick("/opt/tick/TICK") == Launch(("/opt/tick/TICK",), "/opt/tick", starter.APART)
    assert LINUX.setup_file() == "/home/sam/tm-ai-trainer/setup.sh"
    # The link talks to the person, so it needs a terminal window; without one, nothing.
    assert LINUX.panel_link() is None
    link = LINUX.panel_link(("/usr/bin/xterm", "-e"))
    assert link is not None and link.cwd == root and link.show == starter.APART
    assert link.argv[:4] == ("/usr/bin/xterm", "-e", "bash", "-c")
    assert link.argv[4].startswith("bash panel_link.sh;") and len(link.argv) == 5


def test_a_terminal_is_taken_from_what_is_installed() -> None:
    assert starter.find_terminal(lambda _name: None) == ()
    only_konsole = {"konsole": "/usr/bin/konsole"}
    assert starter.find_terminal(only_konsole.get) == ("/usr/bin/konsole", "-e")
    both = {"gnome-terminal": "/usr/bin/gnome-terminal", "xterm": "/usr/bin/xterm"}
    assert starter.find_terminal(both.get) == ("/usr/bin/gnome-terminal", "--")


def _every_launch(folder: Folder) -> list[Any]:
    tick = r"D:\TICK\TICK.exe" if folder.windows else "/opt/tick/TICK"
    return [
        folder.setup(),
        folder.check(),
        folder.control_panel(),
        folder.panel_link(("/usr/bin/xterm", "-e")),
        folder.update_check(),
        folder.update_apply(),
        folder.tick(tick),
        folder.shortcut(),
    ]


@pytest.mark.parametrize("windows", [True, False])
def test_every_program_is_started_from_a_list_and_never_through_a_shell(windows: bool) -> None:
    started: list[tuple[Any, dict[str, Any]]] = []

    def popen(argv: Any, **options: Any) -> object:
        started.append((argv, options))
        return object()

    folder = Folder(NASTY, windows=windows, system_root=r"C:\Windows")
    launches = _every_launch(folder)
    for launch in launches:
        starter.spawn(launch, windows=windows, popen=popen)
    assert len(started) == len(launches)
    for (argv, options), launch in zip(started, launches, strict=True):
        assert isinstance(argv, list) and argv == list(launch.argv)
        assert options["shell"] is False and options["cwd"] == launch.cwd
        if launch.show == starter.HIDDEN:  # read by the starter, no window, no keyboard
            assert options["stdout"] == subprocess.PIPE and options["stdin"] == subprocess.DEVNULL
            assert options["env"]["PYTHONUNBUFFERED"] == "1"
            if windows:
                assert options["creationflags"] == starter.CREATE_NO_WINDOW
            else:
                assert options["start_new_session"] is True
        elif launch.show == starter.CONSOLE and windows:  # a console of its own
            assert options["creationflags"] == starter.CREATE_NEW_CONSOLE
            assert "stdin" not in options and "stdout" not in options
        else:  # on its own; it outlives the starter
            assert options["stdout"] == subprocess.DEVNULL
            if windows:
                assert options["creationflags"] & starter.DETACHED_PROCESS
            else:
                assert options["start_new_session"] is True


def test_the_folders_path_never_becomes_command_text() -> None:
    folder = Folder(NASTY, windows=True, system_root=r"C:\Windows")
    # The batch files are named by fixed words and found through the working folder.
    for launch, words in (
        (folder.setup(), r".\SETUP.cmd"),
        (folder.panel_link(), r".\PANEL_LINK.cmd"),
    ):
        assert launch is not None
        assert launch.argv == (CMD, "/d", "/c", words) and launch.cwd == NASTY
    # PowerShell gets fixed text; the folder travels in an environment variable.
    shortcut = folder.shortcut()
    assert all(NASTY not in part for part in shortcut.argv)
    assert shortcut.argv == WIN.shortcut().argv
    assert dict(shortcut.env) == {starter.SHORTCUT_FOLDER_VARIABLE: NASTY}
    # Linux: the one "bash -c" text is fixed words too.
    odd = Folder("/home/a b/$(reboot) `x`", windows=False)
    link = odd.panel_link(("/usr/bin/xterm", "-e"))
    assert link is not None and link.argv == LINUX.panel_link(("/usr/bin/xterm", "-e")).argv
    # Where the path is an argument, it is one whole argument of a list.
    assert odd.check().argv[1] == "/home/a b/$(reboot) `x`/tools/pc_setup.py"
    source = (ROOT / "tools" / "starter.py").read_text(encoding="utf-8")
    for shell_way in ("shell=True", "os.system", "os.popen", "getoutput"):
        assert shell_way not in source


def test_the_environment_given_to_a_program_adds_to_the_starters_own() -> None:
    seen: dict[str, Any] = {}

    def popen(_argv: Any, **options: Any) -> object:
        seen.update(options)
        return object()

    starter.spawn(WIN.shortcut(), windows=True, popen=popen)
    assert seen["env"][starter.SHORTCUT_FOLDER_VARIABLE] == WIN.root
    assert seen["env"].get("PATH") == os.environ.get("PATH")
    seen.clear()
    starter.spawn(WIN.control_panel(), windows=True, popen=popen)
    assert "env" not in seen  # nothing to add: the starter's own environment is passed on


# ----------------------------------------------------------------------- lines to steps


def test_printed_lines_move_the_setup_from_step_to_step() -> None:
    clock = Clock()
    progress = starter.SetupProgress(clock)
    assert progress.words() == starter.STARTING_WORDS and progress.fraction() == 0.0
    keys, bar = [], [0.0]
    for line in REAL_LINES:
        progress.feed(line)
        clock.now += 7.0  # time passes between lines
        if progress.step is not None and (not keys or keys[-1] != progress.step.key):
            keys.append(progress.step.key)
        bar.append(progress.fraction())
    assert keys == ["python", "environment", "look", "packages", "pytorch", "try"]
    assert bar == sorted(bar), "the bar went back"
    assert progress.done and progress.fraction() == 1.0
    assert progress.words() == starter.DONE_WORDS


@pytest.mark.parametrize(
    ("line", "current", "key"),
    [
        ("Fetching this folder's own Python 3.12.16 (35 MB, from github.com/x) ...", "", "python"),
        ("Making this folder's own Python environment (.venv) ...", "", "environment"),
        ("AI trainer: looking at this PC", "environment", "look"),
        ("Installing the trainer's packages into .venv (a few minutes) ...", "look", "packages"),
        ("Installing PyTorch 2.9.1 (cpu; a download of about 0.3 GB) ...", "packages", "pytorch"),
        ("Successfully installed torch-2.9.1", "pytorch", "try"),
        ("Successfully installed numpy-2.3.4", "packages", ""),  # not the end of PyTorch
        ("PyTorch      2.9.1   tickgym 1.1.0   numpy 2.3.4", "pytorch", "try"),
        ("Saved in this-pc.json. This PC is set up.", "try", "done"),
        ("  Downloading torch-2.9.1-cp312-win_amd64.whl (241.3 MB)", "pytorch", ""),
        ("Installing PyTorch failed; the lines above say why.", "pytorch", "pytorch"),
        ("Collecting numpy", "packages", ""),
        ("", "look", ""),
    ],
)
def test_the_step_a_line_begins(line: str, current: str, key: str) -> None:
    assert starter.step_for_line(line, current) == key


def test_the_marks_are_what_the_setup_really_prints() -> None:
    printed = "".join(
        (ROOT / name).read_text(encoding="utf-8")
        for name in ("SETUP.cmd", "setup.sh", "tools/pc_setup.py")
    )
    for mark, key in starter.STEP_MARKS:
        if key != starter.DONE_KEY:
            assert mark in printed, mark
    # The closing line is put together from the record's file name.
    pc_setup = _load("pc_setup")
    assert 'f"Saved in {THIS_PC_FILE.name}. This PC is set up."' in printed
    assert pc_setup.THIS_PC_FILE.name == "this-pc.json"
    assert {step.key for step in starter.STEPS} == {key for _mark, key in starter.STEP_MARKS} - {
        starter.DONE_KEY
    }


def test_the_bar_creeps_with_time_but_stays_inside_its_step() -> None:
    clock = Clock()
    progress = starter.SetupProgress(clock)
    progress.feed("Installing PyTorch 2.9.1 (cu128; a download of several GB) ...")
    step = progress.step
    assert step is not None and step.key == "pytorch"
    assert progress.fraction() == pytest.approx(step.begins)
    clock.now += step.usual_s
    middle = progress.fraction()
    assert step.begins < middle < step.ends
    clock.now += 100_000.0  # a download that takes all night
    assert middle < progress.fraction() <= step.ends
    # A line of an earlier step does not take the bar back.
    progress.feed("Installing the trainer's packages into .venv (a few minutes) ...")
    assert progress.step is step
    progress.feed("Successfully installed torch-2.9.1")
    assert progress.step is not None and progress.step.key == "try"
    assert progress.fraction() == pytest.approx(progress.step.begins)


def test_steps_follow_each_other_without_gaps() -> None:
    steps = starter.STEPS
    assert steps[0].begins > 0.0 and steps[-1].ends < 1.0
    for before, after in pairwise(steps):
        assert before.begins < before.ends == after.begins


def test_the_last_lines_of_a_failed_setup_leave_out_empty_talk() -> None:
    progress = starter.SetupProgress(Clock())
    for line in ("one", "", "ERROR: no internet", "  Installing the packages failed.  ", "",
                 "Press any key to continue . . . "):  # fmt: skip
        progress.feed(line)
    assert progress.last_lines(2) == ["ERROR: no internet", "Installing the packages failed."]
    assert progress.last_lines() == ["one", "ERROR: no internet", "Installing the packages failed."]


def test_a_printed_line_is_cleaned() -> None:
    assert starter.clean_line(b"plain\r\n") == "plain"
    assert starter.clean_line(b" 10%\r 50%\r100% done\n") == "100% done"
    assert starter.clean_line(b"\x1b[31mERROR\x1b[0m: no\n") == "ERROR: no"
    assert starter.clean_line(b"caf\xc3\xa9 \xff\n") == "caf\u00e9 \ufffd"
    assert len(starter.clean_line(b"x" * 5000 + b"\n")) == starter.LINE_LIMIT
    assert starter.minutes_words(0) == "under a minute" and starter.minutes_words(3) == "3 min"


# ----------------------------------------------------------------------- a setup run

SETUP_THAT_WORKS = """
    from pathlib import Path
    lines = {lines!r}
    for line in lines:
        print(line, flush=True)
    Path("this-pc.json").write_text("{{}}", encoding="utf-8")
"""
SETUP_THAT_FAILS = """
    import sys
    print("AI trainer: looking at this PC", flush=True)
    print("Installing the trainer's packages into .venv (a few minutes) ...", flush=True)
    print("ERROR: Could not find a version that satisfies the requirement numpy", flush=True)
    print("Installing the packages failed; the lines above say why (often: no internet).")
    print()
    sys.exit(1)
"""
# A setup that never ends by itself, with a program of its own below it (as pip is below
# the real one). The lower program writes to a file for as long as it lives.
SETUP_THAT_HANGS = """
    import subprocess, sys, time
    beat = "import time\\nwhile True:\\n    open('beat.txt', 'a').write('.'); time.sleep(0.05)\\n"
    subprocess.Popen([sys.executable, "-c", beat])
    print("Installing PyTorch 2.9.1 (cpu; a download of about 0.3 GB) ...", flush=True)
    time.sleep(300)
"""


def test_a_setup_that_goes_well(tmp_path: Path) -> None:
    run = starter.SetupRun(_script(tmp_path, "setup.py", SETUP_THAT_WORKS.format(lines=REAL_LINES)))
    assert run.state == starter.WORKING
    run.start()
    assert run.wait(60.0)
    assert run.state == starter.DONE and run.job.exit_code == 0
    assert run.progress.done and run.progress.fraction() == 1.0
    lines = run.job.take_new()
    assert lines == list(REAL_LINES)
    assert run.job.take_new() == []  # every line is handed out once
    assert (tmp_path / "this-pc.json").is_file()  # it ran in the folder


def test_a_setup_that_fails(tmp_path: Path) -> None:
    run = starter.SetupRun(_script(tmp_path, "setup.py", SETUP_THAT_FAILS))
    run.start()
    assert run.wait(60.0)
    assert run.state == starter.FAILED and run.job.exit_code == 1
    assert not run.progress.done and run.progress.fraction() < 1.0
    assert run.progress.step is not None and run.progress.step.key == "packages"
    assert run.progress.last_lines(2) == [
        "ERROR: Could not find a version that satisfies the requirement numpy",
        "Installing the packages failed; the lines above say why (often: no internet).",
    ]


def test_a_setup_that_is_stopped_ends_with_everything_it_started(tmp_path: Path) -> None:
    run = starter.SetupRun(_script(tmp_path, "setup.py", SETUP_THAT_HANGS))
    run.start()
    beat = tmp_path / "beat.txt"
    waited = time.monotonic() + 60.0
    while time.monotonic() < waited and not (beat.is_file() and run.progress.step is not None):
        time.sleep(0.05)
    assert beat.is_file() and run.progress.step is not None
    assert run.progress.step.key == "pytorch" and run.state == starter.WORKING
    asked = time.monotonic()
    run.stop()
    assert run.wait(30.0), "the stopped setup did not end"
    assert time.monotonic() - asked < 30.0
    assert run.state == starter.STOPPED and run.job.stopped
    time.sleep(0.5)
    size = beat.stat().st_size
    time.sleep(0.5)
    assert beat.stat().st_size == size, "the program below the setup is still running"


def test_a_setup_whose_program_is_missing_fails_with_words(tmp_path: Path) -> None:
    run = starter.SetupRun(Launch((str(tmp_path / "no-such-program.exe"),), str(tmp_path)))
    run.start()
    assert run.wait(30.0)
    assert run.state == starter.FAILED and run.job.exit_code is None
    assert run.progress.last_lines()[-1].startswith("It could not be started:")


def test_a_hidden_program_run_to_its_end(tmp_path: Path) -> None:
    code, printed = starter.run_quietly(
        _script(tmp_path, "three.py", "import sys\nprint('Version 9 is here')\nsys.exit(3)\n")
    )
    assert code == 3 and printed.strip() == "Version 9 is here"
    slow = _script(tmp_path, "slow.py", "import time\ntime.sleep(300)\n")
    began = time.monotonic()
    assert starter.run_quietly(slow, 1.0) == (None, "")  # too slow: ended, no answer
    assert time.monotonic() - began < 30.0
    assert starter.run_quietly(Launch((str(tmp_path / "missing.exe"),), str(tmp_path))) == (
        None,
        "",
    )


# ----------------------------------------------------------------------- TICK


def test_tick_runs_when_anything_answers_in_http() -> None:
    asked: list[tuple[str, float]] = []

    class Answer:
        closed = False

        def close(self) -> None:
            self.closed = True

    answer = Answer()

    def fine(address: str, timeout: float) -> Answer:
        asked.append((address, timeout))
        return answer

    def not_allowed(address: str, timeout: float) -> Any:
        raise urllib.error.HTTPError(address, 401, "Unauthorized", None, io.BytesIO(b""))  # type: ignore[arg-type]

    def refused(address: str, timeout: float) -> Any:
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))

    def too_slow(address: str, timeout: float) -> Any:
        raise TimeoutError("timed out")

    def not_http(address: str, timeout: float) -> Any:
        from http.client import BadStatusLine

        raise BadStatusLine("hello")

    assert starter.tick_answers(fine) is True and answer.closed
    assert asked == [(starter.TICK_ADDRESS, starter.TICK_TIMEOUT_S)]
    assert starter.tick_answers(not_allowed) is True  # "401" still shows TICK is there
    assert starter.tick_answers(refused) is False
    assert starter.tick_answers(too_slow) is False
    assert starter.tick_answers(not_http) is False
    assert starter.TICK_TIMEOUT_S <= 3.0


def test_ticks_address_and_page_are_the_setups() -> None:
    pc_setup = _load("pc_setup")
    assert starter.TICK_ADDRESS == pc_setup.TICK_ADDRESS
    assert starter.TICK_PAGE == pc_setup.TICK_PAGE == "https://tmtas.exchange/tas-tools"
    assert starter.TICK_PORT == 46323


def test_the_memory_file_missing_or_broken_remembers_nothing(tmp_path: Path) -> None:
    folder = Folder(str(tmp_path))
    file = starter.starter_file(folder)
    assert file == tmp_path / "runs" / "starter.json"  # the runs folder survives updates
    assert starter.remembered_tick(file) == ""  # no file, not even the folder
    file.parent.mkdir()
    for broken in ("", "{not json", "[1, 2]", '"text"', '{"tick_program": 7}', '{"other": 1}'):
        file.write_text(broken, encoding="utf-8")
        assert starter.remembered_tick(file) == "", broken
    assert starter.read_json(tmp_path / "nothing.json") == {}
    assert starter.read_json(file) == {"other": 1}


def test_ticks_program_is_remembered_and_the_rest_of_the_file_kept(tmp_path: Path) -> None:
    file = tmp_path / "runs" / "starter.json"
    program = str(tmp_path / "TICK.exe")
    assert starter.remember_tick(file, program, starter.FROM_CHOSEN)  # makes the runs folder
    assert starter.remembered_tick(file) == program
    record = json.loads(file.read_text(encoding="utf-8"))
    assert record == {
        "kind": "starter_v1", "tick_program": program, "tick_program_from": "chosen",
    }  # fmt: skip
    record["something_later"] = [1, 2]
    file.write_text(json.dumps(record), encoding="utf-8")
    assert starter.remember_tick(file, program + "2", starter.FROM_RUNNING)
    record = json.loads(file.read_text(encoding="utf-8"))
    assert record["something_later"] == [1, 2] and record["tick_program"] == program + "2"
    assert record["tick_program_from"] == "seen running"
    assert not file.with_name("starter.json.new").exists()
    # A broken file is simply written anew.
    file.write_text("{broken", encoding="utf-8")
    assert starter.remember_tick(file, program, starter.FROM_CHOSEN)
    assert starter.remembered_tick(file) == program


def test_only_a_program_file_that_is_there_may_be_started(tmp_path: Path) -> None:
    problem = starter.tick_program_problem
    program = tmp_path / "TICK.exe"
    assert "not known" in problem("", windows=True)
    assert "no longer at" in problem(str(program), windows=True)  # remembered, but gone
    program.write_bytes(b"MZ")
    program.chmod(0o755)
    assert problem(str(program), windows=True) == ""
    assert problem(str(program), windows=False) == ""
    assert "full path" in problem("TICK.exe", windows=True)
    assert "no longer at" in problem(str(tmp_path), windows=True)  # a folder is no program
    script = tmp_path / "TICK.cmd"
    script.write_text("@echo off\n", encoding="utf-8")
    assert "not a program" in problem(str(script), windows=True)  # never a script
    if not ON_WINDOWS:  # Linux: the file must be marked as a program
        plain = tmp_path / "notes.txt"
        plain.write_text("x", encoding="utf-8")
        plain.chmod(0o644)
        assert "not a program that can be run" in problem(str(plain), windows=False)


def test_only_a_program_named_tick_is_learned_from_a_running_one() -> None:
    assert starter.looks_like_tick(r"C:\Tools\TICK\TICK.exe")
    assert starter.looks_like_tick("/opt/tick-3.0.1/tick")
    assert not starter.looks_like_tick(r"C:\TICK\python.exe")  # the folder's name does not count
    assert not starter.looks_like_tick("/usr/bin/python3")


def test_the_process_behind_a_port_in_what_ss_prints() -> None:
    printed = (
        'LISTEN 0 4096 127.0.0.53%lo:53 0.0.0.0:* users:(("systemd-resolve",pid=612,fd=14))\n'
        "LISTEN 0 128 0.0.0.0:22 0.0.0.0:*\n"
        'LISTEN 0 511 127.0.0.1:46323 0.0.0.0:* users:(("TICK",pid=4242,fd=21))\n'
        'LISTEN 0 511 127.0.0.1:463230 0.0.0.0:* users:(("other",pid=7,fd=3))\n'
    )
    assert starter.pid_in_ss_output(printed, 46323) == 4242
    assert starter.pid_in_ss_output(printed, 22) is None  # someone else's: no process shown
    assert starter.pid_in_ss_output(printed, 8080) is None
    assert starter.pid_in_ss_output("", 46323) is None


@pytest.mark.skipif(not ON_WINDOWS, reason="reads Windows' own table of listening ports")
def test_windows_tells_which_program_listens_on_a_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        assert starter.port_owner_windows(port) == os.getpid()
        # This test's own program is Python, not TICK, so nothing is learned from it.
        assert starter.find_tick_program(windows=True, port=port) == ""
    program = Path(starter.process_path_windows(os.getpid()))
    assert program.is_file() and "python" in program.name.lower()
    assert starter.process_path_windows(0) == ""
    # And which process started which: this test's own is known to the system.
    assert starter.process_parents_windows()[os.getpid()] == os.getppid()


def test_ticks_own_program_is_found_above_the_helper_that_listens() -> None:
    # TICK 3 on Windows, as seen running: the port belongs to a helper that TICK started.
    versions = r"C:\Users\sam\AppData\Local\TICK\versions\3.0.0"
    programs = {
        13192: versions + r"\optimizer\TickOptimizer.exe",
        23632: versions + r"\TICK.exe",
        12480: r"C:\Windows\System32\sihost.exe",
    }
    parents = {13192: 23632, 23632: 12480, 12480: 3048}

    def program_of(process: int) -> str:
        return programs.get(process, "")

    top = starter.top_tick_program
    assert top(13192, parents.get, program_of) == versions + r"\TICK.exe"
    assert top(23632, parents.get, program_of) == versions + r"\TICK.exe"  # TICK itself listens
    assert top(12480, parents.get, program_of) == ""  # another program has the port
    assert top(13192, {}.get, program_of) == programs[13192]  # what started it is gone
    assert top(13192, parents.get, lambda p: programs[p] if p == 13192 else "") == programs[13192]
    assert top(1, {1: 2, 2: 1}.get, lambda _p: "/opt/tick/tick") == "/opt/tick/tick"  # a ring
    assert top(0, parents.get, program_of) == ""


def test_the_process_that_started_another_in_linux_stat_text() -> None:
    assert starter.parent_in_stat("4242 (TickOptimizer) S 4100 4242 4100 0 -1 4194560") == 4100
    assert starter.parent_in_stat("77 (my (odd) name) R 1 77 77") == 1
    assert starter.parent_in_stat("") is None and starter.parent_in_stat("no brackets") is None


def test_the_choose_window_opens_where_tick_usually_is(tmp_path: Path) -> None:
    here = {"LOCALAPPDATA": str(tmp_path)}
    folder = Folder(str(tmp_path), windows=True)
    assert starter.usual_tick_folder(folder, here) == ""  # TICK is not installed there
    (tmp_path / "TICK" / "versions").mkdir(parents=True)
    assert starter.usual_tick_folder(folder, here) == str(tmp_path / "TICK" / "versions")
    assert starter.usual_tick_folder(folder, {}) == ""
    assert starter.usual_tick_folder(Folder(str(tmp_path), windows=False), here) == ""


# ----------------------------------------------------------------------- a newer version


def test_the_newer_version_is_read_from_the_updaters_sentence() -> None:
    newer = (
        "Version 0.3 is available (1.4 MB, made 2026-11-26). This folder has version 0.2.\n"
        "What is new: a starter window.\n"
    )
    assert starter.available_version(newer) == "0.3"
    same = "This folder has version 0.2. The website offers nothing newer.\n"
    assert starter.available_version(same) == ""
    failed = "Could not look for a new version: no answer.\nThis folder has version 0.2.\n"
    assert starter.available_version(failed) == ""
    assert starter.available_version("Version <script> is available") == ""
    assert starter.available_version("") == ""


def test_the_look_for_a_newer_version_runs_the_updater_loosely(tmp_path: Path) -> None:
    folder = Folder(str(tmp_path))
    ran: list[Any] = []

    def runner(code: int | None, printed: str) -> Any:
        def run(launch: Any, timeout: float) -> tuple[int | None, str]:
            ran.append(launch)
            return code, printed

        return run

    # No updater in the folder: nothing to run, nothing to offer.
    assert starter.look_for_update(folder, runner(0, "")) == starter.UpdateLook(starter.ABSENT)
    assert ran == [] and not starter.has_updater(folder)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "update.py").write_text("", encoding="utf-8")
    newer = "Version 0.3 is available (1.4 MB). This folder has version 0.2.\n"
    assert starter.look_for_update(folder, runner(0, newer)) == starter.UpdateLook(
        starter.NEWER, "0.3"
    )
    assert ran == [folder.update_check()]
    none = "This folder has version 0.2. The website offers nothing newer.\n"
    assert starter.look_for_update(folder, runner(0, none)).state == starter.NONE_NEWER
    # A failed look, or an updater that cannot be run, is "cannot tell", never "newer".
    assert starter.look_for_update(folder, runner(1, newer)).state == starter.UNKNOWN
    assert starter.look_for_update(folder, runner(None, "")).state == starter.UNKNOWN


def test_the_look_is_left_out_when_the_panel_has_it_switched_off(tmp_path: Path) -> None:
    folder = Folder(str(tmp_path))
    assert starter.update_look_wanted(folder)  # no panel file yet
    file = tmp_path / "runs" / "forever" / "control-panel.json"
    file.parent.mkdir(parents=True)
    file.write_text('{"settings": {"check_updates": true}}', encoding="utf-8")
    assert starter.update_look_wanted(folder)
    file.write_text('{"settings": {"check_updates": false}}', encoding="utf-8")
    assert not starter.update_look_wanted(folder)
    file.write_text('{"settings": "broken"}', encoding="utf-8")
    assert starter.update_look_wanted(folder)


def test_the_version_lights_words() -> None:
    words = starter.version_words
    look = starter.UpdateLook
    assert words("0.2", look(starter.NEWER, "0.3"), False) == (
        starter.BLUE, "Version 0.3 is available", "This is version 0.2",
    )  # fmt: skip
    assert words("0.2", look(starter.NONE_NEWER), False) == (
        starter.GOOD,
        "Version 0.2",
        "Up to date",
    )
    assert words("0.2", look(starter.ABSENT), False) == (starter.MUTED, "Version 0.2", "")
    assert words("0.2", look(starter.OFF), False)[1:] == ("Version 0.2", "")
    assert "Could not look" in words("0.2", look(starter.UNKNOWN), False)[2]
    assert "Looking" in words("0.2", look(starter.LOOKING), False)[2]
    assert words("", look(starter.NEWER, "0.3"), False)[1:] == ("Version 0.3 is available", "")
    assert words("", look(starter.NONE_NEWER), False)[1] == "This version"
    assert words("0.3", look(starter.NEWER, "0.3"), True)[1] == "Updated to version 0.3"
    assert words("", look(starter.NEWER, "0.3"), True)[1] == "Updated"
    assert "{version}" in starter.UPDATE_QUESTION


# ----------------------------------------------------------------------- what is new

# What ``tools/update.py check`` prints for an offer: the words about it on a line of
# their own (as the updater does now) and on the offer's own line.
OFFER = "Version 0.3 is available (1.9 MB, made 2026-11-27). This folder has version 0.2."
OFFER_WORDS = "A list of what each version brought. Smaller fixes."
THE_LOG = """\
# What's new

## 0.2 (2026-11-26)
- A starter window, AI Trainer.
- Updates at a click, from this version on. Your runs are kept.

## 0.1 (2026-11-25)
- The first version for other people's PCs.
"""


def test_an_offers_words_are_read_from_what_the_updater_prints(tmp_path: Path) -> None:
    notes = starter.available_notes
    assert notes(f"{OFFER}\nWhat is new: {OFFER_WORDS}\n") == OFFER_WORDS
    assert notes(f"{OFFER} What is new: {OFFER_WORDS}\n") == OFFER_WORDS
    assert notes(f"{OFFER}\n") == ""  # an offer that says nothing about itself
    assert notes(f"{OFFER}\nWhat is new:   \n") == ""
    # Only an offer's words count: not the same words where nothing is offered, and not
    # words that stand before the offer.
    assert notes("This folder has version 0.2. What is new: nothing.\n") == ""
    assert notes(f"What is new: an older line\n{OFFER}\n") == ""
    assert notes("") == ""
    # They are shown to the person: one line of printable characters, not too long.
    assert notes(f"{OFFER}\nWhat is new:  two\twords \x07 and  more \n") == "two words and more"
    long = notes(f"{OFFER}\nWhat is new: " + "word " * 500)
    assert len(long) == starter.NOTES_LIMIT and long.endswith("...")

    # The look for a newer version hands them on, and the question before an update
    # shows all of them.
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "update.py").write_text("", encoding="utf-8")
    printed = f"{OFFER}\nWhat is new: {OFFER_WORDS}\n"
    look = starter.look_for_update(Folder(str(tmp_path)), lambda _launch, _timeout: (0, printed))
    assert look == starter.UpdateLook(starter.NEWER, "0.3", OFFER_WORDS)
    question = starter.update_question(look)
    assert question.startswith("Version 0.3 will be downloaded")
    assert f"What is new: {OFFER_WORDS}\n\n" in question and question.endswith("Update now?")
    bare = starter.update_question(starter.UpdateLook(starter.NEWER, "0.3"))
    assert "What is new" not in bare and "{" not in bare and bare.endswith("Update now?")


def test_words_are_laid_out_on_two_lines_and_cut_with_dots() -> None:
    def measure(text: str) -> int:  # every character ten pixels wide
        return 10 * len(text)

    fit = starter.fit_lines
    assert fit("", 200, measure) == ("", False)
    assert fit("A faster start.", 200, measure) == ("A faster start.", False)
    # What is left out is marked with dots, and the dots have to fit on the line too.
    assert fit("one two three four five", 100, measure) == ("one two\nthree ...", True)
    assert fit("one two three four", 100, measure) == ("one two\nthree four", False)
    assert fit("one two three four five six", 100, measure, lines=3) == (
        "one two\nthree four\nfive six",
        False,
    )
    assert fit("one two three", 100, measure, lines=1) == ("one ...", True)
    words = " ".join(f"word{number}" for number in range(200))
    shown, cut = fit(words, 470, measure)
    assert cut and shown.count("\n") == 1 and shown.endswith(" ...")
    assert all(measure(line) <= 470 for line in shown.split("\n"))
    # One word that is wider than the line is cut, never left to stick out.
    shown, cut = fit("x" * 500, 100, measure)
    assert cut and all(measure(line) <= 100 for line in shown.split("\n"))


def test_the_update_log_is_read_in_its_fixed_shape() -> None:
    assert starter.parse_changes(THE_LOG) == (
        starter.Release(
            "0.2",
            "2026-11-26",
            (
                "A starter window, AI Trainer.",
                "Updates at a click, from this version on. Your runs are kept.",
            ),
        ),
        starter.Release("0.1", "2026-11-25", ("The first version for other people's PCs.",)),
    )
    assert starter.parse_changes("") == () and starter.parse_changes("# What's new\n") == ()
    assert starter.date_words("2026-11-26") == "26 November 2026"
    assert starter.date_words("2026-01-05") == "5 January 2026"
    assert starter.date_words("2026-02-30") == "" and starter.date_words("") == ""
    assert starter.date_words("soon") == ""


def test_the_update_log_passes_over_what_it_does_not_know() -> None:
    text = (
        "\ufeff# What's new\r\n"
        "Some words before any version.\r\n"
        "- a point that belongs to no version\r\n"
        "\r\n"
        "## Unreleased\r\n"
        "- not a version: passed over with its points\r\n"
        "\r\n"
        "## 0.3\r\n"  # no date
        "* a point with a star\r\n"
        "- a point that goes on\r\n"
        "  on the next line\r\n"
        "A line that is no point.\r\n"
        "  and this indented one belongs to nothing\r\n"
        "---\r\n"
        "**bold words**\r\n"
        "-\r\n"
        "### Fixed\r\n"
        "- under a smaller heading: passed over\r\n"
        "\r\n"
        "## [0.2] - 2026-11-26\r\n"  # another way to write the heading
        "  - an indented point\r\n"
        "\r\n"
        "## 0.2 (2026-11-27)\r\n"  # the same version again: the first one counts
        "- twice\r\n"
        "## 0.1 (2026-13-45)\r\n"  # not a real date
        "- the first\r\n"
        "## 0.0 (2025-01-02) with more words\r\n"
    )
    assert starter.parse_changes(text) == (
        starter.Release(
            "0.3", "", ("a point with a star", "a point that goes on on the next line")
        ),
        starter.Release("0.2", "2026-11-26", ("an indented point",)),
        starter.Release("0.1", "", ("the first",)),
        starter.Release("0.0", "2025-01-02", ()),
    )


def test_the_update_log_has_limits() -> None:
    many = "".join(f"## 1.{number}\n- a point\n" for number in range(500))
    log = starter.parse_changes(many)
    assert len(log) == starter.CHANGES_MAX_VERSIONS and log[0].version == "1.0"
    points = "## 0.2\n" + "".join(f"- point {number}\n" for number in range(500))
    (release,) = starter.parse_changes(points + "  an indented line after the last one\n")
    assert len(release.points) == starter.CHANGES_MAX_POINTS
    assert release.points[-1] == f"point {starter.CHANGES_MAX_POINTS - 1}"  # nothing added
    (release,) = starter.parse_changes("## 0.2\n- " + "long " * 500 + "\n  " + "more " * 500)
    assert len(release.points[0]) == starter.CHANGES_MAX_POINT_CHARS
    assert release.points[0].endswith("...")
    (release,) = starter.parse_changes("## 0.2\n- odd \x00\x1b[31m marks\tand   spaces\n")
    assert release.points == ("odd [31m marks and spaces",)
    assert starter.parse_changes("## " + "9" * 50 + "\n- too long a name for a version\n") == ()


def test_a_missing_or_broken_log_file_is_an_empty_log(tmp_path: Path) -> None:
    folder = Folder(str(tmp_path))
    file = tmp_path / starter.CHANGES_FILE
    assert file.name == "CHANGES.md"
    assert starter.read_changes(folder) == ()  # no file
    file.mkdir()
    assert starter.read_changes(folder) == ()  # not a file
    file.rmdir()
    for broken in (b"", b"\x00\xff\xfe not text \x80\n", b"{}", b"## \n- x\n", b"- only a point\n"):
        file.write_bytes(broken)
        assert starter.read_changes(folder) == (), broken
    file.write_bytes(b"\xef\xbb\xbf" + THE_LOG.replace("\n", "\r\n").encode("utf-8"))
    assert starter.read_changes(folder) == starter.parse_changes(THE_LOG)
    # A huge file: only its newest part is read, up to a whole line.
    filler = "- " + "x" * 98 + "\n"
    huge = "## 9.9 (2026-12-01)\n" + filler * 3000 + "## 0.1\n- the oldest\n"
    assert len(huge) > starter.CHANGES_MAX_BYTES
    file.write_text(huge, encoding="utf-8")
    (release,) = starter.read_changes(folder)
    assert release.version == "9.9" and len(release.points) == starter.CHANGES_MAX_POINTS
    assert all(point == "x" * 98 for point in release.points)


def test_this_folders_own_log_is_in_the_fixed_shape() -> None:
    text = (ROOT / "CHANGES.md").read_text(encoding="utf-8")
    assert text.startswith("# What's new\n\n## ")
    log = starter.read_changes(Folder(str(ROOT)))
    assert [release.version for release in log][-2:] == ["0.2", "0.1"]  # newest first
    assert all(release.points and starter.date_words(release.date) for release in log)
    second, first = log[-2:]
    assert second.date == "2026-11-26" and len(second.points) == 5
    assert first == starter.Release(
        "0.1", "2026-11-25", ("The first version for other people's PCs.",)
    )
    # Every point is a line of the file as it was written: none was cut or passed over.
    written = [line[2:] for line in text.splitlines() if line.startswith("- ")]
    assert [point for release in log for point in release.points] == written
    # The version this folder says it is has its entry, at the top: without it the window
    # could not mark it, and "See what's new" after an update would show nothing new.
    installed = starter.version_of(Folder(str(ROOT)))
    assert installed and log[0].version == installed, "CHANGES.md needs an entry for it"


def test_the_version_seen_last_is_remembered_beside_ticks_program(tmp_path: Path) -> None:
    file = tmp_path / "runs" / "starter.json"
    assert starter.seen_version(file) == ""  # no file
    assert starter.remember(file, seen_version="0.2")  # makes the runs folder
    assert starter.seen_version(file) == "0.2"
    assert starter.remember_tick(file, r"C:\TICK\TICK.exe", starter.FROM_CHOSEN)
    assert starter.seen_version(file) == "0.2"  # kept beside TICK's program
    assert starter.remember(file, seen_version="0.3")
    assert starter.remembered_tick(file) == r"C:\TICK\TICK.exe"
    assert json.loads(file.read_text(encoding="utf-8")) == {
        "kind": "starter_v1", "seen_version": "0.3", "tick_program": r"C:\TICK\TICK.exe",
        "tick_program_from": "chosen",
    }  # fmt: skip
    for odd in ('{"seen_version": 3}', '{"seen_version": "<b>"}', '{"seen_version": ""}', "{x"):
        file.write_text(odd, encoding="utf-8")
        assert starter.seen_version(file) == "", odd


def test_a_changed_version_is_said_in_one_line() -> None:
    notice = starter.version_notice
    assert notice("0.3", "0.2") == "Updated to version 0.3. See what's new."
    assert notice("0.10", "0.9") == "Updated to version 0.10. See what's new."  # numbers
    assert notice("0.3", "0.2", has_log=False) == "Updated to version 0.3."
    assert notice("0.2", "0.3") == "Back on version 0.2."  # after a rollback
    assert notice("0.2", "0.2.1") == "Back on version 0.2."
    assert notice("0.3-test", "0.2") == "Updated to version 0.3-test. See what's new."
    # Nothing to say: the same version, a first start (nothing remembered), no version.
    assert notice("0.2", "0.2") == "" and notice("0.2", "") == "" and notice("", "0.2") == ""


def test_after_an_update_the_line_is_said_once_and_the_version_remembered(
    tmp_path: Path,
) -> None:
    # The window's own step, run on a stand-in for the window (no window is opened).
    file = tmp_path / "runs" / "starter.json"
    said: list[tuple[str, dict[str, Any]]] = []

    def start(version: str, log: tuple[Any, ...] | None = None) -> Any:
        changes = starter.parse_changes(THE_LOG) if log is None else log
        window = SimpleNamespace(memory=file, version=version, changes=changes, show_log=print)
        window.say = lambda text, **how: said.append((text, how))
        starter.Starter._note_version(window)
        return window

    start("0.2")  # a first start: only remembered
    assert said == [] and starter.seen_version(file) == "0.2"
    start("0.2")
    assert said == []
    window = start("0.3")  # the folder was updated since
    assert said == [
        ("Updated to version 0.3. See what's new.", {"action": window.show_log, "held": True})
    ]
    assert starter.seen_version(file) == "0.3"
    start("0.3")  # said once
    assert len(said) == 1
    start("0.2")  # the update was taken back
    assert said[-1] == ("Back on version 0.2.", {"action": None, "held": True})
    start("0.4", ())  # an update, but no log in the folder: no link to one
    assert said[-1] == ("Updated to version 0.4.", {"action": None, "held": True})
    assert starter.seen_version(file) == "0.4" and len(said) == 3
    start("")  # a folder without a version: nothing said, nothing changed
    assert len(said) == 3 and starter.seen_version(file) == "0.4"


def test_the_picture_mode_knows_the_new_states() -> None:
    assert {"home", "update", "whatsnew"} <= set(starter.PICTURE_STATES)
    # Its made-up log is in the fixed shape, and its made-up offer fits its two lines.
    assert len(starter.parse_changes(starter._MADE_UP_CHANGES)) == 2
    assert 0 < len(starter._MADE_UP_NOTES) <= starter.NOTES_LIMIT


# ----------------------------------------------------------------------- the shortcut


def test_the_windows_shortcut_command_is_fixed_text() -> None:
    launch = WIN.shortcut()
    assert launch.argv == (
        r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
        "-NoProfile", "-NonInteractive", "-Command", starter.SHORTCUT_SCRIPT,
    )  # fmt: skip
    assert launch.show == starter.HIDDEN and launch.cwd == WIN.root
    assert launch.env == ((starter.SHORTCUT_FOLDER_VARIABLE, WIN.root),)
    script = starter.SHORTCUT_SCRIPT
    assert f"$folder = $env:{starter.SHORTCUT_FOLDER_VARIABLE}" in script
    assert "[Environment]::GetFolderPath('Desktop')" in script  # the real Desktop, wherever it is
    assert "Join-Path $folder 'AI Trainer.cmd'" in script
    assert "'tools\\assets\\trackmania-ai.ico'" in script
    assert "'AI Trainer.lnk'" in script and script.endswith("$shortcut.Save()")
    assert (ROOT / starter.LAUNCHER_WINDOWS).is_file() and (ROOT / starter.LAUNCHER_LINUX).is_file()
    assert (ROOT / "tools" / "assets" / "trackmania-ai.ico").is_file()


def test_making_the_windows_shortcut_runs_that_command_and_reports() -> None:
    ran: list[Any] = []

    def worked(launch: Any, timeout: float) -> tuple[int | None, str]:
        ran.append(launch)
        return 0, ""

    assert starter.make_desktop_shortcut(WIN, worked) == (
        True, "The shortcut 'AI Trainer' is on the Desktop.",
    )  # fmt: skip
    assert ran == [WIN.shortcut()]
    for code in (1, None):
        done, words = starter.make_desktop_shortcut(WIN, lambda _launch, _timeout, c=code: (c, ""))
        assert not done and "By hand" in words and "AI Trainer.cmd" in words


def test_the_linux_desktop_file() -> None:
    assert starter.desktop_entry(LINUX).splitlines() == [
        "[Desktop Entry]",
        "Type=Application",
        "Name=AI Trainer",
        "Comment=Trackmania AI trainer",
        'Exec=bash "/home/sam/tm-ai-trainer/start.sh"',
        "Path=/home/sam/tm-ai-trainer",
        "Icon=/home/sam/tm-ai-trainer/tools/assets/trackmania-ai-256.png",
        "Terminal=false",
    ]
    assert (ROOT / "tools" / "assets" / "trackmania-ai-256.png").is_file()
    odd = Folder('/home/a b/$x "q" 50% `w`', windows=False)
    exec_line = starter.desktop_entry(odd).splitlines()[4]
    assert exec_line == 'Exec=bash "/home/a b/\\$x \\"q\\" 50%% \\`w\\`/start.sh"'


def test_the_linux_shortcut_goes_into_the_desktop_folder_if_there_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(starter.shutil, "which", lambda _name: None)  # no xdg-user-dir
    assert starter.linux_desktop_folder(tmp_path) is None  # no Desktop folder: no shortcut
    monkeypatch.setattr(starter, "linux_desktop_folder", lambda run=None: None)
    done, words = starter.make_desktop_shortcut(LINUX)
    assert not done and "No Desktop folder" in words

    monkeypatch.undo()
    monkeypatch.setattr(starter.shutil, "which", lambda _name: None)
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    assert starter.linux_desktop_folder(tmp_path) == desktop
    monkeypatch.setattr(starter, "linux_desktop_folder", lambda run=None: desktop)
    done, words = starter.make_desktop_shortcut(LINUX)
    assert done and "is on the Desktop" in words
    file = desktop / "ai-trainer.desktop"
    assert file.read_text(encoding="utf-8") == starter.desktop_entry(LINUX)


def test_the_desktop_folder_xdg_names_is_used_when_it_is_a_real_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(starter.shutil, "which", lambda _name: "/usr/bin/xdg-user-dir")
    named = tmp_path / "Schreibtisch"
    named.mkdir()
    assert starter.linux_desktop_folder(tmp_path, lambda _l, _t: (0, f"{named}\n")) == named
    # Without a Desktop set, xdg-user-dir answers with the home folder: that is not one.
    assert starter.linux_desktop_folder(tmp_path, lambda _l, _t: (0, f"{tmp_path}\n")) is None
    assert starter.linux_desktop_folder(tmp_path, lambda _l, _t: (1, "")) is None


# ----------------------------------------------------------------------- the start files


def test_the_start_files_keep_their_line_ends_and_know_python_only() -> None:
    for name in ("SETUP.cmd", "AI Trainer.cmd"):
        text = (ROOT / name).read_bytes()
        assert text.count(b"\r\n") == text.count(b"\n") > 10, f"{name} must be all CRLF"
    for name in ("setup.sh", "start.sh"):
        assert b"\r" not in (ROOT / name).read_bytes(), f"{name} must be all LF"
    setup = (ROOT / "SETUP.cmd").read_text(encoding="ascii")
    assert 'if /i "%~1"=="--python-only" set "ONLY_PYTHON=1"' in setup
    # With the option, no environment is made and tools/pc_setup.py is not reached.
    assert setup.index(":own_python") < setup.index("if defined ONLY_PYTHON exit /b 0")
    own_python = setup.index(":own_python")
    assert setup.index("if defined ONLY_PYTHON exit /b 0") < setup.index(
        "-m venv .venv", own_python
    )
    launcher = (ROOT / "AI Trainer.cmd").read_text(encoding="ascii")
    fetch = launcher.index('call ".\\SETUP.cmd" --python-only')
    assert 'start "" "%RUN%" "tools\\starter.py"' in launcher
    # A folder that has its Python goes straight to the window: the fetch comes after.
    assert launcher.index('if exist "%RUN%" goto open') < fetch
    assert "pip" not in launcher and "curl" not in launcher  # the fetching stays in SETUP.cmd
    setup_sh = (ROOT / "setup.sh").read_text(encoding="ascii")
    assert 'if [ "${1:-}" = "--python-only" ]; then' in setup_sh
    assert setup_sh.index("--python-only") < setup_sh.index("-m venv .venv")
    start_sh = (ROOT / "start.sh").read_text(encoding="ascii")
    assert "bash setup.sh --python-only" in start_sh and "tools/starter.py" in start_sh


def test_the_starter_needs_nothing_but_plain_python() -> None:
    # It is open before any package is installed, on the folder's own bare Python.
    tree = ast.parse((ROOT / "tools" / "starter.py").read_text(encoding="utf-8"))

    def imported(node: ast.AST) -> set[str]:
        names: set[str] = set()
        for part in ast.walk(node):
            if isinstance(part, ast.Import):
                names.update(alias.name.split(".")[0] for alias in part.names)
            elif isinstance(part, ast.ImportFrom):
                assert part.level == 0 and part.module, "no imports from the project"
                names.add(part.module.split(".")[0])
        return names

    # Only the picture mode (for looking at the design) loads Pillow, inside its function.
    assert imported(tree) - set(sys.stdlib_module_names) == {"PIL"}
    for node in tree.body:
        if not (isinstance(node, ast.FunctionDef) and node.name == "take_picture"):
            assert "PIL" not in imported(node)


# ----------------------------------------------------------------------- one at a time


def test_a_second_starter_in_the_same_folder_is_told_so(tmp_path: Path) -> None:
    first = starter.OneAtATime(tmp_path / "runs" / "starter.lock")
    second = starter.OneAtATime(tmp_path / "runs" / "starter.lock")
    assert first.take()  # makes the runs folder
    assert not second.take()
    first.release()
    assert second.take()
    second.release()


# ----------------------------------------------------------------------- the shapes


def test_a_rounded_shape_is_filled_inside_and_clear_at_its_corners() -> None:
    rows = starter.rounded_pixels(40, 20, 8, "#ff0000", "#000000")
    assert len(rows) == 20 and all(len(row) == 40 for row in rows)
    assert rows[10][20] == "#ff0000" and rows[0][20] == "#ff0000" and rows[10][0] == "#ff0000"
    for y, x in ((0, 0), (0, 39), (19, 0), (19, 39)):
        assert rows[y][x] == "#000000"
    assert rows[1][3] not in ("#ff0000", "#000000")  # a soft edge between the two
    edged = starter.rounded_pixels(40, 20, 8, "#ff0000", "#000000", border="#00ff00")
    assert edged[0][20] == "#00ff00" and edged[10][0] == "#00ff00" and edged[10][20] == "#ff0000"
    run = starter.rounded_pixels(40, 20, 8, "#000000", "#000000", fill_to="#ffffff")
    assert run[10][0] == "#000000" and run[10][39] == "#ffffff" and run[10][20] == "#838383"
    assert starter.mix("#000000", "#ffffff", 0.5) == "#808080"


def test_the_bar_and_the_light_are_drawn_in_their_colours() -> None:
    bar = starter.bar_pixels(200, 10, 80, "#0000ff", "#0000ff", "#222222", "#000000")
    assert len(bar) == 10 and len(bar[0]) == 200
    assert bar[5][40] == "#0000ff" and bar[5][150] == "#222222" and bar[0][0] == "#000000"
    empty = starter.bar_pixels(200, 10, 0, "#0000ff", "#0000ff", "#222222", "#000000")
    assert empty[5][40] == "#222222"
    dot = starter.dot_pixels(22, "#00ff00", "#000000")
    assert dot[11][11] == "#00ff00" and dot[0][0] == "#000000"
    assert dot[11][3] not in ("#00ff00", "#000000")  # the soft ring around the dot


# --------------------------------------------------------------------------------------
# The game plugins (optional): Openplanet looked for, the plugins copied on a click
# --------------------------------------------------------------------------------------


def _plugin_folder(tmp_path: Path) -> Any:
    """A trainer folder with the two game plugins in openplanet/, and an empty home."""

    folder = Folder(str(tmp_path / "trainer"), windows=True)
    for name in starter.GAME_PLUGINS:
        for file in starter.PLUGIN_FILES:
            path = Path(folder.path("openplanet", name, file))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{name} {file} of this version", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    return folder, home


@pytest.mark.skipif(not ON_WINDOWS, reason="builds Windows paths for the folder")
def test_the_game_plugins_are_looked_for_and_copied_only_when_asked(tmp_path: Path) -> None:
    folder, home = _plugin_folder(tmp_path)
    # No Openplanet: nothing can be installed, and nothing is made in the home folder.
    assert starter.plugin_state(folder, home) == starter.PLUGINS_NO_OPENPLANET
    with pytest.raises(OSError, match="install Openplanet"):
        starter.install_plugins(folder, home)
    assert list(home.iterdir()) == []
    # Openplanet has run once: its folder is there, the plugins are not.
    (home / "OpenplanetNext").mkdir()
    assert starter.plugin_state(folder, home) == starter.PLUGINS_MISSING
    assert starter.install_plugins(folder, home) == list(starter.GAME_PLUGINS)
    assert starter.plugin_state(folder, home) == starter.PLUGINS_INSTALLED
    for name in starter.GAME_PLUGINS:
        for file in starter.PLUGIN_FILES:
            copied = home / "OpenplanetNext" / "Plugins" / name / file
            assert copied.read_bytes() == Path(folder.path("openplanet", name, file)).read_bytes()
        assert not list((home / "OpenplanetNext" / "Plugins" / name).glob("*.new"))
    # An older copy counts as out of date, and installing again puts this version's back.
    old = home / "OpenplanetNext" / "Plugins" / "TMRLKillBlocks" / "Main.as"
    old.write_text("an older version", encoding="utf-8")
    assert starter.plugin_state(folder, home) == starter.PLUGINS_OLD
    starter.install_plugins(folder, home)
    assert starter.plugin_state(folder, home) == starter.PLUGINS_INSTALLED
    # A packed plugin of the same name in the way: refused, in words, and nothing changed.
    packed = home / "OpenplanetNext" / "Plugins" / "TMRLSpeedrunBridge.op"
    packed.write_bytes(b"zip")
    old.write_text("an older version", encoding="utf-8")
    with pytest.raises(OSError, match="move it away"):
        starter.install_plugins(folder, home)
    assert old.read_text(encoding="utf-8") == "an older version"


def test_the_game_plugins_light_and_question_say_what_they_are() -> None:
    linux = Folder("/home/someone/tm-ai-trainer", windows=False)
    assert starter.plugin_state(linux) == starter.PLUGINS_ELSEWHERE
    states = (
        starter.PLUGINS_ELSEWHERE, starter.PLUGINS_NO_OPENPLANET, starter.PLUGINS_MISSING,
        starter.PLUGINS_OLD, starter.PLUGINS_INSTALLED,
    )  # fmt: skip
    for state in states:
        color, title, detail = starter.plugin_words(state)
        assert color and title and detail
    # Optional, and only the installed state is good; an old copy is a warning.
    assert starter.plugin_words(starter.PLUGINS_INSTALLED)[0] == starter.GOOD
    assert starter.plugin_words(starter.PLUGINS_OLD)[0] == starter.WARNING
    assert "Optional" in starter.plugin_words(starter.PLUGINS_NO_OPENPLANET)[2]
    question = starter.plugin_question(Path("C:/Users/someone"))
    for words in ("optional", "Club access", "Developer mode", "School Mode", "Plugins"):
        assert words in question
    # Openplanet's page is opened, never a file downloaded from it.
    assert starter.OPENPLANET_PAGE.startswith("https://openplanet.dev/")


def test_this_folders_plugins_are_the_ones_the_starter_copies() -> None:
    for name in starter.GAME_PLUGINS:
        for file in starter.PLUGIN_FILES:
            assert (ROOT / "openplanet" / name / file).is_file()